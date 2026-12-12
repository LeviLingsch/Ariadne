"""Patches carved from REAL gridded data, in the same batch format as the synthetic
sampler (ariadne/dataloader/synthetic_fields.py), so the patch autoencoder trains on
either without code changes.

Each batch mixes patches from several randomly chosen (member, time, field) volumes of
the TRAIN split. Every volume is cropped at a random alignment offset before carving,
so the model sees patches at every phase relative to the grid rather than only the
origin-aligned tiling the evaluation uses; the evaluation's tiling is one of those
phases, so this is a superset, not a mismatch.

There is no analytic field here, so there are no off-grid query targets: qpos/qval
simply repeat the input points and the training loop should run with query_weight 0.
Values are z-scored with the data config's per-field stats, exactly as the conv
tokenizers and the evaluation do.
"""
from __future__ import annotations

import h5py
import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from ariadne.dataloader.dataloader import _split_members, _split_members_contiguous
from ariadne.dataloader.synthetic_fields import grid_cell_centers


def split_members(data_cfg, n_members):
    if str(getattr(data_cfg, "split_mode", "random")).lower() == "contiguous":
        return _split_members_contiguous(n_members, int(data_cfg.n_train_members))
    return _split_members(n_members, float(data_cfg.val_frac), float(data_cfg.test_frac),
                          int(getattr(data_cfg, "seed", 0)))


class _PatchStream(IterableDataset):
    def __init__(self, data_cfg_path, split, patch, batch, vols_per_read=16, batches_per_read=4, seed=0):
        super().__init__()
        self.cfg_path, self.split, self.p, self.B = data_cfg_path, split, patch, batch
        self.V, self.K, self.seed = vols_per_read, batches_per_read, seed

    def __iter__(self):
        cfg = OmegaConf.load(self.cfg_path)
        fields = list(cfg.fields)
        wi = get_worker_info()
        rng = np.random.default_rng(self.seed + (wi.id if wi else 0) * 7919)
        p, B = self.p, self.B
        with h5py.File(str(cfg.path), "r", swmr=True) as h:
            n_mem, n_t, G = h[fields[0]].shape[0], h[fields[0]].shape[1], h[fields[0]].shape[-1]
            tr, va, te = split_members(cfg, n_mem)
            members = {"train": tr, "val": va, "test": te}[self.split]
            L = G - p                     # leave room for a random alignment offset
            nd = len(h[fields[0]].shape) - 2          # spatial dims: 2 (member,time,H,W) or 3
            if nd == 3:
                pos = grid_cell_centers(p).numpy()
            else:
                # 2D grids: p x p patches at cell centres, padded to 3 coordinates with z = 0
                c = -1.0 + (2.0 * np.arange(p) + 1.0) / p
                a, b = np.meshgrid(c, c, indexing="ij")
                pos = np.stack([a.ravel(), b.ravel(), np.zeros(p * p)], 1).astype(np.float32)
            while True:
                pool = []
                for _ in range(self.V):
                    m, t = int(rng.choice(members)), int(rng.integers(n_t))
                    f = fields[int(rng.integers(len(fields)))]
                    vol = h[f][m, t].astype(np.float32)
                    vol = (vol - float(cfg.means[f])) / (float(cfg.stds[f]) + 1e-6)
                    n = L // p
                    if nd == 3:
                        o = rng.integers(0, p, size=3)
                        v = vol[o[0]:o[0] + L, o[1]:o[1] + L, o[2]:o[2] + L]
                        v = v[:n * p, :n * p, :n * p].reshape(n, p, n, p, n, p).transpose(0, 2, 4, 1, 3, 5)
                        pool.append(v.reshape(-1, p ** 3))
                    else:
                        o = rng.integers(0, p, size=2)
                        v = vol[o[0]:o[0] + L, o[1]:o[1] + L]
                        v = v[:n * p, :n * p].reshape(n, p, n, p).transpose(0, 2, 1, 3)
                        pool.append(v.reshape(-1, p ** 2))
                pool = np.concatenate(pool, axis=0)
                for _ in range(self.K):
                    val = pool[rng.integers(0, pool.shape[0], size=B)]
                    std = val.std(axis=1, keepdims=True)
                    yield dict(
                        pos=torch.from_numpy(np.broadcast_to(pos, (B,) + pos.shape).copy()),
                        val=torch.from_numpy(val),
                        mask=torch.ones(B, pos.shape[0], dtype=torch.bool),
                        qpos=torch.from_numpy(np.broadcast_to(pos, (B,) + pos.shape).copy()),
                        qval=torch.from_numpy(val.copy()),
                        kind=torch.full((B,), p, dtype=torch.long),
                        scale=torch.from_numpy(np.maximum(std, 1e-3)),
                    )


class RealPatchSampler:
    """Drop-in for SyntheticPatchSampler: .sample(B) returns a device batch."""

    def __init__(self, data_cfg_path, patch, batch, split="train", num_workers=6, seed=0, device="cpu"):
        self.device, self.batch = torch.device(device), batch
        ds = _PatchStream(data_cfg_path, split, patch, batch, seed=seed)
        self._it = iter(DataLoader(ds, batch_size=None, num_workers=num_workers,
                                   pin_memory=self.device.type == "cuda",
                                   persistent_workers=num_workers > 0,
                                   prefetch_factor=4 if num_workers > 0 else None))

    def sample(self, B):
        if B != self.batch:
            raise ValueError(f"RealPatchSampler was built for batch {self.batch}, asked for {B}")
        b = next(self._it)
        return {k: v.to(self.device, non_blocking=True) for k, v in b.items()}
