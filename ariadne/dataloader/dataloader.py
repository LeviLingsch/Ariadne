"""
Per-field 3D dataloader for the CEU_3D_CurvedRiemann NetCDF dataset.

Design
------
* Each sample is a *single field at a single (member, time)*: shape (1, D, H, W).
  This implements the "tokenize each field separately" requirement — the
  dataset multiplexes the 5 conserved fields {rho, mx, my, mz, E} into one
  pool of single-channel samples that all train against the same tokenizer.
* The 513 GB .nc file is opened lazily per worker (via h5py) to avoid OOM and
  to let multi-process DataLoaders scale without re-opening on every __getitem__.
* Per-field normalization stats are estimated from a deterministic random
  subset (or supplied in the config). After normalization the dataset returns
  zero-mean / unit-std voxels.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Mapping

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

import h5py


DEFAULT_FIELDS = ("rho", "mx", "my", "mz", "E")


# ──────────────────────────────────────────────────────────────────────────────
# Lazy / pickle-safe NetCDF accessor
# ──────────────────────────────────────────────────────────────────────────────
class _LazyH5:
    """File handle opened on first read in each worker process."""

    def __init__(self, path: str):
        self.path = str(path)
        self._handle: h5py.File | None = None

    def handle(self) -> h5py.File:
        if self._handle is None:
            # `swmr=True` is safe for read-only and works well with concurrent workers.
            self._handle = h5py.File(self.path, "r", swmr=True)
        return self._handle

    def __getstate__(self):
        return {"path": self.path, "_handle": None}

    def __setstate__(self, state):
        self.path = state["path"]
        self._handle = None


# ──────────────────────────────────────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────────────────────────────────────
class CEU3DPerFieldDataset(Dataset):
    """
    Returns dictionaries shaped to match the rest of the Phaedra pipeline:

        {
          "field_variables_in":  (1, D, H, W) normalized,
          "field_variables_out": (1, D, H, W) raw (physical units),
          "field_variables_in_mean": (1,),
          "field_variables_in_std":  (1,),
          "field_name": str,
        }
    """

    def __init__(
        self,
        path: str,
        member_indices,
        time_indices,
        fields=DEFAULT_FIELDS,
        means: Mapping[str, float] | None = None,
        stds: Mapping[str, float] | None = None,
        max_samples: int | None = None,
        seed: int = 0,
    ):
        super().__init__()
        self.path = str(path)
        self._lazy = _LazyH5(self.path)
        self.fields = tuple(fields)
        self.member_indices = np.asarray(sorted(int(m) for m in member_indices), dtype=np.int64)
        self.time_indices = np.asarray(sorted(int(t) for t in time_indices), dtype=np.int64)

        # Build flat index: (member, time, field_idx)
        # Order: outermost = member, then time, then field — gives nice locality on disk.
        n_members = len(self.member_indices)
        n_times = len(self.time_indices)
        n_fields = len(self.fields)
        total = n_members * n_times * n_fields

        if max_samples is not None and max_samples < total:
            rng = np.random.default_rng(seed)
            idx = rng.choice(total, size=int(max_samples), replace=False)
            idx.sort()
        else:
            idx = np.arange(total, dtype=np.int64)

        # Decode flat index into (member, time, field_idx) once and store
        member_pos, rem = np.divmod(idx, n_times * n_fields)
        time_pos, field_pos = np.divmod(rem, n_fields)
        self._members = self.member_indices[member_pos]
        self._times = self.time_indices[time_pos]
        self._field_pos = field_pos.astype(np.int32)

        # Normalization stats
        means = dict(means or {})
        stds = dict(stds or {})
        for f in self.fields:
            if f not in means or f not in stds:
                raise ValueError(
                    f"Missing normalization stats for field '{f}'. "
                    "Provide `means`/`stds` (run scripts/compute_field_stats.py)."
                )
        self._mean = torch.tensor([float(means[f]) for f in self.fields], dtype=torch.float32)
        self._std = torch.tensor([float(stds[f]) for f in self.fields], dtype=torch.float32)

    def __len__(self) -> int:
        return int(self._members.shape[0])

    def _read(self, field_name: str, member: int, time: int) -> np.ndarray:
        f = self._lazy.handle()
        # Variable layout: (member, time, x, y, z) per ncdump header
        ds = f[field_name]
        return ds[member, time, :, :, :]

    def __getitem__(self, idx: int):
        member = int(self._members[idx])
        time = int(self._times[idx])
        field_pos = int(self._field_pos[idx])
        field_name = self.fields[field_pos]

        arr = self._read(field_name, member, time).astype(np.float32)
        x = torch.from_numpy(arr).unsqueeze(0)  # (1, D, H, W)

        mean = self._mean[field_pos:field_pos + 1]
        std = self._std[field_pos:field_pos + 1]
        eps = 1e-6
        x_norm = (x - mean.view(1, 1, 1, 1)) / (std.view(1, 1, 1, 1) + eps)

        return {
            "field_variables_in": x_norm,          # normalized
            "field_variables_out": x,              # physical / raw
            "field_variables_in_mean": mean,
            "field_variables_in_std": std,
            "field_name": field_name,
        }


# ──────────────────────────────────────────────────────────────────────────────
# DataLoader builder
# ──────────────────────────────────────────────────────────────────────────────
def _split_members_contiguous(n_members: int, n_train: int):
    """Train = the FIRST `n_train` members, in order; the remainder is split
    evenly into val/test.

    The random splitter is right when members are exchangeable and you want an
    unbiased estimate. It is wrong when the caller has to reproduce the exact
    member set later - e.g. tokenizing a corpus for a downstream model, where
    "the first N members" has to mean the same thing in the training run and in
    the tokenizer pass, without carrying a seed around.
    """
    n_train = min(int(n_train), n_members)
    train = np.arange(n_train, dtype=np.int64)
    rest = np.arange(n_train, n_members, dtype=np.int64)
    half = len(rest) // 2
    return train, rest[:half], rest[half:]


def _split_members(n_members: int, val_frac: float, test_frac: float, seed: int):
    """Deterministic disjoint split of member indices."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_members)
    n_test = int(round(test_frac * n_members))
    n_val = int(round(val_frac * n_members))
    test = perm[:n_test]
    val = perm[n_test:n_test + n_val]
    train = perm[n_test + n_val:]
    return train, val, test


def estimate_field_stats(
    path: str,
    fields=DEFAULT_FIELDS,
    n_samples: int = 32,
    member_pool=None,
    time_pool=None,
    seed: int = 1234,
):
    """
    Bootstrap (mean, std) per field using `n_samples` random (member, time) pulls.
    Reads a small handful of full volumes — adequate as a normalizer.
    """
    rng = np.random.default_rng(seed)
    with h5py.File(path, "r", swmr=True) as f:
        n_mem = f[fields[0]].shape[0]
        n_time = f[fields[0]].shape[1]
        member_pool = np.arange(n_mem) if member_pool is None else np.asarray(member_pool)
        time_pool = np.arange(n_time) if time_pool is None else np.asarray(time_pool)

        means: dict[str, float] = {}
        stds: dict[str, float] = {}
        for fname in fields:
            ds = f[fname]
            mem_pick = rng.choice(member_pool, size=n_samples, replace=False)
            time_pick = rng.choice(time_pool, size=n_samples, replace=True)
            vals = []
            for m, t in zip(mem_pick.tolist(), time_pick.tolist()):
                vals.append(ds[int(m), int(t), :, :, :].astype(np.float64))
            cat = np.concatenate([v.ravel() for v in vals])
            means[fname] = float(cat.mean())
            stds[fname] = float(cat.std() + 1e-12)
    return means, stds


def create_dataloader(data_cfg, system_cfg):
    """
    Build (train_loader, val_loader, [test_loader]).

    Expected `data_cfg` keys:
        path:           str  (path to .nc file)
        fields:         list[str] (default = ["rho","mx","my","mz","E"])
        val_frac, test_frac:  floats
        max_train_samples, max_val_samples, max_test_samples: ints | null
        means, stds:    optional dicts. If null, estimated on the fly.
        stats_n_samples: int, default 32
        seed:           int, default 0
    """
    path = str(data_cfg.path)
    fields = list(getattr(data_cfg, "fields", list(DEFAULT_FIELDS)))
    val_frac = float(getattr(data_cfg, "val_frac", 0.05))
    test_frac = float(getattr(data_cfg, "test_frac", 0.05))
    max_train = getattr(data_cfg, "max_train_samples", None)
    max_val = getattr(data_cfg, "max_val_samples", None)
    max_test = getattr(data_cfg, "max_test_samples", None)
    seed = int(getattr(data_cfg, "seed", 0))

    # Dataset dimensions
    with h5py.File(path, "r", swmr=True) as f:
        n_members = int(f[fields[0]].shape[0])
        n_times = int(f[fields[0]].shape[1])
    print(f"[ariadne] dataset {Path(path).name}: members={n_members}, times={n_times}, fields={fields}")

    split_mode = str(getattr(data_cfg, "split_mode", "random")).lower()
    if split_mode == "contiguous":
        n_train_members = int(getattr(data_cfg, "n_train_members", n_members))
        train_m, val_m, test_m = _split_members_contiguous(n_members, n_train_members)
    else:
        train_m, val_m, test_m = _split_members(n_members, val_frac, test_frac, seed=seed)
    print(f"[ariadne] members split: train={len(train_m)}, val={len(val_m)}, test={len(test_m)}")

    # Stats: from config or estimated
    means = getattr(data_cfg, "means", None)
    stds = getattr(data_cfg, "stds", None)
    if means is None or stds is None:
        n_stat = int(getattr(data_cfg, "stats_n_samples", 32))
        print(f"[ariadne] estimating per-field stats from {n_stat} random members…")
        means, stds = estimate_field_stats(
            path,
            fields=fields,
            n_samples=n_stat,
            member_pool=train_m,
            seed=seed,
        )
        print(f"[ariadne] estimated means: {means}")
        print(f"[ariadne] estimated stds : {stds}")
    else:
        means = {str(k): float(v) for k, v in dict(means).items()}
        stds = {str(k): float(v) for k, v in dict(stds).items()}

    common = dict(path=path, fields=fields, means=means, stds=stds)
    train_ds = CEU3DPerFieldDataset(
        member_indices=train_m,
        time_indices=range(n_times),
        max_samples=max_train,
        seed=seed,
        **common,
    )
    val_ds = CEU3DPerFieldDataset(
        member_indices=val_m,
        time_indices=range(n_times),
        max_samples=max_val,
        seed=seed + 1,
        **common,
    )
    test_ds = CEU3DPerFieldDataset(
        member_indices=test_m,
        time_indices=range(n_times),
        max_samples=max_test,
        seed=seed + 2,
        **common,
    )

    # DataLoader kwargs from system config (omit nulls)
    base_kwargs = {
        k: v for k, v in dict(system_cfg.dataloader_kwargs).items() if v is not None
    }
    # prefetch_factor / persistent_workers are only valid with num_workers > 0
    if int(base_kwargs.get("num_workers", 0)) == 0:
        base_kwargs.pop("prefetch_factor", None)
        base_kwargs.pop("persistent_workers", None)
    train_kwargs = {**base_kwargs, "shuffle": True}
    val_kwargs = {**base_kwargs, "shuffle": True}
    test_kwargs = {**base_kwargs, "shuffle": False, "batch_size": 1}

    train_loader = DataLoader(train_ds, **train_kwargs)
    val_loader = DataLoader(val_ds, **val_kwargs)
    test_loader = DataLoader(test_ds, **test_kwargs)

    print(f"[ariadne] train samples: {len(train_ds)} (batch={train_kwargs.get('batch_size')})")
    print(f"[ariadne] val   samples: {len(val_ds)} (batch={val_kwargs.get('batch_size')})")
    print(f"[ariadne] test  samples: {len(test_ds)} (batch={test_kwargs.get('batch_size')})")
    return train_loader, val_loader, [test_loader]
