"""
Tokenize the full CEU_3D dataset with a trained ariadne autoencoder and
write the integer token grids to a new NetCDF file.

Works for both quantizer variants — the `system_class` field in the model
config decides whether one (FSQ) or two (Phaedra: morphology + amplitude)
token streams are emitted per (field, member, time):

    FSQ     : tokens_<field>(member, time, tx, ty, tz)
    Phaedra : tokens_<field>_morph(member, time, tx, ty, tz)
              tokens_<field>_amp  (member, time, tx, ty, tz)

Per-field mean/std used for normalization are stored as global attributes
plus per-variable attributes so the file is self-describing.

We process EVERY (member, time, field) combination so downstream users can
apply any train/val/test split they want. The original split (from the
data config) is stored as `train_members` / `val_members` / `test_members`
global attributes for reference.

Usage
-----
source setup_env.sh
python scripts/tokenize_dataset.py \
    --config ariadne/configs/model_ae_phaedra_3d_2x.yaml \
    --data   ariadne/configs/data_3d_curved_riemann.yaml \
    --checkpoint /path/to/home/ariadne/AE/Phaedra_2x/checkpoints/ariadne_2x_50000 \
    --out_path  /path/to/home/ariadne/tokens/tokens_phaedra_2x.nc \
    --batch_size 8
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import h5py
import netCDF4 as nc
from accelerate import Accelerator
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from ariadne.dataloader.dataloader import (
    CEU3DPerFieldDataset,
    DEFAULT_FIELDS,
    _split_members,
    _split_members_contiguous,
)
from ariadne.systems import SYSTEM_REGISTRY


# ──────────────────────────────────────────────────────────────────────────────
# Variant introspection — what token streams does each system emit?
# ──────────────────────────────────────────────────────────────────────────────
@dataclass
class StreamSpec:
    name: str               # suffix in NetCDF variable name ("" for single-stream FSQ)
    levels: List[int]       # FSQ levels for this stream
    codebook_size: int      # product of levels
    nc_dtype: str           # NetCDF dtype, e.g. "i2"
    np_dtype: type          # numpy dtype matching nc_dtype


def best_int_dtype(codebook_size: int) -> tuple[str, type]:
    """Smallest int dtype that fits all codebook indices."""
    if codebook_size <= 128:
        return "i1", np.int8
    if codebook_size <= 32_768:
        return "i2", np.int16
    return "i4", np.int32


def detect_variant_and_streams(model_cfg) -> tuple[str, List[StreamSpec]]:
    """
    Parse a model config and return (variant, streams).

    Returns
    -------
    variant: one of "fsq" | "phaedra"
    streams: list of StreamSpec, in the same order as the model's `encode()`
             returns its token list (single tensor → length 1).
    """
    sys_name = model_cfg.get("system_class", "FSQAE3DSystem")
    fsq_cfg = model_cfg.tokenizer_hyperparameters.fsq_hyperparameters

    if sys_name == "FSQAE3DSystem":
        levels = [int(x) for x in fsq_cfg.levels]
        cb = int(np.prod(levels))
        nc_dtype, np_dtype = best_int_dtype(cb)
        return "fsq", [StreamSpec("", levels, cb, nc_dtype, np_dtype)]

    if sys_name == "PhaedraAE3DSystem":
        morph_levels = [int(x) for x in fsq_cfg.fsq_L]
        morph_cb = int(np.prod(morph_levels))
        morph_nc, morph_np = best_int_dtype(morph_cb)

        ct_cfg = model_cfg.tokenizer_hyperparameters.ct_hyperparameters
        amp_levels = [int(ct_cfg.continuous_L)]
        amp_cb = int(np.prod(amp_levels))
        amp_nc, amp_np = best_int_dtype(amp_cb)
        return "phaedra", [
            StreamSpec("morph", morph_levels, morph_cb, morph_nc, morph_np),
            StreamSpec("amp", amp_levels, amp_cb, amp_nc, amp_np),
        ]

    raise ValueError(f"Unknown system_class '{sys_name}'. "
                     f"Known: {list(SYSTEM_REGISTRY)}.")


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────
def load_checkpoint(task, ckpt_dir: Path, accelerator: Accelerator):
    """Load model weights + EMA. Ignores optimizer state (we don't need it)."""
    weights_path = ckpt_dir / "pytorch_model.bin"
    if not weights_path.exists():
        accelerator.load_state(str(ckpt_dir))
    else:
        state = torch.load(weights_path, map_location=accelerator.device)
        cleaned = {k.removeprefix("module."): v for k, v in state.items()}
        accelerator.unwrap_model(task.model).load_state_dict(cleaned)

    ema_path = ckpt_dir / "ema.pt"
    if not ema_path.exists():
        raise FileNotFoundError(f"EMA file not found at {ema_path}")
    task.ema.load_state_dict(torch.load(ema_path, map_location=accelerator.device))


def compute_bottleneck_shape(model_cfg, input_size: int) -> tuple[int, int, int]:
    """Replay the encoder downsample chain to figure out the token-grid shape."""
    vae_cfg = model_cfg.tokenizer_hyperparameters.vae_hyperparameters
    down_factors = [int(x) for x in vae_cfg.down_factors]
    total_factor = int(np.prod(down_factors))
    padded = int(np.ceil(input_size / total_factor)) * total_factor
    out = padded
    for df in down_factors:
        out = out // df
    return (out, out, out)


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out_path", required=True,
                   help="Destination .nc file (will be overwritten if it exists).")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--max_members", type=int, default=None,
                   help="Cap on members (for debugging). Default = all members.")
    p.add_argument("--member_start", type=int, default=0,
                   help="First member index for this shard (parallel tokenization).")
    p.add_argument("--member_end", type=int, default=None,
                   help="One past the last member index for this shard. Default = all.")
    p.add_argument("--no_ema", action="store_true")
    args = p.parse_args()

    model_cfg = OmegaConf.load(args.config)
    data_cfg = OmegaConf.load(args.data)
    fields = list(getattr(data_cfg, "fields", list(DEFAULT_FIELDS)))

    # Resolve source dataset shape
    with h5py.File(str(data_cfg.path), "r", swmr=True) as f:
        n_members_total = int(f[fields[0]].shape[0])
        n_times = int(f[fields[0]].shape[1])
        input_d = int(f[fields[0]].shape[2])
    # Member shard range (parallel tokenization). Backward compatible: defaults
    # to the full member set.
    m_start = max(0, int(args.member_start))
    m_end = n_members_total if args.member_end is None else min(int(args.member_end), n_members_total)
    if args.max_members is not None:
        m_end = min(m_end, m_start + int(args.max_members))
    shard_members = list(range(m_start, m_end))
    n_members = len(shard_members)
    if n_members <= 0:
        raise ValueError(f"Empty member shard [{m_start}, {m_end})")
    print(f"[tokenize] source members={n_members_total}; this shard = [{m_start}, {m_end}) "
          f"-> {n_members} members, times={n_times}, grid={input_d}^3")

    # Original train/val/test split for metadata.
    # Must honour the data config's split_mode: a contiguous-split dataset
    # (e.g. Taylor-Green, train = first n_train_members) recorded with the
    # random splitter would tell a downstream model that held-out members were
    # trained on, and vice versa.
    split_mode = str(getattr(data_cfg, "split_mode", "random")).lower()
    if split_mode == "contiguous":
        train_m, val_m, test_m = _split_members_contiguous(
            n_members_total, int(getattr(data_cfg, "n_train_members", n_members_total))
        )
    else:
        train_m, val_m, test_m = _split_members(
            n_members_total,
            float(getattr(data_cfg, "val_frac", 0.05)),
            float(getattr(data_cfg, "test_frac", 0.05)),
            int(getattr(data_cfg, "seed", 0)),
        )

    # Per-field normalization stats (baked into data_cfg)
    means_dict = {str(k): float(v) for k, v in dict(data_cfg.means).items()}
    stds_dict = {str(k): float(v) for k, v in dict(data_cfg.stds).items()}
    for f in fields:
        if f not in means_dict or f not in stds_dict:
            raise ValueError(f"Missing mean/std for field '{f}' in data config.")

    # Detect variant + figure out output streams
    variant, streams = detect_variant_and_streams(model_cfg)
    print(f"[tokenize] variant = {variant}, streams = "
          f"{[(s.name or '<single>', s.codebook_size, s.nc_dtype) for s in streams]}")

    # Build model + load checkpoint
    accelerator = Accelerator()
    sys_name = model_cfg.get("system_class", "FSQAE3DSystem")
    SystemClass = SYSTEM_REGISTRY[sys_name]
    print(f"[tokenize] using system {sys_name}")
    task = SystemClass(model_cfg)
    task.prepare_model(accelerator)
    load_checkpoint(task, Path(args.checkpoint), accelerator)
    use_ema = not args.no_ema
    task.eval()

    bottleneck = compute_bottleneck_shape(model_cfg, input_d)
    print(f"[tokenize] bottleneck shape per token grid = {bottleneck}")

    # ── Create output NetCDF file ───────────────────────────────────────────
    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()

    ds = nc.Dataset(str(out_path), "w", format="NETCDF4")

    ds.createDimension("member", n_members)
    ds.createDimension("time", n_times)
    ds.createDimension("tx", bottleneck[0])
    ds.createDimension("ty", bottleneck[1])
    ds.createDimension("tz", bottleneck[2])

    member_var = ds.createVariable("member", "i4", ("member",))
    time_var = ds.createVariable("time", "f4", ("time",))
    member_var[:] = np.asarray(shard_members, dtype=np.int32)  # global member ids
    time_var[:] = np.arange(n_times, dtype=np.float32)

    # Token variables: one per (field, stream)
    chunk = (1, 1, *bottleneck)
    # Map: (field, stream_idx) → nc.Variable
    token_vars: dict[tuple[str, int], nc.Variable] = {}
    for fname in fields:
        for s_idx, spec in enumerate(streams):
            varname = f"tokens_{fname}" if spec.name == "" else f"tokens_{fname}_{spec.name}"
            v = ds.createVariable(
                varname,
                spec.nc_dtype,
                ("member", "time", "tx", "ty", "tz"),
                zlib=True, complevel=4, shuffle=True,
                chunksizes=chunk,
            )
            label = "FSQ tokens" if spec.name == "" else f"FSQ {spec.name} tokens"
            v.long_name = f"{label} for {fname}"
            v.normalization_mean = means_dict[fname]
            v.normalization_std = stds_dict[fname]
            v.codebook_size = spec.codebook_size
            v.fsq_levels = ",".join(str(x) for x in spec.levels)
            token_vars[(fname, s_idx)] = v

    # Global attributes
    ds.variant = variant
    ds.system_class = sys_name
    ds.fields = ",".join(fields)
    ds.downsample_factor = int(np.prod(
        [int(x) for x in model_cfg.tokenizer_hyperparameters.vae_hyperparameters.down_factors]
    ))
    ds.source_dataset = str(data_cfg.path)
    ds.checkpoint = str(args.checkpoint)
    ds.experiment_name = str(model_cfg.training_hyperparameters.experiment_name)
    ds.creation_time = datetime.now().isoformat(timespec="seconds")
    ds.input_grid = input_d
    ds.bottleneck_grid = bottleneck[0]
    ds.model_config = OmegaConf.to_yaml(model_cfg.tokenizer_hyperparameters)
    ds.split_mode = split_mode
    ds.train_members = ",".join(str(int(m)) for m in train_m)
    ds.val_members = ",".join(str(int(m)) for m in val_m)
    ds.test_members = ",".join(str(int(m)) for m in test_m)

    # Per-stream summary attrs
    for s_idx, spec in enumerate(streams):
        prefix = f"stream{s_idx}"
        ds.setncattr(f"{prefix}_name", spec.name or "tokens")
        ds.setncattr(f"{prefix}_codebook_size", spec.codebook_size)
        ds.setncattr(f"{prefix}_fsq_levels", ",".join(str(x) for x in spec.levels))

    for fname in fields:
        ds.setncattr(f"mean_{fname}", means_dict[fname])
        ds.setncattr(f"std_{fname}", stds_dict[fname])

    # ── Iterate the dataset, encode in batches, stream to disk ──────────────
    src = CEU3DPerFieldDataset(
        path=str(data_cfg.path),
        member_indices=shard_members,
        time_indices=range(n_times),
        fields=fields,
        means=means_dict,
        stds=stds_dict,
        max_samples=None,
        seed=0,
    )
    loader = DataLoader(
        src,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
        persistent_workers=(args.num_workers > 0),
    )
    total = len(src)
    print(f"[tokenize] total samples to encode = {total:,}")

    # bf16 autocast → Flash SDPA backend (needed for the 2x model's 32^3 mid attn)
    use_amp = (accelerator.device.type == "cuda")
    amp_dtype = torch.bfloat16

    # Ask explicitly for the memory-efficient / flash backends. Autocast alone is
    # NOT enough: if SDPA rejects the shapes for both fused kernels it silently
    # falls back to the MATH backend, which materialises the full n x n score
    # matrix. For the 2x model n = 32^3 = 32768, so that is
    # batch * 32768^2 * 4 B = 16 GiB at batch 4 - an instant OOM on a 24 GB card.
    # Listing MATH last keeps it as a correctness fallback on hardware where
    # neither fused kernel is available.
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        sdpa_ctx = lambda: sdpa_kernel(
            [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.MATH]
        )
    except ImportError:  # older torch
        import contextlib
        sdpa_ctx = contextlib.nullcontext

    t0 = time.time()
    n_done = 0
    encode_ctx = task.ema.average_parameters() if use_ema else torch.no_grad()
    with torch.no_grad(), encode_ctx:
        for batch in loader:
            x = batch["field_variables_in"].to(accelerator.device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp), sdpa_ctx():
                _, _, tokens, _ = task.model(x, mode="encode")

            # Normalize to a list[Tensor] regardless of variant
            tokens_list = list(tokens) if isinstance(tokens, (list, tuple)) else [tokens]
            assert len(tokens_list) == len(streams), (
                f"system returned {len(tokens_list)} token streams, "
                f"but the registry expects {len(streams)}"
            )

            B = x.shape[0]
            start = n_done
            # Pre-convert each stream to its target numpy dtype once per batch
            tokens_np = [
                t.detach().to("cpu").numpy().astype(spec.np_dtype, copy=False)
                for t, spec in zip(tokens_list, streams)
            ]

            for b in range(B):
                global_idx = start + b
                m = int(src._members[global_idx])
                local_m = m - m_start  # row in this shard's member dimension
                t_i = int(src._times[global_idx])
                f_idx = int(src._field_pos[global_idx])
                fname = fields[f_idx]
                for s_idx, t_np in enumerate(tokens_np):
                    token_vars[(fname, s_idx)][local_m, t_i, :, :, :] = t_np[b]

            n_done += B
            if n_done % (args.batch_size * 20) == 0 or n_done == total:
                elapsed = time.time() - t0
                rate = n_done / max(elapsed, 1e-6)
                eta = (total - n_done) / max(rate, 1e-6)
                print(
                    f"[tokenize] {n_done:>8d} / {total:,} ({100*n_done/total:5.1f}%) "
                    f"| {rate:6.1f} samples/s | ETA {eta/60:5.1f} min",
                    flush=True,
                )

    ds.close()
    total_time = time.time() - t0
    print(f"[tokenize] done in {total_time/60:.1f} min — wrote {out_path} "
          f"({out_path.stat().st_size / 2**30:.2f} GiB)")

    # Sidecar JSON for quick programmatic inspection
    meta = {
        "out_path": str(out_path),
        "variant": variant,
        "system_class": sys_name,
        "checkpoint": str(args.checkpoint),
        "config": args.config,
        "data_config": args.data,
        "n_members": n_members,
        "n_times": n_times,
        "fields": fields,
        "bottleneck": list(bottleneck),
        "streams": [
            {"name": s.name or "tokens", "codebook_size": s.codebook_size,
             "fsq_levels": s.levels, "nc_dtype": s.nc_dtype}
            for s in streams
        ],
        "elapsed_min": total_time / 60.0,
        "size_GiB": out_path.stat().st_size / 2**30,
        "means": means_dict,
        "stds": stds_dict,
    }
    with open(str(out_path) + ".meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[tokenize] wrote {out_path}.meta.json")


if __name__ == "__main__":
    main()
