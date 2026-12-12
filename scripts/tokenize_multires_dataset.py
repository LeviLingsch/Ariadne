"""
Tokenize a dataset with a trained multi-resolution Phaedra tokenizer
(`PhaedraMultiRes3DSystem`), writing BOTH the fine (32^3) and coarse (8^3)
token streams to a single self-describing NetCDF file.

Per field, four integer token grids are written:

    tokens_<field>_fine_morph  (member, time, tx,  ty,  tz)    # 32^3, 8640-way
    tokens_<field>_fine_amp    (member, time, tx,  ty,  tz)    # 32^3, 1024-way
    tokens_<field>_coarse_morph(member, time, ctx, cty, ctz)   #  8^3, 8640-way
    tokens_<field>_coarse_amp  (member, time, ctx, cty, ctz)   #  8^3, 1024-way

The fine streams are identical to what the frozen fine tokenizer produces; the
coarse streams are the new low-resolution summary of the amplitude. Both share
the same FSQ vocabularies, so a downstream low-res -> high-res experiment maps
8^3 tokens onto 32^3 tokens in one code space.

Usage
-----
source setup_env.sh
python scripts/tokenize_multires_dataset.py \
    --config ariadne/configs/model_ae_phaedra_multires_3d_2x_ieushear.yaml \
    --data   ariadne/configs/data_3d_ieu_shear.yaml \
    --checkpoint /path/to/home/ariadne/AE/Phaedra_MultiRes_2x_IEUShear/checkpoints/ariadne_MultiRes_2x_IEUShear_39750 \
    --out_path  /path/to/home/ariadne/tokens/tokens_multires_ieushear_2x.nc \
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
)
from ariadne.systems import SYSTEM_REGISTRY


@dataclass
class MRStream:
    name: str            # e.g. "fine_morph"
    level: str           # "fine" | "coarse"
    kind: str            # "morph" | "amp"
    codebook_size: int
    grid: int            # spatial edge for this stream (32 fine, 8 coarse)
    nc_dtype: str
    np_dtype: type


def best_int_dtype(codebook_size: int) -> tuple[str, type]:
    if codebook_size <= 128:
        return "i1", np.int8
    if codebook_size <= 32_768:
        return "i2", np.int16
    return "i4", np.int32


def load_checkpoint(task, ckpt_dir: Path, accelerator: Accelerator):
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out_path", required=True)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--max_members", type=int, default=None)
    p.add_argument("--no_ema", action="store_true")
    args = p.parse_args()

    model_cfg = OmegaConf.load(args.config)
    data_cfg = OmegaConf.load(args.data)
    fields = list(getattr(data_cfg, "fields", list(DEFAULT_FIELDS)))

    sys_name = model_cfg.get("system_class")
    if sys_name != "PhaedraMultiRes3DSystem":
        raise ValueError(
            f"This script is for the multi-res tokenizer; got system_class={sys_name}. "
            "Use scripts/tokenize_dataset.py for single-resolution models."
        )

    # Source dataset shape
    with h5py.File(str(data_cfg.path), "r", swmr=True) as f:
        n_members_total = int(f[fields[0]].shape[0])
        n_times = int(f[fields[0]].shape[1])
        input_d = int(f[fields[0]].shape[2])
    n_members = n_members_total if args.max_members is None else min(args.max_members, n_members_total)
    shard_members = list(range(n_members))
    print(f"[mr-tokenize] members={n_members_total} (using {n_members}), times={n_times}, grid={input_d}^3")

    train_m, val_m, test_m = _split_members(
        n_members_total,
        float(getattr(data_cfg, "val_frac", 0.05)),
        float(getattr(data_cfg, "test_frac", 0.05)),
        int(getattr(data_cfg, "seed", 0)),
    )

    means_dict = {str(k): float(v) for k, v in dict(data_cfg.means).items()}
    stds_dict = {str(k): float(v) for k, v in dict(data_cfg.stds).items()}

    # Build model + load checkpoint
    accelerator = Accelerator()
    task = SYSTEM_REGISTRY[sys_name](model_cfg)
    task.prepare_model(accelerator)
    load_checkpoint(task, Path(args.checkpoint), accelerator)
    use_ema = not args.no_ema
    task.eval()

    model = accelerator.unwrap_model(task.model)
    fine_grid = int(model.fine_bottleneck)      # 32
    coarse_grid = int(model.coarse_bottleneck)  # 8
    morph_cb = int(model.quantizer.codebook_size)
    amp_cb = int(model.approximate_continuous.codebook_size)
    morph_nc, morph_np = best_int_dtype(morph_cb)
    amp_nc, amp_np = best_int_dtype(amp_cb)

    streams = [
        MRStream("fine_morph", "fine", "morph", morph_cb, fine_grid, morph_nc, morph_np),
        MRStream("fine_amp", "fine", "amp", amp_cb, fine_grid, amp_nc, amp_np),
        MRStream("coarse_morph", "coarse", "morph", morph_cb, coarse_grid, morph_nc, morph_np),
        MRStream("coarse_amp", "coarse", "amp", amp_cb, coarse_grid, amp_nc, amp_np),
    ]
    print(f"[mr-tokenize] fine grid={fine_grid}^3, coarse grid={coarse_grid}^3, "
          f"morph cb={morph_cb}, amp cb={amp_cb}")

    # ── Create output NetCDF ─────────────────────────────────────────────────
    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()
    ds = nc.Dataset(str(out_path), "w", format="NETCDF4")

    ds.createDimension("member", n_members)
    ds.createDimension("time", n_times)
    # Fine + coarse spatial dims
    ds.createDimension("tx", fine_grid)
    ds.createDimension("ty", fine_grid)
    ds.createDimension("tz", fine_grid)
    ds.createDimension("ctx", coarse_grid)
    ds.createDimension("cty", coarse_grid)
    ds.createDimension("ctz", coarse_grid)

    member_var = ds.createVariable("member", "i4", ("member",))
    time_var = ds.createVariable("time", "f4", ("time",))
    member_var[:] = np.asarray(shard_members, dtype=np.int32)
    time_var[:] = np.arange(n_times, dtype=np.float32)

    token_vars: dict[tuple[str, str], nc.Variable] = {}
    for fname in fields:
        for s in streams:
            dims = ("member", "time", "tx", "ty", "tz") if s.level == "fine" \
                else ("member", "time", "ctx", "cty", "ctz")
            chunk = (1, 1, s.grid, s.grid, s.grid)
            v = ds.createVariable(
                f"tokens_{fname}_{s.name}",
                s.nc_dtype, dims,
                zlib=True, complevel=4, shuffle=True, chunksizes=chunk,
            )
            v.long_name = f"{s.level} {s.kind} FSQ tokens for {fname}"
            v.level = s.level
            v.kind = s.kind
            v.grid = s.grid
            v.codebook_size = s.codebook_size
            v.normalization_mean = means_dict[fname]
            v.normalization_std = stds_dict[fname]
            token_vars[(fname, s.name)] = v

    # Global attrs
    ds.variant = "phaedra_multires"
    ds.system_class = sys_name
    ds.fields = ",".join(fields)
    ds.fine_grid = fine_grid
    ds.coarse_grid = coarse_grid
    ds.morph_codebook_size = morph_cb
    ds.amp_codebook_size = amp_cb
    ds.source_dataset = str(data_cfg.path)
    ds.checkpoint = str(args.checkpoint)
    ds.experiment_name = str(model_cfg.training_hyperparameters.experiment_name)
    ds.creation_time = datetime.now().isoformat(timespec="seconds")
    ds.input_grid = input_d
    ds.model_config = OmegaConf.to_yaml(model_cfg.tokenizer_hyperparameters)
    ds.train_members = ",".join(str(int(m)) for m in train_m)
    ds.val_members = ",".join(str(int(m)) for m in val_m)
    ds.test_members = ",".join(str(int(m)) for m in test_m)
    for fname in fields:
        ds.setncattr(f"mean_{fname}", means_dict[fname])
        ds.setncattr(f"std_{fname}", stds_dict[fname])

    # ── Encode loop ──────────────────────────────────────────────────────────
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
        src, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True, drop_last=False,
        persistent_workers=(args.num_workers > 0),
    )
    total = len(src)
    print(f"[mr-tokenize] total samples to encode = {total:,}")

    use_amp = (accelerator.device.type == "cuda")
    t0 = time.time()
    n_done = 0
    encode_ctx = task.ema.average_parameters() if use_ema else torch.no_grad()
    with torch.no_grad(), encode_ctx:
        for batch in loader:
            x = batch["field_variables_in"].to(accelerator.device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = model(x, mode="encode")

            fine_morph, fine_amp = out["fine_tokens"]
            coarse_morph, coarse_amp = out["coarse_tokens"]
            stream_np = {
                "fine_morph": fine_morph.detach().to("cpu").numpy().astype(morph_np, copy=False),
                "fine_amp": fine_amp.detach().to("cpu").numpy().astype(amp_np, copy=False),
                "coarse_morph": coarse_morph.detach().to("cpu").numpy().astype(morph_np, copy=False),
                "coarse_amp": coarse_amp.detach().to("cpu").numpy().astype(amp_np, copy=False),
            }

            B = x.shape[0]
            start = n_done
            for b in range(B):
                gi = start + b
                m = int(src._members[gi])
                t_i = int(src._times[gi])
                fname = fields[int(src._field_pos[gi])]
                for s in streams:
                    token_vars[(fname, s.name)][m, t_i, :, :, :] = stream_np[s.name][b]

            n_done += B
            if n_done % (args.batch_size * 20) == 0 or n_done == total:
                elapsed = time.time() - t0
                rate = n_done / max(elapsed, 1e-6)
                eta = (total - n_done) / max(rate, 1e-6)
                print(f"[mr-tokenize] {n_done:>8d} / {total:,} ({100*n_done/total:5.1f}%) "
                      f"| {rate:6.1f} samples/s | ETA {eta/60:5.1f} min", flush=True)

    ds.close()
    total_time = time.time() - t0
    print(f"[mr-tokenize] done in {total_time/60:.1f} min — wrote {out_path} "
          f"({out_path.stat().st_size / 2**30:.2f} GiB)")

    meta = {
        "out_path": str(out_path),
        "variant": "phaedra_multires",
        "system_class": sys_name,
        "checkpoint": str(args.checkpoint),
        "config": args.config,
        "data_config": args.data,
        "n_members": n_members,
        "n_times": n_times,
        "fields": fields,
        "fine_grid": fine_grid,
        "coarse_grid": coarse_grid,
        "morph_codebook_size": morph_cb,
        "amp_codebook_size": amp_cb,
        "elapsed_min": total_time / 60.0,
        "size_GiB": out_path.stat().st_size / 2**30,
        "means": means_dict,
        "stds": stds_dict,
    }
    with open(str(out_path) + ".meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[mr-tokenize] wrote {out_path}.meta.json")


if __name__ == "__main__":
    main()
