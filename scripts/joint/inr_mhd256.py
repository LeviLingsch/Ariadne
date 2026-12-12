#!/usr/bin/env python
"""SIREN (COIN) on the 256^3 The Well MHD_256 test snapshot at Ariadne's bits (renders/inr_baseline, user request
5 Nov 2026). The INR baseline's SIREN (inr_baseline.py: BatchedSiren, fit_siren, the metric-matched L1 loss, fp16 and
fp16 + fp32-first-layer storage) on the snapshot that renders/mhd_large tokenizes zero-shot (mhd_large.py).

One fit per (rate, step budget, learning-rate factor), all 16.8M points of the snapshot, --batch-points random points
per step. Rate: the largest width whose fp16 bits (+ the bounding box) fit Ariadne's bits at 2^3 / 4^3 / 8^3 blocks
(23 bits per token, 7 fields; for 3^3 / 5^3 the tokens of the grid wrapped to
the next multiple of the block, as mhd256_blocks.py stores them). Learning rate: --lr x min(1, --w-ref / width) x factor; --w-ref = the 64^3 MHD's tuned
width at its main rate (402: its 2^3 bits equal 8^3 here). Every --lr-factors value is fitted at the smallest budget;
the larger budgets use the best of them (--pick-best). Values: the fields' z-scores with mhd_large's calibration
constants (codec.json, the values Ariadne sees). Metric: mhd_large's (relative L1 per field over the whole snapshot,
mean over the 7 fields). -> one jsonl row per fit (resumable).

  python scripts/joint/inr_mhd256.py --data $RAW/MHD_256_test_Ma_2_Ms_2_t090.h5 --codec $MHD/run/codec.json \
      --rates b4,b8 --budgets 4000,16000 --lr-factors 0.5,1,2 --out $R/runs/mhd256/main.jsonl
"""
from __future__ import annotations

import argparse
import json
import socket
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TOKEN_BITS = 23


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="mhd_large.py download output (.h5)")
    ap.add_argument("--codec", required=True, help="mhd_large.py calib output (codec.json)")
    ap.add_argument("--rates", default="b2,b4,b8", help="Ariadne block sizes to match: b2 ... b8")
    ap.add_argument("--budgets", default="4000,16000")
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--w-ref", type=int, default=402)
    ap.add_argument("--lr-factors", default="1")
    ap.add_argument("--pick-best", action="store_true", help="larger budgets: only the best factor of the smallest")
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--w0", type=float, default=30.0)
    ap.add_argument("--batch-points", type=int, default=65536)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sub", type=int, default=0, help="smoke test: the first sub^3 corner only")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import torch
    IB = load("inr_baseline", HERE / "inr_baseline.py")
    ML = load("mhd_large", HERE / "mhd_large.py")
    dev = torch.device("cuda")
    x, meta = ML.read_snapshot(a.data, sub=a.sub)
    codec, _ = ML.load_codec(a.codec)
    fields = ML.FIELDS
    G = int(x[fields[0]].shape[0])
    X = np.stack([x[f].reshape(-1) for f in fields], 1)                    # (N, 7) physical, (x, y, z) C order
    del x
    N = X.shape[0]
    ax = np.arange(G, dtype=np.float32)
    pts = np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)
    u, _ = IB.norm_coords(pts, "bbox")
    del pts
    item = dict(u=u, y=codec.forward_fields(fields, X, axis=1), x=X.astype(np.float64),
                valid=np.ones(len(fields), bool))
    fs = IB.FieldSet(torch, dev, [item], codec, fields)
    del item, u, X
    Siren = IB.make_siren_class(torch)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["rate"], r["steps"], r["lr_factor"]): r for r in IB.read_jsonl(out)} if out.exists() else {}
    budgets = sorted(int(s) for s in a.budgets.split(","))
    factors = [float(s) for s in a.lr_factors.split(",")]
    IB.log(f"[mhd256] {G}^3 x {len(fields)} fields on {IB.gpu_name()}; rates {a.rates}, budgets {budgets}, "
           f"lr factors {factors}{' (pick best)' if a.pick_best else ''}")
    for rate in a.rates.split(","):
        blk = int(rate[1:])
        target = TOKEN_BITS * (-(-G // blk)) ** 3 * len(fields)        # 3^3 / 5^3: the wrapped grid's tokens
        w = IB.width_for_bits(target, 3, a.depth, len(fields), "fp16", "bbox")
        lr0 = a.lr * min(1.0, a.w_ref / w)
        best_f = None
        for S in budgets:
            fac = factors if (S == budgets[0] or not a.pick_best) else [best_f]
            for f in fac:
                key = (rate, S, f)
                if key in done:
                    continue
                r = IB.fit_siren(torch, Siren, fs, (w, a.depth), S, lr0 * f, "l1m", a.batch_points, a.seed,
                                 storages=("fp16", "fp16f"), w0=a.w0)
                row = dict(dataset="well_mhd256", snapshot=Path(a.data).name, grid=G, rate=rate, block=blk, steps=S,
                           lr_factor=f, lr=lr0 * f, width=w, depth=a.depth, w0=a.w0, batch_points=a.batch_points,
                           params=IB.siren_params(3, w, a.depth, len(fields)), target_bits=target,
                           bits={st: IB.siren_bits(3, w, a.depth, len(fields), st, "bbox") for st in ("fp16", "fp16f")},
                           points=N, fields=fields, t_fit=r["t_fit"], loss=r["loss"], err={}, meta=dict(
                               gpu=IB.gpu_name(), host=socket.gethostname(), created=time.strftime("%Y-%m-%dT%H:%M:%S"),
                               script=f"inr_mhd256.py (inr_baseline.py md5 {IB.md5_self()})"))
                for st in ("fp16", "fp16f"):
                    e, t = r[st]["abs_err"][0], r[st]["abs_true"][0]
                    per = {fl: 100.0 * ee / tt for fl, ee, tt in zip(fields, e, t)}
                    row["err"][st] = dict(abs_err=e, abs_true=t, per_field=per, mean_relL1=float(np.mean(list(per.values()))),
                                          t_decode=r[st]["t_decode"], bpp=row["bits"][st] / (N * len(fields)))
                IB.append_jsonl(out, row)
                done[key] = row
                IB.log(f"[mhd256] {rate} w{w} {S} steps lr x{f:g}: fp16 {row['err']['fp16']['mean_relL1']:.3f} %, "
                       f"fp16f {row['err']['fp16f']['mean_relL1']:.3f} % ({r['t_fit']:.0f} s)")
            if S == budgets[0]:
                cand = [done[(rate, S, f)] for f in factors if (rate, S, f) in done]
                best_f = min(cand, key=lambda q: q["err"]["fp16f"]["mean_relL1"])["lr_factor"]


def load(name, path):
    import importlib.util
    import sys
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


if __name__ == "__main__":
    main()
