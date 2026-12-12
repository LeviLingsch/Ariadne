#!/usr/bin/env python
"""Matched information bottleneck for the GAOT-AE baseline (ariadne/joint/gaot_ae.py): per point dataset, Ariadne's
tokens per test sample and the GAOT lattice spacing h that spends the same number of 23-bit tokens.

  python scripts/joint/gaot_ae_budget.py --datasets airfrans,superwing --radius-ratio 1.04,1.5 \
      --out renders/gaot_ae/budget.json

Ariadne: one token per leaf per VALID field, leaves = the n_max 32 / phase 0 patch cache of the item (exactly what
eval_joint.py encodes), so tokens/sample = L x F_valid; mean over the whole test split. GAOT-AE: one token per occupied
lattice node for all fields jointly, so tokens/sample = occupied nodes. The coordinate normalisation (dataset bbox
centre, longest half side = 1, same scale on all axes) comes from up to --norm-items evenly spaced TRAIN items; h is set
by bisection so that the mean occupied count over --calib-items evenly spaced TEST items equals Ariadne's mean.
Both decoders receive the point positions, so neither the octree nor the lattice occupancy costs bits: bits / sample =
tokens x 23.00 on both sides.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from ariadne.joint.format import JointDataset, default_root, write_json_atomic
from ariadne.joint.gaot_ae import BITS_PER_TOKEN, occupied_count
from ariadne.joint.registry import load_registry


def evenly(n, k):
    return np.unique(np.linspace(0, n - 1, min(n, k)).round().astype(int)).tolist()


def coord_norm(ds, split="train", k=64):
    lo, hi = None, None
    for i in evenly(ds.n_items(split), k):
        p = np.asarray(ds.geometry(split, i).points, np.float64)
        a, b = p.min(0), p.max(0)
        lo = a if lo is None else np.minimum(lo, a)
        hi = b if hi is None else np.maximum(hi, b)
    center = (lo + hi) / 2
    scale = float((hi - lo).max() / 2)
    return center, scale, lo, hi


def ariadne_tokens(ds, split="test", n_max=32):
    """Per test item: leaves L (n32, phase 0), valid fields, points. Items sharing a geometry reuse its leaf count."""
    L, F, N = [], [], []
    seen = {}
    for i in range(ds.n_items(split)):
        h, j = ds.locate(split, i)
        gid = int(h["geom"][j])
        if gid not in seen:
            lc = ds.cache(split, i, n_max, 0)
            seen[gid] = (len(lc.count), int(np.asarray(lc.count).sum()))
        l, n = seen[gid]
        L.append(l); N.append(n); F.append(int(h["valid"][j].astype(bool).sum()))
    return np.asarray(L), np.asarray(F), np.asarray(N)


def calibrate(xs, target, ratio, iters=22):
    """Bisection on log h: mean occupied nodes over xs == target."""
    def occ(h):
        return float(np.mean([occupied_count(x, h, ratio * h) for x in xs]))
    lo, hi = 1e-4, 2.0
    for _ in range(iters):
        mid = math.sqrt(lo * hi)
        if occ(mid) > target:
            lo = mid
        else:
            hi = mid
    h = math.sqrt(lo * hi)
    return h, occ(h)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", default="role:train")
    ap.add_argument("--radius-ratio", default="1.04")
    ap.add_argument("--joint-root", default=os.environ.get("JOINT_LOCAL"))
    ap.add_argument("--norm-items", type=int, default=64)
    ap.add_argument("--calib-items", type=int, default=16)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root = args.joint_root or str(default_root())
    reg = load_registry()
    names = [n for n in reg.names(args.datasets) if reg[n]["kind"] == "points"]
    ratios = [float(r) for r in args.radius_ratio.split(",")]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    res = json.loads(out.read_text()) if out.exists() else {}
    for name in names:
        t0 = time.time()
        ds = JointDataset(name, root=root)
        center, scale, lo, hi = coord_norm(ds, "train", args.norm_items)
        L, Fv, N = ariadne_tokens(ds)
        tok = L * Fv
        target = float(tok.mean())
        xs = [torch.as_tensor((np.asarray(ds.geometry("test", i).points, np.float64) - center) / scale,
                              dtype=torch.float32, device=dev) for i in evenly(ds.n_items("test"), args.calib_items)]
        ext = (hi - lo) / scale
        rec = dict(dataset=name, type=reg[name]["type"], dim=ds.dim, fields=list(ds.fields), n_test=int(len(L)),
                   points_per_item=dict(mean=float(N.mean()), min=int(N.min()), max=int(N.max())),
                   ariadne=dict(n_max=32, leaves=dict(mean=float(L.mean()), min=int(L.min()), max=int(L.max())),
                                valid_fields_mean=float(Fv.mean()), tokens_per_sample=target,
                                bits_per_sample=target * BITS_PER_TOKEN),
                   norm=dict(center=center.tolist(), scale=scale, train_bbox_lo=lo.tolist(), train_bbox_hi=hi.tolist(),
                             normalised_extent=ext.tolist(), items=args.norm_items),
                   gaot={})
        for ratio in ratios:
            h, occ = calibrate(xs, target, ratio)
            grid = [int(math.floor(e / h)) + 1 for e in ext]
            rec["gaot"][f"{ratio:g}"] = dict(radius_ratio=ratio, h=h, radius=ratio * h, calib_items=len(xs),
                                             occupied_tokens_calib=occ, equivalent_grid=grid,
                                             full_grid_tokens=int(np.prod(grid)),
                                             occupancy=occ / float(np.prod(grid)))
        res[name] = rec
        write_json_atomic(out, res)
        g = rec["gaot"]
        print(f"[budget] {name:18s} L {L.mean():8.0f} x F {Fv.mean():.2f} = {target:9.0f} tokens/sample; "
              + "; ".join(f"r/h {k}: h {v['h']:.5f} grid {v['equivalent_grid']} occ {v['occupancy']:.3f}"
                          for k, v in g.items()) + f" ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
