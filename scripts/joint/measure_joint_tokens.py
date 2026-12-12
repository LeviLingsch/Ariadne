#!/usr/bin/env python
"""Measure tokens per item / field for every dataset of the joint registry (phaedra-joint-v1 caches).

Points datasets: tokens = number of leaves of the cached patch tree (cache/n{n_max}_p0/leaf_ptr), counted per
item of the chosen split (default: test), for every cached n_max. Each field of an item is tokenized
independently on the same tree, so tokens / field = leaves / item. Points / item = the geometry's point count.
Grid datasets: tokens / field = prod(grid_shape) / prod(block), with the block of the data type (2D 4x4,
3D 2^3, as in the registry section headers); nothing is read but the manifest.

Only small index arrays are read (leaf_ptr, geom_pt_ptr, geom ids), never values or points, so this is light
enough for a login node (a few MB per dataset).

    python scripts/joint/measure_joint_tokens.py [--split test] [--out renders/results_report/joint_tokens.json]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from ariadne.joint.format import JointDataset, default_root  # noqa: E402
from ariadne.joint.registry import load_registry  # noqa: E402

GRID_BLOCK = {"grid2d": (4, 4), "grid3d": (2, 2, 2)}


def stats(a):
    a = np.asarray(a, np.float64)
    return dict(mean=float(a.mean()), median=float(np.median(a)), min=float(a.min()), max=float(a.max()), n=int(a.size))


def measure_points(ds, split, n_max_list):
    n = ds.n_items(split)
    pts, toks = [], {int(m): [] for m in n_max_list}
    missing = set()
    for i in range(n):
        g, r, _ = ds._geom_file(split, i)
        pp = g["geom_pt_ptr"]
        pts.append(int(pp[r + 1] - pp[r]))
        for m in toks:
            grp = f"cache/n{m}_p0/leaf_ptr"
            if grp not in g:
                missing.add(m)
                continue
            lp = g[grp]
            toks[m].append(int(lp[r + 1] - lp[r]))
    out = dict(n_items=n, points_per_item=stats(pts), tokens_per_field={})
    for m, t in toks.items():
        if m in missing or not t:
            out["tokens_per_field"][f"n{m}"] = None
            continue
        s = stats(t)
        s["points_per_token"] = float(np.sum(pts) / np.sum(t))
        out["tokens_per_field"][f"n{m}"] = s
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--root", default=None, help="joint_cache root (default $SCRATCH/ariadne/joint_cache)")
    ap.add_argument("--out", default=str(REPO / "renders/results_report/joint_tokens.json"))
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    reg = load_registry()
    root = Path(args.root) if args.root else default_root()
    res = dict(meta=dict(split=args.split, root=str(root), registry=str(reg.path),
                         generated=time.strftime("%Y-%m-%dT%H:%M:%S"), grid_block={k: list(v) for k, v in GRID_BLOCK.items()},
                         rule_points="tokens/field = leaves of cache/n{n_max}_p0 per item (fields share the tree)",
                         rule_grid="tokens/field = prod(grid_shape) / prod(block)"),
               datasets={})
    for name in reg.names():
        if args.only and name not in args.only:
            continue
        e = reg.datasets[name]
        t0 = time.time()
        rec = dict(type=e["type"], role=e["role"], kind=e["kind"], fields=list(e.get("fields", [])))
        try:
            ds = JointDataset(name, root=root)
        except FileNotFoundError as err:
            rec["error"] = str(err)
            res["datasets"][name] = rec
            print(f"[{name}] MISSING: {err}", flush=True)
            continue
        man = ds.manifest
        rec["splits"] = {sp: int(r["n_items"]) for sp, r in man["splits"].items()}
        rec["finalized"] = man.get("finalized")
        split = args.split if args.split in man["splits"] else sorted(man["splits"])[0]
        rec["split"] = split
        if ds.kind == "grid":
            g = [int(x) for x in man["grid_shape"]]
            b = GRID_BLOCK[e["type"]]
            rec.update(grid_shape=g, block=list(b), points_per_item=float(np.prod(g)),
                       tokens_per_field={"block": dict(mean=float(np.prod(g) // np.prod(b)), min=float(np.prod(g) // np.prod(b)),
                                                       max=float(np.prod(g) // np.prod(b)), median=float(np.prod(g) // np.prod(b)),
                                                       points_per_token=float(np.prod(b)))})
        else:
            nm = man["patch"]["n_max"]
            rec.update(measure_points(ds, split, nm))
            rec["n_max_cached"] = list(nm)
            rec["base_div"] = man["patch"]["base_div"]
        rec["seconds"] = time.time() - t0
        res["datasets"][name] = rec
        tpf = rec.get("tokens_per_field", {})
        print(f"[{name}] {split}: " + ", ".join(f"{k} {v['mean']:.0f}" for k, v in tpf.items() if v) +
              f"  ({rec['seconds']:.1f}s)", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
