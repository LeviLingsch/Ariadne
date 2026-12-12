#!/usr/bin/env python
"""Decoded points of the level-set and height-field FLOORS for surface renders (scripts/joint/geometry_surface_render.py
--header levelset), 16 Oct 2026. CPU only.

Re-decodes configurations of the exact-floor studies with their own functions (scripts/joint/levelset_geometry.py,
heightfield_geometry.py; nothing re-implemented), one results directory per column, each with <run>_<tag>.npz
(X = decoded points) and <run>.json (rows in geometry_codec.py's layout + the counts the render header prints):
  hf_floor     the height field, exact 3 x 3 bilinear (heightfield_geometry.run_config, 8-bit normals, domain boxes for
               split patches) at --hf-nmax;
  ls_signed    the level set's best SIGNED floor at --ls-nmax: the k = 4 configuration (interpolant, sampled / fitted
               values, decoder) with the lowest accuracy in the level-set study's results (--ls-dir), non-quantised,
               unsplit;
  ls_unsigned  the best UNSIGNED floor (route A's field s = d^2 / 2) at --ls-nmax, chosen the same way.
The defaults put both representations at about the same bits per point: the level set needs no normal and no split
boxes, so its 32-point leaves cost about what the height field's 64-point patches cost. The level-set accuracy of each
re-decode is checked against the study's stored row. Points are uniformly subsampled to at most --max-points (CRM
decodes about 10 M samples; the render interpolates the deviation over the true surface and needs far fewer).

  python scripts/joint/levelset_render_points.py --out $SCRATCH/ariadne/levelset/render_pts
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

from ariadne.joint.format import JointDataset                                       # noqa: E402
from ariadne.joint.registry import load_registry                                    # noqa: E402


def load_module(name, path):
    if name in sys.modules:
        return sys.modules[name]
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


LG = load_module("levelset_geometry", HERE / "levelset_geometry.py")
HG, GC = LG.HF, LG.GC
TAG = "LS"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def best_row(rows, n_max, field, k=None):
    rr = [r for r in rows if r.get("rep") == "levelset" and r.get("n_max") == n_max and r["field"] == field
          and "q" not in r["values"] and not r.get("split") and (k is None or r["k"] == k)
          and np.isfinite(r["accuracy"]["mean"])]
    return min(rr, key=lambda r: r["accuracy"]["mean"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="superwing_507,drivaernet_76,nasa_crm_22")
    ap.add_argument("--hf-nmax", type=int, default=64)
    ap.add_argument("--ls-nmax", type=int, default=32)
    ap.add_argument("--ls-dir", default=None, help="level-set study results (default $SCRATCH/ariadne/levelset)")
    ap.add_argument("--max-points", type=int, default=2_000_000)
    ap.add_argument("--joint-root", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lsd = Path(a.ls_dir or Path(os.environ.get("SCRATCH", "/path/to/scratch")) / "ariadne" / "levelset")
    out = Path(a.out)
    rng = np.random.default_rng(0)
    reg = load_registry()
    for run in a.runs.split(","):
        ds, item = run.rsplit("_", 1)
        item = int(item)
        d = JointDataset(ds, root=a.joint_root)
        geo = d.geometry("test", item)
        P = np.asarray(geo.points, np.float64)
        ext, lo = float(geo.extent), P.min(0)
        N, _ = GC.source_normals(ds, item, P)
        N = N * np.sign(np.sum(((P - P.mean(0)) * N).sum(1)))                 # levelset_geometry.main's convention
        tP = cKDTree(P)
        sbar = float(np.median(tP.query(P, 2, workers=-1)[0][:, 1]))
        base_div = (reg[ds].get("patch") or {}).get("base_div", 8)
        log(f"{run}: {len(P):,} points, sbar {sbar:.4g}")
        cols = []
        # height-field floor
        lc = d.cache("test", item, a.hf_nmax, 0)
        r, X = HG.run_config(P, N, lc, sbar, base_div, lo, ext, HG.Model("bilinear3"), 8, 70.0, False,
                             keep_samples=True)
        hf_tok = r["patches"] * HG.TOKEN_BITS
        cols.append(("hf_floor", X, dict(rep="heightfield", codec="height field, exact 3x3", n_max=a.hf_nmax,
                                         leaves=r["leaves"], patches=r["patches"], split_leaves=r["split_leaves"],
                                         tree_bits=r["tree_bits_per_point"] * len(P), normal_bits=r["patches"] * 8.0,
                                         token_bits=float(hf_tok), split_bits=r["extra_bits_per_point"] * len(P),
                                         bits_per_point=r["bits_per_point"], accuracy=r["accuracy"]["mean"],
                                         spurious_frac=r["spurious_frac"])))
        # level-set floors
        stored = json.loads((lsd / f"main_{run}_n{a.ls_nmax}" / f"{run}.json").read_text())["rows"]
        lc = d.cache("test", item, a.ls_nmax, 0)
        center, half, own, two = LG.leaf_info(lc, N, len(P), 70.0)
        field = LG.Field(P, N, sbar, tP)
        fs = {}
        for name, row in (("ls_signed", best_row(stored, a.ls_nmax, "signed", 4)),
                          ("ls_unsigned", best_row(stored, a.ls_nmax, "unsigned"))):
            t0 = time.time()
            kind, k, interp, vals, dec = row["field"], row["k"], row["interp"], row["values"], row["decode"]
            C = LG.sample_values(field, center, half, k, kind)
            if vals == "fit":
                if kind not in fs:
                    fs[kind] = LG.fit_samples(P, N, field, own, center, half, kind)
                C = LG.fit_values(fs[kind], C, k, interp)
            Xr, _ = LG.decode(C, k, interp, kind, dec, center, half, sbar, 0.75, 32)
            X = LG.thin(Xr, lo, sbar)
            sc = LG.score(X, P, N, tP, sbar, two[own])
            log(f"  {name}: {row['tag']} acc {sc['accuracy']['mean']:.4f} (stored {row['accuracy']['mean']:.4f}), "
                f"{len(X):,} samples (stored {row['samples']:,}) ({time.time() - t0:.0f} s)")
            cols.append((name, X, dict(rep="levelset", codec=f"level set, {kind}", config=row["tag"], n_max=a.ls_nmax,
                                       leaves=row["leaves"], tree_bits=row["tree_bits_per_point"] * len(P),
                                       token_bits=row["token_bits_per_point"] * len(P),
                                       bits_per_point=row["bits_per_point"], accuracy=sc["accuracy"]["mean"],
                                       spurious_frac=sc["spurious_frac"], stored_accuracy=row["accuracy"]["mean"])))
        for name, X, info in cols:
            row = dict(info, tag=TAG, accuracy_D2=dict(mean=info["accuracy"]), samples=int(len(X)))
            if len(X) > a.max_points:
                X = X[np.sort(rng.choice(len(X), a.max_points, replace=False))]
            row["saved_points"] = int(len(X))
            od = out / name
            od.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(od / f"{run}_{TAG}.npz", X=X.astype(np.float32))
            (od / f"{run}.json").write_text(json.dumps(dict(run=run, n_points=len(P), sbar=sbar, rows=[row]), indent=1))
            log(f"  {name:12s} {row['bits_per_point']:.3f} b/pt | accuracy {row['accuracy']:.3f} | spurious "
                f"{100 * row['spurious_frac']:.2f}% | {row['samples']:,} points, saved {len(X):,}")


if __name__ == "__main__":
    main()
