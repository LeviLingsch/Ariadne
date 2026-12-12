#!/usr/bin/env python
"""Trailing-edge decode study (22 Oct 2026): why the EXACT field's decode errs at SuperWing's trailing edge, and which
decode change fixes it, on SuperWing test items at n_max 32.

The true surface is the item's structured grid (128 x 256 quads, wound outward by the stored normals; as
mesh_models_render.py --truth-tri). Within ~10 spacings of the trailing edge the wing is 0.5-2 spacings thick, while
decode_signed's Newton steps take central differences 0.25 x the leaf's half-size apart (1-3 spacings), straddling
both skins. Variants (levelset_codec.decode_signed): base (as the codec), fd_s (differences c sbar apart), bisect
(edge bisection, no gradient), each also on a 0.5-spacing lattice.
Methods: exact fields (distance to the grid surface / the field built from the points) and models (the previous CFD
model on the point field; the new recipe on the grid surface's distance). Errors are split by the distance to the
trailing edge (0-5 s, 5-15 s, rest).

  JOINT_REGISTRY=ariadne/joint/registry_new_shapes.yaml python scripts/joint/te_decode_study.py run --out <dir>
  python scripts/joint/te_decode_study.py report --out <dir>
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
AE = "/path/to/work/ariadne/AE"
METHODS = {                                           # label: (checkpoint or None, field)
    "exact_grid": (None, "grid"),
    "exact_points": (None, "points"),
    "cfd_prev": (f"{AE}/Ariadne_lsft_sdn3_k2_symthin/ckpt_final.pt", "points"),
    "recipe_grid": (f"{AE}/Ariadne_lsft_mesh_signed_vfill_grad0p3_96k/ckpt_final.pt", "grid"),
    "recipe_points": (f"{AE}/Ariadne_lsft_mesh_signed_vfill_grad0p3_96k/ckpt_final.pt", "points"),
}
VARIANTS = {
    "base": dict(),
    "fd_s0.1": dict(fd_s=0.1),
    "fd_s0.05": dict(fd_s=0.05),
    "bisect8": dict(bisect=8),
    "fd_s0.1_grid0.5": dict(fd_s=0.1, grid=0.5),
    "bisect8_grid0.5": dict(bisect=8, grid=0.5),
}
ZONES = (("te0-5", 0, 5), ("te5-15", 5, 15), ("rest", 15, np.inf))


def load_module(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def grid_item(ds, i, bd):
    """SuperWing test item + its grid surface (MeshField, quads wound outward) + a densified trailing-edge line."""
    from scipy.spatial import cKDTree
    LC = load_module("levelset_codec", HERE / "levelset_codec.py")
    MF = load_module("mesh_field", HERE / "mesh_field.py")
    GS = load_module("geometry_surface_render", HERE / "geometry_surface_render.py")
    it = LC.Item(ds, "test", i, bd, nearest_side=True, field_k=2)
    ni, nj = GS.grid_shape(it.P, it.sbar)
    q = np.arange(ni * nj).reshape(ni, nj)
    a0, b0, c0, d0 = q[:-1, :-1].ravel(), q[:-1, 1:].ravel(), q[1:, 1:].ravel(), q[1:, :-1].ravel()
    T = np.concatenate([np.stack([a0, b0, c0], 1), np.stack([a0, c0, d0], 1)])
    fn = np.cross(it.P[T[:, 1]] - it.P[T[:, 0]], it.P[T[:, 2]] - it.P[T[:, 0]])
    flip = (fn * it.N[T].sum(1)).sum(1) < 0
    T[flip] = T[flip][:, [0, 2, 1]]
    mesh = MF.MeshField(it.P, T, it.sbar, True, workers=-1)
    G = it.P.reshape(ni, nj, 3)
    gaps = [np.linalg.norm(G[0] - G[-1], axis=1).mean(), np.linalg.norm(G[:, 0] - G[:, -1], axis=1).mean()]
    te = 0.5 * (G[:, 0] + G[:, -1]) if gaps[1] < gaps[0] else 0.5 * (G[0] + G[-1])   # the chordwise axis closes
    t = np.linspace(0, 1, 20)[:, None]
    te = np.concatenate([te[k] * (1 - t) + te[k + 1] * t for k in range(len(te) - 1)])
    return it, mesh, cKDTree(te)


def run(a):
    import torch
    from scipy.spatial import cKDTree
    from ariadne.joint.format import JointDataset
    from ariadne.joint.patch_cache import build_patch_cache
    from ariadne.joint.registry import load_registry
    LC = load_module("levelset_codec", HERE / "levelset_codec.py")
    LS, GC = LC.LS, LC.GC
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = a.device if torch.cuda.is_available() else "cpu"
    coders = {ck: GC.Coder(ck, dev) for ck, _ in METHODS.values() if ck}
    ds = JointDataset("superwing")
    patch = load_registry()["superwing"].get("patch") or {}
    bd, md, kn = patch.get("base_div", 8), patch.get("max_depth", 12), patch.get("knn", 12)
    n_test = ds.n_items("test")
    items = [int(x) for x in a.items.split(",") if x]
    items += [int(x) for x in np.linspace(0, n_test - 1, a.n_extra + 2)[1:-1].round()]
    for i in items:
        f = out / f"superwing_{i}.json"
        if f.exists():
            continue
        t0 = time.time()
        it, mesh, te = grid_item(ds, i, bd)
        s = it.sbar
        point_field = it.field
        lc = build_patch_cache(it.P, (a.nmax,), bd, md, kn, key=f"te_{i}")[(a.nmax, 0)]
        _, _, own, two = LS.leaf_info(lc, it.N, len(it.P), 70.0)
        dte_P = te.query(it.P)[0] / s
        rows = []
        for lab, (ck, fld) in METHODS.items():
            it.field = mesh if fld == "grid" else point_field
            for vn, kw in VARIANTS.items():
                _, X = LC.evaluate_item(it, lc, "signed", a.k, coders.get(ck), two[own], **kw)
                d = mesh.closest(X)[2] / s
                dte = te.query(X)[0] / s
                dc = cKDTree(X).query(it.P)[0] / s
                near = d < 3
                r = dict(method=lab, variant=vn, n=int(len(X)), acc=float(d[near].mean()), stray=float((~near).mean()),
                         missed=float((dc > 1).mean()))
                for zn, lo_, hi_ in ZONES:
                    m, mp = near & (dte >= lo_) & (dte < hi_), (dte_P >= lo_) & (dte_P < hi_)
                    r[zn] = dict(share=float(m.mean()), acc=float(d[m].mean()) if m.any() else None,
                                 p99=float(np.percentile(d[m], 99)) if m.any() else None,
                                 bad=float((d[m] > 0.1).mean()) if m.any() else None,
                                 missed=float((dc[mp] > 1).mean()) if mp.any() else None)
                rows.append(r)
                log(f"superwing {i} {lab:13s} {vn:16s} acc {r['acc']:.4f} missed {100 * r['missed']:.2f}% | TE 0-5 s "
                    f"acc {r['te0-5']['acc']:.3f} p99 {r['te0-5']['p99']:.3f} missed {100 * r['te0-5']['missed']:.1f}% | "
                    f"rest acc {r['rest']['acc']:.4f}")
        it.field = point_field
        f.write_text(json.dumps(dict(item=i, sbar=s, n_points=int(len(it.P)), leaves=int(lc.n_leaves), rows=rows,
                                     seconds=time.time() - t0), indent=1))
        log(f"superwing {i}: {time.time() - t0:.0f} s")


def report(a):
    res = [json.loads(p.read_text()) for p in sorted(Path(a.out).glob("superwing_*.json"))]
    print(f"{len(res)} SuperWing items (mean over items); acc / p99 in spacings, d > 0.1 s = share of samples\n")
    print(f"| method | decode | acc | missed | TE 0-5 s: acc | p99 | d > 0.1 s | missed | TE 5-15 s: acc | rest: acc |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for lab in METHODS:
        for vn in VARIANTS:
            rr = [r for x in res for r in x["rows"] if r["method"] == lab and r["variant"] == vn]
            if not rr:
                continue
            m = lambda f: float(np.mean([f(r) for r in rr]))                              # noqa: E731
            print(f"| {lab} | {vn} | {m(lambda r: r['acc']):.4f} | {100 * m(lambda r: r['missed']):.2f}% | "
                  f"{m(lambda r: r['te0-5']['acc']):.3f} | {m(lambda r: r['te0-5']['p99']):.3f} | "
                  f"{100 * m(lambda r: r['te0-5']['bad']):.1f}% | {100 * m(lambda r: r['te0-5']['missed']):.1f}% | "
                  f"{m(lambda r: r['te5-15']['acc']):.3f} | {m(lambda r: r['rest']['acc']):.4f} |")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["run", "report"])
    ap.add_argument("--items", default="507", help="SuperWing test items (comma list)")
    ap.add_argument("--n-extra", type=int, default=5, help="plus this many evenly spaced test items")
    ap.add_argument("--nmax", type=int, default=32)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="/path/to/scratch/ariadne/levelset_mesh/te_decode")
    a = ap.parse_args()
    run(a) if a.mode == "run" else report(a)


if __name__ == "__main__":
    main()
