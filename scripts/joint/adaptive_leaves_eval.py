#!/usr/bin/env python
"""Geometry-adaptive leaf trees for the level-set codec (21 Oct 2026): spend tokens where the surface is complex.

The leaf trees split by point count only (<= n_max points per leaf), so a flat face gets as many tokens per area as a
thin spoke. Here a COARSE tree (n_max C) keeps its leaves where the geometry is simple and replaces the others by their
descendants in the FINE tree (n_max F): the shape corpus uses one base grid for every n_max, so the F tree refines the
C tree and the mixed leaf set is a valid octree (its bits are counted by geometry_codec.octree_bits_leaves as usual).
Split rules (encoder side; the split is transmitted by the octree):
  two      two-sided leaves (levelset_geometry.leaf_info: point normals > 70 deg from the leaf mean)
  spread   max angle between a point normal and the leaf mean normal > P degrees (edges, curvature, thin parts)
  worst    the fraction P of coarse leaves with the largest local error of the coarse decode (mean distance from the
           leaf's points to the nearest decoded sample, clipped at 3 s): needs one extra decode, encoder side
Rows are scored as levelset_mesh_eval.py (same items, seeded rotations, mesh metrics, Newton decode, grid 1) for the
uniform trees (--uniform) and every --config C:F:RULE:P; output <out>/<dataset>_<item>.json, `report` writes
summary_table.md (bits / acc / missed per config, averaged over the items every config has).

  JOINT_REGISTRY=ariadne/joint/registry_new_shapes.yaml python scripts/joint/adaptive_leaves_eval.py run \
      --runs abc:24,thingi10k:24,gso:24 --ckpt $AE/Ariadne_lsft_mesh_signed/ckpt_final.pt --out <dir>
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

CONFIGS = ["32:8:spread:120", "32:8:spread:90", "32:16:spread:90", "32:8:worst:0.15", "64:8:spread:120",
           "64:16:spread:90", "64:8:worst:0.2", "64:16:worst:0.3"]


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


def owners(lc, n):
    own = np.empty(n, np.int64)
    own[np.asarray(lc.perm, np.int64)] = np.repeat(np.arange(lc.n_leaves), np.asarray(lc.count, np.int64))
    return own


def mixed_cache(coarse, fine, split, n_points):
    """Coarse leaves where split is False, the fine leaves inside the others -> LeafCache (n_max = coarse's)."""
    from ariadne.joint import patch_cache as PC
    own_c = owners(coarse, n_points)
    fs, cs = fine.start(), coarse.start()
    fcount = np.asarray(fine.count, np.int64)
    fperm = np.asarray(fine.perm, np.int64)
    f_owner = own_c[fperm[fs]]
    if not np.array_equal(own_c[fperm], np.repeat(f_owner, fcount)):
        raise RuntimeError("the fine tree does not refine the coarse tree (different base grids?)")
    keep = np.flatnonzero(~split)
    take = np.flatnonzero(split[f_owner])
    cperm, ccount = np.asarray(coarse.perm, np.int64), np.asarray(coarse.count, np.int64)
    perm = np.concatenate([np.concatenate([cperm[cs[l]:cs[l] + ccount[l]] for l in keep]) if len(keep) else
                           np.zeros(0, np.int64),
                           np.concatenate([fperm[fs[l]:fs[l] + fcount[l]] for l in take]) if len(take) else
                           np.zeros(0, np.int64)])
    count = np.concatenate([ccount[keep], fcount[take]])
    center = np.concatenate([np.asarray(coarse.center)[keep], np.asarray(fine.center)[take]])
    half = np.concatenate([np.asarray(coarse.half)[keep], np.asarray(fine.half)[take]])
    depth = np.concatenate([np.asarray(coarse.depth)[keep], np.asarray(fine.depth)[take]])
    src, dst, _, _ = PC.knn_edges(center, half, int(coarse.knn))
    if len(dst) and (np.diff(dst) < 0).any():
        raise RuntimeError("knn_edges no longer returns edges sorted by destination")
    L = len(center)
    edge_ptr = np.searchsorted(dst, np.arange(L + 1)).astype(np.int64)
    lc = PC.LeafCache(n_max=int(coarse.n_max), phase=int(coarse.phase), offset=coarse.offset,
                      perm=perm.astype(np.int32), count=count.astype(np.int16),
                      center=np.ascontiguousarray(center, np.float64), half=np.ascontiguousarray(half, np.float64),
                      depth=depth.astype(np.int8), edge_ptr=edge_ptr, edge_src=src.astype(np.int32),
                      base_div=coarse.base_div, max_depth=coarse.max_depth, knn=coarse.knn)
    lc.check(n_points)
    return lc


def normal_spread(lc, N):
    """max angle (deg) between a point normal and its leaf's mean normal, per leaf."""
    own = owners(lc, len(N))
    m = np.zeros((lc.n_leaves, 3))
    np.add.at(m, own, N)
    m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)
    cosv = (N * m[own]).sum(1)
    mn = np.full(lc.n_leaves, 1.0)
    np.minimum.at(mn, own, cosv)
    return np.degrees(np.arccos(np.clip(mn, -1, 1)))


def run(a):
    import torch
    from scipy.spatial.transform import Rotation
    from ariadne.joint.format import JointDataset
    from ariadne.joint.patch_cache import build_patch_cache
    from ariadne.joint.registry import load_registry
    EV = load_module("levelset_shapes_eval", HERE / "levelset_shapes_eval.py")
    MF = load_module("mesh_field", HERE / "mesh_field.py")
    ME = load_module("levelset_mesh_eval", HERE / "levelset_mesh_eval.py")
    LC, LS, GC = EV.LC, EV.LS, EV.GC
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = a.device if torch.cuda.is_available() else "cpu"
    coder = GC.Coder(a.ckpt, dev)
    log(f"model {a.ckpt} (step {coder.step})")
    configs = [c.split(":") for c in (a.config or CONFIGS)]
    uniform = [int(x) for x in a.uniform.split(",") if x]
    sizes = sorted(set(uniform) | {int(c[0]) for c in configs} | {int(c[1]) for c in configs})
    reg = load_registry()
    for spec in a.runs.split(","):
        name, sel = spec.split(":", 1)
        ds = JointDataset(name)
        patch = reg[name].get("patch") or {}
        bd, md, kn = patch.get("base_div", 8), patch.get("max_depth", 12), patch.get("knn", 12)
        n_test = ds.n_items("test")
        if sel.startswith("="):
            items = [int(x) for x in sel[1:].split(";") if x]
        else:
            rng = np.random.default_rng([a.seed, zlib.crc32(name.encode())])
            items = sorted(rng.choice(n_test, min(int(sel), n_test), replace=False).tolist())
        for i in items:
            f = out / f"{name}_{i}.json"
            if f.exists():
                continue
            t0 = time.time()
            member = int(ds.item("test", i)["member"])
            mp = Path(a.meshes) / name / f"{member}.npz"
            if not mp.exists():
                log(f"{name} {i}: no cached mesh for member {member}; skipped")
                continue
            it = LC.Item(ds, "test", int(i), bd, nearest_side=True, field_k=2)
            R = Rotation.random(random_state=zlib.crc32(f"{name}_{i}_{a.seed}".encode())).as_matrix()
            EV.rotate_item(it, R, True, 2)
            mesh_s = MF.MeshField.from_npz(mp, it.sbar, True, R=R, workers=-1)
            it.field = mesh_s
            trees = build_patch_cache(it.P, tuple(sizes), bd, md, kn, key=f"eval_{name}_{i}")
            trees = {n: trees[(n, 0)] for n in sizes}
            rows, cache_X = [], {}

            def score(lab, lc, extra):
                _, _, own, two = LS.leaf_info(lc, it.N, len(it.P), 70.0)
                row, X = LC.evaluate_item(it, lc, "signed", a.k, coder, two[own])
                rows.append(dict(label=lab, leaves=row["leaves"], bits_per_point=row["bits_per_point"],
                                 **ME.mesh_scores(mesh_s, X, it.P, it.sbar, two[own]), **extra))
                return X
            for n in uniform:
                cache_X[n] = score(f"uniform {n}", trees[n], dict(kind="uniform", coarse=n, fine=n))
            for c, fn_, rule, p in configs:
                c, fn_, p = int(c), int(fn_), float(p)
                lc_c = trees[c]
                if rule == "two":
                    split = LS.leaf_info(lc_c, it.N, len(it.P), p)[3]
                elif rule == "spread":
                    split = normal_spread(lc_c, it.N) > p
                elif rule == "worst":
                    X = cache_X.get(c)
                    if X is None:
                        _, _, own, two = LS.leaf_info(lc_c, it.N, len(it.P), 70.0)
                        _, X = LC.evaluate_item(it, lc_c, "signed", a.k, coder, two[own])
                        cache_X[c] = X
                    dc = np.minimum(cKDTree(X).query(it.P, workers=-1)[0] / it.sbar, 3.0) if len(X) else \
                        np.full(len(it.P), 3.0)
                    own_c = owners(lc_c, len(it.P))
                    err = np.bincount(own_c, dc, lc_c.n_leaves) / np.maximum(np.bincount(own_c, None, lc_c.n_leaves), 1)
                    split = np.zeros(lc_c.n_leaves, bool)
                    split[np.argsort(-err)[:int(round(p * lc_c.n_leaves))]] = True
                else:
                    raise ValueError(rule)
                lc = mixed_cache(lc_c, trees[fn_], split, len(it.P))
                score(f"{c}->{fn_} {rule} {p:g}", lc, dict(kind="adaptive", coarse=c, fine=fn_, rule=rule, param=p,
                                                          split_frac=float(split.mean())))
            res = dict(dataset=name, item=int(i), member=member, n_points=int(len(it.P)), sbar=it.sbar, rows=rows,
                       seconds=time.time() - t0)
            f.write_text(json.dumps(res, indent=1))
            log(f"{name} {i}: {len(it.P):,} pts, {time.time() - t0:.0f} s | " + " | ".join(
                f"{r['label']} {r['bits_per_point']:.2f}b {'-' if r['acc'] is None else format(r['acc'], '.3f')}/"
                f"{100 * r['missed']:.0f}%" for r in rows))
    log("done")


def report(a):
    rows = []
    for f in sorted(Path(a.out).glob("*.json")):
        js = json.loads(f.read_text())
        for r in js["rows"]:
            rows.append(dict(r, dataset=js["dataset"], item=js["item"]))
    labels = list(dict.fromkeys(r["label"] for r in rows))
    md = ["| dataset | config | items | split | bits/pt | acc (mesh) | missed | stray |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for ds in sorted({r["dataset"] for r in rows}) + ["all"]:
        sel_ds = [r for r in rows if ds == "all" or r["dataset"] == ds]
        common = set.intersection(*[{(r["dataset"], r["item"]) for r in sel_ds if r["label"] == lab} for lab in labels])
        for lab in labels:
            sel = [r for r in sel_ds if r["label"] == lab and (r["dataset"], r["item"]) in common]
            if not sel:
                continue
            mean = lambda k: np.nanmean([np.nan if r.get(k) is None else r[k] for r in sel])   # noqa: E731
            sp = f"{100 * mean('split_frac'):.0f}%" if "split_frac" in sel[0] else "-"
            md.append(f"| {ds} | {lab} | {len(sel)} | {sp} | {mean('bits_per_point'):.2f} | {mean('acc'):.3f} | "
                      f"{100 * mean('missed'):.2f}% | {100 * mean('stray'):.2f}% |")
    txt = "\n".join(md) + "\n"
    print(txt)
    (Path(a.out) / "summary_table.md").write_text(txt)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["run", "report"])
    ap.add_argument("--runs", default="abc:24,thingi10k:24,gso:24")
    ap.add_argument("--ckpt", default="/path/to/work/ariadne/AE/Ariadne_lsft_mesh_signed/ckpt_final.pt")
    ap.add_argument("--uniform", default="8,16,32,64")
    ap.add_argument("--config", action="append", default=None, metavar="C:F:RULE:P")
    ap.add_argument("--meshes", default="/path/to/scratch/ariadne/shapes/meshes")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run(a) if a.mode == "run" else report(a)


if __name__ == "__main__":
    main()
