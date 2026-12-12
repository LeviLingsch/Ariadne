#!/usr/bin/env python
"""Level-set geometry codecs scored against the ORIGINAL MESH (20 Oct 2026): shape-corpus test items, the same seeded
items and rotations as levelset_shapes_eval.py, leaves rebuilt on the rotated points.

Methods (--model LABEL=CKPT:TARGET:KIND, TARGET = mesh | points, KIND = signed | unsigned; CKPT = exact for the exact
field): the encoder sees the training field of TARGET at the carriers (mesh = mesh_field.MeshField of the item's
cached source mesh, points = levelset_geometry.Field of the samples, 2-nb side-aware), the decode is
levelset_codec.decode_signed / decode_unsigned as in the eval (LC.evaluate_item), then the decoded samples (thinned as
in the eval) are scored against the mesh, in median point spacings s:
  acc       mean distance of the decoded samples within 3 s of the mesh to the mesh (point-to-triangle)
  stray     share of decoded samples more than 3 s from the mesh
  comp      mean distance from the item's points (they lie on the mesh) to the nearest decoded sample
  missed    share of the item's points with no decoded sample within 1 s
  thin      acc of the samples whose nearest item point lies in a two-sided leaf (normals > 70 deg from the mean)
  bits/pt   octree bits + 23 per leaf, / points
Opt-in --valley t1,t2,..: each signed method also with the decode's thin-sheet search (positive local minima of f
below t spacings, levelset_codec.decode_signed valley); rows record valley and valley_points.
KIND corner<K> (21 Oct 2026): the signed mesh distance with slope up to K at sharp features (mesh_field.SharpField).
Opt-in --dense-level L: the item's points (and so its leaf tree and decode spacing) replaced by an iso sampling of the
mesh at corpus level L; accuracy / missed / stray stay in units of the STORED spacing, missed / completeness are
measured on the dense points (the whole mesh surface); every row has bits_total (tree + tokens, per object).
KIND inside<K> (21 Oct 2026): the signed mesh distance with slope K inside (train_levelset_ft.py --inside-slope K).
KIND phase<W> (21 Oct 2026): the signed mesh distance squashed to W s tanh(f / (W s)) (a phase-field profile of width
W spacings; train_levelset_ft.py --field-squash W), decoded at its zero level. Opt-in --bisect B: vertices placed by B
bisections of their lattice edge instead of the Newton steps (levelset_codec.decode_signed). Opt-in --grid g1,g2,..: extraction lattice spacing <= g * s (default 1 = as before), the per-leaf cap
scaled by 1 / g; every row records its grid. Output <out>/<dataset>_<item>.json (all rows), resumable; `report` writes
summary_table.md.

  JOINT_REGISTRY=ariadne/joint/registry_new_shapes.yaml python scripts/joint/levelset_mesh_eval.py run \
      --runs abc:24,thingi10k:24,gso:24 --model exact_signed=exact:mesh:signed \
      --model mesh_signed=$AE/Ariadne_lsft_mesh_signed/ckpt_final.pt:mesh:signed --out $SCRATCH/.../mesh_eval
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


def mesh_scores(MF_mesh, X, P, sbar, two_pt, miss_s=None):
    """miss_s (opt-in): the spacing that completeness / missed are measured in (default sbar); with --dense-level the
    larger of the stored and the resampled spacing (decoded samples are thinned at the resampled one)."""
    if len(X) == 0:
        return dict(acc=None, stray=1.0, comp=None, missed=1.0, thin=None, n_samples=0, acc_all=None, acc_p95=None)
    _, _, d = MF_mesh.closest(X)
    d = d / sbar
    near = d < 3
    dc, _ = cKDTree(X).query(P, workers=-1)
    dc = dc / (miss_s or sbar)
    _, jx = cKDTree(P).query(X, workers=-1)
    th = two_pt[jx] & near
    return dict(acc=float(d[near].mean()) if near.any() else None, stray=float((~near).mean()),
                comp=float(dc.mean()), missed=float((dc > 1).mean()),
                thin=float(d[th].mean()) if th.any() else None, n_samples=int(len(X)),
                # 12 Nov 2026: also every decoded vertex (no 3 s window), as geometry_rd_public.score
                acc_all=float(d.mean()), acc_p95=float(np.percentile(d, 95)))


def run(a):
    import torch
    from scipy.spatial.transform import Rotation
    from ariadne.joint.format import JointDataset
    from ariadne.joint.patch_cache import build_patch_cache
    from ariadne.joint.registry import load_registry
    EV = load_module("levelset_shapes_eval", HERE / "levelset_shapes_eval.py")
    MF = load_module("mesh_field", HERE / "mesh_field.py")
    LC, LS, GC = EV.LC, EV.LS, EV.GC
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = a.device if torch.cuda.is_available() else "cpu"
    methods, coders = [], {}
    for m in a.model:
        lab, rest = m.split("=", 1)
        ck, target, kind = rest.rsplit(":", 2)
        if ck != "exact" and ck not in coders:
            coders[ck] = GC.Coder(ck, dev)
            log(f"{lab}: {ck} (step {coders[ck].step})")
        sq = float(kind[5:]) if kind.startswith("phase") else 0.0
        ins = float(kind[6:]) if kind.startswith("inside") else 0.0    # inside<K>: --inside-slope K (signed)
        cor = float(kind[6:]) if kind.startswith("corner") else 0.0    # corner<K>: --corner-slope K (signed)
        methods.append((lab, ck, target, "signed" if (sq or ins or cor) else kind, sq, ins, cor))
    reg = load_registry()
    nmaxes = [int(x) for x in a.nmax.split(",")]
    grids = [float(x) for x in a.grid.split(",")]
    valleys = [float(x) for x in a.valley.split(",")]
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
            point_field = it.field
            s0, n0 = it.sbar, len(it.P)
            if a.dense_level:                         # opt-in: leaves from a fresh dense sampling of the mesh
                m0 = MF.MeshField.from_npz(mp, it.sbar, True, R=R, workers=-1)
                MF.densify(it, m0.V, m0.F, a.dense_level, a.seed, a.dense_mode)
            mesh_s = MF.MeshField.from_npz(mp, it.sbar, True, R=R, workers=-1)
            mesh_u = MF.MeshField.from_npz(mp, it.sbar, False, R=R, workers=-1)
            rows = []
            for nm in nmaxes:
                lc = build_patch_cache(it.P, (nm,), bd, md, kn, key=f"eval_{name}_{i}")[(nm, 0)]
                _, _, own, two = LS.leaf_info(lc, it.N, len(it.P), 70.0)
                two_pt = two[own]
                for (lab, ck, target, kind, sq, ins, cor), g, vt in [(m, g, v) for m in methods for g in grids
                                                                     for v in (valleys if m[3] == "signed" else [0.0])]:
                    it.field = point_field if target == "points" else (mesh_s if kind == "signed" else mesh_u)
                    if cor:
                        it.field = MF.SharpField(it.field, cor)
                    row, X = LC.evaluate_item(it, lc, kind, a.k, None if ck == "exact" else coders[ck], two_pt,
                                              cap=int(round(a.cap / g)), grid=g, squash=sq,
                                              bisect=a.bisect if kind == "signed" else 0, inside=ins, valley=vt)
                    row = dict(label=lab, ckpt=ck, target=target, kind=kind, n_max=nm, grid=g, valley=vt,
                               valley_points=row.get("valley", 0), decode_s=row["seconds"],
                               squash=sq, inside=ins, corner=cor, bisect=a.bisect if kind == "signed" else 0,
                               bits_per_point=row["bits_per_point"], leaves=row["leaves"],
                               points_metric=dict(accuracy=row["accuracy"]["mean"], completeness=row.get("completeness"),
                                                  missed=row.get("missed_frac")),
                               bits_total=float(row["bits_per_point"] * len(it.P)),
                               **mesh_scores(mesh_s, X, it.P, s0 if a.dense_level else it.sbar, two_pt,
                                             max(s0, it.sbar) if a.dense_level else None))
                    rows.append(row)
            it.field = point_field
            res = dict(dataset=name, item=int(i), member=member, tag=ds.item("test", int(i))["tag"],
                       n_points=int(len(it.P)), sbar=it.sbar, stored_points=n0, stored_sbar=s0,
                       dense_level=a.dense_level, dense_mode=a.dense_mode if a.dense_level else None,
                       dense_counts=getattr(it, "densify_counts", None), rotation=R.tolist(), rows=rows, seconds=time.time() - t0)
            f.write_text(json.dumps(res, indent=1))
            nm0 = 32 if 32 in nmaxes else nmaxes[0]
            msg = " | ".join(f"{r['label']}{'' if len(grids) == 1 else '@' + format(r['grid'], 'g')} "
                             f"{'-' if r['acc'] is None else format(r['acc'], '.3f')}/{100 * r['missed']:.0f}%"
                             for r in rows if r["n_max"] == nm0)
            log(f"{name} {i}: {len(it.P):,} pts, {time.time() - t0:.0f} s | n{nm0} acc/missed: {msg}")
    log("done")


def report(a):
    rows = []
    for f in sorted(Path(a.out).glob("*.json")):
        js = json.loads(f.read_text())
        for r in js["rows"]:
            rows.append(dict(r, dataset=js["dataset"], item=js["item"]))
    for r in rows:                                   # rows with a non-default grid / valley are separate methods
        g = r.get("grid", 1.0)
        if g != 1.0:
            r["label"] = f"{r['label']} @grid {g:g}"
        if r.get("valley"):
            r["label"] = f"{r['label']} @valley {r['valley']:g}"
    labels = list(dict.fromkeys(r["label"] for r in rows))
    md = ["| dataset | leaves | method | items | bits/pt | kbit/object | acc (mesh) | thin | stray | comp | missed |",
          "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for ds in sorted({r["dataset"] for r in rows}):
        common = None
        for lab in labels:                           # items every method has
            its = {r["item"] for r in rows if r["dataset"] == ds and r["label"] == lab}
            common = its if common is None else common & its
        for nm in sorted({r["n_max"] for r in rows}):
            for lab in labels:
                sel = [r for r in rows if r["dataset"] == ds and r["n_max"] == nm and r["label"] == lab
                       and r["item"] in common]
                if not sel:
                    continue
                mean = lambda k: np.nanmean([np.nan if r[k] is None else r[k] for r in sel])   # noqa: E731
                kb = np.nanmean([r.get("bits_total", np.nan) for r in sel]) / 1000
                md.append(f"| {ds} | {nm} | {lab} | {len(sel)} | {mean('bits_per_point'):.2f} | {kb:.1f} | {mean('acc'):.3f} | "
                          f"{mean('thin'):.3f} | {100 * mean('stray'):.2f}% | {mean('comp'):.3f} | "
                          f"{100 * mean('missed'):.2f}% |")
    txt = "\n".join(md) + "\n"
    print(txt)
    (Path(a.out) / "summary_table.md").write_text(txt)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["run", "report"])
    ap.add_argument("--runs", default="abc:24,thingi10k:24,gso:24")
    ap.add_argument("--model", action="append", default=[], metavar="LABEL=CKPT:TARGET:KIND")
    ap.add_argument("--meshes", default="/path/to/scratch/ariadne/shapes/meshes")
    ap.add_argument("--nmax", default="16,32,64")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--dense-mode", choices=["iso", "vfill"], default="iso",
                    help="--dense-level point set: iso resampling, or vfill = mesh vertices + large-triangle centroids "
                         "+ fill (mesh_field.vertex_fill_points)")
    ap.add_argument("--dense-level", type=int, default=0,
                    help="opt-in: leaves from an iso sampling of the mesh at corpus level L (mesh_field.densify); "
                         "metrics stay in the STORED spacing; rows carry bits_total")
    ap.add_argument("--bisect", type=int, default=0, help="opt-in: signed vertices by B edge bisections (0 = Newton)")
    ap.add_argument("--valley", default="0",
                    help="opt-in thin-sheet search thresholds tau in spacings (levelset_codec.decode_signed valley), "
                         "e.g. 0,0.3,0.5; signed methods only")
    ap.add_argument("--grid", default="1", help="extraction lattice spacings in s (opt-in, e.g. 1,0.5,0.25)")
    ap.add_argument("--cap", type=int, default=24, help="max lattice cells per leaf axis at grid 1 (scaled by 1 / grid)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run(a) if a.mode == "run" else report(a)


if __name__ == "__main__":
    main()
