#!/usr/bin/env python
"""Rate-distortion of the final Ariadne's level-set geometry tokens against classical point-cloud codecs (27 Oct 2026;
the professor's requirement 5: can Ariadne compress the point positions themselves?).

baselines (CPU, one job per dataset or item list): the items of token_search.py eval, built the same way
  shape corpus (registry special.geometry_only: abc / thingi10k / gso): the seeded test items, rotated by the same seeded
                random rotation, scored against the item's source mesh (mesh_field.MeshField);
  CFD surfaces (superwing / drivaernet / nasa_crm): the stored frame, scored against token_search.cfd_truth (SuperWing
                its grid quads, the others the chart triangulation of the stored points, wound by the source normals);
and the item's points coded by
  Draco          DracoPy (compression level 10, kd-tree), positions quantised to q bits over the bounding box;
  G-PCC octree   TMC13 v23 (geometry_codec_baselines.gpcc, default tools: IDCM, planar, QTBT), the points voxelised at
                 depth D (cell = extent / 2^D, duplicates merged), lossless for the voxelised cloud, decoded at voxel
                 centres;
  G-PCC trisoup  the same voxelisation, trisoup with nodes of 2^t voxels (lossy), decoded at voxel centres;
  G-PCC + MLS    the octree's voxel centres projected once onto the PCA plane of their 16 nearest decoded neighbours
                 (heightfield_geometry.gpcc_mls's decoder-side step; no bits);
at settings relative to the item's native depth D0 = round(log2(extent / s)) (cell = s at D0; s = median nearest-
neighbour spacing of the stored points), so every item's curves bracket Ariadne's rates. Bits per point = bitstream
bits / stored points (the 4-float frame lo / extent is counted by neither codec nor Ariadne; Draco's stream carries its
own bounding box).
Metrics (score(): levelset_mesh_eval.mesh_scores, the Ariadne rows' metric, recomputed here with extras), in s:
  acc       mean distance of the decoded samples within 3 s of the true surface to it (point-to-triangle)
  stray     share of decoded samples more than 3 s from it;  acc_all  mean over all samples (no window)
  comp      mean distance from the stored points to the nearest decoded sample
  missed    share of stored points with no decoded sample within 1 s
  thin      acc of the samples whose nearest stored point is in a two-sided leaf of the n32 tree
-> <out>/<dataset>_<item>.json (resumable).

report: (opt-in --learned DIR adds a learned codec, learned_pcc_baseline.py: rd_learned.md, geometry_rd_learned.png)
Ariadne rows (token_search.py eval outputs: "encoder" = the encoder's tokens, "search k4a3s1gA200c*" = the
optimised tokens of the four-setting table; later --ariadne dirs override earlier ones per item and leaf size; items
need n_max 64 / 32 / 16, n_max 8 is shown where every item has it) + the baseline rows -> per item and Ariadne
operating point, each baseline's metrics at Ariadne's bits per point, read off the codec's operational curve on that
item (op_curve: at every rate the setting of lowest Chamfer distance at or below it, ONE setting for all metrics;
log-log interpolation, linear in log-rate for missed / stray; none outside the curve), the ratios Ariadne / codec
(geometric mean over items) -> <out>/{rd_table.md, rd_table.json, rd_matched.tex}, <out>/geometry_rd.png (+ .pdf);
opt-in --vfill DIR adds vfill_table.md (mesh-vertex leaves, accuracy only).

examples: a few items side by side (stored points, Ariadne's decoded samples, each codec at its setting for Ariadne's
rate), coloured by the distance to the true surface -> <out>/geometry_rd_examples.png (+ .pdf).

  JOINT_REGISTRY=ariadne/joint/registry_new_shapes.yaml python scripts/joint/geometry_rd_public.py baselines \\
      --runs abc:24,thingi10k:24,gso:24 --out $SCRATCH/ariadne/geometry_rd_public/baselines
  python scripts/joint/geometry_rd_public.py report --baselines $SCRATCH/ariadne/geometry_rd_public/baselines \\
      --ariadne $SCRATCH/ariadne/code_opt/geometry_aligned/shapes,$SCRATCH/ariadne/geometry_rd_public/ariadne \\
      --out renders/geometry_rd_public
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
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


def select_items(ds, name, sel, seed):
    """token_search.evaluate's item selection: dataset:N (seeded random test items) or dataset:=i;j."""
    if sel.startswith("="):
        return [int(x) for x in sel[1:].split(";") if x]
    return sorted(np.random.default_rng([seed, zlib.crc32(name.encode())]).choice(
        ds.n_items("test"), int(sel), replace=False).tolist())


def load_item(name, i, reg, seed, meshes):
    """-> (item, true surface, patch params, is_shape, info): exactly token_search.evaluate's item and scoring surface."""
    from scipy.spatial.transform import Rotation
    from ariadne.joint.format import JointDataset
    EV = load_module("levelset_shapes_eval", HERE / "levelset_shapes_eval.py")
    MF = load_module("mesh_field", HERE / "mesh_field.py")
    TS = load_module("token_search", HERE / "token_search.py")
    LC = EV.LC
    ds = JointDataset(name)
    e = reg[name]
    patch = e.get("patch") or {}
    pp = (patch.get("base_div", 8), patch.get("max_depth", 12), patch.get("knn", 12))
    shape = bool((e.get("special") or {}).get("geometry_only"))
    it = LC.Item(ds, "test", int(i), pp[0], nearest_side=True, field_k=2)
    info = dict(stored_points=int(len(it.P)))
    if shape:
        member = int(ds.item("test", i)["member"])
        R = Rotation.random(random_state=zlib.crc32(f"{name}_{i}_{seed}".encode())).as_matrix()
        EV.rotate_item(it, R, True, 2)
        mesh = MF.MeshField.from_npz(Path(meshes) / name / f"{member}.npz", it.sbar, True, R=R, workers=-1)
        info.update(member=member, rotation=R.tolist(), truth="source mesh")
    else:
        mesh, is_grid = TS.cfd_truth(ds, i, it)
        info.update(truth="grid quads" if is_grid else "chart triangulation of the stored points")
    info.update(extent=float(it.ext), tag=ds.item("test", int(i))["tag"])
    return ds, it, mesh, pp, shape, info


def score(mesh, X, P, sbar, two_pt):
    """levelset_mesh_eval.mesh_scores (same definitions) + acc_all / acc_p95 (no 3 s window), in units of sbar."""
    if len(X) == 0:
        return dict(acc=None, stray=1.0, comp=None, missed=1.0, thin=None, n_samples=0, acc_all=None, acc_p95=None)
    _, _, d = mesh.closest(X)
    d = d / sbar
    near = d < 3
    dc, _ = cKDTree(X).query(P, workers=-1)
    dc = dc / sbar
    _, jx = cKDTree(P).query(X, workers=-1)
    th = two_pt[jx] & near
    return dict(acc=float(d[near].mean()) if near.any() else None, stray=float((~near).mean()),
                comp=float(dc.mean()), missed=float((dc > 1).mean()),
                thin=float(d[th].mean()) if th.any() else None, n_samples=int(len(X)),
                acc_all=float(d.mean()), acc_p95=float(np.percentile(d, 95)))


def mls(X, k=16):
    """heightfield_geometry.gpcc_mls's decoder-side step: each point onto the PCA plane of its k nearest points."""
    _, nb = cKDTree(X).query(X, min(k, len(X)), workers=-1)
    C = X[nb].mean(1)
    Q = X[nb] - C[:, None, :]
    _, V = np.linalg.eigh(np.einsum("nki,nkj->nij", Q, Q))
    m = V[:, :, 0]
    return X - ((X - C) * m).sum(1, keepdims=True) * m


def voxels(P, lo, ext, D):
    cell = ext / (1 << D)
    return np.unique(np.clip(np.floor((P - lo) / cell).astype(np.int64), 0, (1 << D) - 1), axis=0), cell


def baselines(a):
    from ariadne.joint.format import JointDataset
    from ariadne.joint.patch_cache import build_patch_cache
    from ariadne.joint.registry import load_registry
    BL = load_module("geometry_codec_baselines", HERE / "geometry_codec_baselines.py")   # puts DracoPy on the path
    LS = load_module("levelset_geometry", HERE / "levelset_geometry.py")
    import DracoPy
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = os.environ.get("TMPDIR") or None
    reg = load_registry()
    rel = lambda s: [int(x) for x in s.split(",") if x]                       # noqa: E731
    for spec in a.runs.split(","):
        name, sel = spec.split(":", 1)
        for i in select_items(JointDataset(name), name, sel, a.seed):
            f = out / f"{name}_{i}.json"
            if f.exists():
                continue
            t0 = time.time()
            ds, it, mesh, (bd, md, kn), shape, info = load_item(name, i, reg, a.seed, a.meshes)
            P, N, s = it.P, len(it.P), it.sbar
            lo, ext = it.P.min(0), it.ext
            D0 = int(round(np.log2(ext / s)))
            lc = build_patch_cache(P, (32,), bd, md, kn, key=f"rd_{name}_{i}")[(32, 0)]
            _, _, own, two = LS.leaf_info(lc, it.N, N, 70.0)
            two_pt = two[own]
            rows = []

            def record(method, X, nbits, **kw):
                t1 = time.time()
                r = dict(method=method, bits=float(nbits), bits_per_point=float(nbits / N), **kw,
                         **score(mesh, np.asarray(X, np.float64), P, s, two_pt))
                r["score_s"] = time.time() - t1
                rows.append(r)
                log(f"  {name} {i} {method:14s} {' '.join(f'{k}={v}' for k, v in kw.items() if k != 'code_s'):24s} "
                    f"{r['bits_per_point']:7.2f} b/pt | acc {r['acc'] if r['acc'] is None else round(r['acc'], 4)} "
                    f"stray {100 * r['stray']:.2f}% comp {r['comp']:.3f} missed {100 * r['missed']:.2f}% | "
                    f"{r['n_samples']:,} pts")

            for k in rel(a.draco):
                q = D0 + k
                if not 1 <= q <= 30:
                    continue
                t1 = time.time()
                buf = DracoPy.encode(P.astype(np.float32), quantization_bits=int(q), compression_level=10)
                X = np.asarray(DracoPy.decode(buf).points, np.float64)
                record("Draco", X, 8 * len(buf), q=int(q), rel=int(k), code_s=time.time() - t1)
            for k in rel(a.octree):
                D = D0 + k
                if not 1 <= D <= 21:
                    continue
                Q, cell = voxels(P, lo, ext, D)
                t1 = time.time()
                try:
                    nbytes, Qd = BL.gpcc(Q, tmp=tmp)
                except RuntimeError as ex:
                    log(f"  octree D{D} failed: {str(ex)[:200]}")
                    continue
                Qd = np.unique(np.rint(Qd).astype(np.int64), axis=0)
                X = lo + (Qd + 0.5) * cell
                cs = time.time() - t1
                record("G-PCC octree", X, 8 * nbytes, depth=int(D), rel=int(k), lossless=bool(len(Qd) == len(Q)),
                       code_s=cs)
                if len(X) >= 4:
                    record("G-PCC + MLS", mls(X), 8 * nbytes, depth=int(D), rel=int(k), code_s=cs)
            for spec_t in [x for x in a.trisoup.split(",") if x]:
                k, t = (int(v) for v in spec_t.split(":"))
                D = D0 + k
                if not 1 <= D <= 21 or t >= D:
                    continue
                Q, cell = voxels(P, lo, ext, D)
                t1 = time.time()
                try:
                    nbytes, Qd = BL.gpcc(Q, trisoup=t, tmp=tmp)
                except RuntimeError as ex:
                    log(f"  trisoup D{D} t{t} failed: {str(ex)[:200]}")
                    continue
                record("G-PCC trisoup", lo + (np.rint(Qd) + 0.5) * cell, 8 * nbytes, depth=int(D), node_log2=int(t),
                       rel=int(k), code_s=time.time() - t1)
            res = dict(dataset=name, item=int(i), n_points=int(N), sbar=float(s), native_depth=D0, shape=shape,
                       rows=rows, seconds=time.time() - t0, tmc3=str(BL.TMC3),
                       draco=f"DracoPy {getattr(DracoPy, '__version__', '?')}, compression_level 10", **info)
            f.write_text(json.dumps(res, indent=1))
            log(f"{name} {i}: {N:,} pts, D0 {D0}, {len(rows)} rows, {time.time() - t0:.0f} s")
    log("done")


def recode(row, P, lo, ext, tmp=None):
    """Re-run the codec setting of a baselines() row on the same points -> (decoded points, bits), decoded exactly as
    baselines() decoded them."""
    BL = load_module("geometry_codec_baselines", HERE / "geometry_codec_baselines.py")
    if row["method"] == "Draco":
        import DracoPy
        buf = DracoPy.encode(P.astype(np.float32), quantization_bits=int(row["q"]), compression_level=10)
        return np.asarray(DracoPy.decode(buf).points, np.float64), 8 * len(buf)
    Q, cell = voxels(P, lo, ext, int(row["depth"]))
    nbytes, Qd = BL.gpcc(Q, trisoup=int(row.get("node_log2") or 0), tmp=tmp)
    if row["method"] == "G-PCC trisoup":
        return lo + (np.rint(Qd) + 0.5) * cell, 8 * nbytes
    X = lo + (np.unique(np.rint(Qd).astype(np.int64), axis=0) + 0.5) * cell
    return (mls(X) if row["method"] == "G-PCC + MLS" else X), 8 * nbytes


# ── report ───────────────────────────────────────────────────────────────────────────────────────────────────────────
ORDER = ["abc", "thingi10k", "gso", "superwing", "drivaernet", "nasa_crm"]
NAME = {"abc": "ABC", "thingi10k": "Thingi10K", "gso": "GSO", "superwing": "SuperWing", "drivaernet": "DrivAerNet++",
        "nasa_crm": "NASA CRM"}
BASE = ["G-PCC octree", "G-PCC + MLS", "G-PCC trisoup", "Draco"]
KINDS = ["encoder", "optimised"]          # every item needs both
KINDS_PTS = ["encoder_pts", "optimised_pts"]   # opt-in --ariadne-points: corpus field from the stored points only
KIND_NAME = {"encoder": "encoder tokens", "optimised": "optimised tokens",
             "encoder_pts": "encoder tokens, field from the points", "optimised_pts": "optimised tokens, field from the points"}
NMAX = [64, 32, 16]       # every item needs these (both token kinds)
NMAX_EXTRA = [8]          # shown where every included item of a dataset has them
LOG_METRICS = ("acc", "comp", "thin")


def ariadne_rows(dirs, suffix=""):
    """{(dataset, item, n_max, kind + suffix): row} from token_search.py eval outputs; later dirs override earlier
    ones."""
    out = {}
    for d in dirs:
        for f in sorted(Path(d).glob("*.json")):
            js = json.loads(f.read_text())
            for r in js["rows"]:
                lab = r["label"]
                kind = "encoder" if lab == "encoder" else "optimised" if lab.startswith("search") else None
                if kind is None or r.get("valley"):
                    continue                                   # continuous rows are not tokens (no rate)
                out[(js["dataset"], int(js["item"]), int(r["n_max"]), kind + suffix)] = dict(
                    r, n_points=js["n_points"], sbar=js["sbar"], source=str(f))
    return out


def acc_all_as_acc(rows):
    """Opt-in --acc-all (12 Nov 2026, the paper): 'acc' becomes the mean distance over EVERY decoded vertex (acc_all,
    no 3 sbar window); the windowed mean is kept as 'acc_win'. In place; rows without acc_all are an error."""
    for r in rows:
        if "acc_win" in r:
            continue                                   # already converted (a row shared by two loaders)
        if "acc_all" not in r:
            raise SystemExit(f"--acc-all: a row without acc_all ({r.get('source') or r.get('method') or r.get('label')})")
        r["acc_win"], r["acc"] = r.get("acc"), r["acc_all"]
    return rows


def chamfer(r):
    """symmetric Chamfer distance of a decoded set (spacings): (mean decoded -> surface + mean stored -> decoded) / 2."""
    return 0.5 * (r["acc_all"] + r["comp"])


def op_curve(rows):
    """A codec's operational rate curve on one item: its settings in rate order, each replaced by the setting of
    lowest Chamfer distance at or below its rate (a codec can always use a cheaper setting). ONE setting supplies
    every metric at a rate, so a setting that leaves holes (trisoup on voxels finer than the point spacing: a few
    accurate points, completeness tens of spacings) or stray points never defines the accuracy. -> [(bits/pt, row)]."""
    best, out = None, []
    for r in sorted([r for r in rows if r["n_samples"]], key=lambda r: r["bits_per_point"]):
        if best is None or chamfer(r) < chamfer(best):
            best = r
        if out and out[-1][0] == r["bits_per_point"]:
            out[-1] = (r["bits_per_point"], best)
        else:
            out.append((r["bits_per_point"], best))
    return out


def at_rate(cv, x, metric):
    """A metric of the operational curve cv at rate x: log-log interpolation (linear in log-rate for missed / stray)
    between the neighbouring settings; None outside the curve's rates."""
    pts = [(b, r[metric]) for b, r in cv if r.get(metric) is not None]
    if len(pts) < 2 or not pts[0][0] <= x <= pts[-1][0]:
        return None
    b, e = np.array(pts, np.float64).T
    if metric in LOG_METRICS:
        return float(np.exp(np.interp(np.log(x), np.log(b), np.log(np.maximum(e, 1e-9)))))
    return float(np.interp(np.log(x), np.log(b), e))


def gmean(v):
    v = [x for x in v if x is not None and x > 0]
    return float(np.exp(np.mean(np.log(v)))) if v else None


def report(a):
    if a.us_spelling:
        KIND_NAME.update({k: v.replace("optimised", "optimized") for k, v in KIND_NAME.items()})
        global US_SPELLING
        US_SPELLING = True
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ar = ariadne_rows([d for d in a.ariadne.split(",") if d])
    ar.update(ariadne_rows([d for d in a.ariadne_points.split(",") if d], "_pts"))
    base = {}
    for f in sorted(Path(a.baselines).glob("*.json")):
        js = json.loads(f.read_text())
        base[(js["dataset"], int(js["item"]))] = js
    learned = load_learned(a.learned, base) if a.learned else []
    if a.acc_all:                                      # opt-in: every decoded vertex, Ariadne and the codecs alike
        acc_all_as_acc(ar.values())
        for js in base.values():
            acc_all_as_acc(js["rows"])
    metrics = ("acc", "stray", "comp", "missed", "thin")
    per_item, summary, items_used = [], {}, {}
    for ds in ORDER:
        # items with a baseline file and BOTH token kinds at EVERY leaf size (consistent curves)
        cand = sorted({k[1] for k in ar if k[0] == ds})
        items = [i for i in cand if (ds, i) in base and all((ds, i, nm, k) in ar for nm in NMAX for k in KINDS)]
        missing = [i for i in cand if i not in items]
        nms = NMAX + [nm for nm in NMAX_EXTRA if items and all((ds, i, nm, k) in ar for i in items for k in KINDS)]
        kinds = KINDS + [k for k in KINDS_PTS if items and all((ds, i, nm, k) in ar for i in items for nm in NMAX)]
        items_used[ds] = dict(items=items, incomplete=missing, nmax=nms, kinds=kinds)
        if not items:
            continue
        for i in items:
            js = base[(ds, i)]
            r0 = ar[(ds, i, 32, "encoder")]
            if js["n_points"] != r0["n_points"] or abs(js["sbar"] - r0["sbar"]) > 1e-6 * js["sbar"]:
                raise SystemExit(f"{ds} {i}: baseline item ({js['n_points']} pts, s {js['sbar']}) differs from the "
                                 f"Ariadne item ({r0['n_points']}, {r0['sbar']})")
            cvs = {m: op_curve([r for r in js["rows"] if r["method"] == m]) for m in BASE + learned}
            for nm in nms:
                for kind in kinds:
                    if (ds, i, nm, kind) not in ar:
                        continue                               # e.g. n_max 8 of the points-field variant
                    r = ar[(ds, i, nm, kind)]
                    rec = dict(dataset=ds, item=i, n_max=nm, kind=kind, bits_per_point=r["bits_per_point"],
                               **{k: r[k] for k in metrics}, n_samples=r.get("n_samples"))
                    if a.acc_all:
                        rec["acc_win"] = r.get("acc_win")      # the 3 s window's mean, for reference
                    for m in BASE + learned:
                        for k in metrics:
                            rec[f"{m}|{k}"] = at_rate(cvs[m], r["bits_per_point"], k)
                    for k in ("acc", "comp", "missed"):          # strongest classical codec per item and metric
                        v = [rec[f"{m}|{k}"] for m in BASE if rec[f"{m}|{k}"] is not None]
                        rec[f"best|{k}"] = min(v) if v else None
                    for grp, ms in learned_groups(learned).items():   # opt-in: the learned codec, best variant
                        for k in ("acc", "comp", "missed"):
                            v = [rec[f"{m}|{k}"] for m in ms if rec[f"{m}|{k}"] is not None]
                            rec[f"{grp}|{k}"] = min(v) if v else None
                    for grp in strongest_groups(learned):            # strongest codec incl. the learned one
                        for k in ("acc", "comp", "missed"):
                            v = [x for x in (rec[f"best|{k}"], rec.get(f"{grp[5:]}|{k}")) if x is not None]
                            rec[f"{grp}|{k}"] = min(v) if v else None
                    per_item.append(rec)
        for nm in nms:
            for kind in kinds:
                sel = [r for r in per_item if r["dataset"] == ds and r["n_max"] == nm and r["kind"] == kind]
                if len(sel) < len(items):
                    continue
                mean = lambda k: float(np.mean([r[k] for r in sel if r[k] is not None]))   # noqa: E731
                s = dict(items=len(sel), bits_per_point=mean("bits_per_point"), **{k: mean(k) for k in metrics})
                for m in BASE + ["best"] + learned + list(learned_groups(learned)) + strongest_groups(learned):
                    for k in ("acc", "comp", "missed"):
                        v = [(r[k], r[f"{m}|{k}"]) for r in sel if r[k] is not None and r.get(f"{m}|{k}") is not None]
                        s[f"{m}|{k}"] = float(np.mean([x[1] for x in v])) if v else None
                        s[f"{m}|{k}|n"] = len(v)
                        if k != "missed":
                            s[f"{m}|{k}|ratio"] = gmean([x[0] / x[1] for x in v if x[1] > 0])
                            s[f"{m}|{k}|wins"] = float(np.mean([x[0] < x[1] for x in v])) if v else None
                summary[(ds, nm, kind)] = s
    # mean baseline curves per dataset (setting-wise means over the dataset's items; for the figure)
    curves = {}
    for ds in ORDER:
        its = items_used.get(ds, {}).get("items") or []
        if not its:
            continue
        for m in BASE + learned:
            keyf = (lambda r: (r["rel"], r.get("node_log2"))) if m == "G-PCC trisoup" else (
                (lambda r: (r["rel"], r["mode"], r.get("rho", 1.0))) if m in learned else (lambda r: r["rel"]))
            groups = {}
            for i in its:
                for r in base[(ds, i)]["rows"]:
                    if r["method"] == m:
                        groups.setdefault(keyf(r), []).append(r)
            pts = []
            for kk, rs in groups.items():
                if len(rs) < len(its):
                    continue                                   # a setting every item has
                pt = dict(setting=kk, bits_per_point=float(np.mean([r["bits_per_point"] for r in rs])))
                for k in ("acc", "acc_all", "comp", "missed", "stray"):
                    v = [r[k] for r in rs if r[k] is not None]
                    pt[k] = float(np.mean(v)) if len(v) == len(rs) else None
                if pt["acc_all"] is not None:
                    pts.append(pt)
            # the figure's curve: the setting means on their Chamfer front (op_curve's rule on the means)
            front, best = [], None
            for p in sorted(pts, key=lambda p: p["bits_per_point"]):
                if best is None or chamfer(p) < chamfer(best):
                    best = p
                    front.append(p)
            curves[(ds, m)] = front
    res = dict(items=items_used, summary={f"{d}|{n}|{k}": v for (d, n, k), v in summary.items()},
               curves={f"{d}|{m}": v for (d, m), v in curves.items()}, per_item=per_item,
               ariadne_dirs=a.ariadne.split(","), baselines=a.baselines, acc_metric="acc_all" if a.acc_all else "acc")
    if learned:
        res["learned"] = dict(dirs=a.learned.split(","), methods=learned)
    (out / "rd_table.json").write_text(json.dumps(res, indent=1))
    if learned:
        learned_tables(out, summary, per_item, items_used, learned)
        figure(out, summary, {k: v for k, v in curves.items()}, items_used, keys=("acc",), name="geometry_rd_learned",
               ncols=a.acc_cols or None, extra=[m for m in learned if "(payload)" not in m])
    write_tables(out, summary, items_used)
    figure(out, summary, curves, items_used)
    figure(out, summary, curves, items_used, keys=("acc",), name="geometry_rd_accuracy", ncols=a.acc_cols or None)
    if a.vfill:
        vfill_table(a.vfill, base, out, a.acc_all)
    log(f"wrote {out}/rd_table.md, rd_table.json, rd_matched.tex, geometry_rd.png / .pdf")


LEARNED_ORDER = [f"SparsePCGC{v}{m}{q}" for v in ("", "-ft") for q in ("", " (payload)") for m in ("", " + MLS")]


def learned_groups(learned):
    """Per learned codec version (pretrained 'learned', fine-tuned 'learned_ft'): the best of its variants (raw / +
    MLS) per item, as Table 1's G-PCC column takes the best of G-PCC's modes; '_payload' = the same without the
    container fields charged (sensitivity rows, learned_pcc_baseline.py augment)."""
    g = {}
    for m in learned:
        base = m.replace(" (payload)", "").replace(" + MLS", "")
        key = "learned" + ("_ft" if base.endswith("-ft") else "") + ("_payload" if m.endswith("(payload)") else "")
        g.setdefault(key, []).append(m)
    return {k: g[k] for k in ("learned", "learned_payload", "learned_ft", "learned_ft_payload") if k in g}


def strongest_groups(learned):
    """'best+learned' (+ 'best+learned_ft'): per item and metric, the strongest of the classical codecs (Table 1's
    'best') and the learned codec's version, i.e. the headline factor with the learned codec in the field."""
    return [f"best+{g}" for g in learned_groups(learned) if not g.endswith("payload")]


def load_learned(dirs, base):
    """Opt-in (--learned DIR[,DIR]: learned_pcc_baseline.py score outputs): a learned codec's rows on the SAME items
    (checked: point count and spacing), merged into the baseline items' rows -> the learned methods found."""
    found = set()
    for d in [x for x in dirs.split(",") if x]:
        for f in sorted(Path(d).glob("*.json")):
            js = json.loads(f.read_text())
            b = base.get((js["dataset"], int(js["item"])))
            if b is None:
                continue
            if js["n_points"] != b["n_points"] or abs(js["sbar"] - b["sbar"]) > 1e-6 * b["sbar"] \
                    or js["native_depth"] != b["native_depth"]:
                raise SystemExit(f"{f}: learned-codec item differs from the baseline item")
            b["rows"] = [r for r in b["rows"] if r["method"] not in {q["method"] for q in js["rows"]}] + js["rows"]
            found |= {r["method"] for r in js["rows"]}
    return [m for m in LEARNED_ORDER if m in found] + sorted(found - set(LEARNED_ORDER))


def learned_tables(out, summary, per_item, items_used, learned):
    """Opt-in (--learned): rd_learned.md, the learned codec at Ariadne's rates next to the classical codecs."""
    f = lambda v, k=3: "–" if v is None else f"{v:.{k}f}"                       # noqa: E731
    pc = lambda v: "–" if v is None else f"{100 * v:.1f}%"                       # noqa: E731
    inv = lambda v: None if not v else 1.0 / v                                  # noqa: E731
    groups = list(learned_groups(learned))
    strong = strongest_groups(learned)
    gname = {"learned": "SparsePCGC", "learned_payload": "SparsePCGC (payload)", "learned_ft": "SparsePCGC fine-tuned",
             "learned_ft_payload": "SparsePCGC fine-tuned (payload)"}
    md = ["# Geometry rate-distortion: a learned point-cloud codec (SparsePCGC) next to G-PCC / Draco\n",
          "Same items, rotations, voxelisation (depth relative to D0) and metric as rd_table.md; every codec read off "
          "its own Chamfer operational curve at Ariadne's bits per point. SparsePCGC's curve takes all its settings "
          "(the lossless coder and the six dense lossy rate points, at every depth); each SparsePCGC column is the "
          "better of its raw output and the decoder-side MLS projection (as G-PCC + MLS) per item, as the G-PCC "
          "column is the best of octree / + MLS / trisoup per item (Table 1). 'payload' = the same without "
          "SparsePCGC's container fields (32-bit stream lengths) charged, a sensitivity. 'fine-tuned' = the weights "
          "fine-tuned on the shape corpus' training splits (sparsepcgc_finetune.py). ratio = codec / Ariadne "
          "(> 1: Ariadne better).\n",
          "## Table 1 setting: encoder tokens, n_max 32 (dataset means; ratio = mean codec / mean Ariadne, as "
          "paper_tables.py; (n it) = items within the codec's curve, '–' under half)\n",
          "| dataset | items | bits/pt | Ariadne | G-PCC | Draco | " + " | ".join(gname[g] for g in groups) + " | "
          + " | ".join(f"{gname[g]} / Ariadne" for g in groups) + " | " + " | ".join(
              f"{gname[g]} / G-PCC" for g in groups if not g.endswith("payload")) + " | G-PCC / Ariadne | " + " | ".join(
              f"strongest incl. {gname[g[5:]]} / Ariadne" for g in strong) + " |",
          "|---|---:|---:|---:|---:|---:|" + "---:|" * (2 * len(groups) + len([g for g in groups
                                                                              if not g.endswith("payload")])
                                                     + 1 + len(strong))]
    for ds in ORDER:
        its = [r for r in per_item if r["dataset"] == ds and r["n_max"] == 32 and r["kind"] == "encoder"]
        if not its:
            continue
        ari = float(np.mean([r["acc"] for r in its]))
        gp = [min(v for v in (r.get(f"{m}|acc") for m in ("G-PCC octree", "G-PCC + MLS", "G-PCC trisoup"))
                  if v is not None) for r in its]

        def col(key):
            v = [(r[key], r["acc"]) for r in its if r.get(key) is not None]
            if 2 * len(v) < len(its):
                return None, None, len(v)
            return float(np.mean([x for x, _ in v])), float(np.mean([y for _, y in v])), len(v)
        cells, ratios, vs_g = [], [], []
        for m in ["Draco"] + groups:
            c, a_, n = col(f"{m}|acc")
            cells.append("–" if c is None else f"{c:.3f}" + ("" if n == len(its) else f" ({n} it)"))
            if m != "Draco":
                ratios.append(f(None if c is None else c / a_, 2))
                if not m.endswith("payload"):
                    gl = [(r[f"{m}|acc"], g) for r, g in zip(its, gp) if r.get(f"{m}|acc") is not None]
                    vs_g.append(f(float(np.mean([x for x, _ in gl])) / float(np.mean([g for _, g in gl]))
                                  if 2 * len(gl) >= len(its) else None, 2))
        st = []
        for g in strong:                                       # per item: min(G-PCC best mode, learned)
            v = [min(x for x in (gg, r.get(f"{g[5:]}|acc")) if x is not None) for r, gg in zip(its, gp)]
            st.append(f(float(np.mean(v)) / ari, 2))
        md.append(f"| {NAME[ds]} | {len(its)} | {np.mean([r['bits_per_point'] for r in its]):.2f} | {ari:.3f} | "
                  f"{np.mean(gp):.3f} | " + " | ".join(cells + ratios + vs_g) + f" | {f(float(np.mean(gp)) / ari, 2)} | "
                  + " | ".join(st) + " |")
    for kind in ("encoder", "optimised"):
        md += [f"\n## All leaf sizes, {KIND_NAME[kind]} (mean accuracy; ratio = geometric mean over items of codec / "
               "Ariadne; items within the codec's curve; share of items where Ariadne is more accurate)\n",
               "| dataset | leaves | bits/pt | Ariadne acc | best classical acc (ratio) | " + " | ".join(
                   f"{gname[g]} acc (ratio, items, Ariadne wins)" for g in groups) + " | " + " | ".join(
                   f"strongest incl. {gname[g[5:]]} (ratio, Ariadne wins)" for g in strong) + " | " + " | ".join(
                   f"{gname[g]} missed / comp" for g in groups if not g.endswith("payload")) + " |",
               "|---|---:|---:|---:|---:|" + "---:|" * (len(groups) + len(strong) + len([
                   g for g in groups if not g.endswith("payload")]))]
        for ds in ORDER:
            u = items_used.get(ds)
            if not u or not u["items"]:
                continue
            for nm in u["nmax"]:
                s_ = summary.get((ds, nm, kind))
                if not s_:
                    continue
                cells = ["–" if s_[f"{g}|acc"] is None else f"{s_[f'{g}|acc']:.3f} ({f(inv(s_[f'{g}|acc|ratio']), 2)}, "
                         f"{s_[f'{g}|acc|n']}it, {pc(s_[f'{g}|acc|wins'])})" for g in groups]
                cells += [f"{f(s_[f'{g}|acc'])} ({f(inv(s_[f'{g}|acc|ratio']), 2)}, {pc(s_[f'{g}|acc|wins'])})"
                          for g in strong]
                mc = [f"{pc(s_[f'{g}|missed'])} / {f(s_[f'{g}|comp'])}" for g in groups if not g.endswith("payload")]
                md.append(f"| {NAME[ds]} | {nm} | {s_['bits_per_point']:.2f} | {s_['acc']:.3f} | {f(s_['best|acc'])} "
                          f"({f(inv(s_['best|acc|ratio']), 2)}) | " + " | ".join(cells + mc) + " |")
    (out / "rd_learned.md").write_text("\n".join(md) + "\n")


def vfill_table(d, base, out, acc_all=False):
    """Opt-in (--vfill DIR: levelset_mesh_eval.py run --dense-level 128 --dense-mode vfill output, e.g. ft_eval/
    joint_geo_final_vfill128): Ariadne's encoder tokens with the leaf tree built from the MESH vertices + fill points
    (encoder and tree see the mesh) on the same rotated corpus items, compared by accuracy only with the codecs at the
    same bits per STORED point (bits_total / stored points; the rows' missed / completeness are measured on the dense
    points). -> <out>/vfill_table.md"""
    rows = []
    for f in sorted(Path(d).glob("*.json")):
        js = json.loads(f.read_text())
        b = base.get((js["dataset"], int(js["item"])))
        if b is None or js["stored_points"] != b["n_points"]:
            continue
        if acc_all:
            acc_all_as_acc(js["rows"])
        cvs = {m: op_curve([r for r in b["rows"] if r["method"] == m]) for m in BASE}
        for r in js["rows"]:
            x = r["bits_total"] / js["stored_points"]
            rec = dict(dataset=js["dataset"], n_max=r["n_max"], bits=x, acc=r["acc"])
            for m in BASE:
                rec[m] = at_rate(cvs[m], x, "acc")
            rows.append(rec)
    md = ["# Ariadne with mesh-vertex leaves (vfill-128) vs the codecs, accuracy at the same bits per stored point\n",
          f"Source: `{d}` (encoder tokens; leaf tree from the mesh vertices + fill points, so the rate per stored "
          "point varies with the mesh's complexity, about 1.5 to 50 bits). Each codec's accuracy is read off its "
          "Chamfer operational curve at the item's bits per STORED point; items whose rate lies beyond every codec "
          "curve (above the finest setting) are left out. Rate, Ariadne, strongest codec and ratio (geometric mean of "
          "Ariadne / the strongest codec) average the in-range items; a codec column marked (n it) averages only the "
          "n items within that codec's curve.\n",
          "| dataset | leaves | items in range | bits/stored pt | Ariadne acc | strongest codec acc @ rate | ratio | "
          + " | ".join(f"{m} acc" for m in BASE) + " |", "|---|---:|---:|---:|---:|---:|---:|" + "---:|" * len(BASE)]
    for ds in ORDER:
        for nm in NMAX:
            sel = [r for r in rows if r["dataset"] == ds and r["n_max"] == nm and r["acc"] is not None
                   and any(r[m] is not None for m in BASE)]
            if not sel:
                continue
            best = [min(r[m] for m in BASE if r[m] is not None) for r in sel]
            cells = [("–" if not [r[m] for r in sel if r[m] is not None] else
                      f"{np.mean([r[m] for r in sel if r[m] is not None]):.3f}"
                      + ("" if all(r[m] is not None for r in sel) else
                         f" ({sum(r[m] is not None for r in sel)}it)")) for m in BASE]
            md.append(f"| {NAME[ds]} | {nm} | {len(sel)} | {np.mean([r['bits'] for r in sel]):.2f} | "
                      f"{np.mean([r['acc'] for r in sel]):.4f} | {np.mean(best):.3f} | "
                      f"{gmean([r['acc'] / x for r, x in zip(sel, best)]):.2f} | " + " | ".join(cells) + " |")
    (out / "vfill_table.md").write_text("\n".join(md) + "\n")


US_SPELLING = False      # report --us-spelling (12 Nov 2026: also the LaTeX tables' headers, as the figure labels)


def us_tex(text):
    return text.replace("optimised", "optimized") if US_SPELLING else text


def write_tables(out, summary, items_used):
    f = lambda v, k=3: "–" if v is None else f"{v:.{k}f}"                       # noqa: E731
    pc = lambda v: "–" if v is None else f"{100 * v:.1f}%"                       # noqa: E731
    md = ["# Geometry rate-distortion: Ariadne's level-set tokens vs classical point-cloud codecs\n",
          "Errors in median nearest-neighbour spacings s of the stored points. Each classical codec's metric is read "
          "off ITS OWN rate curve on the same item at Ariadne's bits per point: the operational curve takes at every "
          "rate the codec's setting of lowest symmetric Chamfer distance (acc_all + comp) / 2 at or below that rate, "
          "and one setting supplies all metrics (so a setting that leaves holes never defines the accuracy); log-log "
          "interpolation between neighbouring settings, none outside the curve. Values are averaged over the items; "
          "ratio = geometric mean over items of Ariadne / codec (< 1: Ariadne better), wins = share of items where "
          "Ariadne is better. best = the strongest of the four codecs per item and metric.\n"]
    for ds in ORDER:
        u = items_used.get(ds)
        if not u or not u["items"]:
            continue
        md.append(f"\n## {NAME[ds]} ({len(u['items'])} test items"
                  + (f"; incomplete, left out: {u['incomplete']}" if u["incomplete"] else "") + ")\n")
        md.append("| leaves | tokens | bits/pt | acc | missed | comp | stray | " + " | ".join(
            f"{m} acc @ rate (ratio, wins)" for m in BASE) + " | best acc (ratio) | best missed | best comp (ratio) |")
        md.append("|---:|---|---:|---:|---:|---:|---:|" + "---:|" * len(BASE) + "---:|---:|---:|")
        for nm in u["nmax"]:
            for kind in u["kinds"]:
                s = summary.get((ds, nm, kind))
                if not s:
                    continue
                cells = []
                for m in BASE:
                    cells.append("–" if s[f"{m}|acc"] is None else
                                 f"{s[f'{m}|acc']:.3f} ({f(s[f'{m}|acc|ratio'], 2)}, "
                                 f"{s[f'{m}|acc|n']}it {pc(s[f'{m}|acc|wins'])})")
                md.append(f"| {nm} | {KIND_NAME[kind]} | {s['bits_per_point']:.2f} | {s['acc']:.3f} | "
                          f"{pc(s['missed'])} | {s['comp']:.3f} | {pc(s['stray'])} | " + " | ".join(cells) +
                          f" | {f(s['best|acc'])} ({f(s['best|acc|ratio'], 2)}) | {pc(s['best|missed'])} | "
                          f"{f(s['best|comp'])} ({f(s['best|comp|ratio'], 2)}) |")
    (out / "rd_table.md").write_text("\n".join(md) + "\n")
    # LaTeX (booktabs): one row per dataset and leaf size
    g = lambda v, k=3: "--" if v is None else f"{v:.{k}f}"                       # noqa: E731
    tex = [r"\begin{tabular}{llrrrrrrrrrr}", r"\toprule",
           r" & & & \multicolumn{2}{c}{Ariadne accuracy} & \multicolumn{4}{c}{classical codec at the same rate} & "
           r"best codec / & \multicolumn{2}{c}{missed surface} \\",
           r"\cmidrule(lr){4-5}\cmidrule(lr){6-9}\cmidrule(lr){11-12}",
           r"dataset & leaf & bits/pt & encoder & optimised & G-PCC oct. & + MLS & trisoup & Draco & Ariadne opt. & "
           r"Ariadne opt. & best codec \\", r"\midrule"]
    for ds in ORDER:
        if not items_used.get(ds, {}).get("items"):
            continue
        for j, nm in enumerate(items_used[ds]["nmax"]):
            se, so = summary.get((ds, nm, "encoder")), summary.get((ds, nm, "optimised"))
            if not se or not so:
                continue
            name = NAME[ds] + (r"$^\dagger$" if ds == "nasa_crm" else "") if j == 0 else ""
            # a codec column over fewer items than the row (Ariadne's rate beyond the codec's settings): marked *,
            # left out (--) when under half of them
            vals = [g(so[f"{m}|acc"]) + ("" if so[f"{m}|acc|n"] == so["items"] else "$^*$")
                    if so[f"{m}|acc|n"] >= 0.5 * so["items"] else "--" for m in BASE]
            fac = None if not so["best|acc|ratio"] else 1.0 / so["best|acc|ratio"]
            tex.append(f"{name} & {nm} & {so['bits_per_point']:.2f} & {se['acc']:.3f} & {so['acc']:.3f} & "
                       + " & ".join(vals) + f" & {g(fac, 1)}$\\times$ & {100 * so['missed']:.1f}\\% & "
                       + ("--" if so["best|missed"] is None else f"{100 * so['best|missed']:.1f}\\%") + r" \\")
        tex.append(r"\midrule")
    tex[-1] = r"\bottomrule"
    tex.append(r"\end{tabular}")
    (out / "rd_matched.tex").write_text(us_tex("\n".join(tex) + "\n"))
    # the shape corpus with the encoder field built from the stored points + normals only (opt-in --ariadne-points)
    pts = [ds for ds in ORDER if "optimised_pts" in (items_used.get(ds, {}).get("kinds") or [])]
    if pts:
        tex = [r"\begin{tabular}{llrrrrrrr}", r"\toprule",
               r" & & & \multicolumn{2}{c}{field from the mesh} & \multicolumn{2}{c}{field from the points} & "
               r"strongest codec & best codec / \\",
               r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
               r"dataset & leaf & bits/pt & encoder & optimised & encoder & optimised & at the same rate & "
               r"Ariadne opt.\ (points) \\", r"\midrule"]
        for ds in pts:
            for j, nm in enumerate(NMAX):
                ss = {k: summary.get((ds, nm, k)) for k in KINDS + KINDS_PTS}
                if not all(ss.values()):
                    continue
                so = ss["optimised_pts"]
                fac = None if not so["best|acc|ratio"] else 1.0 / so["best|acc|ratio"]
                tex.append(f"{NAME[ds] if j == 0 else ''} & {nm} & {so['bits_per_point']:.2f} & "
                           + " & ".join(f"{ss[k]['acc']:.3f}" for k in KINDS + KINDS_PTS)
                           + f" & {g(so['best|acc'])} & {g(fac, 1)}$\\times$ \\\\")
            tex.append(r"\midrule")
        tex[-1] = r"\bottomrule"
        tex.append(r"\end{tabular}")
        (out / "rd_points_field.tex").write_text(us_tex("\n".join(tex) + "\n"))


ROWS = {"acc": ("accuracy (spacings)", True), "comp": ("completeness (spacings)", True),
        "missed": ("missed surface (%)", False)}


def figure(out, summary, curves, items_used, keys=("acc", "comp", "missed"), name="geometry_rd", ncols=None, extra=()):
    """ncols (opt-in, one metric only): the datasets' panels wrapped into rows of ncols (the paper's page width).
    extra (opt-in, --learned): further codec curves (the learned codec), drawn in near-black."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # categorical slots 1-3 of the reference palette in their fixed order
    # (validated all-pairs: a 4th hue fails the normal-vision floor), so Draco - dominated by G-PCC octree at every
    # rate - is drawn in neutral grey; markers and line styles carry identity as well
    col = {"Ariadne": "#2a78d6", "G-PCC octree": "#eb6834", "G-PCC + MLS": "#eb6834", "G-PCC trisoup": "#1baf7a",
           "Draco": "#8a8986", "Ariadne pts": "#86b6ef"}     # the same hue's lighter step: the same model, other input
    sty = {"G-PCC octree": dict(marker="s", ls="-"), "G-PCC + MLS": dict(marker="s", ls=":", mfc="white"),
           "G-PCC trisoup": dict(marker="^", ls="-"), "Draco": dict(marker="D", ls="-")}
    for m in extra:                                       # the learned codec: near-black, fine-tuned dark grey
        ft = "-ft" in m
        col[m] = "#5f5e5a" if ft else "#2b2a27"
        sty[m] = dict(marker="P" if ft else "*", ls=":" if "MLS" in m else "-", mfc="white" if "MLS" in m else None,
                      ms=7)
    dss = [d for d in ORDER if items_used.get(d, {}).get("items")]
    rows = [(k, *ROWS[k]) for k in keys]
    wrap = bool(ncols) and len(rows) == 1
    if wrap:
        nr = -(-len(dss) // ncols)
        fig, axg = plt.subplots(nr, ncols, figsize=(2.25 * ncols, 2.05 * nr), squeeze=False, constrained_layout=True)
        for j in range(len(dss), nr * ncols):
            axg[j // ncols, j % ncols].set_visible(False)
    else:
        fig, axs = plt.subplots(len(rows), len(dss), figsize=(2.75 * len(dss), 2.6 * len(rows)), squeeze=False,
                                constrained_layout=True)
    for c, ds in enumerate(dss):
        for r_, (k, lab, logy) in enumerate(rows):
            ax = axg[c // ncols, c % ncols] if wrap else axs[r_, c]
            sc = 100.0 if k == "missed" else 1.0
            for m in BASE + list(extra):
                pts = [p for p in curves.get((ds, m), []) if p[k] is not None]
                if not pts:
                    continue
                b = np.array([p["bits_per_point"] for p in pts])
                e = np.array([p[k] for p in pts])
                ax.plot(b, sc * e, color=col[m], lw=1.5, **{"ms": 4.5, **sty[m]}, label=m)
            for kind, ls, cc, mfc in (("encoder_pts", "--", col["Ariadne pts"], "white"),
                                      ("optimised_pts", "-", col["Ariadne pts"], col["Ariadne pts"]),
                                      ("encoder", "--", col["Ariadne"], "white"),
                                      ("optimised", "-", col["Ariadne"], col["Ariadne"])):
                if kind not in items_used[ds]["kinds"]:
                    continue
                nms = [nm for nm in items_used[ds]["nmax"] if summary.get((ds, nm, kind))]
                ss = [summary[(ds, nm, kind)] for nm in nms]
                b = [s["bits_per_point"] for s in ss]
                e = [sc * s[k] for s in ss]
                ax.plot(b, e, color=cc, ls=ls, lw=2.0, marker="o", ms=6, mfc=mfc, mew=1.5,
                        label=f"Ariadne, {KIND_NAME[kind]}", zorder=5)
                if kind == "optimised" and k == "acc":
                    for nm, x, y in zip(nms, b, e):
                        ax.annotate(f"n{nm}", (x, y), textcoords="offset points", xytext=(0, -11), ha="center",
                                    fontsize=6.5, color="#52514e")
            ax.set_xscale("log")
            if logy:
                ax.set_yscale("log")
                lo_a = min([summary[(ds, nm, kd)][k] for kd in items_used[ds]["kinds"] for nm in items_used[ds]["nmax"]
                            if summary.get((ds, nm, kd))], default=None)
                if lo_a:                                       # room below Ariadne's lowest point for its n_max label
                    ax.set_ylim(bottom=min(ax.get_ylim()[0], 0.5 * lo_a))
            ax.set_xlim(0.3, 40)
            if k == "missed":
                ax.set_ylim(-2, 60)
            ax.grid(True, which="major", color="#e4e3df", lw=0.6)
            ax.tick_params(labelsize=7, colors="#52514e")
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if r_ == 0 or wrap:
                n_it = len(items_used[ds]["items"])
                ax.set_title(f"{NAME[ds]}{' (held out)' if ds == 'nasa_crm' else ''}\n{n_it} item"
                             + ("s" if n_it != 1 else ""), fontsize=8.5,
                             color="#0b0b0b")
            if (c // ncols == nr - 1 or c + ncols >= len(dss)) if wrap else r_ == len(rows) - 1:
                ax.set_xlabel("bits per point", fontsize=7.5, color="#52514e")
            if (c % ncols == 0) if wrap else c == 0:
                ax.set_ylabel(lab, fontsize=7.5, color="#52514e")

    hl = {}
    for ax in (axg.ravel() if wrap else axs[0]):              # every series that appears in any panel
        for h_, l0 in zip(*ax.get_legend_handles_labels()):
            hl.setdefault(l0, h_)
    h, l_ = list(hl.values()), list(hl)
    order = [l_.index(x) for x in ["Ariadne, " + KIND_NAME[k] for k in ("optimised", "encoder", "optimised_pts",
                                                                         "encoder_pts")] + BASE + list(extra) if x in l_]
    fig.legend([h[j] for j in order], [l_[j] for j in order], loc="upper center", ncol=3 if wrap else 4,
               fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, 0.0))   # below the axes (bbox_inches="tight" keeps it)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def examples(a):
    """One row per --examples item: the stored points, Ariadne's decoded samples (optimised tokens at --ex-nmax, from
    token_search --keep-dir), and each classical codec at the setting its operational curve uses at Ariadne's rate
    (of the settings on its Chamfer front, the cheapest one at or above Ariadne's bits per point, so the codec gets
    at least as many bits; re-coded with recode()), every decoded point
    coloured by its distance to the true surface (log scale, spacings). -> <out>/geometry_rd_examples.png / .pdf"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from ariadne.joint.registry import load_registry
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    reg = load_registry()
    ar = ariadne_rows([d for d in a.ariadne.split(",") if d])
    specs = [(x.split(":")[0], int(x.split(":")[1])) for x in a.examples.split(",") if x]
    rng = np.random.default_rng(0)
    norm = LogNorm(vmin=0.01, vmax=3.0)
    cols = ["truth", "Ariadne"] + BASE
    fig, axs = plt.subplots(len(specs), len(cols), figsize=(2.6 * len(cols), 2.9 * len(specs)), squeeze=False,
                            subplot_kw=dict(projection="3d"))
    im = None
    for rr, (ds, i) in enumerate(specs):
        _, it, mesh, _, _, _ = load_item(ds, i, reg, a.seed, a.meshes)
        P, s, lo = it.P, it.sbar, it.P.min(0)
        z = np.load(Path(a.keep) / f"{ds}_{i}.npz")
        if z["P"].shape != P.shape or np.abs(z["P"] - P).max() > 1e-4 * it.ext:
            raise SystemExit(f"{ds} {i}: kept points differ from the item")
        labels = json.loads(str(z["labels"]))
        k = next(j for j, lab in enumerate(labels) if lab.startswith(f"n{a.ex_nmax} search"))
        ra = ar[(ds, i, a.ex_nmax, "optimised")]
        sets = {"truth": (P, None, f"stored points\n{len(P):,} points\n"),
                "Ariadne": (np.asarray(z[f"X{k}"], np.float64), np.asarray(z[f"d{k}"], np.float64),
                            f"Ariadne, optimised tokens (n{a.ex_nmax})\n{ra['bits_per_point']:.2f} b/pt\n"
                            f"acc {ra['acc']:.3f}, missed {100 * ra['missed']:.1f}%")}
        js = json.loads(next(Path(d) / f"{ds}_{i}.json" for d in a.baselines.split(",")         # first dir that has it
                             if (Path(d) / f"{ds}_{i}.json").exists()).read_text())
        for m in BASE:
            # the settings on the codec's Chamfer front; shown: the cheapest one at or above Ariadne's rate (the codec
            # gets at least as many bits), else the most expensive one
            front = list({id(r): r for _, r in op_curve([r for r in js["rows"] if r["method"] == m])}.values())
            if not front:
                sets[m] = (np.zeros((0, 3)), np.zeros(0), f"{m}\n(no setting)")
                continue
            above = [r for r in front if r["bits_per_point"] >= ra["bits_per_point"]]
            r = min(above, key=lambda r: r["bits_per_point"]) if above else max(front, key=lambda r: r["bits_per_point"])
            X, nbits = recode(r, P, lo, it.ext)
            if abs(nbits - r["bits"]) > 64:
                log(f"  {ds} {i} {m}: re-coded {nbits} bits vs {r['bits']:.0f} stored")
            _, _, d = mesh.closest(X)
            tag = f"q {r['q']}" if m == "Draco" else (f"depth {r['depth']}" + (
                f", node 2^{r['node_log2']}" if m == "G-PCC trisoup" else ""))
            sets[m] = (X, d / s, f"{m} ({tag})\n{r['bits_per_point']:.2f} b/pt\nacc "
                                 f"{'-' if r['acc'] is None else format(r['acc'], '.3f')}, missed {100 * r['missed']:.1f}%")
        box = np.ptp(P, 0) + 1e-9
        for c, key in enumerate(cols):
            ax = axs[rr, c]
            X, d, title = sets[key]
            ax.view_init(elev=22, azim=-60)
            ax.set_box_aspect(box, zoom=1.25)
            ax.set_xlim(P[:, 0].min(), P[:, 0].max())
            ax.set_ylim(P[:, 1].min(), P[:, 1].max())
            ax.set_zlim(P[:, 2].min(), P[:, 2].max())
            ax.set_axis_off()
            ax.set_title(title, fontsize=7)
            if not len(X):
                continue
            sp = np.sort(rng.choice(len(X), min(len(X), a.max_points), replace=False))
            ms = 0.2 if len(sp) > 50000 else (0.6 if len(sp) > 10000 else 2.0)
            if d is None:
                ax.scatter(X[sp, 0], X[sp, 1], X[sp, 2], c="0.55", s=ms, linewidths=0, rasterized=True)
            else:
                im = ax.scatter(X[sp, 0], X[sp, 1], X[sp, 2], c=np.clip(d[sp], norm.vmin, None), s=ms, cmap="magma",
                                norm=norm, linewidths=0, rasterized=True)
        axs[rr, 0].text2D(-0.14, 0.5, f"{NAME[ds]} {i}", transform=axs[rr, 0].transAxes, rotation=90, va="center",
                          fontsize=8)
    if im is not None:
        cb = fig.colorbar(im, ax=axs, shrink=0.6, pad=0.01)
        cb.set_label("distance to the true surface (point spacings, log)", fontsize=7)
        cb.ax.tick_params(labelsize=7)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"geometry_rd_examples.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log(f"wrote {out}/geometry_rd_examples.png / .pdf")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["baselines", "report", "examples"])
    ap.add_argument("--runs", default="abc:24,thingi10k:24,gso:24")
    ap.add_argument("--draco", default="-4,-3,-2,-1,0,1,2,3,4", help="Draco bits relative to the native depth D0")
    ap.add_argument("--octree", default="-5,-4,-3,-2,-1,0,1,2,3", help="G-PCC octree depths relative to D0")
    ap.add_argument("--trisoup", default="-1:2,0:2,0:3,1:2,1:3,1:4,2:3,2:4,2:5",
                    help="G-PCC trisoup depth (relative to D0) : node size log2")
    ap.add_argument("--meshes", default="/path/to/scratch/ariadne/shapes/meshes")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="/path/to/scratch/ariadne/geometry_rd_public/baselines",
                    help="baselines: the per-item JSON dir; report: the output dir (tables, figure)")
    ap.add_argument("--baselines", default="/path/to/scratch/ariadne/geometry_rd_public/baselines",
                    help="report: the baselines' per-item JSON dir (examples: a comma list, first match wins)")
    ap.add_argument("--ariadne", default="",
                    help="report: comma list of token_search.py eval output dirs (later ones override earlier ones)")
    ap.add_argument("--ariadne-points", default="",
                    help="report (opt-in): token_search.py eval --shape-field points output dirs (corpus field from the "
                         "stored points + normals); shown as extra token kinds")
    ap.add_argument("--learned", default="",
                    help="report (opt-in): learned_pcc_baseline.py score output dirs (SparsePCGC rows on the same items) "
                         "-> extra per-item / summary keys in rd_table.json, rd_learned.md, geometry_rd_learned.png")
    ap.add_argument("--vfill", default="",
                    help="report (opt-in): a levelset_mesh_eval.py vfill output dir -> vfill_table.md (accuracy only)")
    ap.add_argument("--examples", default="thingi10k:222,superwing:533",
                    help="examples: dataset:item list (each needs a --keep npz and a baselines JSON)")
    ap.add_argument("--keep", default="/path/to/scratch/ariadne/code_opt/geometry_samples/keep",
                    help="examples: token_search --keep-dir with the items' decoded samples at --ex-nmax")
    ap.add_argument("--ex-nmax", type=int, default=32)
    ap.add_argument("--acc-cols", type=int, default=0, help="opt-in: the accuracy-only figure in rows of this many "
                    "panels (the paper: 3)")
    ap.add_argument("--us-spelling", action="store_true", help="opt-in (27 Oct 2026, the paper): 'optimized' in the "
                    "figure and table labels")
    ap.add_argument("--acc-all", action="store_true", help="report, opt-in (12 Nov 2026, the paper): acc = the mean "
                    "distance over every decoded vertex (acc_all), for Ariadne and the codecs; the 3 s window's mean "
                    "stays as acc_win")
    ap.add_argument("--max-points", type=int, default=60000)
    a = ap.parse_args()
    {"baselines": baselines, "report": report, "examples": examples}[a.mode](a)


if __name__ == "__main__":
    main()
