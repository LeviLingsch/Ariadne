#!/usr/bin/env python
"""Geometry error vs local surface curvature, and curvature-adaptive leaves (18 Oct 2026).

Question: do the geometry codecs fail where the surface bends tightly (wing leading edges, car mirrors), and is that the
field model, the 23-bit token, or the leaf size? Then: do leaves split by curvature (instead of by point count only)
help at equal bits?

decode (GPU job, per test item) saves the decoded points of every method and their rows:
  ls_ft          the side-aware signed level-set fine-tune (train_levelset_ft.py --nearest-side; levelset_codec)
  ls_exact_sa    its exact continuous field through the same dense decoder (no tokenizer, no lattice)
  ls_exact       the plain signed field (blends both skins of thin parts), same decoder
  ls_lat3_sa     the side-aware field on a 3^3 trilinear lattice per leaf with exact values (levelset_geometry: the
                 representation at this leaf size without a token)
  hf_ft          the height-field Ariadne fine-tune (heightfield_ariadne.py functions, unchanged)
  gpcc_d<depth>  G-PCC octree at a depth (raw voxel centres and + MLS projection, as heightfield_geometry.gpcc_mls)
  *_ad<tau>      ls_ft / ls_lat3_sa on curvature-adaptive leaves: every leaf of the n_max cache whose points bend
                 more than tau within it (90th percentile of kappa_i h > tau: the turning angle in radians over a leaf
                 half-size h) is split into octants (recursively, at most --max-extra levels, leaves of fewer than
                 --min-pts points stay); bits = leaf tree + 23 per leaf as always (geometry_codec.octree_bits_leaves
                 counts the deeper tree)
fields (CPU, per test item) decodes the exact side-aware field with other blending settings (VField: k nearest same-side
  neighbours, weight 1 / (d^p + (eps sbar)^p); the default field is k 8, p 2, eps 1) through the same dense decoder:
  tags ls_exact_sa_k<k>p<p>e<eps>_n<n_max>, rows in rows_fields.json.
analyze (CPU) bins the errors by the local radius of curvature R of the nearest true point, in median spacings:
  kappa_i = 75th percentile over the 16 nearest points j of |n_j - n_i| / |p_j - p_i| (source normals), over the
  neighbours facing less than 120 deg away (a thin part's other skin is not curvature; a 90 deg edge is); R = 1 / kappa.
  Points with an opposite-facing neighbour (> 120 deg) within 3 spacings are flagged "thin" and reported separately.
  accuracy per bin = mean point-to-plane distance of the decoded samples whose nearest true point is in the bin (samples
  within 3 spacings, as levelset_geometry.score); completeness per bin = mean distance from the bin's true points to the
  nearest decoded sample; error share = the bin's part of the summed sample error.

  python scripts/joint/levelset_curvature.py decode --runs superwing_507 --out $SCRATCH/ariadne/levelset_curvature
  python scripts/joint/levelset_curvature.py analyze --runs superwing_507,drivaernet_76 \
      --out $SCRATCH/ariadne/levelset_curvature --render renders/levelset_curvature
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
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

from ariadne.dataloader.region_patches import knn_edges                             # noqa: E402
from ariadne.joint.format import JointDataset                                       # noqa: E402
from ariadne.joint.patch_cache import LeafCache                                     # noqa: E402
from ariadne.joint.registry import load_registry                                    # noqa: E402

AE = Path("/path/to/work/ariadne/AE")
CK_LS = AE / "Ariadne_lsft_sdn3" / "ckpt_final.pt"
CK_HF = AE / "Ariadne_hfft_ext" / "ckpt_final.pt"
NAME = {"nasa_crm": "NASA CRM", "drivaernet": "DrivAerNet++", "superwing": "SuperWing"}


def load_module(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


LC = load_module("levelset_codec", HERE / "levelset_codec.py")
LS, GC = LC.LS, LC.GC
TOKEN_BITS = 23


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ── curvature-adaptive leaves ────────────────────────────────────────────────────────────────────────────────────────
def adaptive_cache(P, kappa, lc, tau, min_pts=4, max_extra=4, q=90):
    """Split the leaves of `lc` whose points bend more than tau within them (q-th percentile of kappa h > tau) into
    octants (recursively) -> LeafCache with the same conventions (depth below the base grid, kNN graph of
    build_leaf_cache)."""
    center, half = np.asarray(lc.center, np.float64), np.asarray(lc.half, np.float64)
    depth, perm, count = np.asarray(lc.depth, np.int64), np.asarray(lc.perm, np.int64), np.asarray(lc.count, np.int64)
    start = np.concatenate([[0], np.cumsum(count)[:-1]])
    out = []
    stack = [(center[l], half[l], int(depth[l]), perm[start[l]:start[l] + count[l]], 0) for l in range(len(count))][::-1]
    while stack:
        c, h, d, ids, e = stack.pop()
        if len(ids) < min_pts or e >= max_extra or np.percentile(kappa[ids], q) * h <= tau:
            out.append((c, h, d, ids))
            continue
        b = (P[ids] - c) >= 0
        code = b[:, 0] * 1 + b[:, 1] * 2 + b[:, 2] * 4
        for q in np.unique(code)[::-1]:
            sgn = np.array([1 if q & 1 else -1, 1 if q & 2 else -1, 1 if q & 4 else -1], np.float64)
            stack.append((c + 0.5 * h * sgn, 0.5 * h, d + 1, ids[code == q], e + 1))
    C = np.stack([o[0] for o in out])
    H = np.array([o[1] for o in out])
    D = np.array([o[2] for o in out])
    ids = [o[3] for o in out]
    src, dst, _, _ = knn_edges(C, H, int(lc.knn))
    return LeafCache(n_max=int(lc.n_max), phase=0, offset=np.full(3, np.nan),
                     perm=np.concatenate(ids).astype(np.int32), count=np.array([len(i) for i in ids], np.int16),
                     center=np.ascontiguousarray(C), half=H, depth=D.astype(np.int8),
                     edge_ptr=np.searchsorted(dst, np.arange(len(C) + 1)).astype(np.int64),
                     edge_src=src.astype(np.int32), base_div=float(lc.base_div), max_depth=int(lc.max_depth) + max_extra,
                     knn=int(lc.knn))


class VField(LS.Field):
    """Side-aware field with weights 1 / (d^p + (eps sbar)^p) over the k nearest neighbours on the nearest point's side
    (levelset_geometry.Field(nearest_side=True) is k 8, p 2, eps 1)."""

    def __init__(self, P, N, sbar, tree, k=8, p=2.0, eps=1.0, k_near=16):
        super().__init__(P, N, sbar, tree, k=k, nearest_side=True, k_near=max(k_near, 2 * k))
        self.p, self.eps = float(p), float(eps)

    def __call__(self, Y, side=None, chunk=1_000_000):
        f, s = np.empty(len(Y)), np.empty(len(Y))
        for a in range(0, len(Y), chunk):
            y = Y[a:a + chunk]
            dist, nb = self.tree.query(y, self.k_near, workers=self.workers)
            same = (self.N[nb] * self.N[nb[:, :1]]).sum(-1) > 0
            use = same & (np.cumsum(same, 1) <= self.k)
            w = use / (dist ** self.p + (self.eps * self.sbar) ** self.p)
            w /= w.sum(1, keepdims=True)
            h = ((y[:, None, :] - self.P[nb]) * self.N[nb]).sum(-1)
            f[a:a + chunk] = (w * h).sum(1)
            s[a:a + chunk] = 0.5 * (w * h ** 2).sum(1)
        return f, s


def fields(a):
    reg = load_registry()
    for run in a.runs.split(","):
        ds_name, item = run.rsplit("_", 1)
        ds = JointDataset(ds_name)
        it = LC.Item(ds, "test", int(item), (reg[ds_name].get("patch") or {}).get("base_div", 8), nearest_side=True)
        out = Path(a.out) / run
        (out / "points").mkdir(parents=True, exist_ok=True)
        rows_path = out / "rows_fields.json"
        rows = json.loads(rows_path.read_text()) if rows_path.exists() else {}
        lc32 = ds.cache("test", int(item), 32, 0)
        _, _, own32, two32 = LS.leaf_info(lc32, it.N, len(it.P), 70.0)
        log(f"{run}: {len(it.P):,} points, sbar {it.sbar:.4g}")
        for nm in [int(x) for x in a.nmax.split(",") if x]:
            lc = ds.cache("test", int(item), nm, 0)
            for v in a.variants.split(","):
                k, p_, e = v.split(":")
                tag = f"ls_exact_sa_k{k}p{p_}e{e}_n{nm}"
                if tag in rows and not a.redo:
                    continue
                t0 = time.time()
                it2 = copy.copy(it)
                it2.field = VField(it.P, it.N, it.sbar, it.tree, k=int(k), p=float(p_), eps=float(e))
                row, Xt = LC.evaluate_item(it2, lc, "signed", 3, None, two32[own32])
                np.savez_compressed(out / "points" / f"{tag}.npz", X=Xt.astype(np.float32))
                rows[tag] = dict(tag=tag, bits_per_point=row["bits_per_point"], k=int(k), p=float(p_), eps=float(e),
                                 **{x: row[x] for x in ("accuracy", "spurious_frac", "completeness", "missed_frac",
                                                        "samples")})
                rows_path.write_text(json.dumps(rows, indent=1))
                log(f"  {tag:30s} acc {row['accuracy']['mean']:.4f} spur {100 * row['spurious_frac']:.2f}% comp "
                    f"{row['completeness']:.3f} ({time.time() - t0:.0f} s)")
    log("done")


# ── methods ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def lattice_floor(it, lc, k=3):
    """The side-aware field on a k^3 trilinear lattice per leaf (exact sampled values), marching-cubes decode."""
    center, half = np.asarray(lc.center, np.float64), np.asarray(lc.half, np.float64)
    C = LS.sample_values(it.field, center, half, k, "signed")
    X, _ = LS.decode(C, k, "trilinear", "signed", "mc", center, half, it.sbar)
    tb, _, _ = GC.octree_bits_leaves(center, half, it.lo, it.ext, it.base_div)
    return LS.thin(X, it.lo, it.sbar), (tb + TOKEN_BITS * len(center)) / len(it.P)


def hf_points(HA, coder, it, lc):
    """heightfield_ariadne.evaluate's Ariadne path, returning the decoded samples."""
    pt = HA.build_patches(it.P, it.N, lc)
    pt["c_leaf"], pt["h_leaf"] = np.asarray(lc.center, np.float64), np.asarray(lc.half, np.float64)
    tb, pb, eb = HA.bits(pt, it.lo, it.ext, it.base_div)
    sp, su, sv = HA.sample_uv(pt, it.sbar)
    (_, ws), _, _ = coder.code(pt, it.ext, [(pt["pidx"], pt["u"], pt["v"]), (sp, su, sv)], "3d")
    return HA.surface(pt, sp, su, sv, ws), (tb + pb + eb) / len(it.P)


def gpcc_points(BL, it, depth, k=16):
    """G-PCC octree at `depth`: raw voxel centres and the decoder-side MLS projection (heightfield_geometry.gpcc_mls)."""
    cell = it.ext / (1 << depth)
    Q = np.unique(np.clip(np.floor((it.P - it.lo) / cell).astype(np.int64), 0, (1 << depth) - 1), axis=0)
    nbytes, Qd = BL.gpcc(Q)
    X = it.lo + (np.unique(np.rint(Qd).astype(np.int64), axis=0) + 0.5) * cell
    _, nb = cKDTree(X).query(X, min(k, len(X)), workers=-1)
    Cn = X[nb].mean(1)
    Qc = X[nb] - Cn[:, None, :]
    _, V = np.linalg.eigh(np.einsum("nki,nkj->nij", Qc, Qc))
    m = V[:, :, 0]
    Y = X - ((X - Cn) * m).sum(1, keepdims=True) * m
    return X, Y, 8.0 * nbytes / len(it.P)


def decode(a):
    import torch
    dev = a.device if torch.cuda.is_available() else "cpu"
    reg = load_registry()
    HA = load_module("heightfield_ariadne", HERE / "heightfield_ariadne.py")
    BL = load_module("geometry_codec_baselines", HERE / "geometry_codec_baselines.py")
    ls_coder = GC.Coder(str(a.ls_ckpt), dev, chunk_q=4_000_000)
    hf_coder = None if a.only_ft else HA.HFCoder.from_ckpt(str(a.hf_ckpt), dev)
    for run in a.runs.split(","):
        ds_name, item = run.rsplit("_", 1)
        ds = JointDataset(ds_name)
        it = LC.Item(ds, "test", int(item), (reg[ds_name].get("patch") or {}).get("base_div", 8), nearest_side=True,
                     field_k=a.field_k)
        it_plain = copy.copy(it)
        it_plain.field = LS.Field(it.P, it.N, it.sbar, it.tree)
        out = Path(a.out) / run
        (out / "points").mkdir(parents=True, exist_ok=True)
        rows_path = out / ("rows.json" if a.ls_tag == "ls_ft" else f"rows_{a.ls_tag}.json")
        rows = json.loads(rows_path.read_text()) if rows_path.exists() else {}
        lc32 = ds.cache("test", int(item), 32, 0)
        _, _, own32, two32 = LS.leaf_info(lc32, it.N, len(it.P), 70.0)
        two_pt = two32[own32]
        kappa, _ = curvature(it.P, it.N, it.tree, it.sbar)
        log(f"{run}: {len(it.P):,} points, sbar {it.sbar:.4g}")

        def keep(tag, X, bits, extra=None):
            t0 = time.time()
            np.savez_compressed(out / "points" / f"{tag}.npz", X=np.asarray(X, np.float32))
            sc = LS.score(np.asarray(X, np.float64), it.P, it.N, it.tree, it.sbar, two_pt)
            rows[tag] = dict(tag=tag, bits_per_point=float(bits), **sc, **(extra or {}))
            rows_path.write_text(json.dumps(rows, indent=1))
            log(f"  {tag:22s} {bits:6.3f} b/pt | acc {sc['accuracy']['mean']:.4f} comp {sc['completeness']:.3f} "
                f"missed {100 * sc['missed_frac']:.2f}% | {sc['samples']:,} samples ({time.time() - t0:.0f} s)")

        def skip(tag):
            return tag in rows and (out / "points" / f"{tag}.npz").exists() and not a.redo

        for nm in [int(x) for x in a.nmax.split(",") if x]:
            lc = ds.cache("test", int(item), nm, 0)
            for tag, f in ((f"{a.ls_tag}_n{nm}", lambda: LC.evaluate_item(it, lc, "signed", 3, ls_coder, two_pt)),
                           (f"ls_exact_sa_n{nm}", lambda: LC.evaluate_item(it, lc, "signed", 3, None, two_pt)),
                           (f"ls_exact_n{nm}", lambda: LC.evaluate_item(it_plain, lc, "signed", 3, None, two_pt))):
                if a.only_ft and not tag.startswith(a.ls_tag):
                    continue
                if not skip(tag):
                    row, Xt = f()
                    keep(tag, Xt, row["bits_per_point"], dict(leaves=row["leaves"], relL1=row["relL1"]))
            if a.only_ft:
                continue
            if not skip(f"ls_lat3_sa_n{nm}"):
                X, b = lattice_floor(it, lc)
                keep(f"ls_lat3_sa_n{nm}", X, b, dict(leaves=int(len(lc.center))))
            if not skip(f"hf_ft_n{nm}"):
                X, b = hf_points(HA, hf_coder, it, lc)
                keep(f"hf_ft_n{nm}", X, b)
            for th in [float(x) for x in a.tau.split(",") if x] if nm in [int(x) for x in a.ad_nmax.split(",")] else []:
                tag = f"_ad{th:g}_n{nm}"
                if skip("ls_ft" + tag) and skip("ls_lat3_sa" + tag):
                    continue
                lca = adaptive_cache(it.P, kappa, lc, th, a.min_pts, a.max_extra)
                extra = dict(leaves=int(len(lca.center)), base_leaves=int(len(lc.center)), tau=th, base_n_max=nm,
                             max_depth_gain=int(np.asarray(lca.depth).max() - np.asarray(lc.depth).max()))
                log(f"  adaptive tau {th:g} on n{nm}: {len(lc.center):,} -> {len(lca.center):,} leaves")
                if not skip("ls_lat3_sa" + tag):
                    X, b = lattice_floor(it, lca)
                    keep("ls_lat3_sa" + tag, X, b, extra)
                if not skip("ls_ft" + tag):
                    row, Xt = LC.evaluate_item(it, lca, "signed", 3, ls_coder, two_pt)
                    keep("ls_ft" + tag, Xt, row["bits_per_point"], dict(extra, relL1=row["relL1"]))
        for d in [] if a.only_ft else [int(x) for x in (a.gpcc_depths_crm if ds_name == "nasa_crm" else
                                                        a.gpcc_depths).split(",") if x]:
            if skip(f"gpcc_d{d}_raw") and skip(f"gpcc_d{d}_mls"):
                continue
            X, Y, b = gpcc_points(BL, it, d)
            keep(f"gpcc_d{d}_raw", X, b)
            keep(f"gpcc_d{d}_mls", Y, b)
    log("done")


# ── analysis ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def curvature(P, N, tree, sbar, k=16, q=75, cos_max=-0.5):
    """-> kappa (1 / length): q-th percentile over the k nearest points facing less than 120 deg away of
    |n_j - n_i| / |p_j - p_i|; thin (bool): an opposite-facing (> 120 deg) neighbour within 3 sbar."""
    d, nb = tree.query(P, k + 1, workers=-1)
    d, nb = d[:, 1:], nb[:, 1:]
    dot = (N[nb] * N[:, None, :]).sum(-1)
    r = np.linalg.norm(N[nb] - N[:, None, :], axis=-1) / np.maximum(d, 1e-12)
    r = np.where(dot > cos_max, r, np.nan)
    kap = np.nanpercentile(np.where(np.isnan(r).all(1, keepdims=True), 0.0, r), q, axis=1)
    thin = ((dot <= cos_max) & (d <= 3 * sbar)).any(1)
    return kap, thin


R_EDGES = np.array([0, 3, 10, 30, 100, np.inf])            # radius of curvature, median spacings
R_LABEL = ["< 3", "3-10", "10-30", "30-100", "> 100"]


def binned(X, P, N, tree, sbar, rbin, nb_bins):
    d1, j = tree.query(X, workers=-1)
    d2 = np.abs(((X - P[j]) * N[j]).sum(1)) / sbar
    near = d1 <= 3 * sbar
    b = rbin[j][near]
    e = d2[near]
    comp = cKDTree(X).query(P, workers=-1)[0] / sbar
    acc = np.array([e[b == i].mean() if (b == i).any() else np.nan for i in range(nb_bins)])
    share = np.array([e[b == i].sum() for i in range(nb_bins)]) / e.sum()
    cmp_ = np.array([comp[rbin == i].mean() if (rbin == i).any() else np.nan for i in range(nb_bins)])
    miss = np.array([(comp[rbin == i] > 3).mean() if (rbin == i).any() else np.nan for i in range(nb_bins)])
    return dict(acc=acc.tolist(), share=share.tolist(), comp=cmp_.tolist(), missed=miss.tolist(),
                acc_all=float(e.mean()), samples=int(len(X)))


def analyze(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    reg = load_registry()
    out, ren = Path(a.out), Path(a.render)
    ren.mkdir(parents=True, exist_ok=True)
    runs = a.runs.split(",")
    res = {}
    md = ["# Geometry error vs local curvature (18 Oct 2026)\n",
          "R = local radius of curvature at the nearest true point (from the source normals of its 16 nearest points), in "
          "median point spacings. accuracy = mean point-to-plane distance of the decoded samples (within 3 spacings) "
          "whose nearest true point has that R; share = the bin's part of all sample error; completeness = true points "
          "-> nearest decoded sample. Errors in median spacings.\n"]
    nb = len(R_LABEL)
    for run in runs:
        ds_name, item = run.rsplit("_", 1)
        ds = JointDataset(ds_name)
        it = LC.Item(ds, "test", int(item), (reg[ds_name].get("patch") or {}).get("base_div", 8))
        kap, thin = curvature(it.P, it.N, it.tree, it.sbar)
        R = 1.0 / np.maximum(kap, 1e-12) / it.sbar
        rbin = np.clip(np.searchsorted(R_EDGES, R, side="right") - 1, 0, nb - 1)
        rbin[thin] = nb                                                    # thin parts: their own bin
        rows = json.loads((out / run / "rows.json").read_text())
        for extra in sorted((out / run).glob("rows_*.json")):
            rows.update(json.loads(extra.read_text()))
        frac = [float((rbin == i).mean()) for i in range(nb + 1)]
        halves = {nm: float(np.median(np.asarray(ds.cache("test", int(item), nm, 0).half)) / it.sbar)
                  for nm in (16, 32, 64)}
        r = dict(points=len(it.P), frac=frac, leaf_half_sbar=halves, methods={})
        for tag in sorted(rows):
            p = out / run / "points" / f"{tag}.npz"
            if p.exists():
                r["methods"][tag] = dict(binned(np.load(p)["X"].astype(np.float64), it.P, it.N, it.tree, it.sbar, rbin,
                                                nb + 1), bits=rows[tag]["bits_per_point"],
                                         **{k: rows[tag][k] for k in ("leaves", "base_leaves", "tau") if k in rows[tag]})
        res[run] = r
        log(f"{run}: points per R bin " + " ".join(f"{l}: {100 * f:.1f}%" for l, f in zip(R_LABEL + ["thin"], frac)))
    (out / "curvature_bins.json").write_text(json.dumps(res, indent=1))
    show = [("ls_exact_n32", "level set, plain field, exact", "#2ca02c", "--"),
            ("ls_exact_sa_n32", "level set, side-aware field, exact", "#17becf", "--"),
            ("ls_lat3_sa_n32", "level set, side-aware, 3^3 lattice exact (32-pt leaves)", "#bcbd22", ":"),
            ("ls_ft_n32", "level set, side-aware, Ariadne fine-tuned (32-pt leaves)", "#d62728", "-"),
            ("hf_ft_n32", "height field, Ariadne fine-tuned (32-pt leaves)", "#1f77b4", "-"),
            ("gpcc", "strongest G-PCC at a similar rate", "#ff7f0e", "-")]
    fig, axs = plt.subplots(2, len(runs), figsize=(6.0 * len(runs), 9.0), dpi=130, squeeze=False)
    x = np.arange(nb + 1)
    for c, run in enumerate(runs):
        r = res[run]
        M = r["methods"]
        g = [t for t in M if t.startswith("gpcc")]
        ref = M.get("ls_ft_n32", {}).get("bits", 2.0)
        gbest = min(g, key=lambda t: (abs(np.log(M[t]["bits"] / ref)), M[t]["acc_all"])) if g else None
        for tag, lab, col, ls_ in show:
            t = gbest if tag == "gpcc" else tag
            if t not in M:
                continue
            axs[0][c].plot(x, M[t]["acc"], "o" + ls_, color=col, label=f"{lab} ({M[t]['bits']:.2f} b/pt)")
            axs[1][c].plot(x, M[t]["comp"], "o" + ls_, color=col, label=lab)
        for ax, yl in ((axs[0][c], "accuracy (spacings)"), (axs[1][c], "completeness (spacings)")):
            ax.set_yscale("log")
            ax.set_xticks(x, [f"{l}\n({100 * f:.1f}%)" for l, f in zip(R_LABEL + ["thin"], r["frac"])])
            ax.set_xlabel("radius of curvature R (median spacings; share of points)")
            ax.set_ylabel(yl)
            ax.grid(alpha=0.3, which="both")
        axs[0][c].set_title(f"{NAME.get(run.rsplit('_', 1)[0], run)} (test {run.rsplit('_', 1)[1]}); 32-pt leaf "
                            f"half-size ~{r['leaf_half_sbar'][32]:.1f} spacings", fontsize=10)
        axs[0][c].legend(fontsize=6.5)
    fig.suptitle("Where the geometry error sits: error vs local radius of curvature", fontsize=11)
    fig.tight_layout()
    fig.savefig(ren / "error_vs_curvature.png")
    # rd: count-based vs adaptive leaves (overall and the tightest bins)
    fig, axs = plt.subplots(2, len(runs), figsize=(6.0 * len(runs), 9.0), dpi=130, squeeze=False)
    for c, run in enumerate(runs):
        M = res[run]["methods"]
        for fam, col in (("ls_ft", "#d62728"), ("ls_lat3_sa", "#bcbd22")):
            base = sorted([t for t in M if t.startswith(fam + "_n")], key=lambda t: M[t]["bits"])
            for row, key in ((0, "acc_all"), (1, "tight")):
                val = (lambda t: M[t]["acc_all"]) if key == "acc_all" else (lambda t: np.nanmean(M[t]["acc"][:2]))
                axs[row][c].plot([M[t]["bits"] for t in base], [val(t) for t in base], "o-", color=col,
                                 label=f"{fam}: count-based leaves (n16/32/64)")
                taus = sorted({M[t]["tau"] for t in M if t.startswith(fam + "_ad") and "tau" in M[t]}, reverse=True)
                for th, mk in zip(taus, ("^", "s", "D", "v")):
                    ad = sorted([t for t in M if t.startswith(f"{fam}_ad{th:g}_")], key=lambda t: M[t]["bits"])
                    if ad:
                        axs[row][c].plot([M[t]["bits"] for t in ad], [val(t) for t in ad], mk + "--", color=col,
                                         alpha=0.7, label=f"{fam}: adaptive, split where kappa h > {th:g}")
        for row, yl in ((0, "accuracy, all samples (spacings)"), (1, "accuracy, R < 10 spacings")):
            ax = axs[row][c]
            ax.set_xscale("log"); ax.set_yscale("log")
            ax.set_xlabel("bits per true point"); ax.set_ylabel(yl)
            ax.grid(alpha=0.3, which="both")
        axs[0][c].set_title(NAME.get(run.rsplit("_", 1)[0], run), fontsize=10)
        axs[0][c].legend(fontsize=6.5)
    fig.suptitle("Curvature-adaptive leaves vs count-based leaves (level set; red = Ariadne fine-tuned, olive = exact "
                 "3^3 lattice)", fontsize=11)
    fig.tight_layout()
    fig.savefig(ren / "adaptive_leaves_rd.png")
    # tables
    for run in runs:
        r = res[run]
        M = r["methods"]
        md.append(f"\n## {NAME.get(run.rsplit('_', 1)[0], run)} (test {run.rsplit('_', 1)[1]}, {r['points']:,} points; "
                  f"leaf half-size n16 / n32 / n64 ~ {r['leaf_half_sbar'][16]:.1f} / {r['leaf_half_sbar'][32]:.1f} / "
                  f"{r['leaf_half_sbar'][64]:.1f} spacings)\n")
        md.append("| method | bits/pt | " + " | ".join(f"acc R {l} ({100 * f:.1f}% pts)" for l, f in
                                                       zip(R_LABEL + ["thin"], r["frac"])) + " | acc all | "
                  "error share R < 10 | missed R < 3 |")
        md.append("|---|---:|" + "---:|" * (nb + 4))
        for t in sorted(M, key=lambda t: (t.split("_n")[0], M[t]["bits"])):
            m = M[t]
            md.append(f"| {t} | {m['bits']:.2f} | " + " | ".join("-" if not np.isfinite(v) else f"{v:.3f}"
                                                                for v in m["acc"]) +
                      f" | {m['acc_all']:.3f} | {100 * (m['share'][0] + m['share'][1]):.0f}% | "
                      f"{100 * m['missed'][0]:.2f}% |")
    (ren / "curvature_table.md").write_text("\n".join(md) + "\n")
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    log(f"wrote {ren / 'error_vs_curvature.png'}, {ren / 'adaptive_leaves_rd.png'}, {ren / 'curvature_table.md'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["decode", "fields", "analyze"])
    ap.add_argument("--variants", default="8:2:1,4:2:1,2:2:1,1:2:1,8:4:1,4:4:0.25",
                    help="fields mode: k:p:eps field variants (k neighbours, weight power, regulariser in sbar)")
    ap.add_argument("--runs", default="superwing_507,drivaernet_76")
    ap.add_argument("--nmax", default="16,32,64")
    ap.add_argument("--ad-nmax", default="32,64", help="count-based leaf sizes the adaptive split starts from")
    ap.add_argument("--tau", default="2,1,0.5", help="split leaves where the 90th percentile of kappa h exceeds this")
    ap.add_argument("--min-pts", type=int, default=4)
    ap.add_argument("--max-extra", type=int, default=4, help="max extra octree levels below a count-based leaf")
    ap.add_argument("--gpcc-depths", default="9,10")
    ap.add_argument("--gpcc-depths-crm", default="11,12")
    ap.add_argument("--ls-ckpt", default=str(CK_LS))
    ap.add_argument("--ls-tag", default="ls_ft", help="tag prefix of the level-set checkpoint's rows (rows_<tag>.json "
                                                      "unless ls_ft)")
    ap.add_argument("--field-k", type=int, default=8, help="the checkpoint's field neighbours (train --field-k)")
    ap.add_argument("--only-ft", action="store_true", help="decode only the level-set checkpoint at count-based leaves")
    ap.add_argument("--hf-ckpt", default=str(CK_HF))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--render", default="renders/levelset_curvature")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    {"decode": decode, "fields": fields, "analyze": analyze}[a.mode](a)


if __name__ == "__main__":
    main()
