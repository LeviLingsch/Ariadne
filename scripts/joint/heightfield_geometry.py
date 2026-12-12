#!/usr/bin/env python
"""Exact-floor study of a per-patch HEIGHT-FIELD geometry representation (16 Oct 2026; CPU only).

Represent a surface item not by its points but as a set of local height fields, one per patch:
  patch    an octree leaf of the item's own n_max cache (the same leaf tree as route A of geometry_codec.py: its side
           information is the leaf tree, scored with geometry_codec.octree_bits_leaves);
  frame    n = the mean SOURCE-MESH normal of the patch's points (geometry_codec.source_normals: PCA normals are wrong on
           anisotropic grids), sent as a q-bit octahedral code; t1, t2 = a fixed function of the decoded normal;
  height   w(u, v) over the patch's tangent plane, coordinates in units of the leaf half-size h with the origin at the
           leaf centre (both known from the tree): u = (p - c) . t1 / h, v = (p - c) . t2 / h, w = (p - c) . n / h;
  split    where the patch is not single-valued over its plane (some normal more than --max-angle from the patch's), its
           points are split by normal orientation (recursively); every sub-patch has its own normal, height field and a
           (u, v) domain box (4 x 4 bits), plus one split flag per leaf;
  decode   every patch's height field is evaluated on a (u, v) grid of spacing ~ the median point spacing, mapped to 3D
           and clipped to its leaf box (and to its domain box when it has one): the decoded SURFACE samples.
The height field is the best least-squares fit of a small model, a stand-in for what one 23-bit token could carry:
  bilinear k x k grid over [-1, 1]^2 (k = 2, 3, 4; linear extrapolation outside; light smoothness on empty nodes) or a
  quadric (6 coefficients). Coefficients are exact (float): this is the representation's floor, not a codec.
Bits per point (nominal) = leaf tree + per patch (q normal bits + 23 token bits) + per split leaf 1 + per sub-patch 16.
Metrics, in median point spacings (sbar), with the source-mesh normals:
  height error   |w_true - w_fit| h at every true point, along its patch normal (the test the user proposed);
  accuracy       decoded surface samples -> tangent plane of the nearest true point (D2), over samples within 3 sbar of a
                 true point; spurious = fraction of samples farther than 3 sbar (surface where there is none);
  completeness   true points -> nearest decoded sample (D1; limited by the sample spacing ~ 0.5 sbar on average).
Reference: G-PCC octree (and the fine-tuned Ariadne routes A / B) at the same bits per point, from the source-normal
re-score ($SCRATCH/ariadne/geometry_codec_ft_srcnormals).

  python scripts/joint/heightfield_geometry.py --runs superwing_507,drivaernet_76,nasa_crm_22 \
      --out $SCRATCH/ariadne/heightfield
Output: <out>/<run>.json (all rows), <out>/summary.md.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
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

TOKEN_BITS = 23
DOMAIN_BITS = 16


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_module(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


GC = load_module("geometry_codec", HERE / "geometry_codec.py")
TB = load_module("geometry_codec_table", HERE / "geometry_codec_table.py")


# ── normals ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def octa_quantize(n, bits):
    """Unit normals (M, 3) -> their q-bit octahedral reconstruction (q/2 bits per axis)."""
    n = n / np.abs(n).sum(1, keepdims=True)
    x, y, z = n[:, 0], n[:, 1], n[:, 2]
    ox = np.where(z >= 0, x, (1 - np.abs(y)) * np.sign(x + 1e-30))
    oy = np.where(z >= 0, y, (1 - np.abs(x)) * np.sign(y + 1e-30))
    L = 1 << (bits // 2)
    qx = np.clip(np.rint((ox + 1) / 2 * (L - 1)), 0, L - 1) / (L - 1) * 2 - 1
    qy = np.clip(np.rint((oy + 1) / 2 * (L - 1)), 0, L - 1) / (L - 1) * 2 - 1
    zz = 1 - np.abs(qx) - np.abs(qy)
    xx = np.where(zz >= 0, qx, (1 - np.abs(qy)) * np.sign(qx + 1e-30))
    yy = np.where(zz >= 0, qy, (1 - np.abs(qx)) * np.sign(qy + 1e-30))
    m = np.stack([xx, yy, zz], 1)
    return m / np.linalg.norm(m, axis=1, keepdims=True)


def frame(n):
    a = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    t1 = np.cross(n, a)
    t1 /= np.linalg.norm(t1)
    return t1, np.cross(n, t1)


# ── height-field models (normalised patch coordinates) ──────────────────────────────────────────────────────────────
def bilinear_basis(u, v, k):
    """(len(u), k*k) bilinear hat basis on a k x k grid over [-1, 1]^2, linearly extrapolated outside."""
    d = 2.0 / (k - 1)
    i = np.clip(np.floor((u + 1) / d), 0, k - 2).astype(np.int64)
    j = np.clip(np.floor((v + 1) / d), 0, k - 2).astype(np.int64)
    tu, tv = (u + 1) / d - i, (v + 1) / d - j
    B = np.zeros((len(u), k * k))
    r = np.arange(len(u))
    for di, wu in ((0, 1 - tu), (1, tu)):
        for dj, wv in ((0, 1 - tv), (1, tv)):
            B[r, (i + di) * k + (j + dj)] += wu * wv
    return B


def laplacian(k):
    L = np.zeros((k * k, k * k))
    for i in range(k):
        for j in range(k):
            nb = [(i + a, j + b) for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1)) if 0 <= i + a < k and 0 <= j + b < k]
            L[i * k + j, i * k + j] = len(nb)
            for a, b in nb:
                L[i * k + j, a * k + b] = -1.0
    return L


def quadric_basis(u, v):
    return np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], 1)


class Model:
    """bilinear<k>: k x k bilinear grid (exact coefficients); bilinear2q: the 2 x 2 grid with its 4 corner heights
    uniformly quantised into one 23-bit token (6 + 6 + 6 + 5 bits over [-2, 2] leaf half-sizes) -- a naive,
    non-learned reference for what a token must beat; quadric: 6 exact coefficients."""
    QBITS = (6, 6, 6, 5)

    def __init__(self, name):
        self.name = name
        self.quant = name.endswith("q")
        name = name.rstrip("q")
        self.k = int(name[8:]) if name.startswith("bilinear") else None
        self.R = None if self.k is None else 1e-2 * laplacian(self.k).T @ laplacian(self.k) + 1e-6 * np.eye(self.k ** 2)

    def basis(self, u, v):
        return bilinear_basis(u, v, self.k) if self.k else quadric_basis(u, v)

    def fit(self, u, v, w):
        B = self.basis(u, v)
        R = self.R if self.R is not None else 1e-6 * np.eye(B.shape[1])
        c = np.linalg.solve(B.T @ B + R, B.T @ w)
        if self.quant:
            L = np.array([1 << b for b in self.QBITS], np.float64)
            c = np.clip(np.rint((c + 2.0) / 4.0 * (L - 1)), 0, L - 1) / (L - 1) * 4.0 - 2.0
        return c

    def eval(self, c, u, v):
        return self.basis(u, v) @ c


# ── patches ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def split_patches(ids, N, max_cos, depth=0, max_depth=3):
    """-> list of point-id arrays whose normals are all within the max angle of their mean (split by orientation)."""
    m = N[ids].mean(0)
    if np.linalg.norm(m) > 1e-6 and (N[ids] @ (m / np.linalg.norm(m))).min() >= max_cos or depth >= max_depth \
            or len(ids) < 4:
        return [ids]
    _, V = np.linalg.eigh(N[ids].T @ N[ids])
    e = V[:, -1]
    s = N[ids] @ e >= 0
    if s.all() or not s.any():                      # one-sided spread (e.g. a cone of normals): split along the
        e = V[:, -2]                                  # second direction
        s = N[ids] @ e >= 0
        if s.all() or not s.any():
            return [ids]
    return (split_patches(ids[s], N, max_cos, depth + 1, max_depth)
            + split_patches(ids[~s], N, max_cos, depth + 1, max_depth))


def run_config(P, N, lc, sbar, base_div, lo, ext, model, qbits, max_angle, domain_all, sample_step=1.0,
               keep_samples=False):
    center, half = np.asarray(lc.center, np.float64), np.asarray(lc.half, np.float64)
    perm, count = np.asarray(lc.perm, np.int64), np.asarray(lc.count, np.int64)
    start = np.concatenate([[0], np.cumsum(count)[:-1]])
    max_cos = np.cos(np.radians(max_angle))
    herr = np.zeros(len(P))
    samples = []
    n_patch = n_split_leaves = n_sub = 0
    for l in range(len(count)):
        ids = perm[start[l]:start[l] + count[l]]
        groups = split_patches(ids, N, max_cos)
        split = len(groups) > 1
        n_split_leaves += split
        c, h = center[l], half[l]
        for g in groups:
            n_patch += 1
            n_sub += split
            m = N[g].mean(0)
            m = m / max(np.linalg.norm(m), 1e-12)
            nq = octa_quantize(m[None], qbits)[0]
            t1, t2 = frame(nq)
            D = (P[g] - c) / h
            u, v, w = D @ t1, D @ t2, D @ nq
            coef = model.fit(u, v, w)
            herr[g] = np.abs(w - model.eval(coef, u, v)) * h
            # decoded surface: (u, v) grid, spacing ~ sample_step x sbar, clipped to the leaf box (+ domain box)
            dom = split or domain_all
            if dom:
                lo_u, hi_u = u.min() - 0.1, u.max() + 0.1
                lo_v, hi_v = v.min() - 0.1, v.max() + 0.1
            else:
                lo_u = lo_v = -1.8
                hi_u = hi_v = 1.8
            nu = max(2, int(np.ceil((hi_u - lo_u) * h / (sample_step * sbar))) + 1)
            nv = max(2, int(np.ceil((hi_v - lo_v) * h / (sample_step * sbar))) + 1)
            gu, gv = np.meshgrid(np.linspace(lo_u, hi_u, nu), np.linspace(lo_v, hi_v, nv), indexing="ij")
            gu, gv = gu.ravel(), gv.ravel()
            gw = model.eval(coef, gu, gv)
            X = c + h * (gu[:, None] * t1 + gv[:, None] * t2 + gw[:, None] * nq)
            inside = (np.abs(X - c) <= 1.0001 * h).all(1)
            samples.append(X[inside])
    X = np.concatenate(samples)
    tree_bits, _, _ = GC.octree_bits_leaves(center, half, lo, ext, base_div)
    patch_bits = n_patch * (qbits + TOKEN_BITS)
    extra = n_split_leaves + DOMAIN_BITS * (n_patch if domain_all else n_sub)
    bits = tree_bits + patch_bits + extra
    tP = cKDTree(P)
    d1, j = tP.query(X, workers=-1)
    d2 = np.abs(((X - P[j]) * N[j]).sum(1))
    near = d1 <= 3 * sbar
    comp = cKDTree(X).query(P, workers=-1)[0]
    row = dict(model=model.name, qbits=int(qbits), domain="all" if domain_all else "split", leaves=int(len(count)),
               patches=int(n_patch), split_leaves=int(n_split_leaves), sub_patches=int(n_sub),
               bits_per_point=float(bits / len(P)), tree_bits_per_point=float(tree_bits / len(P)),
               patch_bits_per_point=float(patch_bits / len(P)), extra_bits_per_point=float(extra / len(P)),
               height_err=dict(mean=float(herr.mean() / sbar), p99=float(np.percentile(herr, 99) / sbar)),
               accuracy=dict(mean=float(d2[near].mean() / sbar), p99=float(np.percentile(d2[near], 99) / sbar)),
               spurious_frac=float(1 - near.mean()), completeness=float(comp.mean() / sbar), samples=int(len(X)))
    return (row, X) if keep_samples else (row, None)


def gpcc_mls(P, N, sbar, lo, ext, depth, k=16, iters=1):
    """G-PCC octree at `depth` (geometry_codec_baselines.gpcc), then a decoder-side post-process that costs no bits:
    every decoded voxel centre is projected onto the PCA plane of its k nearest decoded neighbours (MLS step, `iters`
    times). -> row (accuracy / completeness of the raw and the projected points)."""
    BL = load_module("geometry_codec_baselines", HERE / "geometry_codec_baselines.py")
    cell = ext / (1 << depth)
    Q = np.unique(np.clip(np.floor((P - lo) / cell).astype(np.int64), 0, (1 << depth) - 1), axis=0)
    nbytes, Qd = BL.gpcc(Q)
    X = lo + (np.unique(np.rint(Qd).astype(np.int64), axis=0) + 0.5) * cell
    tP = cKDTree(P)

    def score(Y):
        d1, j = tP.query(Y, workers=-1)
        return (float(np.abs(((Y - P[j]) * N[j]).sum(1)).mean() / sbar),
                float(cKDTree(Y).query(P, workers=-1)[0].mean() / sbar))

    acc0, comp0 = score(X)
    Y = X.copy()
    for _ in range(iters):
        _, nb = cKDTree(Y).query(Y, min(k, len(Y)), workers=-1)
        C = Y[nb].mean(1)
        Qc = Y[nb] - C[:, None, :]
        _, V = np.linalg.eigh(np.einsum("nki,nkj->nij", Qc, Qc))
        m = V[:, :, 0]
        Y = Y - ((Y - C) * m).sum(1, keepdims=True) * m
    acc1, comp1 = score(Y)
    return dict(model="G-PCC + MLS", depth=int(depth), bits_per_point=float(8 * nbytes / len(P)), points=int(len(X)),
                accuracy_raw=acc0, completeness_raw=comp0, accuracy=acc1, completeness=comp1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="superwing_507,drivaernet_76,nasa_crm_22")
    ap.add_argument("--nmax", default="16,32,64")
    ap.add_argument("--models", default="bilinear2,bilinear3,bilinear4,quadric")
    ap.add_argument("--qbits", default="8,12")
    ap.add_argument("--max-angle", type=float, default=70.0)
    ap.add_argument("--ref", default=None, help="source-normal re-score dir (default $SCRATCH/ariadne/"
                                                "geometry_codec_ft_srcnormals)")
    ap.add_argument("--gpcc-depths", default="", help="also: G-PCC octree at these depths + a decoder-side MLS "
                                                         "projection (gpcc_mls), the surface-aware classical baseline")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import os
    ref = Path(a.ref or Path(os.environ.get("SCRATCH", "/path/to/scratch")) / "ariadne" /
              "geometry_codec_ft_srcnormals")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    reg = load_registry()
    md = ["# Height-field geometry representation: exact floors (16 Oct 2026)\n",
          "Errors in median point spacings, source-mesh normals. bits/pt nominal: leaf tree + per patch (normal + one "
          "23-bit token) + splits. Height-field coefficients exact (no tokenizer): the representation's floor. "
          "G-PCC / Ariadne at the same bits per point from the source-normal re-score (log-log interpolation).\n"]
    for run in a.runs.split(","):
        ds, item = run.rsplit("_", 1)
        item = int(item)
        d = JointDataset(ds)
        P = np.asarray(d.geometry("test", item).points, np.float64)
        ext, lo = float(d.geometry("test", item).extent), P.min(0)
        N, src = GC.source_normals(ds, item, P)
        w = np.ones(len(P))
        N = N * np.sign(np.sum(w * ((P - P.mean(0)) * N).sum(1)))
        sbar = float(np.median(cKDTree(P).query(P, 2, workers=-1)[0][:, 1]))
        base_div = (reg[ds].get("patch") or {}).get("base_div", 8)
        refrows = {}
        for lab, sub in (("G-PCC", "zeroshot"), ("Ariadne", "geo")):
            js = json.loads((ref / sub / f"{run}.json").read_text())
            rr = {r["tag"]: r for r in js["rows"]}
            cp = ref / sub / f"{run}_codecs.json"
            if cp.exists():
                rr.update({r["tag"]: r for r in json.loads(cp.read_text())["rows"]})
            refrows[lab] = rr
        gb, ga = TB.curve(refrows["G-PCC"], "G", "accuracy_D2")
        _, gc = TB.curve(refrows["G-PCC"], "G", "completeness_D1")
        log(f"{run}: {len(P):,} points, sbar {sbar:.4g}, normals {src}")
        rows = []
        for D in [int(x) for x in a.gpcc_depths.split(",") if x]:
            t0 = time.time()
            r = gpcc_mls(P, N, sbar, lo, ext, D)
            rows.append(r)
            log(f"  G-PCC depth {D}: {r['bits_per_point']:.2f} b/pt, {r['points']:,} points | accuracy raw "
                f"{r['accuracy_raw']:.3f} -> MLS {r['accuracy']:.3f} | completeness raw {r['completeness_raw']:.3f} -> "
                f"MLS {r['completeness']:.3f} ({time.time() - t0:.0f} s)")
        for nm in [int(x) for x in (a.nmax.split(",") if a.nmax else [])]:
            lc = d.cache("test", item, nm, 0)
            for mname in a.models.split(","):
                model = Model(mname)
                for q in [int(x) for x in a.qbits.split(",")]:
                    for dom in (False, True):
                        t0 = time.time()
                        row, _ = run_config(P, N, lc, sbar, base_div, lo, ext, model, q, a.max_angle, dom)
                        row.update(n_max=nm, gpcc_accuracy_at_rate=TB.at_rate(gb, ga, row["bits_per_point"]),
                                   gpcc_completeness_at_rate=TB.at_rate(gb, gc, row["bits_per_point"]))
                        rows.append(row)
                        g = row["gpcc_accuracy_at_rate"]
                        log(f"  n{nm} {mname:10s} q{q:2d} domain {row['domain']:5s}: {row['bits_per_point']:5.2f} b/pt "
                            f"({row['patches']:,} patches, {row['split_leaves']:,} split leaves) | height err "
                            f"{row['height_err']['mean']:.3f} (p99 {row['height_err']['p99']:.2f}) | accuracy "
                            f"{row['accuracy']['mean']:.3f} spurious {100 * row['spurious_frac']:.2f}% | completeness "
                            f"{row['completeness']:.3f} | G-PCC @ rate {'-' if g is None else f'{g:.3f}'} "
                            f"({time.time() - t0:.0f} s)")
        res = dict(run=run, n_points=len(P), sbar=sbar, extent=ext, normals=src, max_angle=a.max_angle, rows=rows,
                   reference=dict(gpcc={t: dict(bits=r["bits_per_point"], acc=r["accuracy_D2"]["mean"],
                                                comp=r["completeness_D1"]["mean"])
                                        for t, r in refrows["G-PCC"].items() if t.startswith("G")},
                                  ariadne={t: dict(bits=r["bits_per_point"], acc=r["accuracy_D2"]["mean"],
                                                   comp=r["completeness_D1"]["mean"])
                                           for t, r in refrows["Ariadne"].items()
                                           if t[:2] in ("A1", "A3", "A6", "Bg") and not t.endswith("x")}))
        (out / f"{run}.json").write_text(json.dumps(res, indent=1))
        md.append(f"\n## {run} ({len(P):,} points)\n")
        md.append("| patches (n_max) | model | normal bits | domain boxes | bits/pt | height err | accuracy | spurious | "
                  "completeness | G-PCC acc. @ rate | height err / G-PCC |")
        md.append("|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            if r["model"] == "G-PCC + MLS":
                md.append(f"| G-PCC depth {r['depth']} | + MLS projection | - | - | {r['bits_per_point']:.2f} | - | "
                          f"{r['accuracy']:.3f} (raw {r['accuracy_raw']:.3f}) | - | {r['completeness']:.3f} | - | - |")
                continue
            g = r["gpcc_accuracy_at_rate"]
            md.append(f"| {r['n_max']} | {r['model']} | {r['qbits']} | {r['domain']} | {r['bits_per_point']:.2f} | "
                      f"{r['height_err']['mean']:.3f} | {r['accuracy']['mean']:.3f} | {100 * r['spurious_frac']:.2f}% | "
                      f"{r['completeness']:.3f} | {'-' if g is None else f'{g:.3f}'} | "
                      f"{'-' if g is None else format(r['height_err']['mean'] / g, '.2f')} |")
        (out / "summary.md").write_text("\n".join(md) + "\n")
    log(f"wrote {out / 'summary.md'}")


if __name__ == "__main__":
    main()
