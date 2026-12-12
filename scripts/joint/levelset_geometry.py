#!/usr/bin/env python
"""Exact-floor study of a per-leaf IMPLICIT (level-set) geometry representation (16 Oct 2026; CPU only).

The counterpart of heightfield_geometry.py without a frame: does the surface need an oriented patch frame, or is the
zero set of a coded scalar field enough?
  patch    an octree leaf of the item's own n_max cache (route A's leaf tree, scored with
           geometry_codec.octree_bits_leaves); no normal, no split, no domain box as side information;
  field    k x k x k values on the leaf's lattice (geometry_codec.lattice_offsets: cell centres of a k-split of the leaf
           box), built from the SOURCE-MESH normals (geometry_codec.source_normals, oriented as in heightfield_geometry):
           point-to-plane distances to the k_field = 8 nearest true points, inverse-distance weighted as in
           geometry_codec.Surface.fields. Two variants, in leaf units (x = (y - c) / h):
             unsigned  s = 1/2 sum w ((y - p).n)^2 / h^2             (route A's field)
             signed    f = sum w (y - p).n / h                       (sign from the source normals; the zero set is
                                                                      sign-invariant and each leaf is decoded alone,
                                                                      so the encoder may flip it per leaf for free)
  interp   trilinear (piecewise, linear extrapolation to the leaf faces) or lagrange (the tensor-product polynomial of
           degree k-1 through the k^3 values; equal to trilinear at k = 2). Trilinear cannot hold s = d^2 / 2 even for a
           plane (it is linear along every axis), so route A's projection needs lagrange k >= 3.
  values   sample  the exact field at the lattice sites (the floor the study was asked for);
           fit     least squares of the k^3 values to the field at the leaf's true points (value 0), at p +- 0.25 h n and
                   p +- 0.5 h n inside the leaf (field value) and at the lattice sites (weight 0.1): the best field the
                   lattice can hold near the surface, the analogue of the height field's least-squares fit;
           q (k = 2 only)  a NAIVE 23-bit token: the 8 corner values uniformly quantised.
                   signed: one 8-level midrise quantiser over [-R, R] for every corner (3 bits); the encoder flips the
                     leaf's sign so that corner 0 is positive, which leaves corner 0 2 bits (the 4 positive levels):
                     8 x 3 - 1 = 23 bits, and every corner sign (the zero set's topology) is exact.
                   unsigned: d = sqrt(2 s) in [0, R]: corners 1-7 3 bits (8 levels including 0), corner 0 2 bits (4
                     levels); corner 0 is arbitrary, the unsigned field has no free bit. s = d_q^2 / 2.
                   R in leaf half-sizes (--q-range, swept).
           qs (k = 2, signed only)  a scale-free 23-bit token (quantize_k2_scalefree): the zero set ignores the
                   field's scale, so code only its direction: unit gradient (octahedral normal), offset and the 4
                   trilinear twist terms, all relative to |grad|; the split of the 23 bits between normal,
                   offset and twists is swept (--qs-normal-bits; QS_SPLIT).
  decode   inside each leaf only (own leaf, overlap 0), every decoded point clipped to the leaf box:
           project (unsigned; route A): sites of a lattice of spacing ~ sbar (cell centres, at most --cap per axis),
             kept where sqrt(2 s) < tau (0.75 leaf half-sizes), moved twice by y <- y - grad s;
           newton (signed): the same sites kept where |f| / |grad f| < tau, 5 Newton steps y <- y - f grad f / |grad f|^2,
             kept where the residual |f| / |grad f| < 0.01 sbar (on the zero set);
           mc (signed): marching-cubes vertices (sign changes along the edges of a node lattice of spacing ~ sbar
             including the leaf faces, linear interpolation), refined by 2 Newton steps where they converge.
           Then one decoded point per sbar voxel (decoder-side thinning to ~1 sample per sbar^2, like the height
           field's (u, v) grid, so completeness is comparable).
Bits per point = leaf tree + 23 per leaf (one token).
Metrics (heightfield_geometry.run_config's, median spacings sbar, source normals): accuracy = decoded samples -> tangent
plane of the nearest true point over samples within 3 sbar; spurious = fraction of samples farther than 3 sbar;
completeness = true points -> nearest sample; residual = the field's |f| (signed) or sqrt(2 s) (unsigned) at the true
points, in place of the height error. Extra: missed = fraction of true points with no sample within 3 sbar (holes),
and accuracy / completeness / missed split into the leaves that hold two sides (normals spread > 70 deg, the leaves the
height field splits: thin wings) and the rest.
Reference rows computed in the same harness (heightfield_geometry.run_config, unchanged, 8-bit normals, domain boxes
for split patches): the height-field floor (bilinear3) and naive token (bilinear2q), with the extra metrics; the
stored height-field rows are reproduced exactly. --extra-nmax adds leaf sizes the dataset cache does not have (built
with ariadne.joint.patch_cache.build_patch_cache from the cache's own parameters; n64 rebuilt this way is identical
to the stored cache), so both representations reach the same low rates.

  python scripts/joint/levelset_geometry.py --runs superwing_507 --out $SCRATCH/ariadne/levelset/superwing_507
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
from ariadne.joint.patch_cache import build_patch_cache                             # noqa: E402
from ariadne.joint.registry import load_registry                                    # noqa: E402

TOKEN_BITS = 23
CLIP = 1e-4                         # leaf-box clipping tolerance (leaf units), as heightfield_geometry.run_config's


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


HF = load_module("heightfield_geometry", HERE / "heightfield_geometry.py")
GC = HF.GC


# ── the true field (source normals) ──────────────────────────────────────────────────────────────────────────────────
class Field:
    """IDW point-to-plane distances to the k nearest true points with the source-mesh normals (geometry_codec.Surface
    .fields with source instead of PCA normals): f = sum w (y - p).n, s = 1/2 sum w ((y - p).n)^2, w ~ 1 / (d^2 + sbar^2).
    nearest_side (opt-in): only the neighbours on the side of the NEAREST true point count (N_j . N_nearest > 0, the k
    nearest of them among k_near): near a thin part the two skins' oppositely oriented planes are no longer averaged
    (which cancels or flips f next to the surface); f becomes the signed distance to the nearest side."""

    def __init__(self, P, N, sbar, tree, k=8, workers=-1, nearest_side=False, k_near=16):
        self.P, self.N, self.sbar, self.tree, self.k, self.workers = P, N, sbar, tree, k, workers
        self.nearest_side, self.k_near = bool(nearest_side), int(k_near)

    def __call__(self, Y, side=None, chunk=1_000_000, k_side=32):
        """side (optional, (len(Y), 3)): where nonzero, only the true points with N . side > 0 count (the k nearest of
        them among the k_side nearest; all k_side if none qualifies): the field of one side of a split leaf."""
        f, s = np.empty(len(Y)), np.empty(len(Y))
        for a in range(0, len(Y), chunk):
            y = Y[a:a + chunk]
            sd = None if side is None else side[a:a + chunk]
            if (sd is None or not sd.any()) and self.nearest_side:
                dist, nb = self.tree.query(y, self.k_near, workers=self.workers)
                same = (self.N[nb] * self.N[nb[:, :1]]).sum(-1) > 0
                use = same & (np.cumsum(same, 1) <= self.k)
                w = use / (dist ** 2 + self.sbar ** 2)
            elif sd is None or not sd.any():
                dist, nb = self.tree.query(y, self.k, workers=self.workers)
                w = 1.0 / (dist ** 2 + self.sbar ** 2)
            else:
                dist, nb = self.tree.query(y, k_side, workers=self.workers)
                same = (self.N[nb] * sd[:, None, :]).sum(-1) > 0
                same[~sd.any(1)] = True
                use = same & (np.cumsum(same, 1) <= self.k)
                use[~use.any(1)] = np.arange(k_side) < self.k
                w = use / (dist ** 2 + self.sbar ** 2)
            w /= w.sum(1, keepdims=True)
            h = ((y[:, None, :] - self.P[nb]) * self.N[nb]).sum(-1)
            f[a:a + chunk] = (w * h).sum(1)
            s[a:a + chunk] = 0.5 * (w * h ** 2).sum(1)
        return f, s


# ── k^3 lattice interpolants on [-1, 1]^3 (nodes = geometry_codec.lattice_offsets) ──────────────────────────────────
def nodes(k):
    return (np.arange(k) + 0.5) / k * 2.0 - 1.0


def basis_1d(x, k, interp):
    """-> values (n, k), derivatives (n, k) of the 1-D interpolation weights at x."""
    g, n = nodes(k), len(x)
    V, D = np.zeros((n, k)), np.zeros((n, k))
    if interp == "trilinear" or k == 2:
        d = g[1] - g[0]
        i = np.clip(np.floor((x - g[0]) / d), 0, k - 2).astype(np.int64)
        t = (x - g[0]) / d - i
        r = np.arange(n)
        V[r, i], V[r, i + 1] = 1 - t, t
        D[r, i], D[r, i + 1] = -1.0 / d, 1.0 / d
        return V, D
    for a in range(k):
        V[:, a] = np.prod([(x - g[b]) / (g[a] - g[b]) for b in range(k) if b != a], axis=0)
        for b in range(k):
            if b == a:
                continue
            term = np.full(n, 1.0 / (g[a] - g[b]))
            for c in range(k):
                if c not in (a, b):
                    term = term * (x - g[c]) / (g[a] - g[c])
            D[:, a] += term
    return V, D


def design(x, k, interp):
    """(n, k^3) interpolation weights; column (i * k + j) * k + l = node (x_i, y_j, z_l), as lattice_offsets."""
    Vx, Vy, Vz = (basis_1d(x[:, a], k, interp)[0] for a in range(3))
    return (Vx[:, :, None, None] * Vy[:, None, :, None] * Vz[:, None, None, :]).reshape(len(x), -1)


def evaluate(C, leaf, x, k, interp, chunk=200_000):
    """C (L, k, k, k) lattice values; points x (n, 3) in the leaf coordinates of `leaf` (n,) -> F (n,), grad F (n, 3)."""
    F, G = np.empty(len(x)), np.empty((len(x), 3))
    for a in range(0, len(x), chunk):
        xx, Cl = x[a:a + chunk], C[leaf[a:a + chunk]]
        (Vx, Dx), (Vy, Dy), (Vz, Dz) = (basis_1d(xx[:, i], k, interp) for i in range(3))
        A, Az = np.einsum("nijl,nl->nij", Cl, Vz), np.einsum("nijl,nl->nij", Cl, Dz)
        B, By, Bz = np.einsum("nij,nj->ni", A, Vy), np.einsum("nij,nj->ni", A, Dy), np.einsum("nij,nj->ni", Az, Vy)
        F[a:a + chunk] = (B * Vx).sum(1)
        G[a:a + chunk] = np.stack([(B * Dx).sum(1), (By * Vx).sum(1), (Bz * Vx).sum(1)], 1)
    return F, G


def evaluate_grid(C, g1, k, interp):
    """C (Lc, k, k, k) -> F (Lc, m, m, m) and grad F (Lc, m, m, m, 3) on the tensor grid g1 (m,) x g1 x g1."""
    V, D = basis_1d(g1, k, interp)
    T = np.einsum("lijc,zc->lijz", C, V)
    Tz = np.einsum("lijc,zc->lijz", C, D)
    U, Uy, Uz = (np.einsum("lijz,yj->liyz", X, W) for X, W in ((T, V), (T, D), (Tz, V)))
    F = np.einsum("liyz,xi->lxyz", U, V)
    G = np.stack([np.einsum("liyz,xi->lxyz", U, D), np.einsum("liyz,xi->lxyz", Uy, V),
                  np.einsum("liyz,xi->lxyz", Uz, V)], -1)
    return F, G


# ── lattice values ───────────────────────────────────────────────────────────────────────────────────────────────────
def sample_values(field, center, half, k, kind, side=None):
    U = GC.lattice_offsets(k)
    Y = (center[:, None, :] + half[:, None, None] * U[None]).reshape(-1, 3)
    f, s = field(Y, None if side is None else np.repeat(side, len(U), 0))
    v = f.reshape(len(center), -1) / half[:, None] if kind == "signed" else s.reshape(len(center), -1) / half[:, None] ** 2
    return v.reshape(len(center), k, k, k)


def fit_samples(P, N, field, own, center, half, kind, side=None, deltas=(0.25, 0.5)):
    """(leaf, x, value, weight) of the least-squares fit: true points (0), p +- delta h n inside the leaf (field)."""
    h = half[own]
    X0 = (P - center[own]) / h[:, None]
    leaf, xs, vs = [own], [X0], [np.zeros(len(P))]
    for dl in deltas:
        for sg in (1.0, -1.0):
            x = X0 + sg * dl * N
            ok = (np.abs(x) <= 1.0).all(1)
            Y = P[ok] + sg * dl * h[ok, None] * N[ok]
            f, s = field(Y, None if side is None else side[own[ok]])
            leaf.append(own[ok])
            xs.append(x[ok])
            vs.append(f / h[ok] if kind == "signed" else s / h[ok] ** 2)
    leaf, xs, vs = np.concatenate(leaf), np.concatenate(xs), np.concatenate(vs)
    return leaf, xs, vs, np.ones(len(vs))


def fit_values(samples, Csample, k, interp, w_lattice=0.1, ridge=1e-8):
    leaf, xs, vs, ws = samples
    L = len(Csample)
    U = GC.lattice_offsets(k)
    leaf = np.concatenate([leaf, np.repeat(np.arange(L), len(U))])
    xs = np.concatenate([xs, np.tile(U, (L, 1))])
    vs = np.concatenate([vs, Csample.reshape(-1)])
    ws = np.concatenate([ws, np.full(L * len(U), w_lattice)])
    o = np.argsort(leaf, kind="stable")
    leaf, xs, vs, ws = leaf[o], xs[o], vs[o], ws[o]
    cnt = np.bincount(leaf, minlength=L)
    pos = np.arange(len(leaf)) - np.concatenate([[0], np.cumsum(cnt)[:-1]])[leaf]
    Rm, K = int(cnt.max()), k ** 3
    Xp, Vp, Wp = np.zeros((L, Rm, 3)), np.zeros((L, Rm)), np.zeros((L, Rm))
    Xp[leaf, pos], Vp[leaf, pos], Wp[leaf, pos] = xs, vs, ws
    out = np.empty((L, K))
    step = max(1, int(1.5e7 // (Rm * K)))
    for a in range(0, L, step):
        b = min(L, a + step)
        B = design(Xp[a:b].reshape(-1, 3), k, interp).reshape(b - a, Rm, K)
        Bw = B * Wp[a:b, :, None]
        M = np.einsum("lri,lrj->lij", Bw, B) + ridge * np.eye(K)
        out[a:b] = np.linalg.solve(M, np.einsum("lri,lr->li", Bw, Vp[a:b])[..., None])[..., 0]
    return out.reshape(L, k, k, k)


def quantize_k2(C, kind, R):
    """The naive 23-bit token of a 2 x 2 x 2 lattice (see the module docstring)."""
    v = C.reshape(len(C), 8).copy()
    if kind == "signed":
        v *= np.where(v[:, :1] < 0, -1.0, 1.0)                                  # free per-leaf orientation
        idx = np.clip(np.floor((v + R) / (2 * R) * 8), 0, 7)
        idx[:, 0] = np.maximum(idx[:, 0], 4)                                      # corner 0 >= 0: 4 levels, 2 bits
        q = -R + (idx + 0.5) * (2 * R / 8)
    else:
        d = np.sqrt(2 * np.maximum(v, 0))
        L = np.full(8, 7.0)
        L[0] = 3.0
        q = 0.5 * (np.clip(np.rint(d / R * L), 0, L) / L * R) ** 2
    return q.reshape(C.shape)


_U2 = GC.lattice_offsets(2)
_M2 = np.stack([np.ones(8), _U2[:, 0], _U2[:, 1], _U2[:, 2], _U2[:, 0] * _U2[:, 1], _U2[:, 0] * _U2[:, 2],
                _U2[:, 1] * _U2[:, 2], _U2[:, 0] * _U2[:, 1] * _U2[:, 2]], 1)          # corners -> monomials


QS_SPLIT = {8: (6, (5, 5, 5, 3)), 10: (6, (5, 5, 5, 1)), 12: (6, (3, 3, 3, 1)), 14: (9, (1, 1, 1, 1)),
            16: (7, (1, 1, 1, 1))}                       # normal bits -> (offset bits, twist levels xy, xz, yz, xyz)


def quantize_k2_scalefree(C, normal_bits=8, R0=2.0, T=0.2):
    """A scale-free 23-bit token of a signed 2 x 2 x 2 lattice. The zero set of f equals that of lambda f for every
    lambda != 0, so only the direction of f matters: write the trilinear f = a0 + g.x + t_xy xy + t_xz xz + t_yz yz +
    t_xyz xyz, divide by |g| and code n = g / |g| (octahedral, heightfield_geometry.octa_quantize; the free sign is not
    exploited), a0 / |g| (uniform over [-R0, R0]) and the 4 twists / |g| jointly (midtread levels over [-T, T], 1 level
    = dropped). Splits of the 23 bits (QS_SPLIT): normal 8 + offset 6 + twists 9 (5 x 5 x 5 x 3 = 375 <= 512);
    10 + 6 + 7 (125 <= 128); 12 + 6 + 5 (27 <= 32); 14 + 9; 16 + 7."""
    ob, lev = QS_SPLIT[normal_bits]
    assert normal_bits + ob + int(np.ceil(np.log2(np.prod(lev)))) <= TOKEN_BITS
    a = np.linalg.solve(_M2, C.reshape(len(C), 8).T).T
    a = a / np.maximum(np.linalg.norm(a[:, 1:4], axis=1, keepdims=True), 1e-12)
    n = HF.octa_quantize(a[:, 1:4], normal_bits)
    Lo = (1 << ob) - 1
    a0 = np.clip(np.rint((a[:, :1] + R0) / (2 * R0) * Lo), 0, Lo) / Lo * 2 * R0 - R0
    tw = np.stack([np.clip(np.rint(a[:, 4 + i] / T * (l // 2)), -(l // 2), l // 2) * T / (l // 2) if l > 1
                   else np.zeros(len(a)) for i, l in enumerate(lev)], 1)
    return (_M2 @ np.concatenate([a0, n, tw], 1).T).T.reshape(C.shape)


# ── decoders ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def newton(C, leaf, X, k, interp, steps):
    for _ in range(steps):
        F, G = evaluate(C, leaf, X, k, interp)
        X = X - (F / np.maximum((G * G).sum(1), 1e-12))[:, None] * G
    F, G = evaluate(C, leaf, X, k, interp)
    return X, np.abs(F) / np.maximum(np.linalg.norm(G, axis=1), 1e-12)


def decode(C, k, interp, kind, method, center, half, sbar, tau=0.75, cap=32, max_sites=2_000_000):
    """-> decoded points (physical), clipped to their own leaf boxes, and the number of sites evaluated."""
    m_all = np.clip(np.ceil(2 * half / sbar).astype(np.int64), 2, cap)
    eps = 0.01 * sbar / half                                                     # residual tolerance, leaf units
    out, n_sites = [], 0
    for m in np.unique(m_all):
        leaves = np.flatnonzero(m_all == m)
        g1 = np.linspace(-1 - CLIP, 1 + CLIP, m + 1) if method == "mc" else (np.arange(m) + 0.5) / m * 2 - 1
        per = len(g1) ** 3
        step = max(1, max_sites // per)
        for a in range(0, len(leaves), step):
            lv = leaves[a:a + step]
            F, G = evaluate_grid(C[lv], g1, k, interp)
            n_sites += F.size
            xg = np.stack(np.meshgrid(g1, g1, g1, indexing="ij"), -1)
            if method == "mc":
                Xs, ls = [], []
                for ax in range(3):
                    sl0 = [slice(None)] * 4
                    sl1 = [slice(None)] * 4
                    sl0[ax + 1], sl1[ax + 1] = slice(0, -1), slice(1, None)
                    f0, f1 = F[tuple(sl0)], F[tuple(sl1)]
                    cr = (f0 > 0) != (f1 > 0)
                    li, i, j, l = np.nonzero(cr)
                    t = f0[cr] / (f0[cr] - f1[cr])
                    p0 = xg[tuple(s for s in (sl0[1:]))][i, j, l]
                    p1 = xg[tuple(s for s in (sl1[1:]))][i, j, l]
                    Xs.append(p0 + t[:, None] * (p1 - p0))
                    ls.append(lv[li])
                X, lf = np.concatenate(Xs), np.concatenate(ls)
                Xr, res = newton(C, lf, X, k, interp, 2)
                ok = (res < eps[lf]) & (np.abs(Xr - X).max(1) < 2.0 / m)
                X[ok] = Xr[ok]
            else:
                Fv, Gv = F.reshape(len(lv), -1), G.reshape(len(lv), -1, 3)
                gn = np.linalg.norm(Gv, axis=-1)
                d = np.sqrt(2 * np.maximum(Fv, 0)) if method == "project" else np.abs(Fv) / np.maximum(gn, 1e-12)
                li, si = np.nonzero(d < tau)
                lf, X = lv[li], xg.reshape(-1, 3)[si]
                if method == "project":
                    X = X - Gv[li, si]
                    _, G2 = evaluate(C, lf, X, k, interp)
                    X = X - G2
                else:
                    X, res = newton(C, lf, X, k, interp, 5)
                    ok = res < eps[lf]
                    X, lf = X[ok], lf[ok]
            inside = (np.abs(X) <= 1.0 + CLIP).all(1)
            out.append(center[lf[inside]] + half[lf[inside], None] * X[inside])
    return (np.concatenate(out) if out else np.zeros((0, 3))), n_sites


def thin(X, lo, sbar):
    """one decoded point per sbar voxel (the first)."""
    if len(X) == 0:
        return X
    q = np.floor((X - lo) / sbar).astype(np.int64) + 1
    M = q.max(0) + 2
    key = (q[:, 0] * M[1] + q[:, 1]) * M[2] + q[:, 2]
    _, i = np.unique(key, return_index=True)
    return X[np.sort(i)]


# ── metrics ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def score(X, P, N, tP, sbar, two_pt):
    """heightfield_geometry.run_config's metrics + holes and the two-sided split."""
    if len(X) == 0:
        return dict(accuracy=dict(mean=float("nan"), p99=float("nan")), spurious_frac=float("nan"),
                    completeness=float("inf"), missed_frac=1.0, samples=0)
    d1, j = tP.query(X, workers=-1)
    d2 = np.abs(((X - P[j]) * N[j]).sum(1)) / sbar
    near = d1 <= 3 * sbar
    comp = cKDTree(X).query(P, workers=-1)[0] / sbar
    out = dict(accuracy=dict(mean=float(d2[near].mean()) if near.any() else float("nan"),
                             p99=float(np.percentile(d2[near], 99)) if near.any() else float("nan")),
               spurious_frac=float(1 - near.mean()), completeness=float(comp.mean()),
               missed_frac=float((comp > 3).mean()), samples=int(len(X)))
    for lab, sel_pt in (("two_sided", two_pt), ("one_sided", ~two_pt)):
        if not sel_pt.any():
            continue
        s = near & sel_pt[j]
        out[lab] = dict(points=int(sel_pt.sum()), accuracy=float(d2[s].mean()) if s.any() else float("nan"),
                        completeness=float(comp[sel_pt].mean()), missed_frac=float((comp[sel_pt] > 3).mean()))
    return out


def residual(C, k, interp, kind, P, own, center, half, sbar):
    x = (P - center[own]) / half[own, None]
    F, _ = evaluate(C, own, x, k, interp)
    r = (np.abs(F) if kind == "signed" else np.sqrt(2 * np.maximum(F, 0))) * half[own] / sbar
    return dict(mean=float(r.mean()), p99=float(np.percentile(r, 99)))


# ── driver ───────────────────────────────────────────────────────────────────────────────────────────────────────────
def leaf_info(lc, N, n_points, max_angle):
    center, half = np.asarray(lc.center, np.float64), np.asarray(lc.half, np.float64)
    perm, count = np.asarray(lc.perm, np.int64), np.asarray(lc.count, np.int64)
    start = np.concatenate([[0], np.cumsum(count)[:-1]])
    own = np.empty(n_points, np.int64)
    own[perm] = np.repeat(np.arange(len(count)), count)
    max_cos = np.cos(np.radians(max_angle))
    two = np.array([len(HF.split_patches(perm[start[l]:start[l] + count[l]], N, max_cos)) > 1
                    for l in range(len(count))])
    return center, half, own, two


def virtual_leaves(lc, N, n_points, max_angle):
    """Split two-sided leaves by normal orientation (heightfield_geometry.split_patches, the height field's split):
    -> leaf of every token (V,), its side normal (V, 3; 0 = unsplit, the plain field), the token of every point."""
    perm, count = np.asarray(lc.perm, np.int64), np.asarray(lc.count, np.int64)
    start = np.concatenate([[0], np.cumsum(count)[:-1]])
    max_cos = np.cos(np.radians(max_angle))
    vl, side, own = [], [], np.empty(n_points, np.int64)
    for l in range(len(count)):
        groups = HF.split_patches(perm[start[l]:start[l] + count[l]], N, max_cos)
        for g in groups:
            m = N[g].mean(0)
            own[g] = len(vl)
            vl.append(l)
            side.append(np.zeros(3) if len(groups) == 1 else m / max(np.linalg.norm(m), 1e-12))
    return np.asarray(vl, np.int64), np.asarray(side), own


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="superwing_507,drivaernet_76,nasa_crm_22")
    ap.add_argument("--nmax", default="16,32,64", help="leaf sizes from the dataset cache")
    ap.add_argument("--extra-nmax", default="128", help="leaf sizes built with build_patch_cache (same parameters)")
    ap.add_argument("--fields", default="signed,unsigned")
    ap.add_argument("--k", default="2,3,4")
    ap.add_argument("--values", default="sample,fit")
    ap.add_argument("--q-range", default="0.5,1,1.5", help="R of the naive k = 2 token, leaf half-sizes")
    ap.add_argument("--qs-normal-bits", default="8,12,14,16", help="normal bits of the scale-free k = 2 token (signed)")
    ap.add_argument("--tau", type=float, default=0.75)
    ap.add_argument("--cap", type=int, default=32, help="max decode sites per leaf axis")
    ap.add_argument("--max-angle", type=float, default=70.0, help="two-sided leaves (height field's split criterion)")
    ap.add_argument("--no-hf", action="store_true", help="skip the height-field reference rows")
    ap.add_argument("--split", action="store_true",
                    help="also: split two-sided leaves (normals spread > --max-angle) into one token per side, each the "
                         "signed field of that side's points only (Field side filter); bits + 23 per extra token + 1 "
                         "flag per leaf; rows 'split_*' (signed only)")
    ap.add_argument("--split-only", action="store_true", help="with --split: only the split rows")
    ap.add_argument("--signed-decodes", default="mc,newton", help="decoders of the signed field")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    reg = load_registry()
    md = ["# Level-set geometry representation: exact floors (16 Oct 2026)\n",
          "Errors in median point spacings, source-mesh normals. bits/pt = leaf tree + one 23-bit token per leaf (no "
          "normal, no split). residual = |f| (signed) or sqrt(2 s) (unsigned) at the true points. missed = true points "
          "with no decoded sample within 3 spacings. two-sided = leaves whose normals spread > 70 deg. HF = height "
          "field (heightfield_geometry.run_config, 8-bit normals, domain boxes for split patches) in the same harness.\n"]
    decodes = dict(signed=tuple(a.signed_decodes.split(",")), unsigned=("project",))
    for run in a.runs.split(","):
        ds, item = run.rsplit("_", 1)
        item = int(item)
        d = JointDataset(ds)
        geo = d.geometry("test", item)
        P = np.asarray(geo.points, np.float64)
        ext, lo = float(geo.extent), P.min(0)
        N, src = GC.source_normals(ds, item, P)
        N = N * np.sign(np.sum(((P - P.mean(0)) * N).sum(1)))
        tP = cKDTree(P)
        sbar = float(np.median(tP.query(P, 2, workers=-1)[0][:, 1]))
        base_div = (reg[ds].get("patch") or {}).get("base_div", 8)
        field = Field(P, N, sbar, tP)
        fp, _ = field(P + 0.5 * sbar * N)
        fm, _ = field(P - 0.5 * sbar * N)
        sign_ok = float(((fp > 0) & (fm < 0)).mean())
        log(f"{run}: {len(P):,} points, sbar {sbar:.4g}, normals {src}; signed field has the right sign on both sides "
            f"at 0.5 sbar for {100 * sign_ok:.2f}% of the points")
        rows = []
        lc0 = d.cache("test", item, 16, 0)
        caches = [(int(x), None) for x in a.nmax.split(",") if x]
        caches += [(int(x), "built") for x in a.extra_nmax.split(",") if x]
        for nm, how in caches:
            lc = d.cache("test", item, nm, 0) if how is None else build_patch_cache(
                geo.points, (nm,), lc0.base_div, lc0.max_depth, lc0.knn, key=geo.key)[(nm, 0)]
            center, half, own, two = leaf_info(lc, N, len(P), a.max_angle)
            two_pt = two[own]
            L = len(center)
            tree_bits, _, _ = GC.octree_bits_leaves(center, half, lo, ext, base_div)
            bits = (tree_bits + TOKEN_BITS * L) / len(P)
            m_all = np.clip(np.ceil(2 * half / sbar), 2, a.cap)
            log(f" n{nm} ({how or 'cache'}): {L:,} leaves, {two.sum():,} two-sided ({100 * two_pt.mean():.1f}% of the "
                f"points), {bits:.3f} b/pt (tree {tree_bits / len(P):.3f}); decode lattice {int(np.median(m_all))}^3 "
                f"median, {100 * (np.ceil(2 * half / sbar) > a.cap).mean():.2f}% of leaves capped at {a.cap}")
            base = dict(n_max=nm, cache=how or "dataset", leaves=int(L), two_sided_leaves=int(two.sum()),
                        two_sided_point_frac=float(two_pt.mean()), bits_per_point=float(bits),
                        tree_bits_per_point=float(tree_bits / len(P)), token_bits_per_point=float(TOKEN_BITS * L / len(P)))
            if not a.no_hf:
                for mname in ("bilinear3", "bilinear2q"):
                    t0 = time.time()
                    r, X = HF.run_config(P, N, lc, sbar, base_div, lo, ext, HF.Model(mname), 8, a.max_angle, False,
                                         keep_samples=True)
                    sc = score(X, P, N, tP, sbar, two_pt)
                    r.update(rep="heightfield", n_max=nm, cache=how or "dataset", two_sided=sc.get("two_sided"),
                             one_sided=sc.get("one_sided"), missed_frac=sc["missed_frac"], tag=f"hf_{mname}")
                    rows.append(r)
                    log(f"  HF {mname:10s}: {r['bits_per_point']:.3f} b/pt | accuracy {r['accuracy']['mean']:.3f} "
                        f"spurious {100 * r['spurious_frac']:.2f}% | completeness {r['completeness']:.3f} missed "
                        f"{100 * sc['missed_frac']:.2f}% | two-sided acc {sc.get('two_sided', {}).get('accuracy', 0):.3f}"
                        f" missed {100 * sc.get('two_sided', {}).get('missed_frac', 0):.2f}% ({time.time() - t0:.0f} s)")
            variants = [] if a.split and a.split_only else [("", center, half, own, None, base)]
            if a.split:
                vl, side, own_v = virtual_leaves(lc, N, len(P), a.max_angle)
                bits_s = (tree_bits + TOKEN_BITS * len(vl) + L) / len(P)
                log(f"  split: {len(vl):,} tokens for {L:,} leaves, {bits_s:.3f} b/pt")
                variants.append(("split_", center[vl], half[vl], own_v, side,
                                 dict(base, split=True, tokens=int(len(vl)), bits_per_point=float(bits_s),
                                      token_bits_per_point=float(TOKEN_BITS * len(vl) / len(P)),
                                      flag_bits_per_point=float(L / len(P)))))
            for pre, center, half, own, side, base, kind in [v + (kd,) for v in variants for kd in a.fields.split(",")]:
                if pre and kind != "signed":
                    continue
                fs = None
                for k in [int(x) for x in a.k.split(",")]:
                    Cs = sample_values(field, center, half, k, kind, side)
                    for interp in (("trilinear",) if k == 2 else ("trilinear", "lagrange")):
                        cands = []
                        for vals in a.values.split(","):
                            if vals == "sample":
                                C = Cs
                            else:
                                if fs is None:
                                    fs = fit_samples(P, N, field, own, center, half, kind, side)
                                C = fit_values(fs, Cs, k, interp)
                            cands.append((vals, None, C))
                            if k == 2:
                                cands += [(vals + "q", float(R), quantize_k2(C, kind, float(R)))
                                          for R in a.q_range.split(",") if R]
                                if kind == "signed":
                                    cands += [(vals + "qs", int(nb), quantize_k2_scalefree(C, int(nb)))
                                              for nb in a.qs_normal_bits.split(",") if nb]
                        for vals, R, C in cands:
                            res = residual(C, k, interp, kind, P, own, center, half, sbar)
                            for dec in decodes[kind]:
                                t0 = time.time()
                                X, n_sites = decode(C, k, interp, kind, dec, center, half, sbar, a.tau, a.cap)
                                Xt = thin(X, lo, sbar)
                                sc = score(Xt, P, N, tP, sbar, two_pt)
                                tag = (f"{pre}{kind}_{interp}{k}_{vals}" + ("" if R is None else f"_n{R:g}" if
                                       vals.endswith("qs") else f"_R{R:g}") + f"_{dec}")
                                row = dict(base, rep="levelset", tag=tag, split=bool(pre), field=kind, interp=interp, k=k, values=vals,
                                           q_range=None if vals.endswith("qs") else R,
                                           qs_normal_bits=R if vals.endswith("qs") else None, decode=dec, residual=res, decoded_raw=int(len(X)),
                                           decode_sites=int(n_sites), seconds=float(time.time() - t0), **sc)
                                rows.append(row)
                                ts = sc.get("two_sided", {})
                                log(f"  {tag:44s} acc {sc['accuracy']['mean']:.3f} (p99 {sc['accuracy']['p99']:.2f}) "
                                    f"spur {100 * sc['spurious_frac']:5.2f}% comp {sc['completeness']:.3f} missed "
                                    f"{100 * sc['missed_frac']:5.2f}% | two-sided acc {ts.get('accuracy', float('nan')):.3f}"
                                    f" missed {100 * ts.get('missed_frac', float('nan')):5.2f}% | resid {res['mean']:.3f} "
                                    f"| {len(Xt):,} samples ({time.time() - t0:.0f} s)")
        res = dict(run=run, n_points=len(P), sbar=sbar, extent=ext, normals=src, sign_ok_half_sbar=sign_ok,
                   max_angle=a.max_angle, tau=a.tau, cap=a.cap, rows=rows)
        (out / f"{run}.json").write_text(json.dumps(res, indent=1))
        md.append(f"\n## {run} ({len(P):,} points)\n")
        md.append("| n_max | rep | config | bits/pt | residual | accuracy | spurious | completeness | missed | "
                  "two-sided acc. | two-sided missed |")
        md.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            ts = r.get("two_sided") or {}
            resid = r["residual"]["mean"] if r["rep"] == "levelset" else r["height_err"]["mean"]
            md.append(f"| {r['n_max']} | {r['rep']} | {r['tag']} | {r['bits_per_point']:.3f} | {resid:.3f} | "
                      f"{r['accuracy']['mean']:.3f} | {100 * r['spurious_frac']:.2f}% | {r['completeness']:.3f} | "
                      f"{100 * r['missed_frac']:.2f}% | {ts.get('accuracy', float('nan')):.3f} | "
                      f"{100 * ts.get('missed_frac', float('nan')):.2f}% |")
        (out / "summary.md").write_text("\n".join(md) + "\n")
    log(f"wrote {out / 'summary.md'}")


if __name__ == "__main__":
    main()
