#!/usr/bin/env python
"""Route As: Ariadne codes the SIGNED level-set field (16 Oct 2026), the signed counterpart of geometry_codec.route_a.

Encoder side: route A's carriers (a k^3 lattice per leaf of the item's own n_max tree, geometry_codec.lattice_offsets)
carry sigma = f / ell, with
  f    the signed point-to-plane distance to the 8 nearest true points with the SOURCE-mesh normals, inverse-distance
       weighted (levelset_geometry.Field; normals oriented globally outward as in heightfield_geometry.main);
  ell  geometry_codec.length_scale, known to the decoder from the leaf tree.
One 23-bit token per leaf; bits per point = leaf tree (geometry_codec.octree_bits_leaves) + 23 per leaf, as route A.
Decoder side (dense: about one sample per sbar^2, so completeness is comparable with the height field):
  signed    the decoded f on a node lattice per leaf (spacing <= sbar, including the faces, at most --cap cells per
            axis); marching-cubes vertices (sign changes along lattice edges, linear interpolation); then `refine`
            Newton steps y <- y - f grad f / |grad f|^2 with route A's central differences (7 points, step fd h). A
            vertex keeps its refined position where the last step was below 0.05 sbar and the total move below one
            lattice cell.
  unsigned  (route A's s = d^2 / 2, for the route-A checkpoints of train_geometry_ft.py) the decoded s at cell-centre
            sites of the same lattice, kept where sqrt(2 s) < sqrt(3) cells (a narrow band), moved twice by
            y <- y - grad s (route A's projection).
  Every point is clipped to its own leaf box (1e-4 h tolerance), then thinned to one per sbar voxel
  (levelset_geometry.thin).
Exact rows decode the true continuous field the same way: the floor of what Ariadne is trained to reproduce.
Opt-in --field-squash C (thin parts, 19 Oct 2026; must match train_levelset_ft.py --field-squash): the carriers carry
g / ell with g = squash(f) = C sbar tanh(f / (C sbar)) (a TSDF-like squash to +-C spacings, slope 1 at the surface), and
the decoder takes the zero level of the decoded g (the same surface; Newton steps on g, as the trainer's geo loss).
Metrics: levelset_geometry.score (accuracy over samples within 3 sbar, spurious, completeness, missed, one- / two-sided
leaves), in median spacings with the source normals.

  python scripts/joint/levelset_codec.py --runs drivaernet_76 --ckpt $AE/Ariadne_lsft_k3/ckpt_final.pt --label ft_k3 \
      --exact --out $SCRATCH/ariadne/levelset_ft/eval
Output: <out>/<label>_<run>.json (rows), appended log lines.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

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
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


LS = load_module("levelset_geometry", HERE / "levelset_geometry.py")
GC = LS.GC
TOKEN_BITS = 23
CLIP = LS.CLIP
STENCIL = np.concatenate([np.zeros((1, 3)), np.eye(3), -np.eye(3)])        # route_a's 7 points: 0, +x, +y, +z, -x, -y, -z


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def squash_field(f, c, sbar):
    """Opt-in target transform (--field-squash C): g = C sbar tanh(f / (C sbar)); C <= 0 (default) returns f unchanged."""
    if not c or c <= 0:
        return f
    cs = float(c) * float(sbar)
    return cs * np.tanh(np.asarray(f) / cs)


def inside_field(f, k):
    """Opt-in target transform (--inside-slope K, 21 Oct 2026): the signed field with slope K inside (f < 0) and 1
    outside: the same zero level, a K-times deeper dip inside thin parts (the decoder rounds such dips off by an
    absolute amount). K <= 1 (default 0) returns f unchanged. A Newton step of K f equals the step of f."""
    if not k or k <= 1:
        return f
    f = np.asarray(f)
    return np.where(f < 0, float(k) * f, f)


def orient(P, N):
    """heightfield_geometry.main's global sign convention for the source normals."""
    return N * np.sign(np.sum(((P - P.mean(0)) * N).sum(1)))


class NormalsCache:
    """heightfield_normals_cache.py output: per (dataset, split) float16 normals + item offsets (memory-mapped)."""

    def __init__(self, root):
        self.root, self._m = Path(root), {}

    def get(self, name, split, i):
        k = (name, split)
        if k not in self._m:
            self._m[k] = (np.load(self.root / f"{name}_{split}_normals.npy", mmap_mode="r"),
                          np.load(self.root / f"{name}_{split}_ptr.npy"))
        N, ptr = self._m[k]
        n = np.asarray(N[ptr[i]:ptr[i + 1]], np.float64)
        return n / np.linalg.norm(n, axis=1, keepdims=True)


class Item:
    """One surface item: true points, oriented source normals, the signed / unsigned field model."""

    def __init__(self, ds, split, i, base_div, normals=None, workers=-1, nearest_side=False, field_k=8):
        g = ds.geometry(split, i)
        self.ds, self.split, self.i, self.base_div = ds, split, int(i), base_div
        self.P = np.asarray(g.points, np.float64)
        self.ext, self.lo = float(g.extent), self.P.min(0)
        if normals is None:
            N, _ = GC.source_normals(ds.name, i, self.P, split)
        else:
            N = normals.get(ds.name, split, i)
        if N.shape != self.P.shape:
            raise RuntimeError(f"{ds.name} {split} {i}: normals {N.shape} vs points {self.P.shape}")
        self.N = orient(self.P, N)
        self.tree = cKDTree(self.P)
        self.sbar = float(np.median(self.tree.query(self.P, 2, workers=workers)[0][:, 1]))
        self.field = LS.Field(self.P, self.N, self.sbar, self.tree, k=field_k, workers=workers,
                              nearest_side=nearest_side, k_near=max(16, 2 * field_k))

    def map_axes(self, perm, flip, nearest_side=False, field_k=8, workers=-1):
        """Opt-in (--perm / --flip; levelset_crm 18 Oct 2026): map the item by a symmetry of the cube, y_d = flip_d
        x_perm[d] (points, normals; the leaf caches via MappedCache). An isometry, so every metric is unchanged; only
        the orientation of the surface in the axis-aligned leaf frame (what the token sees) changes."""
        perm, flip = np.asarray(perm, np.int64), np.asarray(flip, np.float64)
        self.P, self.N = self.P[:, perm] * flip, self.N[:, perm] * flip
        self.tree, self.lo = cKDTree(self.P), self.P.min(0)
        self.field = LS.Field(self.P, self.N, self.sbar, self.tree, k=field_k, workers=workers,
                              nearest_side=nearest_side, k_near=max(16, 2 * field_k))


class MappedCache:
    """A LeafCache with its centres mapped by an axis permutation / mirror y_d = flip_d x_perm[d]: the same leaf tree of
    the mapped points (the octree is equivariant under the cube's symmetries); everything else unchanged."""

    def __init__(self, lc, perm, flip):
        self._lc = lc
        self.center = np.asarray(lc.center, np.float64)[:, np.asarray(perm, np.int64)] * np.asarray(flip, np.float64)

    def __getattr__(self, k):
        return getattr(self._lc, k)


LOGH_TRAIN = (-6.8, -3.8)            # leaf_logh q1 / q99 of SuperWing + DrivAerNet++ train items (n16-64)


def leaf_logh(half, ext, spec=None, ref=None):
    """The leaf_logh the encoder context and decoder mixer see (opt-in --logh; default log(h / extent), as trained):
    x<s> extent times s; med<v> shifted so that the item's median is v (ref: the item's half-sizes when `half` is only
    a window of them); med<v>clip also clipped to LOGH_TRAIN; const<v> every leaf v. All are decoder-side rules (the
    leaf tree is known)."""
    lh = np.log(np.asarray(half, np.float64) / ext)
    if not spec or spec == "extent":
        return lh
    clip = spec.endswith("clip")
    sp = spec[:-4] if clip else spec
    if sp.startswith("x"):
        lh = lh - np.log(float(sp[1:]))
    elif sp.startswith("med"):
        lr = lh if ref is None else np.log(np.asarray(ref, np.float64) / ext)
        lh = lh - np.median(lr) + float(sp[3:])
    elif sp.startswith("const"):
        lh = np.full_like(lh, float(sp[5:]))
    else:
        raise ValueError(f"--logh {spec}")
    return np.clip(lh, *LOGH_TRAIN) if clip else lh


class AsField:
    """The decoded field of one item at one leaf size: exact (coder None) or coded by Ariadne (k^3 carriers per leaf).
    squash (opt-in, signed only): the field is squash_field(f, squash, sbar) (exact rows too; the same zero level)."""

    def __init__(self, it, lc, kind="signed", k=3, coder=None, logh=None, squash=0.0, inside=0.0):
        self.it, self.kind, self.k, self.coder = it, kind, int(k), coder
        self.squash = float(squash or 0.0) if kind == "signed" else 0.0
        self.inside = float(inside or 0.0) if kind == "signed" else 0.0
        self.center, self.half = np.asarray(lc.center, np.float64), np.asarray(lc.half, np.float64)
        self.depth, L = np.asarray(lc.depth), len(lc.center)
        U = GC.lattice_offsets(self.k)
        K = len(U)
        self.car = (self.center[:, None, :] + self.half[:, None, None] * U[None]).reshape(-1, 3)
        self.own_c = np.repeat(np.arange(L), K)
        f, s = it.field(self.car)
        if self.squash:
            f = squash_field(f, self.squash, it.sbar)
        f = inside_field(f, self.inside)
        ell = GC.length_scale(self.car, self.own_c, self.center, self.half, self.depth)
        self.sig = f / ell if kind == "signed" else s / ell ** 2
        self.lv = None
        if coder is not None:
            cells = SimpleNamespace(idx=np.arange(L * K), start=np.arange(L) * K, count=np.full(L, K, np.int64),
                                    center=self.center, half=self.half)
            self.lv = coder.leaves(self.car, cells, self.depth, lc.edge_src, lc.dst(), K)
            if logh and logh != "extent":           # Coder.code's finish() subtracts log(extent) again
                lh = leaf_logh(self.half, it.ext, logh) + np.log(it.ext)
                self.lv["geo"] = dict(self.lv["geo"], leaf_logh=lh.astype(np.float32))

    def __call__(self, Y, own):
        if self.coder is None:
            f, s = self.it.field(Y)
            if self.squash:
                f = squash_field(f, self.squash, self.it.sbar)
            return inside_field(f, self.inside) if self.kind == "signed" else s
        sig = self.coder.code(self.lv, self.it.ext, [self.sig], Y, own)[0]
        ell = GC.length_scale(Y, own, self.center, self.half, self.depth)
        return sig * ell if self.kind == "signed" else sig * ell ** 2

    def rel_l1(self):
        """Relative L1 error (%) of the decoded sigma at the carriers."""
        if self.coder is None:
            return 0.0
        d = self.coder.code(self.lv, self.it.ext, [self.sig], self.car, self.own_c)[0]
        return float(100 * np.abs(d - self.sig).sum() / np.abs(self.sig).sum())


def stencil(fn, X, own, h, fd):
    """route_a's central differences: -> value at X (n,), gradient (n, 3)."""
    Ys = (X[None] + fd * h[None, :, None] * STENCIL[:, None, :]).reshape(-1, 3)
    v = fn(Ys, np.tile(own, 7)).reshape(7, -1)
    return v[0], (v[1:4] - v[4:7]).T / (2.0 * fd * h)[:, None]


def _lattice(fn, center, half, sbar, cap, nodes, max_q=4_000_000, grid=1.0):
    """Per group of leaves with the same lattice size m: (leaf ids, local grid (g, 3), values (len(leaves), g)).
    grid (opt-in, 21 Oct 2026): lattice spacing <= grid * sbar (default 1)."""
    m_all = np.clip(np.ceil(2 * half / (grid * sbar)).astype(np.int64), 2, cap)
    for m in np.unique(m_all):
        leaves = np.flatnonzero(m_all == m)
        g1 = np.linspace(-1 - CLIP, 1 + CLIP, m + 1) if nodes else (np.arange(m) + 0.5) / m * 2 - 1
        xg = np.stack(np.meshgrid(g1, g1, g1, indexing="ij"), -1).reshape(-1, 3)
        step = max(1, max_q // len(xg))
        for a in range(0, len(leaves), step):
            lv = leaves[a:a + step]
            Y = (center[lv, None, :] + half[lv, None, None] * xg[None]).reshape(-1, 3)
            yield int(m), lv, g1, xg, fn(Y, np.repeat(lv, len(xg))).reshape(len(lv), -1)


def decode_signed(fn, center, half, sbar, fd=0.25, refine=2, cap=24, grid=1.0, bisect=0, valley=0.0, valley_k=0.3,
                  fd_s=0.0):
    """Marching-cubes vertices of the decoded f per leaf, refined by Newton steps -> (points, info).
    bisect = B > 0 (opt-in, 21 Oct 2026): instead of the Newton steps, B bisections of each vertex's lattice edge (the
    zero of the decoded field on that edge, to 2^-B cells; then linear interpolation in the last bracket), for
    saturating fields (--field-squash, phase-field targets) whose Newton steps stall away from the zero.
    valley = tau > 0 (opt-in, 21 Oct 2026): also emit thin sheets the sign test cannot see. An exact signed distance
    has no positive local minimum, but a thin wall whose negative dip the decoder rounded off (or one thinner than the
    lattice, between two positive nodes) leaves one: a lattice node with 0 < f < tau sbar whose two neighbours along an
    axis both rise by more than valley_k cells (a V-shaped valley). The sheet point is the vertex of the parabola
    through the three values along that axis; no Newton step (there is no zero to converge to).
    fd_s = c > 0 (opt-in, 22 Oct 2026): the Newton steps' central differences c sbar apart instead of fd x the leaf's
    half-size (1-3 spacings at n_max 32), which straddles both skins of parts thinner than that (SuperWing's trailing
    edge: 0.5-2 spacings thick over its last ~10 spacings) and so mis-places or rejects the step there."""
    Xs, ls, cs, n_nodes, E0, E1, V0, V1 = [], [], [], 0, [], [], [], []
    Xv, lv_v = [], []
    for m, lv, g1, xg, F in _lattice(fn, center, half, sbar, cap, nodes=True, grid=grid):
        n_nodes += F.size
        n1 = m + 1
        F = F.reshape(len(lv), n1, n1, n1)
        xg = xg.reshape(n1, n1, n1, 3)
        for ax in range(3):
            s0, s1 = [slice(None)] * 4, [slice(None)] * 4
            s0[ax + 1], s1[ax + 1] = slice(0, -1), slice(1, None)
            f0, f1 = F[tuple(s0)], F[tuple(s1)]
            cr = (f0 > 0) != (f1 > 0)
            li, i, j, l = np.nonzero(cr)
            t = f0[cr] / (f0[cr] - f1[cr])
            p0, p1 = xg[tuple(s0[1:])][i, j, l], xg[tuple(s1[1:])][i, j, l]
            x = p0 + t[:, None] * (p1 - p0)
            L_ = lv[li]
            Xs.append(center[L_] + half[L_, None] * x)
            if bisect:
                E0.append(center[L_] + half[L_, None] * p0)
                E1.append(center[L_] + half[L_, None] * p1)
                V0.append(f0[cr])
                V1.append(f1[cr])
            ls.append(L_)
            cs.append(np.full(len(L_), 2.0 / m))
            if valley:                                 # positive local minima along this axis (thin sheets)
                sm, sc_, sp = [slice(None)] * 4, [slice(None)] * 4, [slice(None)] * 4
                sm[ax + 1], sc_[ax + 1], sp[ax + 1] = slice(0, -2), slice(1, -1), slice(2, None)
                fm_, fc_, fp_ = F[tuple(sm)], F[tuple(sc_)], F[tuple(sp)]
                cw = (2.0 / m) * half[lv][:, None, None, None]                     # cell size, world units
                vm = ((fc_ > 0) & (fc_ < valley * sbar) & (fm_ - fc_ > valley_k * cw) & (fp_ - fc_ > valley_k * cw))
                li, i, j, l = np.nonzero(vm)
                if len(li):
                    a_, b_, c_ = fm_[vm], fc_[vm], fp_[vm]
                    t = np.clip(0.5 * (a_ - c_) / np.maximum(a_ - 2 * b_ + c_, 1e-12), -0.5, 0.5)
                    node = xg[tuple(sc_[1:])][i, j, l].copy()
                    node[:, ax] += t * (2.0 / m)
                    L_ = lv[li]
                    Xv.append(center[L_] + half[L_, None] * node)
                    lv_v.append(L_)
    if valley and Xv:
        Xv, lv_v = np.concatenate(Xv), np.concatenate(lv_v)
        keep_v = (np.abs(Xv - center[lv_v]) <= (1 + CLIP) * half[lv_v, None]).all(1)
        Xv = Xv[keep_v]
    else:
        Xv = np.zeros((0, 3))
    if not Xs:
        return Xv, dict(nodes=n_nodes, vertices=0, refined=0.0, valley=int(len(Xv)))
    X0, own, cell = np.concatenate(Xs), np.concatenate(ls), np.concatenate(cs) * half[np.concatenate(ls)]
    if bisect:
        A, B, fa, fb = np.concatenate(E0), np.concatenate(E1), np.concatenate(V0), np.concatenate(V1)
        for _ in range(int(bisect)):
            M = 0.5 * (A + B)
            fm = fn(M, own)
            same = (fm > 0) == (fa > 0)
            A, fa = np.where(same[:, None], M, A), np.where(same, fm, fa)
            B, fb = np.where(same[:, None], B, M), np.where(same, fb, fm)
        t = fa / np.where(fa != fb, fa - fb, 1.0)
        X = A + np.clip(t, 0, 1)[:, None] * (B - A)
        inside = (np.abs(X - center[own]) <= (1 + CLIP) * half[own, None]).all(1)
        return np.concatenate([X[inside], Xv]), dict(nodes=int(n_nodes), vertices=int(len(X0)), refined=1.0,
                                                     bisect=int(bisect), valley=int(len(Xv)))
    X, last = X0.copy(), np.full(len(X0), np.inf)
    h_fd, c_fd = (np.full(len(X), fd_s * sbar), 1.0) if fd_s else (half[own], fd)
    for _ in range(int(refine)):
        f, g = stencil(fn, X, own, h_fd, c_fd)
        d = (f / np.maximum((g * g).sum(1), 1e-12))[:, None] * g
        X = X - d
        last = np.linalg.norm(d, axis=1)
    ok = (last < 0.05 * sbar) & (np.linalg.norm(X - X0, axis=1) < cell)
    X = np.where(ok[:, None], X, X0)
    inside = (np.abs(X - center[own]) <= (1 + CLIP) * half[own, None]).all(1)
    return np.concatenate([X[inside], Xv]), dict(nodes=int(n_nodes), vertices=int(len(X0)),
                                                 refined=float(ok.mean()) if len(ok) else 0.0, valley=int(len(Xv)))


def decode_unsigned(fn, center, half, sbar, fd=0.25, iters=2, cap=24, grid=1.0):
    """Route A's projection y <- y - grad s from cell-centre sites in a narrow band -> (points, info)."""
    Ys, ls, n_sites = [], [], 0
    for m, lv, g1, xg, S in _lattice(fn, center, half, sbar, cap, nodes=False, grid=grid):
        n_sites += S.size
        cell = 2.0 * half[lv] / m
        li, si = np.nonzero(np.sqrt(2 * np.maximum(S, 0)) < np.sqrt(3.0) * cell[:, None])
        L_ = lv[li]
        Ys.append(center[L_] + half[L_, None] * xg[si])
        ls.append(L_)
    if not Ys:
        return np.zeros((0, 3)), dict(sites=n_sites, kept=0)
    X, own = np.concatenate(Ys), np.concatenate(ls)
    kept = len(X)
    for _ in range(int(iters)):
        _, g = stencil(fn, X, own, half[own], fd)
        X = X - g
    inside = (np.abs(X - center[own]) <= (1 + CLIP) * half[own, None]).all(1)
    return X[inside], dict(sites=int(n_sites), kept=int(kept))


def evaluate_item(it, lc, kind, k, coder, two_pt, fd=0.25, refine=2, cap=24, logh=None, squash=0.0, grid=1.0,
                  bisect=0, inside=0.0, valley=0.0, fd_s=0.0):
    """-> (row dict, thinned decoded points). grid (opt-in): extraction lattice spacing <= grid * sbar."""
    t0 = time.time()
    fld = AsField(it, lc, kind, k, coder, logh, squash, inside)
    fn = fld
    if kind == "signed":
        X, info = decode_signed(fn, fld.center, fld.half, it.sbar, fd, refine, cap, grid, bisect, valley, fd_s=fd_s)
    else:
        X, info = decode_unsigned(fn, fld.center, fld.half, it.sbar, fd, 2, cap, grid)
    Xt = LS.thin(X, it.lo, it.sbar)
    sc = LS.score(Xt, it.P, it.N, it.tree, it.sbar, two_pt)
    L = len(fld.center)
    tree_bits, _, _ = GC.octree_bits_leaves(fld.center, fld.half, it.lo, it.ext, it.base_div)
    row = dict(field=kind, k=int(k), leaves=int(L), bits_per_point=float((tree_bits + TOKEN_BITS * L) / len(it.P)),
               tree_bits_per_point=float(tree_bits / len(it.P)), relL1=fld.rel_l1(), decoded_raw=int(len(X)),
               seconds=float(time.time() - t0), **info, **sc)
    if fld.squash:
        row["field_squash"] = fld.squash
    return row, Xt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="drivaernet_76")
    ap.add_argument("--ckpt", default=None, help="Ariadne checkpoint (omit: exact rows only)")
    ap.add_argument("--label", default="exact")
    ap.add_argument("--field", choices=["signed", "unsigned"], default="signed")
    ap.add_argument("--k", type=int, default=3, help="carriers per leaf axis (as trained)")
    ap.add_argument("--nmax", default="16,32,64")
    ap.add_argument("--exact", action="store_true", help="also the exact-field rows")
    ap.add_argument("--fd", type=float, default=0.25)
    ap.add_argument("--refine", type=int, default=2)
    ap.add_argument("--cap", type=int, default=24, help="max lattice cells per leaf axis")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--chunk-q", type=int, default=4_000_000)
    ap.add_argument("--save-npz", default="", help="n_max values whose decoded points are saved")
    ap.add_argument("--nearest-side", action="store_true",
                    help="side-aware field (levelset_geometry.Field nearest_side); must match the checkpoint's training")
    ap.add_argument("--field-k", type=int, default=8,
                    help="neighbours blended in the field (levelset_geometry.Field k); must match the checkpoint's training")
    ap.add_argument("--perm", default="", help="opt-in axis permutation of the items (Item.map_axes), e.g. 0,2,1")
    ap.add_argument("--flip", default="", help="opt-in axis signs after --perm, e.g. 1,1,-1")
    ap.add_argument("--logh", default="extent",
                    help="leaf_logh rule for the coder (leaf_logh(): extent | x<s> | med<v>[clip] | const<v>)")
    ap.add_argument("--field-squash", type=float, default=0.0,
                    help="opt-in: code C sbar tanh(f / (C sbar)) (squash_field); must match the checkpoint's training; "
                         "0 = off")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    reg = load_registry()
    coder = None
    if a.ckpt:
        import torch
        dev = a.device if torch.cuda.is_available() else "cpu"
        coder = GC.Coder(a.ckpt, dev, chunk_q=a.chunk_q)
    saves = {int(x) for x in a.save_npz.split(",") if x}
    for run in a.runs.split(","):
        ds_name, item = run.rsplit("_", 1)
        ds = JointDataset(ds_name)
        it = Item(ds, "test", int(item), (reg[ds_name].get("patch") or {}).get("base_div", 8),
                  nearest_side=a.nearest_side, field_k=a.field_k)
        perm = [int(x) for x in a.perm.split(",")] if a.perm else [0, 1, 2]
        flip = [float(x) for x in a.flip.split(",")] if a.flip else [1.0, 1.0, 1.0]
        mapped = perm != [0, 1, 2] or min(flip) < 0
        if mapped:
            it.map_axes(perm, flip, a.nearest_side, a.field_k)
        log(f"{run}: {len(it.P):,} points, sbar {it.sbar:.4g}; {a.label} ({a.ckpt}), field {a.field}, k {a.k}"
            + (", nearest-side field" if a.nearest_side else "") + (f", logh {a.logh}" if a.logh != "extent" else "")
            + (f", field k {a.field_k}" if a.field_k != 8 else "")
            + (f", axes mapped perm {perm} flip {flip}" if mapped else "")
            + (f", field squash {a.field_squash:g}" if a.field_squash else ""))
        rows = []
        for nm in [int(x) for x in a.nmax.split(",") if x]:
            lc = ds.cache("test", int(item), nm, 0)
            if mapped:
                lc = MappedCache(lc, perm, flip)
            _, _, own, two = LS.leaf_info(lc, it.N, len(it.P), 70.0)
            for cd, tag in ([(None, "exact")] if a.exact else []) + ([(coder, a.label)] if coder else []):
                row, Xt = evaluate_item(it, lc, a.field, a.k, cd, two[own], a.fd, a.refine, a.cap, a.logh,
                                        a.field_squash)
                row.update(run=run, n_max=nm, label=tag, ckpt=a.ckpt if cd else None, logh=a.logh, perm=perm, flip=flip,
                           step=int(getattr(cd, "step", 0) or 0) if cd else None)
                rows.append(row)
                ts = row.get("two_sided") or {}
                log(f"  n{nm} {tag:12s} {row['bits_per_point']:.3f} b/pt | acc {row['accuracy']['mean']:.3f} (p99 "
                    f"{row['accuracy']['p99']:.2f}) spur {100 * row['spurious_frac']:.2f}% comp {row['completeness']:.3f}"
                    f" missed {100 * row['missed_frac']:.2f}% | two-sided {ts.get('accuracy', float('nan')):.3f} | relL1 "
                    f"{row['relL1']:.2f}% | {row['samples']:,} samples ({row['seconds']:.0f} s)")
                if nm in saves:
                    np.savez_compressed(out / f"{a.label if cd else 'exact'}_{a.field}_{run}_n{nm}.npz",
                                        X=Xt.astype(np.float32))
        (out / f"{a.label}_{a.field}_{run}.json").write_text(json.dumps(dict(run=run, label=a.label, ckpt=a.ckpt,
                                                                             field=a.field, k=a.k, rows=rows), indent=1))
    log("done")


if __name__ == "__main__":
    main()
