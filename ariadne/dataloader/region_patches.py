"""Neighbourhood ("region") batches for the context decoder (model/patch_context_decoder.py).

The local patch tokenizer trains on independent leaves. A decoder that reads each point
from its own AND neighbouring tokens has to train on NEIGHBOURHOODS: a window of leaves,
every leaf tokenized from its own points only (so the tokens are exactly those of whole-item
tokenization), the leaf graph of the window, and the (point, candidate leaf) pairs of the
partition-of-unity decoder. The loss is taken only on points of scored leaves whose 1-hop
kNN neighbours and PoU candidates all lie inside the window (context_needs /
complete_leaves; enforced per window on the Cone, checked for every crop placement on
Riemann), so every scored point has the same PoU candidates and its leaf the same neighbour
set as at whole-item evaluation. The kNN graph includes all ties at the k-th distance
(knn_edges), so it is a function of the geometry alone and a complete leaf's neighbours
are identical in the window and in the whole item. NOT guaranteed: the mixer's deeper hops
(2..mix_layers) are cut at the window edge in training (complete at evaluation); measured
effect of decoding windows vs the whole item ~3e-4 z (Riemann), ~3e-6 z (Cone).

  riemann  CEU_2D_RiemannCurvedLowRes (128^2, fields rho u v p). Random (member, t, field),
           a crop of `crop` x `crop` leaves (default 16 x 16 = 64 x 64 pixels) at 4-pixel
           (leaf) alignment. Leaves are exact 4x4 pixel blocks aligned with the native
           tokenizer's blocks (grid_leaves, not build_cells), in the global cell-centre frame
           pixel (i, j) -> ((i + 0.5) / 128, (j + 0.5) / 128), the frame GridAsPointsSource
           uses. Scored = leaves at least `rim` leaves from a crop edge that is NOT a domain
           edge (leaves on a real domain edge have all the context they will ever have);
           rim 2 makes every scored leaf complete for every placement (checked at
           construction, raises otherwise).
           Members 0..9639 train, 9640..9759 val (the native 2D Phaedra split). Values are
           z-scored with the tokenizer's stats (= CRP_STATS_TOKENIZE, no eps, as in
           scripts/eval_tok_pointclouds.py::eval_riemann).
  cone     CEU_2D_Cone (deduplicated nodes). Random train item and field, build_cells
           (n_max / base_div as the tokenizer was trained, random tiling phase in training),
           a seed leaf drawn uniformly over leaves and its `window` nearest leaves by centre;
           scored = leaves whose centre is within inner_frac of the window radius AND whose
           context is complete (a coarse neighbour whose expanded box covers a fine leaf
           can have its centre outside the window; ~0.1-0.2% of points were affected before
           this filter). Each worker keeps a small pool of loaded items (a Cone item takes
           5-40 s to read; the item's full context_needs add ~4 s).

Batch contract (collate(); all torch tensors, indices already offset for the flat batch):
  leaf_pos (L,n,3) f32, leaf_val (L,n) f32, leaf_mask (L,n) bool   encoder input
  leaf_logh, leaf_logn (L,) f32                                     log half-size, log count
  e_src, e_dst (E,) i64, e_rel (E,3) f32, e_logr (E,) f32           kNN leaf graph, j -> i
  p_pt, p_leaf (P,) i64, p_u (P,3) f32, p_own (P,) bool             PoU pairs
  q_val (Q,) f32, q_leaf, q_slot (Q,) i64, q_win (Q,) i64, n_q      scored points
Geometry is computed in float64 on the CPU and handed over as float32 offsets / ratios.
"""
from __future__ import annotations

import collections
import itertools
from dataclasses import dataclass

import h5py
import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from ariadne.dataloader.pointcloud_patches import (RECOMMENDED, RIEMANN_MEMBER_RANGES, RIEMANN_PATH, _stat,
                                                     build_cells, canonical, field_stats, make_source)

RIEMANN_FIELDS = ("rho", "u", "v", "p")
# = scripts/phaedra2d_baseline.py::CRP_STATS_TOKENIZE = configs/data_2d_riemanncurved.yaml
RIEMANN_STATS = {"rho": (0.548238, 0.322666), "u": (0.00042, 0.275455),
                 "v": (0.0026327, 0.275455), "p": (0.552022, 0.169886)}


def tokenizer_leaf_setting(tok_cfg):
    """(pc_dataset, n_max, base_div) a PatchGNNTokenizer checkpoint was trained with, resolved
    as scripts/train_patch_gnn_ae.py does (--pc-nmax / --pc-basediv, else RECOMMENDED[pc_dataset]);
    (None, None, None) for a tokenizer not trained on point-cloud leaves (e.g. Riemann 4x4)."""
    ds = tok_cfg.get("pc_dataset")
    if ds is None:
        return None, None, None
    rec = RECOMMENDED[ds]
    return ds, int(tok_cfg.get("pc_nmax") or rec["n_max"]), float(tok_cfg.get("pc_basediv") or rec["base_div"])


# ──────────────────────────────────────────────────────────────────────────────
# Geometry
# ──────────────────────────────────────────────────────────────────────────────
def _pad3(a):
    a = np.asarray(a, dtype=np.float64)
    if a.shape[-1] == 3:
        return a
    out = np.zeros(a.shape[:-1] + (3,), dtype=np.float64)
    out[..., :a.shape[-1]] = a
    return out


TIE_RTOL = 1e-9      # centre distances within this relative tolerance count as tied


def knn_edges(centers, halves, k, extra=4):
    """Directed edges src j -> dst i: for every leaf i, ALL other leaves j whose centre lies
    within d_k(i) (1 + TIE_RTOL), d_k(i) = the k-th smallest centre distance from i to another
    leaf. Ties at the k-th distance are all included (queried with k + 1 + extra neighbours,
    re-queried with more where the tie runs past that), so the graph is a deterministic
    function of the geometry, independent of the KD-tree's order: a leaf whose true
    neighbours all lie in a sub-window gets exactly the same neighbour set there as in the
    whole item. The degree is therefore >= k (k = 12 on the interior of a square lattice: the
    rings at distance 1, sqrt 2, 2; up to 17 next to a domain edge), which the mean
    aggregation absorbs. Self is excluded by index (duplicate centres are kept as
    neighbours). Edges sorted by (dst, src). Returns (src, dst, rel, logr) with
    rel = (c_j - c_i) / h_i padded to 3 dims and logr = log(h_j / h_i)."""
    centers = np.asarray(centers, dtype=np.float64)
    halves = np.asarray(halves, dtype=np.float64)
    L = len(centers)
    if L < 2 or k < 1:
        z = np.zeros(0, dtype=np.int64)
        return z, z, np.zeros((0, 3), np.float32), np.zeros(0, np.float32)
    k = min(int(k), L - 1)
    tree = cKDTree(centers)
    rows, m = np.arange(L, dtype=np.int64), int(extra)
    srcs, dsts = [], []
    while rows.size:
        kk = min(k + 1 + m, L)
        d, nb = tree.query(centers[rows], k=kk)
        d, nb = d.reshape(len(rows), kk), np.asarray(nb, dtype=np.int64).reshape(len(rows), kk)
        notself = nb != rows[:, None]
        kth = np.argmax(np.cumsum(notself, 1) >= k, axis=1)           # position of the k-th non-self
        thr = d[np.arange(len(rows)), kth] * (1.0 + TIE_RTOL)
        done = (kk == L) | (d[:, -1] > thr)                           # the tie did not run past kk
        r, c = np.nonzero(notself & (d <= thr[:, None]) & done[:, None])
        dsts.append(rows[r]); srcs.append(nb[r, c])
        rows, m = rows[~done], 4 * m + 8
    src, dst = np.concatenate(srcs), np.concatenate(dsts)
    order = np.lexsort((src, dst))
    src, dst = src[order], dst[order]
    rel = (centers[src] - centers[dst]) / halves[dst][:, None]
    logr = np.log(halves[src] / halves[dst])
    return src, dst, _pad3(rel).astype(np.float32), logr.astype(np.float32)


def pou_pairs(q, centers, halves, levels, overlap, own=None, workers=1):
    """All (query, leaf) pairs with |q - c_j|_inf < (1 + overlap) h_j, i.e. the leaves whose
    expanded box contains the query -- found EXACTLY with one L-inf ball query per tree
    level (leaves of one level share h), so no candidate is ever dropped. The own leaf
    (own[q], optional) is always included. Returns (qi, lj, u (P,3) f32, is_own (P,) bool)
    sorted by query, u = (q - c_j) / h_j."""
    q = np.asarray(q, dtype=np.float64)
    centers = np.asarray(centers, dtype=np.float64)
    halves = np.asarray(halves, dtype=np.float64)
    levels = np.asarray(levels)
    Q = len(q)
    qis, ljs = [], []
    for lev in np.unique(levels):
        sel = np.flatnonzero(levels == lev)
        h = float(halves[sel].max())
        lists = cKDTree(centers[sel]).query_ball_point(q, r=(1.0 + overlap) * h * (1 + 1e-9), p=np.inf,
                                                       workers=workers)
        lens = np.fromiter((len(x) for x in lists), dtype=np.int64, count=Q)
        n = int(lens.sum())
        if n == 0:
            continue
        qis.append(np.repeat(np.arange(Q, dtype=np.int64), lens))
        ljs.append(sel[np.fromiter(itertools.chain.from_iterable(lists), dtype=np.int64, count=n)])
    qi = np.concatenate(qis) if qis else np.zeros(0, np.int64)
    lj = np.concatenate(ljs) if ljs else np.zeros(0, np.int64)
    u = (q[qi] - centers[lj]) / halves[lj][:, None]
    inside = (np.abs(u) < 1.0 + overlap).all(1)      # strict: the bump weight is > 0
    is_own = (lj == np.asarray(own)[qi]) if own is not None else np.zeros(len(qi), dtype=bool)
    keep = inside | is_own
    qi, lj, u, is_own = qi[keep], lj[keep], u[keep], is_own[keep]
    if own is not None:
        own = np.asarray(own, dtype=np.int64)
        has = np.zeros(Q, dtype=bool)
        has[qi[is_own]] = True
        miss = np.flatnonzero(~has)
        if miss.size:
            qi = np.concatenate([qi, miss]); lj = np.concatenate([lj, own[miss]])
            u = np.concatenate([u, (q[miss] - centers[own[miss]]) / halves[own[miss]][:, None]])
            is_own = np.concatenate([is_own, np.ones(miss.size, dtype=bool)])
    order = np.lexsort((lj, qi))
    return qi[order], lj[order], _pad3(u[order]).astype(np.float32), is_own[order]


def context_needs(points, own, centers, halves, levels, overlap, knn, workers=1):
    """For every leaf l: the leaves that its scored points need in the window so that they
    decode exactly as in the whole item -- its 1-hop kNN neighbours (knn_edges) and every
    PoU candidate of its points (pou_pairs). own (N,) = leaf of each point (-1: not in any
    leaf). Returns CSR (ptr (L+1,), need (M,)): leaf l needs need[ptr[l]:ptr[l+1]].
    Deeper mixer hops (2..mix_layers) are NOT included (see the module docstring)."""
    L = len(centers)
    src, dst, _, _ = knn_edges(centers, halves, knn)
    own = np.asarray(own, dtype=np.int64)
    sel = np.flatnonzero(own >= 0)
    qi, lj, _, _ = pou_pairs(np.asarray(points)[sel], centers, halves, levels, overlap, own=own[sel],
                             workers=workers)
    a = np.concatenate([dst, own[sel][qi]])
    b = np.concatenate([src, lj])
    key = np.unique(a * L + b)                     # dedup (leaf, needed leaf), sorted by leaf
    a, b = key // L, key % L
    return np.searchsorted(a, np.arange(L + 1)), b


def complete_leaves(cand, in_win, ptr, need):
    """Boolean mask over `cand` (leaf ids): True where every needed leaf is in the window
    (in_win: bool over all leaves)."""
    cand = np.asarray(cand, dtype=np.int64)
    lens = ptr[cand + 1] - ptr[cand]
    if lens.sum() == 0:
        return np.ones(len(cand), dtype=bool)
    flat = np.repeat(ptr[cand] - np.cumsum(lens) + lens, lens) + np.arange(int(lens.sum()))
    miss = ~in_win[need[flat]]
    return np.bincount(np.repeat(np.arange(len(cand)), lens), weights=miss, minlength=len(cand)) == 0


def patch_positions(p):
    """The Riemann tokenizer's 4x4 canonical positions: slot ki * p + kj -> (c_ki, c_kj, 0)."""
    c = -1.0 + (2.0 * np.arange(p) + 1.0) / p
    a, b = np.meshgrid(c, c, indexing="ij")
    return np.stack([a.ravel(), b.ravel(), np.zeros(p * p)], 1).astype(np.float32)


@dataclass
class GridLeaves:
    """p x p pixel blocks tiling an (nI p) x (nJ p) pixel window whose first pixel is global
    pixel (i0, j0); pixel (i, j) sits at ((i0 + i + 0.5) dx, (j0 + j + 0.5) dx). Leaf
    b = bi * nJ + bj, slot ki * p + kj, i.e. exactly the carve
    G.reshape(nI, p, nJ, p).transpose(0, 2, 1, 3).reshape(-1, p * p)."""
    centers: np.ndarray        # (L, 2)
    halves: np.ndarray         # (L,)
    levels: np.ndarray         # (L,)
    counts: np.ndarray         # (L,)
    points: np.ndarray         # (N, 2), window pixel order i * W + j
    carve: np.ndarray          # (L, p*p) window pixel index of each (leaf, slot)
    bi: np.ndarray
    bj: np.ndarray


def grid_leaves(nI, nJ, p, dx, i0=0, j0=0):
    bi, bj = (a.ravel() for a in np.meshgrid(np.arange(nI), np.arange(nJ), indexing="ij"))
    L = nI * nJ
    centers = np.stack([(i0 + bi * p + p / 2) * dx, (j0 + bj * p + p / 2) * dx], 1)
    H, W = nI * p, nJ * p
    ii, jj = (a.ravel() for a in np.meshgrid(np.arange(H), np.arange(W), indexing="ij"))
    points = np.stack([(i0 + ii + 0.5) * dx, (j0 + jj + 0.5) * dx], 1)
    carve = np.empty((L, p * p), dtype=np.int64)
    carve[(ii // p) * nJ + jj // p, (ii % p) * p + jj % p] = ii * W + jj
    return GridLeaves(centers=centers, halves=np.full(L, p * dx / 2), levels=np.zeros(L, np.int64),
                      counts=np.full(L, p * p, np.int64), points=points, carve=carve, bi=bi, bj=bj)


def leaves_geometry(pos, mask, idx, centers, halves, levels, counts, points, overlap, knn,
                    q_leaves=None, workers=1):
    """Everything but the values for a set of leaves: encoder positions, the kNN leaf graph,
    and the PoU pairs of the query points = every point of `q_leaves` (default: all leaves).
    idx (L, n) maps (leaf, slot) to a row of `points` (-1 where masked).
    Returns a numpy dict (+ q_gidx, the query points' rows in `points`)."""
    L = len(centers)
    qsel = np.arange(L) if q_leaves is None else np.asarray(q_leaves, dtype=np.int64)
    rows, cols = np.nonzero(mask[qsel])
    q_leaf, q_slot = qsel[rows], cols.astype(np.int64)
    q_gidx = idx[q_leaf, q_slot]
    src, dst, rel, logr = knn_edges(centers, halves, knn)
    p_pt, p_leaf, p_u, p_own = pou_pairs(np.asarray(points)[q_gidx], centers, halves, levels, overlap,
                                         own=q_leaf, workers=workers)
    return dict(leaf_pos=np.asarray(pos, np.float32), leaf_mask=np.asarray(mask, bool),
                leaf_logh=np.log(np.asarray(halves, np.float64)).astype(np.float32),
                leaf_logn=np.log(np.maximum(np.asarray(counts, np.float64), 1.0)).astype(np.float32),
                e_src=src, e_dst=dst, e_rel=rel, e_logr=logr,
                p_pt=p_pt, p_leaf=p_leaf, p_u=p_u, p_own=p_own,
                q_leaf=q_leaf, q_slot=q_slot, q_gidx=q_gidx, n_q=len(q_leaf))


def with_values(geo, idx, z):
    """Fill a leaves_geometry dict with values z (per point row) -> a window dict."""
    w = {k: v for k, v in geo.items() if k != "q_gidx"}
    w["leaf_val"] = np.where(geo["leaf_mask"], z[np.maximum(idx, 0)], 0.0).astype(np.float32)
    w["q_val"] = z[geo["q_gidx"]].astype(np.float32)
    return w


_LEAF_IDX = ("e_src", "e_dst", "p_leaf", "q_leaf")
_PT_IDX = ("p_pt",)


def collate(ws):
    """List of window dicts -> one flat batch (torch), indices offset per window."""
    nl = [len(w["leaf_logh"]) for w in ws]
    nq = [int(w["n_q"]) for w in ws]
    loff = np.cumsum([0] + nl)[:-1]
    qoff = np.cumsum([0] + nq)[:-1]
    out = {}
    for k in ws[0]:
        if k == "n_q":
            continue
        if k in _LEAF_IDX:
            a = np.concatenate([w[k] + o for w, o in zip(ws, loff)])
        elif k in _PT_IDX:
            a = np.concatenate([w[k] + o for w, o in zip(ws, qoff)])
        else:
            a = np.concatenate([np.asarray(w[k]) for w in ws])
        out[k] = torch.from_numpy(np.ascontiguousarray(a))
    out["q_win"] = torch.from_numpy(np.repeat(np.arange(len(ws)), nq))
    out["n_q"] = torch.tensor(sum(nq))
    return out


def to_device(b, dev):
    return {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}


def _worker_rng(seed):
    wi = get_worker_info()
    return np.random.default_rng(seed + (wi.id if wi else 0) * 7919)


# ──────────────────────────────────────────────────────────────────────────────
# RiemannCurved windows
# ──────────────────────────────────────────────────────────────────────────────
class RiemannRegionStream(IterableDataset):
    def __init__(self, split="train", batch=16, crop=16, rim=2, p=4, overlap=0.5, knn=12,
                 snaps_per_read=8, batches_per_read=8, seed=0, path=RIEMANN_PATH,
                 fields=RIEMANN_FIELDS, stats=None, times=None):
        super().__init__()
        self.split, self.B, self.crop, self.rim, self.p = split, batch, crop, rim, p
        self.overlap, self.knn, self.V, self.K, self.seed = overlap, knn, snaps_per_read, batches_per_read, seed
        self.path, self.fields = str(path), list(fields)
        self.stats = dict(RIEMANN_STATS if stats is None else stats)
        lo, hi = RIEMANN_MEMBER_RANGES[split]
        self.members = np.arange(lo, hi)
        with h5py.File(self.path, "r") as h:
            shp = h[self.fields[0]].shape
        self.n_t, self.G = int(shp[1]), int(shp[-1])
        self.times = np.arange(self.n_t) if times is None else np.asarray(times)
        self.nL = self.G // p
        if crop > self.nL:
            raise ValueError(f"crop {crop} leaves > {self.nL} leaves per side")
        self.gl = grid_leaves(crop, crop, p, 1.0 / self.G)
        self.pos = np.broadcast_to(patch_positions(p), (crop * crop, p * p, 3))
        self.mask = np.ones((crop * crop, p * p), dtype=bool)
        self._cfg = {}
        self.check_complete()

    def check_complete(self):
        """Raise unless, for EVERY crop placement, each scored leaf's 1-hop kNN neighbours and
        its points' PoU candidates in the full nL x nL domain lie inside the crop (rim too
        small otherwise). Scored sets depend on the placement only through which crop sides
        are domain sides, so this is a one-time check."""
        nL, c = self.nL, self.crop
        full = grid_leaves(nL, nL, self.p, 1.0 / self.G)
        own = np.repeat(np.arange(nL * nL), self.p * self.p)
        own_rows = np.empty(len(full.points), np.int64); own_rows[full.carve.ravel()] = own
        ptr, need = context_needs(full.points, own_rows, full.centers, full.halves, full.levels,
                                  self.overlap, self.knn)
        in_win = np.zeros(nL * nL, dtype=bool)
        bad = 0
        for oi in range(nL - c + 1):
            for oj in range(nL - c + 1):
                edges = (oi == 0, oi + c == nL, oj == 0, oj + c == nL)
                lo_i, hi_i, lo_j, hi_j = edges
                gl, r = self.gl, self.rim
                ok = (((gl.bi >= r) | lo_i) & ((gl.bi < c - r) | hi_i) & ((gl.bj >= r) | lo_j) & ((gl.bj < c - r) | hi_j))
                glob = (oi + gl.bi) * nL + (oj + gl.bj)
                in_win[:] = False; in_win[glob] = True
                bad += int((~complete_leaves(glob[ok], in_win, ptr, need)).sum())
        if bad:
            raise ValueError(f"crop {c} / rim {self.rim}: {bad} scored leaves (over all placements) lack "
                             "context they have in the full field; increase --rim")

    def geometry(self, edges):
        """edges = (oi == 0, oi + crop == nL, oj == 0, oj + crop == nL): which crop sides are
        domain sides. Cached: the window geometry only depends on this."""
        if edges not in self._cfg:
            lo_i, hi_i, lo_j, hi_j = edges
            c, r, gl = self.crop, self.rim, self.gl
            ok_i = ((gl.bi >= r) | lo_i) & ((gl.bi < c - r) | hi_i)
            ok_j = ((gl.bj >= r) | lo_j) & ((gl.bj < c - r) | hi_j)
            self._cfg[edges] = leaves_geometry(self.pos, self.mask, gl.carve, gl.centers, gl.halves, gl.levels,
                                               gl.counts, gl.points, self.overlap, self.knn,
                                               q_leaves=np.flatnonzero(ok_i & ok_j))
        return self._cfg[edges]

    def window(self, vol, oi, oj):
        """vol (G, G) z-scored field, (oi, oj) crop origin in leaves."""
        c, p = self.crop, self.p
        edges = (oi == 0, oi + c == self.nL, oj == 0, oj + c == self.nL)
        px = np.ascontiguousarray(vol[oi * p:(oi + c) * p, oj * p:(oj + c) * p]).ravel()
        return with_values(self.geometry(edges), self.gl.carve, px)

    def read(self, h, m, t):
        return np.stack([(h[f][m, t].astype(np.float64) - self.stats[f][0]) / self.stats[f][1]
                         for f in self.fields]).astype(np.float32)

    def __iter__(self):
        rng = _worker_rng(self.seed)
        n_o = self.nL - self.crop + 1
        with h5py.File(self.path, "r") as h:
            while True:
                pool = np.stack([self.read(h, int(rng.choice(self.members)), int(rng.choice(self.times)))
                                 for _ in range(self.V)])
                for _ in range(self.K):
                    ws = []
                    for _ in range(self.B):
                        s, f = int(rng.integers(self.V)), int(rng.integers(len(self.fields)))
                        oi, oj = (int(x) for x in rng.integers(0, n_o, size=2))
                        ws.append(self.window(pool[s, f], oi, oj))
                    yield collate(ws)


# ──────────────────────────────────────────────────────────────────────────────
# Cone windows
# ──────────────────────────────────────────────────────────────────────────────
class ConeRegionStream(IterableDataset):
    def __init__(self, split="train", batch=16, window=256, inner_frac=0.7, n_max=16, base_div=80.0,
                 overlap=0.5, knn=12, pool_items=2, refresh_every=256, seed=0, jitter=None, stats=None,
                 fields=None, max_depth=12, source_kw=None):
        super().__init__()
        self.split, self.B, self.W, self.inner_frac = split, batch, window, inner_frac
        self.n_max, self.base_div, self.max_depth = n_max, base_div, max_depth
        self.overlap, self.knn, self.seed = overlap, knn, seed
        self.pool_items, self.refresh_every = pool_items, refresh_every
        self.jitter = (split == "train") if jitter is None else bool(jitter)
        self.source = make_source("cone", **(source_kw or {}))
        self.fields = list(fields or self.source.fields)
        self.stats = stats if stats is not None else field_stats(self.source, fields=self.fields)

    def entry(self, rng, i=None):
        i = int(rng.integers(self.source.n_items(self.split))) if i is None else int(i)
        pts, vals = self.source.load_all(self.split, i, self.fields)
        z = np.empty((len(self.fields), len(pts)), dtype=np.float32)
        for fi, f in enumerate(self.fields):
            mu, sd = _stat(self.stats, f)
            z[fi] = (vals[f].astype(np.float64) - mu) / sd
        off = rng.random(pts.shape[1]) if self.jitter else None
        cells = build_cells(pts, self.n_max, self.base_div, self.max_depth, offset=off)
        P = np.asarray(pts, np.float64)
        own = np.full(len(P), -1, dtype=np.int64)
        own[cells.idx] = np.repeat(np.arange(len(cells)), cells.count)
        ptr, need = context_needs(P, own, cells.center, cells.half, cells.depth, self.overlap, self.knn)
        return dict(pts=P, z=z, cells=cells, tree=cKDTree(cells.center), item=i, need_ptr=ptr, need=need)

    def window_leaves(self, rng, e, seed_leaf=None, tries=16):
        """-> (win, inner): the window's leaf ids (the W nearest leaves by centre to a seed
        leaf) and the positions in `win` of the scored leaves = those within inner_frac of the
        window radius whose 1-hop neighbours and PoU candidates are ALL in the window
        (complete_leaves on the item's context_needs). A seed whose window has no complete
        leaf (only possible for tiny windows) is redrawn."""
        cells = e["cells"]
        L = len(cells)
        W = min(self.W, L)
        in_win = np.zeros(L, dtype=bool)
        for t in range(tries):
            j0 = int(rng.integers(L)) if (seed_leaf is None or t > 0) else int(seed_leaf)
            d, win = e["tree"].query(cells.center[j0], k=W)
            d, win = np.atleast_1d(d), np.atleast_1d(win).astype(np.int64)
            inner = np.flatnonzero(d <= self.inner_frac * d.max())
            in_win[win] = True
            inner = inner[complete_leaves(win[inner], in_win, e["need_ptr"], e["need"])]
            in_win[win] = False
            if inner.size:
                return win, inner
        raise RuntimeError(f"no window of {W} leaves with a complete scored leaf in {tries} tries; "
                           "increase --cone-window")

    def window(self, rng, e, fi, seed_leaf=None):
        cells = e["cells"]
        win, inner = self.window_leaves(rng, e, seed_leaf)
        pos, mask, idx = canonical(e["pts"], cells, self.n_max, leaves=win)
        geo = leaves_geometry(pos, mask, idx, cells.center[win], cells.half[win], cells.depth[win],
                              cells.count[win], e["pts"], self.overlap, self.knn, q_leaves=inner)
        return with_values(geo, idx, e["z"][fi])

    def __iter__(self):
        rng = _worker_rng(self.seed)
        pool = collections.deque(maxlen=self.pool_items)
        while len(pool) < self.pool_items:
            pool.append(self.entry(rng))
        while True:
            for _ in range(self.refresh_every):
                ws = []
                for _ in range(self.B):
                    e = pool[int(rng.integers(len(pool)))]
                    ws.append(self.window(rng, e, int(rng.integers(len(self.fields)))))
                yield collate(ws)
            pool.append(self.entry(rng))


class RegionSampler:
    """DataLoader over a region stream (workers build whole batches); .sample() -> device batch."""

    def __init__(self, stream, num_workers=6, device="cpu", prefetch_factor=4):
        self.device = torch.device(device)
        self._it = iter(DataLoader(stream, batch_size=None, num_workers=num_workers,
                                   pin_memory=self.device.type == "cuda",
                                   persistent_workers=num_workers > 0,
                                   prefetch_factor=prefetch_factor if num_workers > 0 else None))

    def sample(self):
        return to_device(next(self._it), self.device)


def fixed_batches(stream, n):
    """n batches drawn in the calling process (deterministic given the stream's seed)."""
    it = iter(stream)
    return [next(it) for _ in range(n)]
