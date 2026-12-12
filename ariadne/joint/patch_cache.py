"""Offline patch cache for point-cloud items (meshes, surfaces, volumes) of the joint tokenizer.

For one geometry (a point set) and one leaf size n_max, the cache holds everything the training
and evaluation loaders need so they never build geometry on the fly:

  perm    (N,)   int32   point indices in leaf order        = pointcloud_patches.Cells.idx
  count   (L,)   int16   points per leaf                    = Cells.count
  center  (L,d)  float64 leaf centres                        = Cells.center
  half    (L,)   float64 leaf half-sizes                     = Cells.half
  depth   (L,)   int8    tree level                          = Cells.depth
  edge_ptr(L+1,) int64   CSR over DESTINATION leaves i: the sources j of the directed kNN edges
  edge_src(E,)   int32   j -> i are edge_src[edge_ptr[i]:edge_ptr[i+1]], ascending
                         (= region_patches.knn_edges(center, half, knn), ties at the k-th distance
                         included, sorted by (dst, src))
  offset  (d,)   float64 tiling phase passed to build_cells (NaN = deterministic tiling, phase 0)

The leaves are EXACTLY build_cells(points_f32, n_max, base_div, max_depth, offset) -- same algorithm, same
leaf order, same within-leaf point order -- so LeafCache.to_cells() can be handed to the existing
canonical() and every existing evaluation (reconstruct_item, context decoder) sees identical patches.
Phase 0 is the deterministic tiling used for evaluation; phases >= 1 use a random root-grid offset that is
a deterministic function of (geometry key, phase), the offline stand-in for the samplers' jitter=True.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from ariadne.dataloader.pointcloud_patches import Cells, build_cells, canonical
from ariadne.dataloader.region_patches import TIE_RTOL, _pad3, knn_edges

CACHE_ARRAYS = ("perm", "count", "center", "half", "depth", "edge_ptr", "edge_src")


def bbox(points):
    """(lo (d,), extent) exactly as build_cells computes them (extent = longest side, padded)."""
    pts = np.asarray(points, dtype=np.float64)
    lo, hi = pts.min(0), pts.max(0)
    return lo, float((hi - lo).max()) * (1 + 1e-9) + 1e-12


def phase_offset(key, phase, dim):
    """Root-grid offset in [0, 1)^dim for tiling phase `phase` of the geometry named `key`
    (None for phase 0 = the deterministic tiling). Deterministic in (key, phase)."""
    if int(phase) == 0:
        return None
    seed = int.from_bytes(hashlib.sha1(f"{key}|phase{int(phase)}".encode()).digest()[:8], "little")
    return np.random.default_rng(seed).random(int(dim))


@dataclass
class LeafCache:
    n_max: int
    phase: int
    offset: np.ndarray          # (d,) float64, NaN for phase 0
    perm: np.ndarray            # (N,) int32
    count: np.ndarray           # (L,) int16
    center: np.ndarray          # (L, d) float64
    half: np.ndarray            # (L,) float64
    depth: np.ndarray           # (L,) int8
    edge_ptr: np.ndarray        # (L+1,) int64
    edge_src: np.ndarray        # (E,) int32
    base_div: float = 32.0
    max_depth: int = 12
    knn: int = 12

    @property
    def n_leaves(self):
        return int(len(self.count))

    @property
    def n_points(self):
        return int(len(self.perm))

    @property
    def n_edges(self):
        return int(len(self.edge_src))

    @property
    def nbytes(self):
        return int(sum(getattr(self, a).nbytes for a in CACHE_ARRAYS))

    def start(self):
        c = self.count.astype(np.int64)
        return np.concatenate([[0], np.cumsum(c)[:-1]]).astype(np.int64)

    def to_cells(self):
        """-> pointcloud_patches.Cells (int64 / int16 dtypes as build_cells returns them)."""
        return Cells(idx=self.perm.astype(np.int64), start=self.start(), count=self.count.astype(np.int64),
                     center=np.asarray(self.center, np.float64), half=np.asarray(self.half, np.float64),
                     depth=self.depth.astype(np.int16))

    def canonical(self, points, leaves=None, n=None):
        """-> (pos (L', n, 3) f32, mask (L', n) bool, idx (L', n) int64) via pointcloud_patches.canonical;
        n defaults to this cache's n_max."""
        return canonical(points, self.to_cells(), self.n_max if n is None else n, leaves=leaves)

    def dst(self):
        return np.repeat(np.arange(self.n_leaves, dtype=np.int64), np.diff(self.edge_ptr))

    def edges(self):
        """(src, dst, rel, logr) identical to region_patches.knn_edges(center, half, knn):
        rel = (c_j - c_i) / h_i padded to 3 dims, logr = log(h_j / h_i)."""
        src = self.edge_src.astype(np.int64)
        dst = self.dst()
        c, h = np.asarray(self.center, np.float64), np.asarray(self.half, np.float64)
        rel = (c[src] - c[dst]) / h[dst][:, None]
        logr = np.log(h[src] / h[dst])
        return src, dst, _pad3(rel).astype(np.float32), logr.astype(np.float32)

    def in_neighbors(self, i):
        return self.edge_src[self.edge_ptr[i]:self.edge_ptr[i + 1]]

    def khop(self, seeds, hops):
        """Leaves within `hops` hops of `seeds` along reversed edges (every leaf whose message can
        reach a seed in `hops` rounds), sorted. hops = 0 returns the seeds."""
        cur = np.unique(np.asarray(seeds, dtype=np.int64))
        seen = np.zeros(self.n_leaves, dtype=bool)
        seen[cur] = True
        for _ in range(int(hops)):
            if cur.size == 0:
                break
            lo, hi = self.edge_ptr[cur], self.edge_ptr[cur + 1]
            lens = hi - lo
            flat = np.repeat(lo - np.cumsum(lens) + lens, lens) + np.arange(int(lens.sum()))
            nb = np.unique(self.edge_src[flat])
            cur = nb[~seen[nb]]
            seen[cur] = True
        return np.flatnonzero(seen)

    def check(self, n_points=None):
        """Raise unless every point sits in exactly one leaf, counts <= n_max, and the CSR is well formed."""
        N = self.n_points if n_points is None else int(n_points)
        if len(self.perm) != N or not np.array_equal(np.bincount(self.perm, minlength=N), np.ones(N, np.int64)):
            raise ValueError("patch cache: leaves do not cover every point exactly once")
        if int(self.count.astype(np.int64).sum()) != N or int(self.count.max(initial=0)) > self.n_max:
            raise ValueError("patch cache: leaf counts inconsistent with N / n_max")
        L = self.n_leaves
        if (len(self.edge_ptr) != L + 1 or self.edge_ptr[0] != 0 or self.edge_ptr[-1] != len(self.edge_src)
                or (np.diff(self.edge_ptr) < 0).any()):
            raise ValueError("patch cache: malformed edge CSR")
        if len(self.edge_src) and (int(self.edge_src.min()) < 0 or int(self.edge_src.max()) >= L):
            raise ValueError("patch cache: edge source out of range")
        return True


def build_leaf_cache(points, n_max, base_div=32.0, max_depth=12, knn=12, offset=None, phase=0):
    """One LeafCache from (N, d) points. Build on the STORED (float32) coordinates."""
    pts = np.asarray(points)
    dim = pts.shape[1]
    cells = build_cells(pts, int(n_max), base_div, int(max_depth), offset=offset)
    src, dst, _, _ = knn_edges(cells.center, cells.half, int(knn))
    L = len(cells)
    if len(dst) and (np.diff(dst) < 0).any():
        raise RuntimeError("knn_edges no longer returns edges sorted by destination")
    edge_ptr = np.searchsorted(dst, np.arange(L + 1)).astype(np.int64)
    if max_depth > 127 or int(cells.count.max(initial=0)) > np.iinfo(np.int16).max:
        raise ValueError("max_depth / n_max out of range for the cache dtypes")
    off = np.full(dim, np.nan) if offset is None else np.asarray(offset, dtype=np.float64)
    return LeafCache(n_max=int(n_max), phase=int(phase), offset=off,
                     perm=cells.idx.astype(np.int32), count=cells.count.astype(np.int16),
                     center=np.ascontiguousarray(cells.center, dtype=np.float64),
                     half=np.ascontiguousarray(cells.half, dtype=np.float64),
                     depth=cells.depth.astype(np.int8), edge_ptr=edge_ptr, edge_src=src.astype(np.int32),
                     base_div=float(base_div), max_depth=int(max_depth), knn=int(knn))


def base_div_for(base_div, n_max):
    """base_div may be one number or a mapping {n_max: base_div} (YAML int keys or JSON str keys)."""
    if isinstance(base_div, dict):
        for k in (int(n_max), str(int(n_max))):
            if k in base_div:
                return float(base_div[k])
        raise KeyError(f"base_div mapping {base_div} has no entry for n_max {n_max}")
    return float(base_div)


def build_patch_cache(points, n_max_list=(16, 32, 64), base_div=32.0, max_depth=12, knn=12, n_phases=1,
                      key="geom", check=True):
    """{(n_max, phase): LeafCache} for every n_max in n_max_list and phase in range(n_phases).
    base_div: one number or {n_max: base_div}. `key` names the geometry for the phase offsets (use a stable
    string, e.g. the geometry key or its point hash)."""
    pts = np.asarray(points)
    if pts.ndim != 2 or pts.shape[1] not in (2, 3):
        raise ValueError(f"points must be (N, 2|3), got {pts.shape}")
    if len(pts) == 0:
        raise ValueError("empty geometry")
    out = {}
    for ph in range(int(n_phases)):
        off = phase_offset(key, ph, pts.shape[1])
        for n in n_max_list:
            c = build_leaf_cache(pts, n, base_div_for(base_div, n), max_depth, knn, offset=off, phase=ph)
            if check:
                c.check(len(pts))
            out[(int(n), ph)] = c
    return out


__all__ = ["LeafCache", "build_leaf_cache", "build_patch_cache", "base_div_for", "phase_offset", "bbox", "CACHE_ARRAYS",
           "TIE_RTOL"]
