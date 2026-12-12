"""Patches carved from UNSTRUCTURED point clouds (adaptive meshes, surface clouds, or a
regular grid treated as points), in the same batch format as the synthetic and real-grid
samplers (ariadne/dataloader/synthetic_fields.py, real_patches.py), so the patch
tokenizer trains and evaluates on them without code changes.

Sources (all expose .name, .fields, .dim, .n_items(split), .load(split, i, field)):
  ConeSource          CEU_2D_Cone.vtkhdf, adaptive 2D mesh, fields p rho v1 v2. Duplicated
                      element-boundary nodes (~35%) are merged by default (dedup=True). The mesh
                      is re-adapted every step (90k -> ~450k points), so points are read per
                      step. Split by SAMPLE: first 100 train, next 16 val, last 16 test.
                      Items are (sample, step >= 1): step 0 is uniform freestream.
                      Samples 56 and 84 are short (37 / 38 steps), not 41 like the rest;
                      SampleOffsets handles that.
  NASACRMSource       NASA-CRM surface clouds (~454k points, 3D), PressureCoefficient.
                      train/ minus its last 10 files = train, those 10 = val, test/ = test.
  GridAsPointsSource  a (member, time, *grid) NetCDF/HDF5 grid presented as cell-centre
                      points in [0, 1]^d (default CEU_2D_RiemannCurvedLowRes, 128^2;
                      members 0-9639 train, 9640-9759 val, 9760-9999 test, i.e. the
                      native 2D Phaedra tokenizer's split).

Patches are the leaves of an adaptive quadtree / octree (build_cells): a root grid of
base_div cells along the longest bounding-box axis, and any cell holding more than n_max
points is split until it fits. Every point lands in exactly one leaf and none is dropped
(an overflowing cell at max_depth is chunked). canonical() maps each leaf to the
tokenizer's canonical cube: coords in [-1, 1], 2D padded with z = 0.

Batch contract (matches real_patches.py):
  pos  (B, n_max, 3) f32  canonical coords, zeros where masked
  val  (B, n_max)    f32  values z-scored with the per-field (mean, std), zero where masked
  mask (B, n_max)    bool
  qpos, qval              copies of pos, val (no off-point targets: use query_weight 0)
  kind (B,)          long = -1 (random cloud)
  scale (B, 1)       f32  per-patch std of val over valid points, clamped >= 1e-3
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from ariadne.dataloader.dataloader import _split_members

CONE_PATH = "/path/to/raw_data/unstruct_data/bluff_unsteady/CEU_2D_Cone.vtkhdf"
CRM_DIR = "/path/to/raw_data/unstruct_data/nasa_crm"
RIEMANN_PATH = "/path/to/raw_data/synthetic/CEU_2D_RiemannCurvedLowRes.nc"
SPLITS = ("train", "val", "test")
# CEU_2D_RiemannCurvedLowRes member split of the native 2D Phaedra tokenizer
# (Phaedra/configs/data_pretraining.yaml: max_num_val_samples 120, max_num_test_samples
# 240; recorded as split_*_range in token_data/Phaedra_tokens/CEU2D_RiemannCurvedTokens.nc).
RIEMANN_MEMBER_RANGES = {"train": (0, 9640), "val": (9640, 9760), "test": (9760, 10000)}

# Leaf sizes giving a MEDIAN of ~8 points per leaf (a 9-channel token ~ one channel per
# point), measured by scanning build_cells over several items per dataset:
#   cone      n_max 16, base_div 80 : (dedup=True, the default) median 9, mean 8.3, every per-item
#             median 9 over 9 train/val/test items, 9*tokens/points 1.09. The merged nodes form a
#             lattice, so leaf sizes are quantised (base_div 96 -> median 6, 72 -> 9 / mean 9.5,
#             64 -> 12). With dedup=False (raw per-element nodes): n_max 16, base_div 96 gives
#             median 8, mean 8.6, 9*tokens/points 1.05.
#   nasa_crm  n_max 24, base_div 32 : median 8, mean 9.3, 9*tokens/points 0.97 (n_max 16 -> median 6,
#             n_max 32 -> median 10; base_div <= 128 barely matters, the octree is density-driven)
#   riemann   n_max 16, base_div 45 : median 9, mean 8.1 (a square lattice only gives 4/6/9-point
#             boxes; 2025 leaves of 9/6/4 points), 9*tokens/points 1.11
RECOMMENDED = {
    "cone": dict(n_max=16, base_div=80),          # for ConeSource(dedup=True); raw nodes: base_div 96
    "nasa_crm": dict(n_max=24, base_div=32),
    "riemann": dict(n_max=16, base_div=45),
}


def _check_split(split):
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")


# ──────────────────────────────────────────────────────────────────────────────
# Sources
# ──────────────────────────────────────────────────────────────────────────────
def _dedup(points, tol=1e-6):
    """Merge coincident points. CEU_2D_Cone stores its 4th-order Lagrange quads (VTK type
    70, 25 nodes each) PER ELEMENT, so every node on an element edge appears up to 5 times
    -- about 35% of raw points are duplicates, carrying slightly different values (mean
    spread ~0.002 in rho, up to ~1.3 across shocks). As a point cloud those are one sample
    location, and keeping them both inflates the point count and hands a patch tokenizer
    near-identical copies that are trivially reconstructible.

    Returns (first, inverse, counts): points[first] are the unique representatives and
    values average as np.bincount(inverse, v) / counts."""
    P = np.asarray(points, dtype=np.float64)
    q = np.rint((P - P.min(0)) / tol).astype(np.int64)
    span = q.max(0) + 1
    if np.prod(span.astype(np.float64)) > 9.0e18:
        raise ValueError("dedup key would overflow int64; increase tol")
    key = q[:, 0]
    for d in range(1, q.shape[1]):
        key = key * span[d] + q[:, d]
    _, first, inv, cnt = np.unique(key, return_index=True, return_inverse=True, return_counts=True)
    return first, inv.ravel(), cnt


class _Source:
    name = "source"
    fields: tuple = ()
    dim = 0

    def n_items(self, split) -> int:
        raise NotImplementedError

    def load_all(self, split, i, fields=None):
        """-> (points f32 (N, dim), {field: values f32 (N,)}); points read once."""
        raise NotImplementedError

    def load(self, split, i, field):
        pts, vals = self.load_all(split, i, [field])
        return pts, vals[field]

    def load_values(self, split, i, field):
        return self.load(split, i, field)[1]

    def describe(self, split, i) -> str:
        return f"{self.name}[{split}][{i}]"

    def _check(self, split, i):
        _check_split(split)
        n = self.n_items(split)
        if not 0 <= i < n:
            raise IndexError(f"{self.name} {split}: item {i} out of range [0, {n})")


class ConeSource(_Source):
    """CEU_2D_Cone: adaptive unstructured 2D mesh, re-read per step."""

    name = "cone"
    dim = 2

    def __init__(self, path=CONE_PATH, fields=("p", "rho", "v1", "v2"), n_train=100, n_val=16,
                 dedup=True, dedup_tol=1e-6):
        self.path, self.fields = str(path), tuple(fields)
        # dedup=True merges the ~35% duplicated element-boundary nodes (see _dedup). The
        # merge map depends only on the step's mesh, so it is cached per global step.
        self.dedup, self.dedup_tol, self._dedup_cache = dedup, dedup_tol, {}
        with h5py.File(self.path, "r") as h:
            V, S = h["VTKHDF"], h["VTKHDF"]["Steps"]
            self.sample_offsets = h["SampleOffsets"][:].astype(np.int64)
            self.n_points = V["NumberOfPoints"][:].astype(np.int64)
            self.point_offsets = S["PointOffsets"][:].astype(np.int64)
            self.data_offsets = {f: S["PointDataOffsets"][f][:].astype(np.int64) for f in self.fields}
        n_s = len(self.sample_offsets) - 1
        samples = {"train": np.arange(0, n_train), "val": np.arange(n_train, n_train + n_val),
                   "test": np.arange(n_train + n_val, n_s)}
        self.samples = samples
        so = self.sample_offsets
        self._items = {}           # split -> (n_items, 2) array of (sample, step_in_sample), step >= 1
        for sp, ss in samples.items():
            it = [(s, k) for s in ss for k in range(1, int(so[s + 1] - so[s]))]
            self._items[sp] = np.asarray(it, dtype=np.int64).reshape(-1, 2)

    def n_items(self, split):
        _check_split(split)
        return len(self._items[split])

    def global_step(self, split, i):
        self._check(split, i)
        s, k = self._items[split][i]
        return int(self.sample_offsets[s] + k)

    def describe(self, split, i):
        s, k = self._items[split][i]
        st = self.global_step(split, i)
        return f"cone sample {s} step {k} (global {st}, {int(self.n_points[st]):,} pts)"

    def load_all(self, split, i, fields=None):
        fields = self.fields if fields is None else list(fields)
        st = self.global_step(split, i)
        n, po = int(self.n_points[st]), int(self.point_offsets[st])
        with h5py.File(self.path, "r") as h:
            V = h["VTKHDF"]
            pts = V["Points"][po:po + n, :2].astype(np.float32)          # z == 0
            vals = {}
            for f in fields:
                do = int(self.data_offsets[f][st])
                vals[f] = V["PointData"][f][do:do + n].astype(np.float32)
        if self.dedup:
            first, inv, cnt = self._dedup_map(st, pts)
            pts = pts[first]
            vals = {f: (np.bincount(inv, weights=v, minlength=len(cnt)) / cnt).astype(np.float32)
                    for f, v in vals.items()}
        return pts, vals

    def _dedup_map(self, st, pts=None):
        if st not in self._dedup_cache:
            if pts is None:
                n, po = int(self.n_points[st]), int(self.point_offsets[st])
                with h5py.File(self.path, "r") as h:
                    pts = h["VTKHDF"]["Points"][po:po + n, :2].astype(np.float32)
            if len(self._dedup_cache) > 64:
                self._dedup_cache.pop(next(iter(self._dedup_cache)))
            self._dedup_cache[st] = _dedup(pts, self.dedup_tol)
        return self._dedup_cache[st]

    def load_values(self, split, i, field):
        st = self.global_step(split, i)
        n, do = int(self.n_points[st]), int(self.data_offsets[field][st])
        with h5py.File(self.path, "r") as h:
            v = h["VTKHDF"]["PointData"][field][do:do + n].astype(np.float32)
        if self.dedup:
            first, inv, cnt = self._dedup_map(st)
            v = (np.bincount(inv, weights=v, minlength=len(cnt)) / cnt).astype(np.float32)
        return v


class NASACRMSource(_Source):
    """NASA-CRM surface point clouds (3D), one file per item."""

    name = "nasa_crm"
    dim = 3

    def __init__(self, root=CRM_DIR, fields=("PressureCoefficient",), n_val=10):
        self.root, self.fields = str(root), tuple(fields)
        tr = sorted(str(p) for p in (Path(self.root) / "train").glob("*.h5"))
        te = sorted(str(p) for p in (Path(self.root) / "test").glob("*.h5"))
        self.files = {"train": tr[:-n_val], "val": tr[-n_val:], "test": te}

    def n_items(self, split):
        _check_split(split)
        return len(self.files[split])

    def describe(self, split, i):
        return f"nasa_crm {split}/{Path(self.files[split][i]).name}"

    def load_all(self, split, i, fields=None):
        self._check(split, i)
        fields = self.fields if fields is None else list(fields)
        with h5py.File(self.files[split][i], "r") as h:
            pts = np.stack([h["CoordinateX"][:], h["CoordinateY"][:], h["CoordinateZ"][:]], 1).astype(np.float32)
            vals = {f: h[f][:].astype(np.float32) for f in fields}
        return pts, vals

    def load_values(self, split, i, field):
        self._check(split, i)
        with h5py.File(self.files[split][i], "r") as h:
            return h[field][:].astype(np.float32)


class GridAsPointsSource(_Source):
    """A (member, time, *grid) dataset as cell-centre points (i + 0.5) / n in [0, 1]^d,
    flattened in C order (same order as the grid's ravel). Items = (member, time) over the
    split's members (sorted), all times.

    Member split: `member_ranges` {split: (lo, hi)} if given; for CEU_2D_RiemannCurvedLowRes
    it defaults to RIEMANN_MEMBER_RANGES, the contiguous split the native 2D Phaedra
    tokenizer was trained with (and that the token file records), so the patch tokenizer
    and that baseline are scored on the SAME held-out members. The random
    _split_members(val_frac, test_frac, seed) split is used for any other file (with the
    random split 387 of the 400 Riemann test members would be Phaedra-2D training members)."""

    dim = 2

    def __init__(self, path=RIEMANN_PATH, fields=("rho", "u", "v", "p", "E"),
                 val_frac=0.04, test_frac=0.04, seed=0, name=None, member_ranges=None):
        self.path, self.fields = str(path), tuple(fields)
        self.name = name or ("riemann" if self.path == RIEMANN_PATH else "grid_" + Path(self.path).stem)
        with h5py.File(self.path, "r") as h:
            shp = h[self.fields[0]].shape
        self.n_members, self.n_times, self.grid = int(shp[0]), int(shp[1]), tuple(int(s) for s in shp[2:])
        self.dim = len(self.grid)
        if member_ranges is None and self.path == RIEMANN_PATH:
            member_ranges = RIEMANN_MEMBER_RANGES
        if member_ranges is not None:
            self.members = {sp: np.arange(int(member_ranges[sp][0]), int(member_ranges[sp][1]), dtype=np.int64)
                            for sp in SPLITS}
            if max(int(m.max()) for m in self.members.values()) >= self.n_members:
                raise ValueError(f"member_ranges {member_ranges} exceed {self.n_members} members")
        else:
            tr, va, te = _split_members(self.n_members, val_frac, test_frac, seed)
            self.members = {"train": np.sort(tr), "val": np.sort(va), "test": np.sort(te)}
        axes = [(np.arange(n, dtype=np.float64) + 0.5) / n for n in self.grid]
        mesh = np.meshgrid(*axes, indexing="ij")
        self._points = np.stack([m.ravel() for m in mesh], 1).astype(np.float32)

    def n_items(self, split):
        _check_split(split)
        return len(self.members[split]) * self.n_times

    def member_time(self, split, i):
        self._check(split, i)
        return int(self.members[split][i // self.n_times]), int(i % self.n_times)

    def describe(self, split, i):
        m, t = self.member_time(split, i)
        return f"{self.name} member {m} t {t}"

    def load_all(self, split, i, fields=None):
        fields = self.fields if fields is None else list(fields)
        m, t = self.member_time(split, i)
        with h5py.File(self.path, "r", swmr=True) as h:
            vals = {f: h[f][m, t].astype(np.float32).ravel() for f in fields}
        return self._points.copy(), vals


def make_source(name, **kw):
    name = name.lower()
    if name == "cone":
        return ConeSource(**kw)
    if name in ("crm", "nasa_crm", "nasacrm"):
        return NASACRMSource(**kw)
    if name == "riemann":
        return GridAsPointsSource(**kw)
    raise ValueError(f"unknown point-cloud source {name!r}")


# ──────────────────────────────────────────────────────────────────────────────
# Field statistics
# ──────────────────────────────────────────────────────────────────────────────
def _stats_dir():
    base = os.environ.get("SCRATCH") or str(Path.home() / ".cache")
    return Path(base) / "ariadne" / "pc_stats"


def compute_field_stats(source, field, split="train", n_items=8, cache_dir=None):
    """(mean, std) of `field` over all points of n_items evenly spaced items of `split`
    (point-weighted), cached as JSON under $SCRATCH/ariadne/pc_stats/."""
    ident = getattr(source, "path", None) or getattr(source, "root", None) or source.name
    n = source.n_items(split)
    # the split size is part of the key, so a source built with a different split
    # (e.g. ConeSource(n_train=...)) never reuses another split's statistics; so is the
    # duplicate merge (ConeSource(dedup=...)), which changes the point set the stats weight
    dd = f"|dedup{getattr(source, 'dedup_tol', '')}" if getattr(source, "dedup", False) else ""
    tag = hashlib.sha1(f"{ident}|{split}|{n}{dd}".encode()).hexdigest()[:8]
    d = Path(cache_dir) if cache_dir else _stats_dir()
    f = d / f"{source.name}_{tag}_{field}_{split}_n{n_items}.json"
    if f.exists():
        try:
            j = json.loads(f.read_text())
            return float(j["mean"]), float(j["std"])
        except (OSError, ValueError, KeyError):
            pass
    items = sorted(set(np.linspace(0, n - 1, min(n_items, n)).round().astype(int).tolist()))
    s = s2 = cnt = 0.0
    for i in items:
        v = source.load_values(split, i, field).astype(np.float64)
        s += v.sum(); s2 += (v * v).sum(); cnt += v.size
    mean = s / cnt
    std = float(np.sqrt(max(s2 / cnt - mean * mean, 0.0)))
    d.mkdir(parents=True, exist_ok=True)
    rec = dict(source=source.name, ident=str(ident), field=field, split=split, n_items=len(items),
               items=items, n_points=int(cnt), mean=float(mean), std=std)
    tmp = f.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(rec, indent=2))
    os.replace(tmp, f)
    return float(mean), std


def field_stats(source, split="train", n_items=8, fields=None):
    """{field: (mean, std)} for every field of the source (cached)."""
    return {fl: compute_field_stats(source, fl, split, n_items) for fl in (fields or source.fields)}


def _stat(stats, field):
    ms = stats[field] if isinstance(stats, dict) else stats
    return float(ms[0]), float(ms[1])


# ──────────────────────────────────────────────────────────────────────────────
# Adaptive leaves
# ──────────────────────────────────────────────────────────────────────────────
@dataclass
class Cells:
    """Leaves of the adaptive tree, stored flat. Leaf j holds points
    idx[start[j] : start[j] + count[j]] (original point indices), its box is
    center[j] +/- half[j], at tree level depth[j]. Indexing / iterating yields
    (point_idx, center, half) tuples, the layout scripts/zeroshot_pointclouds.py uses."""

    idx: np.ndarray
    start: np.ndarray
    count: np.ndarray
    center: np.ndarray
    half: np.ndarray
    depth: np.ndarray

    def __len__(self):
        return len(self.count)

    def __getitem__(self, j):
        s = int(self.start[j])
        return self.idx[s:s + int(self.count[j])], self.center[j], float(self.half[j])

    def __iter__(self):
        for j in range(len(self)):
            yield self[j]


def build_cells(points, n_max, base_div=32, max_depth=12, offset=None):
    """Adaptive quadtree/octree leaves (same algorithm and leaf order as
    scripts/zeroshot_pointclouds.py:build_cells, vectorised).

    Root cells have edge h0 = extent / base_div (extent = longest bounding-box side); a
    cell with more than n_max points is split in 2^dim until it fits; at max_depth an
    overflowing cell is chunked into consecutive groups of n_max, so nothing is dropped.
    `offset` in [0, 1)^dim shifts the root grid by -offset * h0 (random tiling phase for
    training); None gives the deterministic tiling."""
    pts = np.asarray(points, dtype=np.float64)
    N, dim = pts.shape
    lo = pts.min(0)
    hi = pts.max(0)
    ext = float((hi - lo).max()) * (1 + 1e-9) + 1e-12
    h0 = ext / base_div
    if offset is not None:
        lo = lo - np.asarray(offset, dtype=np.float64) * h0
    parts = collections.defaultdict(list)
    active = np.arange(N, dtype=np.int64)
    for L in range(max_depth + 1):
        if active.size == 0:
            break
        h = h0 / 2 ** L
        k = np.maximum(np.floor((pts[active] - lo) / h).astype(np.int64), 0)
        M = int(k.max()) + 1
        if M ** dim < 2 ** 62:                       # lexicographic key, first axis most significant
            code = np.zeros(len(active), dtype=np.int64)
            for d in range(dim):
                code = code * M + k[:, d]
            order = np.argsort(code, kind="stable")
            cs = code[order]
            first = np.empty(len(cs), dtype=bool); first[0] = True
            np.not_equal(cs[1:], cs[:-1], out=first[1:])
        else:                                        # fallback for extreme depth x base_div
            _, inv = np.unique(k, axis=0, return_inverse=True)
            order = np.argsort(inv.ravel(), kind="stable")
            ci = inv.ravel()[order]
            first = np.empty(len(ci), dtype=bool); first[0] = True
            np.not_equal(ci[1:], ci[:-1], out=first[1:])
        starts = np.flatnonzero(first)
        cnt = np.diff(np.append(starts, len(order)))
        cell_sorted = np.cumsum(first) - 1           # cell id of each sorted point
        last = L == max_depth
        is_leaf = (cnt <= n_max) | last
        leaf_pt = is_leaf[cell_sorted]
        lc = np.flatnonzero(is_leaf)
        if lc.size:
            c_cnt = cnt[lc]
            centers = lo + (k[order[starts[lc]]] + 0.5) * h
            if last:
                nch = -(-c_cnt // n_max)
                if (nch > 1).any():                  # overflow at max depth: chunk, never drop
                    rep = np.repeat(np.arange(len(lc)), nch)
                    within = np.arange(int(nch.sum())) - np.repeat(np.cumsum(nch) - nch, nch)
                    c_cnt = np.minimum(n_max, c_cnt[rep] - within * n_max)
                    centers = centers[rep]
            parts["idx"].append(active[order[leaf_pt]])
            parts["count"].append(c_cnt)
            parts["center"].append(centers)
            parts["half"].append(np.full(len(c_cnt), h / 2))
            parts["depth"].append(np.full(len(c_cnt), L, dtype=np.int16))
        cell_orig = np.empty(len(order), dtype=np.int64)
        cell_orig[order] = cell_sorted
        active = active[~is_leaf[cell_orig]]         # stays ascending, as in the original
    count = np.concatenate(parts["count"]).astype(np.int64)
    start = np.concatenate([[0], np.cumsum(count)[:-1]]).astype(np.int64)
    return Cells(idx=np.concatenate(parts["idx"]), start=start, count=count,
                 center=np.concatenate(parts["center"]), half=np.concatenate(parts["half"]),
                 depth=np.concatenate(parts["depth"]))


def canonical(points, cells, n_max=None, leaves=None):
    """Leaves -> padded canonical patches.

    Returns (pos, mask, idx):
      pos  (L, n, 3) f32 : (p - center) / half, clipped to [-1, 1]; 2D padded with z = 0;
                           zeros where masked
      mask (L, n) bool
      idx  (L, n) int64  : original point index, -1 where masked
    n = n_max (default: the largest leaf). `leaves` selects a subset of leaf indices."""
    pts = np.asarray(points, dtype=np.float64)
    dim = pts.shape[1]
    sel = np.arange(len(cells)) if leaves is None else np.asarray(leaves, dtype=np.int64)
    cnt = cells.count[sel]
    n = int(n_max) if n_max is not None else int(cnt.max())
    if cnt.size and int(cnt.max()) > n:
        raise ValueError(f"leaf with {int(cnt.max())} points > n_max={n}")
    B = len(sel)
    row = np.repeat(np.arange(B), cnt)
    slot = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    pidx = cells.idx[np.repeat(cells.start[sel], cnt) + slot]
    idx = np.full((B, n), -1, dtype=np.int64)
    idx[row, slot] = pidx
    loc = (pts[pidx] - cells.center[sel][row]) / cells.half[sel][row, None]
    np.clip(loc, -1.0, 1.0, out=loc)
    pos = np.zeros((B, n, 3), dtype=np.float32)
    pos[row, slot, :dim] = loc
    return pos, idx >= 0, idx


def _patch_scale(val, mask):
    m = mask.astype(np.float64)
    c = np.maximum(m.sum(1, keepdims=True), 1.0)
    mu = (val * m).sum(1, keepdims=True) / c
    sd = np.sqrt((((val - mu) ** 2) * m).sum(1, keepdims=True) / c)
    return np.maximum(sd, 1e-3).astype(np.float32)


# ──────────────────────────────────────────────────────────────────────────────
# Training sampler
# ──────────────────────────────────────────────────────────────────────────────
class _PCStream(IterableDataset):
    """Per worker: a rolling pool of loaded items (points + all fields + leaves). Every
    `refresh_every` batches the `refresh_count` oldest items are replaced by new random
    items. Leaves are drawn uniformly over the whole pool (so large items contribute in
    proportion to their leaf count, as at evaluation), and each batch element's field is
    drawn uniformly -- all fields of an item are loaded because the point read dominates
    the cost."""

    def __init__(self, source, stats, n_max, base_div, batch, split, seed, pool_items,
                 refresh_every, refresh_count, max_depth, jitter, min_points, fields):
        super().__init__()
        self.source, self.stats, self.n_max, self.base_div = source, stats, n_max, base_div
        self.B, self.split, self.seed = batch, split, seed
        self.pool_items, self.refresh_every, self.refresh_count = pool_items, refresh_every, refresh_count
        self.max_depth, self.jitter, self.min_points = max_depth, jitter, min_points
        self.fields = list(fields)

    def _entry(self, rng):
        i = int(rng.integers(self.source.n_items(self.split)))
        pts, vals = self.source.load_all(self.split, i, self.fields)
        z = np.empty((len(self.fields), len(pts)), dtype=np.float32)
        for fi, f in enumerate(self.fields):
            mu, sd = _stat(self.stats, f)
            z[fi] = (vals[f].astype(np.float64) - mu) / sd
        off = rng.random(pts.shape[1]) if self.jitter else None
        cells = build_cells(pts, self.n_max, self.base_div, self.max_depth, offset=off)
        keep = np.flatnonzero(cells.count >= self.min_points)
        pos, _, idx = canonical(pts, cells, self.n_max, leaves=keep)
        return dict(pos=pos, idx=idx.astype(np.int32), z=z)

    @staticmethod
    def _stack(pool):
        off = np.cumsum([0] + [e["z"].shape[1] for e in pool])[:-1]
        gidx = np.concatenate([np.where(e["idx"] >= 0, e["idx"] + o, -1) for e, o in zip(pool, off)])
        return dict(pos=np.concatenate([e["pos"] for e in pool]), gidx=gidx.astype(np.int64),
                    z=np.concatenate([e["z"] for e in pool], axis=1))

    def _batch(self, rng, P):
        B = self.B
        rows = rng.integers(0, len(P["pos"]), size=B)
        fsel = rng.integers(0, P["z"].shape[0], size=B)
        g = P["gidx"][rows]
        mask = g >= 0
        val = np.where(mask, P["z"][fsel[:, None], np.maximum(g, 0)], 0.0).astype(np.float32)
        pos = P["pos"][rows]
        scale = _patch_scale(val, mask)
        pos_t, val_t = torch.from_numpy(pos), torch.from_numpy(val)
        return dict(pos=pos_t, val=val_t, mask=torch.from_numpy(mask), qpos=pos_t.clone(),
                    qval=val_t.clone(), kind=torch.full((B,), -1, dtype=torch.long),
                    scale=torch.from_numpy(scale))

    def __iter__(self):
        wi = get_worker_info()
        rng = np.random.default_rng(self.seed + (wi.id if wi else 0) * 7919)
        pool = collections.deque(maxlen=self.pool_items)
        while len(pool) < self.pool_items:
            pool.append(self._entry(rng))
        while True:
            P = self._stack(pool)
            for _ in range(self.refresh_every):
                yield self._batch(rng, P)
            for _ in range(self.refresh_count):
                pool.append(self._entry(rng))


class PointCloudPatchSampler:
    """Drop-in for RealPatchSampler / SyntheticPatchSampler: .sample(B) returns a device
    batch in the patch-tokenizer contract. `stats` is {field: (mean, std)}; None computes
    it from the train split (field_stats, cached)."""

    def __init__(self, source, stats=None, n_max=16, base_div=64, batch=512, split="train",
                 num_workers=6, seed=0, device="cpu", pool_items=8, refresh_every=64,
                 refresh_count=1, max_depth=12, jitter=None, min_points=1, fields=None,
                 prefetch_factor=4):
        _check_split(split)
        self.source, self.split, self.batch = source, split, batch
        self.fields = list(fields or source.fields)
        self.stats = stats if stats is not None else field_stats(source, fields=self.fields)
        self.device = torch.device(device)
        self.n_max, self.base_div = n_max, base_div
        jitter = (split == "train") if jitter is None else bool(jitter)
        ds = _PCStream(source, self.stats, n_max, base_div, batch, split, seed, pool_items,
                       refresh_every, refresh_count, max_depth, jitter, min_points, self.fields)
        self._it = iter(DataLoader(ds, batch_size=None, num_workers=num_workers,
                                   pin_memory=self.device.type == "cuda",
                                   persistent_workers=num_workers > 0,
                                   prefetch_factor=prefetch_factor if num_workers > 0 else None))

    def sample(self, B):
        if B != self.batch:
            raise ValueError(f"PointCloudPatchSampler was built for batch {self.batch}, asked for {B}")
        b = next(self._it)
        return {k: v.to(self.device, non_blocking=True) for k, v in b.items()}


# ──────────────────────────────────────────────────────────────────────────────
# Whole-item reconstruction
# ──────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def reconstruct_item(fn, source, split, i, field, stats, n_max, base_div, chunk=8192,
                     max_depth=12, device=None):
    """Tokenize every leaf of one item and reassemble it.

    fn(pos, val, mask) -> recon_val, all torch tensors on `device` in the batch contract
    (val z-scored); the result is scattered back to the ORIGINAL point order and
    de-normalised as  truth + std * (recon_z - z_in)  in float64 -- equal to
    mean + std * recon_z in exact arithmetic, but it keeps the f32 rounding of the input
    normalisation out of the error, so an identity fn returns recon == truth bit-exactly.

    Returns dict(points, truth, recon, n_tokens, points_per_token, cells, mean, std)."""
    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mu, sd = _stat(stats, field)
    pts, v = source.load(split, i, field)
    N = len(pts)
    z = ((v.astype(np.float64) - mu) / sd).astype(np.float32)
    cells = build_cells(pts, n_max, base_div, max_depth)
    if not np.array_equal(np.bincount(cells.idx, minlength=N), np.ones(N, dtype=np.int64)):
        raise RuntimeError("leaves do not cover every point exactly once")
    pos, mask, idx = canonical(pts, cells, n_max)
    rz = np.empty(N, dtype=np.float32)
    for s in range(0, len(cells), chunk):
        P, M, I = pos[s:s + chunk], mask[s:s + chunk], idx[s:s + chunk]
        V = np.where(M, z[np.maximum(I, 0)], 0.0).astype(np.float32)
        out = fn(torch.from_numpy(P).to(dev), torch.from_numpy(V).to(dev), torch.from_numpy(M).to(dev))
        out = out.detach().float().cpu().numpy() if torch.is_tensor(out) else np.asarray(out, dtype=np.float32)
        rz[I[M]] = out[M]
    recon = (v.astype(np.float64) + sd * (rz.astype(np.float64) - z.astype(np.float64))).astype(np.float32)
    return dict(points=pts, truth=v, recon=recon, n_tokens=len(cells), points_per_token=cells.count,
                cells=cells, mean=mu, std=sd)
