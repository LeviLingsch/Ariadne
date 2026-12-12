"""Cached partition-of-unity (PoU) pairs for the joint tokenizer's point-cloud items (meshes, surfaces, volumes).

Why
---
The context decoder (model/patch_context_decoder.py) blends every point from ALL leaves whose box, expanded by
(1 + overlap), contains it. region_patches.pou_pairs finds them exactly (one L-inf ball query per tree level), but it
is CPU work at run time: 4.1 s of NASA-CRM's 4.7 s per-item geometry, 3-35x the GPU time (speed benchmark, 29 Sep
2026). The pairs depend only on the geometry, the leaves (n_max, tiling phase) and the overlap, so they are computed
once here, with that exact function, and stored as SIDECARS next to the files holding the geometries. Grids need
none: their pairs are fixed per resolution and built once at train start.

Sidecar files
-------------
  <geometry file>.pou_n{n_max}_ov{round(100 overlap):03d}.hdf5     e.g.  cone2d__train__t000_000.h5.pou_n16_ov050.hdf5
A geometry file is a points shard with LOCAL geometries, or a shared geom/<key>.h5. A shard whose items all use a
shared geometry holds no geometry and gets no sidecar (its items resolve to the geom file's sidecar). The suffix is
.hdf5, not .h5, so a `*.h5` glob over a split directory never mistakes a sidecar for a shard.

HDF5, every dataset contiguous and uncompressed (memory-mapped through format._H5Index like the shards):
  p{phase}/count     (sum N_g,) uint8|uint16|uint32  number of NON-OWN candidate leaves of each point; rows follow the
                                                    geometry file's `points` (geometry g = rows geom_pt_ptr[g]:[g+1])
  p{phase}/leaf      (P',) int32   the non-own candidates, geometry-LOCAL leaf ids (as edge_src), ascending per point
  p{phase}/pair_ptr  (G+1,) int64  geometry g's candidates are leaf[pair_ptr[g]:pair_ptr[g+1]]
  attrs: format, dataset, file (path relative to the dataset dir), n_max, overlap, phases (json), dim, n_geoms,
         n_points, pairs_full (json {phase: pairs incl. own}), max_count, build_s, search_s (json per phase),
         created, host, pou_impl_md5, geom_md5, key_* (below)
Stored is only what is not cheap to recompute. NOT stored, recomputed exactly: the point index of a pair (the
per-point counts are the CSR), the point's OWN leaf (from the patch cache's perm / count; it is always a candidate,
so a point's full list is its stored leaves with the own leaf inserted in sorted position), u = (x - c_j) / h_j and
the own flag (numpy or, in float64 on the GPU, fill_pou_on_device). The result is bit-identical to pou_pairs: same
pairs, same (query, leaf) order, same float32 u.

Consistency key (checked the first time a process opens a sidecar; a mismatch = STALE -> PouCacheWarning + live
search, or PouCacheError with strict=True)
  key_file_size   byte size of the geometry file
  key_created     its `created` attr (written by DatasetWriter at every flush, 1 s resolution) + key_task / key_shard
  key_small_md5   md5 of its geom_id, geom_pt_ptr and, for every phase, cache/n{n}_p{ph}/leaf_ptr and offset
  key_content_md5 SAMPLED md5 (content_md5, scheme key_content_scheme) of exactly the arrays the pairs depend on:
                  points and, per phase, perm / count / center / half / depth. Per array: name, dtype, shape and 64
                  evenly spaced 16 KiB windows (the whole array if it is <= 1 MiB), i.e. 1 MiB in 64 preads per
                  array. Catches any in-place rewrite of a whole array or a large part of it (rescaled points,
                  rebuilt / reordered leaves). It can MISS an edit confined to a small region that no window hits
                  (e.g. one geometry of a many-geometry shard): only verify="deep" catches those. It is checked
                  wherever sidecars are read from local disk (the loader, staging's verify-local, build, finalize,
                  status); the staging's listing on Lustre checks only that the key is present (content="attrs").
  n_max, overlap, phases, format, pou_impl_md5 (md5 of pou_pairs' AST without its docstring: an algorithm change
                  invalidates every sidecar)
  geom_md5        FULL md5 of the same arrays: checked only with verify="deep" / rekey. Not the default because it
                  reads every byte of them (~20-30% of a mesh shard: 1.2-2.1 s per 2 GB shard and n_max on Lustre),
                  and the loader checks keys in EVERY DataLoader worker: ~50 GB of reads per worker for the train
                  splits. The sampled key costs ~12 ms per sidecar on local disk (0.1-1 s on Lustre).
A relaunched shard gets a new `created` stamp, so its old sidecars are stale even if it has the same size. A sidecar
built before key_content_md5 existed is reported "legacy key" (not used) until `build_pou_cache.py rekey` adds it,
which it does only after the deep geom_md5 check proves the sidecar still matches its geometry file.

Missing / stale sidecars are LOUD: PouCache warns once per sidecar file (PouCacheWarning, also for a missing one)
and records it in pou.problems; with strict=True (or env JOINT_POU_STRICT=1) it raises PouCacheError instead of
falling back. Training should run strict: the live search is exact but 10-100x slower (NASA-CRM 13 s per item).

Use
---
  ds = JointDataset("cone2d", root=JOINT_LOCAL)
  pou = PouCache(ds, overlap=0.5, strict=True)          # sidecars next to the shards (or sidecar_root=...)
  ip = pou.pairs("train", i, n_max=16, phase=0)         # ItemPairs from the sidecar; missing / stale: PouCacheError
                                                        # (strict) or PouCacheWarning + live search (strict=False)
  print(pou.summary())                                  # per epoch: cached / live counts, unusable sidecars
  # whole item, drop-in for region_patches.leaves_geometry (same dict, same order, same values):
  geo, idx, lc, pts = item_leaves_geometry(ds, "test", i, 16, overlap=0.5, knn=12, pou=pou)
  b = to_device(collate([with_values(geo, idx, z)]), dev)
  # a window of leaves `win` (global ids) with scored leaves `inner` (positions in win):
  pos, mask, idx = lc.canonical(pts, leaves=win)
  geo = leaves_geometry_cached(pos, mask, idx, lc.center[win], lc.half[win], lc.depth[win], lc.count[win], pts, 0.5,
                               12, pairs=ip, leaf_ids=win, q_leaves=inner)
  # u / own on the GPU: pass u_on_device=True (the dict then carries q_x, leaf_c, leaf_h in float64 instead of
  # p_u / p_own), collate + to_device as usual, then fill_pou_on_device(b).
  ptr, need = context_needs_cached(ip, lc)             # = region_patches.context_needs, without the search

Build: scripts/joint/build_pou_cache.py (array jobs: scripts/joint/submit_pou.sh). Staging: scripts/joint/
stage_to_local.sh copies the valid sidecars of the selected point datasets together with the shards (default; --no-pou
skips them, --pou-strict fails on a missing / stale one) and checks every staged sidecar's key against the STAGED
shard. scripts/joint/stage_pou_to_local.sh is now only an alias of it.
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import json
import os
import socket
import textwrap
import time as _time
import warnings
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from ariadne.dataloader.region_patches import _pad3, knn_edges, pou_pairs
from ariadne.joint.format import _H5Index, default_root

POU_FORMAT = "phaedra-joint-pou-v1"
DEFAULT_OVERLAP = 0.5
SIDECAR_EXT = ".hdf5"
POU_COMPLETE = "_POU_COMPLETE.json"
CONTENT_WINDOWS, CONTENT_WIN = 64, 1 << 14
CONTENT_SCHEME = f"md5:pread-win{CONTENT_WINDOWS}x{CONTENT_WIN}:v1"
STRICT_ENV = "JOINT_POU_STRICT"


class PouCacheError(RuntimeError):
    """A sidecar a strict PouCache needs is missing, stale or unreadable."""


class PouCacheWarning(UserWarning):
    """A sidecar is missing, stale or unreadable: its items use the exact but slow live pair search."""


def _hint(dataset, why):
    if why == "missing":
        return (f"Not staged (scripts/joint/stage_to_local.sh copies sidecars unless --no-pou) or never built "
                f"(scripts/joint/submit_pou.sh {dataset}); check: build_pou_cache.py status --datasets {dataset}.")
    if why.startswith("legacy key") or why.startswith("content-hash scheme"):
        return f"Run: python scripts/joint/build_pou_cache.py rekey --dataset {dataset}."
    return f"Rebuild: bash scripts/joint/submit_pou.sh {dataset} (unchanged sidecars are skipped)."


# ──────────────────────────────────────────────────────────────────────────────
# Names and keys
# ──────────────────────────────────────────────────────────────────────────────
def ov_tag(overlap):
    return f"ov{int(round(float(overlap) * 100)):03d}"


def sidecar_name(file_name, n_max, overlap=DEFAULT_OVERLAP):
    return f"{Path(file_name).name}.pou_n{int(n_max)}_{ov_tag(overlap)}{SIDECAR_EXT}"


def sidecar_path(geom_file, n_max, overlap=DEFAULT_OVERLAP, dataset_dir=None, sidecar_dataset_dir=None):
    """Sidecar of `geom_file`: next to it, or at the same relative path under sidecar_dataset_dir."""
    p = Path(geom_file)
    if sidecar_dataset_dir is None:
        return p.with_name(sidecar_name(p.name, n_max, overlap))
    rel = Path(os.path.relpath(p, dataset_dir))
    return Path(sidecar_dataset_dir) / rel.parent / sidecar_name(p.name, n_max, overlap)


def _impl_md5(fn):
    """md5 of a function's AST without its docstring (robust to comments / docstring / line shifts)."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    f = tree.body[0]
    if f.body and isinstance(f.body[0], ast.Expr) and isinstance(getattr(f.body[0], "value", None), ast.Constant) \
            and isinstance(f.body[0].value.value, str):
        f.body = f.body[1:]
    return hashlib.md5(ast.dump(f).encode()).hexdigest()


POU_IMPL_MD5 = _impl_md5(pou_pairs)


def _attr(h, k, default=None):
    v = h.attrs.get(k, default)
    return v.decode() if isinstance(v, bytes) else v


def small_md5(h, n_max, phases):
    """md5 over the geometry file's small (eagerly loaded) index arrays for n_max and `phases`."""
    md = hashlib.md5()
    names = ["geom_id", "geom_pt_ptr"] + [f"cache/n{int(n_max)}_p{int(ph)}/{a}" for ph in phases
                                          for a in ("leaf_ptr", "offset")]
    for name in names:
        a = np.ascontiguousarray(np.asarray(h[name]))
        md.update(name.encode())
        md.update(str(a.dtype).encode() + str(a.shape).encode())
        md.update(a.tobytes())
    return md.hexdigest()


def _content_names(n_max, phases):
    """Every array the pairs depend on, in hashing order: points, then per phase perm / count / center / half /
    depth."""
    return ["points"] + [f"cache/n{int(n_max)}_p{int(ph)}/{a}" for ph in phases
                         for a in ("perm", "count", "center", "half", "depth")]


def geom_md5(h, n_max, phases, block=1 << 26):
    """Deep content hash of everything the pairs depend on: points and, per phase, perm/count/center/half/depth."""
    md = hashlib.md5()
    for name in _content_names(n_max, phases):
        a = h[name]
        md.update(name.encode())
        md.update(str(np.dtype(a.dtype)).encode() + str(tuple(a.shape)).encode())
        flat = np.asarray(a).reshape(-1).view(np.uint8)
        for i in range(0, len(flat), block):
            md.update(np.ascontiguousarray(flat[i:i + block]).tobytes())
    return md.hexdigest()


def _pread(fd, n, off):
    out, got = bytearray(), 0
    while got < n:
        b = os.pread(fd, n - got, off + got)
        if not b:
            raise EOFError(f"short read at {off + got}")
        out += b
        got += len(b)
    return bytes(out)


def content_md5(h, n_max, phases, n_win=CONTENT_WINDOWS, win=CONTENT_WIN):
    """SAMPLED content hash of the arrays geom_md5 covers (part of the default key, scheme CONTENT_SCHEME). Per array:
    name, dtype, shape, then all bytes if <= n_win * win, else n_win evenly spaced windows of `win` bytes (first and
    last included), read with pread at the dataset's file offset: 1 MiB in 64 reads per array, whatever the file size.
    (Sampling the first / last row of every geometry as well was tried and dropped: thousands of random reads, 3-9 s
    per 2 GB shard on Lustre, more than the full hash.)"""
    md = hashlib.md5()
    fd = None
    try:
        for name in _content_names(n_max, phases):
            if name in h.small or name not in h.specs:
                a = np.ascontiguousarray(h[name])
                md.update(name.encode())
                md.update(str(a.dtype).encode() + str(tuple(a.shape)).encode())
                md.update(a.tobytes())
                continue
            off, dt, shp = h.specs[name]
            nb = int(np.prod(shp, dtype=np.int64)) * np.dtype(dt).itemsize
            md.update(name.encode())
            md.update(str(np.dtype(dt)).encode() + str(tuple(shp)).encode())
            if fd is None:
                fd = os.open(h.path, os.O_RDONLY)
            if nb <= n_win * win:
                md.update(_pread(fd, nb, off))
            else:
                for st in np.linspace(0, nb - win, n_win).round().astype(np.int64):
                    md.update(_pread(fd, win, off + int(st)))
    finally:
        if fd is not None:
            os.close(fd)
    return md.hexdigest()


def file_key(h, path, n_max, phases, content=True):
    """The consistency key of geometry file `path` (h: its _H5Index). content=False: only the cheap stat / attr /
    small-array part (no page reads of the big arrays)."""
    st = os.stat(path)
    key = dict(key_file_size=int(st.st_size), key_created=str(_attr(h, "created", "")),
               key_task=int(_attr(h, "task", -1)), key_shard=int(_attr(h, "shard", -1)),
               key_small_md5=small_md5(h, n_max, phases))
    if content:
        key.update(key_content_scheme=CONTENT_SCHEME, key_content_md5=content_md5(h, n_max, phases))
    return key


def geom_phases(h, n_max):
    """Phases cached for n_max in a geometry file (sorted)."""
    pre = f"cache/n{int(n_max)}_p"
    return sorted(int(k[len(pre):]) for k in h.gattrs if k.startswith(pre) and "/" not in k[len(pre):])


def geom_n_max(h):
    return sorted({int(k.split("/")[1].split("_")[0][1:]) for k in h.gattrs if k.startswith("cache/n")})


def n_geoms(h):
    return int(len(h["geom_id"])) if "geom_id" in h else 0


# ──────────────────────────────────────────────────────────────────────────────
# Pairs of one item
# ──────────────────────────────────────────────────────────────────────────────
@dataclass
class ItemPairs:
    """All PoU pairs of one item (whole geometry), in geometry point order.
    Point k's candidates are leaf[ptr[k]:ptr[k+1]] (geometry-local leaf ids, ascending, own leaf included)."""
    ptr: np.ndarray            # (N+1,) int64
    leaf: np.ndarray           # (P,) int64
    own: np.ndarray            # (N,) int64
    n_leaves: int
    source: str = "cache"      # "cache" | "live"

    @property
    def n_points(self):
        return int(len(self.own))

    @property
    def n_pairs(self):
        return int(len(self.leaf))

    def count(self):
        return np.diff(self.ptr)

    def pt(self):
        return np.repeat(np.arange(self.n_points, dtype=np.int64), self.count())

    def is_own(self):
        return self.leaf == self.own[self.pt()]


def own_leaf(lc, n_points=None):
    """(N,) own leaf of every point from a LeafCache (perm / count)."""
    N = lc.n_points if n_points is None else int(n_points)
    own = np.full(N, -1, dtype=np.int64)
    own[np.asarray(lc.perm, np.int64)] = np.repeat(np.arange(lc.n_leaves, dtype=np.int64),
                                                   np.asarray(lc.count, np.int64))
    return own


def _insert_own(count_nonown, leaf_nonown, own):
    """Stored (non-own) CSR + own leaf -> full (ptr, leaf) with the own leaf at its sorted position."""
    cnt = np.asarray(count_nonown, np.int64)
    lf = np.asarray(leaf_nonown, np.int64)
    N = len(cnt)
    pt = np.repeat(np.arange(N, dtype=np.int64), cnt)
    pos = np.bincount(pt[lf < own[pt]], minlength=N)          # stored leaves smaller than the own leaf
    ptr = np.zeros(N + 1, np.int64)
    np.cumsum(cnt + 1, out=ptr[1:])
    out = np.empty(int(ptr[-1]), np.int64)
    slot = ptr[:-1] + pos
    out[slot] = own
    rest = np.ones(len(out), bool)
    rest[slot] = False
    out[rest] = lf                                            # remaining slots in order = stored order
    return ptr, out


def live_item_pairs(points, lc, overlap=DEFAULT_OVERLAP, workers=1):
    """ItemPairs by the live search (region_patches.pou_pairs, own = the cache's leaf of each point)."""
    P = np.asarray(points, np.float64)
    own = own_leaf(lc, len(P))
    qi, lj, _, _ = pou_pairs(P, lc.center, lc.half, lc.depth, overlap, own=own, workers=workers)
    ptr = np.zeros(len(P) + 1, np.int64)
    np.cumsum(np.bincount(qi, minlength=len(P)), out=ptr[1:])
    return ItemPairs(ptr=ptr, leaf=lj.astype(np.int64), own=own, n_leaves=lc.n_leaves, source="live")


def geometry_pairs_nonown(points, center, half, depth, perm, count, overlap, workers=1):
    """The stored form for ONE geometry: (count_nonown (N,) int64, leaf_nonown (P',) int32, pairs_full, search_s)."""
    P = np.asarray(points, np.float64)
    N = len(P)
    L = len(count)
    own = np.full(N, -1, np.int64)
    own[np.asarray(perm, np.int64)] = np.repeat(np.arange(L, dtype=np.int64), np.asarray(count, np.int64))
    if (own < 0).any():
        raise ValueError("patch cache does not cover every point")
    t0 = _time.perf_counter()
    qi, lj, _, is_own = pou_pairs(P, np.asarray(center, np.float64), np.asarray(half, np.float64),
                                  np.asarray(depth), overlap, own=own, workers=workers)
    dt = _time.perf_counter() - t0
    if not np.array_equal(np.bincount(qi[is_own], minlength=N), np.ones(N, np.int64)):
        raise RuntimeError("pou_pairs did not return exactly one own pair per point")
    keep = ~is_own
    return np.bincount(qi[keep], minlength=N), lj[keep].astype(np.int32), int(len(qi)), dt


# ──────────────────────────────────────────────────────────────────────────────
# Building sidecars
# ──────────────────────────────────────────────────────────────────────────────
_WORKER_FILES = {}


def _worker_init():
    os.environ.setdefault("OMP_NUM_THREADS", "1")


def _geom_task(args):
    path, n_max, phase, g, overlap = args
    h = _WORKER_FILES.get(path)
    if h is None:
        h = _WORKER_FILES[path] = _H5Index(path)
    grp = f"cache/n{int(n_max)}_p{int(phase)}"
    pp, lp = h["geom_pt_ptr"], h[grp + "/leaf_ptr"]
    p0, p1, a, b = int(pp[g]), int(pp[g + 1]), int(lp[g]), int(lp[g + 1])
    cnt, lf, full, dt = geometry_pairs_nonown(h["points"][p0:p1], h[grp + "/center"][a:b], h[grp + "/half"][a:b],
                                              h[grp + "/depth"][a:b], h[grp + "/perm"][p0:p1],
                                              h[grp + "/count"][a:b], overlap)
    mx = int(cnt.max(initial=0))
    return phase, g, cnt.astype(np.uint32 if mx >= 65535 else np.uint16), lf, full, dt


def _count_dtype(mx):
    return np.uint8 if mx < 255 else (np.uint16 if mx < 65535 else np.uint32)


def sidecar_status(path, n_max, overlap=DEFAULT_OVERLAP, sidecar=None, deep=False, h=None, content="full"):
    """-> (ok: bool, reason: str) for the sidecar of geometry file `path` (sidecar path default: next to it).
    content: "full" (default) checks key_content_md5, "attrs" only that it is present with the current scheme (no
    reads of the big arrays: for listing sidecars on Lustre), "skip" ignores it."""
    sc = Path(sidecar) if sidecar is not None else sidecar_path(path, n_max, overlap)
    if not sc.exists():
        return False, "missing"
    try:
        s = _H5Index(sc)
    except Exception as ex:                      # noqa: BLE001  (truncated / foreign file)
        return False, f"unreadable ({ex})"
    return _check_sidecar(s, path, n_max, overlap, deep=deep, h=h, content=content)


def _check_sidecar(s, path, n_max, overlap, deep=False, h=None, content="full"):
    try:
        return _check_sidecar_(s, path, n_max, overlap, deep, h, content)
    except Exception as ex:                      # noqa: BLE001  (missing attrs, foreign file, ...)
        return False, f"invalid sidecar ({type(ex).__name__}: {ex})"


def _key_mismatch(a, key):
    for k, v in key.items():
        sv = a.get(k)
        sv = sv.decode() if isinstance(sv, bytes) else sv
        if sv is None or (int(sv) if isinstance(v, int) else str(sv)) != v:
            return f"stale: {k} {sv!r} != {v!r} (geometry file changed since the sidecar was built)"
    return None


def _check_sidecar_(s, path, n_max, overlap, deep=False, h=None, content="full"):
    """Cheap checks first; the sampled content hash only when they pass; the full hash only with deep.
    content "full" | "attrs" (key present, hash not recomputed) | "skip" (rekey: proves consistency with the full
    hash instead)."""
    if content not in ("full", "attrs", "skip"):
        raise ValueError(f"content={content!r}")
    a = s.attrs
    if a.get("format") != POU_FORMAT:
        return False, f"format {a.get('format')!r}"
    if int(a.get("n_max", -1)) != int(n_max) or abs(float(a.get("overlap", -1)) - float(overlap)) > 1e-12:
        return False, "n_max / overlap mismatch"
    if a.get("pou_impl_md5") != POU_IMPL_MD5:
        return False, "pou_pairs implementation changed since the sidecar was built"
    h = h if h is not None else _H5Index(path)
    phases = json.loads(a["phases"])
    if phases != geom_phases(h, n_max):
        return False, f"phases {phases} != cached {geom_phases(h, n_max)}"
    bad = _key_mismatch(a, file_key(h, path, n_max, phases, content=False))
    if bad:
        return False, bad
    if content != "skip":
        if a.get("key_content_md5") is None:
            return False, "legacy key (sidecar built before key_content_md5 existed; rekey it)"
        if a.get("key_content_scheme") != CONTENT_SCHEME:
            return False, f"content-hash scheme changed ({a.get('key_content_scheme')!r} != {CONTENT_SCHEME!r})"
        if content == "full" and a.get("key_content_md5") != content_md5(h, n_max, phases):
            return False, "stale: key_content_md5 differs (geometry arrays changed in place since the build)"
    if deep and a.get("geom_md5") != geom_md5(h, n_max, phases):
        return False, "stale: geometry content hash differs"
    return True, "ok"


def rekey_sidecar(path, n_max, overlap=DEFAULT_OVERLAP, sidecar=None, h=None):
    """Add key_content_md5 to a sidecar built before it existed (or under another CONTENT_SCHEME), but only after
    proving the sidecar matches its geometry file NOW: every other key field AND the full geom_md5 must match.
    -> (status, reason), status 'current' (already valid, untouched) | 'rekeyed' | 'stale' (untouched: rebuild it)."""
    sc = Path(sidecar) if sidecar is not None else sidecar_path(path, n_max, overlap)
    h = h if h is not None else _H5Index(path)
    if not sc.exists():
        return "stale", "missing"
    ok, why = sidecar_status(path, n_max, overlap, sidecar=sc, h=h)
    if ok:
        return "current", why
    try:
        s = _H5Index(sc)
    except Exception as ex:                      # noqa: BLE001
        return "stale", f"unreadable ({ex})"
    ok, why = _check_sidecar(s, path, n_max, overlap, h=h, content="skip")
    if not ok:
        return "stale", why
    phases = json.loads(s.attrs["phases"])
    if s.attrs.get("geom_md5") != geom_md5(h, n_max, phases):
        return "stale", "stale: geometry content hash differs"
    cm = content_md5(h, n_max, phases)
    with h5py.File(sc, "r+") as f:
        f.attrs.update(dict(key_content_scheme=CONTENT_SCHEME, key_content_md5=cm,
                            rekeyed=_time.strftime("%Y-%m-%dT%H:%M:%S")))
    ok, why = sidecar_status(path, n_max, overlap, sidecar=sc, h=h)
    return ("rekeyed" if ok else "stale"), why


def build_sidecar(path, n_max, overlap=DEFAULT_OVERLAP, pool=None, dataset_dir=None, sidecar_dataset_dir=None,
                  force=False, log=None):
    """Build the sidecar of one geometry file for one n_max (all cached phases). Returns a stats dict
    (skipped=True if a valid sidecar exists and not force). `pool`: a multiprocessing pool (fork) or None."""
    path = str(path)
    h = _H5Index(path)
    G = n_geoms(h)
    sc = sidecar_path(path, n_max, overlap, dataset_dir, sidecar_dataset_dir)
    rel = os.path.relpath(path, dataset_dir) if dataset_dir else Path(path).name
    if G == 0:
        return dict(file=rel, n_max=int(n_max), skipped=True, reason="no local geometry", sidecar=None)
    if not force and sc.exists():
        ok, why = sidecar_status(path, n_max, overlap, sidecar=sc, h=h)
        if not ok and (why.startswith("legacy key") or why.startswith("content-hash scheme")):
            st, why2 = rekey_sidecar(path, n_max, overlap, sidecar=sc, h=h)
            ok, why = (True, "rekeyed") if st == "rekeyed" else (False, why2)
        if ok:
            s = _H5Index(sc)
            return dict(file=rel, n_max=int(n_max), skipped=True, reason="valid" if why == "ok" else why,
                        sidecar=str(sc),
                        bytes=sc.stat().st_size, n_points=int(s.attrs["n_points"]), n_geoms=G,
                        build_s=float(s.attrs["build_s"]), search_s=json.loads(s.attrs["search_s"]),
                        pairs_full=json.loads(s.attrs["pairs_full"]))
        if log:
            log(f"[pou] {rel} n{n_max}: rebuilding ({why})")
    phases = geom_phases(h, n_max)
    if not phases:
        raise KeyError(f"{path}: no patch cache for n_max {n_max}")
    t0 = _time.time()
    key = file_key(h, path, n_max, phases)
    pp = np.asarray(h["geom_pt_ptr"], np.int64)
    N = int(pp[-1])
    jobs = [(path, int(n_max), ph, g, float(overlap)) for ph in phases for g in range(G)]
    it = pool.imap(_geom_task, jobs, chunksize=1) if pool is not None else map(_geom_task, jobs)
    res = {ph: [None] * G for ph in phases}
    search = {ph: 0.0 for ph in phases}
    full = {ph: 0 for ph in phases}
    per_geom_s = np.zeros(G)
    for ph, g, cnt, lf, nfull, dt in it:
        res[ph][g] = (cnt, lf)
        search[ph] += dt
        full[ph] += nfull
        per_geom_s[g] += dt
    gmd5 = geom_md5(h, n_max, phases)             # before any output exists: a vanished file leaves no temp file
    sc.parent.mkdir(parents=True, exist_ok=True)
    tmp = sc.with_name(f".{sc.name}.tmp{os.getpid()}")
    try:
        _write_sidecar(tmp, res, search, full, phases, h, rel, n_max, overlap, G, N, per_geom_s, gmd5, key, t0)
        # the geometry file must not have changed while we read it
        if file_key(_H5Index(path), path, n_max, phases) != key:
            raise RuntimeError(f"{path} changed while its PoU sidecar was being built")
        os.replace(tmp, sc)
    finally:
        if tmp.exists():
            tmp.unlink()
    return dict(file=rel, n_max=int(n_max), skipped=False, sidecar=str(sc), bytes=sc.stat().st_size, n_points=N,
                n_geoms=G, build_s=float(_time.time() - t0), search_s={str(k): v for k, v in search.items()},
                pairs_full={str(k): v for k, v in full.items()}, geom_search_s_mean=float(per_geom_s.mean()))


def _write_sidecar(tmp, res, search, full, phases, h, rel, n_max, overlap, G, N, per_geom_s, gmd5, key, t0):
    mx_all = 0
    with h5py.File(tmp, "w") as f:
        for ph in phases:
            cnts = [r[0] for r in res[ph]]
            lfs = [r[1] for r in res[ph]]
            mx = int(max((int(c.max(initial=0)) for c in cnts), default=0))
            mx_all = max(mx_all, mx)
            count = np.concatenate(cnts).astype(_count_dtype(mx)) if cnts else np.zeros(0, np.uint8)
            if len(count) != N:
                raise RuntimeError("point count mismatch while assembling the sidecar")
            ptr = np.zeros(G + 1, np.int64)
            np.cumsum([len(x) for x in lfs], out=ptr[1:])
            grp = f.create_group(f"p{ph}")
            grp.create_dataset("count", data=count)
            grp.create_dataset("leaf", data=np.concatenate(lfs).astype(np.int32) if lfs else np.zeros(0, np.int32))
            grp.create_dataset("pair_ptr", data=ptr)
            grp.attrs.update(dict(phase=int(ph), pairs_full=int(full[ph]), max_count=mx, search_s=float(search[ph])))
        f.attrs.update(dict(format=POU_FORMAT, dataset=str(_attr(h, "dataset", "")), file=str(rel), n_max=int(n_max),
                            overlap=float(overlap), phases=json.dumps(phases), dim=int(h["points"].shape[1]),
                            n_geoms=G, n_points=N, pairs_full=json.dumps({str(k): v for k, v in full.items()}),
                            max_count=int(mx_all), search_s=json.dumps({str(k): v for k, v in search.items()}),
                            geom_search_s_mean=float(per_geom_s.mean()), geom_search_s_max=float(per_geom_s.max()),
                            pou_impl_md5=POU_IMPL_MD5, geom_md5=gmd5,
                            created=_time.strftime("%Y-%m-%dT%H:%M:%S"), host=socket.gethostname(),
                            build_s=float(_time.time() - t0), **key))


def make_pool(procs):
    if int(procs) <= 1:
        return None
    import multiprocessing as mp
    return mp.get_context("fork").Pool(int(procs), initializer=_worker_init)


# ──────────────────────────────────────────────────────────────────────────────
# Dataset-level listing (manifest-driven, like format.stage_files)
# ──────────────────────────────────────────────────────────────────────────────
def geometry_files(dataset, root=None, splits=None, allow_incomplete=False):
    """[(relpath, n_points, n_geoms, n_max list, n_phases)] of every file of `dataset` that holds geometries:
    the shards of `splits` (default all) with local geometries and every shared geom/<key>.h5. From the manifest,
    or (allow_incomplete) from the part manifests of a dataset that is not finalized yet."""
    root = Path(root) if root else default_root()
    ddir = root / dataset
    if (ddir / "_COMPLETE").exists():
        m = json.loads((ddir / "manifest.json").read_text())
        if m.get("kind") != "points":
            return []
        rels = [s["path"] for sp, r in m["splits"].items() if splits is None or sp in splits for s in r["shards"]]
        rels += sorted(set(m.get("shared_geoms", {}).values()))
    elif allow_incomplete:
        rels, shared = [], set()
        for p in sorted((ddir / "parts").glob("part_t*.json")):
            r = json.loads(p.read_text())
            if r.get("kind") != "points":
                return []
            rels += [s["path"] for s in r["shards"] if splits is None or s["split"] in splits]
            shared |= set(r.get("shared_geoms", {}).values())
        rels += sorted(shared)
    else:
        raise FileNotFoundError(f"{ddir}: not finalized (_COMPLETE missing); pass allow_incomplete")
    out = []
    for rel in rels:
        with h5py.File(ddir / rel, "r") as f:
            G = int(f["geom_id"].shape[0]) if "geom_id" in f else 0
            if G == 0:
                continue
            N = int(f["points"].shape[0])
            ks = sorted(f["cache"].keys()) if "cache" in f else []
        nm = sorted({int(k.split("_")[0][1:]) for k in ks})
        nph = max((sum(1 for k in ks if k.startswith(f"n{n}_")) for n in nm), default=0)
        out.append((rel, N, G, nm, nph))
    return out


def assign_tasks(files, n_tasks):
    """Deterministic longest-first assignment of files to tasks by cost n_points x n_phases x len(n_max)."""
    load = [0.0] * int(n_tasks)
    out = [[] for _ in range(int(n_tasks))]
    for f in sorted(files, key=lambda x: (-x[1] * max(x[4], 1) * max(len(x[3]), 1), x[0])):
        t = int(np.argmin(load))
        out[t].append(f)
        load[t] += f[1] * max(f[4], 1) * max(len(f[3]), 1)
    return out


def dataset_status(dataset, root=None, overlap=DEFAULT_OVERLAP, n_max=None, splits=None, deep=False,
                   sidecar_root=None, allow_incomplete=False, content="full"):
    """Per (file, n_max): ok / reason / sidecar bytes. -> (rows, summary). content: see sidecar_status."""
    root = Path(root) if root else default_root()
    ddir = root / dataset
    sdir = (Path(sidecar_root) / dataset) if sidecar_root else None
    rows = []
    for rel, N, G, nm, nph in geometry_files(dataset, root, splits, allow_incomplete):
        h = _H5Index(ddir / rel)
        for n in (nm if n_max is None else [x for x in nm if x in n_max]):
            sc = sidecar_path(ddir / rel, n, overlap, ddir, sdir)
            ok, why = sidecar_status(ddir / rel, n, overlap, sidecar=sc, deep=deep, h=h, content=content)
            rows.append(dict(file=rel, n_max=n, ok=ok, reason=why, n_points=N, n_geoms=G, n_phases=nph,
                             bytes=sc.stat().st_size if sc.exists() else 0,
                             sidecar=os.path.relpath(sc, sdir or ddir)))
    summ = dict(n=len(rows), ok=sum(r["ok"] for r in rows), bytes=sum(r["bytes"] for r in rows if r["ok"]))
    return rows, summ


# ──────────────────────────────────────────────────────────────────────────────
# Loading
# ──────────────────────────────────────────────────────────────────────────────
class PouCache:
    """Cached PoU pairs of a JointDataset's point items. Every sidecar is checked against its geometry file (the
    consistency key) the first time a process opens it. A missing, stale or unreadable sidecar is never silent:
      strict=False (default): get() gives None and pairs() the exact live search, with ONE PouCacheWarning per
                              sidecar file (missing ones included) and an entry in self.problems;
      strict=True           : get() / pairs() raise PouCacheError. Use this in training (a silent fallback costs
                              10-100x per item). strict=None reads env JOINT_POU_STRICT (1/true/yes/on).
    self.stats counts cached / live items and self.summary() is a one-line report for the training log (both are
    per process: DataLoader workers keep their own)."""

    def __init__(self, ds, overlap=DEFAULT_OVERLAP, sidecar_root=None, verify="key", warn=True, strict=None):
        if verify not in ("key", "deep"):
            raise ValueError("verify must be 'key' or 'deep'")
        self.ds, self.overlap, self.verify, self.warn = ds, float(overlap), verify, warn
        self.strict = (os.environ.get(STRICT_ENV, "").strip().lower() in ("1", "true", "yes", "on")) \
            if strict is None else bool(strict)
        self.sdir = (Path(sidecar_root) / ds.name) if sidecar_root else None
        self._sc = {}               # (geometry file rel, n_max) -> (_H5Index | None, reason, sidecar path)
        self.stats = {"cache": 0, "live": 0}
        self.problems = {}          # sidecar path -> reason, every unusable sidecar met by this process

    def __getstate__(self):         # DataLoader workers re-verify in their own process (memmaps are per process)
        s = dict(self.__dict__)
        s["_sc"] = {}
        return s

    def _lookup(self, g, n_max):
        rel = os.path.relpath(g.path, self.ds.dir)
        k = (rel, int(n_max))
        if k not in self._sc:
            sc = sidecar_path(g.path, n_max, self.overlap, self.ds.dir, self.sdir)
            if not sc.exists():
                s, why = None, "missing"
            else:
                try:
                    s = _H5Index(sc)
                    ok, why = _check_sidecar(s, g.path, n_max, self.overlap, deep=self.verify == "deep", h=g)
                except Exception as ex:          # noqa: BLE001
                    s, ok, why = None, False, f"unreadable ({ex})"
                s = s if ok else None
            self._sc[k] = (s, why, str(sc))
            if s is None:
                self.problems[str(sc)] = why
                if self.warn and not self.strict:
                    warnings.warn(f"PoU sidecar {sc} not used ({why}): its items fall back to the exact but slow "
                                  f"live pair search. {_hint(self.ds.name, why)}", PouCacheWarning, stacklevel=4)
        return self._sc[k]

    def _sidecar(self, g, n_max):
        s, why, sc = self._lookup(g, n_max)
        if s is None and self.strict:
            raise PouCacheError(f"PoU sidecar {sc} not usable ({why}) and the PouCache is strict. "
                                f"{_hint(self.ds.name, why)}")
        return s, why

    def status(self, split, i, n_max):
        """'ok' or why item i's sidecar is not used (never raises, not even when strict)."""
        g, _, _ = self.ds._geom_file(split, i)
        return self._lookup(g, n_max)[1]

    def summary(self):
        s = f"PoU pairs [{self.ds.name}]: {self.stats['cache']} items cached, {self.stats['live']} live"
        if self.problems:
            k, v = next(iter(self.problems.items()))
            s += f"; {len(self.problems)} sidecars NOT used, e.g. {os.path.basename(k)} ({v})"
        return s

    def get(self, split, i, n_max, phase=0, lc=None):
        """ItemPairs of item i from its sidecar, or None if missing / stale (PouCacheError if strict)."""
        g, r, _ = self.ds._geom_file(split, i)
        s, _ = self._sidecar(g, n_max)
        grp = f"p{int(phase)}"
        if s is not None and f"{grp}/count" not in s:
            if self.strict:
                raise PouCacheError(f"PoU sidecar of {g.path} n{n_max} has no phase {phase}")
            s = None
        if s is None:
            return None
        lc = lc if lc is not None else self.ds.cache(split, i, n_max, phase)
        own = own_leaf(lc)
        pp = g["geom_pt_ptr"]
        p0, p1 = int(pp[r]), int(pp[r + 1])
        pr = s[f"{grp}/pair_ptr"]
        a, b = int(pr[r]), int(pr[r + 1])
        cnt = np.asarray(s[f"{grp}/count"][p0:p1], np.int64)
        if int(cnt.sum()) != b - a or len(cnt) != lc.n_points:
            raise RuntimeError(f"PoU sidecar of {g.path} inconsistent for geometry row {r}")
        ptr, leaf = _insert_own(cnt, s[f"{grp}/leaf"][a:b], own)
        return ItemPairs(ptr=ptr, leaf=leaf, own=own, n_leaves=lc.n_leaves, source="cache")

    def pairs(self, split, i, n_max, phase=0, lc=None, points=None, workers=1):
        """ItemPairs from the sidecar, else (strict=False) from the live search; strict: PouCacheError."""
        lc = lc if lc is not None else self.ds.cache(split, i, n_max, phase)
        ip = self.get(split, i, n_max, phase, lc=lc)
        if ip is None:
            pts = points if points is not None else self.ds.geometry(split, i).points
            ip = live_item_pairs(pts, lc, self.overlap, workers=workers)
        self.stats[ip.source] += 1
        return ip


# ──────────────────────────────────────────────────────────────────────────────
# Batch construction (region_patches contract)
# ──────────────────────────────────────────────────────────────────────────────
def query_pairs(ip, q_gidx, leaf_map=None):
    """Pairs of the queries points[q_gidx] -> (p_pt (P,) query index, p_leaf (P,), p_gidx (P,) point row), sorted by
    (p_pt, p_leaf) exactly as region_patches.pou_pairs returns them. leaf_map (n_leaves,) int64: item leaf ->
    window leaf id, -1 = not in the window (those pairs are dropped: = the live search over the window's leaves)."""
    q = np.asarray(q_gidx, np.int64)
    lens = np.diff(ip.ptr)[q]
    tot = int(lens.sum())
    flat = np.repeat(ip.ptr[:-1][q] - np.cumsum(lens) + lens, lens) + np.arange(tot, dtype=np.int64)
    p_pt = np.repeat(np.arange(len(q), dtype=np.int64), lens)
    p_leaf = ip.leaf[flat]
    if leaf_map is not None:
        m = np.asarray(leaf_map, np.int64)[p_leaf]
        keep = m >= 0
        p_pt, p_leaf = p_pt[keep], m[keep]
        order = np.lexsort((p_leaf, p_pt))
        p_pt, p_leaf = p_pt[order], p_leaf[order]
    return p_pt, p_leaf, q[p_pt]


def pair_u(points, centers, halves, p_gidx, p_leaf):
    """u = (x - c_j) / h_j in float64 -> float32 padded to 3 (bit-identical to pou_pairs' u)."""
    q = np.asarray(points, np.float64)[p_gidx]
    c = np.asarray(centers, np.float64)
    h = np.asarray(halves, np.float64)
    return _pad3((q - c[p_leaf]) / h[p_leaf][:, None]).astype(np.float32)


def leaves_geometry_cached(pos, mask, idx, centers, halves, levels, counts, points, overlap, knn, pairs=None,
                           leaf_ids=None, q_leaves=None, edges=None, u_on_device=False, workers=1):
    """region_patches.leaves_geometry with the PoU pairs taken from `pairs` (ItemPairs of the WHOLE item) instead of
    the live search; pairs=None -> the live search (identical to leaves_geometry). leaf_ids (L,) = the item leaf id
    of each row of centers (a window); None = the whole item in cache leaf order. edges = (src, dst, rel, logr) or
    None (knn_edges). u_on_device: leave p_u / p_own out and add q_x (Q,d) / leaf_c (L,d) / leaf_h (L,) float64 for
    fill_pou_on_device after collate + to_device."""
    L = len(centers)
    qsel = np.arange(L) if q_leaves is None else np.asarray(q_leaves, dtype=np.int64)
    rows, cols = np.nonzero(mask[qsel])
    q_leaf, q_slot = qsel[rows], cols.astype(np.int64)
    q_gidx = idx[q_leaf, q_slot]
    src, dst, rel, logr = edges if edges is not None else knn_edges(centers, halves, knn)
    out = dict(leaf_pos=np.asarray(pos, np.float32), leaf_mask=np.asarray(mask, bool),
               leaf_logh=np.log(np.asarray(halves, np.float64)).astype(np.float32),
               leaf_logn=np.log(np.maximum(np.asarray(counts, np.float64), 1.0)).astype(np.float32),
               e_src=src, e_dst=dst, e_rel=rel, e_logr=logr)
    if pairs is None:
        p_pt, p_leaf, p_u, p_own = pou_pairs(np.asarray(points)[q_gidx], centers, halves, levels, overlap,
                                             own=q_leaf, workers=workers)
        out.update(p_pt=p_pt, p_leaf=p_leaf, p_u=p_u, p_own=p_own)
    else:
        leaf_map = None
        if leaf_ids is not None:
            leaf_map = np.full(pairs.n_leaves, -1, np.int64)
            leaf_map[np.asarray(leaf_ids, np.int64)] = np.arange(L)
        elif L != pairs.n_leaves:
            raise ValueError("pairs cover a different leaf set: pass leaf_ids for a window")
        p_pt, p_leaf, p_gidx = query_pairs(pairs, q_gidx, leaf_map)
        out.update(p_pt=p_pt, p_leaf=p_leaf)
        if u_on_device:
            pts = np.asarray(points)
            out.update(q_x=pts[q_gidx].astype(np.float64), leaf_c=np.asarray(centers, np.float64),
                       leaf_h=np.asarray(halves, np.float64))
        else:
            out.update(p_u=pair_u(points, centers, halves, p_gidx, p_leaf), p_own=p_leaf == q_leaf[p_pt])
    out.update(q_leaf=q_leaf, q_slot=q_slot, q_gidx=q_gidx, n_q=len(q_leaf))
    return out


def fill_pou_on_device(b, drop=True):
    """Batch (torch, after collate / to_device) with q_x, leaf_c, leaf_h -> adds p_u (P,3) f32 and p_own (P,) bool,
    computed in float64 on the batch's device (bit-identical to the CPU path)."""
    import torch
    q = b["q_x"].to(torch.float64)
    c = b["leaf_c"].to(torch.float64)
    h = b["leaf_h"].to(torch.float64)
    u = (q[b["p_pt"]] - c[b["p_leaf"]]) / h[b["p_leaf"]][:, None]
    if u.shape[1] < 3:
        u = torch.cat([u, u.new_zeros(u.shape[0], 3 - u.shape[1])], dim=1)
    b["p_u"] = u.to(torch.float32)
    b["p_own"] = b["p_leaf"] == b["q_leaf"][b["p_pt"]]
    if drop:
        for k in ("q_x", "leaf_c", "leaf_h"):
            b.pop(k, None)
    return b


def item_leaves_geometry(ds, split, i, n_max, phase=0, overlap=DEFAULT_OVERLAP, knn=None, pou=None,
                         u_on_device=False, workers=1):
    """Whole-item geometry for the context decoder from a JointDataset: (geo, idx, lc, points f64). Leaves / edges
    from the patch cache, PoU pairs from `pou` (PouCache; missing / stale -> live) or the live search (pou=None).
    geo is region_patches.leaves_geometry's dict (plus nothing else), ready for with_values / collate."""
    pts = np.asarray(ds.geometry(split, i).points, np.float64)
    lc = ds.cache(split, i, n_max, phase)
    pos, mask, idx = lc.canonical(pts)
    kn = lc.knn if knn is None else int(knn)
    edges = lc.edges() if kn == lc.knn else None
    ip = pou.pairs(split, i, n_max, phase, lc=lc, points=pts, workers=workers) if pou is not None else None
    geo = leaves_geometry_cached(pos, mask, idx, lc.center, lc.half, lc.depth, lc.count, pts, overlap, kn,
                                 pairs=ip, edges=edges, u_on_device=u_on_device, workers=workers)
    return geo, idx, lc, pts


def context_needs_cached(ip, lc):
    """region_patches.context_needs(points, own, center, half, depth, overlap, lc.knn) from cached pairs and the
    cache's kNN edges: CSR (ptr (L+1,), need) of the leaves each leaf's scored points need in a window."""
    L = lc.n_leaves
    a = np.concatenate([lc.dst(), ip.own[ip.pt()]])
    b = np.concatenate([np.asarray(lc.edge_src, np.int64), ip.leaf])
    key = np.unique(a * L + b)
    a, b = key // L, key % L
    return np.searchsorted(a, np.arange(L + 1)), b


# ──────────────────────────────────────────────────────────────────────────────
# Staging helpers (scripts/joint/stage_pou_to_local.sh)
# ──────────────────────────────────────────────────────────────────────────────
def stage_sidecars(dataset, splits, root=None, overlap=DEFAULT_OVERLAP, n_max=None):
    """[(relpath under <root>/<dataset>, bytes)] of the VALID sidecars needed with format.stage_files(dataset,
    splits): those of the splits' shards and of every shared geometry, plus _POU_COMPLETE.json if present. Missing /
    stale ones are not listed; -> (files, rows of the missing / stale ones). The caller must report those loudly.
    The key is checked without recomputing the sampled content hash (content="attrs": no reads of the big arrays on
    Lustre); verify_local_sidecars checks it on the staged copies."""
    root = Path(root) if root else default_root()
    rows, _ = dataset_status(dataset, root, overlap, n_max=n_max, splits=splits, content="attrs")
    files = [(r["sidecar"], r["bytes"]) for r in rows if r["ok"]]
    comp = root / dataset / POU_COMPLETE
    if comp.exists():
        files.append((POU_COMPLETE, comp.stat().st_size))
    return files, [r for r in rows if not r["ok"]]


def verify_local_sidecars(dataset, splits, dest, root=None, overlap=DEFAULT_OVERLAP, n_max=None, files=None):
    """Every file of stage_sidecars() (or of `files`, [(relpath, bytes)], e.g. the list the staging copied) exists
    under dest/<dataset> with the same size, and every sidecar has a valid key (content hash included) against the
    STAGED geometry file. -> total bytes. Raises RuntimeError listing the bad ones."""
    if files is None:
        files, _ = stage_sidecars(dataset, splits, root, overlap, n_max)
    ddir = Path(dest) / dataset
    bad = []
    geoms = {}
    for rel, nb in files:
        p = ddir / rel
        if not p.exists() or p.stat().st_size != int(nb):
            bad.append((rel, "missing or size differs"))
            continue
        if not str(rel).endswith(SIDECAR_EXT):
            continue
        try:
            s = _H5Index(p)
            geom = ddir / str(s.attrs["file"])
            h = geoms.get(geom) or geoms.setdefault(geom, _H5Index(geom))
            ok, why = _check_sidecar(s, geom, int(s.attrs["n_max"]), overlap, h=h)
        except Exception as ex:                  # noqa: BLE001
            ok, why = False, f"unreadable ({ex})"
        if not ok:
            bad.append((rel, why))
    if bad:
        raise RuntimeError(f"{dataset}: {len(bad)} staged PoU sidecars bad, e.g. {bad[:3]}")
    return int(sum(int(b) for _, b in files))


def rekey_dataset(dataset, root=None, overlap=DEFAULT_OVERLAP, n_max=None, files=None, log=None):
    """rekey_sidecar() over every sidecar of a finalized dataset (or of the geometry files `files`, relpaths).
    -> rows [dict(file, n_max, status, reason, s)]."""
    root = Path(root) if root else default_root()
    ddir = root / dataset
    out = []
    for rel, N, G, nm, nph in geometry_files(dataset, root):
        if files is not None and rel not in files:
            continue
        h = _H5Index(ddir / rel)
        for n in (nm if n_max is None else [x for x in nm if x in n_max]):
            t0 = _time.time()
            st, why = rekey_sidecar(ddir / rel, n, overlap, h=h)
            out.append(dict(file=rel, n_max=int(n), status=st, reason=why, s=round(_time.time() - t0, 2)))
            if log:
                log(f"[pou rekey] {dataset} {rel} n{n}: {st} ({why}) {out[-1]['s']} s")
    return out


__all__ = ["POU_FORMAT", "DEFAULT_OVERLAP", "ItemPairs", "PouCache", "build_sidecar", "sidecar_path", "sidecar_name",
           "sidecar_status", "dataset_status", "geometry_files", "assign_tasks", "make_pool", "live_item_pairs",
           "own_leaf", "query_pairs", "pair_u", "leaves_geometry_cached", "fill_pou_on_device", "item_leaves_geometry",
           "context_needs_cached", "stage_sidecars", "verify_local_sidecars", "geometry_pairs_nonown",
           "PouCacheError", "PouCacheWarning", "content_md5", "geom_md5", "file_key", "rekey_sidecar", "rekey_dataset",
           "CONTENT_SCHEME", "STRICT_ENV"]
