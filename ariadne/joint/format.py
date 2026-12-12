"""Preprocessed-data format of the joint any-geometry tokenizer ("phaedra-joint-v1").

Everything lives under JOINT_ROOT (default $SCRATCH/ariadne/joint_cache), one directory per dataset:

  <root>/<dataset>/manifest.json            written by finalize() once every array task is done
  <root>/<dataset>/_COMPLETE                completion marker (json: bytes per split), written last
  <root>/<dataset>/parts/part_tNNN.json     per array task: shards written, members, stat accumulators
  <root>/<dataset>/parts/part_tNNN_reservoir.npz   uniform value sample per field (robust statistics)
  <root>/<dataset>/geom/<key>.h5            SHARED geometries (fixed meshes), one file each
  <root>/<dataset>/<split>/<dataset>__<split>__tNNN_SSS.h5   shards (split in train/val/test/calib)

Shards are HDF5 files of ~shard_gb (default 2 GiB) whose datasets are all CONTIGUOUS and uncompressed, so
the reader memory-maps them (np.memmap at ds.id.get_offset()) and never goes through the HDF5 chunk layer.

GRID shard (kind = "grid"), n items, F fields, grid g = (X, Y[, Z]) in the source's axis order:
  data         (n, F, *g)  f16|f32  C order, data[i, f] = field f of item i on the source grid
  data_offset  (n, F) f64           only for encoding f16_affine: x = data * data_scale + data_offset
  data_scale   (n, F) f64
  valid        (n, F) u1            0 = field constant / undefined in this item (drop from loss and metrics)
  member (n,) i64, time (n,) i32 (source indices; -1 = steady), tag (n,) S64
  static       (S, Fs, *g) + static_offset / static_scale / static_valid (S, Fs), static_member (S,)
  static_row   (n,) i32             row of `static` holding item i's static fields (-1 = none)

POINTS shard (kind = "points"): items reference a geometry (point set + patch caches) by global id `geom`.
  values       (sum N_i, F) f16|f32 rows val_ptr[i]:val_ptr[i+1] = item i, in its geometry's point order
  val_offset / val_scale (n, F) f64 (f16_affine only), valid (n, F) u1, member, time, tag, geom (n,) i64,
  val_ptr (n+1,) i64
  LOCAL geometries (those not shared) live in the shard of the items that use them:
  geom_id (G,) i64, geom_pt_ptr (G+1,) i64, points (sum N_g, d) f32, geom_lo (G, d) f64 (bbox min),
  geom_extent (G,) f64 (longest bbox side, as build_cells), geom_n_phases (G,) i16, geom_key (G,) S64
  cache/n{n_max}_p{phase}/   one group per leaf size and tiling phase (attrs n_max, phase, base_div,
                             max_depth, knn, tie_rtol):
      perm (sum N_g,) i32   leaf_ptr (G+1,) i64   count / center / half / depth (sum L_g, ...)
      edge_ptr (sum L_g + 1,) i64 GLOBAL offsets into edge_src (i32, geometry-LOCAL leaf ids)
      offset (G, d) f64 (NaN = deterministic tiling)
  A shared geometry file geom/<key>.h5 has exactly the same geometry layout with G = 1.

Encodings: "f32" (val/test/calib by default) and "f16_affine" (train by default): per (item, field) the value
is stored as float16((x - mean_i) / std_i) with mean_i, std_i in float64 -- the rounding error is <= 2^-11
|x - mean_i|, i.e. relative to the item's own fluctuation, and no unit ever overflows float16.
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import socket
import time as _time
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from ariadne.joint.patch_cache import CACHE_ARRAYS, TIE_RTOL, LeafCache, base_div_for, bbox, build_patch_cache

FORMAT = "phaedra-joint-v1"
SPLITS = ("train", "val", "test", "calib")
ENCODINGS = ("f32", "f16_affine")
DEFAULT_ENCODING = {"train": "f16_affine", "val": "f32", "test": "f32", "calib": "f32"}
QUANTILES = (1e-4, 1e-3, 1e-2, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999, 0.9999)
F16_MAX = 65504.0
TAG_LEN = 64
SHARED_BIT = 1 << 62


def default_root():
    r = os.environ.get("JOINT_ROOT")
    if r:
        return Path(r)
    return Path(os.environ.get("SCRATCH") or (Path.home() / "scratch")) / "ariadne" / "joint_cache"


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def write_json_atomic(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=1, default=_json_default))
    os.replace(tmp, path)


def md5_file(path, nbytes=None, block=1 << 22):
    h = hashlib.md5()
    left = nbytes
    with open(path, "rb") as f:
        while left is None or left > 0:
            b = f.read(block if left is None else min(block, left))
            if not b:
                break
            h.update(b)
            if left is not None:
                left -= len(b)
    return h.hexdigest()


def source_fingerprint(path, header_bytes=1 << 20, files=None):
    """Identity of a source: for a file its size, mtime and the md5 of its first `header_bytes`; for a
    directory (or an explicit `files` list) the file count, md5 of the sorted names, and the header md5 of the
    first and last file. Reads at most 2 * header_bytes."""
    p = Path(path)
    if files is None and p.is_file():
        st = p.stat()
        return {"path": str(p), "kind": "file", "size": st.st_size, "mtime": st.st_mtime,
                "header_bytes": header_bytes, "header_md5": md5_file(p, header_bytes)}
    if files is None:
        files = sorted(os.listdir(p)) if p.is_dir() else []
    names = sorted(str(f) for f in files)
    full = [(Path(f) if os.path.isabs(f) else p / f) for f in names]
    rec = {"path": str(p), "kind": "files", "n_files": len(names),
           "names_md5": hashlib.md5("\n".join(names).encode()).hexdigest(), "header_bytes": header_bytes}
    if full:
        rec["first"] = {"name": names[0], "size": full[0].stat().st_size,
                        "header_md5": md5_file(full[0], header_bytes)}
        rec["last"] = {"name": names[-1], "size": full[-1].stat().st_size,
                       "header_md5": md5_file(full[-1], header_bytes)}
    return rec


def shared_gid(key):
    return SHARED_BIT | int.from_bytes(hashlib.sha1(str(key).encode()).digest()[:6], "little")


def points_md5(points):
    return hashlib.md5(np.ascontiguousarray(points, dtype=np.float32).tobytes()).hexdigest()


def _safe_key(key):
    s = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in str(key))
    if not s or len(s) > 120:
        s = hashlib.sha1(str(key).encode()).hexdigest()
    return s


# ──────────────────────────────────────────────────────────────────────────────
# Encoding
# ──────────────────────────────────────────────────────────────────────────────
def encode_fields(xf, encoding):
    """xf (F, M) float -> (stored (F, M), offset (F,) | None, scale (F,) | None)."""
    xf = np.asarray(xf, dtype=np.float64)
    if encoding == "f32":
        return xf.astype(np.float32), None, None
    if encoding != "f16_affine":
        raise ValueError(f"unknown encoding {encoding!r}")
    off = xf.mean(1)
    sc = xf.std(1)
    sc = np.where(np.isfinite(sc) & (sc > 0), sc, 1.0)
    z = (xf - off[:, None]) / sc[:, None]
    if z.size and float(np.abs(z).max()) >= F16_MAX:          # impossible for M < 4e9, kept as a guard
        raise ValueError("f16_affine overflow")
    return z.astype(np.float16), off, sc


def decode_fields(stored, offset=None, scale=None, field_axis=0):
    """Inverse of encode_fields for any layout; `field_axis` is the field axis of `stored`."""
    if offset is None:
        return np.asarray(stored, dtype=np.float32)
    x = np.asarray(stored, dtype=np.float64)
    shp = [1] * x.ndim
    shp[field_axis] = -1
    return (x * np.asarray(scale, np.float64).reshape(shp) + np.asarray(offset, np.float64).reshape(shp)).astype(np.float32)


# ──────────────────────────────────────────────────────────────────────────────
# Statistics accumulators
# ──────────────────────────────────────────────────────────────────────────────
class FieldStats:
    """Exact count / mean / M2 (Chan merge) / min / max over every valid value, plus a uniform
    without-replacement sample of up to R values (the R smallest of iid uniform keys) for robust
    statistics and quantiles. Mergeable across array tasks."""

    def __init__(self, R=1 << 18):
        self.R = int(R)
        self.n, self.mean, self.m2 = 0, 0.0, 0.0
        self.min, self.max = np.inf, -np.inf
        self.n_items, self.n_invalid = 0, 0
        self.keys = np.zeros(0, np.float64)
        self.vals = np.zeros(0, np.float64)
        self._thr = 1.0                          # keys >= _thr can never enter (valid upper bound)
        self._pk, self._pv, self._pn = [], [], 0

    def _compact(self):
        if not self._pk:
            return
        k = np.concatenate([self.keys] + self._pk)
        v = np.concatenate([self.vals] + self._pv)
        self._pk, self._pv, self._pn = [], [], 0
        if len(k) > self.R:
            keep = np.argpartition(k, self.R - 1)[:self.R]
            k, v = k[keep], v[keep]
            self._thr = float(k.max())
        self.keys, self.vals = k, v

    def add(self, x, rng):
        x = np.asarray(x, dtype=np.float64).ravel()
        self.n_items += 1
        if x.size == 0:
            return
        nb, mb = x.size, float(x.mean())
        m2b = float(((x - mb) ** 2).sum())
        n = self.n + nb
        d = mb - self.mean
        self.mean += d * nb / n
        self.m2 += m2b + d * d * self.n * nb / n
        self.n = n
        self.min, self.max = min(self.min, float(x.min())), max(self.max, float(x.max()))
        k = rng.random(x.size)
        if self._thr < 1.0:
            sel = k < self._thr
            k, x = k[sel], x[sel]
        if k.size:
            self._pk.append(k)
            self._pv.append(x.copy())
            self._pn += k.size
            if len(self.keys) + self._pn > self.R + max(self.R // 4, 1024):
                self._compact()

    def state(self):
        self._compact()
        return dict(n=self.n, mean=self.mean, m2=self.m2, min=self.min, max=self.max, n_items=self.n_items,
                    n_invalid=self.n_invalid, R=self.R)

    @classmethod
    def merge(cls, states, reservoirs, R=None):
        """states: list of state() dicts; reservoirs: list of (keys, vals)."""
        out = cls(R or max([s.get("R", 1 << 18) for s in states] + [1]))
        for s in states:
            if s["n"] == 0:
                out.n_items += s["n_items"]
                out.n_invalid += s["n_invalid"]
                continue
            n = out.n + s["n"]
            d = s["mean"] - out.mean
            out.mean += d * s["n"] / n
            out.m2 += s["m2"] + d * d * out.n * s["n"] / n
            out.n = n
            out.min, out.max = min(out.min, s["min"]), max(out.max, s["max"])
            out.n_items += s["n_items"]
            out.n_invalid += s["n_invalid"]
        if reservoirs:
            k = np.concatenate([r[0] for r in reservoirs])
            v = np.concatenate([r[1] for r in reservoirs])
            if len(k) > out.R:
                keep = np.argpartition(k, out.R - 1)[:out.R]
                k, v = k[keep], v[keep]
            out.keys, out.vals = k, v
        return out

    def summary(self):
        self._compact()
        if self.n == 0:
            return {"n": 0, "n_items": self.n_items, "n_invalid_items": self.n_invalid}
        std = float(np.sqrt(max(self.m2 / self.n, 0.0)))
        rec = {"n": int(self.n), "n_items": int(self.n_items), "n_invalid_items": int(self.n_invalid),
               "mean": float(self.mean), "std": std, "min": float(self.min), "max": float(self.max),
               "reservoir_n": int(len(self.vals))}
        v = self.vals
        if len(v):
            q = np.quantile(v, QUANTILES)
            rec["quantiles"] = {f"{p:g}": float(x) for p, x in zip(QUANTILES, q)}
            med = float(np.median(v))
            rec["median"] = med
            rec["mad_std"] = float(1.4826 * np.median(np.abs(v - med)))
            rec["iqr_std"] = float((rec["quantiles"]["0.75"] - rec["quantiles"]["0.25"]) / 1.349)
            lo, hi = rec["quantiles"]["0.001"], rec["quantiles"]["0.999"]
            c = np.clip(v, lo, hi)
            rec["clipped"] = {"lo": float(lo), "hi": float(hi), "mean": float(c.mean()), "std": float(c.std())}
            if self.min > 0:
                lv = np.log10(v)
                rec["log10"] = {"mean": float(lv.mean()), "std": float(lv.std())}
        return rec


def choose_norm(summary, option, reference=None, std_eps=0.0):
    """(center, scale) for one field. option: standard | robust | clipped | reference."""
    if option == "reference":
        if reference is None:
            raise ValueError("norm 'reference' needs reference values")
        c, s = float(reference[0]), float(reference[1])
    elif summary.get("n", 0) == 0:
        c, s = 0.0, 1.0
    elif option == "standard":
        c, s = summary["mean"], summary["std"]
    elif option == "clipped":
        c, s = summary["clipped"]["mean"], summary["clipped"]["std"]
    elif option == "robust":
        c = summary["median"]
        s = next((x for x in (summary["iqr_std"], summary["mad_std"], summary["clipped"]["std"], summary["std"])
                  if x > 0), 1.0)
    else:
        raise ValueError(f"unknown norm option {option!r}")
    s = float(s) + float(std_eps)
    return [float(c), s if s > 0 else 1.0]


# ──────────────────────────────────────────────────────────────────────────────
# Writer
# ──────────────────────────────────────────────────────────────────────────────
@dataclass
class Geometry:
    gid: int
    points: np.ndarray            # (N, d) float32
    lo: np.ndarray                # (d,) float64
    extent: float
    caches: dict                  # (n_max, phase) -> LeafCache
    n_phases: int
    key: str = ""

    @property
    def n_points(self):
        return int(len(self.points))

    @property
    def nbytes(self):
        return int(self.points.nbytes + sum(c.nbytes for c in self.caches.values()))


def _write_geometries(f, geoms, n_max_list, n_phases, attrs):
    """Write the geometry layout (module docstring) for `geoms` (list of Geometry) into h5 file/group f."""
    G = len(geoms)
    dim = geoms[0].points.shape[1] if G else int(attrs.get("dim", 3))
    npts = np.array([g.n_points for g in geoms], np.int64)
    f.create_dataset("geom_id", data=np.array([g.gid for g in geoms], np.int64))
    f.create_dataset("geom_pt_ptr", data=np.concatenate([[0], np.cumsum(npts)]).astype(np.int64))
    f.create_dataset("points", data=(np.concatenate([g.points for g in geoms]) if G
                                     else np.zeros((0, dim), np.float32)).astype(np.float32))
    f.create_dataset("geom_lo", data=np.array([g.lo for g in geoms], np.float64).reshape(G, dim))
    f.create_dataset("geom_extent", data=np.array([g.extent for g in geoms], np.float64))
    f.create_dataset("geom_n_phases", data=np.array([g.n_phases for g in geoms], np.int16))
    f.create_dataset("geom_key", data=np.array([str(g.key)[:TAG_LEN].encode() for g in geoms], dtype=f"S{TAG_LEN}"))
    for ph in range(n_phases):
        for n in n_max_list:
            cs = [g.caches[(int(n), ph)] for g in geoms]
            grp = f.create_group(f"cache/n{int(n)}_p{ph}")
            L = np.array([c.n_leaves for c in cs], np.int64)
            E = np.array([c.n_edges for c in cs], np.int64)
            eoff = np.concatenate([[0], np.cumsum(E)])
            grp.create_dataset("perm", data=np.concatenate([c.perm for c in cs]).astype(np.int32) if G
                               else np.zeros(0, np.int32))
            grp.create_dataset("leaf_ptr", data=np.concatenate([[0], np.cumsum(L)]).astype(np.int64))
            for a, dt in (("count", np.int16), ("half", np.float64), ("depth", np.int8)):
                grp.create_dataset(a, data=np.concatenate([getattr(c, a) for c in cs]).astype(dt) if G
                                   else np.zeros(0, dt))
            grp.create_dataset("center", data=np.concatenate([c.center for c in cs]).astype(np.float64) if G
                               else np.zeros((0, dim), np.float64))
            ep = [c.edge_ptr[:-1] + o for c, o in zip(cs, eoff[:-1])] + [np.array([eoff[-1]], np.int64)]
            grp.create_dataset("edge_ptr", data=np.concatenate(ep).astype(np.int64))
            grp.create_dataset("edge_src", data=np.concatenate([c.edge_src for c in cs]).astype(np.int32) if G
                               else np.zeros(0, np.int32))
            grp.create_dataset("offset", data=np.array([c.offset for c in cs], np.float64).reshape(G, dim))
            c0 = cs[0] if cs else None
            grp.attrs.update(dict(n_max=int(n), phase=ph,
                                  base_div=float(c0.base_div if c0 else base_div_for(attrs["base_div"], n)),
                                  max_depth=int(c0.max_depth if c0 else attrs["max_depth"]),
                                  knn=int(c0.knn if c0 else attrs["knn"]), tie_rtol=TIE_RTOL))


class _Buffer:
    def __init__(self):
        self.items = []
        self.static = []              # grid: (member, enc, off, sc, valid)
        self.static_rows = {}         # member -> row
        self.geoms = collections.OrderedDict()   # points: gid -> Geometry (local ones used in this shard)
        self.bytes = 0


class DatasetWriter:
    """Writes the shards of ONE array task (`task` of `n_tasks`) of one dataset, for any number of splits.

    kind="grid":   add_grid_item(split, data (F, *grid), member, time, static=(Fs, *grid) | None, ...)
    kind="points": gid = add_geometry(points (N, d), key=None | "<stable name>")
                   add_point_item(split, gid, values (N, F) or {field: (N,)}, member, time, ...)
    close() flushes every open shard and writes parts/part_tNNN.json (+ reservoir). Shards are written to
    a temporary name and renamed, so a killed task leaves no half-written shard under a final name; re-running
    a task overwrites its own shards and part file (units are assigned deterministically)."""

    def __init__(self, dataset, kind, fields, dim, root=None, task=0, n_tasks=1, static_fields=(), grid_shape=None,
                 encoding=None, n_max=(16, 32, 64), base_div=32.0, max_depth=12, knn=12, n_phases_local=1,
                 n_phases_shared=8, shard_gb=2.0, stats_split="train", reservoir=1 << 18, seed=0,
                 source=None, extra=None, lru_geoms=8):
        if kind not in ("grid", "points"):
            raise ValueError("kind must be 'grid' or 'points'")
        self.dataset, self.kind, self.fields, self.dim = str(dataset), kind, [str(f) for f in fields], int(dim)
        self.static_fields = [str(f) for f in static_fields]
        if kind == "points" and self.static_fields:
            raise ValueError("static fields are only supported for grids (store them per item for points)")
        self.grid_shape = None if grid_shape is None else [int(g) for g in grid_shape]
        if kind == "grid" and (self.grid_shape is None or len(self.grid_shape) != self.dim):
            raise ValueError("grid kind needs grid_shape with dim entries")
        self.root = Path(root) if root else default_root()
        self.dir = self.root / self.dataset
        self.task, self.n_tasks = int(task), int(n_tasks)
        self.encoding = dict(DEFAULT_ENCODING)
        self.encoding.update(encoding or {})
        self.n_max = [int(n) for n in n_max]
        # base_div: one number or {n_max: base_div}
        self.base_div = ({int(k): float(v) for k, v in base_div.items()} if isinstance(base_div, dict)
                         else float(base_div))
        for n in self.n_max:
            base_div_for(self.base_div, n)
        self.max_depth, self.knn = int(max_depth), int(knn)
        self.n_phases_local, self.n_phases_shared = int(n_phases_local), int(n_phases_shared)
        self.shard_bytes = int(float(shard_gb) * (1 << 30))
        self.stats_split = stats_split
        self.rng = np.random.default_rng([int(seed), self.task, 7])
        self.stats = {f: FieldStats(reservoir) for f in self.fields + self.static_fields}
        self.source, self.extra = source, dict(extra or {})
        self._buf = {}
        self._shard_no = collections.Counter()
        self._shards = []
        self._members = collections.defaultdict(set)
        self._times = collections.defaultdict(set)
        self._n_items = collections.Counter()
        self._geoms = collections.OrderedDict()   # local gid -> Geometry (LRU)
        self._lru = int(lru_geoms)
        self._shared = {}                         # gid -> (relpath, n_points)
        self._counter = 0
        self._t0 = _time.time()
        self._closed = False
        self.dir.mkdir(parents=True, exist_ok=True)

    # ── common ────────────────────────────────────────────────────────────────
    def _check_split(self, split):
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}")
        if split not in self._buf:
            self._buf[split] = _Buffer()
        return self._buf[split]

    def _valid(self, xf, valid):
        const = ~(xf.max(1) > xf.min(1)) if xf.shape[1] else np.ones(len(xf), bool)
        v = ~const
        if valid is not None:
            v &= np.asarray(valid, dtype=bool)
        return v

    def _stats(self, split, fields, xf, valid):
        if split != self.stats_split:
            return
        for k, f in enumerate(fields):
            st = self.stats[f]
            if valid[k]:
                st.add(xf[k], self.rng)
            else:
                st.n_items += 1
                st.n_invalid += 1

    def _finite(self, xf, what):
        if not np.isfinite(xf).all():
            raise ValueError(f"{self.dataset}: non-finite values in {what}")

    def _note(self, split, member, time):
        self._members[split].add(int(member))
        self._times[split].add(int(time))
        self._n_items[split] += 1

    # ── grids ─────────────────────────────────────────────────────────────────
    def add_grid_item(self, split, data, member, time=-1, static=None, valid=None, static_valid=None, tag=""):
        if self.kind != "grid":
            raise RuntimeError("add_grid_item on a points writer")
        b = self._check_split(split)
        x = np.asarray(data)
        F = len(self.fields)
        if x.shape != (F, *self.grid_shape):
            raise ValueError(f"grid item shape {x.shape} != {(F, *self.grid_shape)}")
        xf = x.reshape(F, -1).astype(np.float64)
        self._finite(xf, f"{split} member {member} time {time}")
        v = self._valid(xf, valid)
        enc, off, sc = encode_fields(xf, self.encoding[split])
        self._stats(split, self.fields, xf, v)
        srow = -1
        if self.static_fields:
            if static is None:
                raise ValueError("dataset has static fields: pass static=(Fs, *grid) with every item")
            if int(member) not in b.static_rows:
                s = np.asarray(static)
                Fs = len(self.static_fields)
                if s.shape != (Fs, *self.grid_shape):
                    raise ValueError(f"static shape {s.shape} != {(Fs, *self.grid_shape)}")
                sf = s.reshape(Fs, -1).astype(np.float64)
                self._finite(sf, f"static of member {member}")
                sv = self._valid(sf, static_valid)
                senc, soff, ssc = encode_fields(sf, self.encoding[split])
                if split == self.stats_split and int(member) not in self._members[split]:
                    self._stats(split, self.static_fields, sf, sv)
                b.static_rows[int(member)] = len(b.static)
                b.static.append((int(member), senc.reshape(s.shape), soff, ssc, sv))
                b.bytes += senc.nbytes
            srow = b.static_rows[int(member)]
        b.items.append(dict(data=enc.reshape(x.shape), off=off, sc=sc, valid=v, member=int(member), time=int(time),
                            tag=str(tag), static_row=srow))
        b.bytes += enc.nbytes
        self._note(split, member, time)
        if b.bytes >= self.shard_bytes:
            self._flush(split)

    # ── points ────────────────────────────────────────────────────────────────
    def _build_geometry(self, pts, gid, n_phases, key):
        lo, ext = bbox(pts)
        caches = build_patch_cache(pts, self.n_max, self.base_div, self.max_depth, self.knn, n_phases=n_phases,
                                   key=key)
        return Geometry(gid=gid, points=pts, lo=lo, extent=ext, caches=caches, n_phases=n_phases, key=str(key))

    def add_geometry(self, points, key=None):
        """Register a point set and build its patch caches -> global geometry id.
        key=None: LOCAL geometry, stored in the shard(s) of the items that reference it (varying meshes).
        key="<name>": SHARED geometry, stored once in <dataset>/geom/<name>.h5 with n_phases_shared tiling
        phases (fixed meshes). Idempotent across tasks: an existing file is reused after checking that its
        points are identical (md5 of the float32 coordinates)."""
        if self.kind != "points":
            raise RuntimeError("add_geometry on a grid writer")
        pts = np.ascontiguousarray(points, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] != self.dim:
            raise ValueError(f"points must be (N, {self.dim}), got {pts.shape}")
        self._finite(pts, "points")
        if key is None:
            gid = (self.task << 40) | self._counter
            self._counter += 1
            g = self._build_geometry(pts, gid, self.n_phases_local, key=f"{self.dataset}|{gid}")
            self._geoms[gid] = g
            while len(self._geoms) > self._lru:
                self._geoms.popitem(last=False)
            return gid
        gid = shared_gid(key)
        if gid in self._shared:
            return gid
        rel = f"geom/{_safe_key(key)}.h5"
        path = self.dir / rel
        md5 = points_md5(pts)
        if path.exists():
            with h5py.File(path, "r") as f:
                if f.attrs.get("points_md5") != md5 or int(f["geom_id"][0]) != gid:
                    raise ValueError(f"shared geometry {rel} exists with different points (key {key!r})")
        else:
            g = self._build_geometry(pts, gid, self.n_phases_shared, key=str(key))
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f".{path.name}.tmp{os.getpid()}_{self.task}")
            with h5py.File(tmp, "w") as f:
                f.attrs.update(self._file_attrs("geom", 0, 0))
                f.attrs["points_md5"] = md5
                f.attrs["shared_key"] = str(key)
                _write_geometries(f, [g], self.n_max, self.n_phases_shared, self._geom_attrs())
            os.replace(tmp, path)
        self._shared[gid] = (rel, int(len(pts)))
        return gid

    def _geom_n(self, gid):
        if gid in self._geoms:
            return self._geoms[gid].n_points
        if gid in self._shared:
            return self._shared[gid][1]
        raise KeyError(f"geometry {gid} unknown or evicted from the writer's LRU (add items right after their "
                       "geometry)")

    def add_point_item(self, split, geom, values, member, time=-1, valid=None, tag=""):
        if self.kind != "points":
            raise RuntimeError("add_point_item on a grid writer")
        b = self._check_split(split)
        gid = int(geom)
        N = self._geom_n(gid)
        if isinstance(values, dict):
            xf = np.stack([np.asarray(values[f], dtype=np.float64).ravel() for f in self.fields])
        else:
            v = np.asarray(values, dtype=np.float64)
            if v.ndim != 2 or v.shape != (N, len(self.fields)):
                raise ValueError(f"values must be (N={N}, F={len(self.fields)}), got {v.shape}")
            xf = v.T
        if xf.shape != (len(self.fields), N):
            raise ValueError(f"values have {xf.shape[1]} points, geometry has {N}")
        self._finite(xf, f"{split} member {member} time {time}")
        v = self._valid(xf, valid)
        enc, off, sc = encode_fields(xf, self.encoding[split])
        self._stats(split, self.fields, xf, v)
        if gid in self._geoms and gid not in b.geoms:
            b.geoms[gid] = self._geoms[gid]
            b.bytes += self._geoms[gid].nbytes
        b.items.append(dict(values=np.ascontiguousarray(enc.T), off=off, sc=sc, valid=v, member=int(member),
                            time=int(time), tag=str(tag), geom=gid))
        b.bytes += enc.nbytes
        self._note(split, member, time)
        if b.bytes >= self.shard_bytes:
            self._flush(split)

    # ── flushing ──────────────────────────────────────────────────────────────
    def _geom_attrs(self):
        return dict(base_div=self.base_div, max_depth=self.max_depth, knn=self.knn, dim=self.dim)

    def _file_attrs(self, split, shard, n):
        a = dict(format=FORMAT, kind=self.kind if split != "geom" else "geom", dataset=self.dataset, split=split,
                 fields=json.dumps(self.fields), static_fields=json.dumps(self.static_fields), dim=self.dim,
                 encoding=self.encoding.get(split, "f32"), task=self.task, shard=int(shard), n_items=int(n),
                 n_max=json.dumps(self.n_max), base_div=json.dumps(self.base_div), max_depth=self.max_depth, knn=self.knn,
                 created=_time.strftime("%Y-%m-%dT%H:%M:%S"))
        if self.grid_shape is not None:
            a["grid_shape"] = json.dumps(self.grid_shape)
            a["layout"] = "data[item, field, " + ", ".join("xyz"[:self.dim]) + "] C order (source axis order)"
        return a

    def _flush(self, split):
        b = self._buf.get(split)
        if b is None or not b.items:
            return
        s = self._shard_no[split]
        self._shard_no[split] += 1
        rel = f"{split}/{self.dataset}__{split}__t{self.task:03d}_{s:03d}.h5"
        path = self.dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
        n = len(b.items)
        it = b.items
        enc = self.encoding[split]
        with h5py.File(tmp, "w") as f:
            f.attrs.update(self._file_attrs(split, s, n))
            f.create_dataset("member", data=np.array([d["member"] for d in it], np.int64))
            f.create_dataset("time", data=np.array([d["time"] for d in it], np.int32))
            f.create_dataset("tag", data=np.array([d["tag"][:TAG_LEN].encode() for d in it], dtype=f"S{TAG_LEN}"))
            f.create_dataset("valid", data=np.array([d["valid"] for d in it], np.uint8).reshape(n, -1))
            if self.kind == "grid":
                f.create_dataset("data", data=np.stack([d["data"] for d in it]))
                if enc == "f16_affine":
                    f.create_dataset("data_offset", data=np.array([d["off"] for d in it], np.float64))
                    f.create_dataset("data_scale", data=np.array([d["sc"] for d in it], np.float64))
                f.create_dataset("static_row", data=np.array([d["static_row"] for d in it], np.int32))
                if self.static_fields:
                    S = len(b.static)
                    f.create_dataset("static", data=np.stack([r[1] for r in b.static]))
                    f.create_dataset("static_member", data=np.array([r[0] for r in b.static], np.int64))
                    f.create_dataset("static_valid", data=np.array([r[4] for r in b.static], np.uint8).reshape(S, -1))
                    if enc == "f16_affine":
                        f.create_dataset("static_offset", data=np.array([r[2] for r in b.static], np.float64))
                        f.create_dataset("static_scale", data=np.array([r[3] for r in b.static], np.float64))
            else:
                F = len(self.fields)
                nv = np.array([len(d["values"]) for d in it], np.int64)
                f.create_dataset("val_ptr", data=np.concatenate([[0], np.cumsum(nv)]).astype(np.int64))
                f.create_dataset("values", data=np.concatenate([d["values"] for d in it]).reshape(-1, F))
                f.create_dataset("geom", data=np.array([d["geom"] for d in it], np.int64))
                if enc == "f16_affine":
                    f.create_dataset("val_offset", data=np.array([d["off"] for d in it], np.float64))
                    f.create_dataset("val_scale", data=np.array([d["sc"] for d in it], np.float64))
                _write_geometries(f, list(b.geoms.values()), self.n_max, self.n_phases_local, self._geom_attrs())
        os.replace(tmp, path)
        self._shards.append(dict(split=split, path=rel, n_items=n, bytes=path.stat().st_size,
                                 n_geoms=len(b.geoms)))
        self._buf[split] = _Buffer()

    def close(self, extra=None):
        if self._closed:
            return
        for split in list(self._buf):
            self._flush(split)
        parts = self.dir / "parts"
        parts.mkdir(parents=True, exist_ok=True)
        res = parts / f"part_t{self.task:03d}_reservoir.npz"
        arrays = {}
        for f, st in self.stats.items():
            st._compact()
            arrays[f"keys::{f}"] = st.keys
            arrays[f"vals::{f}"] = st.vals
        tmp = res.with_name(f".{res.name}.tmp{os.getpid()}.npz")
        np.savez(tmp, **arrays)
        os.replace(tmp, res)
        rec = dict(format=FORMAT, dataset=self.dataset, kind=self.kind, task=self.task, n_tasks=self.n_tasks,
                   fields=self.fields, static_fields=self.static_fields, dim=self.dim, grid_shape=self.grid_shape,
                   encoding=self.encoding, n_max=self.n_max, base_div=self.base_div, max_depth=self.max_depth,
                   knn=self.knn, n_phases_local=self.n_phases_local, n_phases_shared=self.n_phases_shared,
                   stats_split=self.stats_split, shards=self._shards,
                   n_items={k: int(v) for k, v in self._n_items.items()},
                   members={k: sorted(v) for k, v in self._members.items()},
                   times={k: sorted(v) for k, v in self._times.items()},
                   shared_geoms={str(g): r[0] for g, r in self._shared.items()},
                   stats={f: st.state() for f, st in self.stats.items()}, reservoir=res.name,
                   source=self.source, host=socket.gethostname(), elapsed_s=_time.time() - self._t0,
                   finished=_time.strftime("%Y-%m-%dT%H:%M:%S"))
        rec.update(self.extra)
        rec.update(extra or {})
        write_json_atomic(parts / f"part_t{self.task:03d}.json", rec)
        self._closed = True
        return rec

    def __enter__(self):
        return self

    def __exit__(self, et, ev, tb):
        if et is None:
            self.close()


# ──────────────────────────────────────────────────────────────────────────────
# Finalize
# ──────────────────────────────────────────────────────────────────────────────
def load_parts(ddir):
    parts = sorted((Path(ddir) / "parts").glob("part_t*.json"))
    return [json.loads(p.read_text()) for p in parts if not p.name.endswith("_reservoir.npz")]


def part_status(ddir):
    """-> (n_tasks or None, sorted done task ids, missing task ids)."""
    recs = load_parts(ddir)
    if not recs:
        return None, [], []
    nt = {r["n_tasks"] for r in recs}
    if len(nt) != 1:
        raise ValueError(f"{ddir}: part manifests disagree on n_tasks {sorted(nt)} (stale parts from an older run?)")
    n = nt.pop()
    done = sorted(r["task"] for r in recs)
    return n, done, sorted(set(range(n)) - set(done))


def finalize(dataset, root=None, entry=None, allow_missing=False, check_shards=True, norm_override=None):
    """Merge the part manifests of a dataset into manifest.json and write _COMPLETE.
    entry = the registry entry (split rule, subsampling, stats options, budgets, special handling).
    norm_override (opt-in, default None = unchanged): {"fields": {field: {"center", "scale", ["zmax", ...]}},
    "source": str, ...} replaces the computed `norm` of every field (for a rebuild WITHOUT the statistics split,
    e.g. test-only shards of a role: train dataset whose constants are restored from a checkpoint). The record
    goes into the manifest as `norm_restored`; norm_source becomes "restored (<rule>)"."""
    root = Path(root) if root else default_root()
    ddir = root / dataset
    entry = dict(entry or {})
    n_tasks, done, missing = part_status(ddir)
    if n_tasks is None:
        raise FileNotFoundError(f"{ddir}/parts: no part manifests")
    if missing and not allow_missing:
        raise RuntimeError(f"{dataset}: tasks {missing} of {n_tasks} have no part manifest (not finished)")
    recs = sorted(load_parts(ddir), key=lambda r: r["task"])
    r0 = recs[0]
    for r in recs[1:]:
        for k in ("kind", "fields", "static_fields", "dim", "grid_shape", "n_max", "stats_split"):
            if r[k] != r0[k]:
                raise ValueError(f"{dataset}: part {r['task']} disagrees on {k}")
    splits = {}
    for r in recs:
        for sh in r["shards"]:
            splits.setdefault(sh["split"], []).append(sh)
    shared = {}
    for r in recs:
        shared.update(r.get("shared_geoms", {}))
    for sp, shs in splits.items():
        shs.sort(key=lambda s: s["path"])
        if check_shards:
            for s in shs:
                p = ddir / s["path"]
                if not p.exists() or p.stat().st_size != s["bytes"]:
                    raise RuntimeError(f"{dataset}: shard {s['path']} missing or size changed")
                with h5py.File(p, "r") as f:
                    if int(f.attrs["n_items"]) != s["n_items"] or f.attrs["split"] != sp:
                        raise RuntimeError(f"{dataset}: shard {s['path']} attrs inconsistent")
    for g, rel in shared.items():
        if not (ddir / rel).exists():
            raise RuntimeError(f"{dataset}: shared geometry {rel} missing")
    # statistics
    fields_all = r0["fields"] + r0["static_fields"]
    stats = {}
    res = [np.load(ddir / "parts" / r["reservoir"]) for r in recs]
    for f in fields_all:
        st = FieldStats.merge([r["stats"][f] for r in recs],
                              [(z[f"keys::{f}"], z[f"vals::{f}"]) for z in res if f"keys::{f}" in z])
        stats[f] = st.summary()
    sopt = dict(entry.get("stats") or {})
    default_opt = sopt.get("norm", "standard")
    per_field = dict(sopt.get("per_field") or {})
    ref = dict(sopt.get("reference") or {})
    eps = float(sopt.get("std_eps", 0.0))
    norm, norm_src = {}, {}
    for f in fields_all:
        opt = per_field.get(f, default_opt)
        if opt == "reference" and f not in ref:
            opt = "standard"
        norm[f] = choose_norm(stats[f], opt, ref.get(f), eps)
        norm_src[f] = opt
    restored = None
    if norm_override is not None:
        ofields = dict(norm_override.get("fields") or {})
        miss = [f for f in fields_all if f not in ofields]
        if miss:
            raise ValueError(f"{dataset}: norm_override lacks fields {miss}")
        computed = {f: list(norm[f]) for f in fields_all}
        for f in fields_all:
            c, s = float(ofields[f]["center"]), float(ofields[f]["scale"])
            if not (np.isfinite(c) and np.isfinite(s) and s > 0):
                raise ValueError(f"{dataset}/{f}: invalid restored norm ({c}, {s})")
            norm[f] = [c, s]
            norm_src[f] = f"restored ({norm_src[f]})"
        restored = {k: v for k, v in norm_override.items() if k != "fields"}
        restored["fields"] = {f: dict(ofields[f]) for f in fields_all}
        restored["computed_from_converted_splits"] = {f: (computed[f] if stats[f].get("n", 0) else None)
                                                      for f in fields_all}
    split_rec = {}
    budget = dict(entry.get("budget_gb") or {})
    warnings = []
    for sp, shs in sorted(splits.items()):
        nb = int(sum(s["bytes"] for s in shs))
        mem = sorted(set().union(*[set(r["members"].get(sp, [])) for r in recs]))
        tim = sorted(set().union(*[set(r["times"].get(sp, [])) for r in recs]))
        split_rec[sp] = dict(n_items=int(sum(s["n_items"] for s in shs)), bytes=nb, n_shards=len(shs),
                             encoding=r0["encoding"].get(sp, "f32"), members=mem, n_members=len(mem), times=tim,
                             shards=[dict(path=s["path"], n_items=s["n_items"], bytes=s["bytes"]) for s in shs])
        if sp in budget and nb > 1.25 * float(budget[sp]) * 1e9:
            warnings.append(f"split {sp}: {nb / 1e9:.2f} GB > 1.25 x budget {budget[sp]} GB")
    geom_bytes = int(sum((ddir / rel).stat().st_size for rel in shared.values()))
    man = dict(format=FORMAT, dataset=dataset, kind=r0["kind"], type=entry.get("type"), role=entry.get("role"),
               reader=entry.get("reader"), fields=r0["fields"], static_fields=r0["static_fields"], dim=r0["dim"],
               grid_shape=r0["grid_shape"], source=r0.get("source"), splits=split_rec,
               split_rule=entry.get("split"), subsampling=entry.get("subsample"), special=entry.get("special"),
               valid_rules=entry.get("valid_rules"), periodic=entry.get("periodic"),
               patch=(dict(n_max=r0["n_max"], base_div=r0["base_div"], max_depth=r0["max_depth"], knn=r0["knn"],
                           tie_rtol=TIE_RTOL, n_phases_local=r0["n_phases_local"],
                           n_phases_shared=r0["n_phases_shared"]) if r0["kind"] == "points" else None),
               shared_geoms=shared, shared_geom_bytes=geom_bytes, stats_split=r0["stats_split"], stats=stats,
               norm=norm, norm_source=norm_src, std_eps=eps, n_tasks=n_tasks, missing_tasks=missing,
               budget_gb=budget, warnings=warnings, finalized=_time.strftime("%Y-%m-%dT%H:%M:%S"),
               total_bytes=int(sum(s["bytes"] for s in split_rec.values()) + geom_bytes))
    if restored is not None:                     # opt-in only: default manifests are unchanged
        man["norm_restored"] = restored
    write_json_atomic(ddir / "manifest.json", man)
    write_json_atomic(ddir / "_COMPLETE", dict(bytes={sp: s["bytes"] for sp, s in split_rec.items()},
                                               shared_geom_bytes=geom_bytes, n_tasks=n_tasks,
                                               manifest_md5=md5_file(ddir / "manifest.json"),
                                               finalized=man["finalized"]))
    return man


# ──────────────────────────────────────────────────────────────────────────────
# Reader
# ──────────────────────────────────────────────────────────────────────────────
_EAGER = {"member", "time", "tag", "valid", "data_offset", "data_scale", "static_row", "static_member", "static_valid",
          "static_offset", "static_scale", "val_ptr", "geom", "val_offset", "val_scale", "geom_id", "geom_pt_ptr",
          "geom_lo", "geom_extent", "geom_n_phases", "geom_key", "leaf_ptr", "offset"}


class _H5Index:
    """One shard / geometry file: small arrays loaded, big contiguous arrays memory-mapped lazily (per
    process, so the object is safe to hand to DataLoader workers)."""

    def __init__(self, path):
        self.path = str(path)
        self.small, self.specs, self.gattrs = {}, {}, {}
        with h5py.File(self.path, "r") as f:
            self.attrs = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in f.attrs.items()}

            def walk(g, prefix):
                for k in g.keys():
                    o = g[k]
                    name = f"{prefix}{k}"
                    if isinstance(o, h5py.Group):
                        self.gattrs[name] = dict(o.attrs)
                        walk(o, name + "/")
                    else:
                        off = o.id.get_offset()
                        if k in _EAGER or off is None or o.size == 0:
                            self.small[name] = o[()]
                        else:
                            self.specs[name] = (int(off), o.dtype.str, tuple(o.shape))
            walk(f, "")
        self._mm, self._pid = {}, None
        self.gid_row = ({int(g): r for r, g in enumerate(self.small["geom_id"])} if "geom_id" in self.small else {})

    def __getstate__(self):
        s = dict(self.__dict__)
        s["_mm"], s["_pid"] = {}, None
        return s

    def __contains__(self, name):
        return name in self.small or name in self.specs

    def __getitem__(self, name):
        if name in self.small:
            return self.small[name]
        if self._pid != os.getpid():
            self._mm, self._pid = {}, os.getpid()
        m = self._mm.get(name)
        if m is None:
            off, dt, shp = self.specs[name]
            m = np.memmap(self.path, dtype=np.dtype(dt), mode="r", offset=off, shape=shp)
            self._mm[name] = m
        return m


class JointDataset:
    """Read access to one finalized dataset (on $SCRATCH or staged to local disk).

      ds = JointDataset("cone2d", root=os.environ["JOINT_LOCAL"])
      ds.n_items("train"); it = ds.item("train", i)     # values (N, F) | (F, *grid) float32, valid (F,) bool, ...
      geo = ds.geometry("train", i)                      # points (N, d) f32, lo, extent, n_phases, gid
      lc = ds.cache("train", i, n_max=16, phase=0)        # LeafCache; lc.canonical(geo.points), lc.edges()
      z = ds.normalize(it["values"], axis=-1)            # per-field (x - center) / scale from the manifest
    """

    def __init__(self, name, root=None, require_complete=True):
        self.root = Path(root) if root else default_root()
        self.dir = self.root / name
        if require_complete and not (self.dir / "_COMPLETE").exists():
            raise FileNotFoundError(f"{self.dir}/_COMPLETE missing (dataset not finalized / not staged)")
        self.manifest = json.loads((self.dir / "manifest.json").read_text())
        m = self.manifest
        self.name, self.kind = name, m["kind"]
        self.fields, self.static_fields, self.dim = m["fields"], m["static_fields"], m["dim"]
        self.grid_shape = m.get("grid_shape")
        self.norm = {f: tuple(v) for f, v in m["norm"].items()}
        self.stats = m["stats"]
        self._idx = {}
        self._cum = {sp: np.concatenate([[0], np.cumsum([s["n_items"] for s in r["shards"]])]).astype(np.int64)
                     for sp, r in m["splits"].items()}
        self._shared = {int(g): rel for g, rel in m.get("shared_geoms", {}).items()}

    @property
    def splits(self):
        return list(self.manifest["splits"])

    def n_items(self, split):
        return int(self._cum[split][-1]) if split in self._cum else 0

    def _file(self, rel):
        h = self._idx.get(rel)
        if h is None:
            h = self._idx[rel] = _H5Index(self.dir / rel)
        return h

    def locate(self, split, i):
        n = self.n_items(split)
        if not 0 <= i < n:
            raise IndexError(f"{self.name} {split}: item {i} out of range [0, {n})")
        s = int(np.searchsorted(self._cum[split], i, side="right") - 1)
        return self._file(self.manifest["splits"][split]["shards"][s]["path"]), int(i - self._cum[split][s])

    def meta(self, split):
        """(member, time) int arrays over all items of a split (loads every shard index of the split)."""
        mem, tim = [], []
        for s in self.manifest["splits"].get(split, {}).get("shards", []):
            h = self._file(s["path"])
            mem.append(h["member"]); tim.append(h["time"])
        return (np.concatenate(mem) if mem else np.zeros(0, np.int64)), (np.concatenate(tim) if tim else np.zeros(0, np.int32))

    def item(self, split, i):
        h, j = self.locate(split, i)
        out = dict(member=int(h["member"][j]), time=int(h["time"][j]), valid=h["valid"][j].astype(bool),
                   tag=h["tag"][j].decode().rstrip("\x00"))
        if self.kind == "grid":
            raw = h["data"][j]
            out["values"] = decode_fields(raw, h["data_offset"][j] if "data_offset" in h else None,
                                          h["data_scale"][j] if "data_scale" in h else None, field_axis=0)
            r = int(h["static_row"][j])
            if r >= 0:
                out["static"] = decode_fields(h["static"][r], h["static_offset"][r] if "static_offset" in h else None,
                                              h["static_scale"][r] if "static_scale" in h else None, field_axis=0)
                out["static_valid"] = h["static_valid"][r].astype(bool)
        else:
            a, b = h["val_ptr"][j], h["val_ptr"][j + 1]
            out["values"] = decode_fields(h["values"][a:b], h["val_offset"][j] if "val_offset" in h else None,
                                          h["val_scale"][j] if "val_scale" in h else None, field_axis=1)
            out["geom"] = int(h["geom"][j])
        return out

    def _geom_file(self, split, i):
        h, j = self.locate(split, i)
        gid = int(h["geom"][j])
        if gid in h.gid_row:
            return h, h.gid_row[gid], gid
        if gid in self._shared:
            g = self._file(self._shared[gid])
            return g, 0, gid
        raise KeyError(f"{self.name}: geometry {gid} of {split}[{i}] not found")

    def geometry(self, split, i):
        g, r, gid = self._geom_file(split, i)
        pp = g["geom_pt_ptr"]
        return Geometry(gid=gid, points=np.asarray(g["points"][pp[r]:pp[r + 1]]), lo=g["geom_lo"][r],
                        extent=float(g["geom_extent"][r]), caches={}, n_phases=int(g["geom_n_phases"][r]),
                        key=g["geom_key"][r].decode().rstrip("\x00"))

    def n_phases(self, split, i):
        g, r, _ = self._geom_file(split, i)
        return int(g["geom_n_phases"][r])

    def cache(self, split, i, n_max, phase=0):
        g, r, _ = self._geom_file(split, i)
        grp = f"cache/n{int(n_max)}_p{int(phase)}"
        if grp not in g.gattrs:
            raise KeyError(f"{self.name}: no patch cache {grp} (have {sorted(k for k in g.gattrs if k.startswith('cache/'))})")
        pp, lp = g["geom_pt_ptr"], g[grp + "/leaf_ptr"]
        a, b = int(lp[r]), int(lp[r + 1])
        ep = np.asarray(g[grp + "/edge_ptr"][a:b + 1], dtype=np.int64)
        at = g.gattrs[grp]
        return LeafCache(n_max=int(at["n_max"]), phase=int(at["phase"]), offset=np.asarray(g[grp + "/offset"][r]),
                         perm=np.asarray(g[grp + "/perm"][pp[r]:pp[r + 1]]),
                         count=np.asarray(g[grp + "/count"][a:b]), center=np.asarray(g[grp + "/center"][a:b]),
                         half=np.asarray(g[grp + "/half"][a:b]), depth=np.asarray(g[grp + "/depth"][a:b]),
                         edge_ptr=ep - ep[0], edge_src=np.asarray(g[grp + "/edge_src"][ep[0]:ep[-1]]),
                         base_div=float(at["base_div"]), max_depth=int(at["max_depth"]), knn=int(at["knn"]))

    def normalize(self, values, fields=None, axis=-1):
        """(x - center) / scale per field along `axis` (fields default: self.fields)."""
        fields = self.fields if fields is None else list(fields)
        c = np.array([self.norm[f][0] for f in fields], np.float64)
        s = np.array([self.norm[f][1] for f in fields], np.float64)
        x = np.asarray(values, np.float64)
        shp = [1] * x.ndim
        shp[axis] = -1
        return ((x - c.reshape(shp)) / s.reshape(shp)).astype(np.float32)


# ──────────────────────────────────────────────────────────────────────────────
# Staging helpers (used by scripts/joint/stage_to_local.sh)
# ──────────────────────────────────────────────────────────────────────────────
def stage_files(dataset, splits, root=None):
    """[(relpath under <root>/<dataset>, bytes)] needed to read `splits` of a finalized dataset: the manifest,
    _COMPLETE, every shared geometry, and the split shards. Splits the dataset lacks are skipped."""
    root = Path(root) if root else default_root()
    ddir = root / dataset
    if not (ddir / "_COMPLETE").exists():
        raise FileNotFoundError(f"{ddir}: not finalized (_COMPLETE missing)")
    m = json.loads((ddir / "manifest.json").read_text())
    out = [("manifest.json", (ddir / "manifest.json").stat().st_size), ("_COMPLETE", (ddir / "_COMPLETE").stat().st_size)]
    for rel in sorted(set(m.get("shared_geoms", {}).values())):
        out.append((rel, (ddir / rel).stat().st_size))
    for sp in splits:
        for s in m["splits"].get(sp, {}).get("shards", []):
            out.append((s["path"], int(s["bytes"])))
    return out


def verify_local(dataset, splits, dest, root=None):
    """Check that every file of stage_files() exists under dest/<dataset> with the same size; -> total bytes."""
    files = stage_files(dataset, splits, root)
    ddir = Path(dest) / dataset
    bad = [(r, b) for r, b in files if not (ddir / r).exists() or (ddir / r).stat().st_size != b]
    if bad:
        raise RuntimeError(f"{dataset}: {len(bad)} staged files missing or wrong size, e.g. {bad[:3]}")
    return int(sum(b for _, b in files))
