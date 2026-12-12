"""gaot_nc reader family: GAOT / RIGNO-style netCDF4 point-cloud files -> joint POINT shards.

Dataset (registry `converter: "ariadne.joint.converters.gaot_nc:Converter"`):
  gaot_naca2412   Wen et al., GAOT (NeurIPS 2025, arXiv:2505.18781), public file time_indep/NACA2412.nc of the HF
                  dataset shiwen0710/Datasets_for_GAOT: 47,925 steady Euler (SU2) cases of perturbed NACA2412
                  airfoils, 8,000 sampled points each, u = density, c = (Ma cos AoA, Ma sin AoA, SDF), x = (x, y).

File layout (GAOT README, "[batch, time, space, variables]"; contiguous float64 datasets, never chunked):
  x (N, 1, P, 2)   per-sample coordinates (GAOT Metadata fix_x=False -> one LOCAL geometry per item)
  u (N, 1, P, Fu)  solution;  c (N, 1, P, Fc) known inputs (not converted: constants per sample + the SDF)
Registry `field_map` maps shard field names to "<group>/<variable index>" (e.g. density: u/0). Items are steady:
time = -1, member = sample index in the file.

Splits: GAOT's DataProcessor._get_split_indices with rand_dataset=False (the default): train = the first
train_size samples, val = the next val_size, test = the LAST test_size samples of the file (the file order is
already random). The registry writes this as rule `ranges` over sample indices; units() checks it against that
formula when `split.gaot_sizes` is given.

Checks (notes["verify"]): layout, time axis length 1, non-finite values (item skipped and counted, never silently
dropped). Duplicated (float32) points: registry special.dedup {mode: average} merges the copies into the first occurrence
with the mean of their values (notes["dedup"]: items, points dropped, max |value - mean| / item range); without it a
duplicate raises. NACA2412 sample 4277 has one: upper and lower trailing-edge surface nodes (sdf 0) at the same x.
"""
from __future__ import annotations

import os

import h5py
import numpy as np

from ariadne.joint.run import ConverterBase

SPLIT_ORDER = ("train", "val", "test", "calib")
MAX_NOTE_ROWS = 500


def _n_duplicates(pts):
    p = np.ascontiguousarray(pts)
    v = p.view(np.dtype((np.void, p.dtype.itemsize * p.shape[1]))).ravel()
    return int(len(v) - len(np.unique(v)))


class GAOTSource:
    """h5py view of one GAOT .nc file. src.n, src.n_points, src.points(i) (P, d) f32, src.values(i) {field: (P,)}."""

    def __init__(self, path, fields, field_map, coord_group="x"):
        self.path, self.coord_group = str(path), coord_group
        self.fields = [str(f) for f in fields]
        self.map = {}
        for f in self.fields:
            g, k = str(field_map[f]).split("/")
            self.map[f] = (g, int(k))
        self._h, self._pid = None, None
        h = self.h
        X = h[coord_group]
        if X.ndim != 4 or X.shape[1] != 1:
            raise ValueError(f"{self.path}: {coord_group} has shape {X.shape}, expected (N, 1, P, d)")
        self.n, _, self.n_points, self.dim = (int(s) for s in X.shape)
        for g, k in set(self.map.values()):
            G = h[g]
            if G.shape[:3] != X.shape[:3] or k >= G.shape[3]:
                raise ValueError(f"{self.path}: {g} {G.shape} incompatible with {coord_group} {X.shape} / index {k}")

    @property
    def h(self):
        if self._h is None or self._pid != os.getpid():
            self._h, self._pid = h5py.File(self.path, "r"), os.getpid()
        return self._h

    def __getstate__(self):
        s = dict(self.__dict__)
        s["_h"], s["_pid"] = None, None
        return s

    def layout(self):
        h = self.h
        return dict(n_samples=self.n, n_points=self.n_points, dim=self.dim,
                    variables={k: dict(shape=list(h[k].shape), dtype=str(h[k].dtype),
                                       contiguous=h[k].chunks is None) for k in h.keys() if h[k].ndim == 4},
                    attrs={k: (v.decode() if isinstance(v, bytes) else str(v)) for k, v in h.attrs.items()},
                    field_map={f: f"{g}/{k}" for f, (g, k) in self.map.items()})

    def points(self, i):
        return np.ascontiguousarray(self.h[self.coord_group][int(i), 0], dtype=np.float32)

    def values(self, i):
        cache, out = {}, {}
        for f, (g, k) in self.map.items():
            if g not in cache:
                cache[g] = np.asarray(self.h[g][int(i), 0], dtype=np.float64)
            out[f] = np.ascontiguousarray(cache[g][:, k], dtype=np.float32)
        return out


class Converter(ConverterBase):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.notes.update(nonfinite=[], n_nonfinite_items=0, n_nonfinite_values=0, n_items_written=0,
                          n_geometries=0, n_points_written=0, verify={})

    def _src(self):
        if getattr(self, "_s", None) is None:
            e = self.entry
            self._s = GAOTSource(self.source, e["fields"], e["field_map"], e.get("coord_group", "x"))
        return self._s

    def units(self):
        src, e = self._src(), self.entry
        self.notes["verify"]["layout"] = src.layout()
        if src.dim != int(e["dim"]):
            raise ValueError(f"{self.name}: file dim {src.dim} != registry dim {e['dim']}")
        if "n_members" in e and int(e["n_members"]) != src.n:
            raise ValueError(f"{self.name}: {src.n} samples != registry n_members {e['n_members']}")
        if e["geometry"] != "per_sample":
            raise ValueError(f"{self.name}: gaot_nc converts per_sample geometry only")
        members = self.split_members(ids=np.arange(src.n))
        gs = (e.get("split") or {}).get("gaot_sizes")
        if gs:                                   # GAOT _get_split_indices, rand_dataset=False
            ntr, nva, nte = int(gs["train"]), int(gs["val"]), int(gs["test"])
            ref = {"train": np.arange(ntr), "val": np.arange(ntr, ntr + nva), "test": np.arange(src.n - nte, src.n)}
            sp_raw = {s: np.asarray(v) for s, v in members.items()}
            for s, r in ref.items():
                if not np.array_equal(sp_raw[s], r) and not set(sp_raw[s].tolist()) <= set(r.tolist()):
                    raise ValueError(f"{self.name}: split {s} is not GAOT's (sizes {gs})")
            self.notes["verify"]["split_equals_gaot"] = {s: [int(r[0]), int(r[-1]) + 1, int(len(sp_raw[s]))]
                                                         for s, r in ref.items()}
        out = []
        for sp in SPLIT_ORDER:
            for m in members.get(sp, []):
                out.append(dict(split=sp, member=int(m)))
        return out

    def process(self, unit, w):
        src = self._src()
        sp, m = unit["split"], int(unit["member"])
        pts = src.points(m)
        vals = src.values(m)
        bad = {f: int((~np.isfinite(v)).sum()) for f, v in vals.items() if not np.isfinite(v).all()}
        if not np.isfinite(pts).all():
            bad["points"] = int((~np.isfinite(pts)).sum())
        if bad:
            self.notes["n_nonfinite_items"] += 1
            self.notes["n_nonfinite_values"] += int(sum(bad.values()))
            if len(self.notes["nonfinite"]) < MAX_NOTE_ROWS:
                self.notes["nonfinite"].append(dict(split=sp, member=m, counts=bad))
            print(f"[gaot_nc] SKIP non-finite item {sp} member {m}: {bad}", flush=True)
            return
        nd = _n_duplicates(pts)
        if nd:
            # registry special.dedup {mode: average}: merge the copies of a (float32) point into its first occurrence
            # with the MEAN of their values (as cone2d's dedup); the value spread is recorded in notes["dedup"]
            dd = (self.entry.get("special") or {}).get("dedup")
            if not dd or dd.get("mode") != "average":
                raise ValueError(f"{self.name}: sample {m} has {nd} duplicated points (special.dedup not set)")
            v = pts.view(np.dtype((np.void, pts.dtype.itemsize * pts.shape[1]))).ravel()
            _, first, inv, cnt = np.unique(v, return_index=True, return_inverse=True, return_counts=True)
            keep = np.sort(first)
            dev = 0.0
            for f, x in list(vals.items()):
                rng = float(x.max() - x.min()) or 1.0
                mean = np.bincount(inv, weights=x.astype(np.float64)) / cnt
                dev = max(dev, float(np.abs(x - mean[inv]).max()) / rng)
                vals[f] = mean[inv].astype(x.dtype)
            pts = np.ascontiguousarray(pts[keep])
            vals = {f: np.ascontiguousarray(x[keep]) for f, x in vals.items()}
            rec = self.notes.setdefault("dedup", dict(n_items=0, n_points_dropped=0, max_rel_value_dev=0.0, items=[]))
            rec["n_items"] += 1
            rec["n_points_dropped"] += int(nd)
            rec["max_rel_value_dev"] = max(rec["max_rel_value_dev"], dev)
            if len(rec["items"]) < MAX_NOTE_ROWS:
                rec["items"].append(dict(split=sp, member=m, n_dup=int(nd), rel_value_dev=dev))
        gid = w.add_geometry(pts)
        self.notes["n_geometries"] += 1
        w.add_point_item(sp, gid, vals, member=m, time=-1, valid=self.valid(-1), tag=f"sample{m}")
        self.notes["n_items_written"] += 1
        self.notes["n_points_written"] += int(len(pts))
