"""grid_nc reader family: (member, time, x, y[, z]) NetCDF4/HDF5 grids -> joint grid shards.

Datasets (registry reader: grid_nc): riemann2d, ieu2d_gauss, awa2d_layer (+ static c), ot2_mhd2d, alc2d_sin
(held-out, float64 -> float32), shear3d, tg3d, curvedriemann3d, ewa3d_seismic (+ static lambda, mu, density),
well_mhd64 (held-out, The Well split variable).

One unit = (split, member, [times]) in sorted member order per split (train, val, test, calib), i.e. the
source's own member order, which is also its on-disk order. process() reads every requested frame of a member
with one hyperslab per field and writes one grid item per frame (static fields passed with every item; the
writer stores them once per member and shard).

Checks (the answers land in `notes` of every part manifest):
  * the file's variable shapes equal (n_members, n_times, *grid_shape) of the registry, the `member`
    coordinate is arange(n_members) (so member index == member id), the dimension order is
    (member, time, x, y[, z]) (read from the NetCDF dimension scales)
  * The Well: the split variable's code -> name mapping from its `convention` attribute
  * periodic datasets: wrap-around jump |f[0] - f[-1]| relative to the mean interior jump |f[i+1] - f[i]|, per
    field and axis, on the first item of the part (~1 for a periodic field, >>1 for a wall)
  * non-finite values: an item (or a member whose static fields are non-finite) is SKIPPED and recorded with
    its count in notes["nonfinite"] (never dropped silently); `special.drop_all_zero_frames` frames likewise
    in notes["dropped_all_zero"]
  * ewa3d_seismic: the first frame index with any non-zero velocity, per member processed
"""
from __future__ import annotations

import re

import h5py
import numpy as np

from ariadne.joint.run import ConverterBase

SPLIT_ORDER = ("train", "val", "test", "calib")
MAX_NOTE_ROWS = 500


def _dim_names(ds):
    """NetCDF dimension names of an h5py dataset (via its DIMENSION_LIST scales), or None."""
    try:
        out = []
        for d in ds.dims:
            if len(d) == 0:
                return None
            nm = d[0].name.rsplit("/", 1)[-1]
            out.append(nm)
        return out
    except Exception:          # noqa: BLE001
        return None


def _parse_convention(s):
    """'0=train, 1=valid, 2=test' -> {0: 'train', 1: 'valid', 2: 'test'}."""
    if isinstance(s, bytes):
        s = s.decode()
    return {int(k): v.strip() for k, v in re.findall(r"(-?\d+)\s*=\s*([A-Za-z_]+)", str(s))}


def wrap_ratio(x):
    """x (*grid) -> per axis mean |x[0] - x[-1]| / mean |x[i+1] - x[i]| (interior)."""
    x = np.asarray(x, np.float64)
    out = []
    for ax in range(x.ndim):
        inner = np.abs(np.diff(x, axis=ax)).mean()
        wrap = np.abs(np.take(x, 0, axis=ax) - np.take(x, -1, axis=ax)).mean()
        out.append(float(wrap / inner) if inner > 0 else float("nan"))
    return out


class Converter(ConverterBase):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._handle = None
        self._checked = False
        self._periodic_done = False
        self.notes.update(nonfinite=[], n_nonfinite_items=0, n_nonfinite_values=0, dropped_all_zero=[],
                          n_dropped_all_zero=0, n_items_written=0)

    # ── source ──────────────────────────────────────────────────────────────
    def _h(self):
        if self._handle is None:
            self._handle = h5py.File(self.source, "r")
        return self._handle

    def _check_source(self):
        """Shapes, member ids, dim order, dtype; -> (n_members, n_times). Raises on a registry contradiction."""
        h = self._h()
        e = self.entry
        fields, sfields = e["fields"], e.get("static_fields") or []
        g = tuple(int(v) for v in e["grid_shape"])
        shp = h[fields[0]].shape
        n_mem, n_t = int(shp[0]), int(shp[1])
        for f in fields:
            if h[f].shape != (n_mem, n_t, *g):
                raise ValueError(f"{self.name}: {f} shape {h[f].shape} != (member, time, *{g})")
        for f in sfields:
            if h[f].shape != (n_mem, *g):
                raise ValueError(f"{self.name}: static {f} shape {h[f].shape} != (member, *{g})")
        if "n_members" in e and int(e["n_members"]) != n_mem:
            raise ValueError(f"{self.name}: {n_mem} members != registry {e['n_members']}")
        if "n_times" in e and int(e["n_times"]) != n_t:
            raise ValueError(f"{self.name}: {n_t} times != registry {e['n_times']}")
        if "member" in h:
            mid = h["member"][()]
            if not np.array_equal(mid, np.arange(n_mem)):
                raise ValueError(f"{self.name}: member coordinate is not arange({n_mem}) -- ids would be ambiguous")
            self.notes["member_coord_is_arange"] = True
        dims = _dim_names(h[fields[0]])
        want = ["member", "time"] + ["x", "y", "z"][:len(g)]
        if dims is not None:
            if dims != want:
                raise ValueError(f"{self.name}: dimension order {dims} != {want}")
            self.notes["dim_order"] = dims
        self.notes["source_dtype"] = {f: str(h[f].dtype) for f in fields + list(sfields)}
        self.notes["source_layout"] = {f: ("contiguous" if h[f].chunks is None else f"chunks {h[f].chunks}")
                                       for f in fields[:1]}
        self._checked = True
        return n_mem, n_t

    def _codes(self, n_mem):
        """The Well: per-member split names from the `split` variable and its convention attribute."""
        h = self._h()
        conv = _parse_convention(h["split"].attrs.get("convention", b""))
        if sorted(conv.values()) != ["test", "train", "valid"]:
            raise ValueError(f"{self.name}: unexpected split convention {conv}")
        codes = h["split"][()]
        if len(codes) != n_mem:
            raise ValueError(f"{self.name}: split variable has {len(codes)} entries, not {n_mem}")
        names = np.array([conv[int(c)] for c in codes])
        self.notes["well_split_convention"] = {str(k): v for k, v in conv.items()}
        self.notes["well_split_counts"] = {v: int((names == v).sum()) for v in conv.values()}
        return names

    # ── contract ────────────────────────────────────────────────────────────
    def units(self):
        n_mem, n_t = self._check_source()
        ids = np.arange(n_mem)
        codes = self._codes(n_mem) if self.entry["split"]["rule"] == "well_split" else None
        members = self.split_members(ids=ids, codes=codes)
        out = []
        for sp in SPLIT_ORDER:
            if sp not in members:
                continue
            ts = self.times(sp, n_t)
            if not ts:
                raise ValueError(f"{self.name}: split {sp} selects no times")
            out += [dict(split=sp, member=int(m), times=[int(t) for t in ts]) for m in members[sp]]
        self.notes["units_per_split"] = {sp: sum(u["split"] == sp for u in out) for sp in SPLIT_ORDER
                                         if any(u["split"] == sp for u in out)}
        return out

    @staticmethod
    def _read_times(ds, m, ts):
        """(T, *grid) for member m, times ts (sorted): one hyperslab read per field."""
        n_t = ds.shape[1]
        if len(ts) == n_t and ts == list(range(n_t)):
            return ds[m]
        if len(ts) == 1:
            return ds[m, ts[0]][None]
        lo, hi = ts[0], ts[-1] + 1
        if hi - lo <= 2 * len(ts):
            return ds[m, lo:hi][np.asarray(ts) - lo]
        return ds[m, ts]

    def _record(self, key, row):
        lst = self.notes[key]
        if len(lst) < MAX_NOTE_ROWS:
            lst.append(row)

    def process(self, unit, w):
        if not self._checked:
            self._check_source()
        h = self._h()
        e = self.entry
        sp, m, ts = unit["split"], int(unit["member"]), [int(t) for t in unit["times"]]
        fields, sfields = e["fields"], e.get("static_fields") or []
        static = None
        if sfields:
            static = np.stack([h[f][m] for f in sfields]).astype(np.float32)
            bad = ~np.isfinite(static)
            if bad.any():
                self.notes["n_nonfinite_items"] += len(ts)
                self.notes["n_nonfinite_values"] += int(bad.sum())
                self._record("nonfinite", dict(split=sp, member=m, time="static", count=int(bad.sum()),
                                               fields={f: int(bad[k].sum()) for k, f in enumerate(sfields)},
                                               skipped_items=len(ts)))
                return
        X = np.stack([self._read_times(h[f], m, ts) for f in fields], axis=1).astype(np.float32)   # (T, F, *g)
        drop0 = bool((e.get("special") or {}).get("drop_all_zero_frames"))
        if self.name.startswith("ewa3d"):
            nz = np.flatnonzero(np.abs(X).reshape(len(ts), -1).max(1) > 0)
            self.notes.setdefault("first_nonzero_frame_min", None)
            first = ts[int(nz[0])] if len(nz) else None
            if first is not None:
                cur = self.notes["first_nonzero_frame_min"]
                self.notes["first_nonzero_frame_min"] = first if cur is None else min(cur, first)
        for k, t in enumerate(ts):
            x = X[k]
            bad = ~np.isfinite(x)
            if bad.any():
                self.notes["n_nonfinite_items"] += 1
                self.notes["n_nonfinite_values"] += int(bad.sum())
                self._record("nonfinite", dict(split=sp, member=m, time=t, count=int(bad.sum()),
                                               fields={f: int(bad[j].sum()) for j, f in enumerate(fields)}))
                continue
            if drop0 and not np.any(x):
                self.notes["n_dropped_all_zero"] += 1
                self._record("dropped_all_zero", dict(split=sp, member=m, time=t))
                continue
            if not self._periodic_done and e.get("periodic") is not None:
                self.notes["wrap_ratio"] = dict(member=m, time=t,
                                                per_field={f: wrap_ratio(x[j]) for j, f in enumerate(fields)})
                self._periodic_done = True
            w.add_grid_item(sp, x, member=m, time=t, static=static, valid=self.valid(t), tag=f"m{m}_t{t}")
            self.notes["n_items_written"] += 1
