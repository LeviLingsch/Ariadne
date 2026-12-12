"""vtkhdf reader family: VTKHDF UnstructuredGrid point data (transient or static) -> joint POINT shards.

Datasets (registry reader: vtkhdf):
  cone2d             one file, SampleOffsets over 5,412 steps, per-step adaptive DG mesh -> ConeSource (dedup of
                     the ~35% duplicated element nodes, step 0 skipped), one LOCAL geometry per step
  seq2d_squarecloud  one file, 8,448 static samples (1 step each), per-sample point cloud -> LOCAL geometry
  awa2d_csin         one file, 1,500 samples x 21 steps on ONE fixed FEM cloud -> SHARED geometry geom/fixed.h5
  hea2d_lsin         (held-out) as awa2d_csin
  shift_crash        a directory of one-case files (13 frames each, static reference Points + displacement u):
                     one LOCAL geometry per frame on the DEFORMED coordinates Points + u(t)
  team24             (held-out) a directory of one-sample files (static Points across steps): one LOCAL geometry
                     per sample, reused by every step of that sample

VTKHDFSource is the generic reader (never calls visititems / H5Ovisit): Steps/NSteps, NumberOfPoints,
Steps/PointOffsets, Steps/PointDataOffsets/<field>, the optional root SampleOffsets, and static vs per-step Points
(static = every PointOffsets is 0 and Points has NumberOfPoints rows). Registry `field_map` maps shard field
names to PointData names. 2D datasets store z = 0: the converter checks that and keeps (x, y).

Units (source-locality order, splits in the order train, val, test, calib):
  single file, fixed geometry   (split, member, [steps within the sample])
  single file, per-sample geom  (split, member)                       time = -1 (steady)
  multi file                    (split, member, file, [frames])       member = int(file stem)
  cone2d                        ConeReference units (split, sample, step)

Non-finite values: the item is SKIPPED and recorded in notes["nonfinite"] with its count (never dropped silently).
Answers to the registry `verify` list land in notes (part manifests) under notes["verify"].
"""
from __future__ import annotations

import os
from pathlib import Path

import h5py
import numpy as np

from ariadne.joint.converters._reference import ConeReference
from ariadne.joint.run import ConverterBase

SPLIT_ORDER = ("train", "val", "test", "calib")
MAX_NOTE_ROWS = 500


class VTKHDFSource:
    """Generic VTKHDF (UnstructuredGrid, VTKHDF >= 2.0 transient layout) point-data reader.

    src = VTKHDFSource(path, fields=[...], field_map={shard: pointdata_name}, group="VTKHDF")
    src.n_steps, src.sample_offsets (n_samples + 1,), src.static_points
    src.points(step, dim) -> (N, dim) float32;  src.values(step) -> {field: (N,) float32}
    """

    def __init__(self, path, fields, field_map=None, group="VTKHDF"):
        self.path, self.group = str(path), group
        self.fields = [str(f) for f in fields]
        fm = dict(field_map or {})
        self.src_names = {f: str(fm.get(f, f)) for f in self.fields}
        self._h, self._pid = None, None
        h = self.h
        V = h[group]
        S = V["Steps"]
        self.n_steps = int(S.attrs["NSteps"])
        self.npts = V["NumberOfPoints"][:].astype(np.int64)
        self.point_offsets = S["PointOffsets"][:].astype(np.int64)
        pd_keys = set(V["PointData"].keys())
        missing = [f for f, s in self.src_names.items() if s not in pd_keys]
        if missing:
            raise KeyError(f"{self.path}: PointData lacks {[self.src_names[f] for f in missing]} "
                           f"(has {sorted(pd_keys)})")
        self.pointdata_names = sorted(pd_keys)
        self.pd_offsets = {f: S["PointDataOffsets"][s][:].astype(np.int64) for f, s in self.src_names.items()}
        self.step_values = S["Values"][:] if "Values" in S else np.arange(self.n_steps, dtype=np.float64)
        self.n_point_rows = int(V["Points"].shape[0])
        self.points_dim = int(V["Points"].shape[1])
        self.sample_offsets = (h["SampleOffsets"][:].astype(np.int64) if "SampleOffsets" in h
                               else np.array([0, self.n_steps], np.int64))
        if len(self.npts) != self.n_steps or len(self.point_offsets) != self.n_steps:
            raise ValueError(f"{self.path}: Steps arrays disagree with NSteps {self.n_steps}")
        if self.sample_offsets[-1] != self.n_steps or (np.diff(self.sample_offsets) <= 0).any():
            raise ValueError(f"{self.path}: SampleOffsets inconsistent with NSteps")
        self.static_points = bool((self.point_offsets == 0).all() and (self.npts == self.n_point_rows).all())
        ends = {f: int((o + self.npts).max()) for f, o in self.pd_offsets.items()}
        for f, e in ends.items():
            if e > V["PointData"][self.src_names[f]].shape[0]:
                raise ValueError(f"{self.path}: PointData {f} shorter than its offsets imply")

    @property
    def h(self):
        if self._h is None or self._pid != os.getpid():
            self._h, self._pid = h5py.File(self.path, "r"), os.getpid()
        return self._h

    def close(self):
        if self._h is not None:
            self._h.close()
        self._h = None

    def __getstate__(self):
        s = dict(self.__dict__)
        s["_h"], s["_pid"] = None, None
        return s

    @property
    def n_samples(self):
        return len(self.sample_offsets) - 1

    def sample_steps(self, s):
        return int(self.sample_offsets[s]), int(self.sample_offsets[s + 1])

    def layout(self):
        """Facts for the notes."""
        return dict(n_steps=self.n_steps, n_samples=self.n_samples, static_points=self.static_points,
                    n_points_range=[int(self.npts.min()), int(self.npts.max())], points_dim=self.points_dim,
                    pointdata=self.pointdata_names, field_map=self.src_names,
                    offsets_cumsum=bool(all(np.array_equal(o, np.concatenate([[0], np.cumsum(self.npts)[:-1]]))
                                            for o in self.pd_offsets.values())),
                    steps_per_sample=sorted({int(x) for x in np.diff(self.sample_offsets)})[:10])

    def points(self, step=0, dim=None):
        n, o = int(self.npts[step]), int(self.point_offsets[step])
        P = self.h[self.group]["Points"][o:o + n]
        if dim is not None and dim < P.shape[1]:
            extra = P[:, dim:]
            if extra.size and float(np.abs(extra).max()) != 0.0:
                raise ValueError(f"{self.path}: dropping non-zero coordinate columns {dim}: (max |z| "
                                 f"{float(np.abs(extra).max())})")
            P = P[:, :dim]
        return np.ascontiguousarray(P, dtype=np.float32)

    def values(self, step, fields=None):
        n = int(self.npts[step])
        PD = self.h[self.group]["PointData"]
        out = {}
        for f in (self.fields if fields is None else fields):
            o = int(self.pd_offsets[f][step])
            out[f] = np.asarray(PD[self.src_names[f]][o:o + n], dtype=np.float32)
        return out


def _n_duplicates(pts):
    """Number of exactly repeated coordinate rows (float32 bit patterns)."""
    p = np.ascontiguousarray(pts)
    v = p.view(np.dtype((np.void, p.dtype.itemsize * p.shape[1]))).ravel()
    return int(len(v) - len(np.unique(v)))


def _nonfinite(vals):
    """{field: count of non-finite} for fields that have any."""
    return {f: int((~np.isfinite(v)).sum()) for f, v in vals.items() if not np.isfinite(v).all()}


class _Base(ConverterBase):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.notes.update(nonfinite=[], n_nonfinite_items=0, n_nonfinite_values=0, n_items_written=0,
                          n_geometries=0, n_points_written=0, verify={})

    def _skip_nonfinite(self, split, member, time, vals, pts=None):
        bad = _nonfinite(vals)
        if pts is not None and not np.isfinite(pts).all():
            bad["points"] = int((~np.isfinite(pts)).sum())
        if not bad:
            return False
        self.notes["n_nonfinite_items"] += 1
        self.notes["n_nonfinite_values"] += int(sum(bad.values()))
        if len(self.notes["nonfinite"]) < MAX_NOTE_ROWS:
            self.notes["nonfinite"].append(dict(split=split, member=int(member), time=int(time), counts=bad))
        print(f"[vtkhdf] SKIP non-finite item {split} member {member} time {time}: {bad}", flush=True)
        return True

    def _wrote(self, n_points):
        self.notes["n_items_written"] += 1
        self.notes["n_points_written"] += int(n_points)


# ──────────────────────────────────────────────────────────────────────────────
# Single file with SampleOffsets: seq2d_squarecloud (per-sample), awa2d_csin / hea2d_lsin (fixed)
# ──────────────────────────────────────────────────────────────────────────────
class SingleFileConverter(_Base):
    def _src(self):
        if getattr(self, "_s", None) is None:
            self._s = VTKHDFSource(self.source, self.entry["fields"], self.entry.get("field_map"))
        return self._s

    def units(self):
        src = self._src()
        e = self.entry
        lay = src.layout()
        self.notes["verify"]["layout"] = lay
        if "n_members" in e and int(e["n_members"]) != src.n_samples:
            raise ValueError(f"{self.name}: {src.n_samples} samples != registry n_members {e['n_members']}")
        geom = e["geometry"]
        if geom == "fixed" and not src.static_points:
            raise ValueError(f"{self.name}: registry says fixed geometry but Points vary per step")
        if geom == "per_sample" and set(np.diff(src.sample_offsets).tolist()) != {1} and not src.static_points:
            raise ValueError(f"{self.name}: per_sample geometry needs one step per sample or static points")
        if "n_times" in e and set(np.diff(src.sample_offsets).tolist()) != {int(e["n_times"])}:
            raise ValueError(f"{self.name}: steps per sample {lay['steps_per_sample']} != registry n_times")
        self.notes["verify"]["per-sample point counts via SampleOffsets"] = dict(
            min=lay["n_points_range"][0], max=lay["n_points_range"][1])
        members = self.split_members(ids=np.arange(src.n_samples))
        out = []
        for sp in SPLIT_ORDER:
            if sp not in members:
                continue
            for s in members[sp]:
                a, b = src.sample_steps(int(s))
                if geom == "fixed":
                    out.append(dict(split=sp, member=int(s), times=self.times(sp, b - a)))
                else:
                    out.append(dict(split=sp, member=int(s)))
        return out

    def _fixed_gid(self, w):
        if getattr(self, "_gid", None) is None:
            src = self._src()
            pts = src.points(0, self.entry["dim"])
            nd = _n_duplicates(pts)
            self.notes["verify"]["fixed_points"] = dict(n=int(len(pts)), n_duplicates=nd,
                                                        lo=pts.min(0).tolist(), hi=pts.max(0).tolist())
            if nd:
                raise ValueError(f"{self.name}: fixed geometry has {nd} duplicated points")
            self._gid = w.add_geometry(pts, key="fixed")
            self._npts = len(pts)
            self.notes["n_geometries"] += 1
        return self._gid

    def process(self, unit, w):
        src = self._src()
        sp, s = unit["split"], int(unit["member"])
        a, b = src.sample_steps(s)
        if self.entry["geometry"] == "fixed":
            gid = self._fixed_gid(w)
            for t in unit["times"]:
                vals = src.values(a + int(t))
                if self._skip_nonfinite(sp, s, t, vals):
                    continue
                w.add_point_item(sp, gid, vals, member=s, time=int(t), valid=self.valid(int(t)),
                                 tag=f"sample{s}_t{int(t)}")
                self._wrote(self._npts)
            return
        # per sample: one step per sample, geometry = that step's points
        st = a
        pts = src.points(st, self.entry["dim"])
        vals = src.values(st)
        if self._skip_nonfinite(sp, s, -1, vals, pts):
            return
        nd = _n_duplicates(pts)
        if nd:
            self.notes.setdefault("duplicate_points", []).append(dict(member=s, n_dup=int(nd)))
            raise ValueError(f"{self.name}: sample {s} has {nd} duplicated points (dedup not configured)")
        gid = w.add_geometry(pts)
        self.notes["n_geometries"] += 1
        w.add_point_item(sp, gid, vals, member=s, time=-1, valid=self.valid(-1), tag=f"sample{s}")
        self._wrote(len(pts))


# ──────────────────────────────────────────────────────────────────────────────
# One file per sample / case: shift_crash (per-frame deformed geometry), team24 (per-sample static geometry)
# ──────────────────────────────────────────────────────────────────────────────
class MultiFileConverter(_Base):
    def _files(self):
        if getattr(self, "_fl", None) is None:
            d = Path(self.source)
            pat = self.entry.get("files", "*.vtkhdf")
            suffix = pat.split("*")[-1]
            names = sorted(e.name for e in os.scandir(d) if e.name.endswith(suffix) and e.is_file())
            ids = np.array([int(Path(n).stem) for n in names], np.int64)
            if len(np.unique(ids)) != len(ids) or (len(ids) > 1 and (np.diff(ids) <= 0).any()):
                raise ValueError(f"{self.name}: file stems are not unique sorted integers")
            self._fl = dict(zip(ids.tolist(), names))
            self._ids = ids
        return self._fl

    def fingerprint(self):
        from ariadne.joint.format import source_fingerprint
        return source_fingerprint(self.source, files=list(self._files().values()))

    def _open(self, member):
        return VTKHDFSource(Path(self.source) / self._files()[int(member)], self.entry["fields"],
                            self.entry.get("field_map"))

    def units(self):
        fl = self._files()
        ids = self._ids
        e = self.entry
        self.notes["verify"]["n_files"] = int(len(ids))
        excl = (e["split"].get("exclude") or [])
        if excl:
            ex = [int(x) for x in excl]
            found = [x for x in ex if x in fl]
            rec = {}
            for x in found:
                with h5py.File(Path(self.source) / fl[x], "r") as h:
                    rec[fl[x]] = sorted(h["VTKHDF/PointData"].keys())
            self.notes["verify"]["excluded"] = dict(ids=ex, found=found, pointdata=rec,
                                                    registry_fields_missing={k: sorted(set(self._src_names()) - set(v))
                                                                             for k, v in rec.items()})
            if len(found) != len(ex):
                raise ValueError(f"{self.name}: excluded ids {sorted(set(ex) - set(found))} not found")
        members = self.split_members(ids=ids)
        src0 = self._open(int(ids[0]))
        self.notes["verify"]["layout_first_file"] = src0.layout()
        self.notes["verify"]["first_file_times"] = src0.step_values.tolist()[:64]
        src0.close()
        # time axis: every SELECTED file's own NSteps (TEAM24 files have 12..100 steps), read once
        n_steps = {}
        for sp in SPLIT_ORDER:
            for m in members.get(sp, []):
                with h5py.File(Path(self.source) / fl[int(m)], "r") as h:
                    n_steps[int(m)] = int(h["VTKHDF/Steps"].attrs["NSteps"])
        ns = np.array(list(n_steps.values()))
        self.notes["verify"]["n_steps_selected"] = dict(min=int(ns.min()), max=int(ns.max()), mean=float(ns.mean()))
        out = []
        for sp in SPLIT_ORDER:
            if sp not in members:
                continue
            for m in members[sp]:
                out.append(dict(split=sp, member=int(m), file=fl[int(m)], times=self.times(sp, n_steps[int(m)])))
        return out

    def _src_names(self):
        fm = self.entry.get("field_map") or {}
        return [str(fm.get(f, f)) for f in self.entry["fields"]]

    def process(self, unit, w):
        sp, m = unit["split"], int(unit["member"])
        src = self._open(m)
        try:
            times = [int(t) for t in unit["times"]]
            if max(times, default=-1) >= src.n_steps:
                raise ValueError(f"{self.name}: {unit['file']} has {src.n_steps} steps, unit asks for {times}")
            if self.entry["geometry"] == "per_frame":
                self._per_frame(unit, w, src, sp, m, times)
            else:
                self._per_sample(unit, w, src, sp, m, times)
        finally:
            src.close()

    # shift_crash
    def _per_frame(self, unit, w, src, sp, m, times):
        if not src.static_points:
            raise ValueError(f"{self.name}: {unit['file']} has per-step Points; this converter expects static "
                             "reference Points + displacement")
        ref = src.points(0, 3).astype(np.float64)
        disp = [f for f in self.entry["fields"] if f in ("u_x", "u_y", "u_z")]
        if disp != ["u_x", "u_y", "u_z"]:
            raise ValueError(f"{self.name}: per_frame deformation needs fields u_x, u_y, u_z")
        if not self.notes["verify"].get("displacement_checked"):
            v0 = src.values(0, disp)
            u0 = float(max(np.abs(v0[f]).max() for f in disp))
            th = [src.values(t, ["thickness"])["thickness"] for t in (0, src.n_steps - 1)] \
                if "thickness" in self.entry["fields"] else None
            self.notes["verify"].update(
                displacement_checked=True, max_abs_u_t0=u0,
                points_static_reference=bool(src.static_points),
                thickness_varies=(None if th is None else float(np.abs(th[1] - th[0]).max())),
                first_checked_file=unit["file"])
        for t in times:
            vals = src.values(t)
            pts = (ref + np.stack([vals["u_x"], vals["u_y"], vals["u_z"]], 1).astype(np.float64)).astype(np.float32)
            if self._skip_nonfinite(sp, m, t, vals, pts):
                continue
            gid = w.add_geometry(pts)
            self.notes["n_geometries"] += 1
            w.add_point_item(sp, gid, vals, member=m, time=t, valid=self.valid(t),
                             tag=f"{Path(unit['file']).stem}_t{t}")
            self._wrote(len(pts))

    # team24
    def _per_sample(self, unit, w, src, sp, m, times):
        if not src.static_points:
            raise ValueError(f"{self.name}: {unit['file']} Points vary per step (registry: per_sample)")
        pts = src.points(0, 3)
        nd = _n_duplicates(pts)
        if nd:
            raise ValueError(f"{self.name}: {unit['file']} has {nd} duplicated points")
        gid = None
        for t in times:
            vals = src.values(t)
            if self._skip_nonfinite(sp, m, t, vals, pts):
                continue
            if gid is None:
                gid = w.add_geometry(pts)
                self.notes["n_geometries"] += 1
            w.add_point_item(sp, gid, vals, member=m, time=t, valid=self.valid(t),
                             tag=f"{Path(unit['file']).stem}_t{t}")
            self._wrote(len(pts))


# ──────────────────────────────────────────────────────────────────────────────
# cone2d: the design's ConeReference (ConeSource, dedup, split asserted identical) + non-finite handling
# ──────────────────────────────────────────────────────────────────────────────
class ConeConverter(ConeReference):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.notes.update(nonfinite=[], n_nonfinite_items=0, n_nonfinite_values=0, n_items_written=0,
                          n_geometries=0, n_points_written=0, verify={})

    _skip_nonfinite = _Base._skip_nonfinite
    _wrote = _Base._wrote

    def units(self):
        out = super().units()
        src = self._src()
        self.notes["verify"]["split_equals_ConeSource"] = True        # super().units() raises otherwise
        self.notes["verify"]["n_samples"] = int(len(src.sample_offsets) - 1)
        return out

    def process(self, unit, w):
        src = self._src()
        sp, s, k = unit["split"], unit["member"], unit["time"]
        i = self._index[sp][(s, k)]
        pts, vals = src.load_all(sp, i)
        if self._skip_nonfinite(sp, s, k, vals, pts):
            return
        gid = w.add_geometry(pts)
        self.notes["n_geometries"] += 1
        w.add_point_item(sp, gid, vals, member=s, time=k, valid=self.valid(k),
                         tag=f"sample{s}_step{k}_global{src.global_step(sp, i)}")
        self._wrote(len(pts))


_BY_NAME = {"cone2d": ConeConverter}


class Converter(ConverterBase):
    """Family entry point: dispatches to the dataset's converter class (cone2d -> ConeConverter; a directory
    source -> MultiFileConverter; a single file -> SingleFileConverter)."""

    def __new__(cls, entry, registry, *a, **k):
        if cls is Converter:
            sub = _BY_NAME.get(entry["name"]) or (MultiFileConverter if Path(entry["source"]).is_dir()
                                                  else SingleFileConverter)
            return sub(entry, registry, *a, **k)
        return super().__new__(cls)
