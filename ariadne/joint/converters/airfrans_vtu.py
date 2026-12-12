"""airfrans_vtu reader family: AirfRANS (Bonnet et al., NeurIPS 2022 Datasets & Benchmarks) -> joint POINT shards.

Data: https://data.isir.upmc.fr/extrality/NeurIPS_2022/Dataset.zip (ODbL), unpacked to <source>/:
  manifest.json                       task splits: full_train (800) / full_test (200), scarce_*, reynolds_*, aoa_*
  <name>/<name>_internal.vtu          2D incompressible RANS (OpenFOAM simpleFoam, k-omega SST) on the adapted
                                      unstructured mesh, ~180k nodes, already cropped by AirfRANS to about
                                      [-2, 4] x [-1.5, 1.5] chords; a one-cell-thick slice (z = 0.5 for every node)
                                      point data: U (3, U_z = 0), p (kinematic, p / rho), nut, implicit_distance
  <name>/<name>_aerofoil.vtp, _freestream.vtp   (not converted)
  name = airFoil2D_SST_<U_inf>_<AoA>_<NACA 4- or 5-digit parameters>

Ids: the sorted simulation names of the selected manifest task (train + test lists) -> 0..n-1 (sorted order is the
id; the item tag is the simulation name, so ids map back without this table). Split (registry rule
official_or_seeded): test = the task's *_test list, val = `val_from_train: {n, seed}` names drawn from *_train with
default_rng(seed), train = the rest of *_train.

Per item: node (x, y) (z dropped after checking it is constant), fields from point data per registry field_map
"<array>[/<component>]"; |U_z| is checked to be ~0. One LOCAL geometry per simulation (the mesh is adapted per case).
The airfoil is a hole in the point set (no node inside the body). Non-finite rows: item skipped and counted.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from ariadne.joint.format import source_fingerprint
from ariadne.joint.run import ConverterBase

SPLIT_ORDER = ("train", "val", "test", "calib")
MAX_NOTE_ROWS = 500


def read_internal(path, arrays):
    """-> (points (N, 3) float64, {array: (N,) or (N, C) float64}) via vtkXMLUnstructuredGridReader."""
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy
    r = vtk.vtkXMLUnstructuredGridReader()
    r.SetFileName(str(path))
    r.Update()
    g = r.GetOutput()
    pts = vtk_to_numpy(g.GetPoints().GetData()).astype(np.float64)
    pd = g.GetPointData()
    out = {}
    for a in arrays:
        arr = pd.GetArray(a)
        if arr is None:
            raise KeyError(f"{path}: no point array {a!r}")
        out[a] = vtk_to_numpy(arr).astype(np.float64)
    return pts, out


class Converter(ConverterBase):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.notes.update(nonfinite=[], n_nonfinite_items=0, n_nonfinite_values=0, n_items_written=0,
                          n_geometries=0, n_points_written=0, verify={})
        e = self.entry
        self.map = {}
        for f in e["fields"]:
            s = str(e["field_map"][f])
            arr, comp = (s.rsplit("/", 1) + [None])[:2] if "/" in s else (s, None)
            self.map[f] = (arr, None if comp is None else int(comp))
        self.task = str(e["split"].get("task", "full"))

    def _manifest(self):
        if getattr(self, "_man", None) is None:
            self._man = json.loads((Path(self.source) / "manifest.json").read_text())
        return self._man

    def _names(self):
        if getattr(self, "_nm", None) is None:
            m = self._manifest()
            tr, te = m[f"{self.task}_train"], m[f"{self.task}_test"]
            if set(tr) & set(te):
                raise ValueError(f"{self.name}: manifest {self.task}_train and _test overlap")
            self._nm = sorted(tr + te)
        return self._nm

    def fingerprint(self):
        files = ["manifest.json"] + [f"{n}/{n}_internal.vtu" for n in self._names()]
        return source_fingerprint(self.source, files=files)

    def units(self):
        e, m = self.entry, self._manifest()
        names = self._names()
        idx = {n: i for i, n in enumerate(names)}
        tr = sorted(idx[n] for n in m[f"{self.task}_train"])
        te = sorted(idx[n] for n in m[f"{self.task}_test"])
        vs = e["split"].get("val_from_train") or {}
        nv = int(vs.get("n", 0))
        va = sorted(np.random.default_rng(int(vs.get("seed", 0))).choice(tr, size=nv, replace=False).tolist()) \
            if nv else []
        off = {"train": sorted(set(tr) - set(va)), "val": va, "test": te}
        members = self.split_members(ids=np.arange(len(names)), official=off)
        missing = [n for n in names if not (Path(self.source) / n / f"{n}_internal.vtu").is_file()]
        if missing:
            raise FileNotFoundError(f"{self.name}: {len(missing)} internal.vtu missing, e.g. {missing[:3]}")
        self.notes["verify"]["manifest"] = {k: len(v) for k, v in m.items()}
        self.notes["verify"]["task"] = self.task
        self.notes["verify"]["n_ids"] = len(names)
        self.notes["verify"]["val_names"] = [names[i] for i in va]
        out = []
        for sp in SPLIT_ORDER:
            for i in members.get(sp, []):
                out.append(dict(split=sp, member=int(i), name=names[int(i)]))
        return out

    def process(self, unit, w):
        sp, m, name = unit["split"], int(unit["member"]), unit["name"]
        arrays = sorted({a for a, _ in self.map.values()} | {"U"})
        P, A = read_internal(Path(self.source) / name / f"{name}_internal.vtu", arrays)
        z = np.unique(P[:, 2])
        if len(z) != 1:
            raise ValueError(f"{self.name}: {name} z not constant ({len(z)} values)")
        uz = float(np.abs(A["U"][:, 2]).max()) if A["U"].ndim == 2 and A["U"].shape[1] == 3 else 0.0
        v = self.notes["verify"]
        v["max_abs_Uz"] = max(v.get("max_abs_Uz", 0.0), uz)
        if uz > 1e-6:
            raise ValueError(f"{self.name}: {name} |U_z| max {uz} (expected 2D flow)")
        pts = np.ascontiguousarray(P[:, :2], dtype=np.float32)
        vals = {}
        for f, (a, c) in self.map.items():
            x = A[a] if c is None else A[a][:, c]
            vals[f] = np.ascontiguousarray(x, dtype=np.float64)
        bad = {f: int((~np.isfinite(x)).sum()) for f, x in vals.items() if not np.isfinite(x).all()}
        if not np.isfinite(pts).all():
            bad["points"] = int((~np.isfinite(pts)).sum())
        if bad:
            self.notes["n_nonfinite_items"] += 1
            self.notes["n_nonfinite_values"] += int(sum(bad.values()))
            if len(self.notes["nonfinite"]) < MAX_NOTE_ROWS:
                self.notes["nonfinite"].append(dict(split=sp, member=m, name=name, counts=bad))
            print(f"[airfrans_vtu] SKIP non-finite item {sp} {name}: {bad}", flush=True)
            return
        pv = pts.view(np.dtype((np.void, 8))).ravel()
        nd = int(len(pv) - len(np.unique(pv)))
        if nd:
            raise ValueError(f"{self.name}: {name} has {nd} duplicated (float32) points")
        npts = v.setdefault("n_points", dict(min=None, max=None))
        npts["min"] = len(pts) if npts["min"] is None else min(npts["min"], len(pts))
        npts["max"] = len(pts) if npts["max"] is None else max(npts["max"], len(pts))
        gid = w.add_geometry(pts)
        self.notes["n_geometries"] += 1
        w.add_point_item(sp, gid, vals, member=m, time=-1, valid=self.valid(-1), tag=name)
        self.notes["n_items_written"] += 1
        self.notes["n_points_written"] += int(len(pts))
