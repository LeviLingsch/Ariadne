"""Reference converters: worked examples of the converter contract (ariadne/joint/run.py), used by
scripts/joint/test_joint_format.py. The reader-family agents own grid_nc.py / vtkhdf.py / h5_schema.py / vtu.py
and may import or copy these.

  GridNCReference   any (member, time, x, y[, z]) NetCDF grid with the split rules ranges / random_perm /
                    contiguous_train / last_n, optional static (member, x, y[, z]) fields, valid_rules and
                    special.drop_all_zero_frames. One unit = (split, member, [times]).
  ConeReference     CEU_2D_Cone through pointcloud_patches.ConeSource (dedup, step >= 1, SampleOffsets), split
                    asserted identical to ConeSource.samples. One unit = (split, sample, step); one LOCAL
                    geometry per step (the mesh re-adapts).
"""
from __future__ import annotations

import h5py
import numpy as np

from ariadne.dataloader.pointcloud_patches import ConeSource
from ariadne.joint.registry import resolve_split
from ariadne.joint.run import ConverterBase


class GridNCReference(ConverterBase):
    def _shape(self):
        with h5py.File(self.source, "r") as h:
            return h[self.entry["fields"][0]].shape

    def units(self):
        shp = self._shape()
        n_mem, n_t = int(shp[0]), int(shp[1])
        if tuple(shp[2:]) != tuple(self.entry["grid_shape"]):
            raise ValueError(f"{self.name}: grid {shp[2:]} != registry {self.entry['grid_shape']}")
        if "n_members" in self.entry and int(self.entry["n_members"]) != n_mem:
            raise ValueError(f"{self.name}: {n_mem} members != registry {self.entry['n_members']}")
        members = self.split_members(ids=np.arange(n_mem))
        out = []
        for sp in ("train", "val", "test", "calib"):
            if sp not in members:
                continue
            ts = self.times(sp, n_t)
            out += [dict(split=sp, member=int(m), times=ts) for m in members[sp]]
        return out

    def _h(self):
        if getattr(self, "_handle", None) is None:
            self._handle = h5py.File(self.source, "r")
        return self._handle

    def process(self, unit, w):
        h = self._h()
        m = unit["member"]
        fields, sfields = self.entry["fields"], self.entry.get("static_fields") or []
        static = np.stack([h[f][m] for f in sfields]).astype(np.float32) if sfields else None
        drop0 = bool((self.entry.get("special") or {}).get("drop_all_zero_frames"))
        for t in unit["times"]:
            x = np.stack([h[f][m, t] for f in fields]).astype(np.float32)
            if drop0 and not np.any(x):
                continue
            w.add_grid_item(unit["split"], x, member=m, time=t, static=static, valid=self.valid(t))


class ConeReference(ConverterBase):
    def _src(self):
        if getattr(self, "_cone", None) is None:
            sp = self.entry["split"]
            self._cone = ConeSource(path=self.source, fields=self.entry["fields"],
                                    n_train=sp["train"][1] - sp["train"][0], n_val=sp["val"][1] - sp["val"][0],
                                    dedup=True, dedup_tol=float(self.entry["special"]["dedup"]["tol"]))
            self._index = {sp_: {(int(s), int(k)): i for i, (s, k) in enumerate(self._cone._items[sp_])}
                           for sp_ in ("train", "val", "test")}
        return self._cone

    def units(self):
        src = self._src()
        n_s = len(src.sample_offsets) - 1
        full = resolve_split(self.entry, ids=np.arange(n_s))
        for s in ("train", "val", "test"):                      # reproduce the ConeSource split exactly
            if not np.array_equal(np.sort(src.samples[s]), full[s]):
                raise ValueError(f"cone split {s} differs from ConeSource")
        members = self.split_members(ids=np.arange(n_s))
        so = src.sample_offsets
        skip = set(self.entry["special"].get("skip_steps", [0]))
        out = []
        for sp in ("train", "val", "test"):
            for s in members[sp]:
                n_steps = int(so[s + 1] - so[s])
                for k in self.times(sp, n_steps):
                    if k not in skip:
                        out.append(dict(split=sp, member=int(s), time=int(k)))
        return out

    def process(self, unit, w):
        src = self._src()
        sp, s, k = unit["split"], unit["member"], unit["time"]
        i = self._index[sp][(s, k)]
        pts, vals = src.load_all(sp, i)
        gid = w.add_geometry(pts)                                  # per-step LOCAL geometry
        w.add_point_item(sp, gid, vals, member=s, time=k, valid=self.valid(k),
                         tag=f"sample{s}_step{k}_global{src.global_step(sp, i)}")
