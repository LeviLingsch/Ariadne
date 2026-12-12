"""grid_nc with opt-in source checks for the public grid datasets (16 Oct 2026): pdebench_cns2d, gencfd_tg3d,
gencfd_cloudshock3d, well_tgc64 (registry_new_grids.yaml, `converter: ariadne.joint.converters.grid_nc_public:Converter`).

Reads and writes exactly like grid_nc (subclass; grid_nc itself and its datasets are unchanged). Opt-in registry keys:

  split.well_codes  {registry split: Well split name}, e.g. {train: train, val: valid, test: test}
      For a The Well file (converted to (member, time, x, y, z) with its own `split` variable) used as a role: train
      dataset through a `ranges` rule. Before any unit is planned, every registry split s with a range [a, b) must hold
      exactly the members whose decoded split code is well_codes[s] (code names from the `convention` attribute).
      A contradiction stops the conversion; the answer goes to notes["well_split_check"].
  source_coords     list of 1-D coordinate variables to record (length, first, last) in notes["source_coords"],
      e.g. PDEBench's t-coordinate (22 values for 21 stored frames) and x-/y-coordinate.
  member_params     list of per-member variables (The Well simulation parameters) whose per-split value counts go to
      notes["member_params"] (checks that every parameter combination is in every split).
  member_coord: positions
      The file's `member` coordinate is NOT arange(n) (GenCFD cloud-shock: original run ids 0..9999 with the 23
      corrupted runs removed). grid_nc refuses such files; with this key the member ids are the file POSITIONS
      0..n-1 (what the reader indexes), the coordinate must be sorted and unique, and the position -> run-id gaps go
      to notes["member_coord"].
  member_coord: permutation
      (3 Dec 2026) The Well files in lab-data were rewritten on 23 Nov 2026 (MHD_64_3D.nc,
      turbulence_gravity_cooling_3D.nc, root attribute `cameleon_member_order`): train / val members reordered on
      disk, test members in place, and the `member` coordinate holds each position's ORIGINAL member index (a
      permutation of 0..n-1). With this key the member ids are the coordinate values: unit member m is read from the
      file position holding m, and the split codes and member_params are taken in id order, so ids, splits, calib
      draws and items are those of the original order. notes["member_coord"] records how many members moved.
      Only for files without static fields. A file whose coordinate is arange(n) converts exactly as without the key.
"""
from __future__ import annotations

import numpy as np

from ariadne.joint.converters import grid_nc


class _HideMember:
    """h5py.File view without the `member` variable (grid_nc's arange check is replaced by member_coord: positions)."""

    def __init__(self, h):
        self._h = h

    def __contains__(self, k):
        return k != "member" and k in self._h

    def __getitem__(self, k):
        return self._h[k]


class Converter(grid_nc.Converter):
    _pos = None          # member_coord: permutation -> pos[id] = file position of member id

    def _read_times(self, ds, m, ts):
        return grid_nc.Converter._read_times(ds, m if self._pos is None else int(self._pos[m]), ts)

    def _codes(self, n_mem):
        names = super()._codes(n_mem)
        return names if self._pos is None else names[self._pos]

    def _check_source(self):
        e = self.entry
        h = self._h()
        if e.get("member_coord") == "permutation":
            if e.get("static_fields"):
                raise NotImplementedError(f"{self.name}: member_coord: permutation with static fields")
            mid = np.asarray(h["member"][()]).astype(np.int64)
            n = len(mid)
            if not np.array_equal(np.sort(mid), np.arange(n)):
                raise ValueError(f"{self.name}: member coordinate is not a permutation of arange({n})")
            pos = np.empty(n, np.int64)
            pos[mid] = np.arange(n)
            moved = np.flatnonzero(mid != np.arange(n))
            attr = h.attrs.get("cameleon_member_order", b"")
            attr = attr.decode() if isinstance(attr, bytes) else str(attr)
            self.notes["member_coord"] = dict(ids="member coordinate values (original order); reads at pos[id]",
                                              n=int(n), n_moved=int(len(moved)),
                                              moved_positions=[int(moved.min()), int(moved.max())] if len(moved) else None,
                                              order_attr=attr[:400])
            self._pos = pos
            self._handle = _HideMember(h)
            try:
                out = super()._check_source()
            finally:
                self._handle = h
        elif e.get("member_coord") == "positions":
            mid = np.asarray(h["member"][()])
            if len(mid) > 1 and not (np.diff(mid) > 0).all():
                raise ValueError(f"{self.name}: member coordinate is not sorted and unique")
            gaps = np.setdiff1d(np.arange(int(mid.min()), int(mid.max()) + 1), mid)
            self.notes["member_coord"] = dict(ids="file positions 0..n-1", n=int(len(mid)), coord_first=int(mid[0]),
                                              coord_last=int(mid[-1]), n_missing_coord_ids=int(len(gaps)),
                                              missing_coord_ids=gaps.tolist()[:200])
            self._handle = _HideMember(h)
            try:
                out = super()._check_source()
            finally:
                self._handle = h
        else:
            out = super()._check_source()
        coords = {}
        for c in e.get("source_coords") or []:
            v = np.asarray(h[c][()])
            coords[c] = dict(n=int(v.size), first=float(v.flat[0]), last=float(v.flat[-1]))
        if coords:
            self.notes["source_coords"] = coords
        return out

    def _well_split_check(self, n_mem):
        """Registry ranges == The Well's own split variable, member by member (raises on any difference)."""
        sp = self.entry["split"]
        want = sp["well_codes"]
        if sp["rule"] != "ranges":
            raise ValueError(f"{self.name}: split.well_codes needs rule 'ranges' (got {sp['rule']})")
        names = self._codes(n_mem)                       # per-member Well split names (convention attribute)
        rep = {}
        for s, wname in want.items():
            lo, hi = (int(v) for v in sp[s])
            in_range = np.zeros(n_mem, bool)
            in_range[lo:hi] = True
            coded = names == wname
            if not np.array_equal(in_range, coded):
                bad = np.flatnonzero(in_range != coded)
                raise ValueError(f"{self.name}: registry {s} = [{lo}, {hi}) differs from The Well's '{wname}' members "
                                 f"at {len(bad)} members (first {bad[:5].tolist()})")
            rep[s] = dict(range=[lo, hi], well_split=wname, n=int(coded.sum()))
        self.notes["well_split_check"] = dict(ok=True, splits=rep)

    def _member_params(self, members):
        h = self._h()
        out = {}
        for p in self.entry.get("member_params") or []:
            v = np.asarray(h[p][()])
            if self._pos is not None:
                v = v[self._pos]                          # id order
            out[p] = {s: {f"{x:g}": int(c) for x, c in zip(*np.unique(v[np.asarray(m, int)], return_counts=True))}
                      for s, m in members.items()}
        if out:
            self.notes["member_params"] = out

    def units(self):
        n_mem, _ = self._check_source()
        if (self.entry["split"] or {}).get("well_codes"):
            self._well_split_check(n_mem)
        out = super().units()
        if self.entry.get("member_params"):
            members = {}
            for u in out:
                members.setdefault(u["split"], []).append(u["member"])
            self._member_params(members)
        return out
