"""olbc_nc reader family: OLBC (Mousavi, Mishra, De Lorenzis, "Imposing Boundary Conditions on Neural Operators via
Learned Function Extensions", ICML 2026, arXiv:2602.04923) elasticity datasets -> joint POINT shards.

Data: Zenodo 10.5281/zenodo.18377370 (CC-BY-4.0), one record per dataset, each a directory with train.nc (8,448
samples) and test.nc (256). Every array is a variable-length (vlen) float64 object array indexed [sample, 0, comp]:
  coordinates            (S, 1, 2)  node x, y      (fixed mesh: OLBC metadata fix=True; checked for EVERY item)
  interior/solution      (S, 1, 2)  displacement u_x, u_y
  interior/cauchystress  (S, 1, 4)  sigma_xx, sigma_xy, sigma_yx, sigma_yy  (sigma_yx == sigma_xy, checked)
  interior/strain        (S, 1, 4)  (not converted: a derivative of u, as for seq2d_squarecloud)
Rows are read whole (`ds[i]`), never sliced inside the vlen arrays.

Registry entry:
  source    parent directory of the per-dataset directories
  variants  {k: <directory name>}: one or more OLBC datasets on the SAME mesh in one registry dataset;
            member = 100000 * k + local id, local id = sample index in train.nc, or test_offset + index in test.nc
  test_offset  (default 50000)
  field_map {shard field: "<group path>/<component>"}
  split     rule ranges over LOCAL ids (applied per variant): OLBC's train.py uses train.nc[0:n_train] for training,
            train.nc[n_train:n_train + n_valid] for validation and test.nc for testing (paper: 8192 / 256 / 256)
  special.nonfinite  skip_item (default): an item with any non-finite value in a converted field is skipped;
            invalidate_field: the item is kept and each field with non-finite values is marked INVALID for that item
            (valid = 0: no loss, metric or statistics; placeholder 0 stored). Both are counted per variant in notes
  special.record_absmax {fields: [...], threshold: t}: notes["absmax"] = raw max |value| over those fields for every
            item above t (member -> value) + a log10 histogram per split (input to a registry train_exclude rule)

Every variant must share one mesh: the first item's coordinates become the SHARED geometry geom/fixed.h5 and every
item's coordinates are compared to it bit for bit. Source files are copied to $TMPDIR/src/<variant>__<file> once per
task (vlen reads from Lustre are ~10x slower).
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import h5py
import numpy as np

from ariadne.joint.format import source_fingerprint
from ariadne.joint.run import ConverterBase, _copy

SPLIT_ORDER = ("train", "val", "test", "calib")
FILES = {"train.nc": "train", "test.nc": "test"}
MAX_NOTE_ROWS = 500
VAR_STRIDE = 100000


class Converter(ConverterBase):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.notes.update(nonfinite=[], n_nonfinite_items=0, n_nonfinite_values=0, n_items_written=0,
                          n_geometries=0, n_points_written=0, verify={}, per_variant={})
        e = self.entry
        self.variants = {int(k): str(v) for k, v in e["variants"].items()}
        self.test_offset = int(e.get("test_offset", 50000))
        self.map = {}
        for f in e["fields"]:
            g, c = str(e["field_map"][f]).rsplit("/", 1)
            self.map[f] = (g, int(c))
        self._h = {}
        self._pid = None
        self._fixed = None

    # ── files ────────────────────────────────────────────────────────────────
    def _raw(self, k, fname):
        return Path(self.entry["source"]) / self.variants[k] / fname

    def fingerprint(self):
        files = [f"{self.variants[k]}/{f}" for k in sorted(self.variants) for f in FILES]
        return source_fingerprint(self.entry["source"], files=files)

    def _file(self, k, fname):
        if self._pid != os.getpid():
            self._h, self._pid = {}, os.getpid()
        key = (k, fname)
        if key not in self._h:
            src = self._raw(k, fname)
            path = src
            if self.tmpdir:
                dst = Path(self.tmpdir) / "src" / f"{self.variants[k]}__{fname}"
                dst.parent.mkdir(parents=True, exist_ok=True)
                if not dst.exists() or dst.stat().st_size != src.stat().st_size:
                    t0 = time.time()
                    _copy(src, dst)
                    print(f"[olbc_nc] staged {src} -> {dst} in {time.time() - t0:.0f}s", flush=True)
                path = dst
            self._h[key] = h5py.File(path, "r")
        return self._h[key]

    def _locate(self, member):
        k, loc = divmod(int(member), VAR_STRIDE)
        if loc >= self.test_offset:
            return k, "test.nc", loc - self.test_offset
        return k, "train.nc", loc

    # ── units ────────────────────────────────────────────────────────────────
    def units(self):
        e = self.entry
        out = {s: [] for s in SPLIT_ORDER}
        lay = {}
        for k in sorted(self.variants):
            n = {}
            for fname in FILES:
                with h5py.File(self._raw(k, fname), "r") as h:
                    n[fname] = int(h["coordinates"].shape[0])
                    cnt = int(np.asarray(h.attrs["count"]).item()) if "count" in h.attrs else None
                    if cnt is not None and cnt != n[fname]:
                        raise ValueError(f"{self.name}: {self.variants[k]}/{fname} count attr {cnt} != {n[fname]}")
                    for f, (g, c) in self.map.items():
                        if h[g].shape[:2] != (n[fname], 1) or c >= h[g].shape[2]:
                            raise ValueError(f"{self.name}: {self.variants[k]}/{fname} {g} {h[g].shape} vs field {f}")
            if n["test.nc"] > self.test_offset:
                raise ValueError(f"{self.name}: test_offset {self.test_offset} too small")
            lay[self.variants[k]] = n
            ids = np.concatenate([np.arange(n["train.nc"]), self.test_offset + np.arange(n["test.nc"])])
            members = self.split_members(ids=ids)
            for sp, m in members.items():
                out[sp] += [dict(split=sp, member=int(VAR_STRIDE * k + x)) for x in m]
        self.notes["verify"]["layout"] = lay
        if "n_members" in e:
            tot = sum(v["train.nc"] + v["test.nc"] for v in lay.values())
            if tot != int(e["n_members"]):
                raise ValueError(f"{self.name}: {tot} samples != registry n_members {e['n_members']}")
        # locality order: split, then variant, then file, then index (members sort that way)
        return [u for sp in SPLIT_ORDER for u in sorted(out[sp], key=lambda u: u["member"])]

    # ── items ────────────────────────────────────────────────────────────────
    def _read(self, member):
        k, fname, i = self._locate(member)
        h = self._file(k, fname)
        xy = h["coordinates"][i]
        pts = np.stack([np.asarray(xy[0, d], dtype=np.float64) for d in range(2)], 1).astype(np.float32)
        rows, vals = {}, {}
        for f, (g, c) in self.map.items():
            if g not in rows:
                rows[g] = h[g][i]
            vals[f] = np.asarray(rows[g][0, c], dtype=np.float64)
        if "interior/cauchystress" in rows:          # symmetry check on the finite points
            r = rows["interior/cauchystress"]
            a, b = np.asarray(r[0, 1], np.float64), np.asarray(r[0, 2], np.float64)
            ok = np.isfinite(a) & np.isfinite(b)
            d = float(np.abs(a[ok] - b[ok]).max() / max(np.abs(a[ok]).max(), 1e-30)) if ok.any() else 0.0
            v = self.notes["verify"]
            v["max_rel_asym_sxy_syx"] = max(v.get("max_rel_asym_sxy_syx", 0.0), d)
        return k, pts, vals

    def _fixed_gid(self, w, pts):
        if self._fixed is None:
            nd = len(pts) - len(np.unique(pts, axis=0))
            if nd:
                raise ValueError(f"{self.name}: fixed mesh has {nd} duplicated points")
            gid = w.add_geometry(pts, key="fixed")
            self._fixed = (gid, pts.copy())
            self.notes["n_geometries"] += 1
            self.notes["verify"]["fixed_points"] = dict(n=int(len(pts)), lo=pts.min(0).tolist(),
                                                        hi=pts.max(0).tolist(), n_duplicates=int(nd))
        gid, ref = self._fixed
        if not np.array_equal(ref, pts):
            raise ValueError(f"{self.name}: item coordinates differ from the fixed mesh")
        return gid

    def process(self, unit, w):
        sp, m = unit["split"], int(unit["member"])
        k, pts, vals = self._read(m)
        pv = self.notes["per_variant"].setdefault(self.variants[k], dict(written={}, skipped_nonfinite={},
                                                                          invalidated_fields={}))
        valid = self.valid(-1)
        bad = {f: int((~np.isfinite(v)).sum()) for f, v in vals.items() if not np.isfinite(v).all()}
        if bad:
            self.notes["n_nonfinite_items"] += 1
            self.notes["n_nonfinite_values"] += int(sum(bad.values()))
            if len(self.notes["nonfinite"]) < MAX_NOTE_ROWS:
                self.notes["nonfinite"].append(dict(split=sp, member=m, counts=bad))
            policy = (self.entry.get("special") or {}).get("nonfinite", "skip_item")
            if policy == "skip_item":
                pv["skipped_nonfinite"][sp] = pv["skipped_nonfinite"].get(sp, 0) + 1
                print(f"[olbc_nc] SKIP non-finite item {sp} member {m}: {bad}", flush=True)
                return
            if policy != "invalidate_field":
                raise ValueError(f"{self.name}: unknown special.nonfinite {policy!r}")
            # the field is undefined at a few nodes: mark the (item, field) pair invalid (no loss, metric or
            # statistics); the stored values are a placeholder (non-finite -> 0) and never read
            for kf, f in enumerate(self.entry["fields"]):
                if f in bad:
                    valid[kf] = False
                    vals[f] = np.where(np.isfinite(vals[f]), vals[f], 0.0)
            pv["invalidated_fields"][sp] = pv["invalidated_fields"].get(sp, 0) + 1
        st = (self.entry.get("special") or {}).get("record_absmax")
        if st:                                       # raw max |field| over the finite values, for train_exclude rules
            amax = max(float(np.abs(vals[f][np.isfinite(vals[f])]).max()) for f in st["fields"])
            rec = self.notes.setdefault("absmax", dict(fields=list(st["fields"]), threshold=float(st["threshold"]),
                                                       above={}, hist={}))
            if amax > float(st["threshold"]):
                rec["above"][str(m)] = amax
            b = str(int(np.floor(np.log10(max(amax, 1e-30)))))
            rec["hist"].setdefault(sp, {})
            rec["hist"][sp][b] = rec["hist"][sp].get(b, 0) + 1
        gid = self._fixed_gid(w, pts)
        _, fname, i = self._locate(m)
        w.add_point_item(sp, gid, vals, member=m, time=-1, valid=valid,
                         tag=f"{self.variants[k]}_{fname[:-3]}{i}")
        pv["written"][sp] = pv["written"].get(sp, 0) + 1
        self.notes["n_items_written"] += 1
        self.notes["n_points_written"] += int(len(pts))
