"""shapes reader family (19 Oct 2026): public 3D shape datasets (ABC, Thingi10K, Google Scanned Objects) -> joint
POINT shards of surface samples with exact outward face normals, for Ariadne's geometry tokenizer (level-set route).

Pipeline: scripts/joint/shapes_download.sh (raw archives) -> scripts/joint/shapes_index.py (stage 1: every mesh
checked, one record per shape) -> scripts/joint/shapes_plan.py (stage 2: dedup, split groups ->
ariadne/joint/index/<dataset>/shapes.json.gz) -> this converter (python -m ariadne.joint.run convert, with
JOINT_REGISTRY=ariadne/joint/registry_new_shapes.yaml) -> finalize.

Registry entry keys used here: index (path relative to ariadne/joint/index), split (seeded_groups over the index's
`group`), special.variants (sampling items per shape, see below), special.normals_fields.
Ids = the kept, deduplicated shape ids (ABC model id, Thingi10K file id, GSO position in the sorted model names);
units in the index order (ABC archive order). One unit = one shape: the mesh is re-loaded and re-checked with
shape_mesh.check_mesh (same seed as stage 1: same verdict, same orientation), then per variant k
  sample = shape_mesh.sample_shape(V, F, n_target, mode, rng([seed, member, k, 5]), ...)
  geometry = the sample points (float32) in the normalised frame (bbox centre 0, longest bbox side 1): LOCAL
  item       values = the outward unit face normal at every point (fields nx, ny, nz), member = shape id,
             time = k, tag = "<member>_v<k>_<mode>_L<level>"
special.variants (all draws seeded by (seed, member)):
  items        {split: items per shape}; the levels of one shape's items are distinct draws
  levels       {L: probability}: n_target = clip(round(area * L^2), n_min, n_max) (area of the normalised mesh), so
               the spacing is ~0.85 / L for every shape (iso); coarse levels give thin parts / tight bends of few
               spacings
  modes        {iso | aniso | adapt: probability}; aniso_ar [lo, hi] log-uniform, aniso_axis_p (principal axes,
               longest first); adapt_R, adapt_g, adapt_theta [lo, hi] uniform; adapt_budget (points <= budget x
               n_target)
Sidecar: <root>/<dataset>/items/part_tNNN.jsonl, one line per item (sampling parameters, point count, Poisson
radius, the shape's licence where it has one). Rotations are NOT stored: the trainer applies them.
"""
from __future__ import annotations

import gzip
import json
import os
import time
from pathlib import Path

import numpy as np

from ariadne.joint.converters import shape_mesh as SM
from ariadne.joint.converters import shape_sources as SS
from ariadne.joint.format import source_fingerprint
from ariadne.joint.run import ConverterBase, _task_chunk

INDEX_ROOT = Path(__file__).resolve().parents[1] / "index"


def load_index(entry):
    p = INDEX_ROOT / entry["index"]
    with gzip.open(p, "rt") as f:
        return json.load(f)


def draw_variants(spec, member, split, area):
    """-> list of variant dicts for one shape (deterministic in (seed, member))."""
    rng = np.random.default_rng([int(spec.get("seed", 0)), int(member), 17])
    n_items = int((spec.get("items") or {}).get(split, 1))
    lv = sorted(int(k) for k in spec["levels"])
    p = np.array([float(spec["levels"][k] if k in spec["levels"] else spec["levels"][str(k)]) for k in lv])
    p = p / p.sum()
    levels = rng.choice(lv, size=min(n_items, len(lv)), replace=False, p=p).tolist()
    modes = list(spec["modes"])
    pm = np.array([float(spec["modes"][m]) for m in modes])
    pm = pm / pm.sum()
    out = []
    for L in levels:
        mode = str(rng.choice(modes, p=pm))
        v = dict(level=int(L), mode=mode,
                 n_target=int(np.clip(round(area * L * L), int(spec.get("n_min", 1024)), int(spec.get("n_max", 65536)))))
        if mode == "aniso":
            lo, hi = spec.get("aniso_ar", [2.0, 10.0])
            v["ar"] = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
            ap = np.asarray(spec.get("aniso_axis_p", [0.5, 0.25, 0.25]), np.float64)
            v["axis"] = int(rng.choice(3, p=ap / ap.sum()))
        elif mode == "adapt":
            for k, d in (("R", [2.0, 4.0]), ("g", [0.2, 0.4]), ("theta", [0.15, 0.3])):
                lo, hi = spec.get(f"adapt_{k}", d)
                v[k] = float(rng.uniform(lo, hi))
            v["budget"] = float(spec.get("adapt_budget", 1.5))
        out.append(v)
    return out


class Converter(ConverterBase):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        e = self.entry
        self.ds = e["special"]["shape_dataset"]
        self.index = load_index(e)
        self.spec = e["special"]["variants"]
        self.notes.update(index=e["index"], index_created=self.index.get("created"), n_index_shapes=len(self.index["shapes"]),
                          mismatches=[], n_items_written=0, n_points_written=0)
        self._units, self._pos, self._raw, self._side, self._meta = None, None, None, None, None

    def fingerprint(self):
        src = Path(self.entry["source"])
        files = sorted(str(p.relative_to(src)) for p in src.iterdir() if p.is_file()) if src.is_dir() else None
        return source_fingerprint(src, files=files)

    def units(self):
        if self._units is not None:
            return self._units
        sh = self.index["shapes"]
        ids = np.array([s["member"] for s in sh], np.int64)
        order = np.argsort(ids, kind="stable")
        groups = np.array([s["group"] for s in sh], np.int64)
        sp = self.split_members(ids=ids[order], keys=groups[order])
        split_of = {int(m): s for s, ms in sp.items() for m in ms}
        units = []
        for s in sh:                                                    # index order = archive locality order
            m = int(s["member"])
            if m not in split_of:
                continue
            u = dict(split=split_of[m], member=m, key=s["key"], chunk=s["chunk"],
                     variants=draw_variants(self.spec, m, split_of[m], s["area"]))
            if s.get("licence"):
                u["licence"] = s["licence"]
            units.append(u)
        self._units = units
        self._pos = {u["member"]: i for i, u in enumerate(units)}
        return units

    def _prepare(self, unit, w):
        if self._raw is None:
            tmp = Path(self.tmpdir or "/tmp") / f"shapes_{self.name}_t{w.task:03d}_{os.getpid()}"
            self._raw = SS.Raw(self.ds, tmp)
            if self.ds == "thingi10k":
                self._meta = SS.thingi_meta()
        if unit["key"] in self._raw.have or self.ds == "gso":
            return
        units = self.units()
        lo, hi = _task_chunk(len(units), w.task, w.n_tasks)
        i = self._pos[unit["member"]]
        batch = [u for u in units[max(i, lo):max(hi, i + 1)] if u["chunk"] == unit["chunk"]]
        self._raw.prepare(batch)

    def _sidecar(self, w):
        if self._side is None:
            d = w.dir / "items"
            d.mkdir(parents=True, exist_ok=True)
            self._side = open(d / f"part_t{w.task:03d}.jsonl", "w")
        return self._side

    def process(self, unit, w):
        self._prepare(unit, w)
        m = dict(member=unit["member"], key=unit["key"], chunk=unit["chunk"])
        rec, mesh = SS.check_member(self.ds, m, self._raw, self._meta)
        self._raw.release(m)
        if mesh is None:
            if len(self.notes["mismatches"]) < 200:
                self.notes["mismatches"].append(dict(member=unit["member"], status=rec.get("status"),
                                                     error=rec.get("error")))
            return
        V, F = mesh
        side = self._sidecar(w)
        seed = int(self.spec.get("seed", 0))
        for k, v in enumerate(unit["variants"]):
            t0 = time.time()
            kw = {}
            if v["mode"] == "aniso":
                kw = dict(ar=v["ar"], axis=v["axis"])
            elif v["mode"] == "adapt":
                kw = dict(R=v["R"], g=v["g"], theta=v["theta"], adapt_budget=v["budget"],
                          sharp_deg=self.spec.get("adapt_sharp_deg", 40.0))
            s = SM.sample_shape(V, F, v["n_target"], v["mode"], np.random.default_rng([seed, unit["member"], k, 5]),
                                n_cap=int(self.spec.get("n_max", 65536)), **kw)
            gid = w.add_geometry(s["points"].astype(np.float32))
            tag = f"{unit['member']}_v{k}_{v['mode']}_L{v['level']}"
            w.add_point_item(unit["split"], gid, s["normals"], unit["member"], time=k, tag=tag)
            info = dict(member=unit["member"], variant=k, split=unit["split"], tag=tag, **v,
                        n=s["info"]["n"], r=s["info"].get("r"), area=rec["area"], closed=rec.get("closed"),
                        n_components=rec.get("n_components"), seconds=round(time.time() - t0, 3))
            for key_ in ("direction", "n_sharp_edges", "base_scaled", "sharp_deg"):
                if key_ in s["info"]:
                    info[key_] = s["info"][key_]
            if unit.get("licence"):
                info["licence"] = unit["licence"]
            side.write(json.dumps(info) + "\n")
            self.notes["n_items_written"] += 1
            self.notes["n_points_written"] += int(s["info"]["n"])
        side.flush()
