"""h5_schema reader family: one-case-per-file HDF5 (the "unified" geometry/surface/volume schema and NASA-CRM's
flat layout) -> joint POINT shards.

Datasets (registry reader: h5_schema), one reader with a per-dataset map (registry `point_paths` + `field_map`,
defaults in LAYOUTS below):

  nasa_crm        unstruct_data/nasa_crm/{train,test}/*.h5, flat layout (CoordinateX/Y/Z, PressureCoefficient,
                  cfx, cfy, cfz). 454,404 pts per file but NOT one geometry (control surfaces / HTP deflect per case:
                  149 distinct coordinate sets) -> per-sample geometry. Split = NASACRMSource(root).files exactly
                  (sorted train/ minus its last 10 -> train, those 10 -> val, sorted test/ -> test).
                  member = position in sorted(train/) + sorted(test/) (0..148); tag = file stem.
  naca2412        synthetic/CEU_2D_NACA2412/naca2412_<perturb>_<mach*100>_<aoa*100>.h5 (409,104 files, 500 shapes
                  x 28 Mach x 30 AoA, 1-based perturb ids). Volume vertices (x, y); z is checked == 0. Split by
                  shape (value_ranges on the perturb id), then per-shape condition subsampling
                  (subsample.<split>.conditions: n_per_member / lattice). member = perturb*10^7 + mach*10^4 + aoa.
  drivaernet      synthetic/external/DrivAerNet++/drivaernet_<design>.h5 (8,127 cars). Surface group only.
                  Official DrivAerNet++ design-id lists (github Mohamedelrefaie/DrivAerNet train_val_test_splits,
                  copied to ariadne/joint/index/drivaernet/). member = position in the sorted file stems.
  superwing       synthetic/external/SuperWing/superwing_<sample>.h5 (28,856). Surface group only (32,768 pts).
                  Split grouped by the file attribute wing_shape_idx (index file built once:
                  `python -m ariadne.joint.converters.h5_schema index --dataset superwing`). member = sample id.
  shift_pump      (held-out) Luminary-SHIFT-Pump/luminary_pump_sample_<id>.h5, surface group only
                  (pressure + wall shear stress; the rotating-frame velocity is skipped). member = sample id.
  team7_cc        synthetic/MAX_3D_TEAM7_CC/team7_<id>.h5, volume cell centres, B_real/B_imag. member = id.
  team13_cc       synthetic/MAX_3D_TEAM13_CC/team13_<id>.h5, B_real (B_imag is identically zero: checked per file,
                  special.check_zero). Both TEAM sets: 100 meshes (mesh = f(id mod 100)) x 100 parameter blocks.

Public surface / volume sets (added 16 Oct 2026; registry_new_surfvol.yaml). Entries of one source share the units
code through the registry key `unit_family` (default: the dataset name):
  emmi_wing_surf / emmi_wing_vol   synthetic/external/Emmi-Wing/emmi_wing_run_<id>.h5 (29,452 runs). Official
                  train / val / test of github.com/Emmi-AI/Emmi-Wing src/datasplits.py (WingParametricSplitIDs, copied
                  to index/emmi_wing/official_split.json; the OOD sets test_extrapol / test_interpol are never used),
                  minus HF erroneous_cases.npy (registry split.exclude). member = run id.
  hiliftaeroml_surf / hiliftaeroml_vol   synthetic/external/HiLiftAeroML/hiliftaeroml_geo_LHC<g>_AoA_<a>.h5 (1,800
                  cases, ~23 GB each, rows stored SHUFFLED). Split = the HF splits/manifest.json family
                  `split.family` (index/hiliftaeroml/manifest.json): `geometry` puts all 10 AoA of a geometry in one
                  split. member = 1000 * g + a.
  superwing_vol   unit_family superwing: the SAME design-grouped split as the superwing surface entry.
  drivaerml_surf / drivaerml_vol   (held-out) synthetic/external/DrivAerML/drivaerml_run_<N>.h5 (484 runs). test =
                  the HF splits/manifest.json `<family>_test`; calib = split.calib.n seeded draws from
                  `<family>_train` (index/drivaerml/manifest.json). member = run number.

Luminary SHIFT sets (added 16 Oct 2026; registry_new_shift.yaml):
  shift_suv_surf / shift_suv_vol   unit_family shift_suv. Four campaign directories (registry `variants`
                  {code: directory}, files listed inside each; the file names are `<directory>/<file>`), e.g.
                  synthetic/external/Luminary-SHIFT-SUV-full-estate/luminary_suv_full_estate_run_<00001>.h5.
                  member = VARIANT_STRIDE * variant code + run number; the split is grouped by the run number
                  (registry split.group_by: run; seeded_groups), so all campaigns of one run fall in one split.
  shift_battery_vol   unit_family shift_battery. Luminary-SHIFT-Battery/luminary_battery_shift_battery_<hex8>.h5
                  (1,314). member = int(hex8, 16); split grouped by the geometry (the six geometry parameters of the
                  root attributes, index/shift_battery/attrs.json.gz, built once with
                  `python -m ariadne.joint.converters.h5_schema index --dataset shift_battery_vol`).

Opt-in point subsampling (registry `subsample.points`; entries without it are read exactly as before):
  {n, mode: prefix}           the first n rows. Only valid for sources whose rows are stored in random order: the
                              file attribute point_order must be "shuffled" (checked per file). Reads ~n rows only.
  {n, mode: random, seed: s}  n rows drawn without replacement by default_rng([s, zlib.crc32(file stem)]), sorted
                              (stored order kept). Reads the whole arrays (a spatially ordered source needs that).
  The pool excludes, and the item's notes count: rows with a non-finite coordinate or value (> 1% raises), rows
  where every field of special.drop_zero_rows is exactly 0 (HiLiftAeroML zero-filled placeholder rows), rows outside
  special.crop {lo: [...], hi: [...]} (an axis-aligned box in source coordinates). An item whose pool holds fewer than
  n rows keeps the whole pool.

Geometry: registry `geometry` fixed -> SHARED geom/fixed.h5 (8 phases), and every item's points are compared to
it (a mismatch raises: the registry would be wrong); special.share_geometry: content -> one SHARED geom/g<md5>.h5
per DISTINCT point set (TEAM7/13); otherwise (per_sample) one LOCAL geometry per item.

Small files (< SMALL_FILE_MB) are read with ONE sequential read into memory (h5py on a BytesIO) instead of many
small chunk reads on Lustre; large files read only the datasets needed (all contiguous in these files).

Non-finite values / points: the item is SKIPPED and recorded in notes["nonfinite"] (never silently).
Answers to the registry `verify` list go to notes["verify"] (part manifests).

CLI (run inside a job for the directory-heavy datasets):
  python -m ariadne.joint.converters.h5_schema index   --dataset superwing|naca2412   # build the index file
  python -m ariadne.joint.converters.h5_schema inspect --dataset D --n 20 --out report.json
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import re
import sys
import time as _time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np

from ariadne.joint.format import source_fingerprint, write_json_atomic
from ariadne.joint.registry import resolve_split, subsample_members
from ariadne.joint.run import ConverterBase

SPLIT_ORDER = ("train", "val", "test", "calib")
MAX_NOTE_ROWS = 500
SMALL_FILE_MB = 64
INDEX_DIR = Path(__file__).resolve().parent.parent / "index"

_S = "geometry/surface_points_"
_V = "geometry/volume_points_"
LAYOUTS = {
    "nasa_crm": dict(point_paths=["CoordinateX", "CoordinateY", "CoordinateZ"],
                     field_map={"PressureCoefficient": "PressureCoefficient", "cfx": "cfx", "cfy": "cfy",
                                "cfz": "cfz"}),
    "naca2412": dict(point_paths=[_V + "x", _V + "y"], zero_paths=[_V + "z"],
                     field_map={"density": "volume/density", "momentum_x": "volume/momentum_x",
                                "momentum_y": "volume/momentum_y", "pressure": "volume/pressure"}),
    "drivaernet": dict(point_paths=[_S + "x", _S + "y", _S + "z"],
                       field_map={"pressure": "surface/pressure", "wss_x": "surface/wall_shear_stress_x",
                                  "wss_y": "surface/wall_shear_stress_y", "wss_z": "surface/wall_shear_stress_z"}),
    "superwing": dict(point_paths=[_S + "x", _S + "y", _S + "z"],
                      field_map={"Cp": "surface/Cp", "Cf_tau": "surface/Cf_tau", "Cf_z": "surface/Cf_z"}),
    "shift_pump": dict(point_paths=[_S + "x", _S + "y", _S + "z"],
                       field_map={"pressure": "surface/pressure", "wss_x": "surface/wall_shear_stress_x",
                                  "wss_y": "surface/wall_shear_stress_y", "wss_z": "surface/wall_shear_stress_z"}),
    "team7_cc": dict(point_paths=[_V + "x", _V + "y", _V + "z"],
                     field_map={f"B_{p}_{c}": f"volume/B_{p}_{c}" for p in ("real", "imag") for c in "xyz"}),
    "team13_cc": dict(point_paths=[_V + "x", _V + "y", _V + "z"],
                      field_map={f"B_{p}_{c}": f"volume/B_{p}_{c}" for p in ("real", "imag") for c in "xyz"}),
}
NACA_RE = re.compile(r"naca2412_(\d{3})_(\d{3})_(\d{4})\.h5")
HILIFT_RE = re.compile(r"hiliftaeroml_geo_LHC(\d{3})_AoA_(\d+)\.h5")
SUV_RE = re.compile(r"luminary_suv_(full|qrtr)_(estate|fastback)_run_(\d{5})\.h5")
SUV_DIR = "Luminary-SHIFT-SUV-{scale}-{body}"
VARIANT_STRIDE = 100000
BATTERY_RE = re.compile(r"luminary_battery_shift_battery_([0-9a-f]{8})\.h5")
BATTERY_GEOMETRY = ("N_returns", "N_parallelpath", "parallel_path_gap", "R_start", "filling_ratio", "n_profile")
BATTERY_OPERATING = ("power_per_module", "inlet_mass_flow_rate", "TIM_thickness")
MAX_NONFINITE_FRAC = 0.01
PREFIX_PAD = 4096


# ──────────────────────────────────────────────────────────────────────────────
# Reading one file
# ──────────────────────────────────────────────────────────────────────────────
def open_h5(path, small_mb=SMALL_FILE_MB):
    """h5py.File for reading; files below small_mb are read with one sequential read into memory."""
    p = str(path)
    if os.path.getsize(p) < small_mb * (1 << 20):
        with open(p, "rb") as f:
            buf = io.BytesIO(f.read())
        return h5py.File(buf, "r")
    return h5py.File(p, "r")


def layout_of(entry):
    """(point_paths, field_map {shard: path}, zero_paths) = registry keys over the LAYOUTS defaults."""
    d = LAYOUTS.get(entry["name"], {})
    pp = list(entry.get("point_paths") or d.get("point_paths") or [])
    fm = dict(d.get("field_map") or {})
    fm.update(entry.get("field_map") or {})
    fm = {f: str(fm.get(f, f)) for f in entry["fields"]}
    zp = list(entry.get("zero_paths") or d.get("zero_paths") or [])
    if len(pp) != int(entry["dim"]):
        raise ValueError(f"{entry['name']}: {len(pp)} point paths for dim {entry['dim']}")
    return pp, fm, zp


def read_item(path, point_paths, field_map, zero_paths=(), extra_paths=()):
    """-> (points (N, d) float32, {field: (N,) float32}, {extra path: array}, attrs dict)."""
    with open_h5(path) as h:
        pts = np.stack([np.asarray(h[p][()], dtype=np.float32) for p in point_paths], 1)
        for zp in zero_paths:
            z = np.asarray(h[zp][()])
            if z.size and float(np.abs(z).max()) != 0.0:
                raise ValueError(f"{path}: dropped coordinate {zp} is not zero (max |z| {float(np.abs(z).max())})")
        vals = {f: np.asarray(h[p][()], dtype=np.float32) for f, p in field_map.items()}
        extra = {p: np.asarray(h[p][()]) for p in extra_paths if p in h}
        attrs = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in h.attrs.items()}
    for f, v in vals.items():
        if v.shape != (len(pts),):
            raise ValueError(f"{path}: field {f} has shape {v.shape}, points {pts.shape}")
    return pts, vals, extra, attrs


def point_spec(entry):
    """Registry subsample.points -> dict(n, mode, seed) or None (no point subsampling: read every row)."""
    sp = (entry.get("subsample") or {}).get("points")
    if not sp:
        return None
    mode = sp.get("mode", "random")
    if mode not in ("prefix", "random"):
        raise ValueError(f"{entry['name']}: subsample.points.mode {mode!r} (prefix | random)")
    return dict(n=int(sp["n"]), mode=mode, seed=int(sp.get("seed", 0)))


def subsample_seed(seed, stem):
    """Per-file seed of mode random: default_rng([seed, zlib.crc32(file stem)])."""
    return [int(seed), int(zlib.crc32(str(stem).encode()))]


def _pool_mask(pts, vals, special):
    """-> (keep mask, counts): finite rows, not all-zero in special.drop_zero_rows, inside special.crop."""
    fin = np.isfinite(pts).all(1)
    for v in vals.values():
        fin &= np.isfinite(v)
    keep = fin.copy()
    cnt = dict(nonfinite_rows=int((~fin).sum()), zero_rows=0, cropped_out=0)
    dz = special.get("drop_zero_rows") or []
    if dz:
        z = np.ones(len(pts), bool)
        for f in dz:
            z &= vals[f] == 0
        cnt["zero_rows"] = int((z & keep).sum())
        keep &= ~z
    crop = special.get("crop")
    if crop:
        lo, hi = np.asarray(crop["lo"], np.float32), np.asarray(crop["hi"], np.float32)
        inside = np.all((pts >= lo) & (pts <= hi), 1)
        cnt["cropped_out"] = int((keep & ~inside).sum())
        keep &= inside
    return keep, cnt


def read_item_sub(path, point_paths, field_map, spec, special=None):
    """Opt-in point subsampling (module docstring) -> (points (n, d) f32, {field: (n,) f32}, {"_subsample": info},
    attrs). info: n_source (rows in the file), n_read, n_pool, the excluded-row counts and the seed."""
    special = dict(special or {})
    dz = list(special.get("drop_zero_rows") or [])
    stem = Path(path).stem
    n = int(spec["n"])
    with h5py.File(str(path), "r") as h:
        attrs = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in h.attrs.items()}
        N = int(h[point_paths[0]].shape[0])
        for p in list(point_paths) + list(field_map.values()):
            if h[p].shape != (N,):
                raise ValueError(f"{path}: {p} has shape {h[p].shape}, expected ({N},)")
        extra_f = {f: p for f, p in zip(dz, [field_map.get(f, f) for f in dz]) if f not in field_map}
        info = dict(mode=spec["mode"], n_source=N)
        if spec["mode"] == "prefix":
            if attrs.get("point_order") != "shuffled":
                raise ValueError(f"{path}: subsample mode prefix needs attr point_order == 'shuffled' "
                                 f"(found {attrs.get('point_order')!r}): a prefix of an ordered file is not uniform")
            rows = min(N, n + PREFIX_PAD)
            while True:
                pts = np.stack([np.asarray(h[p][:rows], dtype=np.float32) for p in point_paths], 1)
                vals = {f: np.asarray(h[p][:rows], dtype=np.float32) for f, p in field_map.items()}
                aux = {f: np.asarray(h[p][:rows], dtype=np.float32) for f, p in extra_f.items()}
                keep, cnt = _pool_mask(pts, {**vals, **aux}, special)
                if keep.sum() >= n or rows == N:
                    break
                rows = min(N, 2 * rows)
            sel = np.flatnonzero(keep)[:n]
            info["n_read"] = int(rows)
        else:
            pts = np.stack([np.asarray(h[p][()], dtype=np.float32) for p in point_paths], 1)
            vals = {f: np.asarray(h[p][()], dtype=np.float32) for f, p in field_map.items()}
            aux = {f: np.asarray(h[p][()], dtype=np.float32) for f, p in extra_f.items()}
            keep, cnt = _pool_mask(pts, {**vals, **aux}, special)
            pool = np.flatnonzero(keep)
            if len(pool) > n:
                seed = subsample_seed(spec["seed"], stem)
                sel = np.sort(np.random.default_rng(seed).choice(pool, size=n, replace=False))
                info["seed"] = seed
            else:
                sel = pool
            info["n_read"] = N
    if cnt["nonfinite_rows"] > MAX_NONFINITE_FRAC * info["n_read"]:
        raise ValueError(f"{path}: {cnt['nonfinite_rows']} of {info['n_read']} rows non-finite (> 1%)")
    info.update(cnt, n_pool=int(keep.sum()), n=int(len(sel)))
    return pts[sel], {f: v[sel] for f, v in vals.items()}, {"_subsample": info}, attrs


def n_duplicates(pts):
    p = np.ascontiguousarray(pts)
    v = p.view(np.dtype((np.void, p.dtype.itemsize * p.shape[1]))).ravel()
    return int(len(v) - len(np.unique(v)))


def nonfinite(vals):
    return {f: int((~np.isfinite(v)).sum()) for f, v in vals.items() if not np.isfinite(v).all()}


def points_md5(pts):
    return hashlib.md5(np.ascontiguousarray(pts, dtype=np.float32).tobytes()).hexdigest()


# ──────────────────────────────────────────────────────────────────────────────
# Index files (cached listings / attributes, committed next to the code)
# ──────────────────────────────────────────────────────────────────────────────
def _index_path(name, what):
    return INDEX_DIR / name / what


def _write_gz_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    with gzip.open(tmp, "wt") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def _read_gz_json(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def list_dir(src, suffix=".h5", prefix=""):
    return sorted(e.name for e in os.scandir(src) if e.name.endswith(suffix) and e.name.startswith(prefix))


def naca_filelist(src, build=False):
    """Sorted NACA2412 file names from the cached list (index/naca2412/filelist.json.gz; built on first use or
    with build=True by one scandir, ~2 s for 409k entries)."""
    p = _index_path("naca2412", "filelist.json.gz")
    if p.exists() and not build:
        rec = _read_gz_json(p)
        if rec["source"] != str(src):
            raise ValueError(f"{p} was built for {rec['source']}, not {src}")
        return rec["files"]
    names = list_dir(src, ".h5", "naca2412_")
    _write_gz_json(p, dict(source=str(src), n=len(names), created=_time.strftime("%Y-%m-%dT%H:%M:%S"),
                           host=os.uname().nodename, files=names))
    return names


def _superwing_attrs(path):
    # opening one SuperWing file costs 0.6-1.5 s on Lustre (measured 29 Sep): run many processes
    with h5py.File(path, "r") as h:
        a = h.attrs
        return [int(a["sample_idx"]), int(a["wing_shape_idx"]), int(a["oper_cond_idx"]), float(a["Mach"]),
                float(a["AOA"])]


def superwing_index(src, build=False, workers=8):
    """{file: [sample_idx, wing_shape_idx, oper_cond_idx, Mach, AOA]} for every SuperWing file (reads the root
    attributes of 28,856 files once; cached in index/superwing/attrs.json.gz)."""
    p = _index_path("superwing", "attrs.json.gz")
    if p.exists() and not build:
        rec = _read_gz_json(p)
        if rec["source"] != str(src):
            raise ValueError(f"{p} was built for {rec['source']}, not {src}")
        return rec["attrs"]
    names = list_dir(src, ".h5", "superwing_")
    t0 = _time.time()
    with ProcessPoolExecutor(workers) as ex:                   # processes: h5py serialises threads (global lock)
        rows = list(ex.map(_superwing_attrs, [str(Path(src) / n) for n in names], chunksize=64))
    attrs = dict(zip(names, rows))
    _write_gz_json(p, dict(source=str(src), n=len(names), created=_time.strftime("%Y-%m-%dT%H:%M:%S"),
                           seconds=_time.time() - t0, columns=["sample_idx", "wing_shape_idx", "oper_cond_idx",
                                                               "Mach", "AOA"], attrs=attrs))
    return attrs


def _battery_attrs(path):
    with h5py.File(path, "r") as h:
        a = {k: (v.decode() if isinstance(v, bytes) else (v.item() if isinstance(v, np.generic) else v))
             for k, v in h.attrs.items()}
        return dict(attrs=a, n_volume=int(h[_V + "x"].shape[0]), n_surface=int(h[_S + "x"].shape[0]))


def shift_battery_index(src, build=False, workers=8):
    """{file: {attrs: root attributes (design parameters + QoIs), n_volume, n_surface}} for every SHIFT-Battery file
    (root attributes of 1,314 files, read once; cached in index/shift_battery/attrs.json.gz)."""
    p = _index_path("shift_battery", "attrs.json.gz")
    if p.exists() and not build:
        rec = _read_gz_json(p)
        if rec["source"] != str(src):
            raise ValueError(f"{p} was built for {rec['source']}, not {src}")
        return rec["attrs"]
    names = list_dir(src, ".h5", "luminary_battery_")
    t0 = _time.time()
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(_battery_attrs, [str(Path(src) / n) for n in names], chunksize=16))
    attrs = dict(zip(names, rows))
    _write_gz_json(p, dict(source=str(src), n=len(names), created=_time.strftime("%Y-%m-%dT%H:%M:%S"),
                           seconds=_time.time() - t0, geometry_keys=list(BATTERY_GEOMETRY), attrs=attrs))
    return attrs


def _index_json(name, what):
    p = _index_path(name, what)
    if not p.exists():
        raise FileNotFoundError(f"{p} missing (official split metadata, see its dataset's registry note)")
    return json.loads(p.read_text())


def drivaernet_official():
    """{split: [design ids]} from the official DrivAerNet++ lists (index/drivaernet/*_design_ids.txt)."""
    d = INDEX_DIR / "drivaernet"
    out = {}
    for s in ("train", "val", "test"):
        p = d / f"{s}_design_ids.txt"
        if not p.exists():
            return None
        out[s] = [x.strip() for x in p.read_text().splitlines() if x.strip()]
    return out


# ──────────────────────────────────────────────────────────────────────────────
# Converter
# ──────────────────────────────────────────────────────────────────────────────
class Converter(ConverterBase):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.point_paths, self.field_map, self.zero_paths = layout_of(self.entry)
        self.notes.update(nonfinite=[], n_nonfinite_items=0, n_nonfinite_values=0, n_items_written=0,
                          n_geometries=0, n_points_written=0, n_points_range=[None, None], duplicates=[],
                          n_items_with_duplicates=0, verify={}, layout=dict(point_paths=self.point_paths,
                                                                            field_map=self.field_map))
        self.pt_spec = point_spec(self.entry)
        if self.pt_spec is not None:
            self.notes["subsample_points"] = dict(spec=self.pt_spec, n_source_range=[None, None], n_read_total=0,
                                                  nonfinite_rows=0, zero_rows=0, cropped_out=0,
                                                  n_items_short=0, items=[])
        self._fixed = None
        self._files = None

    # ── listing ───────────────────────────────────────────────────────────────
    def file_list(self):
        """Sorted relative file names of the whole source (all candidates, before the split)."""
        if self._files is None:
            n = self.name
            src = self.entry["source"]
            if n == "nasa_crm":
                self._files = ([f"train/{x}" for x in list_dir(Path(src) / "train")]
                               + [f"test/{x}" for x in list_dir(Path(src) / "test")])
            elif n == "naca2412":
                self._files = naca_filelist(src)
            elif self.entry.get("unit_family") == "shift_suv":
                # one directory per campaign (registry variants {code: directory}): names = <directory>/<file>
                self._files = [f"{d}/{x}" for _, d in sorted((int(k), str(v)) for k, v in
                                                             self.entry["variants"].items())
                               for x in list_dir(Path(src) / d, ".h5", "luminary_suv_")]
            else:
                pre = self.entry.get("files", "*.h5").split("*")[0]
                self._files = list_dir(src, ".h5", pre)
            if not self._files:
                raise FileNotFoundError(f"{self.name}: no files under {src}")
        return self._files

    def fingerprint(self):
        return source_fingerprint(self.entry["source"], files=self.file_list())

    @staticmethod
    def _int_stem(name):
        m = re.search(r"(\d+)\.h5$", name)
        if not m:
            raise ValueError(f"no integer id in {name}")
        return int(m.group(1))

    # ── units ─────────────────────────────────────────────────────────────────
    def units(self):
        fn = getattr(self, f"_units_{self.entry.get('unit_family', self.name)}", None)
        members_files = fn() if fn else self._units_int_ids()
        out = []
        for sp in SPLIT_ORDER:
            for m, f in members_files.get(sp, []):
                out.append(dict(split=sp, member=int(m), file=f))
        self.notes["verify"]["units_per_split"] = {s: len(v) for s, v in members_files.items()}
        return out

    def _units_int_ids(self):
        """team7_cc, team13_cc, shift_pump: integer file ids, registry split rule over the sorted ids."""
        files = self.file_list()
        ids = np.array([self._int_stem(f) for f in files], np.int64)
        if len(np.unique(ids)) != len(ids) or (np.diff(ids) <= 0).any():
            raise ValueError(f"{self.name}: file ids not unique / sorted")
        by = dict(zip(ids.tolist(), files))
        self.notes["verify"]["n_files"] = len(files)
        self.notes["verify"]["id_range"] = [int(ids[0]), int(ids[-1])]
        keys = None
        gk = (self.entry.get("split") or {}).get("group_key")
        if gk is not None:
            # review fix 30 Sep: TEAM7/13 are split by MESH (mesh = f(id mod 100)); the parameter-block split let
            # val/test items sit within relL2 1e-3..1e-2 of a same-mesh train item (fields barely depend on the block)
            if gk != "id_mod_100":
                raise ValueError(f"{self.name}: unknown split group_key {gk!r}")
            keys = ids % 100
        mem = self.split_members(ids=ids, keys=keys)
        if keys is not None:
            self.notes["verify"]["split_groups"] = {s: sorted({int(m) % 100 for m in v}) for s, v in mem.items()}
        return {s: [(int(m), by[int(m)]) for m in v] for s, v in mem.items()}

    def _units_nasa_crm(self):
        from ariadne.dataloader.pointcloud_patches import NASACRMSource
        files = self.file_list()
        pos = {f: i for i, f in enumerate(files)}
        ref = NASACRMSource(root=self.entry["source"])
        out = {}
        for s in ("train", "val", "test"):
            rel = [f"{Path(p).parent.name}/{Path(p).name}" for p in ref.files[s]]
            out[s] = [(pos[r], r) for r in rel]
        self.notes["verify"]["split_equals_NASACRMSource"] = True
        self.notes["verify"]["n_files"] = {s: len(v) for s, v in out.items()}
        sub = self.entry.get("subsample") or {}
        for s in out:
            spec = (sub.get(s) or {}).get("members", "all")
            if spec not in (None, "all"):
                keep = set(subsample_members([m for m, _ in out[s]], spec).tolist())
                out[s] = [x for x in out[s] if x[0] in keep]
        return out

    def _units_naca2412(self):
        files = self.file_list()
        rec = []
        for f in files:
            m = NACA_RE.fullmatch(f)
            if not m:
                raise ValueError(f"naca2412: unexpected file name {f}")
            rec.append([int(x) for x in m.groups()])
        rec = np.array(rec, np.int64)                                  # perturb, mach code, aoa code
        per, mach, aoa = rec[:, 0], rec[:, 1], rec[:, 2]
        mach_vals, aoa_vals = np.unique(mach), np.unique(aoa)
        self.notes["verify"]["filename_fields"] = dict(
            order="naca2412_<perturb>_<mach*100>_<aoa*100>.h5", n_files=len(files),
            perturb_range=[int(per.min()), int(per.max())], n_perturb=int(len(np.unique(per))),
            mach=(mach_vals / 100).tolist(), aoa=(aoa_vals / 100).tolist())
        up = np.unique(per)
        mem = self.split_members(ids=up, keys=up)                     # value_ranges on the (1-based) perturb id
        sub = self.entry.get("subsample") or {}
        by_p = {}
        for i, p in enumerate(per.tolist()):
            by_p.setdefault(p, []).append(i)
        out = {}
        for s, ps in mem.items():
            spec = (sub.get(s) or {}).get("conditions", "all")
            rows = []
            for p in ps.tolist():
                idx = np.array(by_p[p], np.int64)                     # sorted by (mach, aoa) = file order
                if spec in (None, "all"):
                    sel = idx
                elif "n_per_member" in spec:
                    n = min(int(spec["n_per_member"]), len(idx))
                    pick = np.random.default_rng([int(spec.get("seed", 0)), int(p)]).choice(len(idx), n,
                                                                                            replace=False)
                    sel = idx[np.sort(pick)]
                elif "lattice" in spec:
                    lat = spec["lattice"]
                    mk = set(mach_vals[::int(lat.get("mach_stride", 1))].tolist())
                    ak = set(aoa_vals[::int(lat.get("aoa_stride", 1))].tolist())
                    sel = idx[[(mach[i] in mk and aoa[i] in ak) for i in idx]]
                else:
                    raise ValueError(f"naca2412: bad conditions spec {spec}")
                for i in sel.tolist():
                    rows.append((int(per[i] * 10 ** 7 + mach[i] * 10 ** 4 + aoa[i]), files[i]))
            out[s] = rows
            self.notes["verify"].setdefault("shapes_per_split", {})[s] = [int(ps.min()), int(ps.max()), int(len(ps))]
        lat = (sub.get("test") or {}).get("conditions", {}).get("lattice")
        if lat:
            self.notes["verify"]["test_lattice"] = dict(
                mach=(mach_vals[::int(lat["mach_stride"])] / 100).tolist(),
                aoa=(aoa_vals[::int(lat["aoa_stride"])] / 100).tolist())
        return out

    def _units_drivaernet(self):
        files = self.file_list()
        stems = [f[len("drivaernet_"):-3] for f in files]
        pos = {s: i for i, s in enumerate(stems)}
        off = drivaernet_official()
        if off is None:
            official = None
            self.notes["verify"]["split"] = "official lists NOT found: seeded fallback"
        else:
            official = {s: np.array(sorted(pos[x] for x in v if x in pos), np.int64) for s, v in off.items()}
            missing = {s: sorted(set(v) - set(pos)) for s, v in off.items()}
            unused = sorted(set(stems) - set().union(*map(set, off.values())))
            self.notes["verify"]["split"] = dict(
                source="github.com/Mohamedelrefaie/DrivAerNet train_val_test_splits (commit e5d95e7f48)",
                official_sizes={s: len(v) for s, v in off.items()},
                listed_but_no_file=missing, files_not_in_any_list=unused)
        mem = self.split_members(ids=np.arange(len(stems)), official=official)
        return {s: [(int(m), files[int(m)]) for m in v] for s, v in mem.items()}

    def _units_superwing(self):
        files = self.file_list()
        idx = superwing_index(self.entry["source"])
        if sorted(idx) != files:
            raise ValueError("superwing: index file does not match the directory listing (rebuild the index)")
        ids = np.array([self._int_stem(f) for f in files], np.int64)
        tab = np.array([idx[f][:3] for f in files], np.int64)
        if not np.array_equal(ids, tab[:, 0]):
            raise ValueError("superwing: file stem != sample_idx attribute")
        order = np.argsort(ids, kind="stable")
        ids, files_s, design = ids[order], [files[i] for i in order], tab[order, 1]
        ud, cnt = np.unique(design, return_counts=True)
        self.notes["verify"]["design"] = dict(attribute="wing_shape_idx", n_designs=int(len(ud)),
                                              samples_per_design=dict(zip(*[x.tolist() for x in
                                                                           np.unique(cnt, return_counts=True)])),
                                              n_oper_cond=int(len(np.unique(tab[:, 2]))))
        mem = self.split_members(ids=ids, keys=design)
        by = dict(zip(ids.tolist(), files_s))
        dmap = dict(zip(ids.tolist(), design.tolist()))
        for s, v in mem.items():
            self.notes["verify"].setdefault("designs_per_split", {})[s] = int(len({dmap[int(m)] for m in v}))
        return {s: [(int(m), by[int(m)]) for m in v] for s, v in mem.items()}

    def _sorted_int_files(self):
        """(ids, files) of the file list sorted by the integer id in the file name."""
        files = self.file_list()
        ids = np.array([self._int_stem(f) for f in files], np.int64)
        o = np.argsort(ids, kind="stable")
        ids, files = ids[o], [files[i] for i in o]
        if len(np.unique(ids)) != len(ids):
            raise ValueError(f"{self.name}: duplicate file ids")
        return ids, files

    def _units_emmi_wing(self):
        """Official Emmi-Wing train / val / test (index/emmi_wing/official_split.json); registry split.exclude =
        the HF erroneous_cases.npy ids (resolve_split drops them before the official lists are applied)."""
        ids, files = self._sorted_int_files()
        rec = _index_json("emmi_wing", "official_split.json")
        sets = rec["sets"]
        err = set(_index_json("emmi_wing", "erroneous_cases.json")["ids"])
        excl = set(int(x) for x in (self.entry.get("split") or {}).get("exclude") or [])
        if excl != err:
            raise ValueError(f"{self.name}: registry split.exclude != index/emmi_wing/erroneous_cases.json "
                             f"({len(excl)} vs {len(err)} ids)")
        have = set(ids.tolist())
        official = {s: np.array(sorted(set(sets[s]) & have), np.int64) for s in ("train", "val", "test")}
        used = set().union(*[set(v) for v in sets.values()])
        self.notes["verify"]["split"] = dict(
            source=rec["source"], sha256=rec["sha256_datasplits_py"],
            official_sizes={s: len(v) for s, v in sets.items()},
            local_per_official_set={s: len(set(v) & have) for s, v in sets.items()},
            erroneous_excluded_per_split={s: len(set(sets[s]) & err & have) for s in ("train", "val", "test")},
            unused_local_ood={s: len(set(sets[s]) & have) for s in ("test_extrapol", "test_interpol")},
            local_in_no_list=sorted(have - used)[:50], n_files=len(files))
        mem = self.split_members(ids=ids, official=official)
        by = dict(zip(ids.tolist(), files))
        return {s: [(int(m), by[int(m)]) for m in v] for s, v in mem.items()}

    def _units_hiliftaeroml(self):
        """HF splits/manifest.json family split.family (index/hiliftaeroml/manifest.json); member = 1000 g + AoA."""
        files = self.file_list()
        fam = (self.entry.get("split") or {}).get("family", "geometry")
        rec = _index_json("hiliftaeroml", "manifest.json")
        man = rec["manifest"]
        rows = []
        for f in files:
            m = HILIFT_RE.fullmatch(f)
            if not m:
                raise ValueError(f"{self.name}: unexpected file name {f}")
            g, a = int(m.group(1)), int(m.group(2))
            rows.append((1000 * g + a, g, a, f))
        rows.sort()
        ids = np.array([r[0] for r in rows], np.int64)
        geo = {r[0]: r[1] for r in rows}
        case = {f"geo_LHC{r[1]:03d}_AoA_{r[2]}": r[0] for r in rows}
        names = ["train", "val", "test"] if self.entry["role"] == "train" else ["test", "calib"]
        official, missing = {}, {}
        for s in names:
            lst = man[f"{fam}_{s}"]
            missing[s] = sorted(x for x in lst if x not in case)
            official[s] = np.array(sorted(case[x] for x in lst if x in case), np.int64)
        mem = self.split_members(ids=ids, official=official)
        gsets = {s: {geo[int(m)] for m in official[s]} for s in official}
        for s in gsets:
            for t in gsets:
                if s < t and gsets[s] & gsets[t] and fam.startswith("geometry"):
                    raise ValueError(f"{self.name}: geometry family {fam} shares geometries between {s} and {t}")
        self.notes["verify"]["split"] = dict(
            source=rec["source"], sha256=rec["sha256"], family=fam,
            official_sizes={s: len(man[f"{fam}_{s}"]) for s in names}, listed_but_no_file=missing,
            geometries_per_split={s: len(v) for s, v in gsets.items()},
            files_in_no_list=sorted(set(case) - set().union(*[set(man[f"{fam}_{s}"]) for s in names]))[:50])
        by = {r[0]: r[3] for r in rows}
        return {s: [(int(m), by[int(m)]) for m in v] for s, v in mem.items()}

    def _units_drivaerml(self):
        """HF splits/manifest.json (index/drivaerml/manifest.json): test = <family>_test, calib = split.calib.n seeded
        draws (default_rng(seed)) from <family>_train; held-out only. member = run number."""
        if self.entry["role"] != "heldout":
            raise ValueError(f"{self.name}: drivaerml units are held-out only (test + calib)")
        ids, files = self._sorted_int_files()
        sp = self.entry.get("split") or {}
        fam = sp.get("family", "full")
        rec = _index_json("drivaerml", "manifest.json")
        man = rec["manifest"]
        run = lambda x: int(str(x).split("_")[1])                              # noqa: E731
        have = set(ids.tolist())
        test = sorted(run(x) for x in man[f"{fam}_test"])
        pool = np.array(sorted(run(x) for x in man[f"{fam}_train"] if run(x) in have), np.int64)
        cal = sp.get("calib") or {}
        k = min(int(cal.get("n", 8)), len(pool))
        calib = np.sort(np.random.default_rng(int(cal.get("seed", 0))).choice(pool, size=k, replace=False))
        official = {"test": np.array([t for t in test if t in have], np.int64), "calib": calib}
        mem = self.split_members(ids=ids, official=official)
        self.notes["verify"]["split"] = dict(
            source=rec["source"], sha256=rec["sha256"], family=fam,
            official_sizes={s: len(man[f"{fam}_{s}"]) for s in ("train", "val", "test")},
            test_missing_locally=sorted(set(test) - have), calib=dict(n=k, seed=int(cal.get("seed", 0)),
                                                                      from_split=f"{fam}_train"))
        by = dict(zip(ids.tolist(), files))
        return {s: [(int(m), by[int(m)]) for m in v] for s, v in mem.items()}

    def _units_shift_suv(self):
        """SHIFT-SUV, four campaigns (registry variants {code: directory}). member = VARIANT_STRIDE * code + run.
        split.group_by: design -> groups = the geometry design ids of index/shift_suv/design_groups.json.gz
        (scripts/joint/shift_suv_designs.py: files with the same car shape, in any campaign, share one id), so no
        geometry is in two splits; group_by: run -> groups = run numbers."""
        gb = (self.entry.get("split") or {}).get("group_by")
        if gb not in ("design", "run"):
            raise ValueError(f"{self.name}: shift_suv units need split.group_by: design | run")
        var = {int(k): str(v) for k, v in self.entry["variants"].items()}
        code_of = {d: k for k, d in var.items()}
        rows = []
        for f in self.file_list():
            d, name = f.split("/", 1)
            m = SUV_RE.fullmatch(name)
            if not m or d != SUV_DIR.format(scale=m.group(1), body=m.group(2)):
                raise ValueError(f"{self.name}: unexpected file {f}")
            run = int(m.group(3))
            if not 0 < run < VARIANT_STRIDE:
                raise ValueError(f"{self.name}: run number {run} out of range in {f}")
            rows.append((VARIANT_STRIDE * code_of[d] + run, run, f))
        rows.sort()
        ids = np.array([r[0] for r in rows], np.int64)
        run = np.array([r[1] for r in rows], np.int64)
        if gb == "design":
            rec = _read_gz_json(_index_path("shift_suv", "design_groups.json.gz"))
            if rec["source"] != str(self.entry["source"]) or sorted(rec["groups"]) != sorted(r[2] for r in rows):
                raise ValueError(f"{self.name}: design_groups.json.gz does not match the source listing (rebuild it)")
            keys = np.array([int(rec["groups"][r[2]]) for r in rows], np.int64)
            self.notes["verify"]["design_index"] = dict(method=rec["method"], n_designs=rec["n_designs"],
                                                        created=rec["created"])
        else:
            keys = run
        mem = self.split_members(ids=ids, keys=keys)
        by = {r[0]: r[2] for r in rows}
        key_of = dict(zip(ids.tolist(), keys.tolist()))
        groups = {s: {key_of[int(m)] for m in v} for s, v in mem.items()}
        for s in groups:
            for t in groups:
                if s < t and groups[s] & groups[t]:
                    raise ValueError(f"{self.name}: {gb} groups {sorted(groups[s] & groups[t])[:5]} in {s} and {t}")
        runs = {s: {int(m) % VARIANT_STRIDE for m in v} for s, v in mem.items()}
        self.notes["verify"]["split"] = dict(
            group_by=gb, n_files_per_variant={var[c]: int(((ids // VARIANT_STRIDE) == c).sum()) for c in var},
            groups_per_split={s: len(v) for s, v in groups.items()},
            runs_per_split={s: len(v) for s, v in runs.items()},
            items_per_split_variant={s: {var[c]: int(((np.asarray(v) // VARIANT_STRIDE) == c).sum()) for c in var}
                                     for s, v in mem.items()})
        return {s: [(int(m), by[int(m)]) for m in v] for s, v in mem.items()}

    def _units_shift_battery(self):
        """SHIFT-Battery: member = int(hex8 case id, 16); split grouped by the geometry (BATTERY_GEOMETRY attributes,
        index/shift_battery/attrs.json.gz; split.group_by: geometry)."""
        if (self.entry.get("split") or {}).get("group_by") != "geometry":
            raise ValueError(f"{self.name}: shift_battery units need split.group_by: geometry")
        files = self.file_list()
        idx = shift_battery_index(self.entry["source"])
        if sorted(idx) != files:
            raise ValueError(f"{self.name}: index file does not match the directory listing (rebuild the index)")
        rows = []
        for f in files:
            m = BATTERY_RE.fullmatch(f)
            if not m or idx[f]["attrs"].get("case_id") != f"shift_battery_{m.group(1)}":
                raise ValueError(f"{self.name}: unexpected file {f} / case_id {idx[f]['attrs'].get('case_id')}")
            rows.append((int(m.group(1), 16), tuple(float(idx[f]["attrs"][k]) for k in BATTERY_GEOMETRY), f))
        rows.sort()
        ids = np.array([r[0] for r in rows], np.int64)
        if len(np.unique(ids)) != len(ids):
            raise ValueError(f"{self.name}: duplicate case ids")
        geo = sorted({r[1] for r in rows})
        gid = {g: i for i, g in enumerate(geo)}
        keys = np.array([gid[r[1]] for r in rows], np.int64)
        mem = self.split_members(ids=ids, keys=keys)
        key_of = dict(zip(ids.tolist(), keys.tolist()))
        gsets = {s: {key_of[int(m)] for m in v} for s, v in mem.items()}
        for s in gsets:
            for t in gsets:
                if s < t and gsets[s] & gsets[t]:
                    raise ValueError(f"{self.name}: geometries shared between {s} and {t}")
        cnt = np.unique(np.unique(keys, return_counts=True)[1], return_counts=True)
        self.notes["verify"]["split"] = dict(
            group_by="geometry", geometry_keys=list(BATTERY_GEOMETRY), n_files=len(files), n_geometries=len(geo),
            files_per_geometry=dict(zip(cnt[0].tolist(), cnt[1].tolist())),
            geometries_per_split={s: len(v) for s, v in gsets.items()})
        by = {r[0]: r[2] for r in rows}
        return {s: [(int(m), by[int(m)]) for m in v] for s, v in mem.items()}

    # ── processing ────────────────────────────────────────────────────────────
    def read(self, unit):
        path = Path(self.entry["source"]) / unit["file"]
        if self.pt_spec is None:
            return read_item(path, self.point_paths, self.field_map, self.zero_paths)
        if self.zero_paths:
            raise ValueError(f"{self.name}: zero_paths with subsample.points is not implemented")
        return read_item_sub(path, self.point_paths, self.field_map, self.pt_spec, self.entry.get("special"))

    def _note_subsample(self, unit, info):
        s = self.notes["subsample_points"]
        lo, hi = s["n_source_range"]
        s["n_source_range"] = [info["n_source"] if lo is None else min(lo, info["n_source"]),
                               info["n_source"] if hi is None else max(hi, info["n_source"])]
        s["n_read_total"] += info["n_read"]
        for k in ("nonfinite_rows", "zero_rows", "cropped_out"):
            s[k] += info[k]
        s["n_items_short"] += int(info["n"] < self.pt_spec["n"])
        if len(s["items"]) < MAX_NOTE_ROWS:
            s["items"].append(dict(file=unit["file"], **{k: info[k] for k in ("n_source", "n_read", "n_pool", "n",
                                                                               "nonfinite_rows", "zero_rows",
                                                                               "cropped_out")}))

    def _skip_nonfinite(self, unit, vals, pts):
        bad = nonfinite(vals)
        if not np.isfinite(pts).all():
            bad["points"] = int((~np.isfinite(pts)).sum())
        if not bad:
            return False
        self.notes["n_nonfinite_items"] += 1
        self.notes["n_nonfinite_values"] += int(sum(bad.values()))
        if len(self.notes["nonfinite"]) < MAX_NOTE_ROWS:
            self.notes["nonfinite"].append(dict(split=unit["split"], member=unit["member"], file=unit["file"],
                                                counts=bad))
        print(f"[h5_schema] SKIP non-finite item {unit['split']} {unit['file']}: {bad}", flush=True)
        return True

    def _check_zero(self, unit):
        """special.check_zero: source paths that must be identically zero (e.g. TEAM13 B_imag, dropped)."""
        paths = (self.entry.get("special") or {}).get("check_zero") or []
        if not paths:
            return
        with open_h5(Path(self.entry["source"]) / unit["file"]) as h:
            mx = max(float(np.abs(np.asarray(h[p][()], np.float64)).max()) for p in paths)
        v = self.notes["verify"].setdefault("check_zero", dict(paths=paths, n_files=0, max_abs=0.0))
        v["n_files"] += 1
        v["max_abs"] = max(v["max_abs"], mx)
        if mx != 0.0:
            raise ValueError(f"{self.name}: {unit['file']} has non-zero {paths} (max |x| {mx}); the registry drops "
                             "them as identically zero")

    def _shared_by_content(self, pts, unit, w):
        """special.share_geometry == 'content': one SHARED geometry per distinct point set (key = md5 of the
        float32 coordinates), e.g. TEAM7/13: 100 meshes reused by 100 material-parameter blocks."""
        md5 = points_md5(pts)
        key = f"g{md5[:20]}"
        gid = w.add_geometry(pts, key=key)
        sh = self.notes["verify"].setdefault("shared_geometries", {})
        rec = sh.setdefault(key, dict(n_points=int(len(pts)), n_items=0, member_mod100=[]))
        if rec["n_items"] == 0:
            self.notes["n_geometries"] += 1
            nd = n_duplicates(pts)
            if nd:
                raise ValueError(f"{self.name}: shared geometry {key} ({unit['file']}) has {nd} duplicated points")
        rec["n_items"] += 1
        r = int(unit["member"]) % 100
        if r not in rec["member_mod100"]:
            rec["member_mod100"].append(r)
        return gid

    def process(self, unit, w):
        pts, vals, extra, _ = self.read(unit)
        if "_subsample" in extra:
            self._note_subsample(unit, extra["_subsample"])
        if self._skip_nonfinite(unit, vals, pts):
            return
        self._check_zero(unit)
        sp, m = unit["split"], int(unit["member"])
        if (self.entry.get("special") or {}).get("share_geometry") == "content":
            gid = self._shared_by_content(pts, unit, w)
        elif self.entry["geometry"] == "fixed":
            if self._fixed is None:
                nd = n_duplicates(pts)
                self.notes["verify"]["fixed_points"] = dict(n=int(len(pts)), n_duplicates=nd, md5=points_md5(pts),
                                                            first_file=unit["file"], lo=pts.min(0).tolist(),
                                                            hi=pts.max(0).tolist())
                self._fixed = (pts, w.add_geometry(pts, key="fixed"))
                self.notes["n_geometries"] += 1
            ref, gid = self._fixed
            if pts.shape != ref.shape or not np.array_equal(pts, ref):
                raise ValueError(f"{self.name}: {unit['file']} points differ from the fixed geometry "
                                 f"({self.notes['verify']['fixed_points']['first_file']}); registry geometry: fixed "
                                 "is wrong")
            self.notes["verify"]["n_files_checked_identical_points"] = \
                self.notes["verify"].get("n_files_checked_identical_points", 0) + 1
        else:
            nd = n_duplicates(pts)
            if nd:
                self.notes["n_items_with_duplicates"] += 1
                if len(self.notes["duplicates"]) < MAX_NOTE_ROWS:
                    self.notes["duplicates"].append(dict(file=unit["file"], n_dup=nd))
            gid = w.add_geometry(pts)
            self.notes["n_geometries"] += 1
        w.add_point_item(sp, gid, vals, member=m, time=-1, valid=self.valid(-1), tag=Path(unit["file"]).stem[:64])
        self.notes["n_items_written"] += 1
        self.notes["n_points_written"] += int(len(pts))
        lo, hi = self.notes["n_points_range"]
        self.notes["n_points_range"] = [int(len(pts)) if lo is None else min(lo, int(len(pts))),
                                        int(len(pts)) if hi is None else max(hi, int(len(pts)))]


# ──────────────────────────────────────────────────────────────────────────────
# Inspection (validation + token-count measurement), run inside a job
# ──────────────────────────────────────────────────────────────────────────────
def _field_summary(v):
    v = np.asarray(v, np.float64)
    fin = v[np.isfinite(v)]
    if fin.size == 0:
        return dict(n=int(v.size), n_nonfinite=int(v.size))
    q = np.quantile(fin, [0.001, 0.25, 0.5, 0.75, 0.999])
    return dict(n=int(v.size), n_nonfinite=int(v.size - fin.size), min=float(fin.min()), max=float(fin.max()),
                mean=float(fin.mean()), std=float(fin.std()), q001=float(q[0]), q25=float(q[1]), median=float(q[2]),
                q75=float(q[3]), q999=float(q[4]), iqr_std=float((q[3] - q[1]) / 1.349),
                frac_zero=float((fin == 0).mean()))


def inspect(name, n_items=20, n_max_list=(16, 32, 48), extra_checks=True, out=None):
    from ariadne.dataloader.pointcloud_patches import build_cells
    from ariadne.joint.patch_cache import base_div_for
    from ariadne.joint.registry import load_registry
    reg = load_registry()
    e = reg[name]
    conv = Converter(e, reg)
    t0 = _time.time()
    units = conv.units()
    rep = dict(dataset=name, n_units=len(units), units_seconds=_time.time() - t0,
               per_split={s: sum(u["split"] == s for u in units) for s in SPLIT_ORDER},
               first_units=units[:3], last_units=units[-3:], notes_units=json.loads(json.dumps(conv.notes, default=str)))
    patch = e["patch"]
    pick = np.unique(np.linspace(0, len(units) - 1, n_items).round().astype(int))
    items, agg = [], {}
    for k in pick.tolist():
        u = units[k]
        t1 = _time.time()
        pts, vals, _, attrs = conv.read(u)
        tr = _time.time() - t1
        rec = dict(split=u["split"], file=u["file"], member=u["member"], n_points=int(len(pts)),
                   n_duplicates=n_duplicates(pts), nonfinite=nonfinite(vals),
                   points_nonfinite=int((~np.isfinite(pts)).sum()), read_s=round(tr, 3),
                   bbox=[pts.min(0).tolist(), pts.max(0).tolist()],
                   fields={f: _field_summary(v) for f, v in vals.items()})
        rec["tokens"] = {}
        for n in n_max_list:
            t2 = _time.time()
            c = build_cells(pts, int(n), base_div_for(patch["base_div"], n) if (
                not isinstance(patch["base_div"], dict) or n in patch["base_div"]) else 8.0, int(patch["max_depth"]))
            L = len(c)
            rec["tokens"][int(n)] = dict(leaves=int(L), pts_per_token=float(len(pts) / L),
                                         max_depth_hit=int((c.depth == int(patch["max_depth"])).sum()),
                                         seconds=round(_time.time() - t2, 3))
        items.append(rec)
        for f, v in vals.items():
            agg.setdefault(f, []).append(v[np.isfinite(v)][:: max(1, len(v) // 20000)])
        print(f"[inspect] {name} {u['file']} N={len(pts)} tokens="
              f"{ {n: r['leaves'] for n, r in rec['tokens'].items()} } read {tr:.2f}s", flush=True)
    rep["items"] = items
    rep["token_summary"] = {
        int(n): dict(tokens_per_item_mean=float(np.mean([r["tokens"][n]["leaves"] for r in items])),
                     tokens_per_item_min=int(min(r["tokens"][n]["leaves"] for r in items)),
                     tokens_per_item_max=int(max(r["tokens"][n]["leaves"] for r in items)),
                     pts_per_token_mean=float(np.sum([r["n_points"] for r in items])
                                              / np.sum([r["tokens"][n]["leaves"] for r in items])),
                     build_s_mean=float(np.mean([r["tokens"][n]["seconds"] for r in items])))
        for n in n_max_list}
    rep["n_points"] = dict(min=int(min(r["n_points"] for r in items)), max=int(max(r["n_points"] for r in items)),
                           mean=float(np.mean([r["n_points"] for r in items])))
    rep["sample_field_summary"] = {f: _field_summary(np.concatenate(v)) for f, v in agg.items()}
    rep["n_items_with_nonfinite"] = int(sum(bool(r["nonfinite"]) or r["points_nonfinite"] > 0 for r in items))
    rep["n_items_with_duplicates"] = int(sum(r["n_duplicates"] > 0 for r in items))
    if extra_checks:
        rep["checks"] = _extra_checks(conv, units)
    rep["seconds"] = _time.time() - t0
    if out:
        write_json_atomic(out, rep)
    return rep


def _extra_checks(conv, units):
    name, src = conv.name, Path(conv.entry["source"])
    out = {}
    if name in ("nasa_crm", "team7_cc", "team13_cc"):
        files = [u["file"] for u in units]
        if name != "nasa_crm":
            files = files[::max(1, len(files) // 200)]
        md5, bimag = {}, []
        for f in files:
            with open_h5(src / f) as h:
                p = np.stack([np.asarray(h[x][()], np.float32) for x in conv.point_paths], 1)
                md5.setdefault(points_md5(p), []).append(f)
                if name == "team13_cc":
                    bimag.append(max(float(np.abs(h[f"volume/B_imag_{c}"][()]).max()) for c in "xyz"))
        out["points_md5_groups"] = {k: dict(n=len(v), first=v[0]) for k, v in md5.items()}
        out["n_files_checked"] = len(files)
        if bimag:
            out["B_imag_max_abs_over_checked"] = float(max(bimag))
    if name == "naca2412":
        # does the mesh repeat across the conditions of one shape?
        by = {}
        for u in units:
            by.setdefault(u["member"] // 10 ** 7, []).append(u["file"])
        res = {}
        for p in sorted(by)[:3]:
            fs = by[p][:4]
            md = []
            for f in fs:
                with open_h5(src / f) as h:
                    md.append((points_md5(np.stack([h[_V + "x"][()], h[_V + "y"][()]], 1)),
                               int(h[_V + "x"].shape[0]), float(h.attrs.get("CL", np.nan))))
            res[int(p)] = dict(files=fs, md5_distinct=len({m[0] for m in md}), n_points=[m[1] for m in md],
                               CL=[m[2] for m in md])
        out["mesh_per_condition"] = res
    if name == "superwing":
        idx = superwing_index(conv.entry["source"])
        by = {}
        for f, r in idx.items():
            by.setdefault(r[1], []).append(f)
        res = {}
        for d in sorted(by)[:5]:
            fs = sorted(by[d])[:4]
            md = []
            for f in fs:
                with h5py.File(src / f, "r") as h:
                    md.append(points_md5(np.stack([h[_S + c][()] for c in "xyz"], 1)))
            res[int(d)] = dict(files=fs, md5_distinct=len(set(md)), conds=[idx[f][2:] for f in fs])
        out["coords_within_design"] = res
    if name in ("drivaernet", "shift_pump", "superwing"):
        u = units[0]
        with h5py.File(src / u["file"], "r") as h:
            out["surface_datasets"] = {k: [list(h["surface"][k].shape), dict((a, str(b)) for a, b in
                                                                             h["surface"][k].attrs.items())]
                                       for k in h["surface"].keys()}
    if conv.entry.get("unit_family") in ("emmi_wing", "hiliftaeroml", "drivaerml", "shift_suv", "shift_battery") \
            or name == "superwing_vol":
        u = units[0]
        with h5py.File(src / u["file"], "r") as h:
            for g in ("surface", "volume"):
                out[f"{g}_datasets"] = {k: [list(h[g][k].shape), dict((a, str(b)[:120]) for a, b in
                                                                      h[g][k].attrs.items())] for k in h[g].keys()}
            out["root_attrs"] = {k: str(v)[:200] for k, v in h.attrs.items()}
    return out


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m ariadne.joint.converters.h5_schema")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("index")
    s.add_argument("--dataset", required=True)
    s.add_argument("--workers", type=int, default=32)
    s = sub.add_parser("inspect")
    s.add_argument("--dataset", required=True)
    s.add_argument("--n", type=int, default=20)
    s.add_argument("--nmax", default="16,32,48")
    s.add_argument("--out", required=True)
    s.add_argument("--no-extra", action="store_true")
    a = p.parse_args(argv)
    from ariadne.joint.registry import load_registry
    reg = load_registry()
    if a.cmd == "index":
        e = reg[a.dataset]
        if a.dataset == "superwing":
            idx = superwing_index(e["source"], build=True, workers=a.workers)
            print(f"superwing index: {len(idx)} files")
        elif a.dataset == "naca2412":
            fl = naca_filelist(e["source"], build=True)
            print(f"naca2412 file list: {len(fl)} files")
        elif e.get("unit_family") == "shift_battery":
            idx = shift_battery_index(e["source"], build=True, workers=a.workers)
            print(f"shift_battery index: {len(idx)} files")
        else:
            raise SystemExit(f"no index for {a.dataset}")
    elif a.cmd == "inspect":
        rep = inspect(a.dataset, a.n, [int(x) for x in a.nmax.split(",")], not a.no_extra, a.out)
        print(json.dumps(dict(dataset=rep["dataset"], per_split=rep["per_split"], token_summary=rep["token_summary"],
                              n_points=rep["n_points"], nonfinite_items=rep["n_items_with_nonfinite"],
                              dup_items=rep["n_items_with_duplicates"], checks=rep.get("checks")), indent=1,
                         default=str))


if __name__ == "__main__":
    sys.exit(main())
