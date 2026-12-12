"""vtu reader family: VTK XML UnstructuredGrid (.vtu) cases -> joint POINT shards (converted once).

Dataset (registry reader: vtu):

  waverider   unstruct_data/waverider/mach_{5,6,8}/waverider_<id>.vtu, one steady hypersonic case per file:
              half-model flow domain of polyhedral cells (VTK 42), 1.9-3.2M nodes, Float64 node data
              (Pressure, Density, Temperature, Velocity_0/1/2 used; MachNumber, VelocityMagnitude, GradMach*,
              GradRho* skipped). Geometry ids are 1-BASED file ids 1..100; id 63 is missing at every Mach and 40 at
              Mach 5 (296 cases). member = 1000 * mach + id; key = id. The mesh differs per geometry AND per Mach
              -> one LOCAL geometry per case.

Reading: the files are XML with base64-encoded, zlib-compressed APPENDED arrays (header_type UInt32). read_vtu()
decodes only the requested arrays (the node coordinates and the 6 fields) straight from their offsets, never the
cell topology (connectivity / face_connectivity / polyhedron_*, about half of each file): ~10 large sequential reads
per file and ~0.4 GB of RAM instead of materialising the polyhedral mesh. check_against_vtk() confirms the result is
bit-identical to vtkXMLUnstructuredGridReader.

Per case (process):
  1. read the Float64 node coordinates and fields; non-finite rows are excluded and COUNTED (notes; > 1% raises)
  2. FULL-RESOLUTION archive (registry special.full_archive): <root>/waverider/full/mach<M>/waverider_<id>.h5 with
     points (N, 3) f32, values (N, F) f32, sub_idx (n,) i64 (the subsample below, indices into the full arrays),
     attrs. Not listed in the manifest, so stage_to_local never copies it; `run clean` deletes it with the dataset.
  3. subsample `subsample.points.n` nodes: default_rng(zlib.crc32(f"{mach}_{id}".encode())).choice(pool, n,
     replace=False), sorted (original node order kept) -> the joint item (every split): LOCAL geometry + values.

CLI (run inside a job: it reads 20 cases of ~0.8 GB):
  python -m ariadne.joint.converters.vtu inspect --dataset waverider --n 20 --out report.json [--vtk-check]
"""
from __future__ import annotations

import argparse
import binascii
import json
import os
import re
import resource
import socket
import time as _time
import zlib
from pathlib import Path

import h5py
import numpy as np

from ariadne.joint.format import source_fingerprint, write_json_atomic
from ariadne.joint.run import ConverterBase

SPLIT_ORDER = ("train", "val", "test", "calib")
FILE_RE = re.compile(r"waverider_(\d+)\.vtu")
DIR_RE = re.compile(r"mach_(\d+)")
VTK_TYPES = {"Float64": "<f8", "Float32": "<f4", "Int64": "<i8", "Int32": "<i4", "UInt64": "<u8", "UInt32": "<u4",
             "Int16": "<i2", "UInt16": "<u2", "Int8": "i1", "UInt8": "u1"}
MAX_NONFINITE_FRAC = 0.01
HEADER_SCAN = 1 << 16


# ──────────────────────────────────────────────────────────────────────────────
# VTU (XML, appended base64 + zlib) reader
# ──────────────────────────────────────────────────────────────────────────────
def _attrs(tag):
    return dict(re.findall(r'(\w+)="([^"]*)"', tag))


def vtu_header(path):
    """Parse the XML header -> dict(n_points, n_cells, header_type, compressor, data_start (byte offset of the
    first appended character after '_'), arrays {name: dict(section, type, ncomp, offset)}, point_data [names])."""
    with open(path, "rb") as f:
        head = f.read(HEADER_SCAN)
        while b"<AppendedData" not in head:
            more = f.read(HEADER_SCAN)
            if not more:
                raise ValueError(f"{path}: no <AppendedData> section")
            head += more
    txt = head.decode("latin-1")
    root = _attrs(re.search(r"<VTKFile\b[^>]*>", txt).group(0))
    if root.get("byte_order", "LittleEndian") != "LittleEndian":
        raise ValueError(f"{path}: byte_order {root.get('byte_order')} not supported")
    if root.get("compressor", "vtkZLibDataCompressor") != "vtkZLibDataCompressor":
        raise ValueError(f"{path}: compressor {root.get('compressor')} not supported")
    app = re.search(r'<AppendedData\b([^>]*)>\s*_', txt)
    if app is None:
        raise ValueError(f"{path}: appended data marker not found in the first {len(head)} bytes")
    enc = _attrs(app.group(0)).get("encoding", "raw")
    if enc != "base64":
        raise ValueError(f"{path}: appended encoding {enc!r} not supported (base64 only)")
    piece = _attrs(re.search(r"<Piece\b[^>]*>", txt).group(0))
    sections = {}
    for sec in ("PointData", "CellData", "Points", "Cells", "FieldData"):
        m = re.search(rf"<{sec}\b[^>]*>(.*?)</{sec}>", txt, re.S)
        if m:
            sections[sec] = (m.start(1), m.end(1))
    arrays, point_data = {}, []
    for m in re.finditer(r"<(?:Data)?Array\b[^>]*>", txt[:app.start()]):
        a = _attrs(m.group(0))
        if "offset" not in a:
            continue
        sec = next((s for s, (lo, hi) in sections.items() if lo <= m.start() < hi), None)
        name = a.get("Name", "")
        key = name if sec in ("PointData", "Points") else f"{sec}/{name}"
        arrays[key] = dict(section=sec, type=a.get("type"), ncomp=int(a.get("NumberOfComponents", 1)),
                           offset=int(a["offset"]), range=[a.get("RangeMin"), a.get("RangeMax")])
        if sec == "PointData":
            point_data.append(name)
    return dict(n_points=int(piece["NumberOfPoints"]), n_cells=int(piece["NumberOfCells"]),
                header_type=root.get("header_type", "UInt32"), data_start=len(head[:app.end()]),
                arrays=arrays, point_data=point_data, version=root.get("version"))


def _read_array(f, data_start, spec, n_tuples, header_type):
    """Decode one appended base64 + zlib array (VTK layout: base64(header) then base64(compressed blocks))."""
    hsz = 8 if header_type == "UInt64" else 4
    hdt = "<u8" if hsz == 8 else "<u4"
    f.seek(data_start + spec["offset"])
    first = f.read(16)                                       # 12 bytes >= the first header int (block count)
    nb = int(np.frombuffer(binascii.a2b_base64(first)[:hsz], hdt)[0])
    hbytes = (3 + nb) * hsz
    hlen = 4 * -(-hbytes // 3)
    f.seek(data_start + spec["offset"])
    hdr = np.frombuffer(binascii.a2b_base64(f.read(hlen)), hdt)
    if int(hdr[0]) != nb or len(hdr) != 3 + nb:
        raise ValueError("corrupt array header")
    bs, last = int(hdr[1]), int(hdr[2])
    comp = hdr[3:].astype(np.int64)
    total = int(comp.sum())
    raw = binascii.a2b_base64(f.read(4 * -(-total // 3)))
    if len(raw) < total:
        raise ValueError(f"truncated array data ({len(raw)} < {total} bytes)")
    ends = np.cumsum(comp)
    starts = ends - comp
    out = bytearray()
    for k in range(nb):
        blk = zlib.decompress(raw[int(starts[k]):int(ends[k])])
        want = (last if (k == nb - 1 and last) else bs)
        if len(blk) != want:
            raise ValueError(f"block {k}: {len(blk)} bytes, expected {want}")
        out += blk
    dt = np.dtype(VTK_TYPES[spec["type"]])
    arr = np.frombuffer(bytes(out), dt)
    if arr.size != n_tuples * spec["ncomp"]:
        raise ValueError(f"array has {arr.size} values, expected {n_tuples} x {spec['ncomp']}")
    return arr.reshape(n_tuples, spec["ncomp"]) if spec["ncomp"] > 1 else arr


def read_vtu(path, names, header=None):
    """-> (header, {name: ndarray}) for node arrays `names` ('Points' = coordinates (N, 3)); cells never read."""
    h = header or vtu_header(path)
    miss = [n for n in names if n not in h["arrays"]]
    if miss:
        raise KeyError(f"{path}: arrays {miss} not in {sorted(h['arrays'])}")
    out = {}
    with open(path, "rb", buffering=0) as f:
        for n in sorted(names, key=lambda x: h["arrays"][x]["offset"]):
            out[n] = _read_array(f, h["data_start"], h["arrays"][n], h["n_points"], h["header_type"])
    return h, out


def check_against_vtk(path, names):
    """Read the file with vtkXMLUnstructuredGridReader (whole mesh) and compare -> dict (bit-identical flags,
    peak RSS / seconds of both readers)."""
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy
    t0 = _time.time()
    _, mine = read_vtu(path, ["Points"] + list(names))
    t_mine = _time.time() - t0
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    t0 = _time.time()
    r = vtk.vtkXMLUnstructuredGridReader()
    r.SetFileName(str(path))
    r.Update()
    g = r.GetOutput()
    t_vtk = _time.time() - t0
    rss1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    res = dict(file=str(path), n_points_vtk=int(g.GetNumberOfPoints()), n_cells_vtk=int(g.GetNumberOfCells()),
               seconds_mine=round(t_mine, 2), seconds_vtk=round(t_vtk, 2),
               vtk_extra_peak_rss_gb=round((rss1 - rss0) / 2 ** 20, 2),
               cell_types=sorted({int(x) for x in np.unique(vtk_to_numpy(g.GetCellTypesArray()))}))
    res["points_identical"] = bool(np.array_equal(vtk_to_numpy(g.GetPoints().GetData()), mine["Points"]))
    pd = g.GetPointData()
    res["fields_identical"] = {n: bool(np.array_equal(vtk_to_numpy(pd.GetArray(n)), mine[n])) for n in names}
    return res


# ──────────────────────────────────────────────────────────────────────────────
# Converter
# ──────────────────────────────────────────────────────────────────────────────
def subsample_seed(mach, gid):
    return zlib.crc32(f"{int(mach)}_{int(gid)}".encode())


def subsample_index(n_pool, n, mach, gid):
    """Sorted indices into the pool of finite nodes (all of them if n >= n_pool)."""
    if n is None or n >= n_pool:
        return np.arange(n_pool, dtype=np.int64)
    rng = np.random.default_rng(subsample_seed(mach, gid))
    return np.sort(rng.choice(n_pool, size=int(n), replace=False)).astype(np.int64)


def n_duplicate_rows(x):
    """Number of rows equal to an earlier row (exact)."""
    if len(x) < 2:
        return 0
    v = np.ascontiguousarray(x).view(np.dtype((np.void, x.dtype.itemsize * x.shape[1]))).ravel()
    return int(len(v) - len(np.unique(v)))


class Converter(ConverterBase):
    """waverider (registry reader: vtu). One unit = one case (mach, geometry id)."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        if self.name != "waverider":
            raise ValueError(f"vtu converter knows only waverider, not {self.name}")
        self.fields = list(self.entry["fields"])
        self.special = dict(self.entry.get("special") or {})
        sub = self.entry.get("subsample") or {}
        self.n_points_sub = int((sub.get("points") or {}).get("n", 0)) or None
        self.notes = {"verify": {}, "cases": {}, "nonfinite": {}, "full_archive": {"files": 0, "bytes": 0}}

    # cases on disk
    def cases(self):
        """[(mach, gid, relpath)] sorted by (mach, gid)."""
        src = Path(self.entry["source"])
        machs = self.special.get("machs")
        out = []
        dirs = sorted((d for d in os.listdir(src) if DIR_RE.fullmatch(d)), key=lambda d: int(DIR_RE.fullmatch(d).group(1)))
        for d in dirs:
            m = int(DIR_RE.fullmatch(d).group(1))
            if machs and m not in machs:
                continue
            for fn in os.listdir(src / d):
                mm = FILE_RE.fullmatch(fn)
                if mm:
                    out.append((m, int(mm.group(1)), f"{d}/{fn}"))
                elif fn.endswith(".vtu"):
                    raise ValueError(f"waverider: unexpected file name {d}/{fn}")
        out.sort()
        return out

    def fingerprint(self):
        return source_fingerprint(self.entry["source"], files=[c[2] for c in self.cases()])

    def units(self):
        cs = self.cases()
        machs = sorted({c[0] for c in cs})
        gids = sorted({c[1] for c in cs})
        members = np.array([1000 * m + g for m, g, _ in cs], np.int64)
        keys = np.array([g for _, g, _ in cs], np.int64)
        if len(np.unique(members)) != len(members) or (np.diff(members) <= 0).any():
            raise ValueError("waverider: members not unique / sorted")
        v = self.notes["verify"]
        v["geometry_ids"] = dict(one_based=bool(min(gids) == 1), min=int(min(gids)), max=int(max(gids)),
                                 n_unique=len(gids), missing=sorted(set(range(min(gids), max(gids) + 1)) - set(gids)),
                                 per_mach={int(m): int(sum(c[0] == m for c in cs)) for m in machs},
                                 missing_per_mach={int(m): sorted(set(gids) - {c[1] for c in cs if c[0] == m})
                                                   for m in machs})
        v["n_cases"] = len(cs)
        sp = self.split_members(ids=members, keys=keys)
        by = {1000 * m + g: (m, g, rel) for m, g, rel in cs}
        out = []
        for s in SPLIT_ORDER:
            for mem in sp.get(s, []):
                m, g, rel = by[int(mem)]
                out.append(dict(split=s, member=int(mem), mach=int(m), gid=int(g), file=rel))
        return out

    def process(self, unit, w):
        t0 = _time.time()
        path = Path(self.source) / unit["file"]
        mach, gid, split, member = unit["mach"], unit["gid"], unit["split"], unit["member"]
        hdr, arr = read_vtu(path, ["Points"] + self.fields)
        t_read = _time.time() - t0
        pts = arr.pop("Points")
        vals = np.stack([arr.pop(f) for f in self.fields], 1)          # (N, F) float64
        N = len(pts)
        fin = np.isfinite(pts).all(1) & np.isfinite(vals).all(1)
        n_bad = int(N - fin.sum())
        if n_bad:
            self.notes["nonfinite"][str(member)] = dict(
                file=unit["file"], n_rows=n_bad, per_field={f: int((~np.isfinite(vals[:, k])).sum())
                                                            for k, f in enumerate(self.fields)},
                points=int((~np.isfinite(pts)).any(1).sum()))
            print(f"[vtu] {unit['file']}: {n_bad} non-finite node rows EXCLUDED", flush=True)
            if n_bad > MAX_NONFINITE_FRAC * N:
                raise ValueError(f"{unit['file']}: {n_bad}/{N} non-finite node rows (> {MAX_NONFINITE_FRAC:.0%})")
        pool = np.flatnonzero(fin) if n_bad else None
        n_pool = N - n_bad
        sub = subsample_index(n_pool, self.n_points_sub, mach, gid)
        idx = pool[sub] if pool is not None else sub                    # indices into the FULL node arrays
        pts32 = pts.astype(np.float32)
        if self.special.get("full_archive", True):
            self._write_full(w, unit, pts32, vals, idx, n_bad, hdr, path)
        p = pts32[idx]
        g = w.add_geometry(p)
        w.add_point_item(split, g, vals[idx], member=member, time=-1, valid=self.valid(-1),
                         tag=f"mach{mach}/waverider_{gid}")
        self.notes["cases"][str(member)] = dict(file=unit["file"], split=split, n_points=int(N), n_cells=hdr["n_cells"],
                                                n_sub=int(len(idx)), n_nonfinite=n_bad,
                                                dup_sub_f32=n_duplicate_rows(p), read_s=round(t_read, 2),
                                                total_s=round(_time.time() - t0, 2))
        if "point_data" not in self.notes["verify"]:
            self.notes["verify"]["point_data"] = hdr["point_data"]
            self.notes["verify"]["header_type"] = hdr["header_type"]
        elif hdr["point_data"] != self.notes["verify"]["point_data"]:
            raise ValueError(f"{unit['file']}: point data {hdr['point_data']} differ from the first case")
        self.notes["verify"]["peak_rss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 2)

    def _write_full(self, w, unit, pts32, vals, idx, n_bad, hdr, path):
        d = Path(w.dir) / "full" / f"mach{unit['mach']}"
        d.mkdir(parents=True, exist_ok=True)
        out = d / f"waverider_{unit['gid']:03d}.h5"
        tmp = out.with_name(f".{out.name}.tmp{os.getpid()}")
        st = os.stat(path)
        with h5py.File(tmp, "w") as f:
            f.create_dataset("points", data=pts32)
            f.create_dataset("values", data=vals.astype(np.float32))
            f.create_dataset("sub_idx", data=idx.astype(np.int64))
            if n_bad:
                f.create_dataset("finite", data=np.isfinite(vals).all(1) & np.isfinite(pts32).all(1))
            f.attrs.update(dict(format="phaedra-joint-v1-full", dataset=self.name, fields=json.dumps(self.fields),
                                mach=int(unit["mach"]), geometry_id=int(unit["gid"]), member=int(unit["member"]),
                                split=unit["split"], source=str(Path(self.entry["source"]) / unit["file"]),
                                source_size=int(st.st_size), source_mtime=float(st.st_mtime),
                                n_points=int(len(pts32)), n_cells=int(hdr["n_cells"]), n_nonfinite_rows=int(n_bad),
                                subsample_seed=int(subsample_seed(unit["mach"], unit["gid"])),
                                note="float32 cast of the Float64 VTU node data; sub_idx = the node indices of the "
                                     "joint-cache item (its points == points[sub_idx])",
                                created=_time.strftime("%Y-%m-%dT%H:%M:%S"), host=socket.gethostname()))
        os.replace(tmp, out)
        fa = self.notes["full_archive"]
        fa["files"] += 1
        fa["bytes"] += int(out.stat().st_size)


# ──────────────────────────────────────────────────────────────────────────────
# Inspection (verify list, token counts, value ranges)
# ──────────────────────────────────────────────────────────────────────────────
def _summ(v):
    v = np.asarray(v, np.float64)
    q = np.quantile(v, [0.0, 0.001, 0.25, 0.5, 0.75, 0.999, 1.0])
    return dict(min=float(q[0]), q001=float(q[1]), q25=float(q[2]), median=float(q[3]), q75=float(q[4]),
                q999=float(q[5]), max=float(q[6]), mean=float(v.mean()), std=float(v.std()))


def inspect(n=20, nmax=(16, 32, 48), out=None, vtk_check=False, full_tokens=4):
    from ariadne.dataloader.pointcloud_patches import build_cells
    from ariadne.joint.patch_cache import build_patch_cache
    from ariadne.joint.registry import load_registry
    reg = load_registry()
    e = reg["waverider"]
    conv = Converter(e, reg)
    units = conv.units()
    per = {}
    for u in units:
        per[u["split"]] = per.get(u["split"], 0) + 1
    pick = [units[int(round(i))] for i in np.linspace(0, len(units) - 1, n)]
    patch = e["patch"]
    reg_nmax = [int(x) for x in patch["n_max"]]
    all_n = sorted(set(int(x) for x in nmax) | set(reg_nmax))
    rep = dict(dataset="waverider", n_units=len(units), per_split=per, verify=conv.notes["verify"],
               split_geometry_ids={s: sorted({u["gid"] for u in units if u["split"] == s}) for s in per},
               split_members={s: [u["member"] for u in units if u["split"] == s] for s in per}, items=[])
    agg = {f: [] for f in conv.fields}
    t00 = _time.time()
    for j, u in enumerate(pick):
        t0 = _time.time()
        hdr, arr = read_vtu(Path(e["source"]) / u["file"], ["Points"] + conv.fields)
        tr = _time.time() - t0
        pts = arr["Points"]
        vals = np.stack([arr[f] for f in conv.fields], 1)
        fin = np.isfinite(pts).all(1) & np.isfinite(vals).all(1)
        sub = subsample_index(int(fin.sum()), conv.n_points_sub, u["mach"], u["gid"])
        idx = np.flatnonzero(fin)[sub]
        p32 = pts.astype(np.float32)
        ps = p32[idx]
        rec = dict(file=u["file"], split=u["split"], member=u["member"], n_points=int(len(pts)), n_sub=int(len(idx)),
                   n_cells=hdr["n_cells"], read_s=round(tr, 2), n_nonfinite_rows=int((~fin).sum()),
                   nonfinite_per_field={f: int((~np.isfinite(vals[:, k])).sum()) for k, f in enumerate(conv.fields)},
                   dup_full_f64=n_duplicate_rows(pts), dup_full_f32=n_duplicate_rows(p32),
                   dup_sub_f32=n_duplicate_rows(ps), bbox_lo=pts.min(0).tolist(), bbox_hi=pts.max(0).tolist(),
                   ranges={f: [float(np.nanmin(vals[:, k])), float(np.nanmax(vals[:, k]))]
                           for k, f in enumerate(conv.fields)},
                   tokens_sub={}, tokens_full={})
        for nm in all_n:
            t1 = _time.time()
            c = build_cells(ps, nm, float(patch["base_div"]), int(patch["max_depth"]))
            rec["tokens_sub"][nm] = dict(leaves=len(c), pts_per_token=round(len(ps) / len(c), 3),
                                         max_depth_hit=int((c.depth == int(patch["max_depth"])).sum()),
                                         over_nmax=int((c.count > nm).sum()), seconds=round(_time.time() - t1, 2))
        if j < full_tokens:
            for nm in all_n:
                t1 = _time.time()
                c = build_cells(p32[fin], nm, float(patch["base_div"]), int(patch["max_depth"]))
                rec["tokens_full"][nm] = dict(leaves=len(c), pts_per_token=round(int(fin.sum()) / len(c), 3),
                                              seconds=round(_time.time() - t1, 2))
        if j < 2:
            t1 = _time.time()
            caches = build_patch_cache(ps, reg_nmax, patch["base_div"], int(patch["max_depth"]), int(patch["knn"]),
                                       n_phases=1, key="inspect")
            cb = sum(c.nbytes for c in caches.values())
            rec["cache_bytes_per_point"] = round(cb / len(ps), 2)
            rec["cache_build_s"] = round(_time.time() - t1, 2)
            rec["cache_per_nmax_bytes_per_point"] = {int(k[0]): round(c.nbytes / len(ps), 2) for k, c in caches.items()}
        for k, f in enumerate(conv.fields):
            agg[f].append(vals[idx, k][::16])
        rep["items"].append(rec)
        print(f"[inspect] {j + 1}/{len(pick)} {u['file']} N={len(pts)} read {tr:.1f}s tokens_sub="
              f"{ {k: r['leaves'] for k, r in rec['tokens_sub'].items()} } dup_sub={rec['dup_sub_f32']} "
              f"nonfinite={rec['n_nonfinite_rows']}", flush=True)
    items = rep["items"]
    rep["token_summary_sub"] = {
        nm: dict(tokens_per_item_mean=float(np.mean([r["tokens_sub"][nm]["leaves"] for r in items])),
                 tokens_per_item_min=int(min(r["tokens_sub"][nm]["leaves"] for r in items)),
                 tokens_per_item_max=int(max(r["tokens_sub"][nm]["leaves"] for r in items)),
                 pts_per_token=float(sum(r["n_sub"] for r in items)
                                     / sum(r["tokens_sub"][nm]["leaves"] for r in items)),
                 max_depth_hit_items=int(sum(r["tokens_sub"][nm]["max_depth_hit"] > 0 for r in items)))
        for nm in all_n}
    fr = [r for r in items if r["tokens_full"]]
    rep["token_summary_full"] = {
        nm: dict(n_items=len(fr), tokens_per_item_mean=float(np.mean([r["tokens_full"][nm]["leaves"] for r in fr])),
                 pts_per_token=float(np.sum([r["n_points"] for r in fr]) / np.sum([r["tokens_full"][nm]["leaves"]
                                                                                   for r in fr])),
                 build_s_mean=float(np.mean([r["tokens_full"][nm]["seconds"] for r in fr])))
        for nm in all_n} if fr else {}
    rep["n_points"] = _summ([r["n_points"] for r in items])
    rep["n_items_nonfinite"] = int(sum(r["n_nonfinite_rows"] > 0 for r in items))
    rep["dup_full_f64_total"] = int(sum(r["dup_full_f64"] for r in items))
    rep["dup_sub_f32_total"] = int(sum(r["dup_sub_f32"] for r in items))
    rep["sample_field_summary"] = {f: _summ(np.concatenate(v)) for f, v in agg.items()}
    if vtk_check:
        small = min(pick, key=lambda u: os.path.getsize(Path(e["source"]) / u["file"]))
        rep["vtk_check"] = check_against_vtk(Path(e["source"]) / small["file"], conv.fields)
        print("[inspect] vtk check:", json.dumps(rep["vtk_check"]), flush=True)
    rep["peak_rss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 2)
    rep["seconds"] = round(_time.time() - t00, 1)
    if out:
        write_json_atomic(out, rep)
    return rep


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m ariadne.joint.converters.vtu")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("inspect")
    s.add_argument("--dataset", default="waverider")
    s.add_argument("--n", type=int, default=20)
    s.add_argument("--nmax", default="16,32,48")
    s.add_argument("--full-tokens", type=int, default=4)
    s.add_argument("--vtk-check", action="store_true")
    s.add_argument("--out", required=True)
    a = p.parse_args(argv)
    rep = inspect(a.n, [int(x) for x in a.nmax.split(",")], a.out, a.vtk_check, a.full_tokens)
    print(json.dumps({k: rep[k] for k in ("per_split", "verify", "split_geometry_ids", "token_summary_sub",
                                          "token_summary_full", "n_points", "n_items_nonfinite", "dup_full_f64_total",
                                          "dup_sub_f32_total", "sample_field_summary", "peak_rss_gb", "seconds")
                      if k in rep}, indent=1, default=str))
    if "vtk_check" in rep:
        print(json.dumps(rep["vtk_check"], indent=1))


if __name__ == "__main__":
    main()
