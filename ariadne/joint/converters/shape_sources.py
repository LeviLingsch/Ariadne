"""Raw access to the public shape datasets as downloaded by scripts/joint/shapes_download.sh (19 Oct 2026).

  <RAW>/abc/abc_<chunk>_obj_v00.7z      ABC OBJ chunks (only models with an OBJ: 7,168 in chunk 0000); 35 solid LZMA2
                                        blocks per chunk, ~73 GB unpacked, so files are extracted per task
  <RAW>/thingi10k/Thingi10K_npz.tar.gz  npz/<file_id>.npz (vertices, facets) + metadata/*.csv
  <RAW>/gso/<name>.zip                  meshes/model.obj (+ textures, not read) + fuel_models_listing.json
RAW = /path/to/raw_data/shapes; a file past the 50 GB lab cap would be in $SCRATCH/ariadne/shapes_raw.

members(dataset) -> the sorted member list [{member, key, chunk}] (ABC in archive order); Raw(dataset, tmpdir) loads
(V, F) per member after prepare(members) (ABC: 7z extraction of exactly those files to tmpdir; Thingi10K: one pass over
the tar.gz keeping those npz files in memory).
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import tarfile
import time
from pathlib import Path

import numpy as np

from ariadne.joint.converters import shape_mesh as SM

RAW = Path(os.environ.get("SHAPES_RAW", "/path/to/raw_data/shapes"))
OVERFLOW = Path(os.environ.get("SCRATCH", "/path/to/scratch")) / "ariadne" / "shapes_raw"
Z7 = os.environ.get("SHAPES_7Z", "/path/to/software/stacks/2025-06/linux-ubuntu22.04-x86_64_v3/gcc-12.2.0/"
                    "p7zip-17.05-rigrdqlfz7evccojnsno5xqc3vxfh42t/bin/7z")
ABC_CHUNKS = ("0000", "0001", "0002", "0003", "0004")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def raw_file(ds, name):
    for d in (RAW / ds, OVERFLOW / ds):
        if (d / name).exists():
            return d / name
    raise FileNotFoundError(f"{name} not in {RAW / ds} or {OVERFLOW / ds}")


def abc_listing(chunk, cache_dir=None):
    """[(path in archive, size)] of the chunk's OBJ files in archive order (cached as JSON in cache_dir)."""
    cache = Path(cache_dir) / f"listing_{chunk}.json" if cache_dir else None
    if cache is not None and cache.exists():
        return json.loads(cache.read_text())
    arc = raw_file("abc", f"abc_{chunk}_obj_v00.7z")
    out = subprocess.run([Z7, "l", "-slt", "-ba", str(arc)], check=True, capture_output=True, text=True).stdout
    rows, cur = [], {}
    for line in out.splitlines() + [""]:
        if not line.strip():
            if cur.get("Path", "").endswith(".obj"):
                rows.append([cur["Path"], int(cur.get("Size", 0) or 0)])
            cur = {}
            continue
        k, _, v = line.partition(" = ")
        cur[k.strip()] = v.strip()
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_name(f".{cache.name}.{os.getpid()}")
        tmp.write_text(json.dumps(rows))
        os.replace(tmp, cache)
    return rows


def members(ds, chunks=ABC_CHUNKS, cache_dir=None):
    if ds == "abc":
        out = []
        for c in chunks:
            for path, size in abc_listing(c, cache_dir):
                out.append(dict(member=int(Path(path).name.split("_")[0]), key=path, chunk=c))
        return out
    if ds == "thingi10k":
        ids = sorted(int(x) for x in (RAW / "thingi10k/metadata/file_ids.txt").read_text().split())
        return [dict(member=i, key=f"npz/{i}.npz", chunk="npz") for i in ids]
    if ds == "gso":
        listing = json.loads((RAW / "gso/fuel_models_listing.json").read_text())
        names = sorted(m["name"] for m in listing if m["owner"] == "GoogleResearch")
        return [dict(member=i, key=f"{n}.zip", chunk="zip") for i, n in enumerate(names)]
    raise ValueError(f"unknown shape dataset {ds}")


def thingi_meta():
    """-> ({file_id: geometry_data row}, {file_id: input_summary row (Thing ID, License, Link, ...)})."""
    g = {int(r["file_id"]): r for r in csv.DictReader(open(RAW / "thingi10k/metadata/geometry_data.csv"))}
    s = {int(r["ID"]): r for r in csv.DictReader(open(RAW / "thingi10k/metadata/input_summary.csv"))}
    return g, s


class Raw:
    def __init__(self, ds, tmpdir):
        self.ds, self.tmp = ds, Path(tmpdir)
        self.have = {}

    def prepare(self, mem):
        mem = [m for m in mem if m["key"] not in self.have]
        if not mem:
            return
        if self.ds == "abc":
            for c in sorted({m["chunk"] for m in mem}):
                keys = [m["key"] for m in mem if m["chunk"] == c]
                dst = self.tmp / f"abc_{c}"
                dst.mkdir(parents=True, exist_ok=True)
                lst = self.tmp / f"abc_{c}_{os.getpid()}.lst"
                lst.write_text("\n".join(keys) + "\n")
                t0 = time.time()
                subprocess.run([Z7, "x", str(raw_file("abc", f"abc_{c}_obj_v00.7z")), f"-o{dst}", f"-i@{lst}", "-y",
                                "-bd", "-bso0", "-bsp0"], check=True)
                log(f"extracted {len(keys)} files of ABC chunk {c} in {time.time() - t0:.0f} s")
                for k in keys:
                    self.have[k] = dst / k
        elif self.ds == "thingi10k":
            want = {m["key"] for m in mem}
            got = 0
            t0 = time.time()
            with tarfile.open(raw_file("thingi10k", "Thingi10K_npz.tar.gz"), "r|gz") as tf:
                for ti in tf:
                    if ti.name in want and ti.isfile():
                        self.have[ti.name] = tf.extractfile(ti).read()
                        got += 1
                        if got == len(want):
                            break
            log(f"read {got} / {len(want)} npz files from the Thingi10K tar in {time.time() - t0:.0f} s")

    def load(self, m):
        if self.ds == "abc":
            p = self.have.get(m["key"])
            if p is None or not Path(p).exists():
                raise FileNotFoundError(m["key"])
            return SM.parse_obj(Path(p).read_bytes())
        if self.ds == "thingi10k":
            return SM.load_npz(self.have[m["key"]])
        return SM.load_gso_zip(raw_file("gso", m["key"]))

    def release(self, m):
        p = self.have.pop(m["key"], None)
        if self.ds == "abc" and p is not None and Path(p).exists():
            Path(p).unlink()

    def cleanup(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


def describe(rec, V, F):
    """Dedup descriptor (exact copies), a coarse group key (near-duplicates share a split), sharp-edge totals."""
    b = rec["bbox_sorted"]
    rec["desc"] = [rec["n_faces"], round(rec["area"], 4), round(rec["volume"], 4)] + [round(x, 4) for x in b]
    rec["group_desc"] = [round(rec["area"], 2), round(rec["volume"], 2)] + [round(x, 2) for x in b]
    E, ang = SM.sharp_edges(V, F)
    L = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1) if len(E) else np.zeros(0)
    rec["sharp_edges"] = int(len(E))
    rec["sharp_length"] = round(float(L.sum()), 5)


def check_member(ds, m, raw, meta):
    """-> (record, (V, F) normalised + outward-oriented, or None). Stage 1 (shapes_index.py) and the converter both
    call this, so they give the same verdict and orientation."""
    rec = dict(dataset=ds, member=m["member"], key=m["key"], chunk=m["chunk"])
    try:
        V, F = raw.load(m)
    except Exception as ex:                                            # noqa: BLE001
        rec.update(status="load_error", error=repr(ex)[:200])
        return rec, None
    extra = None
    if meta is not None:
        g, s = meta
        gm, sm = g.get(m["member"], {}), s.get(m["member"], {})
        rec.update(thing_id=int(sm["Thing ID"]) if sm else None, licence=sm.get("License"),
                   self_intersections=int(gm["num_self_intersections"]) if gm else None)
        if gm and int(gm["num_self_intersections"]) > 0:
            extra = "self_intersecting_metadata"
    try:
        r, mesh = SM.check_mesh(V, F, np.random.default_rng([m["member"], 11]), extra_drop=extra)
        rec.update(r)
        if mesh is not None:
            describe(rec, *mesh)
        return rec, mesh
    except Exception as ex:                                            # noqa: BLE001
        rec.update(status="check_error", error=repr(ex)[:200])
        return rec, None
