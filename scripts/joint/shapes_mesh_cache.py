#!/usr/bin/env python
"""Cache the shape corpus's source meshes in the frame of the stored samples (20 Oct 2026), for mesh-derived level-set
targets (scripts/joint/mesh_target.py): <out>/<dataset>/<member>.npz with V (float32, the converter's normalised frame:
bbox centre 0, longest side 1) and F (int32, outward-oriented), exactly as ariadne/joint/converters/shapes.py
builds them before sampling (shape_sources.Raw -> check_member). Kept members of the dataset's index only.

Task split like stage 1 (shapes_index.py): --task t of --n-tasks T takes every T-th kept member; ABC members are
extracted chunk by chunk with one 7z call per chunk (shape_sources.Raw.prepare). Resumable (existing files skipped).

  python scripts/joint/shapes_mesh_cache.py --dataset abc --task 0 --n-tasks 8 --workers 16 \
      --out $SCRATCH/ariadne/shapes/meshes --tmp $TMPDIR
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


_G = {}


def _init(ds, meta):
    _G["ds"], _G["meta"] = ds, meta


def _one(args):
    from ariadne.joint.converters import shape_mesh as SM
    from ariadne.joint.converters import shape_sources as SS
    m, path, out = args
    if Path(out).exists():
        return m["member"], "exists"

    class One:                                         # shape_sources.Raw.load for a single pre-extracted member
        def load(self, mm):
            if _G["ds"] == "abc":
                return SM.parse_obj(Path(path).read_bytes())
            if _G["ds"] == "thingi10k":
                return SM.load_npz(Path(path).read_bytes())
            return SM.load_gso_zip(SS.raw_file("gso", mm["key"]))
    rec, mesh = SS.check_member(_G["ds"], m, One(), _G["meta"])
    if mesh is None:
        return m["member"], rec.get("status", "?")
    V, F = mesh
    tmp = Path(out).with_name(f".{Path(out).name}.{os.getpid()}.npz")
    np.savez(tmp, V=np.asarray(V, np.float32), F=np.asarray(F, np.int32))
    os.replace(tmp, out)
    if _G["ds"] == "abc" and path and Path(path).exists():
        Path(path).unlink()
    return m["member"], "ok"


def main():
    from ariadne.joint.converters import shape_sources as SS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["abc", "thingi10k", "gso"])
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--n-tasks", type=int, default=1)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tmp", default=os.environ.get("TMPDIR", "/tmp"))
    a = ap.parse_args()
    ds = a.dataset
    idx = json.load(gzip.open(REPO / "ariadne/joint/index" / ds / "shapes.json.gz", "rt"))
    kept = [r for r in idx["shapes"] if r.get("status", "kept") in ("kept", "ok") or r.get("kept")]
    if not kept:                                       # the index lists the kept shapes only
        kept = idx["shapes"]
    mine = [dict(member=int(r["member"]), key=r["key"], chunk=r["chunk"]) for r in kept[a.task::a.n_tasks]]
    out = Path(a.out) / ds
    out.mkdir(parents=True, exist_ok=True)
    todo = [m for m in mine if not (out / f"{m['member']}.npz").exists()]
    log(f"{ds} task {a.task}/{a.n_tasks}: {len(mine)} members, {len(todo)} to do")
    meta = SS.thingi_meta() if ds == "thingi10k" else None
    raw = SS.Raw(ds, Path(a.tmp) / f"meshcache_{ds}_{a.task}")
    t0, done, bad = time.time(), 0, {}
    groups = {}
    for m in todo:
        groups.setdefault(m["chunk"] if ds == "abc" else "all", []).append(m)
    with Pool(a.workers, initializer=_init, initargs=(ds, meta)) as pool:
        for g, mem in groups.items():
            for b in range(0, len(mem), 2000):
                batch = mem[b:b + 2000]
                if ds in ("abc", "thingi10k"):
                    raw.prepare(batch)
                if ds == "thingi10k":                  # bytes in memory -> temp files for the workers
                    paths = []
                    for m in batch:
                        p = Path(a.tmp) / f"thingi_{m['member']}.npz"
                        p.write_bytes(raw.have.pop(m["key"]))
                        paths.append(str(p))
                elif ds == "abc":
                    paths = [str(raw.have.pop(m["key"])) for m in batch]
                else:
                    paths = [""] * len(batch)
                jobs = [(m, p, str(out / f"{m['member']}.npz")) for m, p in zip(batch, paths)]
                for mem_id, st in pool.imap_unordered(_one, jobs, chunksize=4):
                    done += 1
                    if st not in ("ok", "exists"):
                        bad[mem_id] = st
                    if done % 500 == 0:
                        log(f"  {done}/{len(todo)} ({time.time() - t0:.0f} s), {len(bad)} not kept")
                if ds == "thingi10k":
                    for p in paths:
                        Path(p).unlink(missing_ok=True)
    raw.cleanup()
    log(f"done: {done} members in {time.time() - t0:.0f} s; not kept now: {len(bad)} {list(bad.items())[:5]}")


if __name__ == "__main__":
    main()
