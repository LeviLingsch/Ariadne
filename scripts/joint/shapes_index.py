#!/usr/bin/env python
"""Stage 1 of the public shape corpus (ABC / Thingi10K / GSO; 19 Oct 2026): check every raw mesh with
ariadne/joint/converters/shape_mesh.check_mesh and write one JSON record per shape (kept or the drop reason, mesh
statistics, a dedup descriptor). Stage 2 (shapes_plan.py) merges the records into the converter's index.

Members (shape_sources.members; tasks take contiguous ranges, ABC in archive order so a task extracts few blocks):
  abc        the OBJ files of chunks 0000-0004; member = the 8-digit model id
  thingi10k  npz/<file_id>.npz; member = file_id; the Thingi10K metadata's num_self_intersections > 0 -> dropped
             (self_intersecting_metadata: check_mesh's component test cannot see a body that intersects itself)
  gso        <name>.zip of the 1,030 GoogleResearch models; member = position in the sorted name list

  python scripts/joint/shapes_index.py --dataset abc --task 0 --n-tasks 64 --out $SCRATCH/ariadne/shapes/index
Output: <out>/<dataset>/part_tNNN.jsonl and part_tNNN.done; ABC chunk listings cached in <out>/abc/listing_*.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

from ariadne.joint.converters import shape_sources as SS                           # noqa: E402

log = SS.log


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["abc", "thingi10k", "gso"])
    ap.add_argument("--chunks", default=",".join(SS.ABC_CHUNKS), help="ABC chunks")
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--n-tasks", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out) / a.dataset
    out.mkdir(parents=True, exist_ok=True)
    mem = SS.members(a.dataset, a.chunks.split(","), out)
    ch = np.array_split(np.arange(len(mem)), a.n_tasks)[a.task]
    mine = [mem[i] for i in ch][: a.limit]
    log(f"{a.dataset} task {a.task}/{a.n_tasks}: {len(mine)} of {len(mem)} members")
    tmp = Path(tempfile.mkdtemp(prefix=f"shapes_{a.dataset}_{a.task}_", dir=os.environ.get("TMPDIR")))
    meta = SS.thingi_meta() if a.dataset == "thingi10k" else None
    raw = SS.Raw(a.dataset, tmp)
    part = out / f"part_t{a.task:03d}.jsonl"
    t0, last = time.time(), time.time()
    try:
        raw.prepare(mine)
        with open(part.with_suffix(".tmp"), "w") as fo:
            for k, m in enumerate(mine):
                t = time.time()
                rec, _ = SS.check_member(a.dataset, m, raw, meta)
                rec["seconds"] = round(time.time() - t, 3)
                fo.write(json.dumps(rec) + "\n")
                raw.release(m)
                if time.time() - last > 120:
                    log(f"  {k + 1}/{len(mine)} ({time.time() - t0:.0f} s)")
                    last = time.time()
        os.replace(part.with_suffix(".tmp"), part)
        (out / f"part_t{a.task:03d}.done").write_text(json.dumps(dict(n=len(mine), n_tasks=a.n_tasks,
                                                                     n_members=len(mem), seconds=time.time() - t0)))
        log(f"done: {len(mine)} records in {time.time() - t0:.0f} s -> {part}")
    finally:
        raw.cleanup()


if __name__ == "__main__":
    main()
