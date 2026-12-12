#!/usr/bin/env python
"""Stage 2 of the public shape corpus (19 Oct 2026): merge the stage-1 records of scripts/joint/shapes_index.py into
the converter's index ariadne/joint/index/<dataset>/shapes.json.gz and a drop log.

  - every task of stage 1 must be done (part_tNNN.done for all n_tasks)
  - exact duplicates (descriptor: face count, area, volume, sorted bbox sides at 4 decimals of the normalised mesh)
    are dropped, the lowest member id kept (status duplicate, dup_of)
  - split groups: ABC the coarse descriptor (2 decimals) -> near-copies share a split; Thingi10K the thing id; GSO one
    group per object
  - expected item / point counts and shard sizes per split for the registry's special.variants
    (shapes.draw_variants on the index; 57 B/pt train (f16 normals + float32 points + patch caches n16/32/64),
    63 B/pt val/test)

  JOINT_REGISTRY=ariadne/joint/registry_new_shapes.yaml python scripts/joint/shapes_plan.py --dataset abc
Output: ariadne/joint/index/<dataset>/shapes.json.gz (kept shapes), $SCRATCH/ariadne/shapes/index/<dataset>/
{summary.json, records.jsonl.gz (all records incl. drops, with reasons)}.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

from ariadne.joint.converters.shapes import draw_variants                          # noqa: E402
from ariadne.joint.registry import load_registry, resolve_split                     # noqa: E402

B_TRAIN, B_EVAL = 57.0, 63.0
KEEP_KEYS = ("member", "key", "chunk", "area", "volume", "n_faces", "n_components", "closed", "sharp_edges",
             "sharp_length", "bbox_sorted", "repaired_nonmanifold_faces", "licence", "thing_id")


def group_id(x):
    return int.from_bytes(hashlib.sha1(json.dumps(x).encode()).digest()[:7], "little")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["abc", "thingi10k", "gso"])
    ap.add_argument("--index", default=str(Path(os.environ.get("SCRATCH", "/path/to/scratch"))
                                           / "ariadne" / "shapes" / "index"))
    ap.add_argument("--allow-missing", action="store_true")
    a = ap.parse_args()
    d = Path(a.index) / a.dataset
    done = sorted(d.glob("part_t*.done"))
    if not done:
        raise SystemExit(f"{d}: no finished tasks")
    nt = {json.loads(p.read_text())["n_tasks"] for p in done}
    if len(nt) != 1:
        raise SystemExit(f"{d}: tasks of different runs ({nt})")
    nt = nt.pop()
    have = {int(p.name[6:9]) for p in done}
    miss = sorted(set(range(nt)) - have)
    if miss and not a.allow_missing:
        raise SystemExit(f"{d}: tasks {miss} not done")
    recs = []
    for t in sorted(have):
        recs += [json.loads(line) for line in open(d / f"part_t{t:03d}.jsonl")]
    seen = set()
    recs = [r for r in recs if not (r["member"] in seen or seen.add(r["member"]))]
    counts = collections.Counter(r["status"] for r in recs)
    kept = sorted([r for r in recs if r["status"] == "kept"], key=lambda r: r["member"])
    first = {}
    for r in kept:
        k = json.dumps(r["desc"])
        if k in first:
            r["status"], r["dup_of"] = "duplicate", first[k]
        else:
            first[k] = r["member"]
    counts["duplicate"] = sum(r["status"] == "duplicate" for r in kept)
    counts["kept"] -= counts["duplicate"]
    pos = {r["member"]: i for i, r in enumerate(recs)}
    final = sorted([r for r in kept if r["status"] == "kept"], key=lambda r: pos[r["member"]])   # archive order
    for r in final:
        if a.dataset == "abc":
            r["group"] = group_id(r["group_desc"])
        elif a.dataset == "thingi10k":
            r["group"] = int(r["thing_id"]) if r.get("thing_id") is not None else group_id(["file", r["member"]])
        else:
            r["group"] = int(r["member"])
    shapes = [dict({k: r[k] for k in KEEP_KEYS if k in r and r[k] is not None}, group=r["group"]) for r in final]
    idx = dict(dataset=a.dataset, created=time.strftime("%Y-%m-%dT%H:%M:%S"), stage1_dir=str(d), n_tasks=nt,
               missing_tasks=miss, n_records=len(recs), counts=dict(counts), shapes=shapes)
    out = REPO / "ariadne" / "joint" / "index" / a.dataset
    out.mkdir(parents=True, exist_ok=True)
    with gzip.open(out / "shapes.json.gz", "wt") as f:
        json.dump(idx, f)
    with gzip.open(d / "records.jsonl.gz", "wt") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    # expected sizes for the registry's variants
    reg = load_registry()
    est = {}
    if a.dataset in reg:
        e = reg[a.dataset]
        ids = np.array([s["member"] for s in shapes])
        o = np.argsort(ids)
        sp = resolve_split(e, ids=ids[o], keys=np.array([s["group"] for s in shapes])[o])
        split_of = {int(m): s for s, ms in sp.items() for m in ms}
        spec = e["special"]["variants"]
        modes = collections.Counter()
        for s in shapes:
            spl = split_of[int(s["member"])]
            r = est.setdefault(spl, dict(shapes=0, items=0, points=0, groups=set()))
            r["shapes"] += 1
            r["groups"].add(s["group"])
            for v in draw_variants(spec, s["member"], spl, s["area"]):
                f = 1.0 if v["mode"] != "adapt" else 1.25          # adapt: up to budget x n_target (measured ~1.2-1.5)
                r["items"] += 1
                r["points"] += int(0.96 * f * v["n_target"])
                modes[(v["mode"], v["level"])] += 1
        for spl, r in est.items():
            r["groups"] = len(r["groups"])
            r["GB"] = round(r["points"] * (B_TRAIN if spl == "train" else B_EVAL) / 1e9, 2)
        est["modes"] = {f"{m}_L{L}": n for (m, L), n in sorted(modes.items())}
    summ = dict(dataset=a.dataset, counts=dict(counts), n_records=len(recs), n_kept=len(shapes), missing_tasks=miss,
                drops={k: v for k, v in counts.items() if k != "kept"}, estimate=est,
                area_quantiles=np.quantile([s["area"] for s in shapes], [0.05, 0.25, 0.5, 0.75, 0.95]).round(3).tolist()
                if shapes else [], seconds_stage1=float(sum(r.get("seconds", 0) for r in recs)))
    (d / "summary.json").write_text(json.dumps(summ, indent=1, default=int))
    print(json.dumps(summ, indent=1, default=int))


if __name__ == "__main__":
    main()
