#!/usr/bin/env python
"""Build / check the cached PoU-pair sidecars of the joint cache (library: ariadne/joint/pou_cache.py).

  python scripts/joint/build_pou_cache.py plan     --dataset cone2d [--n-tasks 6]
  python scripts/joint/build_pou_cache.py build    --dataset cone2d --task 0 --n-tasks 6 [--procs 4]
  python scripts/joint/build_pou_cache.py finalize --dataset cone2d            # all sidecars valid -> _POU_COMPLETE.json
  python scripts/joint/build_pou_cache.py status   --datasets type:mesh2d,... [--deep]
  python scripts/joint/build_pou_cache.py rekey    --dataset cone2d [--task 0 --n-tasks 4]   # add the content key
  python scripts/joint/build_pou_cache.py stage-list   --datasets SEL --splits train,val [--strict]
  python scripts/joint/build_pou_cache.py verify-local --datasets SEL --splits train,val --dest $TMPDIR/joint
  python scripts/joint/build_pou_cache.py n-tasks  --dataset cone2d            # array size for submit_pou.sh

Common options: --root (joint root, default $JOINT_ROOT or $SCRATCH/ariadne/joint_cache), --overlap 0.5,
--n-max 16,32 (default: every cached n_max), --sidecar-root (write / read sidecars under another root, same relative
paths; default next to the shards), --allow-incomplete (list files from the part manifests of a dataset that is not
finalized yet; for tests). Datasets without point items (grids) are skipped.

build is idempotent: a valid sidecar is skipped, a missing or stale one (geometry file rewritten) is rebuilt, so
after a relaunch of a dataset's shards simply rerun its PoU jobs (scripts/joint/submit_pou.sh <dataset>).

rekey adds key_content_md5 (the sampled content hash of the consistency key, pou_cache.content_md5) to sidecars
built before it existed, after the full geom_md5 check proves each still matches its geometry file; a sidecar that
fails is left untouched and reported stale (rebuild it). build does the same for such sidecars before rebuilding.

stage-list prints the valid sidecars (+ _POU_COMPLETE.json) as TSV on stdout and every missing / stale one on
stderr; --strict exits 3 if there is any. scripts/joint/stage_to_local.sh runs stage-list and verify-local.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ariadne.joint.format import default_root, md5_file, write_json_atomic  # noqa: E402
from ariadne.joint.pou_cache import (CONTENT_SCHEME, DEFAULT_OVERLAP, POU_COMPLETE, POU_FORMAT,  # noqa: E402
                                       POU_IMPL_MD5, assign_tasks, build_sidecar, dataset_status, geometry_files,
                                       make_pool, rekey_dataset, stage_sidecars, verify_local_sidecars)
from ariadne.joint.registry import load_registry  # noqa: E402

MAX_TASKS = 8


def _nmax(a):
    return None if not a.n_max else [int(x) for x in a.n_max.split(",") if x]


def _splits(a):
    return None if not getattr(a, "splits", None) else [s for s in a.splits.split(",") if s]


def _point_datasets(reg, sel):
    return [n for n in reg.names(sel) if reg[n]["kind"] == "points"]


def cmd_plan(a, reg):
    root = Path(a.root) if a.root else default_root()
    files = geometry_files(a.dataset, root, _splits(a), a.allow_incomplete)
    n = int(a.n_tasks or min(MAX_TASKS, max(1, len(files))))
    tasks = assign_tasks(files, n)
    print(json.dumps(dict(dataset=a.dataset, n_files=len(files), n_points=sum(f[1] for f in files),
                          n_geoms=sum(f[2] for f in files), n_tasks=n,
                          tasks=[[f[0] for f in t] for t in tasks]), indent=1))


def cmd_n_tasks(a, reg):
    """Array size: from the file list when the dataset is finalized, else an estimate from the registry budget
    (tasks without files exit at once)."""
    root = Path(a.root) if a.root else default_root()
    if (root / a.dataset / "_COMPLETE").exists():
        n = len(geometry_files(a.dataset, root))
    else:
        gb = sum(float(v) for v in (reg[a.dataset].get("budget_gb") or {}).values())
        n = int(gb / 2.0) + 2
    print(max(1, min(MAX_TASKS, n)))


def cmd_build(a, reg):
    root = Path(a.root) if a.root else default_root()
    ddir = root / a.dataset
    files = geometry_files(a.dataset, root, _splits(a), a.allow_incomplete)
    if a.files:
        want = set(a.files.split(","))
        files = [f for f in files if f[0] in want]
        mine = files
    else:
        mine = assign_tasks(files, a.n_tasks)[a.task] if a.task < a.n_tasks else []
    sdir = (Path(a.sidecar_root) / a.dataset) if a.sidecar_root else None
    print(f"[pou] {a.dataset} task {a.task}/{a.n_tasks}: {len(mine)} of {len(files)} geometry files, overlap "
          f"{a.overlap}, procs {a.procs}, sidecars -> {sdir or ddir}", flush=True)
    pool = make_pool(a.procs)
    recs, t0 = [], time.time()
    try:
        for rel, N, G, nm, nph in mine:
            for n in (nm if _nmax(a) is None else [x for x in nm if x in _nmax(a)]):
                r = build_sidecar(ddir / rel, n, a.overlap, pool=pool, dataset_dir=ddir, sidecar_dataset_dir=sdir,
                                  force=a.force, log=lambda s: print(s, flush=True))
                recs.append(r)
                if r.get("skipped"):
                    print(f"[pou]   {rel} n{n}: skipped ({r.get('reason')})", flush=True)
                else:
                    pf = sum(r["pairs_full"].values()) / max(1, N * nph)
                    print(f"[pou]   {rel} n{n}: {G} geoms x {nph} phases, {N:,} pts, {pf:.2f} pairs/pt, "
                          f"{r['bytes'] / 1e6:.1f} MB ({r['bytes'] / max(1, N * nph):.2f} B/pt/phase), "
                          f"search {sum(r['search_s'].values()):.1f} s cpu, wall {r['build_s']:.1f} s", flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    log = ddir / "_pou_parts" / f"pou_t{a.task:03d}_of{a.n_tasks:03d}_{int(a.overlap * 100):03d}.json"
    if not a.sidecar_root and not a.files:
        write_json_atomic(log, dict(dataset=a.dataset, task=a.task, n_tasks=a.n_tasks, overlap=a.overlap,
                                    records=recs, elapsed_s=time.time() - t0, host=os.uname().nodename,
                                    finished=time.strftime("%Y-%m-%dT%H:%M:%S")))
    print(f"[pou] done: {sum(not r.get('skipped') for r in recs)} built, {sum(bool(r.get('skipped')) for r in recs)} "
          f"skipped, {time.time() - t0:.0f} s", flush=True)


def cmd_finalize(a, reg):
    root = Path(a.root) if a.root else default_root()
    ddir = root / a.dataset
    rows, summ = dataset_status(a.dataset, root, a.overlap, _nmax(a), deep=a.deep, sidecar_root=a.sidecar_root)
    bad = [r for r in rows if not r["ok"]]
    for r in bad:
        print(f"BAD {r['file']} n{r['n_max']}: {r['reason']}")
    if bad:
        raise SystemExit(f"{a.dataset}: {len(bad)} of {len(rows)} sidecars missing / stale; rerun the build")
    # per-n_max size and time summary (from the sidecars' own attrs)
    from ariadne.joint.format import _H5Index
    per = {}
    sdir = (Path(a.sidecar_root) / a.dataset) if a.sidecar_root else ddir
    for r in rows:
        s = _H5Index(sdir / r["sidecar"])
        d = per.setdefault(str(r["n_max"]), dict(bytes=0, point_phases=0, pairs_full=0, search_s=0.0, geoms=0,
                                                 files=0))
        ph = json.loads(s.attrs["phases"])
        d["bytes"] += r["bytes"]
        d["point_phases"] += int(s.attrs["n_points"]) * len(ph)
        d["pairs_full"] += sum(json.loads(s.attrs["pairs_full"]).values())
        d["search_s"] += sum(json.loads(s.attrs["search_s"]).values())
        d["geoms"] += int(s.attrs["n_geoms"]) * len(ph)
        d["files"] += 1
    for d in per.values():
        d["B_per_point"] = d["bytes"] / max(1, d["point_phases"])
        d["pairs_per_point"] = d["pairs_full"] / max(1, d["point_phases"])
        d["search_s_per_geom"] = d["search_s"] / max(1, d["geoms"])
    man = ddir / "manifest.json"
    rec = dict(format=POU_FORMAT, dataset=a.dataset, overlap=a.overlap, pou_impl_md5=POU_IMPL_MD5,
               key_content_scheme=CONTENT_SCHEME,
               manifest_md5=md5_file(man) if man.exists() else None, n_sidecars=len(rows), bytes=summ["bytes"],
               per_n_max=per, deep_checked=bool(a.deep), finalized=time.strftime("%Y-%m-%dT%H:%M:%S"),
               sidecars=[dict(file=r["file"], n_max=r["n_max"], sidecar=r["sidecar"], bytes=r["bytes"]) for r in rows])
    if not a.sidecar_root:
        write_json_atomic(ddir / POU_COMPLETE, rec)
    print(json.dumps({k: v for k, v in rec.items() if k != "sidecars"}, indent=1))


def cmd_status(a, reg):
    root = Path(a.root) if a.root else default_root()
    for n in _point_datasets(reg, a.datasets):
        if not (root / n / "_COMPLETE").exists() and not a.allow_incomplete:
            print(f"{n:20s} shards not finalized")
            continue
        rows, summ = dataset_status(n, root, a.overlap, _nmax(a), deep=a.deep, sidecar_root=a.sidecar_root,
                                    allow_incomplete=a.allow_incomplete)
        comp = (root / n / POU_COMPLETE).exists()
        why = sorted({r["reason"].split(":")[0] for r in rows if not r["ok"]})
        print(f"{n:20s} sidecars ok {summ['ok']}/{summ['n']} ({summ['bytes'] / 1e9:.2f} GB) "
              f"pou_complete={int(comp)} {'; '.join(why)}")
        if a.verbose:
            for r in rows:
                print(f"   {'ok ' if r['ok'] else 'BAD'} {r['file']} n{r['n_max']} {r['bytes'] / 1e6:.1f} MB {r['reason']}")


def cmd_stage_list(a, reg):
    root = Path(a.root) if a.root else default_root()
    n_bad = 0
    for n in _point_datasets(reg, a.datasets):
        if not (root / n / "_COMPLETE").exists():
            continue
        files, skipped = stage_sidecars(n, _splits(a), root, a.overlap, _nmax(a))
        for rel, b in files:
            print(f"{n}\t{rel}\t{b}")
        n_ok = sum(1 for rel, _ in files if rel != POU_COMPLETE)
        if skipped:
            n_bad += len(skipped)
            why = {}
            for r in skipped:
                why.setdefault(r["reason"].split(" (")[0].split(":")[0], []).append(f"{r['sidecar']}")
            print(f"[pou stage-list] WARNING {n}: {len(skipped)} of {len(skipped) + n_ok} sidecars NOT staged; "
                  f"their items use the slow live search (a strict PouCache raises): "
                  + "; ".join(f"{k} x{len(v)} (e.g. {v[0]})" for k, v in sorted(why.items())), file=sys.stderr)
        elif not (root / n / POU_COMPLETE).exists():
            print(f"[pou stage-list] WARNING {n}: no {POU_COMPLETE} (PoU jobs never finalized)", file=sys.stderr)
    if n_bad and a.strict:
        print(f"[pou stage-list] --strict: {n_bad} sidecars missing / stale", file=sys.stderr)
        raise SystemExit(3)


def _read_list(path):
    per = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            ds, rel, b = line.split("\t")
            per.setdefault(ds, []).append((rel, int(b)))
    return per


def cmd_verify_local(a, reg):
    root = Path(a.root) if a.root else default_root()
    total = 0
    listed = _read_list(a.list) if a.list else None
    for n in _point_datasets(reg, a.datasets):
        if listed is not None:
            if n in listed:
                total += verify_local_sidecars(n, _splits(a), a.dest, root, a.overlap, _nmax(a), files=listed[n])
            continue
        if not (root / n / "_COMPLETE").exists():
            continue
        total += verify_local_sidecars(n, _splits(a), a.dest, root, a.overlap, _nmax(a))
    print(total)


def cmd_rekey(a, reg):
    root = Path(a.root) if a.root else default_root()
    files = geometry_files(a.dataset, root)
    mine = None if a.n_tasks <= 1 else {f[0] for f in (assign_tasks(files, a.n_tasks)[a.task]
                                                     if a.task < a.n_tasks else [])}
    t0 = time.time()
    rows = rekey_dataset(a.dataset, root, a.overlap, _nmax(a), files=mine, log=lambda s: print(s, flush=True))
    cnt = {}
    for r in rows:
        cnt[r["status"]] = cnt.get(r["status"], 0) + 1
    out = root / a.dataset / "_pou_parts" / f"rekey_t{a.task:03d}_of{a.n_tasks:03d}_{int(a.overlap * 100):03d}.json"
    write_json_atomic(out, dict(dataset=a.dataset, task=a.task, n_tasks=a.n_tasks, scheme=CONTENT_SCHEME,
                                counts=cnt, rows=rows, elapsed_s=time.time() - t0, host=os.uname().nodename,
                                finished=time.strftime("%Y-%m-%dT%H:%M:%S")))
    print(f"[pou rekey] {a.dataset} task {a.task}/{a.n_tasks}: {cnt} in {time.time() - t0:.0f} s -> {out}", flush=True)
    if cnt.get("stale"):
        raise SystemExit(f"{a.dataset}: {cnt['stale']} sidecars stale (not rekeyed): rebuild them (submit_pou.sh)")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn):
        s = sub.add_parser(name)
        s.set_defaults(fn=fn)
        s.add_argument("--root", default=None)
        s.add_argument("--overlap", type=float, default=DEFAULT_OVERLAP)
        s.add_argument("--n-max", default=None, help="comma list (default: every cached n_max)")
        s.add_argument("--sidecar-root", default=None)
        s.add_argument("--allow-incomplete", action="store_true")
        return s

    s = add("plan", cmd_plan); s.add_argument("--dataset", required=True); s.add_argument("--n-tasks", type=int)
    s.add_argument("--splits", default=None)
    s = add("n-tasks", cmd_n_tasks); s.add_argument("--dataset", required=True)
    s = add("build", cmd_build); s.add_argument("--dataset", required=True)
    s.add_argument("--task", type=int, default=0); s.add_argument("--n-tasks", type=int, default=1)
    s.add_argument("--procs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    s.add_argument("--force", action="store_true"); s.add_argument("--splits", default=None)
    s.add_argument("--files", default=None, help="comma list of relpaths (overrides the task assignment)")
    s = add("finalize", cmd_finalize); s.add_argument("--dataset", required=True); s.add_argument("--deep", action="store_true")
    s = add("status", cmd_status); s.add_argument("--datasets", default="all"); s.add_argument("--deep", action="store_true")
    s.add_argument("--verbose", "-v", action="store_true")
    s = add("stage-list", cmd_stage_list); s.add_argument("--datasets", default="role:train")
    s.add_argument("--splits", default="train,val")
    s.add_argument("--strict", action="store_true", help="exit 3 if any selected sidecar is missing / stale")
    s = add("verify-local", cmd_verify_local); s.add_argument("--datasets", default="role:train")
    s.add_argument("--splits", default="train,val"); s.add_argument("--dest", required=True)
    s.add_argument("--list", default=None, help="the stage-list TSV that was copied (skips re-listing the source)")
    s = add("rekey", cmd_rekey); s.add_argument("--dataset", required=True)
    s.add_argument("--task", type=int, default=0); s.add_argument("--n-tasks", type=int, default=1)
    a = p.parse_args(argv)
    a.fn(a, load_registry())


if __name__ == "__main__":
    main()
