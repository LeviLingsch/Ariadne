"""CLI + converter contract for the joint-tokenizer preprocessing.

  python -m ariadne.joint.run plan     --dataset D                     # units per split (no writing)
  python -m ariadne.joint.run convert  --dataset D --task T --n-tasks N [--root R] [--limit-units K]
  python -m ariadne.joint.run finalize --dataset D [--root R] [--allow-missing]
  python -m ariadne.joint.run status   [--datasets SEL] [--root R]
  python -m ariadne.joint.run budget   [--root R]                      # planned (registry) vs actual (manifests)
  python -m ariadne.joint.run names    --datasets SEL
  python -m ariadne.joint.run jobspec  --dataset D                     # shell vars for scripts/joint/submit_dataset.sh
  python -m ariadne.joint.run stage-list   --datasets SEL --splits train,val [--root R]
  python -m ariadne.joint.run verify-local --datasets SEL --splits train,val --dest DIR [--root R]
  python -m ariadne.joint.run clean    --dataset D --yes [--root R]   # deletes <root>/<D> (shards only, never raw)

SEL: all | role:train | role:heldout | type:mesh2d | grid2d (a group) | comma list of names.

CONVERTER CONTRACT (ariadne/joint/converters/<reader>.py, class Converter, or registry `converter: "mod:Class"`):

    class Converter(ConverterBase):
        def units(self):            # the FULL deterministic work list for the dataset (all splits), after the split
            ...                     # rule and subsampling; each unit a small JSON-able dict with at least 'split'.
            return [dict(split="train", member=m, times=[...]), ...]   # order = locality order of the source
        def process(self, unit, w): # read the source for one unit and call
            w.add_grid_item(...)    #   grids
            gid = w.add_geometry(points, key=None | "fixed")       # points: local (per item) or shared geometry
            w.add_point_item(unit["split"], gid, values, member, time, valid=self.valid(time))

The driver splits units into n_tasks contiguous chunks (np.array_split), gives chunk `task` to one writer and
closes it (-> parts/part_tNNN.json). finalize merges the parts. Nothing is written outside <root>/<dataset>.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from ariadne.joint.format import (DatasetWriter, default_root, finalize, md5_file, part_status, source_fingerprint,
                                    stage_files, verify_local, write_json_atomic)
from ariadne.joint.registry import load_registry, resolve_split, subsample_members, subsample_times, valid_mask


class ConverterBase:
    """Base class for converters. self.entry = merged registry entry, self.source = path to read (a node-local
    copy when jobs.copy_source is set), self.tmpdir = node-local scratch ($TMPDIR) or None.
    Put answers to the entry's `verify` list in self.notes (dict): they land in the part manifest."""

    def __init__(self, entry, registry, source_path=None, tmpdir=None):
        self.entry, self.registry = entry, registry
        self.name = entry["name"]
        self.source = str(source_path or entry["source"])
        self.tmpdir = tmpdir
        self.notes = {}

    # to implement
    def units(self):
        raise NotImplementedError

    def process(self, unit, writer):
        raise NotImplementedError

    # helpers
    def fingerprint(self):
        """Default: the registry source (file or directory). Override to pass an explicit file list for huge
        directories (source_fingerprint(path, files=[...]))."""
        return source_fingerprint(self.entry["source"])

    def split_members(self, ids=None, keys=None, official=None, codes=None):
        """{split: members after the split rule AND the member subsampling of each split}."""
        sp = resolve_split(self.entry, ids=ids, keys=keys, official=official, codes=codes)
        sub = self.entry.get("subsample") or {}
        return {s: subsample_members(m, (sub.get(s) or {}).get("members", "all")) for s, m in sp.items()}

    def times(self, split, available):
        """Time indices of `split` after subsampling; available = n_times or a list."""
        return subsample_times(available, ((self.entry.get("subsample") or {}).get(split) or {}).get("times", "all"))

    def valid(self, time):
        return valid_mask(self.entry, self.entry["fields"], time)

    def stage_file(self, path):
        """Copy one source file to self.tmpdir (if set) and return the path to read."""
        if not self.tmpdir:
            return str(path)
        dst = Path(self.tmpdir) / "src" / Path(path).name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists() or dst.stat().st_size != Path(path).stat().st_size:
            _copy(path, dst)
        return str(dst)


def _copy(src, dst):
    src, dst = str(src), str(dst)
    if shutil.which("rsync"):
        subprocess.run(["rsync", "-a", "--inplace", src, dst], check=True)
    else:
        shutil.copyfile(src, dst)
    if os.path.getsize(src) != os.path.getsize(dst):
        raise RuntimeError(f"copy of {src} incomplete")


def get_converter(entry):
    spec = entry.get("converter") or f"ariadne.joint.converters.{entry['reader']}:Converter"
    mod, cls = spec.split(":")
    return getattr(importlib.import_module(mod), cls)


def make_writer(entry, task, n_tasks, root=None, source=None, extra=None):
    patch, stats = entry["patch"], entry["stats"]
    return DatasetWriter(entry["name"], entry["kind"], entry["fields"], entry["dim"], root=root, task=task,
                         n_tasks=n_tasks, static_fields=entry.get("static_fields") or [],
                         grid_shape=entry.get("grid_shape"), encoding=entry.get("encoding"),
                         n_max=patch["n_max"], base_div=patch["base_div"], max_depth=patch["max_depth"],
                         knn=patch["knn"], n_phases_local=patch["n_phases_local"],
                         n_phases_shared=patch["n_phases_shared"], shard_gb=entry["shard_gb"],
                         stats_split="train" if entry["role"] == "train" else "calib",
                         reservoir=int(stats.get("reservoir", 1 << 18)), source=source, extra=extra)


def _task_chunk(n_units, task, n_tasks):
    if not 0 <= task < n_tasks:
        raise ValueError(f"task {task} not in [0, {n_tasks})")
    ch = np.array_split(np.arange(n_units), n_tasks)[task]
    return (int(ch[0]), int(ch[-1]) + 1) if len(ch) else (0, 0)


def cmd_plan(a, reg):
    e = reg[a.dataset]
    conv = get_converter(e)(e, reg)
    units = conv.units()
    per = {}
    for u in units:
        per[u["split"]] = per.get(u["split"], 0) + 1
    n = int(a.n_tasks or e["jobs"]["n_tasks"])
    print(json.dumps(dict(dataset=a.dataset, n_units=len(units), per_split=per, n_tasks=n,
                          chunks=[_task_chunk(len(units), t, n) for t in range(n)],
                          first=units[:2], last=units[-2:], notes=conv.notes), indent=1, default=str))


def cmd_convert(a, reg):
    e = reg[a.dataset]
    root = Path(a.root) if a.root else default_root()
    if a.limit_units and not a.root:
        raise SystemExit("--limit-units writes a partial dataset: pass an explicit --root (a smoke directory)")
    tmpdir = a.tmpdir or os.environ.get("TMPDIR")
    src = a.source_local
    if src is None and e["jobs"].get("copy_source") and Path(e["source"]).is_file() and tmpdir:
        dst = Path(tmpdir) / "src" / Path(e["source"]).name
        dst.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        if not dst.exists() or dst.stat().st_size != Path(e["source"]).stat().st_size:
            _copy(e["source"], dst)
        print(f"[joint] staged source to {dst} in {time.time() - t0:.0f}s", flush=True)
        src = str(dst)
    conv = get_converter(e)(e, reg, source_path=src, tmpdir=tmpdir)
    units = conv.units()
    n_units_all = len(units)
    if a.splits:                   # opt-in: only these splits' units, chunked over n_tasks AFTER the filter (the
        keep = [s for s in a.splits.split(",") if s]          # item order within a split is unchanged)
        bad = sorted(set(keep) - {"train", "val", "test", "calib"})
        if bad:
            raise SystemExit(f"--splits: unknown split(s) {bad}")
        units = [u for u in units if u["split"] in keep]
        print(f"[joint] --splits {','.join(keep)}: {len(units)} of {n_units_all} units", flush=True)
    lo, hi = _task_chunk(len(units), a.task, a.n_tasks)
    if a.limit_units:
        hi = min(hi, lo + int(a.limit_units))
    fp = conv.fingerprint()
    print(f"[joint] {a.dataset} task {a.task}/{a.n_tasks}: units [{lo}, {hi}) of {len(units)} -> {root / a.dataset}",
          flush=True)
    w = make_writer(e, a.task, a.n_tasks, root=root, source=fp)
    t0, last = time.time(), time.time()
    for k in range(lo, hi):
        conv.process(units[k], w)
        if time.time() - last > 60 or k == hi - 1:
            el = time.time() - t0
            done = k - lo + 1
            print(f"[joint]   {done}/{hi - lo} units, {el / 60:.1f} min, eta {el / done * (hi - lo - done) / 60:.1f} min",
                  flush=True)
            last = time.time()
    extra = dict(units=[lo, hi], n_units_total=len(units), limit_units=a.limit_units, notes=conv.notes)
    if a.splits:
        extra.update(splits_only=[s for s in a.splits.split(",") if s], n_units_all_splits=n_units_all)
    rec = w.close(extra=extra)
    print(f"[joint] done: {sum(s['bytes'] for s in rec['shards']) / 1e9:.2f} GB in {len(rec['shards'])} shards, "
          f"{time.time() - t0:.0f}s", flush=True)


def cmd_finalize(a, reg):
    e = reg[a.dataset]
    override = None
    if a.norm_from:                # opt-in: restored normalization constants {"datasets": {name: record}}
        recs = json.loads(Path(a.norm_from).read_text())["datasets"]
        if a.dataset not in recs:
            raise SystemExit(f"--norm-from {a.norm_from}: no record for {a.dataset}")
        override = dict(recs[a.dataset], file=str(Path(a.norm_from).resolve()))
    man = finalize(a.dataset, root=a.root, entry=e, allow_missing=a.allow_missing, norm_override=override)
    print(json.dumps({sp: dict(n_items=s["n_items"], GB=round(s["bytes"] / 1e9, 3), n_members=s["n_members"])
                      for sp, s in man["splits"].items()}, indent=1))
    for w in man["warnings"]:
        print("WARNING:", w)


def cmd_status(a, reg):
    root = Path(a.root) if a.root else default_root()
    for n in reg.names(a.datasets):
        d = root / n
        comp = (d / "_COMPLETE").exists()
        try:
            nt, done, miss = part_status(d)
        except Exception as ex:          # noqa: BLE001
            nt, done, miss = "?", [], str(ex)
        gb = ""
        if comp:
            m = json.loads((d / "manifest.json").read_text())
            gb = " ".join(f"{sp}={s['bytes'] / 1e9:.2f}GB" for sp, s in m["splits"].items())
        print(f"{n:20s} complete={int(comp)} parts={len(done)}/{nt} missing={miss if miss else '-'} {gb}")


def cmd_budget(a, reg):
    root = Path(a.root) if a.root else default_root()
    rows = reg.budget_table()
    tot = {"train_stage": [0.0, 0.0], "eval_stage": [0.0, 0.0]}
    print(f"{'dataset':20s} {'type':10s} {'role':8s} {'train':>7s} {'val':>6s} {'test':>6s} {'calib':>6s}   actual GB")
    for r in rows:
        act = ""
        m = root / r["name"] / "manifest.json"
        actual = {}
        if (root / r["name"] / "_COMPLETE").exists():
            man = json.loads(m.read_text())
            actual = {sp: s["bytes"] / 1e9 for sp, s in man["splits"].items()}
            actual["geom"] = man.get("shared_geom_bytes", 0) / 1e9
            act = " ".join(f"{k}={v:.2f}" for k, v in actual.items())
        print(f"{r['name']:20s} {r['type']:10s} {r['role']:8s} {r['train']:7.2f} {r['val']:6.2f} {r['test']:6.2f} "
              f"{r['calib']:6.2f}   {act}")
        tot["train_stage"][0] += r["train"] + r["val"]
        tot["eval_stage"][0] += r["test"] + r["calib"]
        tot["train_stage"][1] += actual.get("train", 0) + actual.get("val", 0) + actual.get("geom", 0)
        tot["eval_stage"][1] += actual.get("test", 0) + actual.get("calib", 0) + actual.get("geom", 0)
    b = reg.budget
    print(f"train stage (train+val): planned {tot['train_stage'][0]:.1f} GB, actual {tot['train_stage'][1]:.1f} GB, "
          f"cap {b.get('train_stage_gb')} GB")
    print(f"eval stage (test+calib): planned {tot['eval_stage'][0]:.1f} GB, actual {tot['eval_stage'][1]:.1f} GB, "
          f"cap {b.get('eval_stage_gb')} GB")


def cmd_jobspec(a, reg):
    e = reg[a.dataset]
    j = e["jobs"]
    print(f"N_TASKS={int(j['n_tasks'])} CPUS={int(j['cpus'])} MEM_GB={int(j['mem_gb'])} TIME={j['time']} "
          f"TMP_GB={int(j['tmp_gb'])} QUEUE={j['queue']} THROTTLE={int(j['throttle'])} "
          f"COPY_SOURCE={int(bool(j.get('copy_source')))}")


def cmd_stage_list(a, reg):
    root = Path(a.root) if a.root else default_root()
    splits = [s for s in a.splits.split(",") if s]
    for n in reg.names(a.datasets):
        for rel, b in stage_files(n, splits, root):
            print(f"{n}\t{rel}\t{b}")


def cmd_verify_local(a, reg):
    root = Path(a.root) if a.root else default_root()
    splits = [s for s in a.splits.split(",") if s]
    total = 0
    for n in reg.names(a.datasets):
        b = verify_local(n, splits, a.dest, root)
        total += b
        write_json_atomic(Path(a.dest) / n / "_STAGED.json",
                          dict(splits=splits, bytes=b, source_root=str(root),
                               manifest_md5=md5_file(root / n / "manifest.json"),
                               time=time.strftime("%Y-%m-%dT%H:%M:%S")))
    print(total)


def cmd_names(a, reg):
    print(" ".join(reg.names(a.datasets)))


def cmd_clean(a, reg):
    reg[a.dataset]
    root = (Path(a.root) if a.root else default_root()).resolve()
    d = (root / a.dataset).resolve()
    if not any(k in str(root) for k in ("joint_cache", "joint_smoke", "joint_test")) and not a.force_root:
        raise SystemExit(f"refusing to delete under {root} (not a joint_cache root; --force-root to override)")
    if d.parent != root or "lab-data" in str(d):
        raise SystemExit(f"refusing to delete {d}")
    if not a.yes:
        raise SystemExit(f"would delete {d}; pass --yes")
    if d.exists():
        shutil.rmtree(d)
    print(f"deleted {d}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m ariadne.joint.run")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn):
        s = sub.add_parser(name)
        s.set_defaults(fn=fn)
        s.add_argument("--registry", default=None)
        s.add_argument("--root", default=None)
        return s

    s = add("plan", cmd_plan); s.add_argument("--dataset", required=True); s.add_argument("--n-tasks", type=int)
    s = add("convert", cmd_convert)
    s.add_argument("--dataset", required=True); s.add_argument("--task", type=int, required=True)
    s.add_argument("--n-tasks", type=int, required=True); s.add_argument("--limit-units", type=int, default=None)
    s.add_argument("--source-local", default=None); s.add_argument("--tmpdir", default=None)
    s.add_argument("--splits", default=None,
                   help="opt-in comma list (e.g. test,calib): convert only these splits' units (default: all)")
    s = add("finalize", cmd_finalize); s.add_argument("--dataset", required=True)
    s.add_argument("--allow-missing", action="store_true")
    s.add_argument("--norm-from", default=None,
                   help="opt-in JSON {'datasets': {name: {'fields': {f: {'center', 'scale', ...}}, ...}}}: restore "
                        "these norm constants instead of the computed ones (rebuilds without the stats split)")
    s = add("status", cmd_status); s.add_argument("--datasets", default="all")
    add("budget", cmd_budget)
    s = add("names", cmd_names); s.add_argument("--datasets", default="all")
    s = add("jobspec", cmd_jobspec); s.add_argument("--dataset", required=True)
    s = add("stage-list", cmd_stage_list); s.add_argument("--datasets", default="role:train")
    s.add_argument("--splits", default="train,val")
    s = add("verify-local", cmd_verify_local); s.add_argument("--datasets", default="role:train")
    s.add_argument("--splits", default="train,val"); s.add_argument("--dest", required=True)
    s = add("clean", cmd_clean); s.add_argument("--dataset", required=True); s.add_argument("--yes", action="store_true")
    s.add_argument("--force-root", action="store_true")
    a = p.parse_args(argv)
    reg = load_registry(a.registry)
    a.fn(a, reg)


if __name__ == "__main__":
    sys.exit(main())
