#!/usr/bin/env python
"""Arms C and D of the normalization test (renders/normalization_test, 2 Nov 2026): per-item value transforms
(ariadne/joint/item_norm.py), their tables and the spread diagnostics a downstream model would face.

  C  per sample: every (item, field) normalized by its own statistics;
  D  per trajectory, causal: every frame normalized by the statistics of its trajectory's initial frame (time 0).
Statistics: the field's per-dataset rule (registry `stats`; 'reference' counts as standard): mean / std, or the
winsorized ('clipped', 0.1 / 99.9 %) mean / std. Scale floor: --floor-frac x arm A's per-dataset scale (for C and D).
Kind per (dataset, field): the per-dataset asinh rule (kind, c and threshold of the source's transform spec) applied
to the TRAINING split's per-item |z|max = max over items of max(|max - center|, |min - center|) / floored scale.

Initial frames: the time-0 item of the same member in the shards (RiemannCurved, PDEBench CNS: every member of every
split has one); The Well TGC stores no time 0 in its shards, so its initial frames are read from the registry source
file (member m, time 0), after checking that a shard item equals the source at its (member, time).

Outputs in --out-dir: <dataset>_<split>_items.npz (member, time, valid, center, std, min, max per item and field),
<dataset>_initial.npz (member, center, std per field: the D table), transforms_C.json / transforms_D.json
(train_joint.py / eval_joint.py --transforms-from), spread.json (per dataset and field: spread of the per-sample and
per-initial-frame statistics in units of the per-dataset scale, and how far a trajectory's frames drift from its
initial-frame statistics).

  python scripts/joint/item_norm_tables.py --source $AE/Ariadne_public_fields_geo/config.json \\
      --datasets riemann2d,pdebench_cns2d,well_tgc64 --out-dir $SCRATCH/ariadne/normalization_test/itemnorm
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import time
from pathlib import Path

import h5py
import numpy as np

from ariadne.joint.format import JointDataset, default_root, write_json_atomic
from ariadne.joint.item_norm import robust_stats
from ariadne.joint.registry import load_registry
from ariadne.joint.transforms import manifest_md5

SPLITS = ("train", "val", "test")


def field_rules(entry, fields):
    st = entry.get("stats") or {}
    per = st.get("per_field") or {}
    return {f: ("clipped" if per.get(f, st.get("norm")) == "clipped" else "standard") for f in fields}


def chunk_stats(x, rule):
    """x (n, P) float64 -> center, std (n,) with robust_stats' definitions, vectorized."""
    if rule == "clipped":
        q = np.quantile(x, [0.001, 0.999], axis=1)
        x = np.clip(x, q[0][:, None], q[1][:, None])
    return x.mean(1), x.std(1)


def split_stats(ds, split, rules, chunk):
    """Per item and field: member, time, valid, center, std, min, max (physical values of the shards)."""
    F = len(ds.fields)
    out = {k: [] for k in ("member", "time", "valid", "center", "std", "min", "max")}
    for s in ds.manifest["splits"][split]["shards"]:
        h = ds._file(s["path"])
        n = int(s["n_items"])
        out["member"].append(np.asarray(h["member"], np.int64)); out["time"].append(np.asarray(h["time"], np.int64))
        v = np.asarray(h["valid"], bool).reshape(n, -1)
        out["valid"].append(v)
        C, S, MN, MX = (np.zeros((n, F)) for _ in range(4))
        for a in range(0, n, chunk):
            b = min(n, a + chunk)
            raw = np.asarray(h["data"][a:b], np.float64)                     # (k, F, *grid)
            if "data_offset" in h:
                shp = (b - a, F) + (1,) * (raw.ndim - 2)
                raw = raw * np.asarray(h["data_scale"][a:b], np.float64).reshape(shp) + \
                    np.asarray(h["data_offset"][a:b], np.float64).reshape(shp)
            raw = raw.astype(np.float32).astype(np.float64)                  # = format.decode_fields (float32 values)
            for fi, f in enumerate(ds.fields):
                x = raw[:, fi].reshape(b - a, -1)
                C[a:b, fi], S[a:b, fi] = chunk_stats(x, rules[f])
                MN[a:b, fi], MX[a:b, fi] = x.min(1), x.max(1)
        out["center"].append(C); out["std"].append(S); out["min"].append(MN); out["max"].append(MX)
    return {k: np.concatenate(v) for k, v in out.items()}


def initial_frames(name, entry, ds, tabs, rules, log):
    """member -> (center, std) per field of its time-0 frame: from the shards, else from the source file."""
    F = len(ds.fields)
    members = np.unique(np.concatenate([t["member"] for t in tabs.values()]))
    c0, s0 = np.full((len(members), F), np.nan), np.full((len(members), F), np.nan)
    src = np.zeros(len(members), np.int8)            # 1 shards, 2 source file
    row = {int(m): k for k, m in enumerate(members)}
    for t in tabs.values():
        for k in np.flatnonzero(t["time"] == 0):
            r = row[int(t["member"][k])]
            c0[r], s0[r], src[r] = t["center"][k], t["std"][k], 1
    missing = members[src == 0]
    if len(missing):
        path = entry["source"]
        log(f"[item_norm] {name}: {len(missing)} of {len(members)} members have no time-0 item in the shards; reading "
            f"their initial frames from {path}")
        with h5py.File(path, "r") as h:
            mid = np.asarray(h["member"][()])
            if not np.array_equal(mid, np.arange(len(mid))):
                raise SystemExit(f"{name}: the source's member coordinate is not 0..n-1; map member ids first")
            # check: one test item (float32 shards) equals the source at its (member, time)
            ts = tabs["test"]
            k = 0
            it = ds.item("test", k)
            for fi, f in enumerate(ds.fields):
                ref = np.asarray(h[f][int(ts["member"][k]), int(ts["time"][k])], np.float32)
                if not np.array_equal(ref.reshape(-1), np.asarray(it["values"][fi], np.float32).reshape(-1)):
                    raise SystemExit(f"{name}/{f}: test item 0 differs from the source at (member, time) "
                                     f"({ts['member'][k]}, {ts['time'][k]}): the time axis / member ids do not match")
            log(f"[item_norm] {name}: test item 0 == source[{ts['member'][k]}, {ts['time'][k]}] for every field")
            t0 = time.time()
            for m in missing:
                r = row[int(m)]
                for fi, f in enumerate(ds.fields):
                    c0[r, fi], s0[r, fi] = robust_stats(np.asarray(h[f][int(m), 0], np.float64), rules[f])
                src[r] = 2
            log(f"[item_norm] {name}: {len(missing)} initial frames read in {time.time() - t0:.0f} s")
    return dict(member=members, center=c0, std=s0, source=src)


def spread(t, init, base_c, base_s, fields, floor_frac):
    """Per field: the per-item (C) and per-initial-frame (D) statistics in units of the per-dataset scale, and the
    drift of the frames from their trajectory's initial-frame statistics."""
    row = {int(m): k for k, m in enumerate(init["member"])}
    mem = np.unique(t["member"])
    r0 = np.array([row[int(m)] for m in mem])
    ri = np.array([row[int(m)] for m in t["member"]])
    out = {}
    for fi, f in enumerate(fields):
        ok = t["valid"][:, fi]
        floor = floor_frac * base_s[f]
        c, s = t["center"][ok, fi], t["std"][ok, fi]
        sf = np.maximum(s, floor)
        c0, s0 = init["center"][r0, fi], init["std"][r0, fi]
        s0f = np.maximum(s0, floor)
        ci0, si0 = init["center"][ri[ok], fi], np.maximum(init["std"][ri[ok], fi], floor)
        q = lambda x: [float(v) for v in np.percentile(x, [1, 50, 99])]                # noqa: E731
        out[f] = dict(
            C=dict(n=int(ok.sum()), center_std=float(c.std() / base_s[f]), center_mean=float((c.mean() - base_c[f]) / base_s[f]),
                   scale_cv=float(sf.std() / sf.mean()), scale_p1_p50_p99=q(sf / base_s[f]),
                   scale_max_over_min=float(sf.max() / sf.min()), floor_frac=float((s < floor).mean())),
            D=dict(n=int(len(mem)), center_std=float(c0.std() / base_s[f]), center_mean=float((c0.mean() - base_c[f]) / base_s[f]),
                   scale_cv=float(s0f.std() / s0f.mean()), scale_p1_p50_p99=q(s0f / base_s[f]),
                   scale_max_over_min=float(s0f.max() / s0f.min()), floor_frac=float((s0 < floor).mean()),
                   frame_center_drift_p1_p50_p99=q((c - ci0) / si0), frame_scale_ratio_p1_p50_p99=q(sf / si0)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="arm A's run config.json (per-dataset records and transform spec)")
    ap.add_argument("--datasets", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--floor-frac", type=float, default=0.05, help="scale floor = this x the per-dataset scale")
    ap.add_argument("--joint-root", default=None)
    ap.add_argument("--chunk", type=int, default=64, help="items per read (2D); 3D reads a quarter")
    args = ap.parse_args()
    log = lambda *a: print(*a, flush=True)                                          # noqa: E731
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(Path(args.source).read_text())
    spec = cfg.get("transform_spec") or {}
    rule_kind, rule_c = spec.get("rule", ["asinh", 32.0])
    thr = float(spec.get("threshold", 100.0))
    reg = load_registry()
    root = args.joint_root or str(default_root())
    names = [n for n in args.datasets.split(",") if n]
    tf = {"sample": {}, "initial": {}}
    spreads = {}
    for name in names:
        t0 = time.time()
        ds = JointDataset(name, root=root)
        if ds.kind != "grid" or ds.static_fields:
            raise SystemExit(f"{name}: per-item transforms are implemented for grids without static fields")
        fields = list(ds.fields)
        A = cfg["transforms"][name]
        if A["manifest_md5"] != manifest_md5(ds):
            raise SystemExit(f"{name}: the source record's manifest md5 differs from {root}")
        rules = field_rules(reg[name], fields)
        base_c = {f: float(A["fields"][f]["center"]) for f in fields}
        base_s = {f: float(A["fields"][f]["scale"]) for f in fields}
        chunk = args.chunk if ds.dim == 2 else max(1, args.chunk // 4)
        tabs = {}
        for split in SPLITS:
            ts = time.time()
            tabs[split] = split_stats(ds, split, rules, chunk)
            np.savez(out / f"{name}_{split}_items.npz", fields=np.array(fields), **tabs[split])
            log(f"[item_norm] {name} {split}: {len(tabs[split]['member'])} items in {time.time() - ts:.0f} s")
        init = initial_frames(name, reg[name], ds, tabs, rules, log)
        if np.isnan(init["center"]).any():
            raise SystemExit(f"{name}: members without initial-frame statistics")
        table = out / f"{name}_initial.npz"
        np.savez(table, fields=np.array(fields), **init)
        tr = tabs["train"]
        row = {int(m): k for k, m in enumerate(init["member"])}
        ri = np.array([row[int(m)] for m in tr["member"]])
        for mode in ("sample", "initial"):
            recs = {}
            for fi, f in enumerate(fields):
                ok = tr["valid"][:, fi]
                c = tr["center"][ok, fi] if mode == "sample" else init["center"][ri[ok], fi]
                s = tr["std"][ok, fi] if mode == "sample" else init["std"][ri[ok], fi]
                s = np.maximum(s, args.floor_frac * base_s[f])
                zm = float(np.max(np.maximum(np.abs(tr["max"][ok, fi] - c), np.abs(tr["min"][ok, fi] - c)) / s))
                by_rule = zm > thr
                recs[f] = dict(kind=rule_kind if by_rule else "none", c=float(rule_c) if by_rule else None,
                               center=base_c[f], scale=base_s[f], base_center=base_c[f], base_scale=base_s[f],
                               rule=rules[f], zmax=zm, stats_split="train (per item)", threshold=thr,
                               source="rule" if by_rule else "default")
            inn = dict(mode=mode, floor_frac=args.floor_frac, field_order=fields)
            if mode == "initial":
                inn["table"] = str(table.resolve())
            tf[mode][name] = dict(dataset=name, manifest_md5=A["manifest_md5"],
                                  spec=f"{spec.get('canonical', '')};per-item-{mode}", fields=recs, item_norm=inn)
            log(f"[item_norm] {name} {mode}: " + ", ".join(f"{f} {r['kind']} (|z|max {r['zmax']:.3g})"
                                                          for f, r in recs.items()))
        spreads[name] = dict(test=spread(tabs["test"], init, base_c, base_s, fields, args.floor_frac),
                             train=spread(tabs["train"], init, base_c, base_s, fields, args.floor_frac),
                             rules=rules, initial_frames_from={"shards": int((init["source"] == 1).sum()),
                                                               "source_file": int((init["source"] == 2).sum())})
        log(f"[item_norm] {name} done in {time.time() - t0:.0f} s")
    meta = dict(created=_dt.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"), script="scripts/joint/item_norm_tables.py",
                source=str(Path(args.source).resolve()), datasets=names, floor_frac=args.floor_frac,
                rule=dict(kind=rule_kind, c=rule_c, threshold=thr), transform_spec=spec)
    for mode, arm in (("sample", "C"), ("initial", "D")):
        write_json_atomic(out / f"transforms_{arm}.json", dict(meta, kind=f"item_norm_transforms_{mode}",
                                                               transforms=tf[mode]))
    write_json_atomic(out / "spread.json", dict(meta, datasets=spreads))
    log(f"[item_norm] -> {out}/transforms_C.json, transforms_D.json, spread.json")


if __name__ == "__main__":
    main()
