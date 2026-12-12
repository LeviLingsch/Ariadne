"""Validation, token measurement and round-trip test of the vtkhdf converter family
(ariadne/joint/converters/vtkhdf.py): cone2d, seq2d_squarecloud, awa2d_csin, hea2d_lsin, shift_crash, team24.

Per dataset:
  1. source checks through the converter (layout, registry facts) and the unit list per split
  2. split membership vs the plan / existing references (cone2d: pointcloud_patches.ConeSource.samples; the
     others: the plan's ranges), subsampled members a subset of the full split, test keeps every member
  3. 3 samples (first unit of every split): shapes, fields, non-finite count, value range
  4. MEASURED tokens: build_cells on 20 items (evenly spaced over the train, else test, units) at n_max
     16 / 32 / 48 (+ 8 for volumes) with the registry base_div -> points per token and tokens per item
  5. round trip: 2 units per split (<= 2 frames each) -> DatasetWriter via the real converter -> finalize ->
     JointDataset: points exact, f32 values exact, f16 train within 2^-11 of the item spread, patch cache
     identical to build_cells on the stored points
  6. timing of one full unit per split -> hours per array task at the registry n_tasks

  python scripts/joint/test_vtkhdf.py [--datasets a,b] [--root DIR] [--out JSON] [--no-timing] [--n-token-items 20]
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

P3 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(P3))

from ariadne.dataloader.pointcloud_patches import build_cells  # noqa: E402
from ariadne.joint.converters.vtkhdf import Converter, ConeConverter, MultiFileConverter  # noqa: E402
from ariadne.joint.format import JointDataset, finalize  # noqa: E402
from ariadne.joint.patch_cache import base_div_for  # noqa: E402
from ariadne.joint.registry import load_registry, resolve_split  # noqa: E402
from ariadne.joint.run import _task_chunk, make_writer  # noqa: E402

FAMILY = ["cone2d", "seq2d_squarecloud", "awa2d_csin", "hea2d_lsin", "shift_crash", "team24"]


def _rng(a, b):
    return np.arange(int(a), int(b))


def full_ids(conv):
    if isinstance(conv, ConeConverter):
        return np.arange(len(conv._src().sample_offsets) - 1)
    if isinstance(conv, MultiFileConverter):
        conv._files()
        return conv._ids
    return np.arange(conv._src().n_samples)


def reference_split(name, conv, ids):
    if name == "cone2d":
        s = conv._src().samples
        return {k: np.sort(v) for k, v in s.items()}, "ConeSource.samples (n_train 100, n_val 16)"
    if name == "awa2d_csin":
        return {"train": _rng(0, 1140), "val": _rng(1140, 1260), "test": _rng(1260, 1500)}, "plan 0:1140/1140:1260/1260:1500"
    if name == "hea2d_lsin":
        return {"test": _rng(1260, 1500), "calib_pool": _rng(0, 1140)}, "plan test 1260:1500, calib from 0:1140"
    if name == "seq2d_squarecloud":
        ex = [int(x) for x in conv.entry["split"].get("exclude", [])]
        return {"train": np.setdiff1d(_rng(0, 8088), ex), "val": _rng(8088, 8208), "test": _rng(8208, 8448)}, \
            "plan last 240 test / 120 val, train 0:8088 minus the duplicate exclusions"
    if name == "shift_crash":
        keep = ids[~np.isin(ids, [657, 658, 686])]
        return {"train": keep[:-50], "val": keep[-50:-40], "test": keep[-40:]}, "plan last 40 / 10 of sorted ids minus 3"
    if name == "team24":
        return {"test": ids[384:512], "calib_pool": ids[0:16]}, "plan sorted positions 384:512 test, 0:16 calib"
    return None, "no reference"


def check_splits(name, e, conv, units):
    ids = full_ids(conv)
    full = resolve_split(e, ids=ids)
    ref, desc = reference_split(name, conv, ids)
    rep = dict(reference=desc, n_ids=int(len(ids)))
    ok = True
    for s, v in full.items():
        if ref is None:
            continue
        if s == "calib":
            pool = ref["calib_pool"]
            rep["calib_within_pool"] = bool(np.isin(v, pool).all())
            rep["calib_disjoint_from_test"] = bool(not np.isin(v, full["test"]).any())
            ok &= rep["calib_within_pool"] and rep["calib_disjoint_from_test"]
        else:
            rep[f"{s}_equal_ref"] = bool(np.array_equal(np.sort(v), np.sort(ref[s])))
            ok &= rep[f"{s}_equal_ref"]
        rep[f"{s}_range"] = [int(v.min()), int(v.max()), int(len(v))] if len(v) else []
    per = {}
    for u in units:
        per.setdefault(u["split"], set()).add(int(u["member"]))
    for s, mem in per.items():
        rep[f"{s}_units_subset"] = bool(np.isin(sorted(mem), full[s]).all())
        ok &= rep[f"{s}_units_subset"]
        rep[f"{s}_n_members"] = len(mem)
        rep[f"{s}_n_full"] = int(len(full[s]))
    if "test" in per:
        rep["test_keeps_all"] = len(per["test"]) == len(full["test"])
        ok &= rep["test_keeps_all"]
    rep["n_units_per_split"] = {s: sum(1 for u in units if u["split"] == s) for s in per}
    rep["n_items_per_split"] = {s: sum(len(u.get("times", [0])) for u in units if u["split"] == s) for s in per}
    rep["ok"] = bool(ok)
    return rep


def source_item(conv, e, split, member, t):
    """(points (N, d) f32, {field: (N,) f32}) straight from the source, as the converter would write it."""
    if isinstance(conv, ConeConverter):
        src = conv._src()
        i = conv._index[split][(member, t)]
        return src.load_all(split, i)
    if isinstance(conv, MultiFileConverter):
        src = conv._open(member)
        try:
            if e["geometry"] == "per_frame":
                ref = src.points(0, 3).astype(np.float64)
                v = src.values(t)
                pts = (ref + np.stack([v["u_x"], v["u_y"], v["u_z"]], 1).astype(np.float64)).astype(np.float32)
                return pts, v
            return src.points(0, 3), src.values(t)
        finally:
            src.close()
    src = conv._src()
    a, _ = src.sample_steps(member)
    if e["geometry"] == "fixed":
        return src.points(0, e["dim"]), src.values(a + t)
    return src.points(a, e["dim"]), src.values(a)


def unit_items(u):
    if "times" in u:
        return [(u["split"], int(u["member"]), int(t)) for t in u["times"]]
    if "time" in u:
        return [(u["split"], int(u["member"]), int(u["time"]))]
    return [(u["split"], int(u["member"]), -1)]


def sample_checks(e, conv, units):
    out, seen = [], set()
    for u in units:
        if u["split"] in seen:
            continue
        seen.add(u["split"])
        its = unit_items(u)
        sp, m, t = its[len(its) // 2]
        pts, vals = source_item(conv, e, sp, m, t)
        rec = dict(split=sp, member=m, time=t, n_points=int(len(pts)), points_shape=list(pts.shape),
                   points_nonfinite=int((~np.isfinite(pts)).sum()), bbox=[pts.min(0).tolist(), pts.max(0).tolist()],
                   fields={})
        for f in e["fields"]:
            x = vals[f].astype(np.float64)
            fin = np.isfinite(x)
            xf = x[fin]
            rec["fields"][f] = dict(shape=list(x.shape), nonfinite=int((~fin).sum()), min=float(xf.min()),
                                    max=float(xf.max()), mean=float(xf.mean()), std=float(xf.std()))
        out.append(rec)
        if len(out) >= 3:
            break
    return out


def token_counts(name, e, conv, units, n_items=20):
    pool = [u for u in units if u["split"] == "train"] or [u for u in units if u["split"] == "test"]
    items = []
    for u in pool:
        items += unit_items(u)
    if e["geometry"] == "fixed":
        items = items[:1]
    else:
        idx = np.unique(np.linspace(0, len(items) - 1, min(n_items, len(items))).round().astype(int))
        items = [items[i] for i in idx]
    ns = [16, 32, 48] + ([8] if e["type"] == "volume3d" else []) + [n for n in e["patch"]["n_max"] if n not in (8, 16, 32, 48)]
    bd = e["patch"]["base_div"]
    rows = {n: [] for n in ns}
    npts = []
    t0 = time.time()
    for sp, m, t in items:
        pts, _ = source_item(conv, e, sp, m, t)
        pts = np.ascontiguousarray(pts, np.float32)
        npts.append(len(pts))
        for n in ns:
            try:
                b = base_div_for(bd, n)
            except KeyError:
                b = base_div_for(bd, 32)          # n48 for Cone: the n32 / n64 base_div (10)
            c = build_cells(pts, n, b, int(e["patch"]["max_depth"]))
            rows[n].append(dict(L=len(c), fill=float(np.mean(c.count)), maxc=int(c.count.max())))
    out = dict(n_items=len(items), fixed=e["geometry"] == "fixed", points_per_item=dict(
        mean=float(np.mean(npts)), min=int(np.min(npts)), max=int(np.max(npts))), seconds=time.time() - t0, n_max={})
    for n in ns:
        L = np.array([r["L"] for r in rows[n]], np.float64)
        out["n_max"][n] = dict(tokens_per_item_mean=float(L.mean()), tokens_min=int(L.min()), tokens_max=int(L.max()),
                               points_per_token=float(np.sum(npts) / L.sum()),
                               base_div=(base_div_for(bd, n) if not isinstance(bd, dict) or n in bd else base_div_for(bd, 32)))
    return out


def roundtrip(name, e, reg, units, root, max_frames=2, source_path=None):
    if (root / name).exists():
        shutil.rmtree(root / name)
    sel = []
    for sp in ("train", "val", "test", "calib"):
        for u in [u for u in units if u["split"] == sp][:2]:
            u = dict(u)
            if "times" in u:
                u["times"] = u["times"][:max_frames]
            sel.append(u)
    conv = Converter(e, reg, source_path=source_path)
    conv.units()
    w = make_writer(e, 0, 1, root=root, source=dict(path=e["source"], note="test_vtkhdf"))
    for u in sel:
        conv.process(u, w)
    w.close(extra=dict(notes=conv.notes))
    man = finalize(name, root=root, entry=e)
    ds = JointDataset(name, root=root)
    res = dict(n_items={sp: ds.n_items(sp) for sp in ds.splits}, points_exact=True, f32_exact=True, f16_max_rel=0.0,
               cache_equal_build_cells=True, valid_false=[], n_checked=0)
    checked_cache = 0
    for sp in ds.splits:
        for i in range(ds.n_items(sp)):
            it = ds.item(sp, i)
            geo = ds.geometry(sp, i)
            pts, vals = source_item(conv, e, sp, it["member"], it["time"])
            src = np.stack([vals[f] for f in e["fields"]], 1).astype(np.float32)
            res["points_exact"] &= bool(np.array_equal(geo.points, pts.astype(np.float32)))
            if not it["valid"].all():
                res["valid_false"].append([sp, it["member"], it["time"],
                                           [f for f, v in zip(e["fields"], it["valid"]) if not v]])
            if ds.manifest["splits"][sp]["encoding"] == "f16_affine":
                d = np.abs(it["values"].astype(np.float64) - src).max(0)
                spread = np.abs(src - src.mean(0, keepdims=True)).max(0)
                res["f16_max_rel"] = max(res["f16_max_rel"], float(np.max(d / np.where(spread > 0, spread, 1))))
            else:
                res["f32_exact"] &= bool(np.array_equal(it["values"], src))
            if checked_cache < 2:
                for n in e["patch"]["n_max"]:
                    lc = ds.cache(sp, i, n, 0)
                    c = build_cells(geo.points, n, base_div_for(e["patch"]["base_div"], n), int(e["patch"]["max_depth"]))
                    same = (np.array_equal(lc.perm, c.idx) and np.array_equal(lc.count, c.count)
                            and np.allclose(lc.center, c.center, rtol=0, atol=0) and np.array_equal(lc.half, c.half))
                    res["cache_equal_build_cells"] &= bool(same)
                checked_cache += 1
            res["n_checked"] += 1
    res["f16_within_bound"] = res["f16_max_rel"] <= 2.0 ** -11 * 1.01
    res["norm"] = man["norm"]
    res["stats"] = {f: {k: man["stats"][f].get(k) for k in ("n", "mean", "std", "median", "iqr_std", "mad_std", "min",
                                                             "max")} | {"clipped_std": man["stats"][f].get("clipped", {}).get("std")}
                    for f in man["stats"]}
    res["notes"] = conv.notes
    res["bytes"] = {sp: s["bytes"] for sp, s in man["splits"].items()}
    res["shared_geom_bytes"] = man["shared_geom_bytes"]
    res["bytes_per_item"] = {sp: s["bytes"] / max(s["n_items"], 1) for sp, s in man["splits"].items()}
    return res


def timing(e, reg, units, root, source_path=None):
    conv = Converter(e, reg, source_path=source_path)
    conv.units()
    w = make_writer(e, 0, 1, root=root / "_timing", source=None)
    out = {}
    for sp in ("train", "val", "test", "calib"):
        us = [u for u in units if u["split"] == sp]
        if not us:
            continue
        u = us[len(us) // 2]
        t0 = time.time()
        conv.process(u, w)
        out[sp] = dict(seconds=time.time() - t0, n_units=len(us), frames=len(u.get("times", [0])))
    w._buf.clear()
    n = int(e["jobs"]["n_tasks"])
    per_unit = np.asarray([out[u["split"]]["seconds"] for u in units])
    secs = []
    for t in range(n):
        lo, hi = _task_chunk(len(units), t, n)
        secs.append(float(per_unit[lo:hi].sum()))
    shutil.rmtree(root / "_timing", ignore_errors=True)
    return dict(per_split=out, total_hours=float(per_unit.sum()) / 3600, n_tasks=n, max_task_hours=max(secs) / 3600)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", default=",".join(FAMILY))
    p.add_argument("--root", default=os.path.join(os.environ.get("SCRATCH", "/tmp"), "ariadne", "joint_test", "vtkhdf"))
    p.add_argument("--out", default=None)
    p.add_argument("--no-timing", action="store_true")
    p.add_argument("--n-token-items", type=int, default=20)
    p.add_argument("--local-source", action="append", default=[], help="name=path of a node-local source copy")
    a = p.parse_args()
    reg = load_registry()
    local = dict(s.split("=", 1) for s in a.local_source)
    root = Path(a.root)
    root.mkdir(parents=True, exist_ok=True)
    report = {}
    for name in a.datasets.split(","):
        e = copy.deepcopy(reg[name])
        t0 = time.time()
        rec = {}
        try:
            conv = Converter(e, reg, source_path=local.get(name))
            units = conv.units()
            rec["n_units"] = len(units)
            rec["splits"] = check_splits(name, e, conv, units)
            rec["verify"] = conv.notes.get("verify")
            rec["samples"] = sample_checks(e, conv, units)
            print(json.dumps({name: {"splits": rec["splits"], "samples": rec["samples"]}}, default=str)[:3000], flush=True)
            rec["tokens"] = token_counts(name, e, conv, units, a.n_token_items)
            print(json.dumps({name: {"tokens": rec["tokens"]}}, default=str), flush=True)
            rec["roundtrip"] = roundtrip(name, e, reg, units, root, source_path=local.get(name))
            if not a.no_timing:
                rec["timing"] = timing(e, reg, units, root, source_path=local.get(name))
        except Exception as ex:     # noqa: BLE001
            import traceback
            rec["error"] = f"{type(ex).__name__}: {ex}"
            rec["traceback"] = traceback.format_exc()
        rec["elapsed_s"] = time.time() - t0
        report[name] = rec
        print(json.dumps({name: {k: v for k, v in rec.items() if k not in ("samples", "splits")}}, default=str)[:6000],
              flush=True)
        if a.out:
            Path(a.out).write_text(json.dumps(report, indent=1, default=str))
    print("SUMMARY")
    for n, r in report.items():
        if "error" in r:
            print(f"{n:18s} ERROR {r['error']}")
            continue
        rt = r["roundtrip"]
        tk = r["tokens"]["n_max"]
        print(f"{n:18s} split_ok={r['splits']['ok']} pts_exact={rt['points_exact']} f32_exact={rt['f32_exact']} "
              f"f16_ok={rt['f16_within_bound']} cache_ok={rt['cache_equal_build_cells']} "
              f"nonfinite={sum(v['nonfinite'] for s in r['samples'] for v in s['fields'].values())} "
              f"ppt16={tk[16]['points_per_token']:.2f} ppt32={tk[32]['points_per_token']:.2f} "
              f"ppt48={tk[48]['points_per_token']:.2f} tok32={tk[32]['tokens_per_item_mean']:.0f} "
              f"max_task_h={r.get('timing', {}).get('max_task_hours', float('nan')):.2f}")


if __name__ == "__main__":
    main()
