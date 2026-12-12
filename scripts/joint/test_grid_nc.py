"""Validation + round-trip test of the grid_nc converter family (ariadne/joint/converters/grid_nc.py).

Per dataset (default: every registry entry with reader grid_nc):
  1. source checks through the converter (shapes, member ids, dim order) and the unit list per split
  2. split membership vs the EXISTING references (reproduced exactly where the plan says so):
       riemann2d   pointcloud_patches.RIEMANN_MEMBER_RANGES
       ieu2d_gauss token_data/Phaedra_tokens/IEU2D_GaussTokens.nc split_*_range attributes
       awa2d_layer, ot2_mhd2d, alc2d_sin   token_data/Phaedra_tokens_v2/prep/<name>.json "splits"
       shear3d, curvedriemann3d            dataloader._split_members(n, 0.04, 0.04, seed 0)
       tg3d        dataloader._split_members_contiguous(10000, 9640)
       ewa3d_seismic  new contiguous split 0:4640 / 4640:4760 / 4760:5000
       well_mhd64  The Well split variable (test = code 'test', calib drawn from code 'train')
     plus: subsampled units are a subset of the full split, test keeps every member
  3. 3 samples (first member of train/val/test or test/calib, one frame): shape, non-finite count, value
     range, wrap ratio
  4. round trip: 2 units per split (first 3 frames) -> DatasetWriter via the real converter -> finalize ->
     JointDataset; f32 splits must equal the source bit for bit, f16 train within 2^-11 of the item spread;
     static fields likewise
  5. timing of one full unit per split -> seconds per task at the registry n_tasks

  python scripts/joint/test_grid_nc.py [--datasets a,b] [--root DIR] [--out JSON]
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

import h5py
import numpy as np

P3 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(P3))

from ariadne.dataloader.dataloader import _split_members, _split_members_contiguous  # noqa: E402
from ariadne.dataloader.pointcloud_patches import RIEMANN_MEMBER_RANGES  # noqa: E402
from ariadne.joint.converters.grid_nc import wrap_ratio  # noqa: E402
from ariadne.joint.format import JointDataset, finalize  # noqa: E402
from ariadne.joint.registry import load_registry, resolve_split  # noqa: E402
from ariadne.joint.run import get_converter, make_writer, _task_chunk  # noqa: E402

lab = "/path/to/raw_data"
V2 = f"{lab}/token_data/Phaedra_tokens_v2/prep"
V2_NAME = {"awa2d_layer": "AWA_2D_Layer", "ot2_mhd2d": "CEU-MAX_2D_OrszagTang2Uncertainties", "alc2d_sin": "ALC_2D_Sin"}


def _rng(a, b):
    return np.arange(int(a), int(b))


def reference_split(name, n_mem, conv):
    """-> ({split: ids} of the existing reference, description) or (None, reason)."""
    if name == "riemann2d":
        return {s: _rng(*RIEMANN_MEMBER_RANGES[s]) for s in ("train", "val", "test")}, "RIEMANN_MEMBER_RANGES"
    if name == "ieu2d_gauss":
        with h5py.File(f"{lab}/token_data/Phaedra_tokens/IEU2D_GaussTokens.nc", "r") as f:
            r = {s: f.attrs[f"split_{s}_range"] for s in ("train", "val", "test")}
        return {s: _rng(*(v.decode() if isinstance(v, bytes) else str(v)).split(":")) for s, v in r.items()}, \
            "IEU2D_GaussTokens.nc attrs"
    if name in V2_NAME:
        sp = json.load(open(f"{V2}/{V2_NAME[name]}.json"))["splits"]
        return {s: _rng(*v) for s, v in sp.items()}, f"v2 prep {V2_NAME[name]}.json"
    if name in ("shear3d", "curvedriemann3d"):
        tr, va, te = _split_members(n_mem, 0.04, 0.04, 0)
        return {"train": np.sort(tr), "val": np.sort(va), "test": np.sort(te)}, "_split_members(n, .04, .04, 0)"
    if name == "tg3d":
        tr, va, te = _split_members_contiguous(n_mem, 9640)
        return {"train": tr, "val": va, "test": te}, "_split_members_contiguous(10000, 9640)"
    if name == "ewa3d_seismic":
        return {"train": _rng(0, 4640), "val": _rng(4640, 4760), "test": _rng(4760, 5000)}, "plan: last 240 test"
    wc = (conv.entry.get("split") or {}).get("well_codes")
    if wc:                                      # a role: train Well file split by `ranges` (grid_nc_public)
        codes = conv._codes(n_mem)
        return {s: np.flatnonzero(codes == w) for s, w in wc.items()}, "The Well split variable (well_codes)"
    if name == "well_mhd64":
        codes = conv._codes(n_mem)
        return {"test": np.flatnonzero(codes == "test"), "calib_pool": np.flatnonzero(codes == "train")}, \
            "The Well split variable"
    return None, "no reference"


def check_splits(name, e, conv, units, n_mem):
    rep = {}
    codes = conv._codes(n_mem) if e["split"]["rule"] == "well_split" else None
    full = resolve_split(e, ids=np.arange(n_mem), codes=codes)
    ref, desc = reference_split(name, n_mem, conv)
    rep["reference"] = desc
    ok = True
    for s, ids in full.items():
        if ref is None:
            continue
        if s == "calib":
            pool = ref.get("calib_pool", ref.get("train"))
            same = bool(np.isin(ids, pool).all())
            rep["calib_within_ref_train"] = same
            # held-out: calib must be disjoint from the evaluated test members
            rep["calib_disjoint_from_test"] = bool(not np.isin(ids, full["test"]).any())
            ok &= same and rep["calib_disjoint_from_test"]
        else:
            same = bool(np.array_equal(np.sort(ids), np.sort(ref[s])))
            rep[f"{s}_equal_ref"] = same
            ok &= same
    per = {}
    for u in units:
        per.setdefault(u["split"], set()).add(u["member"])
    for s, mem in per.items():
        sub = bool(np.isin(sorted(mem), full[s]).all())
        rep[f"{s}_units_subset"] = sub
        ok &= sub
        rep[f"{s}_n_members"] = len(mem)
        rep[f"{s}_n_full"] = int(len(full[s]))
    if "test" in per:
        rep["test_keeps_all"] = len(per["test"]) == len(full["test"])
        ok &= rep["test_keeps_all"]
    rep["ok"] = bool(ok)
    return rep


def sample_checks(e, conv, units):
    h = conv._h()
    out = []
    seen = set()
    for u in units:
        if u["split"] in seen:
            continue
        seen.add(u["split"])
        m, t = u["member"], u["times"][len(u["times"]) // 2]
        rec = dict(split=u["split"], member=m, time=t, fields={})
        for f in e["fields"]:
            x = h[f][m, t].astype(np.float64)
            fin = np.isfinite(x)
            xf = x[fin]
            rec["fields"][f] = dict(shape=list(x.shape), nonfinite=int((~fin).sum()), min=float(xf.min()),
                                    max=float(xf.max()), mean=float(xf.mean()), std=float(xf.std()),
                                    wrap=[round(v, 3) for v in wrap_ratio(np.where(fin, x, 0))])
        for f in e.get("static_fields") or []:
            x = h[f][m].astype(np.float64)
            rec["fields"][f + "(static)"] = dict(shape=list(x.shape), nonfinite=int((~np.isfinite(x)).sum()),
                                                 min=float(np.nanmin(x)), max=float(np.nanmax(x)))
        # t = 0 and the invalid-rule times: which fields are constant there?
        rec["t0_std"] = {f: float(h[f][m, 0].std()) for f in e["fields"]}
        out.append(rec)
    return out


def roundtrip(name, e, reg, units, root):
    if (root / name).exists():
        shutil.rmtree(root / name)
    sel = []
    for sp in ("train", "val", "test", "calib"):
        us = [u for u in units if u["split"] == sp][:2]
        for u in us:
            u = dict(u)
            u["times"] = u["times"][:3]
            sel.append(u)
    conv = get_converter(e)(e, reg)
    conv.units()
    w = make_writer(e, 0, 1, root=root, source=dict(path=e["source"], note="test_grid_nc"))
    for u in sel:
        conv.process(u, w)
    w.close(extra=dict(notes=conv.notes))
    man = finalize(name, root=root, entry=e)
    ds = JointDataset(name, root=root)
    h = conv._h()
    res = dict(n_items={sp: ds.n_items(sp) for sp in ds.splits}, f32_exact=True, f16_max_rel=0.0,
               static_exact=True, valid_false=[])
    for sp in ds.splits:
        for i in range(ds.n_items(sp)):
            it = ds.item(sp, i)
            m, t = it["member"], it["time"]
            src = np.stack([h[f][m, t] for f in e["fields"]]).astype(np.float32)
            if not it["valid"].all():
                res["valid_false"].append([sp, m, t, [f for f, v in zip(e["fields"], it["valid"]) if not v]])
            if sp == "train":
                d = np.abs(it["values"].astype(np.float64) - src).reshape(len(src), -1).max(1)
                spread = np.abs(src - src.reshape(len(src), -1).mean(1).reshape(-1, *[1] * (src.ndim - 1)))
                spread = spread.reshape(len(src), -1).max(1)
                rel = float(np.max(d / np.where(spread > 0, spread, 1)))
                res["f16_max_rel"] = max(res["f16_max_rel"], rel)
            else:
                res["f32_exact"] &= bool(np.array_equal(it["values"], src))
                if e.get("static_fields"):
                    st = np.stack([h[f][m] for f in e["static_fields"]]).astype(np.float32)
                    res["static_exact"] &= bool(np.array_equal(it["static"], st))
    res["f16_within_bound"] = res["f16_max_rel"] <= 2.0 ** -11 * 1.01
    res["norm"] = man["norm"]
    res["stats_train_or_calib"] = {f: {k: man["stats"][f].get(k) for k in ("n", "mean", "std", "median", "iqr_std",
                                                                         "mad_std", "min", "max")}
                                   | {"clipped_std": man["stats"][f].get("clipped", {}).get("std")}
                                   for f in man["stats"]}
    res["notes"] = {k: v for k, v in conv.notes.items() if k not in ("units_per_split",)}
    res["bytes"] = {sp: s["bytes"] for sp, s in man["splits"].items()}
    return res


def timing(e, reg, units, root):
    """Seconds for one FULL unit of each split (writes to a throw-away writer, not finalized)."""
    conv = get_converter(e)(e, reg)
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
        out[sp] = dict(seconds=time.time() - t0, n_units=len(us), frames=len(u["times"]))
    w._buf.clear()      # drop, never flush
    tot = sum(v["seconds"] * v["n_units"] for v in out.values())
    n = int(e["jobs"]["n_tasks"])
    # per task: the max over contiguous chunks (units are ordered train, val, test, calib)
    secs = []
    per_unit = []
    for u in units:
        per_unit.append(out[u["split"]]["seconds"])
    per_unit = np.asarray(per_unit)
    for t in range(n):
        lo, hi = _task_chunk(len(units), t, n)
        secs.append(float(per_unit[lo:hi].sum()))
    shutil.rmtree(root / "_timing", ignore_errors=True)
    return dict(per_split=out, total_hours=tot / 3600, n_tasks=n, max_task_hours=max(secs) / 3600)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", default=None)
    p.add_argument("--root", default=os.path.join(os.environ.get("SCRATCH", "/tmp"), "ariadne", "joint_test",
                                                  "grid_nc"))
    p.add_argument("--out", default=None)
    p.add_argument("--no-timing", action="store_true")
    a = p.parse_args()
    reg = load_registry()
    names = reg.names(a.datasets) if a.datasets else [n for n in reg if reg[n]["reader"] == "grid_nc"]
    root = Path(a.root)
    root.mkdir(parents=True, exist_ok=True)
    report = {}
    for name in names:
        e = copy.deepcopy(reg[name])
        t0 = time.time()
        rec = {}
        try:
            conv = get_converter(e)(e, reg)
            units = conv.units()
            n_mem = int(conv._h()[e["fields"][0]].shape[0])
            rec["checks"] = {k: v for k, v in conv.notes.items() if k in ("member_coord_is_arange", "dim_order",
                                                                           "source_dtype", "source_layout",
                                                                           "well_split_convention",
                                                                           "well_split_counts", "units_per_split")}
            rec["n_units"] = len(units)
            rec["splits"] = check_splits(name, e, conv, units, n_mem)
            rec["samples"] = sample_checks(e, conv, units)
            rec["roundtrip"] = roundtrip(name, e, reg, units, root)
            if not a.no_timing:
                rec["timing"] = timing(e, reg, units, root)
        except Exception as ex:     # noqa: BLE001
            import traceback
            rec["error"] = f"{type(ex).__name__}: {ex}"
            rec["traceback"] = traceback.format_exc()
        rec["elapsed_s"] = time.time() - t0
        report[name] = rec
        print(json.dumps({name: rec}, default=str)[:4000], flush=True)
        if a.out:
            Path(a.out).write_text(json.dumps(report, indent=1, default=str))
    print("SUMMARY")
    for n, r in report.items():
        if "error" in r:
            print(f"{n:18s} ERROR {r['error']}")
            continue
        rt = r["roundtrip"]
        print(f"{n:18s} split_ok={r['splits']['ok']} f32_exact={rt['f32_exact']} f16_ok={rt['f16_within_bound']} "
              f"static_exact={rt['static_exact']} nonfinite_samples="
              f"{sum(v['nonfinite'] for s in r['samples'] for v in s['fields'].values())} "
              f"max_task_h={r.get('timing', {}).get('max_task_hours', float('nan')):.2f}")


if __name__ == "__main__":
    main()
