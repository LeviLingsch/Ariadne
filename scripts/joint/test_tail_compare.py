#!/usr/bin/env python
"""CPU tests for the transform specs (ariadne/joint/transforms.py) and the registry train_exclude (mixture.py).

  python scripts/joint/test_tail_compare.py [--root $SCRATCH/ariadne/joint_cache] [--legacy-module <old transforms.py>]

T1  every transform of the tail-comparison specs (A asinh 8, B asinh 32, C log1p + asinh 32) and the legacy rule
    round-trips x -> y -> x to float64 precision (|dx| <= 1e-12 (|x - center| + scale)) on synthetic values spanning
    +-1.5 |z|max, the manifest quantiles / extremes and real val items; numpy, torch and the vectorised inverse agree;
    FieldCodec.from_record(record()) reproduces the codec; log1p refuses a field with negative values.
T2  the legacy rule (no --transform-spec) gives records identical to the pre-change module (all train datasets), and
    'rule=asinh:8' selects the same kinds / c on every field.
T3  the SEQ train_exclude removes exactly the train items whose raw max(|s_xx|, |s_xy|, |s_yy|) > 1000 (independent
    scan of the train shards), i.e. the registry members present in the train split, and nothing else: component table
    = old table minus exactly those items' rows, their pool weight 0, no draw ever returns them, other items' draw
    probabilities unchanged up to renormalisation, val / test untouched, no exclusion without the flag.
T4  EWA: no all-zero train frame (every (item, field) valid, per-item std > 0), so nothing is dropped.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ariadne.joint.format import JointDataset, default_root  # noqa: E402
from ariadne.joint.mixture import (DatasetSource, StreamConfig, build_sources,  # noqa: E402
                                     registry_train_exclude)
from ariadne.joint.registry import load_registry  # noqa: E402
from ariadne.joint.transforms import FieldCodec, TransformSpec, inverse_torch_vec  # noqa: E402

SPECS = {
    "legacy": None,
    "A": "rule=asinh:8",
    "B": "rule=asinh:32",
    "C": "rule=asinh:32,shift_crash/effective_plastic_strain=log1p:1",
}
TAIL = ("ewa3d_seismic", "seq2d_squarecloud", "shift_crash")
N_PASS, N_FAIL = [0], [0]


def check(ok, msg):
    if ok:
        N_PASS[0] += 1
        print(f"  PASS {msg}", flush=True)
    else:
        N_FAIL[0] += 1
        print(f"  FAIL {msg}", flush=True)


def roundtrip_err(cd, f, x):
    r = cd.records[f]
    y = cd.forward(f, x, dtype=np.float64)
    xr = cd.inverse(f, y)
    tol = 1e-12 * (np.abs(np.asarray(x, np.float64) - r["center"]) + r["scale"])
    return float(np.max(np.abs(xr - x) / tol)) if len(x) else 0.0, y


def t1(root, specs):
    print("T1 round trips", flush=True)
    for sname, stext in specs.items():
        spec = TransformSpec.parse(stext)
        for name in TAIL:
            ds = JointDataset(name, root=root)
            cd = FieldCodec.from_dataset(ds, spec=spec)
            cd2 = FieldCodec.from_record(json.loads(json.dumps(cd.record())))
            worst, worst_f32 = 0.0, 0.0
            for f, r in cd.records.items():
                st = ds.manifest["stats"][f]
                zm = r["zmax"] or 1.0
                c, s = r["center"], r["scale"]
                lo = c - 1.5 * zm * s
                hi = c + 1.5 * zm * s
                if r["kind"] == "log1p":
                    lo = 0.0                                          # the transform's domain x >= x0 = 0
                x = np.concatenate([np.linspace(lo, hi, 20001), [st["min"], st["max"], c, 0.0 if lo <= 0 else lo],
                                    list(st.get("quantiles", {}).values())])
                if r["kind"] == "log1p":
                    x = x[x >= 0]
                e, y = roundtrip_err(cd, f, x)
                worst = max(worst, e)
                # torch paths
                yt = torch.from_numpy(y)
                xt1 = cd.inverse_torch(f, yt).numpy()
                P = torch.tensor([cd.params(f)] * len(y), dtype=torch.float64)
                xt2 = inverse_torch_vec(yt, P[:, 0], P[:, 1], P[:, 2], P[:, 3], P[:, 4]).numpy()
                xn = cd.inverse(f, y)
                tol = 1e-12 * (np.abs(x - c) + s)
                check(np.all(np.abs(xt1 - xn) <= tol) and np.all(np.abs(xt2 - xn) <= tol),
                      f"{sname} {name}/{f} [{cd.describe(f)}] numpy / torch / vectorised inverse agree")
                check(np.array_equal(cd2.forward(f, x, np.float64), y), f"{sname} {name}/{f} record round trip")
                # float32 y (the model's representation): report only
                y32 = cd.forward(f, x)
                x32 = cd.inverse(f, y32)
                worst_f32 = max(worst_f32, float(np.max(np.abs(x32 - x) / (np.abs(x - c) + s))))
            # real val items (f32 shards)
            n = ds.n_items("val")
            for i in np.unique(np.linspace(0, n - 1, 4).round().astype(int)):
                it = ds.item("val", int(i))
                X = it["values"]
                for fi, f in enumerate(ds.fields):
                    xf = (X[fi] if ds.kind == "grid" else X[:, fi]).ravel().astype(np.float64)
                    if cd.records[f]["kind"] == "log1p":
                        check(float(xf.min()) >= 0.0, f"{sname} {name}/{f} val item {i} is non-negative (log1p domain)")
                    e, _ = roundtrip_err(cd, f, xf)
                    worst = max(worst, e)
            check(worst <= 1.0, f"{sname} {name}: every field round-trips to float64 precision (worst {worst:.3f} x tol "
                                f"1e-12 (|x - center| + scale)); through float32 y: worst rel {worst_f32:.2e}")
    # log1p guard
    ds = JointDataset("shift_crash", root=root)
    try:
        TransformSpec.parse("rule=asinh:32,shift_crash/u_x=log1p:1").decide(ds.manifest, "shift_crash")
        check(False, "log1p on a field with negative values is refused")
    except ValueError:
        check(True, "log1p on a field with negative values is refused")
    try:
        TransformSpec.parse("rule=asinh:32,shift_crash/no_such=asinh:4").decide(ds.manifest, "shift_crash")
        check(False, "unknown field in a spec is refused")
    except ValueError:
        check(True, "unknown field in a spec is refused")


def t2(root, legacy_module):
    print("T2 legacy equivalence", flush=True)
    reg = load_registry()
    old = None
    if legacy_module and Path(legacy_module).exists():
        sp = importlib.util.spec_from_file_location("old_transforms", legacy_module)
        old = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(old)
    n_tf = 0
    for name in reg.names("role:train"):
        try:
            ds = JointDataset(name, root=root)
        except FileNotFoundError:
            continue
        new_leg = FieldCodec.from_dataset(ds).records
        new_spec = FieldCodec.from_dataset(ds, spec=None).records
        a = FieldCodec.from_dataset(ds, spec=SPECS["A"]).records
        if old is not None:
            ref = old.decide(ds.manifest)
            check(ref == new_leg == new_spec, f"{name}: legacy records identical to the pre-change module")
        check(all(a[f]["kind"] == new_leg[f]["kind"] and a[f]["c"] == new_leg[f]["c"] for f in new_leg),
              f"{name}: 'rule=asinh:8' = legacy kinds / c")
        n_tf += sum(r["kind"] != "none" for r in new_leg.values())
    check(n_tf == 15, f"legacy rule transforms {n_tf} fields of the train datasets (design list: 15)")
    for sname in ("B", "C"):
        recs = {n: FieldCodec.from_dataset(JointDataset(n, root=root), spec=SPECS[sname]).records for n in TAIL}
        leg = {n: FieldCodec.from_dataset(JointDataset(n, root=root)).records for n in TAIL}
        same_set = all((recs[n][f]["kind"] != "none") == (leg[n][f]["kind"] != "none") for n in TAIL for f in leg[n])
        check(same_set, f"spec {sname}: the same field set is transformed as the legacy rule on {TAIL}")
    c = FieldCodec.from_dataset(JointDataset("shift_crash", root=root), spec=SPECS["C"]).records
    check(c["effective_plastic_strain"]["kind"] == "log1p" and c["effective_plastic_strain"]["c"] == 1.0,
          "spec C: shift_crash effective_plastic_strain is log1p c=1")
    check(c["stress_vm"]["kind"] == "none", "spec C: stress_vm untransformed (decision: not sparse, |z|max 85)")


def raw_stress_scan(ds, split="train"):
    F = ds.fields
    si = [F.index(f) for f in ("s_xx", "s_xy", "s_yy")]
    out, mem = [], []
    for s in ds.manifest["splits"][split]["shards"]:
        h = ds._file(s["path"])
        vp = np.asarray(h["val_ptr"], np.int64)
        V = h["values"]
        off = h["val_offset"] if "val_offset" in h else None
        sc = h["val_scale"] if "val_scale" in h else None
        for j in range(len(vp) - 1):
            x = np.asarray(V[vp[j]:vp[j + 1]][:, si], np.float64)
            if off is not None:
                x = x * sc[j, si] + off[j, si]
            out.append(float(np.abs(x).max()))
        mem.append(np.asarray(h["member"], np.int64))
    return np.asarray(out), np.concatenate(mem)


def t3(root):
    print("T3 SEQ train_exclude", flush=True)
    reg = load_registry()
    name = "seq2d_squarecloud"
    excl = registry_train_exclude(reg, reg.names("role:train"))
    check(list(excl) == [name], f"registry train_exclude only for {name} (got {list(excl)})")
    members = excl.get(name, [])
    check(len(members) == 19, f"registry lists 19 SEQ source members (got {len(members)})")
    ds = JointDataset(name, root=root)
    mx, mem = raw_stress_scan(ds, "train")
    raw_sel = np.flatnonzero(mx > 1000.0)
    print(f"    train items with raw max|s| > 1000: {len(raw_sel)} (members {mem[raw_sel].tolist()}); next-largest "
          f"{np.sort(mx[mx <= 1000])[-1]:.1f}; test max {raw_stress_scan(ds, 'test')[0].max():.1f}, val max "
          f"{raw_stress_scan(ds, 'val')[0].max():.1f}", flush=True)
    in_train = sorted(set(members) & set(mem.tolist()))
    not_in = sorted(set(members) - set(mem.tolist()))
    print(f"    listed members in the train shards: {len(in_train)}; not in the train split: {not_in}", flush=True)
    cfg = StreamConfig()
    s0 = DatasetSource(name, root, "train", "mesh2d", cfg, build_geometry=False)
    s1 = DatasetSource(name, root, "train", "mesh2d", cfg, build_geometry=False, exclude_members=members)
    ex = s1.excluded_items
    check(np.array_equal(np.sort(ex), raw_sel), f"excluded items == the {len(raw_sel)} train items with raw max|s| > 1000")
    check(sorted(s1.item_member[ex].tolist()) == in_train, "excluded items == the listed members present in train")
    keep0 = ~np.isin(s0.comp_item, ex)
    check(np.array_equal(s1.comp_item, s0.comp_item[keep0]) and np.array_equal(s1.comp_field, s0.comp_field[keep0]),
          "component table = old table minus exactly the excluded items' rows")
    check(s0.n_comp - s1.n_comp == int(s0.item_nvalid[ex].sum()) == s1.excluded_components,
          f"removed components = valid fields of the excluded items ({s0.n_comp} -> {s1.n_comp})")
    check(s1.n_items == s0.n_items and np.array_equal(s1.item_member, s0.item_member),
          "item indexing unchanged (shards not rewritten)")
    p0, p1 = s0.item_p, s1.item_p
    others = np.setdiff1d(np.arange(s0.n_items), ex)
    check(np.all(p1[ex] == 0) and np.allclose(p1[others], p0[others] / p0[others].sum(), rtol=1e-12, atol=0),
          "pool weight 0 for excluded items, others renormalised")
    rng = np.random.default_rng(0)
    draws = np.array([s1.draw_pool_item(rng) for _ in range(200000)])
    comps = [s1.draw_component(rng) for _ in range(200000)]
    citems = np.array([c[1] for c in comps])
    check(not np.isin(draws, ex).any() and not np.isin(citems, ex).any(),
          "200k pool draws and 200k component draws never return an excluded item")
    cnt = np.bincount(draws, minlength=s1.n_items)[others]
    exp = 200000 * p1[others]
    chi = float(((cnt - exp) ** 2 / exp).sum())
    dof = len(others) - 1
    check(abs(chi - dof) < 6 * np.sqrt(2 * dof), f"pool draws follow the renormalised weights (chi2 {chi:.0f}, dof {dof})")
    # build_sources: flag on / off, val / test untouched
    b_on = build_sources([name], reg, root, "train", cfg, exclude=excl, log=None, build_geometry=False)["mesh2d"][0]
    b_off = build_sources([name], reg, root, "train", cfg, exclude=None, log=None, build_geometry=False)["mesh2d"][0]
    check(b_on.n_comp == s1.n_comp and b_off.n_comp == s0.n_comp == 30000,
          f"build_sources: exclusion only with the flag ({b_off.n_comp} -> {b_on.n_comp})")
    for sp in ("val", "test"):
        v_on = build_sources([name], reg, root, sp, cfg, exclude=excl, log=None, build_geometry=False)["mesh2d"][0]
        v_off = DatasetSource(name, root, sp, "mesh2d", cfg, build_geometry=False)
        check(v_on.n_comp == v_off.n_comp and len(v_on.excluded_items) == 0 and v_on.n_items == ds.n_items(sp),
              f"{sp} split untouched ({v_on.n_items} items, {v_on.n_comp} components)")


def t4(root):
    print("T4 EWA all-zero train frames", flush=True)
    ds = JointDataset("ewa3d_seismic", root=root)
    V, S = [], []
    for s in ds.manifest["splits"]["train"]["shards"]:
        h = ds._file(s["path"])
        V.append(np.asarray(h["valid"], bool)); S.append(np.asarray(h["data_scale"], np.float64))
    V, S = np.concatenate(V), np.concatenate(S)
    n_zero = int((~V).all(1).sum())
    check(n_zero == 0 and V.all() and float(S.min()) > 0,
          f"EWA train: {len(V)} frames, {n_zero} all-zero (every (item, field) valid, min item std {S.min():.2e})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(default_root()))
    ap.add_argument("--legacy-module", default=None, help="pre-change transforms.py (backup) for T2")
    ap.add_argument("--tests", default="1,2,3,4")
    a = ap.parse_args()
    torch.set_num_threads(2)
    tests = set(a.tests.split(","))
    if "1" in tests:
        t1(a.root, SPECS)
    if "2" in tests:
        t2(a.root, a.legacy_module)
    if "3" in tests:
        t3(a.root)
    if "4" in tests:
        t4(a.root)
    print(f"RESULT: {N_PASS[0]} passed, {N_FAIL[0]} failed", flush=True)
    sys.exit(1 if N_FAIL[0] else 0)


if __name__ == "__main__":
    main()
