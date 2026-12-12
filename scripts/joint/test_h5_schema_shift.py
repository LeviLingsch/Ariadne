"""Tests of the 16 Oct 2026 h5_schema additions for the Luminary SHIFT sets (registry_new_shift.yaml).

  A  unchanged: for every pre-existing h5_schema dataset (the registry copy's, plus naca2412 / team7_cc / team13_cc
     from registry_legacy.yaml), units() and read() of the first unit of every split are identical between the
     h5_schema.py from before the additions (--old, a backup copy) and the live module
  B  subsampling: for --per-split units per split of every new dataset, Converter.read() equals an independent reading
     of the raw file (test_h5_schema_surfvol.independent: default_rng([seed, crc32(stem)]) over the finite rows)
  C  splits: shift_suv_surf / shift_suv_vol share their members; SUV runs (designs) disjoint across splits, every
     member's variant code matches its directory; battery geometries disjoint across splits; sizes per split / variant
  D  round trip of --per-split units per split through DatasetWriter / finalize / JointDataset (test_h5_schema.run)

  JOINT_REGISTRY=.../registry_new_shift.yaml python scripts/joint/test_h5_schema_shift.py \
      --old $SCRATCH/ariadne/backups/shift_new_20261016/h5_schema.py [--parts A,B,C,D] [--out report.json]
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

P3 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(P3))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ariadne.joint.converters.h5_schema as new  # noqa: E402
from ariadne.joint.registry import load_registry, resolve_split  # noqa: E402
from test_h5_schema_surfvol import first_per_split, independent, load_old  # noqa: E402

NEW = ["shift_suv_surf", "shift_suv_vol", "shift_battery_vol"]
LEGACY_ONLY = ["naca2412", "team7_cc", "team13_cc"]


def var_code(f, var):
    return {d: c for c, d in var.items()}[f.split("/")[0]]


def part_a(reg, old_path):
    old = load_old(old_path)
    legacy = load_registry(P3 / "ariadne" / "joint" / "registry_legacy.yaml")
    names = [(n, reg) for n in reg if reg[n]["reader"] == "h5_schema" and n not in NEW]
    names += [(n, legacy) for n in LEGACY_ONLY if n in legacy]
    rep = {}
    for n, r_ in names:
        e = r_[n]
        co, cn = old.Converter(e, r_), new.Converter(e, r_)
        uo, un = co.units(), cn.units()
        r = dict(units_equal=uo == un, n_units=len(un), notes_equal=co.notes == cn.notes, reads={})
        for u in first_per_split(un):
            po, vo, xo, ao = co.read(u)
            pn, vn, xn, an = cn.read(u)
            r["reads"][u["file"]] = bool(np.array_equal(po, pn) and vo.keys() == vn.keys()
                                         and all(np.array_equal(vo[f], vn[f]) for f in vo) and ao.keys() == an.keys()
                                         and json.dumps(xo, default=str) == json.dumps(xn, default=str))
        r["ok"] = r["units_equal"] and r["notes_equal"] and all(r["reads"].values())
        rep[n] = r
        print(f"[A] {n}: {r}", flush=True)
    return rep


def part_b(reg, per_split):
    rep = {}
    for n in NEW:
        e = reg[n]
        conv = new.Converter(e, reg)
        units = conv.units()
        r = dict(items=[])
        for sp in ("train", "val", "test", "calib"):
            for u in [x for x in units if x["split"] == sp][:per_split]:
                t0 = time.time()
                pts, vals, extra, _ = conv.read(u)
                t1 = time.time()
                P, V, N, nbad = independent(e, u)
                eq = bool(np.array_equal(pts, P) and all(np.array_equal(vals[f], V[f]) for f in e["fields"]))
                info = extra["_subsample"]
                rec = dict(file=u["file"], split=sp, equal=eq, n=int(len(pts)), n_source=N, read_s=round(t1 - t0, 2),
                           excluded_rows_in_read=nbad, info=info)
                r["items"].append(rec)
                print(f"[B] {n} {sp} {u['file']}: equal={eq} n={len(pts)} of {N} read {t1 - t0:.1f}s "
                      f"{ {k: info[k] for k in ('n_read', 'zero_rows', 'nonfinite_rows')} }", flush=True)
        nsub = int(e["subsample"]["points"]["n"])
        r["ok"] = all(x["equal"] and x["n"] == min(nsub, x["info"]["n_pool"]) for x in r["items"])
        rep[n] = r
    return rep


def part_c(reg):
    rep = {}
    convs = {n: new.Converter(reg[n], reg) for n in NEW}
    units = {n: c.units() for n, c in convs.items()}
    mem = {n: {sp: sorted(u["member"] for u in us if u["split"] == sp) for sp in ("train", "val", "test")}
           for n, us in units.items()}
    rep["suv_surf_members==vol_members"] = mem["shift_suv_surf"] == mem["shift_suv_vol"]
    rep["suv_surf_files==vol_files"] = ([u["file"] for u in units["shift_suv_surf"]]
                                        == [u["file"] for u in units["shift_suv_vol"]])
    S = new.VARIANT_STRIDE
    var = {int(k): v for k, v in reg["shift_suv_surf"]["variants"].items()}
    rep["suv_variant_code_matches_directory"] = all(var[u["member"] // S] == u["file"].split("/")[0]
                                                    and int(u["file"][-8:-3]) == u["member"] % S
                                                    for u in units["shift_suv_surf"])
    # the split BEFORE member subsampling: every design (geometry group of the index) in exactly one split
    rec = json.loads(gzip.open(new.INDEX_DIR / "shift_suv" / "design_groups.json.gz", "rt").read())
    files = sorted(rec["groups"], key=lambda f: var_code(f, var) * S + int(f[-8:-3]))
    ids = np.array([var_code(f, var) * S + int(f[-8:-3]) for f in files], np.int64)
    keys = np.array([rec["groups"][f] for f in files], np.int64)
    full = resolve_split(reg["shift_suv_surf"], ids=ids, keys=keys)
    g_of = dict(zip(ids.tolist(), keys.tolist()))
    gs = {s: {g_of[int(m)] for m in v} for s, v in full.items()}
    rep["suv_designs_disjoint_before_subsampling"] = not (gs["train"] & gs["test"] or gs["train"] & gs["val"]
                                                         or gs["val"] & gs["test"])
    rep["suv_subsampled_members_in_full_split"] = all(set(mem["shift_suv_surf"][s]) <= set(full[s].tolist())
                                                      for s in full)
    rep["suv_designs_per_split_before_subsampling"] = {s: len(v) for s, v in gs.items()}
    rep["suv_items_per_split_variant_before_subsampling"] = {s: {var[c]: int((v // S == c).sum()) for c in var}
                                                             for s, v in full.items()}
    rep["suv_items_per_split_variant"] = {s: {var[c]: sum(m // S == c for m in v) for c in var}
                                          for s, v in mem["shift_suv_surf"].items()}
    rep["suv_designs_per_split"] = {s: len({g_of[m] for m in v}) for s, v in mem["shift_suv_surf"].items()}
    bat = convs["shift_battery_vol"]
    idx = new.shift_battery_index(reg["shift_battery_vol"]["source"])
    geo = {u["member"]: tuple(idx[u["file"]]["attrs"][k] for k in new.BATTERY_GEOMETRY)
           for u in units["shift_battery_vol"]}
    g = {s: {geo[m] for m in v} for s, v in mem["shift_battery_vol"].items()}
    rep["battery_geometries_disjoint"] = not (g["train"] & g["test"] or g["train"] & g["val"] or g["val"] & g["test"])
    rep["battery_member_is_case_id"] = all(f"shift_battery_{u['member']:08x}" == idx[u["file"]]["attrs"]["case_id"]
                                           for u in units["shift_battery_vol"])
    rep["battery_split_notes"] = bat.notes["verify"]["split"]
    rep["sizes"] = {n: {s: len(v) for s, v in m.items() if v} for n, m in mem.items()}
    rep["ok"] = all(v for k, v in rep.items() if not k.startswith(("sizes", "suv_items", "suv_designs_per",
                                                                    "battery_split_notes")))
    print(f"[C] {json.dumps(rep)}", flush=True)
    return rep


def part_d(reg, root, per_split):
    import test_h5_schema as t
    rep = {}
    for n in NEW:
        t0 = time.time()
        try:
            r = t.run(n, reg, root, per_split, 1)
        except Exception as ex:                                          # noqa: BLE001
            traceback.print_exc()
            r = dict(ok=False, errors=[repr(ex)])
        r["seconds"] = round(time.time() - t0, 1)
        rep[n] = {k: v for k, v in r.items() if k != "notes_verify"}
        print(f"[D] {n}: ok={r['ok']} {json.dumps({k: v for k, v in r.items() if k in ('splits', 'unit_seconds', 'errors', 'bytes_per_item')}, default=str)[:1200]}",
              flush=True)
    return rep


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--old", required=True, help="h5_schema.py from before the 16 Oct SHIFT additions")
    p.add_argument("--parts", default="A,B,C,D")
    p.add_argument("--per-split", type=int, default=2)
    p.add_argument("--root", default=str(Path(os.environ.get("SCRATCH", "/tmp")) / "ariadne" / "joint_test" /
                                         "h5_schema_shift"))
    p.add_argument("--out", default=None)
    a = p.parse_args()
    reg = load_registry()
    if not all(n in reg for n in NEW):
        raise SystemExit(f"registry {reg.path} lacks the new datasets: set JOINT_REGISTRY to registry_new_shift.yaml")
    out = {}
    parts = a.parts.split(",")
    if "A" in parts:
        out["A_unchanged"] = part_a(reg, a.old)
    if "C" in parts:
        out["C_splits"] = part_c(reg)
    if "B" in parts:
        out["B_subsample"] = part_b(reg, a.per_split)
    if "D" in parts:
        out["D_roundtrip"] = part_d(reg, a.root, max(1, a.per_split // 2))
    ok = (all(r["ok"] for r in out.get("A_unchanged", {}).values()) and out.get("C_splits", {}).get("ok", True)
          and all(r["ok"] for r in out.get("B_subsample", {}).values())
          and all(r["ok"] for r in out.get("D_roundtrip", {}).values()))
    out["ok"] = ok
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    print("ALL OK" if ok else "FAILURES", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
