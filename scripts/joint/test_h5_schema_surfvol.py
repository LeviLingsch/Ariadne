"""Tests of the 16 Oct 2026 h5_schema additions (public surface / volume sets of registry_new_surfvol.yaml).

  A  unchanged: for every pre-existing h5_schema dataset, units() and read() of the first unit of every split are
     identical between the h5_schema.py from before the additions (--old, a backup copy) and the live module
  B  subsampling: for --per-split units per split of every new dataset, Converter.read() equals an independent reading
     of the raw file (prefix: first rows minus zero-filled rows; random: default_rng([seed, crc32(stem)]) over the
     pool); prefix files: the first-n subset has the same coordinate quantiles as a block from the file's middle
  C  splits: superwing_vol's design split == the superwing surface entry's; surf / vol pairs share their members;
     HiLiftAeroML geometry-disjoint; Emmi-Wing official sets minus erroneous; DrivAerML official test
  D  round trip of --per-split units per split through DatasetWriter / finalize / JointDataset (test_h5_schema.run)

  JOINT_REGISTRY=.../registry_new_surfvol.yaml python scripts/joint/test_h5_schema_surfvol.py \
      --old $SCRATCH/ariadne/backups/surfvol_20261016/h5_schema.py [--parts A,B,C,D] [--out report.json]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
import traceback
import zlib
from pathlib import Path

import h5py
import numpy as np

P3 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(P3))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ariadne.joint.converters.h5_schema as new  # noqa: E402
from ariadne.joint.registry import load_registry, resolve_split  # noqa: E402

OLD_FAMILY = ["nasa_crm", "naca2412", "drivaernet", "superwing", "shift_pump", "team7_cc", "team13_cc"]
NEW = ["emmi_wing_surf", "emmi_wing_vol", "hiliftaeroml_surf", "hiliftaeroml_vol", "superwing_vol", "drivaerml_surf",
       "drivaerml_vol"]
PAIRS = [("emmi_wing_surf", "emmi_wing_vol"), ("hiliftaeroml_surf", "hiliftaeroml_vol"),
         ("drivaerml_surf", "drivaerml_vol")]


def load_old(path):
    spec = importlib.util.spec_from_file_location("h5_schema_old", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.INDEX_DIR = new.INDEX_DIR              # the backup lives outside the code tree: same index files
    return mod


def first_per_split(units):
    out, seen = [], set()
    for u in units:
        if u["split"] not in seen:
            seen.add(u["split"])
            out.append(u)
    return out


def part_a(reg, old_path):
    old = load_old(old_path)
    rep = {}
    for n in OLD_FAMILY:
        e = reg[n]
        co, cn = old.Converter(e, reg), new.Converter(e, reg)
        uo, un = co.units(), cn.units()
        r = dict(units_equal=uo == un, n_units=len(un), reads={})
        for u in first_per_split(un):
            po, vo, _, ao = co.read(u)
            pn, vn, _, an = cn.read(u)
            r["reads"][u["file"]] = bool(np.array_equal(po, pn) and vo.keys() == vn.keys()
                                         and all(np.array_equal(vo[f], vn[f]) for f in vo) and ao.keys() == an.keys())
        r["ok"] = r["units_equal"] and all(r["reads"].values()) and cn.pt_spec is None
        rep[n] = r
        print(f"[A] {n}: {r}", flush=True)
    return rep


def independent(e, unit):
    """Raw re-reading of one subsampled item, written independently of read_item_sub."""
    path = Path(e["source"]) / unit["file"]
    sp = e["subsample"].get("points") or dict(n=1 << 62, mode="all")      # no subsampling: every row
    pp, fm = e["point_paths"], e["field_map"]
    dz = (e.get("special") or {}).get("drop_zero_rows") or []
    with h5py.File(path, "r") as h:
        N = h[pp[0]].shape[0]
        n = min(int(sp["n"]), N)
        m = min(N, n + 100_000) if sp["mode"] == "prefix" else N
        if sp["mode"] == "prefix" and h.attrs.get("point_order") != "shuffled":
            raise AssertionError(f"{path}: not shuffled")
        P = np.stack([h[p][:m] for p in pp], 1).astype(np.float32)
        V = {f: h[fm[f]][:m].astype(np.float32) for f in e["fields"]}
    ok = np.isfinite(P).all(1)
    for v in V.values():
        ok &= np.isfinite(v)
    if dz:
        ok &= ~np.all(np.stack([V[f] == 0 for f in dz]), 0)
    if sp["mode"] == "all":
        idx = np.arange(N)                       # read_item keeps every row (non-finite items are skipped)
    elif sp["mode"] == "prefix":
        idx = np.flatnonzero(ok)[:n]
    else:
        pool = np.flatnonzero(ok)
        rng = np.random.default_rng([int(sp.get("seed", 0)), zlib.crc32(Path(unit["file"]).stem.encode())])
        idx = np.sort(rng.choice(pool, n, replace=False)) if len(pool) > n else pool
    return P[idx], {f: v[idx] for f, v in V.items()}, int(N), int((~ok).sum())


def prefix_uniformity(e, unit, n):
    """Coordinate quantiles of the first n rows vs n rows from the middle of the file (both uniform if shuffled)."""
    path = Path(e["source"]) / unit["file"]
    q = [0.01, 0.1, 0.5, 0.9, 0.99]
    with h5py.File(path, "r") as h:
        N = h[e["point_paths"][0]].shape[0]
        a = np.stack([h[p][:n] for p in e["point_paths"]], 1).astype(np.float64)
        s = N // 2
        b = np.stack([h[p][s:s + n] for p in e["point_paths"]], 1).astype(np.float64)
    qa, qb = np.quantile(a, q, axis=0), np.quantile(b, q, axis=0)
    ext = a.max(0) - a.min(0)
    return float(np.max(np.abs(qa - qb) / ext[None]))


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
                info = extra.get("_subsample") or dict(n_read=N, zero_rows=0, nonfinite_rows=nbad, n_pool=N)
                rec = dict(file=u["file"], split=sp, equal=eq, n=int(len(pts)), n_source=N, read_s=round(t1 - t0, 2),
                           excluded_rows_in_read=nbad, info=info)
                if (e["subsample"].get("points") or {}).get("mode") == "prefix":
                    rec["prefix_vs_middle_max_quantile_diff_over_extent"] = prefix_uniformity(e, u, len(pts))
                r["items"].append(rec)
                print(f"[B] {n} {sp} {u['file']}: equal={eq} n={len(pts)} of {N} read {t1 - t0:.1f}s "
                      f"{ {k: info[k] for k in ('n_read', 'zero_rows', 'nonfinite_rows')} } "
                      f"{rec.get('prefix_vs_middle_max_quantile_diff_over_extent', '')}", flush=True)
        nsub = int((e["subsample"].get("points") or {}).get("n", 1 << 62))
        r["ok"] = all(x["equal"] and x["n"] == min(nsub, x["info"]["n_pool"])
                      for x in r["items"]) and all(x.get("prefix_vs_middle_max_quantile_diff_over_extent", 0) < 0.01
                                                   for x in r["items"])
        rep[n] = r
    return rep


def part_c(reg):
    rep = {}
    units = {n: new.Converter(reg[n], reg).units() for n in NEW + ["superwing"]}
    mem = {n: {sp: sorted(u["member"] for u in us if u["split"] == sp) for sp in ("train", "val", "test", "calib")}
           for n, us in units.items()}
    for a, b in PAIRS:
        rep[f"{a}=={b}"] = mem[a] == mem[b]
    # superwing: the design split BEFORE member subsampling must be identical; designs per split disjoint
    idx = new.superwing_index(reg["superwing"]["source"])
    files = sorted(idx)
    ids = np.array([int(idx[f][0]) for f in files])
    o = np.argsort(ids)
    ids, design = ids[o], np.array([int(idx[f][1]) for f in files])[o]
    s_surf = resolve_split(reg["superwing"], ids=ids, keys=design)
    s_vol = resolve_split(reg["superwing_vol"], ids=ids, keys=design)
    rep["superwing_vol_split_equals_surface"] = all(np.array_equal(s_surf[s], s_vol[s]) for s in s_surf)
    d_of = dict(zip(ids.tolist(), design.tolist()))
    dsets = {s: {d_of[m] for m in v} for s, v in s_vol.items()}
    rep["superwing_designs_disjoint"] = not (dsets["train"] & dsets["test"] or dsets["train"] & dsets["val"]
                                             or dsets["val"] & dsets["test"])
    surf_test_designs = {d_of[m] for m in mem["superwing"]["test"]}
    rep["superwing_vol_test_designs_in_surface_test_split"] = {d_of[m] for m in mem["superwing_vol"]["test"]} <= dsets["test"]
    rep["superwing_vol_train_designs_not_in_surface_test_items"] = not ({d_of[m] for m in mem["superwing_vol"]["train"]}
                                                                        & surf_test_designs)
    # HiLiftAeroML: geometry-disjoint
    g = {s: {m // 1000 for m in v} for s, v in mem["hiliftaeroml_vol"].items() if v}
    rep["hilift_geometry_disjoint"] = not (g["train"] & g["test"] or g["train"] & g["val"] or g["val"] & g["test"])
    man = json.loads((new.INDEX_DIR / "hiliftaeroml" / "manifest.json").read_text())["manifest"]
    tg = {int(x.split("_")[1][3:]) for x in man["geometry_test"]}
    rep["hilift_test_geometries_official"] = g["test"] <= tg
    # Emmi-Wing
    sets = json.loads((new.INDEX_DIR / "emmi_wing" / "official_split.json").read_text())["sets"]
    err = set(json.loads((new.INDEX_DIR / "emmi_wing" / "erroneous_cases.json").read_text())["ids"])
    rep["emmi_official"] = all(set(mem["emmi_wing_vol"][s]) <= set(sets[s]) for s in ("train", "val", "test"))
    rep["emmi_no_erroneous"] = not (set().union(*map(set, mem["emmi_wing_vol"].values())) & err)
    rep["emmi_no_ood"] = not (set().union(*map(set, mem["emmi_wing_vol"].values()))
                              & (set(sets["test_extrapol"]) | set(sets["test_interpol"])))
    # DrivAerML
    dm = json.loads((new.INDEX_DIR / "drivaerml" / "manifest.json").read_text())["manifest"]
    rep["drivaerml_test_official"] = mem["drivaerml_vol"]["test"] == sorted(int(x.split("_")[1]) for x in dm["full_test"])
    rep["drivaerml_calib_in_full_train"] = set(mem["drivaerml_vol"]["calib"]) <= {int(x.split("_")[1])
                                                                                  for x in dm["full_train"]}
    rep["sizes"] = {n: {s: len(v) for s, v in m.items() if v} for n, m in mem.items()}
    rep["ok"] = all(v for k, v in rep.items() if k != "sizes")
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
    p.add_argument("--old", required=True, help="h5_schema.py from before the 16 Oct additions")
    p.add_argument("--parts", default="A,B,C,D")
    p.add_argument("--per-split", type=int, default=2)
    p.add_argument("--root", default=str(Path(os.environ.get("SCRATCH", "/tmp")) / "ariadne" / "joint_test" /
                                         "h5_schema_surfvol"))
    p.add_argument("--out", default=None)
    a = p.parse_args()
    reg = load_registry()
    if not all(n in reg for n in NEW):
        raise SystemExit(f"registry {reg.path} lacks the new datasets: set JOINT_REGISTRY to registry_new_surfvol.yaml")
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
