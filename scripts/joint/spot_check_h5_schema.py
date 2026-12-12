"""Spot-check FINISHED h5_schema datasets against their source files: for K random items per split, read through
JointDataset (production root), re-read the source file named by the item's tag, and compare points (bit-exact),
values (f32 exact / f16 within 2^-11 of the item spread), member ids, and the stored patch caches (phase 0, every
n_max: LeafCache.check). Also summarises manifest stats, notes (non-finite skips, duplicates, geometries) and bytes.

  python scripts/joint/spot_check_h5_schema.py --datasets nasa_crm,naca2412 [--k 3] [--out JSON]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

P3 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(P3))

from ariadne.joint.converters.h5_schema import Converter  # noqa: E402
from ariadne.joint.format import JointDataset, default_root, load_parts  # noqa: E402
from ariadne.joint.registry import load_registry  # noqa: E402


def check(name, reg, root, k, seed=0):
    e = reg[name]
    conv = Converter(e, reg)
    ds = JointDataset(name, root=root)
    man = ds.manifest
    rng = np.random.default_rng(seed)
    rep = dict(errors=[], splits={}, warnings=man["warnings"])
    by_stem = {}
    for u in conv.units():
        by_stem[Path(u["file"]).stem[:64]] = u
    for sp in ds.splits:
        n = ds.n_items(sp)
        exp = sum(1 for u in by_stem.values() if u["split"] == sp)
        mem, _ = ds.meta(sp)
        rep["splits"][sp] = dict(n_items=n, expected_units=exp, n_members=int(len(np.unique(mem))),
                                 GB=round(man["splits"][sp]["bytes"] / 1e9, 3))
        if n != exp:
            rep["errors"].append(f"{sp}: {n} items != {exp} units (skipped non-finite items?)")
        for i in sorted(rng.choice(n, size=min(k, n), replace=False).tolist()):
            it = ds.item(sp, i)
            u = by_stem[it["tag"]]
            if u["split"] != sp or u["member"] != it["member"]:
                rep["errors"].append(f"{sp}[{i}] {it['tag']}: split/member mismatch")
            pts, vals, _, _ = conv.read(u)
            geo = ds.geometry(sp, i)
            if not np.array_equal(geo.points, pts):
                rep["errors"].append(f"{sp}[{i}] points differ")
            x = np.stack([vals[f] for f in e["fields"]], 1).astype(np.float64)
            y = it["values"].astype(np.float64)
            if man["splits"][sp]["encoding"] == "f32":
                ok = np.array_equal(x, y)
            else:
                tol = 2.0 ** -11 * np.abs(x - x.mean(0)) + 2.0 ** -23 * np.abs(x) + 1e-7 * x.std(0) + 1e-30
                ok = bool((np.abs(y - x) <= 1.01 * tol).all())
            if not ok:
                rep["errors"].append(f"{sp}[{i}] values differ")
            for nm in man["patch"]["n_max"]:
                lc = ds.cache(sp, i, nm, 0)
                lc.check(len(pts))
    parts = load_parts(Path(root) / name)
    notes = [p.get("notes", {}) for p in parts]
    rep["notes"] = dict(
        n_items_written=sum(x.get("n_items_written", 0) for x in notes),
        n_nonfinite_items=sum(x.get("n_nonfinite_items", 0) for x in notes),
        nonfinite=[r for x in notes for r in x.get("nonfinite", [])][:20],
        n_items_with_duplicates=sum(x.get("n_items_with_duplicates", 0) for x in notes),
        n_geometries=sum(x.get("n_geometries", 0) for x in notes),
        n_points_range=[min(x["n_points_range"][0] for x in notes if x.get("n_points_range", [None])[0] is not None),
                        max(x["n_points_range"][1] for x in notes if x.get("n_points_range", [None])[0] is not None)],
        check_zero=[x["verify"].get("check_zero") for x in notes if x.get("verify", {}).get("check_zero")],
    )
    sh = {}
    for x in notes:
        for key, r in (x.get("verify", {}).get("shared_geometries") or {}).items():
            s = sh.setdefault(key, dict(n_items=0, mod=set(), n_points=r["n_points"]))
            s["n_items"] += r["n_items"]
            s["mod"].update(r["member_mod100"])
    if sh:
        rep["notes"]["shared_geometries"] = dict(
            n=len(sh), items_per_geom=[min(s["n_items"] for s in sh.values()), max(s["n_items"] for s in sh.values())],
            residues_per_geom=sorted({len(s["mod"]) for s in sh.values()}),
            n_points=[min(s["n_points"] for s in sh.values()), max(s["n_points"] for s in sh.values())])
    rep["stats"] = {f: {a: s.get(a) for a in ("n", "mean", "std", "median", "iqr_std", "mad_std", "min", "max")}
                    | {"q001": s.get("quantiles", {}).get("0.001"), "q999": s.get("quantiles", {}).get("0.999"),
                       "clipped_std": (s.get("clipped") or {}).get("std")}
                    for f, s in man["stats"].items()}
    rep["norm"] = man["norm"]
    rep["norm_source"] = man["norm_source"]
    rep["total_GB"] = round(man["total_bytes"] / 1e9, 3)
    rep["shared_geom_GB"] = round(man["shared_geom_bytes"] / 1e9, 3)
    rep["ok"] = not rep["errors"]
    return rep


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", required=True)
    p.add_argument("--root", default=str(default_root()))
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    reg = load_registry()
    out = {}
    for n in a.datasets.replace(":", ",").split(","):
        try:
            out[n] = check(n, reg, a.root, a.k)
        except Exception as ex:                                  # noqa: BLE001
            import traceback
            traceback.print_exc()
            out[n] = dict(ok=False, errors=[repr(ex)])
        print(f"[spot] {n}: ok={out[n]['ok']} {json.dumps({k: out[n].get(k) for k in ('splits', 'errors', 'notes', 'total_GB', 'shared_geom_GB')}, default=str)[:2000]}",
              flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    return 0 if all(r["ok"] for r in out.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
