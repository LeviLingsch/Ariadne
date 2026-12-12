"""Round-trip test of the h5_schema converter family (ariadne/joint/converters/h5_schema.py):
nasa_crm, naca2412, drivaernet, superwing, shift_pump, team7_cc, team13_cc.

Per dataset: the first `--per-split` units of every split go through the REAL converter into a DatasetWriter
(test root), finalize, then JointDataset reads them back and we check
  - points bit-identical to the source file, f32 splits bit-identical, f16 train within 2^-11 |x - mean_i|
    (+ float32 rounding), member / time / tag / valid as written
  - the stored patch cache equals build_leaf_cache on the stored points (phase 0, every n_max)
  - fixed geometries are shared (one geom/ file) and every item references it
Timing of each unit is printed (-> hours per array task).

  python scripts/joint/test_h5_schema.py [--datasets a,b] [--root DIR] [--per-split 2] [--phases 2]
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

from ariadne.joint.converters.h5_schema import Converter  # noqa: E402
from ariadne.joint.format import JointDataset, finalize  # noqa: E402
from ariadne.joint.patch_cache import base_div_for, build_leaf_cache  # noqa: E402
from ariadne.joint.registry import load_registry  # noqa: E402
from ariadne.joint.run import make_writer  # noqa: E402

FAMILY = ["nasa_crm", "naca2412", "drivaernet", "superwing", "shift_pump", "team7_cc", "team13_cc"]


def run(name, reg, root, per_split, phases):
    e = copy.deepcopy(reg[name])
    e["patch"]["n_phases_shared"] = int(phases)          # the test only: fewer tiling phases for the shared geometry
    conv = Converter(e, reg)
    units = conv.units()
    sel = []
    for sp in ("train", "val", "test", "calib"):
        sel += [u for u in units if u["split"] == sp][:per_split]
    d = Path(root) / name
    if d.exists():
        shutil.rmtree(d)
    w = make_writer(e, 0, 1, root=root, source=conv.fingerprint())
    times, src = [], {}
    for u in sel:
        t0 = time.time()
        conv.process(u, w)
        times.append(time.time() - t0)
        pts, vals, _, _ = conv.read(u)
        src[(u["split"], u["member"])] = (pts, vals, u)
    w.close(extra=dict(notes=conv.notes))
    man = finalize(name, root=root, entry=e)
    ds = JointDataset(name, root=root)
    rep = dict(n_units=len(sel), unit_seconds=[round(t, 2) for t in times], splits={}, errors=[])
    n_max = [int(n) for n in e["patch"]["n_max"]]
    for sp in ds.splits:
        enc = man["splits"][sp]["encoding"]
        worst = 0.0
        for i in range(ds.n_items(sp)):
            it = ds.item(sp, i)
            pts, vals, u = src[(sp, it["member"])]
            geo = ds.geometry(sp, i)
            if not np.array_equal(geo.points, pts):
                rep["errors"].append(f"{sp}[{i}] points differ")
            if it["time"] != -1 or it["tag"] != Path(u["file"]).stem[:64]:
                rep["errors"].append(f"{sp}[{i}] time/tag {it['time']} {it['tag']}")
            x = np.stack([vals[f] for f in e["fields"]], 1)
            y = it["values"]
            if enc == "f32":
                if not np.array_equal(x, y):
                    rep["errors"].append(f"{sp}[{i}] f32 values differ")
            else:
                x64 = x.astype(np.float64)
                tol = 2.0 ** -11 * np.abs(x64 - x64.mean(0)) + 2.0 ** -23 * np.abs(x64) + 1e-30
                bad = np.abs(y.astype(np.float64) - x64) > 1.01 * tol + 1e-7 * x64.std(0)
                if bad.any():
                    rep["errors"].append(f"{sp}[{i}] f16 values out of tolerance at {int(bad.sum())} entries")
                worst = max(worst, float((np.abs(y - x64) / (x64.std(0) + 1e-30)).max()))
            if not it["valid"].all():
                rep.setdefault("invalid", []).append(dict(split=sp, i=i, valid=it["valid"].tolist()))
            for n in n_max:
                lc = ds.cache(sp, i, n, 0)
                ref = build_leaf_cache(pts, n, base_div_for(e["patch"]["base_div"], n), e["patch"]["max_depth"],
                                       e["patch"]["knn"])
                for a in ("perm", "count", "center", "half", "depth", "edge_ptr", "edge_src"):
                    if not np.array_equal(np.asarray(getattr(lc, a)), np.asarray(getattr(ref, a))):
                        rep["errors"].append(f"{sp}[{i}] cache n{n} {a} differs")
        rep["splits"][sp] = dict(n_items=ds.n_items(sp), encoding=enc, worst_abs_err_over_std=worst,
                                 bytes=man["splits"][sp]["bytes"])
    rep["shared_geoms"] = man["shared_geoms"]
    if e["geometry"] == "fixed" and len(man["shared_geoms"]) != 1:
        rep["errors"].append(f"fixed geometry but {len(man['shared_geoms'])} shared geometries")
    if (e.get("special") or {}).get("share_geometry") == "content":
        from ariadne.joint.converters.h5_schema import points_md5
        n_distinct = len({points_md5(v[0]) for v in src.values()})
        if len(man["shared_geoms"]) != n_distinct:
            rep["errors"].append(f"{n_distinct} distinct point sets but {len(man['shared_geoms'])} shared geometries")
    elif e["geometry"] != "fixed" and man["shared_geoms"]:
        rep["errors"].append("per-item geometry dataset wrote shared geometries")
    rep["bytes_per_item"] = {sp: s["bytes"] / max(s["n_items"], 1) for sp, s in man["splits"].items()}
    rep["shared_geom_bytes"] = man["shared_geom_bytes"]
    rep["notes_verify"] = conv.notes["verify"]
    rep["ok"] = not rep["errors"]
    return rep


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", default=",".join(FAMILY))
    p.add_argument("--root", default=str(Path(os.environ.get("SCRATCH", "/tmp")) / "ariadne" / "joint_test" /
                                         "h5_schema"))
    p.add_argument("--per-split", type=int, default=2)
    p.add_argument("--phases", type=int, default=2)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    reg = load_registry()
    out, ok = {}, True
    for n in a.datasets.split(","):
        t0 = time.time()
        try:
            r = run(n, reg, a.root, a.per_split, a.phases)
        except Exception as ex:                                  # noqa: BLE001
            import traceback
            traceback.print_exc()
            r = dict(ok=False, errors=[repr(ex)])
        r["seconds"] = round(time.time() - t0, 1)
        out[n] = r
        ok &= r["ok"]
        print(f"[test_h5_schema] {n}: ok={r['ok']} {json.dumps({k: v for k, v in r.items() if k in ('splits', 'unit_seconds', 'errors')}, default=str)[:1500]}",
              flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    print("ALL OK" if ok else "FAILURES")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
