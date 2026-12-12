"""Round-trip test of the vtu converter family (ariadne/joint/converters/vtu.py): waverider.

The first `--per-split` units of every split go through the REAL converter into a DatasetWriter (test root),
finalize, then JointDataset reads them back and we check, against an independent re-read of the source .vtu:
  - geometry points == float32(source nodes[sub_idx]) bit-identically, sub_idx = the seeded 262,144-node subset
  - f32 splits (val, test) bit-identical; f16 train within 2^-11 |x - mean_i| (+ float32 rounding)
  - member / time / tag / valid as written
  - the stored patch cache equals build_leaf_cache on the stored points (phase 0, every n_max)
  - the full-resolution archive: points / values == float32(source) and points[sub_idx] == the item's points
  - manifest statistics and norm present for every field
Timing of each unit is printed (-> minutes per array task).

  python scripts/joint/test_vtu.py [--root DIR] [--per-split 1] [--out report.json]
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

from ariadne.joint.converters.vtu import Converter, read_vtu, subsample_index  # noqa: E402
from ariadne.joint.format import JointDataset, finalize, write_json_atomic  # noqa: E402
from ariadne.joint.patch_cache import base_div_for, build_leaf_cache  # noqa: E402
from ariadne.joint.registry import load_registry  # noqa: E402
from ariadne.joint.run import make_writer  # noqa: E402


def run(reg, root, per_split):
    name = "waverider"
    e = copy.deepcopy(reg[name])
    conv = Converter(e, reg)
    units = conv.units()
    sel = []
    for sp in ("train", "val", "test"):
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
        _, a = read_vtu(Path(e["source"]) / u["file"], ["Points"] + e["fields"])
        pts = a["Points"]
        vals = np.stack([a[f] for f in e["fields"]], 1)
        fin = np.isfinite(pts).all(1) & np.isfinite(vals).all(1)
        idx = np.flatnonzero(fin)[subsample_index(int(fin.sum()), conv.n_points_sub, u["mach"], u["gid"])]
        src[(u["split"], u["member"])] = (pts, vals, idx, u)
        print(f"[test] {u['split']} {u['file']}: {times[-1]:.1f}s", flush=True)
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
            pts, vals, idx, u = src[(sp, it["member"])]
            geo = ds.geometry(sp, i)
            p32 = pts.astype(np.float32)
            if not np.array_equal(geo.points, p32[idx]):
                rep["errors"].append(f"{sp}[{i}] points differ")
            if len(idx) != int(e["subsample"]["points"]["n"]):
                rep["errors"].append(f"{sp}[{i}] {len(idx)} points, expected {e['subsample']['points']['n']}")
            if it["time"] != -1 or it["tag"] != f"mach{u['mach']}/waverider_{u['gid']}" or it["member"] != u["member"]:
                rep["errors"].append(f"{sp}[{i}] member/time/tag {it['member']} {it['time']} {it['tag']}")
            x64 = vals[idx]
            y = it["values"]
            if enc == "f32":
                if not np.array_equal(x64.astype(np.float32), y):
                    rep["errors"].append(f"{sp}[{i}] f32 values differ")
            else:
                tol = 2.0 ** -11 * np.abs(x64 - x64.mean(0)) + 2.0 ** -23 * np.abs(x64) + 1e-30
                bad = np.abs(y.astype(np.float64) - x64) > 1.01 * tol + 1e-7 * x64.std(0)
                if bad.any():
                    rep["errors"].append(f"{sp}[{i}] f16 values out of tolerance at {int(bad.sum())} entries")
                worst = max(worst, float((np.abs(y - x64) / (x64.std(0) + 1e-30)).max()))
            if not it["valid"].all():
                rep.setdefault("invalid", []).append(dict(split=sp, i=i, valid=it["valid"].tolist()))
            for n in n_max:
                lc = ds.cache(sp, i, n, 0)
                ref = build_leaf_cache(geo.points, n, base_div_for(e["patch"]["base_div"], n),
                                       e["patch"]["max_depth"], e["patch"]["knn"])
                for a in ("perm", "count", "center", "half", "depth", "edge_ptr", "edge_src"):
                    if not np.array_equal(np.asarray(getattr(lc, a)), np.asarray(getattr(ref, a))):
                        rep["errors"].append(f"{sp}[{i}] cache n{n} {a} differs")
                lc.check(len(geo.points))
            fp = d / "full" / f"mach{u['mach']}" / f"waverider_{u['gid']:03d}.h5"
            with h5py.File(fp, "r") as f:
                fpts, fval, fidx = f["points"][()], f["values"][()], f["sub_idx"][()]
                if not (np.array_equal(fpts, p32) and np.array_equal(fval, vals.astype(np.float32))
                        and np.array_equal(fidx, idx) and np.array_equal(fpts[fidx], geo.points)):
                    rep["errors"].append(f"{sp}[{i}] full archive differs")
                if int(f.attrs["member"]) != u["member"] or f.attrs["split"] != sp:
                    rep["errors"].append(f"{sp}[{i}] full archive attrs")
        rep["splits"][sp] = dict(n_items=ds.n_items(sp), encoding=enc, worst_abs_err_over_std=worst,
                                 bytes=man["splits"][sp]["bytes"],
                                 bytes_per_item=man["splits"][sp]["bytes"] / max(ds.n_items(sp), 1))
    for f in e["fields"]:
        if f not in man["stats"] or f not in man["norm"]:
            rep["errors"].append(f"stats / norm missing for {f}")
    if man["shared_geoms"]:
        rep["errors"].append("per-case geometry dataset wrote shared geometries")
    rep["norm"] = man["norm"]
    rep["norm_source"] = man["norm_source"]
    rep["full_archive"] = conv.notes["full_archive"]
    rep["notes_verify"] = conv.notes["verify"]
    rep["notes_cases"] = conv.notes["cases"]
    rep["ok"] = not rep["errors"]
    return rep


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=str(Path(os.environ.get("SCRATCH", "/tmp")) / "ariadne" / "joint_test" / "vtu"))
    p.add_argument("--per-split", type=int, default=1)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    reg = load_registry()
    rep = run(reg, a.root, a.per_split)
    print(json.dumps(rep, indent=1, default=str))
    if a.out:
        write_json_atomic(a.out, rep)
    sys.exit(0 if rep["ok"] else 1)


if __name__ == "__main__":
    main()
