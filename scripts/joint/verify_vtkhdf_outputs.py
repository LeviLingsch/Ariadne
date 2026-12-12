"""Check finalized vtkhdf-family datasets under the production root: manifest vs the converter's unit plan
(members / item counts per split), per-field stats summary, and K random items per split read back through
JointDataset and compared with the raw source (f32 exact, f16 within 2^-11 of the item spread, points exact,
patch cache == build_cells on the stored points for one item per split).

  python scripts/joint/verify_vtkhdf_outputs.py --datasets cone2d,awa2d_csin [--k 3] [--out JSON]
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

P3 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(P3))
sys.path.insert(0, str(P3 / "scripts" / "joint"))

from ariadne.dataloader.pointcloud_patches import build_cells  # noqa: E402
from ariadne.joint.converters.vtkhdf import Converter  # noqa: E402
from ariadne.joint.format import JointDataset, default_root  # noqa: E402
from ariadne.joint.patch_cache import base_div_for  # noqa: E402
from ariadne.joint.registry import load_registry  # noqa: E402
from test_vtkhdf import source_item, unit_items  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", required=True)
    p.add_argument("--root", default=None)
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    reg = load_registry()
    root = Path(a.root) if a.root else default_root()
    rep = {}
    for name in a.datasets.split(","):
        e = copy.deepcopy(reg[name])
        conv = Converter(e, reg)
        units = conv.units()
        ds = JointDataset(name, root=root)
        m = ds.manifest
        r = dict(splits={}, warnings=m["warnings"], norm=m["norm"], norm_source=m["norm_source"],
                 total_GB=m["total_bytes"] / 1e9, shared_geom_GB=m["shared_geom_bytes"] / 1e9, stats={})
        ok = True
        for sp in ds.splits:
            want = [it for u in units if u["split"] == sp for it in unit_items(u)]
            mem_plan = sorted({x[1] for x in want})
            s = m["splits"][sp]
            r["splits"][sp] = dict(n_items=s["n_items"], n_items_plan=len(want), n_members=s["n_members"],
                                   n_members_plan=len(mem_plan), members_equal=s["members"] == mem_plan,
                                   GB=s["bytes"] / 1e9, encoding=s["encoding"], budget=m["budget_gb"].get(sp))
            ok &= s["members_equal"] if "members_equal" in s else r["splits"][sp]["members_equal"]
            ok &= s["n_items"] == len(want)
            rng = np.random.default_rng(0)
            idx = rng.choice(ds.n_items(sp), size=min(a.k, ds.n_items(sp)), replace=False)
            chk = dict(points_exact=True, values_ok=True, max_rel=0.0, cache_ok=True)
            for n_i, i in enumerate(idx):
                it = ds.item(sp, int(i))
                geo = ds.geometry(sp, int(i))
                pts, vals = source_item(conv, e, sp, it["member"], it["time"])
                src = np.stack([vals[f] for f in e["fields"]], 1).astype(np.float32)
                chk["points_exact"] &= bool(np.array_equal(geo.points, pts))
                if s["encoding"] == "f16_affine":
                    d = np.abs(it["values"].astype(np.float64) - src).max(0)
                    spread = np.abs(src - src.mean(0, keepdims=True)).max(0)
                    rel = float(np.max(d / np.where(spread > 0, spread, 1)))
                    chk["max_rel"] = max(chk["max_rel"], rel)
                    chk["values_ok"] &= rel <= 2.0 ** -11 * 1.01
                else:
                    chk["values_ok"] &= bool(np.array_equal(it["values"], src))
                if n_i == 0:
                    n = e["patch"]["n_max"][0]
                    lc = ds.cache(sp, int(i), n, 0)
                    c = build_cells(geo.points, n, base_div_for(e["patch"]["base_div"], n), int(e["patch"]["max_depth"]))
                    chk["cache_ok"] &= bool(np.array_equal(lc.perm, c.idx) and np.array_equal(lc.count, c.count))
                    lc.check(len(geo.points))
            r["splits"][sp]["readback"] = chk
            ok &= chk["points_exact"] and chk["values_ok"] and chk["cache_ok"]
        for f, st in m["stats"].items():
            r["stats"][f] = {k: st.get(k) for k in ("n", "n_items", "n_invalid_items", "mean", "std", "median", "iqr_std",
                                                     "mad_std", "min", "max")}
            r["stats"][f]["clipped_std"] = st.get("clipped", {}).get("std")
            r["stats"][f]["q001_q999"] = [st.get("quantiles", {}).get("0.001"), st.get("quantiles", {}).get("0.999")]
        r["ok"] = bool(ok)
        rep[name] = r
        print(json.dumps({name: r}, default=str), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1, default=str))
    print("SUMMARY")
    for n, r in rep.items():
        print(f"{n:18s} ok={r['ok']} total={r['total_GB']:.2f}GB " + " ".join(
            f"{sp}:{s['n_items']}/{s['n_items_plan']}it,{s['GB']:.2f}GB(b{s['budget']})" for sp, s in r["splits"].items())
              + f" warnings={r['warnings']}")


if __name__ == "__main__":
    main()
