"""Post-production check of the grid_nc datasets in the joint cache (read-only).

For each finalized dataset: members / times / item counts per split equal the converter's plan exactly, no
budget warnings, part notes (non-finite, dropped frames, wrap ratio) aggregated, k random items per split read
back through JointDataset and compared with the raw source (f32 splits bit-exact, f16 train within 2^-11 of
the item spread, static fields likewise), and a statistics summary (norm used vs std / clipped / IQR std).

  python scripts/joint/verify_grid_nc.py [--datasets grid2d,grid3d] [--root R] [--k 3] [--out JSON]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

P3 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(P3))

from ariadne.joint.run import get_converter  # noqa: E402  (grid_nc, or the entry's `converter`)
from ariadne.joint.format import JointDataset, default_root, load_parts  # noqa: E402
from ariadne.joint.registry import load_registry  # noqa: E402


def check(name, e, reg, root, k, rng):
    rec = {}
    ds = JointDataset(name, root=root)
    m = ds.manifest
    conv = get_converter(e)(e, reg)
    units = conv.units()
    plan = {}
    for u in units:
        p = plan.setdefault(u["split"], dict(members=set(), times=set(), items=0))
        p["members"].add(u["member"])
        p["times"].update(u["times"])
        p["items"] += len(u["times"])
    parts = load_parts(root / name)
    notes = [p.get("notes", {}) for p in parts]
    n_nonfinite = sum(n.get("n_nonfinite_items", 0) for n in notes)
    n_drop = sum(n.get("n_dropped_all_zero", 0) for n in notes)
    rec["nonfinite_items"] = n_nonfinite
    rec["dropped_all_zero"] = n_drop
    rec["splits"] = {}
    ok = True
    for sp, p in plan.items():
        s = m["splits"].get(sp)
        if s is None:
            rec["splits"][sp] = "MISSING"
            ok = False
            continue
        same_m = sorted(p["members"]) == s["members"]
        same_t = sorted(p["times"]) == s["times"]
        same_n = s["n_items"] == p["items"] - (n_nonfinite + n_drop if sp == "train" else 0) or \
            s["n_items"] == p["items"]
        rec["splits"][sp] = dict(n_items=s["n_items"], planned_items=p["items"], n_members=s["n_members"],
                                 members_equal_plan=same_m, times_equal_plan=same_t, GB=round(s["bytes"] / 1e9, 3),
                                 n_shards=s["n_shards"], encoding=s["encoding"])
        ok &= same_m and same_t and s["n_items"] == p["items"]
    rec["warnings"] = m["warnings"]
    h = conv._h()
    worst_f16, f32_exact, static_exact = 0.0, True, True
    for sp in ds.splits:
        idx = rng.choice(ds.n_items(sp), size=min(k, ds.n_items(sp)), replace=False)
        for i in idx:
            it = ds.item(sp, int(i))
            mm, t = it["member"], it["time"]
            src = np.stack([h[f][mm, t] for f in e["fields"]]).astype(np.float32)
            if ds.manifest["splits"][sp]["encoding"] == "f16_affine":
                x = src.reshape(len(src), -1).astype(np.float64)
                spread = np.abs(x - x.mean(1, keepdims=True)).max(1)
                d = np.abs(it["values"].reshape(len(src), -1) - x).max(1)
                worst_f16 = max(worst_f16, float((d / np.where(spread > 0, spread, 1)).max()))
            else:
                f32_exact &= bool(np.array_equal(it["values"], src))
            if e.get("static_fields"):
                st = np.stack([h[f][mm] for f in e["static_fields"]]).astype(np.float32)
                if ds.manifest["splits"][sp]["encoding"] == "f16_affine":
                    sf = st.reshape(len(st), -1).astype(np.float64)
                    sp_ = np.abs(sf - sf.mean(1, keepdims=True)).max(1)
                    rel = (np.abs(it["static"].reshape(len(st), -1) - sf).max(1) / np.where(sp_ > 0, sp_, 1)).max()
                    static_exact &= bool(rel <= 2.0 ** -11 * 1.01)
                else:
                    static_exact &= bool(np.array_equal(it["static"], st))
    rec["readback"] = dict(f32_exact=f32_exact, f16_worst_rel=worst_f16, f16_ok=worst_f16 <= 2.0 ** -11 * 1.01,
                           static_ok=static_exact, k_per_split=k)
    rec["stats"] = {}
    for f in ds.fields + ds.static_fields:
        s = m["stats"][f]
        rec["stats"][f] = dict(split=m["stats_split"], n=s.get("n"), n_invalid_items=s.get("n_invalid_items"),
                               mean=s.get("mean"), std=s.get("std"), clipped_std=s.get("clipped", {}).get("std"),
                               iqr_std=s.get("iqr_std"), median=s.get("median"), min=s.get("min"), max=s.get("max"),
                               q001=s.get("quantiles", {}).get("0.001"), q999=s.get("quantiles", {}).get("0.999"),
                               norm=m["norm"][f], norm_source=m["norm_source"][f])
    wr = [n.get("wrap_ratio") for n in notes if n.get("wrap_ratio")]
    rec["wrap_ratio_first_part"] = wr[0] if wr else None
    rec["first_nonzero_frame_min"] = min([n["first_nonzero_frame_min"] for n in notes
                                          if n.get("first_nonzero_frame_min") is not None], default=None)
    rec["total_GB"] = round(m["total_bytes"] / 1e9, 3)
    rec["ok"] = bool(ok and f32_exact and rec["readback"]["f16_ok"] and static_exact and not m["warnings"]
                     and n_nonfinite == 0)
    return rec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", default="grid2d,grid3d")
    p.add_argument("--root", default=None)
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    reg = load_registry()
    root = Path(a.root) if a.root else default_root()
    rng = np.random.default_rng(0)
    out = {}
    for n in reg.names(a.datasets):
        if not (root / n / "_COMPLETE").exists():
            out[n] = "not finalized"
            print(n, "not finalized", flush=True)
            continue
        try:
            out[n] = check(n, reg[n], reg, root, a.k, rng)
        except Exception as ex:          # noqa: BLE001
            out[n] = f"ERROR {type(ex).__name__}: {ex}"
        r = out[n]
        print(n, json.dumps(r if isinstance(r, str) else {kk: r[kk] for kk in ("ok", "splits", "readback", "warnings",
                                                                                 "nonfinite_items", "total_GB")},
                            default=str), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
