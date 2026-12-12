#!/usr/bin/env python
"""Ariadne's reconstruction error in GAOT's exact metrics, from eval_joint.py --per-item records (16 Oct 2026).

Metrics (computed from <eval_dir>/<dataset>_items.npz; one record per test item and field):
  pooled    ours: 100 * sum_items,points |x_hat - x| / sum |x| per field, mean over fields (physical units).
  gaot2d    GAOT (src/utils/metrics.py): per-sample relative L1 on z-scored fields per variable group,
              rel_i,g = sum_{f in g} sum_j |e_ijf| / sigma_f  /  sum_{f in g} sum_j |x_ijf - mu_f| / sigma_f,
            median over samples, mean over groups, in %. Reported over all snapshots (every test item is a sample) and,
            for GAOT's time-dependent tasks, at snapshot t14 only (GAOT scores t14 after rollout from t0).
  gaot3d    GAOT-3D (compute_drivaernet_metric): per-sample MAE / MSE of z-scored values, pooled over points and the
            group's components, mean over samples.
z-score constants: GAOT's own (scripts/joint/gaot_constants.json) where GAOT defines them; otherwise our training
mean / std (dataset manifest). Groups: GAOT's where defined, else vector components grouped by name.

  python scripts/joint/gaot_metric_table.py --q renders/joint_eval_F_peritem_q --c renders/joint_eval_F_peritem_c \
      [--published renders/gaot_metric_table/published.json] --out renders/gaot_metric_table
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ORDER = {"grid2d": ["riemann2d", "ieu2d_gauss", "awa2d_layer", "ot2_mhd2d", "alc2d_sin"],
         "grid3d": ["shear3d", "tg3d", "curvedriemann3d", "ewa3d_seismic", "well_mhd64"],
         "mesh2d": ["cone2d", "naca2412", "seq2d_squarecloud", "awa2d_csin", "hea2d_lsin"],
         "surface3d": ["nasa_crm", "drivaernet", "superwing", "shift_crash", "shift_pump"],
         "volume3d": ["team7_cc", "team13_cc", "waverider", "team24"]}
PUBLIC = {"riemann2d", "ieu2d_gauss", "awa2d_layer", "alc2d_sin", "shear3d", "well_mhd64", "awa2d_csin", "hea2d_lsin",
          "nasa_crm", "drivaernet", "superwing"}
HELD_OUT = {"alc2d_sin", "well_mhd64", "hea2d_lsin", "shift_pump", "team24"}


def heuristic_groups(fields):
    groups, used = [], set()
    for vs in (("u", "v", "w"), ("mx", "my", "mz"), ("bx", "by", "bz"), ("vx", "vy", "vz")):
        g = [f for f in fields if f in vs]
        if len(g) > 1:
            groups.append(g); used |= set(g)
    pref = {}
    for f in fields:
        if f in used:
            continue
        m = re.match(r"^(.+?)_?([xyzENZ0-9])$", f)
        if m:
            pref.setdefault(m.group(1), []).append(f)
    for g in pref.values():
        if len(g) > 1:
            groups.append(g); used |= set(g)
    groups += [[f] for f in fields if f not in used]
    return groups


class Items:
    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.z = {k: z[k] for k in z.files}
        self.fields = list(dict.fromkeys(self.z["field"].tolist()))

    def field_rows(self, f, time=None):
        m = self.z["field"] == f
        if time is not None:
            m &= self.z["time"] == time
        idx = np.flatnonzero(m)
        return idx[np.argsort(self.z["item"][idx], kind="stable")]

    def pooled(self):
        v = [100 * self.z["abs_err"][self.field_rows(f)].sum() / self.z["abs_true"][self.field_rows(f)].sum()
             for f in self.fields]
        return float(np.mean(v)), dict(zip(self.fields, v))

    def consts(self, f, use_gaot):
        r = self.field_rows(f)
        if use_gaot:
            return r, self.z["sigma_gaot"][r[0]], self.z["abs_dev_gaot"]
        return r, self.z["sigma_manifest"][r[0]], self.z["abs_dev_manifest"]

    def gaot2d(self, groups, use_gaot, time=None):
        """Per sample (test item), the group's numerator and denominator sum over the fields the item has (a field can be
        invalid for some items, e.g. Taylor-Green w at t=0)."""
        per_group = []
        for g in groups:
            rows = {f: self.field_rows(f, time) for f in g}
            if not any(len(r) for r in rows.values()):
                return None
            items = np.unique(np.concatenate([self.z["item"][r] for r in rows.values()]))
            num, den = np.zeros(len(items)), np.zeros(len(items))
            for f, r in rows.items():
                if not len(r):
                    continue
                sig = self.z["sigma_gaot" if use_gaot else "sigma_manifest"][r[0]]
                dev = self.z["abs_dev_gaot" if use_gaot else "abs_dev_manifest"][r]
                k = np.searchsorted(items, self.z["item"][r])
                num[k] += self.z["abs_err"][r] / sig
                den[k] += dev / sig
            ok = den > 0
            per_group.append(float(np.median(num[ok] / den[ok])))
        return 100 * float(np.mean(per_group)), per_group

    def gaot3d(self, g, use_gaot):
        rows = {f: self.field_rows(f) for f in g}
        items = np.unique(np.concatenate([self.z["item"][r] for r in rows.values()]))
        mae, mse, cnt = np.zeros(len(items)), np.zeros(len(items)), np.zeros(len(items))
        for f, r in rows.items():
            sig = self.z["sigma_gaot" if use_gaot else "sigma_manifest"][r[0]]
            k = np.searchsorted(items, self.z["item"][r])
            mae[k] += self.z["abs_err"][r] / sig
            mse[k] += self.z["sq_err"][r] / sig ** 2
            cnt[k] += self.z["n"][r]
        return float(np.mean(mae / cnt)), float(np.mean(mse / cnt))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q", required=True, help="eval dir, quantized (eval_joint.py --per-item)")
    ap.add_argument("--c", required=True, help="eval dir, continuous (--per-item --bypass-quant)")
    ap.add_argument("--constants", default=str(HERE / "gaot_constants.json"))
    ap.add_argument("--published", default=None, help="JSON rows {our_key, model, error_percent, is_best_in_table, source, protocol}")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    const = {k: v for k, v in json.loads(Path(a.constants).read_text()).items() if not k.startswith("_")}
    pub = json.loads(Path(a.published).read_text()) if a.published and Path(a.published).exists() else []
    if isinstance(pub, dict):
        pub = pub.get("rows", [])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, rows3d = [], []
    for typ, names in ORDER.items():
        for n in names:
            pq, pc = Path(a.q) / f"{n}_items.npz", Path(a.c) / f"{n}_items.npz"
            if not (pq.exists() and pc.exists()):
                rows.append(dict(dataset=n, type=typ, missing=True))
                continue
            q, c = Items(pq), Items(pc)
            cst = const.get(n)
            use_g = bool(cst) and all(f in cst["fields"] for g in cst["groups"] for f in g)
            groups = ([g for g in cst["groups"] if all(f in q.fields for f in g)] if use_g else heuristic_groups(q.fields))
            t14 = cst.get("time") if cst else None
            r = dict(dataset=n, type=typ, public=n in PUBLIC, held_out=n in HELD_OUT, groups=groups,
                     zscore="GAOT" if use_g else "ours (training mean/std)",
                     pooled_q=q.pooled()[0], pooled_c=c.pooled()[0],
                     gaot2d_all_q=q.gaot2d(groups, use_g)[0], gaot2d_all_c=c.gaot2d(groups, use_g)[0])
            if t14 is not None:
                gq, gc = q.gaot2d(groups, use_g, time=t14), c.gaot2d(groups, use_g, time=t14)
                r.update(gaot2d_t14_q=gq[0] if gq else None, gaot2d_t14_c=gc[0] if gc else None, t14=t14)
            pp = [p for p in pub if p.get("our_key") == n]
            if pp:
                best = min(pp, key=lambda p: p["error_percent"])
                gaot = [p for p in pp if p["model"].upper().startswith("GAOT")]
                r.update(pub_best=best["error_percent"], pub_best_model=best["model"], pub_source=best.get("source"),
                         pub_gaot=gaot[0]["error_percent"] if gaot else None)
            rows.append(r)
            if typ in ("surface3d", "volume3d"):
                for g in groups:
                    mq, sq = q.gaot3d(g, use_g)
                    mc, sc = c.gaot3d(g, use_g)
                    rows3d.append(dict(dataset=n, group="+".join(g), zscore=r["zscore"], mae_q=mq, mse_q=sq, mae_c=mc,
                                       mse_c=sc, public=n in PUBLIC))
    (out / "table.json").write_text(json.dumps(dict(rows=rows, rows3d=rows3d), indent=1))

    def f(v, nd=2):
        return "–" if v is None else f"{v:.{nd}f}"
    md = ["| dataset | type | rel-L1 pooled, Q / C (%) | GAOT metric, all snapshots, Q / C (%) | GAOT metric at t14, Q / C (%) "
          "| best published operator (%) | z-score |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        if r.get("missing"):
            md.append(f"| {r['dataset']} | {r['type']} | missing | | | | |")
            continue
        name = r["dataset"] + ("*" if r["held_out"] else "") + ("" if r["public"] else " (private)")
        pubs = f"{f(r.get('pub_best'))} ({r.get('pub_best_model')})" if r.get("pub_best") is not None else "–"
        md.append(f"| {name} | {r['type']} | {f(r['pooled_q'])} / {f(r['pooled_c'])} | {f(r['gaot2d_all_q'])} / "
                  f"{f(r['gaot2d_all_c'])} | {f(r.get('gaot2d_t14_q'))} / {f(r.get('gaot2d_t14_c'))} | {pubs} | {r['zscore']} |")
    md += ["", "| dataset | group | MAE Q / C (z-units) | MSE Q / C (z-units) | z-score |", "|---|---|---|---|---|"]
    for r in rows3d:
        md.append(f"| {r['dataset']} | {r['group']} | {r['mae_q']:.4f} / {r['mae_c']:.4f} | {r['mse_q']:.5f} / "
                  f"{r['mse_c']:.5f} | {r['zscore']} |")
    (out / "table.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
