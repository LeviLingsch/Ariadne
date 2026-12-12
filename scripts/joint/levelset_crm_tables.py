#!/usr/bin/env python
"""Markdown tables from levelset_crm_diag.py outputs (18 Oct 2026).

  python scripts/joint/levelset_crm_tables.py --dir $SCRATCH/ariadne/levelset_crm/diag --label sdn3 \
      --runs nasa_crm_22,superwing_507,drivaernet_76 [--variant x1] [--out file.md]
Tables: per item / leaf size the leaf statistics, the variants (relL1 at the carriers, first-order surface error at
the true points), and the error split by leaf bins for one variant (--variant).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def fmt(x, d=3):
    return "-" if x is None else f"{x:.{d}f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--runs", default="nasa_crm_22,superwing_507,drivaernet_76")
    ap.add_argument("--variant", default="x1")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    L = []
    for run in a.runs.split(","):
        p = Path(a.dir) / f"{a.label}_{run}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        L += [f"\n## {run} ({a.label}): sbar {d['sbar']:.4g}, extent {d['extent']:.4g}, local spacing / sbar q10/50/90/99 "
              f"{'/'.join(f'{v:g}' for v in d['point_spacing_q'].values())}\n"]
        L += ["| n_max | leaves | h/sbar q1/10/50/90/99 | log(h/ext) q1/50/99 | capped leaves (points) | two-sided | "
              "sigma mu / sd | leaf std of z q10/50/90 | exact surface err |",
              "|---:|---:|---|---|---|---:|---|---|---:|"]
        for r in d["rows"]:
            lf, sg = r["leaf"], r["sigma"]
            L.append(f"| {r['n_max']} | {r['leaves']} | {'/'.join(f'{v:g}' for v in lf['h_over_sbar_q'])} | "
                     f"{lf['logh_q'][0]:.2f}/{lf['logh_q'][2]:.2f}/{lf['logh_q'][4]:.2f} | "
                     f"{100 * lf['capped']:.1f}% ({100 * lf['capped_points']:.1f}%) | {100 * lf['two_sided']:.1f}% | "
                     f"{sg['mu']:.3f} / {sg['sd']:.3f} | {sg['leaf_std_q'][1]:.3f}/{sg['leaf_std_q'][2]:.3f}/"
                     f"{sg['leaf_std_q'][3]:.3f} | {r['surface_exact']['all']['value']:.4f} |")
        L += ["", "| n_max | variant | logh q1/50/99 | relL1 at carriers | field err (sbar) | surface err (sbar) |",
              "|---:|---|---|---:|---:|---:|"]
        for r in d["rows"]:
            for v in r["variants"]:
                L.append(f"| {r['n_max']} | {v['tag']} | {'/'.join(f'{x:.2f}' for x in v['logh_q'])} | "
                         f"{v['relL1']['all']['value']:.2f}% | {v['field_err_sbar']['all']['value']:.4f} | "
                         f"{v['surface']['all']['value']:.4f} |")
        for r in d["rows"]:
            v = next((v for v in r["variants"] if v["tag"] == a.variant), None)
            if v is None:
                continue
            L += ["", f"n_max {r['n_max']}, variant {a.variant}: by leaf group (relL1 / field error at the carriers of "
                      f"the group's leaves; share = the group's share of the summed error)", "",
                  "| group | leaves | relL1 | share | field err (sbar) | share |", "|---|---:|---:|---:|---:|---:|"]
            for k, g in v["relL1"].items():
                fe = v["field_err_sbar"].get(k, {})
                L.append(f"| {k} | {g['n']} | {g['value']:.2f}% | {100 * g['share']:.0f}% | {fmt(fe.get('value'), 4)} | "
                         f"{100 * fe.get('share', 0):.0f}% |")
            L += ["", "| point group | points | surface err (sbar) | share | exact |", "|---|---:|---:|---:|---:|"]
            for k, g in v["surface"].items():
                ex = r["surface_exact"].get(k, {})
                L.append(f"| {k} | {g['n']} | {g['value']:.4f} | {100 * g['share']:.0f}% | {fmt(ex.get('value'), 4)} |")
            for tag, dn in (r.get("dense") or {}).items():
                L += ["", f"dense decode ({tag}): accuracy {dn['accuracy']:.4f}, {dn['samples']:,} samples", "",
                      "| sample group | samples (near) | accuracy | share | spurious |", "|---|---:|---:|---:|---:|"]
                for k, g in dn["groups"].items():
                    L.append(f"| {k} | {g['n']} | {fmt(g['accuracy'], 4)} | {100 * g['share']:.0f}% | "
                             f"{100 * g['spurious']:.1f}% |")
    txt = "\n".join(L) + "\n"
    if a.out:
        Path(a.out).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
