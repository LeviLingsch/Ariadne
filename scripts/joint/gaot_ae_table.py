#!/usr/bin/env python
"""Comparison table GAOT-AE (arms A / B [/ C]) vs Ariadne on the point datasets -> <out>.md + <out>.json.

  python scripts/joint/gaot_ae_table.py \
      --ariadne "Ariadne (fields, 160k)=renders/gaot_ae/ariadne_interim/Ariadne_public_fields_step160000" \
      --ariadne "Ariadne (fields+geo, 180k)=renders/gaot_ae/ariadne_interim/Ariadne_public_fields_geo_step180000" \
      --gaot "GAOT-AE A (23-bit VQ)=renders/gaot_ae/A" --gaot "GAOT-AE B (continuous)=renders/gaot_ae/B" \
      --out renders/gaot_ae/summary

Inputs are the per-dataset JSONs of eval_joint.py (Ariadne) and train_gaot_ae.py (GAOT-AE): the same test items, rel-L1 %
per field in physical units pooled over items and points, mean over fields. Bits per test sample: Ariadne = leaves (n32)
x valid fields x 23.00 (renders/gaot_ae/budget.json); GAOT-AE = occupied lattice nodes x 23.00 (arm A, measured on the
test split; arm B carries the same number of 9-float continuous tokens). The ratio column is GAOT / the first Ariadne
source; the geometric means are over datasets.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ORDER = ["mesh2d", "surface3d", "volume3d"]


def load_dir(path):
    out = {}
    for f in sorted(Path(path).glob("*.json")):
        if f.name.startswith("_"):
            continue
        r = json.loads(f.read_text())
        if "dataset" in r:
            out[r["dataset"]] = r
    return out


def labelled(specs):
    res = []
    for s in specs:
        lab, _, p = s.partition("=")
        res.append((lab.strip(), load_dir(p.strip()), p.strip()))
    return res


def fmt(x, nd=2):
    return "–" if x is None else f"{x:.{nd}f}"


def gmean(v):
    v = [x for x in v if x is not None and x > 0]
    return math.exp(sum(math.log(x) for x in v) / len(v)) if v else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--budget", default="renders/gaot_ae/budget.json")
    ap.add_argument("--ariadne", action="append", default=[])
    ap.add_argument("--gaot", action="append", default=[])
    ap.add_argument("--out", default="renders/gaot_ae/summary")
    args = ap.parse_args()
    budget = json.loads(Path(args.budget).read_text())
    ar, ga = labelled(args.ariadne), labelled(args.gaot)
    srcs = ar + ga
    names = sorted(budget, key=lambda n: (ORDER.index(budget[n]["type"]) if budget[n]["type"] in ORDER else 9, n))
    rows, per_field = [], []
    for n in names:
        b = budget[n]
        rec = dict(dataset=n, type=b["type"], points=b["points_per_item"]["mean"],
                   ariadne_tokens=b["ariadne"]["tokens_per_sample"], ariadne_kbits=b["ariadne"]["bits_per_sample"] / 1e3,
                   leaves=b["ariadne"]["leaves"]["mean"], fields=len(b["fields"]), results={}, tokens={})
        for lab, d, _ in srcs:
            r = d.get(n)
            if r is None:
                continue
            rec["results"][lab] = dict(mean=r.get("mean_relL1"), pooled=r.get("pooled_relL1"), per_field=r.get("per_field_relL1"),
                                       mean_l2=r.get("mean_relL2"), n_items=(r.get("eval_set") or {}).get("n_items"))
            if "tokens_per_sample" in r:
                rec["tokens"][lab] = r["tokens_per_sample"]["mean"]
        rows.append(rec)

    base = ar[0][0] if ar else None
    L = []
    L.append("# GAOT-AE (MAGNO encoder + decoder, no processor) vs Ariadne at the matched information bottleneck\n")
    L.append("Test splits, rel-L1 % (mean over fields; per field pooled over test items and points, physical units). "
             "Bits per test sample: Ariadne = n32 leaves x valid fields x 23 bits; GAOT-AE = occupied lattice nodes x "
             "23 bits (arm B: the same number of continuous 9-float tokens). Ratio = GAOT / " + (base or "Ariadne") + ".\n")
    hdr = ["dataset", "type", "points", "Ariadne tok (kbit)", "GAOT tok"] + [lab for lab, _, _ in srcs] + \
          [f"{lab} / Ariadne" for lab, _, _ in ga]
    L.append("| " + " | ".join(hdr) + " |")
    L.append("|" + "|".join(["---"] * len(hdr)) + "|")
    ratios = {lab: [] for lab, _, _ in ga}
    ratios_t = {lab: {} for lab, _, _ in ga}
    for r in rows:
        gt = next((r["tokens"][lab] for lab, _, _ in ga if lab in r["tokens"]), None)
        cells = [r["dataset"], r["type"], f"{r['points']:.0f}", f"{r['ariadne_tokens']:.0f} ({r['ariadne_kbits']:.1f})",
                 fmt(gt, 0)]
        for lab, _, _ in srcs:
            cells.append(fmt((r["results"].get(lab) or {}).get("mean"), 3))
        bv = (r["results"].get(base) or {}).get("mean") if base else None
        for lab, _, _ in ga:
            gv = (r["results"].get(lab) or {}).get("mean")
            q = gv / bv if (gv is not None and bv) else None
            cells.append(fmt(q, 2))
            if q is not None:
                ratios[lab].append(q)
                ratios_t[lab].setdefault(r["type"], []).append(q)
        L.append("| " + " | ".join(cells) + " |")
    L.append("")
    for lab, v in ratios.items():
        if v:
            L.append(f"- **{lab} / {base}**: geometric mean {gmean(v):.2f}x over {len(v)} datasets ("
                     + ", ".join(f"{t} {gmean(x):.2f}x" for t, x in ratios_t[lab].items()) + f"); Ariadne lower on "
                     f"{sum(q > 1 for q in v)} of {len(v)}.")
    L.append("\n## Per field (rel-L1 %)\n")
    for r in rows:
        fields = None
        for lab, _, _ in srcs:
            pf = (r["results"].get(lab) or {}).get("per_field")
            if pf:
                fields = list(pf)
                break
        if not fields:
            continue
        L.append(f"**{r['dataset']}** ({r['type']}, {r['leaves']:.0f} leaves x {r['fields']} fields)\n")
        L.append("| source | " + " | ".join(fields) + " | mean |")
        L.append("|---|" + "|".join(["---"] * (len(fields) + 1)) + "|")
        for lab, _, _ in srcs:
            x = r["results"].get(lab)
            if x is None:
                continue
            L.append(f"| {lab} | " + " | ".join(fmt((x["per_field"] or {}).get(f), 3) for f in fields)
                     + f" | {fmt(x['mean'], 3)} |")
        L.append("")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    Path(str(out) + ".md").write_text("\n".join(L) + "\n")
    Path(str(out) + ".json").write_text(json.dumps(dict(sources={lab: p for lab, _, p in srcs}, rows=rows,
                                                        ratio_geomean={k: gmean(v) for k, v in ratios.items()}), indent=1))
    print("\n".join(L[:len(rows) + 8]))


if __name__ == "__main__":
    main()
