#!/usr/bin/env python
"""Report for the shape-corpus level-set fine-tunes (19 Oct 2026): merges

  corpus/<label>/<dataset>_<item>.json   (levelset_shapes_eval.py; shape-corpus test items, randomly rotated)
  dml/<label>/drivaerml_surf_<item>.json (levelset_shapes_eval.py; DrivAerML test cars, held out)
  eval/<label>_signed_<run>.json         (levelset_codec.py; SuperWing 507, DrivAerNet++ 76, NASA CRM 22) and the
                                         CFD-only arm's rows from --cfd-eval

into tables (markdown + JSON) and one figure. Per (dataset, n_max, model): mean accuracy (decoded surface -> true
surface, median spacings), its ratio to the strongest G-PCC at each item's own rate (geometric mean over items), the
accuracy in two-sided leaves (thin parts), completeness and the share of items where the model beats G-PCC.

  python scripts/joint/levelset_shapes_report.py --dir $SCRATCH/ariadne/levelset_shapes \
      --cfd-eval $SCRATCH/ariadne/levelset_ft/eval --out renders/levelset_shapes
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

NAME = {"abc": "ABC (CAD)", "thingi10k": "Thingi10K", "gso": "GSO (scans)", "drivaerml_surf": "DrivAerML (cars)",
        "superwing_507": "SuperWing 507", "drivaernet_76": "DrivAerNet++ 76", "nasa_crm_22": "NASA CRM 22"}
ORDER = ["exact", "cfd", "mix", "only"]
LABEL = {"exact": "exact field (floor)", "cfd": "CFD only (SW + DN)", "mix": "CFD + shapes", "only": "shapes only"}


def gmean(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v) and v > 0])
    return float(np.exp(np.log(x).mean())) if len(x) else None


def load_items(root):
    """{(dataset, item): {label: rows}, ...} + G-PCC rows per item."""
    items, gp = defaultdict(dict), {}
    for d in sorted(Path(root).iterdir()) if Path(root).exists() else []:
        if not d.is_dir():
            continue
        for f in sorted(d.glob("*.json")):
            js = json.loads(f.read_text())
            key = (js["dataset"], js["item"])
            for r in js["rows"]:
                items[key].setdefault(r["label"], []).append(r)
            if js.get("gpcc"):
                gp[key] = js["gpcc"]
    return items, gp


def at_rate(rows, bits):
    b = np.array([r["bits_per_point"] for r in rows])
    e = np.array([min(r["accuracy_raw"], r["accuracy"]) for r in rows])
    o = np.argsort(b)
    b, e = b[o], e[o]
    if len(b) < 2 or bits < b[0] or bits > b[-1]:
        return None
    return float(np.exp(np.interp(np.log(bits), np.log(b), np.log(e))))


def summarise(items, gp):
    """-> {dataset: {n_max: {label: stats}}}, using only items that every label in ORDER present has."""
    out = defaultdict(lambda: defaultdict(dict))
    by_ds = defaultdict(list)
    for (ds, i), labs in items.items():
        by_ds[ds].append(((ds, i), labs))
    for ds, lst in by_ds.items():
        labels = sorted({l for _, labs in lst for l in labs}, key=lambda l: ORDER.index(l) if l in ORDER else 99)
        common = [(k, labs) for k, labs in lst if all(l in labs for l in labels) and k in gp]
        for nm in sorted({r["n_max"] for _, labs in common for rr in labs.values() for r in rr}):
            for lab in labels:
                acc, comp, two, bits, ratio, win, miss = [], [], [], [], [], [], []
                for k, labs in common:
                    r = next((x for x in labs[lab] if x["n_max"] == nm), None)
                    if r is None:
                        continue
                    a = r["accuracy"]["mean"]
                    acc.append(a); comp.append(r["completeness"]); bits.append(r["bits_per_point"])
                    miss.append(r.get("missed_frac", 0.0))
                    t = (r.get("two_sided") or {}).get("accuracy")
                    if t is not None and np.isfinite(t):
                        two.append(t)
                    g = at_rate(gp[k], r["bits_per_point"])
                    if g is not None and np.isfinite(a):
                        ratio.append(a / g); win.append(a < g)
                out[ds][nm][lab] = dict(n=len(acc), accuracy=float(np.nanmean(acc)) if acc else None,
                                        accuracy_median=float(np.nanmedian(acc)) if acc else None,
                                        completeness=float(np.median(comp)) if comp else None,
                                        missed=float(np.mean(miss)) if miss else None,
                                        two_sided=float(np.mean(two)) if two else None, n_two=len(two),
                                        bits=float(np.mean(bits)) if bits else None, ratio_gpcc=gmean(ratio),
                                        n_ratio=len(ratio), beats_gpcc=float(np.mean(win)) if win else None)
    return out


def cfd_rows(eval_dir, cfd_eval):
    """SuperWing / DrivAerNet++ / NASA CRM rows of each model from levelset_codec.py JSONs."""
    res = defaultdict(dict)
    srcs = [("cfd", Path(cfd_eval), "ft_sdn3_k2_symthin"), ("mix", Path(eval_dir), "mix"), ("only", Path(eval_dir), "only")]
    for lab, d, pre in srcs:
        for run in ("superwing_507", "drivaernet_76", "nasa_crm_22"):
            f = d / f"{pre}_signed_{run}.json"
            if f.exists():
                res[run][lab] = {r["n_max"]: r for r in json.loads(f.read_text())["rows"] if r["label"] == pre}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--cfd-eval", required=True, help="levelset_ft/eval (the CFD-only arm's levelset_codec rows)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d, out = Path(a.dir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    md = ["# Signed level set fine-tuned on the shape corpus: held-out geometry (19 Oct 2026)\n",
          "Accuracy = decoded surface -> true surface (point-to-plane, mean over samples within 3 spacings), in median "
          "point spacings. ratio = model / strongest G-PCC (raw or + MLS) at each item's own rate, geometric mean over "
          "items (< 1: better than G-PCC); win = share of items where the model beats G-PCC. thin = accuracy in "
          "two-sided leaves (two skins in one leaf). Shape-corpus items are randomly rotated (seeded); all models see "
          "the same items, rotations, leaves and bits.\n"]
    summary = {}
    for sub, title in (("corpus", "Shape-corpus test splits (ABC / Thingi10K / GSO)"), ("dml", "DrivAerML test cars (held out)")):
        items, gp = load_items(d / sub)
        s = summarise(items, gp)
        summary[sub] = s
        md.append(f"\n## {title}\n")
        for ds, per_nm in s.items():
            n_items = max(v["n"] for st in per_nm.values() for v in st.values())
            md.append(f"\n**{NAME.get(ds, ds)}** ({n_items} test items)\n")
            md.append("| leaves | model | bits/pt | accuracy (mean / median) | ratio vs G-PCC | win | thin parts | "
                      "completeness (median) | missed surface |")
            md.append("|---|---|---:|---|---:|---:|---:|---:|---:|")
            for nm in sorted(per_nm):
                for lab, v in per_nm[nm].items():
                    f = lambda x, k=3: "-" if x is None else f"{x:.{k}f}"      # noqa: E731
                    win = "-" if v["beats_gpcc"] is None else f"{100 * v['beats_gpcc']:.0f}%"
                    md.append(f"| {nm} | {LABEL.get(lab, lab)} | {f(v['bits'], 2)} | {f(v['accuracy'])} / "
                              f"{f(v['accuracy_median'])} | {f(v['ratio_gpcc'], 2)} | {win} | "
                              f"{f(v['two_sided'])} ({v['n_two']}) | {f(v['completeness'])} | "
                              f"{'-' if v['missed'] is None else format(100 * v['missed'], '.1f') + '%'} |")
    cr = cfd_rows(d / "eval", a.cfd_eval)
    md.append("\n## CFD test items (training families; NASA CRM held out)\n")
    md.append("| item | leaves | CFD only | CFD + shapes | shapes only |")
    md.append("|---|---|---:|---:|---:|")
    for run, labs in cr.items():
        for nm in (16, 32, 64):
            vals = [labs.get(l, {}).get(nm) for l in ("cfd", "mix", "only")]
            md.append(f"| {NAME.get(run, run)} | {nm} | " + " | ".join(
                "-" if v is None else f"{v['accuracy']['mean']:.3f}" for v in vals) + " |")
    summary["cfd"] = {run: {lab: {nm: dict(accuracy=r["accuracy"]["mean"], bits=r["bits_per_point"],
                                           two_sided=(r.get("two_sided") or {}).get("accuracy"))
                                  for nm, r in v.items()} for lab, v in labs.items()} for run, labs in cr.items()}
    (out / "summary_table.md").write_text("\n".join(md) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print("\n".join(md))
    # figure: ratio vs G-PCC per dataset and model at 32-point leaves, and thin-part accuracy
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [(sub, ds) for sub in ("corpus", "dml") for ds in summary[sub]]
    if rows:
        fig, axs = plt.subplots(1, 2, figsize=(12, 4.2), dpi=130)
        labs = [l for l in ORDER if any(l in summary[s][ds].get(32, {}) for s, ds in rows)]
        x = np.arange(len(rows))
        w = 0.8 / max(len(labs), 1)
        cols = {"exact": "#999999", "cfd": "#1f77b4", "mix": "#2ca02c", "only": "#d62728"}
        for j, lab in enumerate(labs):
            r_ = [summary[s][ds].get(32, {}).get(lab, {}).get("ratio_gpcc") for s, ds in rows]
            t_ = [summary[s][ds].get(32, {}).get(lab, {}).get("two_sided") for s, ds in rows]
            axs[0].bar(x + j * w, [v or 0 for v in r_], w, color=cols.get(lab), label=LABEL.get(lab, lab))
            axs[1].bar(x + j * w, [v or 0 for v in t_], w, color=cols.get(lab), label=LABEL.get(lab, lab))
        for ax, yl in ((axs[0], "error / strongest G-PCC at the same rate"), (axs[1], "accuracy in thin-part leaves (spacings)")):
            ax.set_xticks(x + w * (len(labs) - 1) / 2)
            ax.set_xticklabels([NAME.get(ds, ds) for _, ds in rows], fontsize=8)
            ax.set_ylabel(yl, fontsize=9)
            ax.grid(alpha=0.3, axis="y")
        axs[0].axhline(1.0, color="k", lw=0.8, ls="--")
        axs[0].legend(fontsize=7.5)
        axs[0].set_title("held-out geometry, 32-point leaves (< 1: better than G-PCC)", fontsize=9.5)
        axs[1].set_title("thin parts (two skins in one leaf), 32-point leaves", fontsize=9.5)
        fig.tight_layout()
        fig.savefig(out / "shapes_heldout.png", facecolor="white")
        print("wrote", out / "shapes_heldout.png")


if __name__ == "__main__":
    main()
