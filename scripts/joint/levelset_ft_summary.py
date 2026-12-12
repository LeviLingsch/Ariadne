#!/usr/bin/env python
"""Summary of the signed level-set (route As) fine-tune: rate-distortion plot and table on the test items.

Per item, accuracy (decoded surface -> true surface, point-to-plane with the source-mesh normals, median spacings;
levelset_geometry.score) against bits per true point (leaf tree + 23 bits per token) for
  route As: Ariadne coding the signed field, fine-tuned (one row per --arm LABEL), zero-shot, and the exact continuous
    field through the same dense decoder (levelset_codec.py rows in --eval);
  route A (unsigned s): the train_geometry_ft.py fine-tune with the same dense decoder (levelset_codec.py --field
    unsigned) and with its own coarse decoder (geometry_codec.py rows re-scored with source normals, --route-a);
  the height field: fine-tuned Ariadne (heightfield_ariadne.py rows, --hf-ariadne LABEL=DIR) and the exact 3 x 3 floor
    (level-set study harness rows, --levelset);
  the level-set study's lattice floors (signed trilinear 3^3 / 4^3 with exact lattice values);
  the strongest G-PCC (better of raw and + MLS per depth; $SCRATCH/ariadne/heightfield/gpcc_<run>).

  python scripts/joint/levelset_ft_summary.py --eval $SCRATCH/ariadne/levelset_ft/eval --arm ft_k3 --arm ft_k4 \
      --out renders/levelset_ft
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

SCR = Path(os.environ.get("SCRATCH", "/path/to/scratch")) / "ariadne"
NAME = {"nasa_crm": "NASA CRM", "drivaernet": "DrivAerNet++", "superwing": "SuperWing"}


def at_rate(b, e, x):
    b, e = np.asarray(b, float), np.asarray(e, float)
    o = np.argsort(b)
    b, e = b[o], e[o]
    if len(b) < 2 or x < b[0] * (1 - 1e-9) or x > b[-1] * (1 + 1e-9):
        return None
    return float(np.exp(np.interp(np.log(x), np.log(b), np.log(e))))


def fmt(v):
    return "-" if v is None else f"{v:.3f}"


def load(p):
    return json.loads(Path(p).read_text())["rows"] if Path(p).exists() else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default=str(SCR / "levelset_ft" / "eval"))
    ap.add_argument("--arm", action="append", default=[], help="fine-tuned label(s) in --eval")
    ap.add_argument("--control", action="append", default=[],
                    help="fine-tuned UNSIGNED label(s) in --eval (train_levelset_ft.py --field unsigned: route A's field "
                         "trained like the arms)")
    ap.add_argument("--runs", default="drivaernet_76,nasa_crm_22")
    ap.add_argument("--exact-side", default=None,
                    help="arm label whose files also hold the side-aware exact rows (levelset_codec.py --nearest-side "
                         "--exact): curve 'signed exact (side-aware)'")
    ap.add_argument("--route-a", default=str(SCR / "geometry_codec_ft_srcnormals" / "geo"))
    ap.add_argument("--hf-ariadne", action="append", default=[], metavar="LABEL=DIR")
    ap.add_argument("--levelset", default=str(SCR / "levelset"))
    ap.add_argument("--gpcc", default=str(SCR / "heightfield"))
    ap.add_argument("--hide", default="", help="comma list of curve keys left out of the PLOT (tables keep them)")
    ap.add_argument("--rename", action="append", default=[], metavar="KEY=NAME", help="legend name of a curve")
    ap.add_argument("--title", default="Signed level-set route (As) through Ariadne vs route A and the height field")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    hide = {x for x in a.hide.split(",") if x}
    rename = dict(x.split("=", 1) for x in a.rename)
    hfa = [tuple(x.split("=", 1)) for x in a.hf_ariadne] or [
        ("fine-tuned", str(SCR / "heightfield_ariadne" / "ft_hf")), ("fine-tuned-ext", str(SCR / "heightfield_ariadne" / "ft_ext"))]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ev, out = Path(a.eval), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = a.runs.split(",")
    fig, axs = plt.subplots(1, len(runs), figsize=(max(9.0, 6.4 * len(runs)), 6.4), dpi=130, squeeze=False)
    md = ["# Signed level-set route (As) fine-tune: test items (16 Oct 2026)\n",
          "Accuracy = decoded surface -> true surface (point-to-plane, source-mesh normals), mean over samples within 3 "
          "spacings, in median point spacings; completeness = true points -> decoded samples. bits/pt = leaf tree + one "
          "23-bit token per leaf (height field: + 8-bit normal + split boxes). Dense decoder = levelset_codec.py (about "
          "one sample per spacing^2). '@ rate' = log-log interpolation at the row's bits/pt.\n"]
    for c, run in enumerate(runs):
        ds = run.rsplit("_", 1)[0]
        curves = {}
        for lab in a.arm + ["zeroshot"]:
            rr = [r for r in load(ev / f"{lab}_signed_{run}.json") if r["label"] == lab]
            if rr:
                curves[lab] = sorted(rr, key=lambda r: r["bits_per_point"])
        for lab in a.control:
            rr = [r for r in load(ev / f"{lab}_unsigned_{run}.json") if r["label"] == lab]
            if rr:
                curves[f"{lab} (unsigned control)"] = sorted(rr, key=lambda r: r["bits_per_point"])
        ex = [r for r in load(ev / f"zeroshot_signed_{run}.json") if r["label"] == "exact"]
        if ex:
            curves["signed exact"] = sorted(ex, key=lambda r: r["bits_per_point"])
        if a.exact_side:
            ex = [r for r in load(ev / f"{a.exact_side}_signed_{run}.json") if r["label"] == "exact"]
            if ex:
                curves["signed exact (side-aware)"] = sorted(ex, key=lambda r: r["bits_per_point"])
        ua = load(ev / f"routeA_ft_unsigned_{run}.json")
        if ua:
            curves["route A ft (dense)"] = sorted([r for r in ua if r["label"] == "routeA_ft"], key=lambda r: r["bits_per_point"])
            curves["unsigned exact"] = sorted([r for r in ua if r["label"] == "exact"], key=lambda r: r["bits_per_point"])
        ra = load(Path(a.route_a) / f"{run}.json")
        ra = [dict(n_max=int(r["tag"][1:]), bits_per_point=r["bits_per_point"],
                   accuracy=dict(mean=r["accuracy_D2"]["mean"]), completeness=r["completeness_D1"]["mean"])
              for r in ra if r["tag"] in ("A16", "A32", "A64")]
        if ra:
            curves["route A ft (own decoder)"] = sorted(ra, key=lambda r: r["bits_per_point"])
        for lab, d in hfa:
            rr = [dict(r, completeness=r["completeness"]) for r in load(Path(d) / f"{run}.json")
                  if r.get("model") == "ariadne" and r.get("graph") == "3d"]
            if rr:
                curves[f"height field Ariadne ({lab})"] = sorted(rr, key=lambda r: r["bits_per_point"])
        lsr = []
        for nm in (16, 32, 64, 128):
            lsr += load(Path(a.levelset) / f"main_{run}_n{nm}" / f"{run}.json")
        hf3 = sorted([r for r in lsr if r["rep"] == "heightfield" and r["model"] == "bilinear3"],
                     key=lambda r: r["bits_per_point"])
        if hf3:
            curves["height field floor (exact 3x3)"] = hf3
        for k in (3, 4):
            rr = []
            for nm in (16, 32, 64, 128):
                c_ = [r for r in lsr if r["rep"] == "levelset" and r["n_max"] == nm and r["field"] == "signed"
                      and r["k"] == k and r["interp"] == "trilinear" and r["values"] in ("sample", "fit")
                      and not r.get("split")]
                if c_:
                    rr.append(min(c_, key=lambda r: r["accuracy"]["mean"]))
            if rr:
                curves[f"level-set lattice floor {k}^3"] = rr
        gp = [r for r in load(Path(a.gpcc) / f"gpcc_{run}" / f"{run}.json") if r["model"] == "G-PCC + MLS"]
        gb, g_best = [r["bits_per_point"] for r in gp], [min(r["accuracy_raw"], r["accuracy"]) for r in gp]
        ax = axs[0][c]
        ax.plot(gb, g_best, "o-", color="#ff7f0e", ms=4, lw=1.3, label="strongest G-PCC (raw / + MLS)")
        sty = {"signed exact": ("#2ca02c", "o", "--"), "zeroshot": ("#98df8a", "v", ":"),
               "signed exact (side-aware)": ("#17becf", "o", "--"),
               "unsigned exact": ("#8c564b", "o", "--"), "route A ft (dense)": ("#8c564b", "s", "-"),
               "route A ft (own decoder)": ("#c49c94", "x", ":"),
               **{f"{c} (unsigned control)": (("#e377c2", "X", "-"), ("#f7b6d2", "X", "--"))[i % 2]
                  for i, c in enumerate(a.control)},
               "height field floor (exact 3x3)": ("#1f77b4", "s", "--"),
               "level-set lattice floor 3^3": ("#bcbd22", "^", ":"), "level-set lattice floor 4^3": ("#17becf", "^", ":")}
        arm_sty = [("#d62728", "P", "-"), ("#ff9896", "P", "--"), ("#9467bd", "*", "-"), ("#c5b0d5", "*", "--")]
        hf_sty = [("#1f77b4", "D"), ("#aec7e8", "h")]
        for i, (lab, rr) in enumerate(curves.items()):
            if lab in hide:
                continue
            if lab in a.arm:
                col, mk, ls_ = arm_sty[a.arm.index(lab) % len(arm_sty)]
                lw, ms, name = 2.0, 8, f"signed level set, Ariadne fine-tuned ({lab})"
            elif lab.startswith("height field Ariadne"):
                col, mk = hf_sty[[x for x in curves if x.startswith("height field Ariadne")].index(lab) % 2]
                ls_, lw, ms, name = "-", 1.4, 6, lab
            else:
                col, mk, ls_ = sty.get(lab, ("#7f7f7f", "o", "-"))
                lw, ms = 1.2, 5
                name = {"zeroshot": "signed level set, Ariadne zero-shot", "signed exact": "signed level set, exact field",
                        "unsigned exact": "route A unsigned, exact field"}.get(lab, lab)
            ax.plot([r["bits_per_point"] for r in rr], [r["accuracy"]["mean"] for r in rr], mk + ls_, color=col, ms=ms,
                    lw=lw, label=rename.get(lab, name))
            for r in rr:
                if lab in a.arm or lab == "zeroshot":
                    ax.annotate(f"n{r['n_max']}", (r["bits_per_point"], r["accuracy"]["mean"]), fontsize=6.5, color=col,
                                xytext=(3, 3), textcoords="offset points")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("bits per true point"); ax.set_ylabel("accuracy: decoded -> true surface (spacings)")
        ax.set_title(NAME.get(ds, ds) + f" (test {run.rsplit('_', 1)[1]})", fontsize=11)
        ax.grid(alpha=0.3, which="both")
        # table
        md.append(f"\n## {NAME.get(ds, ds)} (test {run.rsplit('_', 1)[1]})\n")
        md.append("| method | leaves | bits/pt | accuracy | completeness | missed | relL1 at carriers |")
        md.append("|---|---:|---:|---:|---:|---:|---:|")
        for lab, rr in curves.items():
            if lab.startswith("level-set lattice") or lab.startswith("height field floor"):
                continue
            for r in rr:
                mf = r.get("missed_frac")
                md.append(f"| {lab} | {r.get('n_max', '-')} | {r['bits_per_point']:.2f} | {r['accuracy']['mean']:.3f} | "
                          f"{fmt(r.get('completeness'))} | {'-' if mf is None else f'{100 * mf:.2f}%'} | "
                          f"{'-' if r.get('relL1') is None else format(r['relL1'], '.1f') + '%'} |")
        refs = ([x for x in curves if x.startswith("height field Ariadne")] + ["height field floor (exact 3x3)",
                "route A ft (own decoder)", "route A ft (dense)"] + [f"{c} (unsigned control)" for c in a.control])
        for lab in a.arm:
            if lab not in curves:
                continue
            md.append(f"\n{lab} against the others at the same bits per point (ratio = {lab} / other; < 1: {lab} better):\n")
            md.append("| leaves | bits/pt | " + " | ".join(refs + ["strongest G-PCC"]) + " |")
            md.append("|---|---:|" + "---:|" * (len(refs) + 1))
            for r in curves[lab]:
                b, acc = r["bits_per_point"], r["accuracy"]["mean"]
                cells = []
                for ref in refs:
                    rr = curves.get(ref, [])
                    v = at_rate([x["bits_per_point"] for x in rr], [x["accuracy"]["mean"] for x in rr], b)
                    cells.append("-" if v is None else f"{v:.3f} ({acc / v:.2f}x)")
                v = at_rate(gb, g_best, b)
                cells.append("-" if v is None else f"{v:.3f} ({acc / v:.2f}x)")
                md.append(f"| {r['n_max']} | {b:.2f} | " + " | ".join(cells) + " |")
    hs, ls2 = [], []
    for ax in axs[0]:
        for h_, l_ in zip(*ax.get_legend_handles_labels()):
            if l_ not in ls2:
                hs.append(h_); ls2.append(l_)
    fig.legend(hs, ls2, loc="lower center", ncol=2 if len(runs) == 1 else 3, fontsize=8, frameon=False)
    fig.suptitle(a.title, fontsize=11)
    fig.tight_layout(rect=(0, 0.24 if len(runs) == 1 else 0.2, 1, 0.96))
    fig.savefig(out / "levelset_ft_rd.png")
    (out / "summary_table.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"wrote {out / 'levelset_ft_rd.png'}, {out / 'summary_table.md'}")


if __name__ == "__main__":
    main()
