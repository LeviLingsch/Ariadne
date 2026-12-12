#!/usr/bin/env python
"""Summary of the height-field floor study (scripts/joint/heightfield_geometry.py): rate-distortion plot and table.

Per item, accuracy (decoded geometry -> true surface, point-to-plane with the source-mesh normals, median spacings)
against bits per true point for
  G-PCC octree (raw voxel centres) and G-PCC + MLS (decoder-side projection onto local planes, no bits); the
    "strongest G-PCC" at a rate is the better of the two at each depth, log-log interpolated;
  the height-field representation: bilinear 3 x 3 with exact coefficients (FLOOR, an upper bound on what a token
    could achieve) and bilinear 2 x 2 with its 4 corner heights quantised into one 23-bit token (NAIVE, no learning;
    what a learned token must beat); normals 8 bits, domain boxes only for split patches;
  fine-tuned Ariadne routes A and B (G-PCC-coded sites), re-scored with source normals (for reference);
  opt-in (--ariadne LABEL=DIR, repeatable): the height field coded by Ariadne, one 23-bit token per patch
    (scripts/joint/heightfield_ariadne.py rows in DIR/<run>.json, graph --ariadne-graph), at the naive token's rate.

  python scripts/joint/heightfield_summary.py --dir $SCRATCH/ariadne/heightfield \
      --ref $SCRATCH/ariadne/geometry_codec_ft_srcnormals/geo --out renders/heightfield_geometry
  [--ariadne zero-shot=$SCRATCH/ariadne/heightfield_ariadne/zs --ariadne fine-tuned=... --name heightfield_ariadne_rd]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

NAME = {"nasa_crm": "NASA CRM", "drivaernet": "DrivAerNet++", "superwing": "SuperWing"}


def at_rate(b, e, x):
    b, e = np.asarray(b), np.asarray(e)
    o = np.argsort(b)
    b, e = b[o], e[o]
    if len(b) < 2 or x < b[0] or x > b[-1]:
        return None
    return float(np.exp(np.interp(np.log(x), np.log(b), np.log(e))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--ref", required=True, help="fine-tuned Ariadne results scored with source normals")
    ap.add_argument("--runs", default="superwing_507,drivaernet_76,nasa_crm_22")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ariadne", action="append", default=[], metavar="LABEL=DIR",
                    help="opt-in: height field coded by Ariadne (heightfield_ariadne.py output dir), repeatable")
    ap.add_argument("--ariadne-graph", default="3d", help="which patch-graph variant of the Ariadne rows to show")
    ap.add_argument("--name", default=None, help="output names <name>.png / <name>_table.md (default heightfield_rd.png "
                                                  "/ summary_table.md)")
    a = ap.parse_args()
    ari = [tuple(x.split("=", 1)) for x in a.ariadne]
    ari_style = [("#d62728", "P"), ("#e377c2", "*"), ("#17becf", "v"), ("#bcbd22", "^")]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d, ref, out = Path(a.dir), Path(a.ref), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = a.runs.split(",")
    fig, axs = plt.subplots(1, len(runs), figsize=(5.6 * len(runs), 4.9), dpi=130, squeeze=False)
    md = ["# Height-field geometry representation: floors vs G-PCC (16 Oct 2026)\n",
          "Accuracy = decoded geometry -> true surface (point-to-plane, source-mesh normals), mean, in median point "
          "spacings. Strongest G-PCC = the better of raw octree and octree + decoder-side MLS projection at each depth, "
          "log-log interpolated at the same bits per point. Height field: 8-bit normals, domain boxes only for split "
          "patches. FLOOR = bilinear 3 x 3 with exact coefficients; NAIVE TOKEN = bilinear 2 x 2 with 4 corner heights "
          "uniformly quantised into 23 bits (no learning).\n"]
    for c, run in enumerate(runs):
        ds = run.rsplit("_", 1)[0]
        main_ = json.loads((d / f"main_{run}" / f"{run}.json").read_text())
        gp = [r for r in json.loads((d / f"gpcc_{run}" / f"{run}.json").read_text())["rows"]
              if r["model"] == "G-PCC + MLS"]
        rows = [r for r in main_["rows"] if r["qbits"] == 8 and r["domain"] == "split"]
        gb = [r["bits_per_point"] for r in gp]
        g_raw = [r["accuracy_raw"] for r in gp]
        g_best = [min(r["accuracy_raw"], r["accuracy"]) for r in gp]
        aj = json.loads((ref / f"{run}.json").read_text())
        ar = {r["tag"]: r for r in aj["rows"]}
        cp = ref / f"{run}_codecs.json"
        if cp.exists():
            ar.update({r["tag"]: r for r in json.loads(cp.read_text())["rows"]})
        ax = axs[0][c]
        ax.plot(gb, g_raw, "o--", color="#ff7f0e", ms=3.5, lw=1.0, alpha=0.6, label="G-PCC octree (raw)")
        ax.plot(gb, g_best, "o-", color="#ff7f0e", ms=4, lw=1.4, label="G-PCC + MLS (strongest G-PCC)")
        for r in gp:
            ax.annotate(str(r["depth"]), (r["bits_per_point"], min(r["accuracy_raw"], r["accuracy"])), fontsize=6.5,
                        color="#ff7f0e", xytext=(2, 3), textcoords="offset points")
        for model, col, lab, mk in (("bilinear3", "#1f77b4", "height field, exact 3x3 (floor)", "s"),
                                    ("bilinear2q", "#2ca02c", "height field, naive 23-bit token", "D")):
            rr = sorted([r for r in rows if r["model"] == model], key=lambda r: r["bits_per_point"])
            ax.plot([r["bits_per_point"] for r in rr], [r["accuracy"]["mean"] for r in rr], mk + "-", color=col, ms=5,
                    lw=1.4, label=lab)
            for r in rr:
                ax.annotate(f"n{r['n_max']}", (r["bits_per_point"], r["accuracy"]["mean"]), fontsize=6.5, color=col,
                            xytext=(3, -9), textcoords="offset points")
        arows = []
        for k, (lab, adir) in enumerate(ari):
            js = Path(adir) / f"{run}.json"
            if not js.exists():
                continue
            rr = sorted([r for r in json.loads(js.read_text())["rows"] if r["model"] == "ariadne"
                         and r.get("graph") == a.ariadne_graph], key=lambda r: r["bits_per_point"])
            col, mk = ari_style[k % len(ari_style)]
            ax.plot([r["bits_per_point"] for r in rr], [r["accuracy"]["mean"] for r in rr], mk + "-", color=col, ms=7,
                    lw=1.6, label=f"height field, Ariadne token ({lab})", zorder=4)
            for r in rr:
                ax.annotate(f"n{r['n_max']}", (r["bits_per_point"], r["accuracy"]["mean"]), fontsize=6.5, color=col,
                            xytext=(3, 4), textcoords="offset points")
            arows += [(lab, r) for r in rr]
        for pre, col, lab in (("A", "#9467bd", "fine-tuned Ariadne A"), ("Bg", "#8c564b", "fine-tuned Ariadne B")):
            rr = [x for t, x in ar.items() if re.fullmatch(pre + r"\d+(n64)?", t)]
            ax.scatter([x["bits_per_point"] for x in rr], [x["accuracy_D2"]["mean"] for x in rr], s=22, color=col,
                       marker="x", label=lab, zorder=3)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("bits per true point")
        ax.set_ylabel("accuracy: decoded -> true surface (spacings)")
        ax.set_title(f"{NAME.get(ds, ds)} ({main_['n_points']:,} points)", fontsize=11)
        ax.grid(alpha=0.3, which="both")
        md.append(f"\n## {NAME.get(ds, ds)} (test {run.rsplit('_', 1)[1]}, {main_['n_points']:,} points)\n")
        md.append("| patches | bits/pt | split leaves | FLOOR accuracy | NAIVE-token accuracy | NAIVE height err | "
                  "NAIVE completeness | strongest G-PCC @ rate | raw G-PCC @ rate | NAIVE / strongest G-PCC |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for nm in (64, 32, 16):
            f = next((r for r in rows if r["model"] == "bilinear3" and r["n_max"] == nm), None)
            q = next((r for r in rows if r["model"] == "bilinear2q" and r["n_max"] == nm), None)
            if f is None or q is None:
                continue
            b = q["bits_per_point"]
            gs, gr = at_rate(gb, g_best, b), at_rate(gb, g_raw, b)
            fmt = lambda v: "-" if v is None else f"{v:.3f}"      # noqa: E731
            md.append(f"| {nm} points | {b:.2f} | {q['split_leaves']:,} of {q['leaves']:,} | {f['accuracy']['mean']:.3f} | "
                      f"{q['accuracy']['mean']:.3f} | {q['height_err']['mean']:.3f} | {q['completeness']:.3f} | "
                      f"{fmt(gs)} | {fmt(gr)} | {'-' if gs is None else format(q['accuracy']['mean'] / gs, '.2f')} |")
        if arows:
            md.append(f"\nHeight field coded by Ariadne (one 23-bit token per patch, patch graph {a.ariadne_graph}; same "
                      "bits per point as the naive token):\n")
            md.append("| patches | Ariadne | bits/pt | height err | accuracy | spurious | completeness | NAIVE accuracy | "
                      "FLOOR accuracy | strongest G-PCC @ rate | Ariadne / strongest G-PCC | Ariadne / NAIVE |")
            md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for lab, r in sorted(arows, key=lambda x: (-x[1]["n_max"], x[0])):
                nm, acc = r["n_max"], r["accuracy"]["mean"]
                f = next((x for x in rows if x["model"] == "bilinear3" and x["n_max"] == nm), None)
                q = next((x for x in rows if x["model"] == "bilinear2q" and x["n_max"] == nm), None)
                gs = at_rate(gb, g_best, r["bits_per_point"])
                fmt = lambda v: "-" if v is None else f"{v:.3f}"      # noqa: E731
                md.append(f"| {nm} points | {lab} | {r['bits_per_point']:.2f} | {r['height_err']['mean']:.3f} | "
                          f"{acc:.3f} | {100 * r['spurious_frac']:.2f}% | {r['completeness']:.3f} | "
                          f"{fmt(q and q['accuracy']['mean'])} | {fmt(f and f['accuracy']['mean'])} | {fmt(gs)} | "
                          f"{'-' if gs is None else format(acc / gs, '.2f')} | "
                          f"{'-' if q is None else format(acc / q['accuracy']['mean'], '.2f')} |")
        best = sorted([x for t, x in ar.items() if re.fullmatch(r"(A\d+|Bg\d+(n64)?)", t)],
                      key=lambda x: x["bits_per_point"])
        md.append("\nFine-tuned Ariadne (source normals) for reference: " + ", ".join(
            f"{x['tag']} {x['bits_per_point']:.2f} b/pt -> {x['accuracy_D2']['mean']:.3f}" for x in best))
    if ari:                                   # more series: one legend below the panels
        h, l = axs[0][0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, frameon=False)
        fig.tight_layout(rect=(0, 0.12, 1, 1))
    else:
        axs[0][0].legend(fontsize=7, loc="lower left")
        fig.tight_layout()
    png = out / (f"{a.name}.png" if a.name else "heightfield_rd.png")
    fig.savefig(png, dpi=130, facecolor="white")
    (out / (f"{a.name}_table.md" if a.name else "summary_table.md")).write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print("wrote", png)


if __name__ == "__main__":
    main()
