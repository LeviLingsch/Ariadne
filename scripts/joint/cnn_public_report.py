#!/usr/bin/env python
"""Table, figure and numbers of the matched CNN baselines on public data only (26 Oct 2026).

Input: summary.json of `cnn_matched_eval.py select --out renders/cnn_matched_public --ariadne-eval
renders/joint_eval_public/Ariadne_public_fields_geo` (one row per registry dataset: the CNN route chosen as before,
its rel-L1 / rel-L2 / LSD on the full test split, the route's interpolation-only floor, and Ariadne's numbers on the
same split). Outputs, in --out:
  table.md          per-dataset table (markdown): tokens, CNN route, rel-L1 / rel-L2 / LSD of Ariadne and the CNN
  table.tex         the same as a LaTeX tabular in the layout of the report's tab:cnn-matched (lower value bold)
  table_rows.tex    only the body rows of table.tex (with the per-type group rows), to paste into another tabular
  summary_by_type.png / .pdf   per-dataset bars grouped by data type (log rel-L1), the interpolation floor of the
                    off-grid routes, held-out datasets hatched, per type the geometric-mean error ratio CNN / Ariadne
  numbers.json      win counts per metric, per-type ratios, the interpolation floors against Ariadne

  python scripts/joint/cnn_public_report.py [--summary renders/cnn_matched_public/summary.json] \\
      [--out renders/cnn_matched_public]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
ORDER = {   # type -> datasets, training ones first, held-out ones last (registry.yaml groups)
    "grid2d": ["riemann2d", "ieu2d_gauss", "awa2d_layer", "pdebench_cns2d", "alc2d_sin"],
    "grid3d": ["shear3d", "gencfd_tg3d", "gencfd_cloudshock3d", "well_tgc64", "well_mhd64"],
    "mesh2d": ["awa2d_csin", "gaot_naca2412", "olbc_sqh_linear", "olbc_sqh_rubber", "airfrans", "hea2d_lsin"],
    "surface3d": ["nasa_crm", "drivaernet", "superwing", "emmi_wing_surf", "hiliftaeroml_surf", "shift_crash",
                  "drivaerml_surf", "shift_pump"],
    "volume3d": ["emmi_wing_vol", "hiliftaeroml_vol", "superwing_vol", "drivaerml_vol"],
}
TYPE_LABEL = {"grid2d": "2D grids", "grid3d": "3D grids", "mesh2d": "2D meshes and point clouds",
              "surface3d": "3D surfaces", "volume3d": "3D volume point clouds"}
NAME = {    # as scripts/joint/latent_settings_figure.py
    "riemann2d": "RiemannCurved", "ieu2d_gauss": "IEU Gauss", "awa2d_layer": "Acoustic, layered",
    "pdebench_cns2d": "PDEBench CNS", "alc2d_sin": "Allen--Cahn",
    "shear3d": "Cylindrical shear", "gencfd_tg3d": "Taylor--Green (GenCFD)", "gencfd_cloudshock3d": "Cloud--shock",
    "well_tgc64": "The Well, gravity cooling", "well_mhd64": "The Well MHD",
    "awa2d_csin": "Acoustic, disk", "hea2d_lsin": "Heat, L-domain", "gaot_naca2412": "NACA 2412 (GAOT)",
    "olbc_sqh_linear": "Elasticity, linear", "olbc_sqh_rubber": "Elasticity, rubber", "airfrans": "AirfRANS",
    "nasa_crm": "NASA CRM", "drivaernet": "DrivAerNet++", "superwing": "SuperWing",
    "emmi_wing_surf": "Emmi-Wing surface", "hiliftaeroml_surf": "HiLiftAeroML surface", "shift_crash": "SHIFT crash",
    "shift_pump": "SHIFT pump", "drivaerml_surf": "DrivAerML surface",
    "emmi_wing_vol": "Emmi-Wing volume", "hiliftaeroml_vol": "HiLiftAeroML volume", "superwing_vol": "SuperWing volume",
    "drivaerml_vol": "DrivAerML volume",
}
CNN_TEX = {"p2d": "2D", "conv2x": "3D 2x", "conv4x": "3D 4x"}
CNN_LONG = {"p2d": "2D Phaedra", "conv2x": "3D Phaedra 2x", "conv4x": "3D Phaedra 4x"}
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#222222", "#6b6b6b", "#e6e6e6"   # dataviz palette slots 1-2


def plain(s):
    return s.replace("--", "–")


def fmt(v, nd=2):
    """nd decimals (3 below 1, so that close values below 1 stay distinguishable), 1 decimal from 100."""
    if v is None:
        return "--"
    return f"{v:.{max(nd, 3) if abs(v) < 1 else nd}f}" if abs(v) < 100 else f"{v:.1f}"


def tex_pair(a, c, nd=2):
    """Ariadne cell, CNN cell; the lower one bold when both exist."""
    if a is None or c is None:
        return fmt(a, nd), fmt(c, nd)
    fa, fc = fmt(a, nd), fmt(c, nd)
    return (rf"\textbf{{{fa}}}", fc) if a < c else ((fa, rf"\textbf{{{fc}}}") if c < a else (fa, fc))


def ordered(rows):
    out = []
    for typ, names in ORDER.items():
        for n in names:
            if n in rows:
                out.append(rows[n])
    return out


def table_tex(rows):
    head = [r"\begin{tabular}{lrlccccccc}", r"\toprule",
            r" & & & \multicolumn{3}{c}{rel-$L^1$ (\%)} & \multicolumn{2}{c}{rel-$L^2$ (\%)} & \multicolumn{2}{c}{LSD} \\",
            r"\cmidrule(lr){4-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}",
            r"dataset & tokens & CNN & Ariadne & CNN & interp. & Ariadne & CNN & Ariadne & CNN \\", r"\midrule"]
    body = []
    for typ, names in ORDER.items():
        rs = [rows[n] for n in names if n in rows]
        if not rs:
            continue
        body.append(rf"\multicolumn{{10}}{{l}}{{\emph{{{TYPE_LABEL[typ]}}}}} \\")
        for r in rs:
            held = r["role"] == "heldout"
            l1 = tex_pair(r["ariadne_relL1"], r["relL1"])
            l2 = tex_pair(r["ariadne_relL2"], r["relL2"])
            lsd = tex_pair(r["ariadne_lsd"], r["lsd"], 3) if typ in ("grid2d", "grid3d") else ("--", "--")
            cnn = CNN_TEX[r["route"]] + ("" if r["cnn_trained_on_dataset"] else r"$^{\circ}$")
            tok = f"{round(r['ariadne_tokens']):,}" if r.get("ariadne_tokens") else "--"
            body.append(f"{NAME[r['dataset']]}{'$^{*}$' if held else ''} & {tok} & {cnn} & {l1[0]} & {l1[1]} & "
                        f"{fmt(r['interp_relL1'])} & {l2[0]} & {l2[1]} & {lsd[0]} & {lsd[1]} \\\\")
    foot = [r"\bottomrule",
            r"\multicolumn{10}{l}{\footnotesize $^{*}$held out from Ariadne's training;\ $^{\circ}$not in the CNN's "
            r"training data.} \\", r"\end{tabular}"]
    return "\n".join(head + body + foot) + "\n", "\n".join(body) + "\n"


def table_md(rows):
    lines = ["| dataset | type | tokens | CNN | rel-L1 Ariadne | rel-L1 CNN | interp. floor | CNN / Ariadne | "
             "rel-L2 Ariadne | rel-L2 CNN | LSD Ariadne | LSD CNN | CNN tokens / Ariadne |",
             "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in ordered(rows):
        typ = r["type"]
        grid = typ in ("grid2d", "grid3d")

        def b(a, c, nd=2):       # markdown: the lower one bold
            fa, fc = fmt(a, nd), fmt(c, nd)
            if a is None or c is None:
                return fa, fc
            return (f"**{fa}**", fc) if a < c else ((fa, f"**{fc}**") if c < a else (fa, fc))
        l1, l2 = b(r["ariadne_relL1"], r["relL1"]), b(r["ariadne_relL2"], r["relL2"])
        lsd = b(r["ariadne_lsd"], r["lsd"], 3) if grid else ("--", "--")
        held = r["role"] == "heldout"
        cnn = CNN_LONG[r["route"]] + ("" if r["cnn_trained_on_dataset"] else " °")
        ratio = r["relL1"] / r["ariadne_relL1"]
        tr = (f"{r['tokens_ratio']:.3f}" if abs(r["tokens_ratio_max"] - r["tokens_ratio_min"]) < 1e-9
              else f"{r['tokens_ratio']:.3f} ({r['tokens_ratio_min']:.3f}-{r['tokens_ratio_max']:.3f})")
        lines.append(f"| {plain(NAME[r['dataset']])}{' *' if held else ''} | {typ} | {round(r['ariadne_tokens']):,} | "
                     f"{cnn} | {l1[0]} | {l1[1]} | {fmt(r['interp_relL1'])} | {ratio:.2f} | {l2[0]} | {l2[1]} | "
                     f"{lsd[0]} | {lsd[1]} | {tr} |")
    lines.append("")
    lines.append("\\* held out from Ariadne's training; ° not in the CNN's training data. Errors in %, mean over the "
                 "dynamic fields of the per-field error pooled over all points and items of the full test split; "
                 "LSD only on grids. Bold: the lower of Ariadne and the CNN.")
    return "\n".join(lines) + "\n"


def numbers(rows, choice):
    rs = ordered(rows)
    out = dict(n_datasets=len(rs), choice=choice, wins={}, per_type={})
    for m, a, c in (("relL1", "ariadne_relL1", "relL1"), ("relL2", "ariadne_relL2", "relL2"),
                    ("lsd", "ariadne_lsd", "lsd")):
        both = [r for r in rs if r.get(a) is not None and r.get(c) is not None]
        out["wins"][m] = dict(ariadne=sum(r[a] < r[c] for r in both), cnn=sum(r[c] < r[a] for r in both),
                              n=len(both), cnn_wins=[r["dataset"] for r in both if r[c] < r[a]])
    both12 = [r for r in rs if r["ariadne_relL1"] < r["relL1"] and r["ariadne_relL2"] < r["relL2"]]
    out["wins"]["relL1_and_relL2_ariadne"] = len(both12)
    for typ in ORDER:
        g = [r for r in rs if r["type"] == typ]
        if not g:
            continue
        ratio = np.array([r["relL1"] / r["ariadne_relL1"] for r in g])
        d = dict(route=sorted({r["route"] for r in g}), n=len(g), geo_ratio_relL1=float(np.exp(np.log(ratio).mean())),
                 min_ratio=float(ratio.min()), max_ratio=float(ratio.max()),
                 ratios={r["dataset"]: float(r["relL1"] / r["ariadne_relL1"]) for r in g})
        fl = [r for r in g if r.get("interp_relL1") is not None]
        if fl:
            d["interp_floor_above_ariadne"] = sum(r["interp_relL1"] > r["ariadne_relL1"] for r in fl)
            d["interp_share_of_cnn_error"] = {r["dataset"]: float(r["interp_relL1"] / r["relL1"]) for r in fl}
        out["per_type"][typ] = d
    return out


def figure(rows, nums, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    plt.rcParams["hatch.color"] = "#ffffff"
    plt.rcParams["hatch.linewidth"] = 0.7
    fig, ax = plt.subplots(figsize=(16, 5.0))
    x, ticks, labels, groups, vals = 0.0, [], [], [], []
    w = 0.38
    for typ, names in ORDER.items():
        x0, routes = x, set()
        for n in names:
            r = rows.get(n)
            if r is None:
                continue
            held = r["role"] == "heldout"
            hatch = "////" if held else None
            ax.bar(x - w / 2 - 0.01, r["ariadne_relL1"], w, color=BLUE, hatch=hatch, edgecolor="white", linewidth=0.8)
            ax.bar(x + w / 2 + 0.01, r["relL1"], w, color=ORANGE, hatch=hatch, edgecolor="white", linewidth=0.8)
            vals += [r["ariadne_relL1"], r["relL1"]]
            if r.get("interp_relL1") is not None:
                ax.plot([x + 0.03, x + w], [r["interp_relL1"]] * 2, color=INK, lw=1.6, solid_capstyle="butt")
                vals.append(r["interp_relL1"])
            ticks.append(x)
            labels.append(plain(NAME[n]) + ("*" if held else ""))
            routes.add(r["route"])
            x += 1
        if x == x0:
            continue
        cnn = " / ".join(CNN_LONG[c] for c in sorted(routes)) + (" on tiles" if typ == "mesh2d" else "")
        groups.append((x0, x - 1, typ, cnn))
        x += 0.6
    lo, hi = min(vals) / 1.6, max(vals) * 9
    ax.set_yscale("log")
    ax.set_ylim(lo, hi)
    ax.set_xlim(-0.7, x - 0.9)
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, fontsize=7.6, color=INK, rotation=35, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="x", length=0, pad=3)
    ax.tick_params(axis="y", labelsize=8, colors=INK)
    ax.set_ylabel("relative $L^1$ error (%), mean over fields", fontsize=9, color=INK)
    ax.grid(axis="y", which="major", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    for g0, g1, typ, cnn in groups:
        gr = nums["per_type"][typ]["geo_ratio_relL1"]
        ax.text((g0 + g1) / 2, hi / 1.15, f"{TYPE_LABEL[typ]}\nCNN: {cnn}\ngeo-mean CNN / Ariadne: {gr:.2f}×",
                ha="center", va="top", fontsize=7.8, color=MUTED, linespacing=1.3)
        if g0 > 0:
            ax.axvline(g0 - 0.8, color="#d0d0d0", lw=0.8)
    handles = [Patch(color=BLUE, label="Ariadne (23.00 bits per token)"),
               Patch(color=ORANGE, label="Phaedra CNN trained on Ariadne's public grid data (23.08 bits per token)"),
               Line2D([0], [0], color=INK, lw=1.6, label="interpolation only (CNN routes off the grid)"),
               Patch(facecolor="#8c8c8c", hatch="////", edgecolor="white", label="held out from Ariadne's training (*)")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 1.12), ncol=4, fontsize=7.6, frameon=False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"summary_by_type.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", default=str(REPO / "renders" / "cnn_matched_public" / "summary.json"))
    ap.add_argument("--out", default=str(REPO / "renders" / "cnn_matched_public"))
    a = ap.parse_args()
    s = json.loads(Path(a.summary).read_text())
    rows = {r["dataset"]: r for r in s["rows"]}
    missing = [n for names in ORDER.values() for n in names if n not in rows]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    full, body = table_tex(rows)
    (out / "table.tex").write_text(full)
    (out / "table_rows.tex").write_text(body)
    (out / "table.md").write_text(table_md(rows))
    nums = numbers(rows, s.get("choice"))
    nums["missing"] = missing
    (out / "numbers.json").write_text(json.dumps(nums, indent=1))
    figure(rows, nums, out)
    w = nums["wins"]
    print(f"{len(rows)} datasets (missing: {missing or 'none'}); Ariadne lower rel-L1 on {w['relL1']['ariadne']}/"
          f"{w['relL1']['n']}, rel-L2 {w['relL2']['ariadne']}/{w['relL2']['n']}, LSD {w['lsd']['ariadne']}/{w['lsd']['n']}"
          f"; CNN lower rel-L1 on {w['relL1']['cnn_wins']}")
    for typ, d in nums["per_type"].items():
        print(f"  {typ:9s} {d['route']} CNN/Ariadne rel-L1 geo {d['geo_ratio_relL1']:.2f} "
              f"({d['min_ratio']:.2f}-{d['max_ratio']:.2f})")


if __name__ == "__main__":
    main()
