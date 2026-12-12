#!/usr/bin/env python
"""The INR comparison of the Ariadne paper (4 Nov 2026): per-sample neural fields (SIREN as in COIN, and a meta-learned
INR) against Ariadne pre-trained, fine-tuned per dataset and with optimized tokens, at the same bits per point and field.

Reads renders/inr_baseline/summary.json (written by scripts/joint/inr_baseline.py) and reuses that script's selection
helpers (SIREN's best variant and step budget, the fine-tuned model's optimized-token budgets), so every number matches
renders/inr_baseline/table_opt_ft.md. All codecs are scored on the same items: every test item of the 2D sets, 8 of the
3D grids, surfaces and volumes (the items of the fine-tuned model's optimized-token runs). Encoding times are per sample
on one RTX 4090; Ariadne's include the CPU geometry of a new sample (leaf tree, partition-of-unity pairs).

  collect(path)      -> rows, one per dataset, in the paper's dataset order
  macros(rows)       -> {name: value} for paper/numbers.tex (scripts/joint/paper_tables.py --inr)
  table_tex(rows)    -> paper/tables/inr.tex (scripts/joint/paper_tables.py --inr)
  figure(rows, out)  -> the main-text figure

  python scripts/joint/inr_paper.py [--summary renders/inr_baseline/summary.json] \
      [--figure report/figures/inr_amortization.pdf] [--print]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TYPES = ["grid2d", "grid3d", "mesh2d", "surface3d", "volume3d"]
TYPE_LABEL = {"grid2d": "2D grid", "grid3d": "3D grid", "mesh2d": "2D mesh", "surface3d": "surface",
              "volume3d": "volume"}
TYPE_COLOR = {"grid2d": "#2a78d6", "grid3d": "#eb6834", "mesh2d": "#1baf7a", "surface3d": "#eda100",
              "volume3d": "#e87ba4"}          # categorical slots 1-5 of the dataviz reference palette, fixed order
TAG = {"alc2d_sin": "AllenCahn", "well_mhd64": "MHD", "hea2d_lsin": "Heat", "shift_pump": "Pump",
       "drivaerml_vol": "DrivAerMLVol", "riemann2d": "Riemann", "pdebench_cns2d": "CNS", "shear3d": "Shear",
       "gaot_naca2412": "NACA", "awa2d_csin": "Acoustic", "drivaernet": "DrivAerNet", "emmi_wing_vol": "EmmiVol",
       # the sharp-transition extension (5 Nov): six unseen PDEgym 2D sets, three 3D grids, three surfaces
       "zs_ce_rm": "CERM", "zs_ce_rpui": "CERPUI", "zs_gce_rt": "GCERT", "zs_ce_kh": "CEKH", "zs_ce_rp": "CERP",
       "zs_ce_gauss": "CEGauss", "gencfd_cloudshock3d": "CloudShock", "well_tgc64": "TGC", "gencfd_tg3d": "TG",
       "nasa_crm": "CRM", "superwing": "SuperWing", "shift_crash": "Crash"}
SHARP = ("zs_ce_rm", "zs_ce_rpui", "zs_gce_rt", "zs_ce_kh", "zs_ce_rp", "zs_ce_gauss", "gencfd_cloudshock3d",
         "well_tgc64", "gencfd_tg3d", "nasa_crm", "superwing", "shift_crash")   # chosen for sharp features (+ control)
EXTRA_ORDER = ("zs_ce_rp", "zs_ce_rpui", "zs_ce_rm", "zs_ce_kh", "zs_gce_rt", "zs_ce_gauss")  # not in LS.ORDER
LABEL = {"zs_ce_rm": "CE-RM", "zs_ce_rpui": "CE-RPUI", "zs_gce_rt": "GCE-RT", "zs_ce_kh": "CE-KH",
         "zs_ce_rp": "CE-RP", "zs_ce_gauss": "CE-Gauss", "gaot_naca2412": "NACA 2412", "awa2d_csin": "Acoustic, disk",
         "well_tgc64": "The Well, gravity cooling"}
BETA_CUT = 2.5          # effective spectral slope separating rough from smooth fields (renders/inr_baseline/sharpness.md)
BETA_LABEL = {"gaot_naca2412": ("NACA 2412", (4, 0, "left")), "superwing": ("SuperWing", (4, 0, "left")),
              "pdebench_cns2d": ("PDEBench CNS", (-4, 0, "right")), "hea2d_lsin": ("heat", (4, 0, "left")),
              "zs_gce_rt": ("Rayleigh–Taylor", (0, 6, "center")), "alc2d_sin": ("Allen–Cahn", (3, 5, "left")),
              "shift_pump": ("pump", (4, 0, "left"))}
TIE = 0.03              # errors within 3 % of each other count as level in the win/tie/loss splits
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
OPT_LABEL = {"sweep": "1 sweep", "sweep3": "3 sweeps", "a50": "50 annealing steps", "a200s": "200 annealing steps + 1 sweep"}


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


IB = load_module("inr_baseline", HERE / "inr_baseline.py")
LS = load_module("latent_settings_figure", HERE / "latent_settings_figure.py")
ARGS = SimpleNamespace(siren_tag="main", timing_tag="timing", meta_tag="main", meta_tag2="main2", meta_bits=6)


def collect(path):
    """One row per dataset of the INR study, on the paired items."""
    summary = json.loads(Path(path).read_text())
    sharp = Path(path).with_name("sharpness.json")
    beta = {k: v["beta_eff"] for k, v in json.loads(sharp.read_text()).items()} if sharp.exists() else {}
    rows = []
    for typ in TYPES:
        names = list(LS.ORDER[typ]) + [n for n in EXTRA_ORDER if summary["datasets"].get(n, {}).get("type") == typ]
        for name in names:
            D = summary["datasets"].get(name)
            if not D or not D.get("paired"):
                continue
            mr = D["main_rate"]
            P = dict(D["paired"], main_rate=mr)
            g = P["t_geometry"]
            best, lab, cur = IB.siren_best(P, ARGS)
            pre, ft = P["ariadne"]["pre"], P["ariadne"]["ft"]
            F = IB.ft_points(P)                                       # (time, error, label), sorted by time
            opt = [p for p in F if p[2] != "tokens"]
            bo = min(opt, key=lambda p: p[1])
            front, m = [], float("inf")
            for p in F:                                               # best so far against encoding time
                if p[1] < m:
                    front.append(p)
                    m = p[1]
            curve = sorted((v["t_encode"], v["mean_relL1"], int(S)) for S, v in cur.items()
                           if v.get("t_encode") and v.get("mean_relL1"))
            coin = IB.best_budget(IB.siren_curve(P, ARGS, "fp16", "fp16").get(mr, {}))  # plain COIN: fp16, bbox
            # decoding per point and the meta-learned INR come from the full test items (no paired runs)
            Df = dict(D, main_rate=mr)
            bf, _, _ = IB.siren_best(Df, ARGS)
            pf = D["ariadne"]["pre"][mr]
            meta = None
            mm = IB.meta_curves(D, ARGS)[0] if D.get("meta") else []
            if mm:
                kb = min(mm, key=lambda p: abs(math.log(p["bpp"] / pf["bpp"])))["k"]
                byS = IB.meta_models(D, ARGS).get(kb, {})
                pts = [v[str(ARGS.meta_bits)] for v in byS.values() if str(ARGS.meta_bits) in v]
                pts = [p for p in pts if p.get("mean_relL1") is not None]
                if pts:
                    mb = min(pts, key=lambda p: p["mean_relL1"])
                    meta = dict(err=mb["mean_relL1"], t=mb["t_encode"], k=kb, bpp=mb["bpp"])
            rows.append(dict(
                name=name, typ=typ, role=D["role"], label=LABEL.get(name, LS.NAMES.get(name, name)),
                beta=beta.get(name), sharp=name in SHARP, n_items=P["n_items"],
                all_items=P["all_items"], bpp=pre["bpp"],
                pre=(pre["t_encode"] + g, pre["mean_relL1"]), ft=(ft["t_encode"] + g, ft["mean_relL1"]),
                opt=(bo[0], bo[1], bo[2]), front=front, ft_points=F, coin=coin["mean_relL1"],
                siren=(best["t_encode"], best["mean_relL1"], best["bpp"], lab), siren_curve=curve,
                ari_to_siren=next((t for t, e, _ in F if e <= best["mean_relL1"]), None),
                siren_to_pre=IB.time_to_match(cur, pre["mean_relL1"]),
                siren_to_opt=IB.time_to_match(cur, bo[1]),
                # SIREN decoding per point: the plain fp16 (COIN) net at its best budget; every variant has the same
            # network, and the quantile-warp runs on NACA were timed batched only
            dec_ari=pf["t_decode_per_point"], dec_siren=IB.best_budget(IB.siren_curve(Df, ARGS, "fp16", "fp16")[mr])[
                "t_decode_per_point"],
                full_pre=pf["mean_relL1"], full_siren=bf["mean_relL1"], meta=meta,
                full_ft=D["ariadne"]["ft"][mr]["mean_relL1"],
                full_ft_sample=(D["ariadne"].get("ft_sample", {}).get(mr) or {}).get("mean_relL1")))
    return rows


def ttex(t):
    """Seconds -> a short LaTeX time."""
    if t is None:
        return "--"
    if t < 1:
        return (f"{t * 1e3:#.2g}".rstrip(".") + "\\,ms") if t < 0.1 else (f"{t:#.2g}" + "\\,s")
    if t < 120:
        return (f"{t:#.2g}" + "\\,s") if t < 10 else f"{t:.0f}\\,s"
    return f"{t / 60:.2g}\\,min"


def fnum(x):
    """Errors: three significant digits, trailing zeros kept."""
    return f"{x:#.3g}".rstrip(".") if x < 100 else f"{x:.0f}"


def intc(x):
    x = int(round(x, -1 if x >= 100 else 0) if x >= 100 else round(x))
    return f"{x:,}".replace(",", "{,}")


def macros(rows):
    n = len(rows)
    sp = [r["siren"][0] / r["pre"][0] for r in rows]
    short = [(r["siren_curve"][0][1] / r["pre"][1], r["siren_curve"][0][0]) for r in rows
             if r["siren"][1] < (1 - TIE) * r["pre"][1]]                      # where SIREN is clearly better
    dec = [r["dec_ari"] / r["dec_siren"] for r in rows]
    rate = [100 * (r["siren"][2] / r["bpp"] - 1) for r in rows]
    wins_pre = [r for r in rows if r["siren"][1] < (1 - TIE) * r["pre"][1]]     # SIREN clearly better than pre-trained
    M = {
        "InrCount": n, "InrHeldCount": sum(r["role"] == "heldout" for r in rows),
        "InrSirenBeatsPre": len(wins_pre),
        "InrSirenBeatsFt": sum(r["siren"][1] < r["ft"][1] for r in rows),
        "InrFtOptWins": sum(r["opt"][1] < r["siren"][1] for r in rows),
        "InrFtOptFaster": sum(r["ari_to_siren"] is not None and r["ari_to_siren"] <= r["siren"][0] for r in rows),
        "InrTokensFaster": sum(r["ft"][1] <= r["siren"][1] for r in rows),
        "InrAriTimeMin": ttex(min(r["pre"][0] for r in rows)), "InrAriTimeMax": ttex(max(r["pre"][0] for r in rows)),
        "InrSirenTimeMin": f"{min(r['siren'][0] for r in rows):.0f}",
        "InrSirenTimeMax": f"{max(r['siren'][0] for r in rows):.0f}",
        "InrSpeedupMin": intc(min(sp)), "InrSpeedupMax": intc(max(sp)),
        "InrSpeedupPointMax": intc(max(s for s, r in zip(sp, rows) if r["typ"] in ("surface3d", "volume3d"))),
        "InrShortTimeMin": f"{min(t for _, t in short):.1f}", "InrShortTimeMax": f"{max(t for _, t in short):.1f}",
        "InrShortRatioMin": f"{min(s for s, _ in short):.1f}", "InrShortRatioMax": f"{max(s for s, _ in short):.1f}",
        "InrMatchPreMin": f"{min(r['siren_to_pre'] for r in wins_pre):.1f}",
        "InrMatchPreMax": f"{max(r['siren_to_pre'] for r in wins_pre):.0f}",
        "InrMatchPreRatioMin": intc(min(r['siren_to_pre'] / r['pre'][0] for r in wins_pre)),
        "InrMatchPreRatioMax": intc(max(r['siren_to_pre'] / r['pre'][0] for r in wins_pre)),
        "InrDecodeMin": f"{min(dec):.0f}", "InrDecodeMax": f"{max(dec):.0f}",
        "InrDecAriMin": f"{1e6 * min(r['dec_ari'] for r in rows):.1f}",
        "InrDecAriMax": f"{1e6 * max(r['dec_ari'] for r in rows):.1f}",
        "InrDecSirenMin": f"{1e9 * min(r['dec_siren'] for r in rows):.0f}",
        "InrDecSirenMax": f"{1e9 * max(r['dec_siren'] for r in rows):.0f}",
        "InrRateMin": f"{min(rate):+.1f}".replace("-", "$-$"), "InrRateMax": f"{max(rate):+.1f}",
        "InrOptTimeTwoMin": ttex(min(r["opt"][0] for r in rows if r["typ"] in ("grid2d", "mesh2d"))),
        "InrOptTimeTwoMax": ttex(max(r["opt"][0] for r in rows if r["typ"] in ("grid2d", "mesh2d"))),
        "InrOptTimeThreeMin": ttex(min(r["opt"][0] for r in rows if r["typ"] in ("grid3d", "surface3d", "volume3d"))),
        "InrOptTimeThreeMax": ttex(max(r["opt"][0] for r in rows if r["typ"] in ("grid3d", "surface3d", "volume3d"))),
        "InrOptSlowMax": f"{max(r['opt'][0] / r['siren'][0] for r in rows):.0f}",
    }
    for r in rows:
        t = TAG[r["name"]]
        M[f"InrOptRatio{t}"] = f"{r['opt'][1] / r['siren'][1]:.2f}"
        M[f"InrPreRatio{t}"] = f"{r['pre'][1] / r['siren'][1]:#.2g}".rstrip(".")
        M[f"InrFtRatio{t}"] = f"{r['ft'][1] / r['siren'][1]:#.2g}".rstrip(".")
        M[f"InrFtFull{t}"] = fnum(r["full_ft"])
        if r["full_ft_sample"] is not None:
            M[f"InrFtSampleFull{t}"] = fnum(r["full_ft_sample"])
    M["InrCoinBeatsPre"] = sum(r["coin"] < r["pre"][1] for r in rows)
    M["InrSampleCount"] = sum(r["full_ft_sample"] is not None for r in rows)
    M["InrSampleNoWorse"] = sum(r["full_ft_sample"] is not None and r["full_ft_sample"] <= r["full_ft"] * 1.001
                                for r in rows)
    M["InrMetaCount"] = sum(bool(r["meta"]) for r in rows)
    M["InrMetaWorst"] = sum(r["meta"]["err"] > max(r["full_pre"], r["full_siren"]) for r in rows if r["meta"])
    # the extension and the frequency-content split (fine-tuned Ariadne vs SIREN; within TIE counts as level)
    M["InrTrainCount"] = sum(r["role"] != "heldout" for r in rows)
    M["InrSharpCount"] = sum(r["sharp"] for r in rows)
    M["InrNewHeldCount"] = sum(r["name"] in EXTRA_ORDER for r in rows)
    M["InrBetaCut"] = f"{BETA_CUT:.1f}"
    M["InrTiePct"] = f"{100 * TIE:.0f}"

    def split(sel, a="ft"):
        q = [r[a][1] / r["siren"][1] for r in sel]
        return (sum(x < 1 - TIE for x in q), sum(1 - TIE <= x <= 1 + TIE for x in q), sum(x > 1 + TIE for x in q))

    flat = [r for r in rows if r["typ"] in ("grid2d", "grid3d", "mesh2d")]
    rough = [r for r in flat if r["beta"] is not None and r["beta"] < BETA_CUT]
    smooth = [r for r in flat if r["beta"] is not None and r["beta"] >= BETA_CUT]
    point = [r for r in rows if r["typ"] in ("surface3d", "volume3d")]
    for pre, a in (("Pre", "pre"), ("Ft", "ft"), ("Opt", "opt")):
        w, t, l = split(rows, a)
        M.update({f"Inr{pre}Ari": w, f"Inr{pre}Tie": t, f"Inr{pre}Siren": l})
    for grp, sel in (("Flat", flat), ("Rough", rough), ("Smooth", smooth), ("Point", point)):
        w, t, l = split(sel)
        M.update({f"Inr{grp}Count": len(sel), f"Inr{grp}Ari": w, f"Inr{grp}Tie": t, f"Inr{grp}Siren": l})
    M["InrPointWarp"] = sum("quantile warp" in r["siren"][3] for r in point)
    M["InrBetaMin"] = f"{min(r['beta'] for r in rows if r['beta'] is not None):.1f}"
    M["InrBetaPointMax"] = f"{max(r['beta'] for r in point if r['beta'] is not None):.1f}"
    M["InrFtWinMax"] = f"{max(r['siren'][1] / r['ft'][1] for r in rows):.1f}"           # Ariadne's largest margin
    M["InrFtLossMax"] = f"{max(r['ft'][1] / r['siren'][1] for r in rows):.1f}"          # SIREN's largest margin
    M["InrOptLossMax"] = f"{max(r['opt'][1] / r['siren'][1] for r in rows):.1f}"
    me = [r["meta"] for r in rows if r["meta"]]
    M.update(InrMetaMin=fnum(min(m["err"] for m in me)), InrMetaMax=fnum(max(m["err"] for m in me)),
             InrMetaTimeMin=f"{min(m['t'] for m in me):.0f}", InrMetaTimeMax=f"{max(m['t'] for m in me):.0f}")
    return M


def table_tex(rows):
    """Appendix table: the four codecs on the paired items, error (encoding time)."""
    L = [r"\begin{tabular}{@{}l r r r c c c c r@{}}", r"\toprule",
         r" & & & & \multicolumn{3}{c}{Ariadne} & & \\ \cmidrule(lr){5-7}",
         r"Dataset & $\beta_{\mathrm{eff}}$ & items & bits/pt & pre-trained & fine-tuned & fine-tuned, opt. & SIREN & ratio \\",
         r"\midrule"]
    prev = None
    for r in rows:
        if prev is not None and r["typ"] != prev:
            L.append(r"\addlinespace[2pt]")
        prev = r["typ"]
        cells = [(r["pre"][0], r["pre"][1]), (r["ft"][0], r["ft"][1]), (r["opt"][0], r["opt"][1]),
                 (r["siren"][0], r["siren"][1])]
        lo = min(e for _, e in cells)
        txt = []
        for t, e in cells:
            s = fnum(e)
            txt.append((f"\\textbf{{{s}}}" if e == lo else s) + f" ({ttex(t)})")
        star = "$^{*}$" if r["role"] == "heldout" else ""
        be = f"{r['beta']:.2f}" if r["beta"] is not None else "--"
        L.append(f"{r['label']}{star} & {be} & {r['n_items']} & {r['bpp']:.2f} & " + " & ".join(txt)
                 + f" & {r['opt'][1] / r['siren'][1]:.2f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L) + "\n"


def figure(rows, out, width=6.3):
    """(a) error relative to SIREN's best fit against encoding time per sample, every dataset; (b) per dataset, the
    error of Ariadne's three encoders relative to SIREN's best fit."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    fs = 7.0
    plt.rcParams.update({"font.family": "sans-serif", "font.size": fs, "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
                         "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
                         "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
                         "pdf.fonttype": 42})
    W, H = width, 3.05
    left, gap, right, top, bottom, leg = 0.50, 0.62, 0.08, 0.22, 0.38, 0.34
    wa = 0.53 * (W - left - gap - right)
    wb = W - left - gap - right - wa
    ph = H - top - bottom - leg
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([left / W, (bottom + leg) / H, wa / W, ph / H])
    bx = fig.add_axes([(left + wa + gap) / W, (bottom + leg) / H, wb / W, ph / H])

    def tfmt(v, _):
        if v < 1:
            return f"{v * 1e3:g} ms"
        if v < 60:
            return f"{v:g} s"
        return f"{v / 60:g} min"

    def yfmt(v, _):
        return f"{v:g}"

    # (a)
    ax.axhline(1.0, color=MUTED, lw=0.7, ls=(0, (3, 2)), zorder=1)
    for r in rows:
        c = TYPE_COLOR[r["typ"]]
        s = r["siren"][1]
        cv = r["siren_curve"]
        ax.plot([t for t, _, _ in cv], [e / s for _, e, _ in cv], color=c, lw=0.8, ls=(0, (2.5, 1.5)), alpha=0.75,
                zorder=2)
        ax.plot(r["siren"][0], 1.0, marker="X", ms=4.5, color=c, mec="white", mew=0.4, ls="none", zorder=4)
        ax.plot(r["pre"][0], r["pre"][1] / s, marker="o", ms=3.6, mfc="white", mec=c, mew=0.9, ls="none", zorder=4)
        ft = [(t, e / s) for t, e, _ in r["front"]]
        ax.step([t for t, _ in ft], [y for _, y in ft], where="post", color=c, lw=1.2, zorder=3)
        ax.plot(ft[0][0], ft[0][1], marker="o", ms=3.6, color=c, mec="white", mew=0.4, ls="none", zorder=5)
        ax.plot(r["opt"][0], r["opt"][1] / s, marker="*", ms=7.0, color=c, mec="white", mew=0.4, ls="none", zorder=5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(0.08, 40)
    ax.yaxis.set_major_locator(FixedLocator([0.1, 0.2, 0.5, 1, 2, 5, 10, 20]))
    ax.yaxis.set_major_formatter(FuncFormatter(yfmt))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(3e-3, 2e3)
    ax.xaxis.set_major_locator(FixedLocator([0.01, 0.1, 1, 10, 60, 600]))
    ax.xaxis.set_major_formatter(FuncFormatter(tfmt))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(True, which="major", color=GRID, lw=0.5, zorder=0)
    ax.set_xlabel("encoding time per sample (RTX 4090)", labelpad=1.5)
    ax.set_ylabel("error / error of SIREN's best fit", labelpad=1.5)
    ax.set_title(f"(a) error against encoding time, {len(rows)} datasets", loc="left", fontsize=7.5, color=INK, pad=3)

    # (b) the fine-tuned model and its optimized tokens against the fields' effective spectral slope
    bx.axhline(1.0, color=MUTED, lw=0.7, ls=(0, (3, 2)), zorder=1)
    bx.axvline(BETA_CUT, color=AXIS, lw=0.7, ls=(0, (1, 1.5)), zorder=1)
    for r in rows:
        if r["beta"] is None:
            continue
        c = TYPE_COLOR[r["typ"]]
        s = r["siren"][1]
        y0, y1 = r["ft"][1] / s, r["opt"][1] / s
        bx.plot([r["beta"]] * 2, [y0, y1], color=GRID, lw=1.6, zorder=1, solid_capstyle="round")
        bx.plot(r["beta"], y0, marker="o", ms=3.6, color=c, mec="white", mew=0.4, ls="none", zorder=4)
        bx.plot(r["beta"], y1, marker="*", ms=6.0, color=c, mec="white", mew=0.4, ls="none", zorder=5)
        lab = BETA_LABEL.get(r["name"])
        if lab:
            dx, dy, ha = lab[1]
            bx.annotate(lab[0], (r["beta"], y0), xytext=(dx, dy), textcoords="offset points", fontsize=5.6,
                        color=INK2, ha=ha, va="center")
    bx.set_yscale("log")
    bx.set_ylim(0.08, 12)
    bx.yaxis.set_major_locator(FixedLocator([0.1, 0.2, 0.5, 1, 2, 5, 10]))
    bx.yaxis.set_major_formatter(FuncFormatter(yfmt))
    bx.yaxis.set_minor_formatter(NullFormatter())
    bx.set_xlim(1.6, 3.0)
    bx.grid(True, which="major", color=GRID, lw=0.5, zorder=0)
    bx.text(1.63, 0.092, "Ariadne better \u2193", fontsize=6.0, color=MUTED, ha="left", va="bottom")
    bx.text(1.63, 10.5, "SIREN better \u2191", fontsize=6.0, color=MUTED, ha="left", va="top")
    bx.text(BETA_CUT + 0.02, 10.5, "smoother \u2192", fontsize=6.0, color=MUTED, ha="left", va="top")
    for s_ in ("right", "top"):
        bx.spines[s_].set_visible(False)
        ax.spines[s_].set_visible(False)
    bx.set_xlabel("spectral slope of the fields, $\\beta_{\\mathrm{eff}}$", labelpad=1.5)
    bx.set_ylabel("error / error of SIREN's best fit", labelpad=1.5)
    bx.set_title("(b) by frequency content, fine-tuned Ariadne", loc="left", fontsize=7.5, color=INK, pad=3)

    hs = [Line2D([], [], marker="o", ms=3.6, mfc="white", mec=INK2, mew=0.9, ls="none", label="(a) Ariadne, pre-trained"),
          Line2D([], [], marker="o", ms=3.6, color=INK2, mec="white", ls="none", label="fine-tuned per dataset"),
          Line2D([], [], marker="*", ms=7, color=INK2, mec="white", ls="none", label="fine-tuned, optimized tokens"),
          Line2D([], [], color=INK2, lw=1.2, label="(a) Ariadne, best so far"),
          Line2D([], [], marker="X", ms=4.5, color=INK2, mec="white", lw=0.8, ls=(0, (2.5, 1.5)),
                 label="(a) SIREN over fitting steps")]
    hs += [Line2D([], [], color=TYPE_COLOR[t], lw=2.4, label=TYPE_LABEL[t]) for t in TYPES]
    fig.legend(handles=hs, loc="lower left", bbox_to_anchor=(left / W - 0.01, 0.0), ncol=5, fontsize=6.3,
               frameon=False, handlelength=1.8, columnspacing=1.1, handletextpad=0.5)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    if out.suffix == ".pdf":
        fig.savefig(out.with_suffix(".png"), dpi=200)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", default=str(REPO / "renders" / "inr_baseline" / "summary.json"))
    ap.add_argument("--figure", default=None)
    ap.add_argument("--print", action="store_true", help="print the rows, macros and table")
    a = ap.parse_args()
    rows = collect(a.summary)
    if a.print:
        for r in rows:
            print(f"{r['name']:16s} {r['n_items']:3d} bpp {r['bpp']:.2f} pre {r['pre'][1]:.3g} ({r['pre'][0]:.3g}s) "
                  f"ft {r['ft'][1]:.3g} opt {r['opt'][1]:.3g} ({r['opt'][0]:.3g}s,{r['opt'][2]}) "
                  f"siren {r['siren'][1]:.3g} ({r['siren'][0]:.3g}s, {r['siren'][2]:.3f}bpp) "
                  f"short {r['siren_curve'][0]} a2s {r['ari_to_siren']} s2pre {r['siren_to_pre']} "
                  f"dec {r['dec_ari']:.2e}/{r['dec_siren']:.2e} meta {r['meta']}")
        for k, v in macros(rows).items():
            print(f"{k:22s} {v}")
        print(table_tex(rows))
    if a.figure:
        figure(rows, a.figure)


if __name__ == "__main__":
    main()
