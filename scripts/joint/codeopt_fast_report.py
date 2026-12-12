#!/usr/bin/env python
"""renders/codeopt_fast: error and encoding time of the fast optimized-token variants (code_opt_eval.py's opt-in
speed-ups, codeopt_fast.sbatch) on the CFD surfaces and volumes of the INR study, next to the INR study's budgets and
SIREN on the same items (6 Nov 2026).

Metric (tab:main's on surfaces and volumes): per field the relative L1 in physical units pooled over the items, the
mean over the fields (inr_baseline.pooled). Encoding time per sample on one RTX 4090: the median over the items of the
GPU work (encoder + optimisation: the diag's encode_decode + quant_opt seconds, inr_baseline.summarize_code_opt_ft's
convention) + the CPU geometry of a new sample (the INR study's paired t_geometry). SIREN: the INR study's best variant
at its best step budget (inr_baseline.siren_best), its step curve for the time comparisons (time_to_match: log-log
interpolation between budgets).

  python scripts/joint/codeopt_fast_report.py [--runs $SCRATCH/ariadne/codeopt_fast/runs] [--out renders/codeopt_fast]
-> <out>/table.md, <out>/summary.json, <out>/enctime.{png,pdf}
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
DATASETS = ("shift_pump", "drivaerml_vol", "drivaernet", "emmi_wing_vol", "nasa_crm", "superwing", "shift_crash")
INR_SUMMARY = REPO / "renders/inr_baseline/summary.json"
OLD_RUNS = Path("/path/to/scratch/ariadne/inr_baseline/runs/code_opt_ft")
NEW_RUNS = Path("/path/to/scratch/ariadne/codeopt_fast/runs")
OLD_VARIANTS = (("sweep", "1 sweep"), ("a50", "50 annealing steps"), ("a200s", "200 annealing steps + 1 sweep"))


def load_module(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


IB = load_module("inr_baseline", HERE / "inr_baseline.py")


def read_rows(f, items):
    rows = [json.loads(x) for x in Path(f).read_text().splitlines() if x.strip()] if Path(f).exists() else []
    if rows:
        st = rows[-1]["settings"]
        rows = [r for r in rows if r["settings"] == st]
    return [r for r in rows if r["item"] in items]


def point(rows, n_want):
    """Pooled error (tab:main's metric), per field, items, median encoding time (GPU) of one variant's rows."""
    if not rows:
        return None
    m, per, n = IB.pooled(rows, lambda r: ([x["field"] for x in r["records"]["quant_opt"]],
                                           [x["abs_err"] for x in r["records"]["quant_opt"]],
                                           [x["abs_true"] for x in r["records"]["quant_opt"]]))
    q, _, _ = IB.pooled(rows, lambda r: ([x["field"] for x in r["records"]["quant"]],
                                         [x["abs_err"] for x in r["records"]["quant"]],
                                         [x["abs_true"] for x in r["records"]["quant"]]))
    sec = [sum(d["seconds"]["encode_decode"] + d["seconds"]["quant_opt"] for d in r["diag"]) for r in rows]
    srch = [d["search"] for r in rows for d in r["diag"] if d.get("search")]
    acc = sum(x.get("accepted", 0) for x in srch)
    rev = sum(x.get("reverted", 0) for x in srch)
    gain = [x["hist"][-1] / x["hist"][0] for x in srch if len(x.get("hist", [])) > 1 and x["hist"][0] > 0]
    return dict(mean_relL1=m, per_field=per, n_items=n, complete=n == n_want, items=sorted(r["item"] for r in rows),
                t_gpu=float(np.median(sec)), t_gpu_max=float(np.max(sec)), quant_relL1=q,
                t_gpu_items={str(r["item"]): s_ for r, s_ in zip(rows, sec)},
                settings=rows[0]["settings"], peak_gb=float(max(r.get("peak_gb", 0) for r in rows)),
                sweep=dict(leaves_accepted=acc, leaves_reverted=rev,
                           accepted_frac=(acc / (acc + rev)) if acc + rev else None,
                           classes=sorted({x.get("colours") for x in srch if x.get("colours")}),
                           window_err_ratio=float(np.mean(gain)) if gain else None) if srch else None)


def siren_at(cur, t):
    """SIREN's error at encoding time t on its step curve (log-log interpolation; None outside the curve)."""
    P = sorted((v["t_encode"], v["mean_relL1"]) for v in cur.values() if v.get("t_encode") and v.get("mean_relL1"))
    if not P or t < P[0][0]:
        return None
    for (t0, e0), (t1, e1) in zip(P, P[1:]):
        if t0 <= t <= t1:
            f = math.log(t / t0) / math.log(t1 / t0)
            return math.exp(math.log(e0) + f * math.log(e1 / e0))
    return min(e for _, e in P)          # beyond the longest fit: its best budget (longer fits are not always better)


def tfmt(t):
    if t is None:
        return "--"
    return f"{t / 60:.3g} min" if t >= 120 else (f"{t:.3g} s" if t >= 1 else f"{1000 * t:.3g} ms")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=str(NEW_RUNS))
    ap.add_argument("--variants", default="", help="comma list of new variant dirs under --runs (default: all)")
    ap.add_argument("--labels", default="", help="json file {variant: label}")
    ap.add_argument("--out", default=str(REPO / "renders/codeopt_fast"))
    ap.add_argument("--figure", default="", help="comma list of new variants to plot (-> <out>/enctime.{png,pdf})")
    ap.add_argument("--figure2", default="", help="a second family of new variants for the figure")
    ap.add_argument("--families", default="", help="variants in the matched-time table (default: all new)")
    ap.add_argument("--sweep-control", default="", help="variants of the sweep-classes control table (comma list; "
                                                         "the first = no sweep, the reference for gains and times)")
    a = ap.parse_args()
    S = json.loads(INR_SUMMARY.read_text())
    runs = Path(a.runs)
    new = [v for v in a.variants.split(",") if v] or sorted(p.name for p in runs.iterdir() if p.is_dir())
    labels = json.loads(Path(a.labels).read_text()) if a.labels else {}
    ns = SimpleNamespace(siren_tag=S["siren_tag"])
    res = dict(created=__import__("time").strftime("%Y-%m-%dT%H:%M:%S"), inr_summary=str(INR_SUMMARY),
               inr_summary_created=S["created"], datasets={})
    for name in DATASETS:
        D = S["datasets"][name]
        P = dict(D["paired"], main_rate=D["main_rate"])
        items = set(P["items"])
        g = P["t_geometry"]
        best, lab, cur = IB.siren_best(P, ns)
        ft = P["ariadne"]["ft"]
        R = dict(name=D["name"], type=D["type"], role=D["role"], items=sorted(items), t_geometry=g,
                 siren=dict(mean_relL1=best["mean_relL1"], t_encode=best["t_encode"], steps=best["steps"], label=lab,
                            curve={str(k): dict(t_encode=v["t_encode"], mean_relL1=v["mean_relL1"])
                                   for k, v in cur.items()}),
                 tokens=dict(mean_relL1=ft["mean_relL1"], t=ft["t_encode"] + g), old={}, new={})
        for v, lv in OLD_VARIANTS:
            p = point(read_rows(OLD_RUNS / v / f"{name}.jsonl", items), len(items))
            if p:
                R["old"][v] = dict(p, label=lv, t=p["t_gpu"] + g)
        for v in new:
            p = point(read_rows(runs / v / f"{name}.jsonl", items), len(items))
            if p:
                R["new"][v] = dict(p, label=labels.get(v, v), t=p["t_gpu"] + g)
        for grp in ("old", "new"):
            for v, p in R[grp].items():
                p["siren_at_t"] = siren_at(cur, p["t"])
                p["siren_time_to_e"] = IB.time_to_match(cur, p["mean_relL1"])
                p["ratio_to_siren_best"] = p["mean_relL1"] / best["mean_relL1"]
        res["datasets"][name] = R
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fam = [v for v in a.families.split(",") if v] or new
    md = table(res, new, fam)
    if a.sweep_control:
        md += "\n" + sweep_table(res, [v for v in a.sweep_control.split(",") if v])
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    (out / "table.md").write_text(md)
    if a.figure:
        figure(res, [v for v in a.figure.split(",") if v], out / "enctime", [v for v in a.figure2.split(",") if v])
    print((out / "table.md").read_text())


# validated categorical slots 1-3 (dataviz reference palette, light; all-pairs CVD dE 9.2, normal-vision 24.0; aqua
# below 3:1 contrast -> direct labels / the README table); the INR study's budgets in neutral gray (a reference, not a
# series of this study)
C_SIREN, C_A, C_B, C_REF = "#2a78d6", "#eb6834", "#1baf7a", "#8d8b85"
INK, INK2, GRID, SURF, SHADE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb", "#ecebe6"


def figure(res, fam_a, path, fam_b=()):
    """Error against encoding time per sample, one panel per dataset (log-log): SIREN's best variant over its step
    budgets; the INR study's optimized tokens (encoder tokens, 1 sweep, 50 annealing, 200 + sweep; gray); the fast
    families fam_a and fam_b (complete runs, in time order). Shaded: at most SIREN's best error and at most its fit
    time."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    plt.rcParams.update({"font.size": 7.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.linewidth": 0.6, "figure.facecolor": SURF,
                         "axes.facecolor": SURF, "savefig.facecolor": SURF})
    names = list(res["datasets"])
    ncols = 4
    nrows = -(-(len(names) + 1) // ncols)
    fig, axs = plt.subplots(nrows, ncols, figsize=(7.2, 2.2 * nrows + 0.2), squeeze=False)
    for ax, name in zip(axs.ravel(), names):
        R = res["datasets"][name]
        s = R["siren"]
        sp = sorted((v["t_encode"], v["mean_relL1"]) for v in s["curve"].values())
        ref = [(R["tokens"]["t"], R["tokens"]["mean_relL1"])] + sorted((p["t"], p["mean_relL1"])
                                                                       for p in R["old"].values())
        A = sorted((p["t"], p["mean_relL1"]) for v, p in R["new"].items() if v in fam_a and p["complete"])
        B = sorted((p["t"], p["mean_relL1"]) for v, p in R["new"].items() if v in fam_b and p["complete"])
        # zoomed to Ariadne's points and SIREN's best; SIREN's shortest budgets may leave through the top
        ari = ref + A + B
        y1 = max(p[1] for p in ari) * 1.3
        y0 = min(p[1] for p in ari + sp) / 1.25
        inside = [p for p in sp if p[1] <= y1]
        x0 = min(p[0] for p in ari + inside) / 1.6
        x1 = max(p[0] for p in ari + sp) * 1.6
        ax.add_patch(plt.Rectangle((x0, y0), s["t_encode"] - x0, s["mean_relL1"] - y0, color=SHADE, lw=0, zorder=0))
        ax.plot(*zip(*ref), "s", color=C_REF, ms=4.0, mec=SURF, mew=0.7, zorder=2)
        ax.plot(*zip(*sp), "-o", color=C_SIREN, lw=1.5, ms=4.5, mec=SURF, mew=0.8, zorder=3, clip_on=True)
        if A:
            ax.plot(*zip(*A), "-^", color=C_A, lw=1.5, ms=4.8, mec=SURF, mew=0.8, zorder=4)
        if B:
            ax.plot(*zip(*B), "-D", color=C_B, lw=1.5, ms=4.3, mec=SURF, mew=0.8, zorder=5)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            axis.set_minor_formatter(NullFormatter())
        ax.grid(True, which="major", color=GRID, lw=0.5, zorder=1)
        ax.set_title(R["name"] + ("*" if R["role"] == "heldout" else ""), color=INK, fontsize=8, pad=3)
        for k in ("top", "right"):
            ax.spines[k].set_visible(False)
        ax.tick_params(length=2, width=0.5)
    for ax in axs[:, 0]:
        ax.set_ylabel("relative L1 (%)")
    for ax in axs[-1, :]:
        ax.set_xlabel("encoding time per sample (s)")
    for ax in axs.ravel()[len(names):]:
        ax.axis("off")
    hs = [Line2D([], [], color=C_SIREN, marker="o", lw=1.5, ms=4.5, mec=SURF,
                 label="SIREN, best variant\n(250 to 16k steps; short fits\nabove the panels)"),
          Line2D([], [], color=C_REF, marker="s", lw=0, ms=4.0, mec=SURF,
                 label="Ariadne, INR study: tokens,\n1 sweep, 50 anneal, 200 + sweep"),
          Line2D([], [], color=C_A, marker="^", lw=1.5, ms=4.8, mec=SURF,
                 label="Ariadne, compiled decoder:\n50, 100, 200 annealing steps"),
          Line2D([], [], color=C_B, marker="D", lw=1.5, ms=4.3, mec=SURF,
                 label="Ariadne, compiled decoder:\n25, 50, 100, 200 steps + local sweep"),
          Patch(color=SHADE, label="at most SIREN's best error\nand at most its fit time")]
    axs.ravel()[len(names)].legend(handles=hs, loc="center", frameon=False, fontsize=6.6, labelcolor=INK,
                                   handlelength=2.2, labelspacing=0.9)
    fig.tight_layout(pad=0.4, w_pad=0.6, h_pad=0.8)
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=200)
    plt.close(fig)


def sweep_table(res, vs):
    """The sweep's leaf classes (user request 6 Nov): per dataset the error (time) of each variant, the sweep's gain and
    its extra time against vs[0] (no sweep; the median over the items of the per-item time difference), and the share
    of improved leaves whose window accepted the class update."""
    L = ["| dataset | " + " | ".join(vs) + " |", "|---|" + "---|" * len(vs)]
    for name, R in res["datasets"].items():
        base = R["new"].get(vs[0])
        cells = []
        for v in vs:
            p = R["new"].get(v)
            if not p:
                cells.append("--")
                continue
            c = f"{p['mean_relL1']:.3g} ({tfmt(p['t'])})" + ("" if p["complete"] else f" [{p['n_items']} items]")
            if base and v != vs[0]:
                dt = [p["t_gpu_items"][k] - base["t_gpu_items"][k] for k in p["t_gpu_items"] if k in base["t_gpu_items"]]
                c += f"; {100 * (p['mean_relL1'] / base['mean_relL1'] - 1):+.1f} %, +{float(np.median(dt)):.0f} s"
            sw = p.get("sweep")
            if sw and sw.get("accepted_frac") is not None and v != vs[0]:
                c += f"; kept {100 * sw['accepted_frac']:.0f} %"
            cells.append(c)
        L.append(f"| {R['name']}{'*' if R['role'] == 'heldout' else ''} | " + " | ".join(cells) + " |")
    L += ["", f"Cells: error (encoding time); the change of the error and the median extra time per item against "
          f"{vs[0]}; kept = share of the leaves with a better candidate whose window accepted the update."]
    return "\n".join(L) + "\n"


def frontier(pts):
    """[(t, e, label)] -> the running-minimum frontier in time order (a budget slower and worse than a faster one is
    never the encoder's choice)."""
    out, best = [], float("inf")
    for t, e, lab in sorted(pts):
        if e < best:
            out.append((t, e, lab))
            best = e
    return out


def matched(R, family, group="new"):
    """Ariadne (tokens + the variants `family` of R[group], complete runs) against SIREN's best fit: the best error
    within SIREN's fit time, the first budget at or below SIREN's best error, SIREN's error at that budget's time."""
    s = R["siren"]
    pts = [(R["tokens"]["t"], R["tokens"]["mean_relL1"], "tokens")]
    pts += [(p["t"], p["mean_relL1"], v) for v, p in R[group].items() if v in family and p["complete"]]
    F = frontier(pts)
    within = [p for p in F if p[0] <= s["t_encode"]]
    bw = min(within, key=lambda p: p[1]) if within else None
    reach = next((p for p in F if p[1] <= s["mean_relL1"]), None)
    cur = s["curve"]
    return dict(best_within=bw, ratio_within=(bw[1] / s["mean_relL1"]) if bw else None, reach=reach,
                siren_at_reach=siren_at(cur, reach[0]) if reach else None,
                siren_at_within=siren_at(cur, bw[0]) if bw else None, frontier=F)


def table(res, new, families=None):
    L = ["| dataset | SIREN best (fit) | Ariadne fine-tuned tokens | INR study: 1 sweep / 50 anneal / 200 + sweep | "
         + " | ".join(new) + " |", "|---|---|---|---|" + "---|" * len(new)]

    def cell(p):
        if not p:
            return "--"
        mark = "" if p["complete"] else f" [{p['n_items']} items]"
        return f"{p['mean_relL1']:.3g} ({tfmt(p['t'])}){mark}"
    for name, R in res["datasets"].items():
        s = R["siren"]
        old = " / ".join(cell(R["old"].get(v)) for v, _ in OLD_VARIANTS)
        L.append(f"| {R['name']}{'*' if R['role'] == 'heldout' else ''} | {s['mean_relL1']:.3g} ({tfmt(s['t_encode'])}) | "
                 f"{R['tokens']['mean_relL1']:.3g} ({tfmt(R['tokens']['t'])}) | {old} | "
                 + " | ".join(cell(R["new"].get(v)) for v in new) + " |")
    if families:
        L += ["", "| dataset | SIREN best (fit) | INR study: Ariadne's best within SIREN's fit time | ratio | "
              "this study: Ariadne's best within SIREN's fit time (budget) | ratio to SIREN | "
              "SIREN at that time | first Ariadne budget at or below SIREN's error | SIREN at that time |",
              "|---|---|---|---|---|---|---|---|---|"]
        for name, R in res["datasets"].items():
            s = R["siren"]
            m = matched(R, families)
            mo = matched(R, [v for v, _ in OLD_VARIANTS], group="old")
            R["matched"], R["matched_inr_study"] = m, mo
            bw, rc, bo = m["best_within"], m["reach"], mo["best_within"]
            L.append(f"| {R['name']}{'*' if R['role'] == 'heldout' else ''} | {s['mean_relL1']:.3g} "
                     f"({tfmt(s['t_encode'])}) | "
                     + (f"{bo[1]:.3g} ({tfmt(bo[0])}, {bo[2]})" if bo else "--") + " | "
                     + (f"{mo['ratio_within']:.2f}" if bo else "--") + " | "
                     + (f"{bw[1]:.3g} ({tfmt(bw[0])}, {bw[2]})" if bw else "--") + " | "
                     + (f"{m['ratio_within']:.2f}" if bw else "--") + " | "
                     + (f"{m['siren_at_within']:.3g}" if m["siren_at_within"] else "--") + " | "
                     + (f"{rc[1]:.3g} ({tfmt(rc[0])}, {rc[2]})" if rc else "not reached") + " | "
                     + (f"{m['siren_at_reach']:.3g}" if m["siren_at_reach"] else "--") + " |")
        rn = [R["matched"]["ratio_within"] for R in res["datasets"].values() if R["matched"]["ratio_within"]]
        ro = [R["matched_inr_study"]["ratio_within"] for R in res["datasets"].values()
              if R["matched_inr_study"]["ratio_within"]]
        gm = lambda v: float(np.exp(np.mean(np.log(v))))  # noqa: E731
        res["matched_summary"] = dict(wins_new=sum(r < 1 for r in rn), wins_inr_study=sum(r < 1 for r in ro), n=len(rn),
                                      gm_new=gm(rn), gm_inr_study=gm(ro))
        ms = res["matched_summary"]
        L += ["", f"Within SIREN's fit time Ariadne is more accurate than SIREN's best fit on {ms['wins_new']} of "
              f"{ms['n']} datasets (INR study: {ms['wins_inr_study']}); geometric mean of Ariadne / SIREN "
              f"{ms['gm_new']:.2f} (INR study: {ms['gm_inr_study']:.2f})."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
