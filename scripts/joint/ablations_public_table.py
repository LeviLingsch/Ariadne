#!/usr/bin/env python
"""Tables of the public-data ablations of Ariadne (26 Oct 2026; renders/ablations_public). Every arm is compared with
the fields-only control Ariadne_public_fields at the same training step (100k of the same 300k schedule), on the full
test splits of the 28 public datasets (eval_joint.py --per-item --no-crm-n24).

Inputs: <evals>/<run>/<dataset>.json and <dataset>_items.npz (eval_joint.py outputs); for --val, the training runs'
metrics.jsonl (validation every 2k steps on the fixed windows, seed 12345, so steps are comparable across runs).
Outputs in --out: ablations.json (every number), table.md, ablations_summary.tex, ablations_datasets.tex,
ablations_nmax.tex, ablations_continuous.tex (LaTeX tabulars), and with --val val_curves.json (+ val_curves.png).

Metric: the paper's headline relative L1 error (scripts/joint/paper_tables.py): pooled over the fields on 3D grids,
mean over the fields elsewhere, each field pooled over the test items, in physical units. Per dataset the ratio
arm / control; summaries are geometric means of the ratios (per data type, the 22 training sets, the 6 held-out sets,
all 28). Paired uncertainty: the test items are resampled with replacement (the same draws for both models, 1,000
draws) for a 95% interval of each ratio and geometric mean. It covers the finite test sets only, NOT run-to-run
training noise (one seed per arm).

  python scripts/joint/ablations_public_table.py [--val]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
AE = Path("/path/to/work/ariadne/AE")
TYPES = ["grid2d", "grid3d", "mesh2d", "surface3d", "volume3d"]
TYPE_TEX = {"grid2d": "2D grids", "grid3d": "3D grids", "mesh2d": "2D meshes", "surface3d": "3D surfaces",
            "volume3d": "3D volumes"}
CONTROL = "Ariadne_public_fields_step100k"
CONTROL_RUN = "Ariadne_public_fields"
# (eval dir = training run, label, what changes)
ARMS = [
    ("Abl_pub_continuous", "continuous latents", "trained without quantization (normalised morphology, unrounded "
                                                 "amplitude)"),
    ("Abl_pub_fsq88844", "FSQ morphology", "FSQ (8,8,8,4,4), 8,192 codes, instead of the learned cosine VQ (8,192 codes)"),
    ("Abl_pub_enc_nomsg", "no inter-patch encoder", "encoder context without messages (same parameters)"),
    ("Abl_pub_dec_nomsg", "no inter-patch decoder", "decoder token mixer without messages (same parameters, PoU kept)"),
    ("Abl_pub_phase_a_only", "local decoder only", "phase A to 100k: no encoder context, no context decoder, no PoU"),
    ("Abl_pub_width1x", "quarter width", "inter-patch modules and decoders at 1x width, the narrow lrs"),
    # 12 Nov 2026 (user): the queryable-field pilot arm with a 4x wider intra-patch encoder, same protocol and control
    # (eval: renders/queryable_field/eval/Qf_pub_encw256, linked into the evals dir)
    ("Qf_pub_encw256", "wide intra-patch encoder", "intra-patch encoder width 64 -> 256 (17.4M parameters), learning "
                                                   "rates not retuned"),
    ("Abl_pub_nmax32", "one patch size", "trained at n_max 32 only (control: 16 / 32 / 64)"),
]
BYPASS = "Ariadne_public_fields_step100k_cont"          # the control decoded from its continuous latents
# short column heads of the per-dataset LaTeX table (the full labels are in ARMS / table.md)
TEX_HEAD = {CONTROL: "Ariadne", "Abl_pub_continuous": "continuous", "Abl_pub_fsq88844": "FSQ",
            "Abl_pub_enc_nomsg": r"no enc.\ msg.", "Abl_pub_dec_nomsg": r"no dec.\ msg.",
            "Abl_pub_phase_a_only": "local only", "Abl_pub_width1x": "quarter", "Qf_pub_encw256": r"wide enc.", "Abl_pub_nmax32": "one size",
            BYPASS: r"cont.\ decode"}


# 12 Nov 2026 (user): one metric everywhere: the mean over the fields of each field's relative L1 (pooled over
# items and points). True restores the old 3D-grid headline (one sum over the fields), kept for reproduction.
POOL_3D = False
def tex_label(s):
    return s.replace("1x", r"$1\times$")
NMAX = {16: ("Ariadne_public_fields_step100k_n16", "Abl_pub_nmax32_n16"), 32: (CONTROL, "Abl_pub_nmax32"),
        64: ("Ariadne_public_fields_step100k_n64", "Abl_pub_nmax32_n64")}
B_DRAWS = 1000


def load_module(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def gmean(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v) and v > 0], np.float64)
    return float(np.exp(np.log(x).mean())) if x.size else float("nan")


def headline(E, T, typ):
    """Headline relative L1 (%) from per-(item, field) sums E = sum|e|, T = sum|x| (items x fields)."""
    if POOL_3D and typ == "grid3d":
        return 100.0 * E.sum() / T.sum()
    return 100.0 * float(np.mean(E.sum(0) / T.sum(0)))


class EvalSet:
    """One evaluation directory: per dataset the json record and the per-(item, field) error sums."""

    def __init__(self, path):
        self.path = Path(path)

    def has(self, n):
        return (self.path / f"{n}.json").exists() and (self.path / f"{n}_items.npz").exists()

    def json(self, n):
        return json.loads((self.path / f"{n}.json").read_text())

    def items(self, n):
        js = self.json(n)
        fields = list(js["fields"])
        z = np.load(self.path / f"{n}_items.npz")
        f = z["field"].astype(str)
        keep = np.isin(f, fields)
        it = z["item"][keep]
        items = np.unique(it)
        E = np.zeros((len(items), len(fields)))
        T = np.zeros_like(E)
        ii = np.searchsorted(items, it)
        ff = np.array([fields.index(x) for x in f[keep]])
        np.add.at(E, (ii, ff), z["abs_err"][keep])
        np.add.at(T, (ii, ff), z["abs_true"][keep])
        return items, E, T, js


def compare(ctrl, arm, names, types, rng):
    """Per dataset: control / arm headline, ratio, paired bootstrap interval, item win rate; bootstrap draws of the
    log ratio (for the geometric-mean intervals)."""
    out, draws = {}, {}
    for n in names:
        if not (ctrl.has(n) and arm.has(n)):
            continue
        typ = types[n]
        ic, Ec, Tc, jc = ctrl.items(n)
        ia, Ea, Ta, ja = arm.items(n)
        if not np.array_equal(ic, ia):
            raise SystemExit(f"{n}: the control and {arm.path.name} were evaluated on different items")
        hc, ha = headline(Ec, Tc, typ), headline(Ea, Ta, typ)
        jh = (jc["pooled_relL1"] if (POOL_3D and typ == "grid3d") else jc["mean_relL1"])
        if abs(hc - jh) > 1e-6 * max(1.0, abs(jh)):
            raise SystemExit(f"{n}: headline from the items {hc} != json {jh}")
        k = len(ic)
        W = rng.multinomial(k, np.full(k, 1.0 / k), size=B_DRAWS).astype(np.float64)       # (B, items)
        if POOL_3D and typ == "grid3d":
            rc = (W @ Ec.sum(1)) / (W @ Tc.sum(1))
            ra = (W @ Ea.sum(1)) / (W @ Ta.sum(1))
        else:
            rc = ((W @ Ec) / (W @ Tc)).mean(1)
            ra = ((W @ Ea) / (W @ Ta)).mean(1)
        lr = np.log(ra / rc)
        draws[n] = lr
        # per-item headline (items as their own one-item sets) -> fraction of items where the arm is better
        if POOL_3D and typ == "grid3d":
            pc, pa = Ec.sum(1) / Tc.sum(1), Ea.sum(1) / Ta.sum(1)
        else:
            pc, pa = (Ec / np.maximum(Tc, 1e-300)).mean(1), (Ea / np.maximum(Ta, 1e-300)).mean(1)
        out[n] = dict(type=typ, control=hc, arm=ha, ratio=ha / hc,
                      ci=[float(np.exp(np.percentile(lr, 2.5))), float(np.exp(np.percentile(lr, 97.5)))],
                      items=int(k), arm_better_items=float(np.mean(pa < pc)),
                      relL2_ratio=(ja["mean_relL2"] / jc["mean_relL2"]) if jc.get("mean_relL2") else None,
                      lsd_ratio=(ja["mean_lsd"] / jc["mean_lsd"]) if jc.get("mean_lsd") else None)
    return out, draws


def summarise(per, draws, groups):
    """Geometric means of the ratios over each group of datasets (with bootstrap intervals and counts)."""
    S = {}
    for g, members in groups.items():
        ns = [n for n in members if n in per]
        if not ns:
            continue
        L = np.stack([draws[n] for n in ns])                        # (datasets, B)
        gm = np.exp(L.mean(0))
        S[g] = dict(gmean=gmean([per[n]["ratio"] for n in ns]),
                    ci=[float(np.percentile(gm, 2.5)), float(np.percentile(gm, 97.5))],
                    n=len(ns), worse=int(sum(per[n]["ratio"] > 1 for n in ns)),
                    clearly_worse=int(sum(per[n]["ci"][0] > 1 for n in ns)),
                    clearly_better=int(sum(per[n]["ci"][1] < 1 for n in ns)),
                    relL2=gmean([per[n]["relL2_ratio"] for n in ns]),
                    lsd=gmean([per[n]["lsd_ratio"] for n in ns if per[n]["lsd_ratio"]]))
    return S


def val_curves(runs, control_metrics):
    """Validation (pooled rel-L1 on the fixed windows, every 2k steps) of each run relative to the control at the same
    step: geometric mean over the 22 training sets -> {run: {step: ratio}}."""
    def load(p):
        V = {}
        with open(p) as f:
            for line in f:
                if '"kind": "val"' not in line[:40]:
                    continue
                r = json.loads(line)
                if r.get("kind") != "val":
                    continue
                V[int(r["step"])] = {n: v["relL1_pooled"] for n, v in r["per_dataset"].items()}   # last record wins
        return V
    C = load(control_metrics)
    out = {}
    for run, p in runs.items():
        if not Path(p).exists():
            continue
        V = load(p)
        out[run] = {s: gmean([V[s][n] / C[s][n] for n in V[s] if n in C.get(s, {})]) for s in sorted(V) if s in C}
    return out


def plot_val(curves, labels, path, late=None):
    """Small multiples, one arm per panel: validation error relative to the control at the same step (geometric mean
    over the 22 training sets, three-point running mean; raw values as faint dots), reference line at 1; shared log
    ratio axis. The number at the end of each curve is `late` (the 90k-100k mean of the table) when given. Writes
    `path` (png) and the same figure as pdf."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator, NullLocator
    ink, ink2, grid, surf, blue = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb", "#2a78d6"
    runs = [r for r in labels if curves.get(r)]
    if not runs:
        return
    allv = [v for r in runs for v in curves[r].values() if np.isfinite(v)]
    lo, hi = min(0.9, min(allv) * 0.97), max(1.1, max(allv) * 1.03)
    ticks = [t for t in (0.5, 0.6, 0.7, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0) if lo <= t <= hi]
    nc = 4
    nr = -(-len(runs) // nc)
    fig, axs = plt.subplots(nr, nc, figsize=(1.7 * nc, 1.55 * nr), sharex=True, sharey=True, facecolor=surf)
    axs = np.atleast_1d(axs).ravel()
    for ax, r in zip(axs, runs):
        s = np.array(sorted(int(k) for k in curves[r]), np.float64)
        v = np.array([curves[r][k] for k in sorted(curves[r], key=int)], np.float64)
        sm = np.convolve(np.pad(v, 1, mode="edge"), np.ones(3) / 3, mode="valid")
        ax.set_facecolor(surf)
        ax.axhline(1.0, color=ink2, lw=0.8, ls=(0, (4, 3)), zorder=1)
        ax.plot(s / 1e3, v, "o", ms=1.8, color=blue, alpha=0.25, zorder=2)
        ax.plot(s / 1e3, sm, color=blue, lw=1.4, zorder=3)
        end = late[r] if late and np.isfinite(late.get(r, np.nan)) else sm[-1]
        ax.annotate(f"{end:.2f}", (s[-1] / 1e3, sm[-1]), xytext=(4, 0), textcoords="offset points", va="center",
                    fontsize=7, color=ink)
        ax.set_title(labels[r].replace("1x", "1\u00d7"), fontsize=7.5, color=ink, loc="left")
        ax.set_yscale("log")
        ax.set_ylim(lo, hi)
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_locator(MultipleLocator(25))
        ax.grid(True, color=grid, lw=0.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(grid)
        ax.tick_params(colors=ink2, labelsize=6.5, length=2.5, width=0.6)
    for ax in axs[len(runs):]:
        ax.set_visible(False)
    fig.supxlabel("training step (thousands)", fontsize=7.5, color=ink2)
    fig.supylabel("error relative to Ariadne", fontsize=7.5, color=ink2)
    fig.tight_layout()
    fig.savefig(path, dpi=300, facecolor=surf)
    fig.savefig(Path(path).with_suffix(".pdf"), facecolor=surf)
    plt.close(fig)


def fmt(x, nd=2):
    return "--" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--evals", default=str(REPO / "renders" / "ablations_public" / "eval"))
    ap.add_argument("--out", default=str(REPO / "renders" / "ablations_public"))
    ap.add_argument("--val", action="store_true", help="also the validation curves from the runs' metrics.jsonl")
    ap.add_argument("--control-metrics", default=str(AE / CONTROL_RUN / "metrics.jsonl"))
    ap.add_argument("--metrics-dir", default=None,
                    help="copies of the arms' metrics.jsonl as <dir>/<run>.jsonl (default: AE/<run>/metrics.jsonl)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--paper", default=None,
                    help="opt-in (12 Nov 2026): also write the paper's copies into this directory: ablations.tex (the "
                         "summary without the 95%% interval column) and ablations_datasets.tex")
    a = ap.parse_args()
    from ariadne.joint.registry import load_registry
    LS = load_module("latent_settings_figure", HERE / "latent_settings_figure.py")
    reg = load_registry()
    ev, out = Path(a.evals), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    order = [n for t in TYPES for n in LS.ORDER[t]]
    types = {n: reg[n]["type"] for n in order}
    role = {n: reg[n]["role"] for n in order}
    groups = dict({t: LS.ORDER[t] for t in TYPES}, train=[n for n in order if role[n] == "train"],
                  heldout=[n for n in order if role[n] == "heldout"], all=order)
    name = lambda n: LS.NAMES.get(n, n) + ("$^{*}$" if role[n] == "heldout" else "")      # noqa: E731
    rng = np.random.default_rng(a.seed)
    ctrl = EvalSet(ev / CONTROL)
    R = dict(control=CONTROL, metric="headline relative L1 (%): pooled over fields on 3D grids, mean over fields "
                                     "elsewhere; ratio = arm / control; geometric means over datasets",
             bootstrap=f"{B_DRAWS} paired draws of the test items (test-set uncertainty only, one training seed)",
             arms={}, nmax={}, continuous={})
    abs_tab = {CONTROL: {n: headline(*ctrl.items(n)[1:3], types[n]) for n in order if ctrl.has(n)}}
    for run, label, what in ARMS:
        arm = EvalSet(ev / run)
        per, draws = compare(ctrl, arm, order, types, rng)
        cfg = {}
        try:
            cfg = json.loads((AE / run / "config.json").read_text())
        except Exception:                                          # noqa: BLE001  (run not started / FUSE)
            pass
        npar = cfg.get("n_params") or {}
        R["arms"][run] = dict(label=label, what=what, per_dataset=per, summary=summarise(per, draws, groups),
                              # a phase-A-only model never uses its (built) context modules: count what it runs
                              n_params=npar.get("tokenizer" if (cfg.get("args") or {}).get("phase_a_only") else "total"),
                              bits_per_token=None if "continuous" in run else (cfg.get("model") or {}).get("bits_per_token"))
        abs_tab[run] = {n: v["arm"] for n, v in per.items()}
    # the control decoded from its continuous latents (the quantization-trained decoder, --bypass-quant)
    byp = EvalSet(ev / BYPASS)
    per_b, draws_b = compare(ctrl, byp, order, types, rng)
    R["continuous"]["control_bypass"] = dict(per_dataset=per_b, summary=summarise(per_b, draws_b, groups))
    abs_tab[BYPASS] = {n: v["arm"] for n, v in per_b.items()}
    if "Abl_pub_continuous" in R["arms"]:
        cont = EvalSet(ev / "Abl_pub_continuous")
        per_c, draws_c = compare(byp, cont, order, types, rng)           # trained continuous vs decoded continuous
        R["continuous"]["trained_vs_bypass"] = dict(per_dataset=per_c, summary=summarise(per_c, draws_c, groups))
    # patch size: the one-size model vs the control at n_max 16 / 32 / 64 (point datasets)
    pts = [n for n in order if types[n] not in ("grid2d", "grid3d")]
    pgroups = {t: [n for n in LS.ORDER[t]] for t in ("mesh2d", "surface3d", "volume3d")}
    pgroups.update(points=pts)
    for nm, (c_dir, a_dir) in NMAX.items():
        per, draws = compare(EvalSet(ev / c_dir), EvalSet(ev / a_dir), pts, types, rng)
        R["nmax"][nm] = dict(per_dataset=per, summary=summarise(per, draws, pgroups))
    # each model across n_max, relative to its own n_max 32
    for who, idx in (("control", 0), ("one_size", 1)):
        base = EvalSet(ev / NMAX[32][idx])
        R["nmax"][f"{who}_vs_n32"] = {}
        for nm in (16, 64):
            per, draws = compare(base, EvalSet(ev / NMAX[nm][idx]), pts, types, rng)
            R["nmax"][f"{who}_vs_n32"][nm] = summarise(per, draws, pgroups)
    if a.val:
        runs = {run: Path(a.metrics_dir) / f"{run}.jsonl" if a.metrics_dir else AE / run / "metrics.jsonl"
                for run, _, _ in ARMS}
        R["val_curves"] = val_curves(runs, a.control_metrics)
        # single validation steps swing about +-5% in the geometric mean: also the mean of the log ratio over 90k-100k
        R["val_late"] = {r: gmean([v for s, v in c.items() if 90000 <= int(s) <= 100000]) for r, c in R["val_curves"].items()}
        (out / "val_curves.json").write_text(json.dumps(dict(curves=R["val_curves"], late_90k_100k=R["val_late"]),
                                                        indent=1))
        plot_val(R["val_curves"], {run: label for run, label, _ in ARMS}, out / "val_curves.png", late=R["val_late"])
    (out / "ablations.json").write_text(json.dumps(R, indent=1, default=float))
    write_tables(R, out, order, types, role, name, abs_tab)
    if a.paper:
        paper_copies(out, a.paper)
    print(f"[table] wrote {out}/ablations.json, table.md and the .tex tables")


def write_tables(R, out, order, types, role, name, abs_tab):
    md = ["# Public-data ablations of Ariadne (step 100k, against the control at step 100k)", "",
          f"Metric: {R['metric']}. Intervals: {R['bootstrap']}.", ""]
    # summary
    hdr = ["ablation", *(TYPE_TEX[t] for t in TYPES), "training (22)", "held out (6)", "all 28", "95% interval",
           "worse on", "validation 90-100k", "params", "bits/token"]
    md += ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    tex = [r"\begin{tabular}{@{}lrrrrrrrcr@{}}", r"\toprule",
           r" & \multicolumn{5}{c}{error relative to Ariadne at the same step} & & & & \\",
           r"\cmidrule(lr){2-6}",
           r"ablation & " + " & ".join(TYPE_TEX[t] for t in TYPES) + r" & held out & all 28 & 95\% interval & worse \\",
           r"\midrule"]
    for run, A in R["arms"].items():
        S = A["summary"]
        if "all" not in S:
            md.append(f"| {A['label']} | pending |")
            continue
        g = lambda k: fmt(S.get(k, {}).get("gmean"))                                   # noqa: E731
        ci = S["all"]["ci"]
        md.append(f"| {A['label']} | " + " | ".join(g(t) for t in TYPES) + f" | {g('train')} | {g('heldout')} | "
                  f"**{g('all')}** | {ci[0]:.3f}-{ci[1]:.3f} | {S['all']['worse']}/{S['all']['n']} | "
                  f"{fmt(R.get('val_late', {}).get(run, float('nan')))} | "
                  f"{(A['n_params'] or 0) / 1e6:.1f}M | {fmt(A['bits_per_token']) if A['bits_per_token'] else 'continuous'} |")
        tex.append(f"{tex_label(A['label'])} & " + " & ".join(g(t) for t in TYPES) + f" & {g('heldout')} & "
                   f"\\textbf{{{g('all')}}} & {ci[0]:.3f}--{ci[1]:.3f} & {S['all']['worse']}/{S['all']['n']} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (out / "ablations_summary.tex").write_text("\n".join(tex) + "\n")
    # continuous
    md += ["", "## Continuous latents", "",
           "| | " + " | ".join(TYPE_TEX[t] for t in TYPES) + " | all 28 |", "|" + "---|" * 7]
    rows = [("control decoded from its continuous latents / control", R["continuous"].get("control_bypass")),
            ("trained continuous / control", {"summary": R["arms"].get("Abl_pub_continuous", {}).get("summary", {})}),
            ("trained continuous / control decoded continuous", R["continuous"].get("trained_vs_bypass"))]
    texc = [r"\begin{tabular}{@{}l" + "r" * 6 + r"@{}}", r"\toprule",
            r"error ratio & " + " & ".join(TYPE_TEX[t] for t in TYPES) + r" & all 28 \\", r"\midrule"]
    for lab, blk in rows:
        S = (blk or {}).get("summary") or {}
        vals = [fmt(S.get(t, {}).get("gmean")) for t in TYPES] + [fmt(S.get("all", {}).get("gmean"))]
        md.append(f"| {lab} | " + " | ".join(vals) + " |")
        texc.append(f"{lab} & " + " & ".join(vals) + r" \\")
    texc += [r"\bottomrule", r"\end{tabular}"]
    (out / "ablations_continuous.tex").write_text("\n".join(texc) + "\n")
    # patch size
    md += ["", "## Patch size (point datasets): one-size model (n_max 32 only) / control, evaluated at n_max", "",
           "| n_max | 2D meshes | 3D surfaces | 3D volumes | all 18 | 95% interval | worse on |", "|---|---|---|---|---|---|---|"]
    texn = [r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
            r"evaluated at & 2D meshes & 3D surfaces & 3D volumes & all 18 & worse \\", r"\midrule"]
    for nm in (16, 32, 64):
        S = R["nmax"].get(nm, {}).get("summary", {})
        if "points" not in S:
            md.append(f"| {nm} | pending |")
            continue
        v = [fmt(S.get(t, {}).get("gmean")) for t in ("mesh2d", "surface3d", "volume3d")]
        md.append(f"| {nm} | " + " | ".join(v) + f" | **{fmt(S['points']['gmean'])}** | {S['points']['ci'][0]:.3f}-"
                  f"{S['points']['ci'][1]:.3f} | {S['points']['worse']}/{S['points']['n']} |")
        texn.append(f"$n_{{\\max}}={nm}$ & " + " & ".join(v) + f" & \\textbf{{{fmt(S['points']['gmean'])}}} & "
                    f"{S['points']['worse']}/{S['points']['n']} \\\\")
    texn += [r"\bottomrule", r"\end{tabular}"]
    (out / "ablations_nmax.tex").write_text("\n".join(texn) + "\n")
    for who in ("control", "one_size"):
        D = R["nmax"].get(f"{who}_vs_n32", {})
        if D:
            md.append(f"\n{who} model, error at n_max 16 / 64 relative to its n_max 32 (all 18): "
                      + ", ".join(f"n{nm} {fmt(D[nm].get('points', {}).get('gmean'))}" for nm in D))
    # per dataset, absolute
    cols = [CONTROL] + [run for run in R["arms"]] + [BYPASS]
    lab = {CONTROL: "Ariadne (control)", BYPASS: "control, continuous decode",
           **{run: A["label"] for run, A in R["arms"].items()}}
    md += ["", "## Per dataset: headline relative L1 error (%)", "",
           "| dataset | " + " | ".join(lab[c] for c in cols) + " |", "|" + "---|" * (len(cols) + 1)]
    texd = [r"\begin{tabular}{@{}l" + "r" * len(cols) + r"@{}}", r"\toprule",
            "dataset & " + " & ".join(TEX_HEAD.get(c, lab[c]) for c in cols) + r" \\", r"\midrule"]
    for t in TYPES:
        texd.append(r"\multicolumn{" + str(len(cols) + 1) + r"}{@{}l}{\emph{" + TYPE_TEX[t] + r"}} \\")
        for n in [m for m in order if types[m] == t]:
            v = [abs_tab.get(c, {}).get(n) for c in cols]
            md.append(f"| {name(n).replace('$^{*}$', '*')} | " + " | ".join(fmt(x, 3 if (x or 1) < 1 else 2) for x in v) + " |")
            texd.append(f"{name(n)} & " + " & ".join(fmt(x, 3 if (x or 1) < 1 else 2) for x in v) + r" \\")
    texd += [r"\bottomrule", r"\end{tabular}"]
    (out / "ablations_datasets.tex").write_text("\n".join(texd) + "\n")
    (out / "table.md").write_text("\n".join(md) + "\n")


def paper_copies(out, dest):
    """The paper's tables/ablations.tex: ablations_summary.tex without its 95% interval column (the paper states the
    intervals' width in the caption); tables/ablations_datasets.tex as written."""
    lines = (out / "ablations_summary.tex").read_text().splitlines()
    res = []
    for ln in lines:
        if ln.startswith(r"\begin{tabular}"):
            ln = ln.replace("lrrrrrrrcr", "lrrrrrrrr")
        elif r"\multicolumn{5}{c}{error relative" in ln:
            ln = ln.replace(r"& & & & \\", r"& & & \\")
        elif ln.startswith("ablation &"):
            ln = ln.replace(r" & 95\% interval", "")
        elif ln.endswith(r"\\") and " & " in ln and not ln.startswith("\\"):
            cells = ln[:-2].rstrip().split(" & ")
            if len(cells) == 10:
                ln = " & ".join(cells[:8] + cells[9:]) + r" \\"
        res.append(ln)
    dest = Path(dest)
    (dest / "ablations.tex").write_text("\n".join(res) + "\n")
    (dest / "ablations_datasets.tex").write_text((out / "ablations_datasets.tex").read_text())
    print(f"[table] paper copies -> {dest}/ablations.tex, ablations_datasets.tex")


if __name__ == "__main__":
    main()
