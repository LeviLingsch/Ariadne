#!/usr/bin/env python
"""Ariadne against the published neural-operator test errors (tab:operator, paper_tables.OPERATOR) in two more
settings (27 Oct 2026):

  encoder tokens    the standard evaluation, full test splits: renders/joint_eval_public/Ariadne_public_fields_geo/
                    <dataset>_items.npz (= Table 2 as it is)
  optimized tokens  the same 23-bit tokens, chosen against the decoded error (code_opt_eval.py compute --per-item with
                    the FINAL quant_opt settings: soft-to-hard annealing + one coordinate-descent sweep), on the subsets
                    of SUBSET; the encoder's tokens on the same items come from the same run
  n_max 16          point datasets with leaves of at most 16 points instead of 32 (more tokens), full test splits:
                    the n_max sweep's renders/nmax_sweep_public/n16/<dataset>_items.npz; grids keep their blocks

Every error is paper_tables.operator_metric (imported, not copied) on eval_joint-format per-item sums. Checks: the truth
sums of every record equal the official evaluation's for the same (item, field), and code_opt_eval's encoder tokens
reproduce the official per-item errors.

  python scripts/joint/operator_opt_table.py [--opt-runs <operator_opt/runs>] [--out renders/operator_threshold_opt]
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
SCRATCH = Path("/path/to/scratch/ariadne")
TRUTH = ["n", "abs_true", "sq_true", "mu_manifest", "sigma_manifest", "abs_dev_manifest", "sq_dev_manifest", "mu_gaot",
         "sigma_gaot", "abs_dev_gaot", "sq_dev_gaot"]
# items of the optimized-token runs ($SCRATCH/ariadne/operator_opt/submit.sh): "t14" = every test trajectory at t14,
# "all" = the whole test split, n = n evenly spaced test items (code_opt_eval.select; 16 = the four-setting table's)
SUBSET = {"ieu2d_gauss": "t14", "awa2d_layer": "t14", "alc2d_sin": "t14", "awa2d_csin": "t14", "hea2d_lsin": "t14",
          "pdebench_cns2d": "all", "gaot_naca2412": "all", "olbc_sqh_linear": "all", "olbc_sqh_rubber": "all",
          "nasa_crm": 16, "drivaernet": 16, "emmi_wing_surf": 16, "hiliftaeroml_surf": 32, "drivaerml_surf": 16,
          "emmi_wing_vol": 16, "hiliftaeroml_vol": 16, "drivaerml_vol": 16}
SETTINGS = ("enc", "opt", "n16")
TITLE = {"enc": "encoder tokens", "opt": "optimized tokens", "n16": r"$n_{\max}=16$"}


def load_module(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def subset(z, items):
    keep = np.isin(z["item"], items)
    return {k: np.asarray(z[k])[keep] for k in z}


def compare(ref, z, cols):
    """Max relative difference of columns between z's records and the same (item, field) of ref (nan == nan)."""
    pos = {(int(i), str(f)): k for k, (i, f) in enumerate(zip(ref["item"], ref["field"]))}
    rows = np.asarray([pos[(int(i), str(f))] for i, f in zip(z["item"], z["field"])])
    worst = 0.0
    for c in cols:
        a = np.asarray(ref[c], np.float64)[rows]
        b = np.asarray(z[c], np.float64)
        both = np.isnan(a) & np.isnan(b)
        d = np.where(both, 0.0, np.abs(a - b) / np.maximum(np.abs(a), 1e-300))
        worst = max(worst, float(np.nanmax(d)) if d.size else 0.0, np.inf if np.isnan(d).any() else 0.0)
    return worst


def opt_records(runs, ds, cols):
    """Every shard's <dataset>.jsonl (code_opt_eval --per-item) -> {setting: eval_joint-format arrays}, rows."""
    rows = []
    for f in sorted(Path(runs).glob(f"*/{ds}.jsonl")):
        rows += [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    rows = [r for r in rows if "item_stats" in r]
    if not rows:
        return None, []
    st = {json.dumps(r["settings"], sort_keys=True) for r in rows}
    if len(st) > 1:
        raise RuntimeError(f"{ds}: rows with {len(st)} different settings")
    by = {}
    for r in rows:
        by.setdefault(int(r["item"]), r)
    rows = [by[i] for i in sorted(by)]
    out = {}
    for m in ("quant", "quant_opt"):
        rec = [x for r in rows for x in r["item_stats"][m]]
        out[m] = {c: np.asarray([x[k] for x in rec]) for k, c in enumerate(cols)}
    return out, rows


def final_check(final_dir, ds, rows):
    """The four-setting table's FINAL run (code_opt/final/<dataset>.jsonl: abs sums only) on the items both runs
    evaluated: pooled relative L1 per setting, this run / FINAL (same items, same fields)."""
    f = Path(final_dir) / f"{ds}.jsonl"
    if not f.exists() or not rows:
        return None
    fin = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    fin = {int(r["item"]): r for r in fin if r["settings"] == fin[-1]["settings"]}
    mine = {int(r["item"]): r for r in rows}
    common = sorted(set(fin) & set(mine))
    if not common:
        return None
    out = dict(items=len(common))
    for m in ("quant", "quant_opt"):
        rel = []
        for src in (mine, fin):
            e = sum(x["abs_err"] for i in common for x in src[i]["records"][m])
            t = sum(x["abs_true"] for i in common for x in src[i]["records"][m])
            rel.append(e / t)
        out[m] = rel[0] / rel[1]
    return out


def planned(z, js, sel):
    if sel == "t14":
        return np.unique(z["item"][z["time"] == 14])
    n_all = int(js["eval_set"]["n_items"])
    if sel == "all":
        return np.arange(n_all)
    return np.unique(np.linspace(0, n_all - 1, sel).round().astype(int))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--evals", default=str(REPO / "renders" / "joint_eval_public" / "Ariadne_public_fields_geo"))
    ap.add_argument("--opt-runs", default=str(SCRATCH / "operator_opt" / "runs"))
    ap.add_argument("--n16", default=str(REPO / "renders" / "nmax_sweep_public" / "n16"))
    ap.add_argument("--final", default=str(SCRATCH / "code_opt" / "final"),
                    help="the four-setting table's code_opt_eval outputs (reproduction check on common items)")
    ap.add_argument("--out", default=str(REPO / "renders" / "operator_threshold_opt"))
    a = ap.parse_args()
    PT = load_module("paper_tables", HERE / "paper_tables.py")
    LS = load_module("latent_settings_figure", HERE / "latent_settings_figure.py")
    from ariadne.joint.registry import load_registry
    reg = load_registry()
    ev, n16d, out = Path(a.evals), Path(a.n16), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    def name(n):
        return LS.NAMES.get(n, n) + ("$^{*}$" if reg[n]["role"] == "heldout" else "")
    R, checks, cache = [], {}, {}
    for ds, qty, fields, metric, t, model, cite, pub in PT.OPERATOR:
        if ds not in cache:
            z = dict(np.load(ev / f"{ds}_items.npz", allow_pickle=True))
            js = json.loads((ev / f"{ds}.json").read_text())
            cols = list(np.load(ev / f"{ds}_items.npz", allow_pickle=True).files)
            arr, rows = opt_records(a.opt_runs, ds, cols)
            plan = planned(z, js, SUBSET[ds])
            done = np.unique(arr["quant"]["item"]) if arr else np.zeros(0, int)
            c = dict(planned=int(len(plan)), done=int(len(np.intersect1d(plan, done))),
                     extra=int(len(np.setdiff1d(done, plan))), subset=SUBSET[ds])
            if arr:
                c["opt_truth_vs_official"] = compare(z, arr["quant"], TRUTH)
                c["opt_truth_quant_opt_vs_official"] = compare(z, arr["quant_opt"], TRUTH)
                c["enc_tokens_rerun_vs_official"] = compare(z, arr["quant"], ["abs_err", "sq_err"])
                c["seconds_per_item_median"] = float(np.median([r["seconds"] for r in rows]))
                c["vs_final_run"] = final_check(a.final, ds, rows)
            z16 = None
            if (n16d / f"{ds}_items.npz").exists():
                z16 = dict(np.load(n16d / f"{ds}_items.npz", allow_pickle=True))
                j16 = json.loads((n16d / f"{ds}.json").read_text())
                if j16["checkpoint"]["sha256"] != js["checkpoint"]["sha256"] or j16["leaf"]["n_max"] != 16:
                    raise RuntimeError(f"{ds}: the n16 record is not the final checkpoint at n_max 16")
                if len(np.unique(z16["item"])) != len(np.unique(z["item"])):
                    raise RuntimeError(f"{ds}: the n16 record does not cover the official test items")
                c["n16_truth_vs_official"] = compare(z, z16, TRUTH)
                c["n16_tokens_per_field"] = j16["tokens_per_field"]["mean"]
                c["n32_tokens_per_field"] = js["tokens_per_field"]["mean"]
                c["n16_bits_per_point"] = j16["bits_per_point"]
                c["n32_bits_per_point"] = js["bits_per_point"]
            cache[ds] = (z, arr, z16)
            checks[ds] = c
        z, arr, z16 = cache[ds]
        r = dict(ds=ds, qty=qty, metric=metric, t=t, model=model, cite=cite, pub=pub, typ=reg[ds]["type"],
                 held=reg[ds]["role"] == "heldout", enc=PT.operator_metric(z, fields, metric, t))
        if arr:
            items = np.unique(arr["quant"]["item"])
            r.update(opt=PT.operator_metric(arr["quant_opt"], fields, metric, t),
                     enc_sub=PT.operator_metric(arr["quant"], fields, metric, t),
                     enc_sub_official=PT.operator_metric(subset(z, items), fields, metric, t),
                     opt_items=int(len(items) if t is None else len(np.unique(arr["quant"]["item"][arr["quant"]["time"] == t]))),
                     complete=checks[ds]["done"] == checks[ds]["planned"], subset=SUBSET[ds])
            r["opt_scaled"] = r["enc"] * r["opt"] / r["enc_sub"]
        if z16 is not None:
            r["n16"] = PT.operator_metric(z16, fields, metric, t)
        R.append(r)

    # ── counts: below the operator (Ariadne's error < the published one) ─────────────────────────────────────────────
    def count(key, rows):
        v = [(x["pub"], x[key]) for x in rows if x.get(key) is not None]
        return dict(n=len(v), below=sum(e < p for p, e in v), gm_ratio=PT.gmean([p / e for p, e in v]))
    tr = [x for x in R if not x["held"]]
    ho = [x for x in R if x["held"]]
    pts = [x for x in R if not x["typ"].startswith("grid")]
    for x in R:                                     # n_max 16 where it applies, the blocks (= encoder tokens) on grids
        x["n16_or_grid"] = x.get("n16", x["enc"] if x["typ"].startswith("grid") else None)
    C = {}
    for key in ("enc", "opt", "opt_scaled", "enc_sub", "n16", "n16_or_grid"):
        C[key] = dict(train=count(key, tr), heldout=count(key, ho), all=count(key, R),
                      train_points=count(key, [x for x in pts if not x["held"]]),
                      heldout_points=count(key, [x for x in pts if x["held"]]))
    flips = {k: [f"{x['ds']} {x['qty']}" for x in R if x.get(k) is not None and (x[k] < x["pub"]) != (x["enc"] < x["pub"])]
             for k in ("opt", "opt_scaled", "n16")}

    # ── table.md ──────────────────────────────────────────────────────────────────────────────────────────────────
    f = PT.fmt
    L = ["| dataset | quantity | operator | metric | published | encoder tokens (full test split) | optimized tokens "
         "| encoder tokens, same items | optimized / encoder (same items) | items (optimized) | n_max 16 (full test split) "
         "| n_max 16 / encoder | tokens n16 / n32 |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for x in R:
        c = checks[x["ds"]]
        b = lambda v: "--" if v is None else (f"{f(v)} ✓" if v < x["pub"] else f(v))            # noqa: E731
        met = x["metric"] + (f", t{x['t']}" if x["t"] is not None else "")
        it = (f"{x['opt_items']}" + ("" if x.get("complete") else f" (of {c['planned']} planned)")) if "opt" in x else "--"
        tok = f"{c['n16_tokens_per_field'] / c['n32_tokens_per_field']:.2f}" if "n16_tokens_per_field" in c else "--"
        L.append(f"| {x['ds']}{' (held out)' if x['held'] else ''} | {x['qty']} | {x['model']} | {met} | {f(x['pub'])} | "
                 f"{b(x['enc'])} | {b(x.get('opt'))} | {f(x['enc_sub']) if 'enc_sub' in x else '--'} | "
                 + (f"{x['opt'] / x['enc_sub']:.3f}" if "opt" in x else "--") + f" | {it} | {b(x.get('n16'))} | "
                 + (f"{x['n16'] / x['enc']:.3f}" if "n16" in x else "--") + f" | {tok} |")
    L += ["", "✓: below the published operator error. Optimized tokens are evaluated on the items in the 'items' "
          "column (see README); 'encoder tokens, same items' is the encoder's tokens on exactly those items.", "",
          "| setting | training comparisons below | geometric mean published / Ariadne (training) "
          "| point-dataset training comparisons below | geometric mean (point, training) | held out below | all below |",
          "|---|---|---|---|---|---|---|"]
    lab = {"enc": "encoder tokens (Table 2 now)", "opt": "optimized tokens (on the subsets)",
           "opt_scaled": "optimized tokens, scaled: encoder (full) x optimized / encoder (same items)",
           "enc_sub": "encoder tokens on the optimized-token subsets", "n16": "n_max 16 (point datasets only)",
           "n16_or_grid": "n_max 16 on points, grids unchanged"}
    for k in ("enc", "opt", "opt_scaled", "enc_sub", "n16", "n16_or_grid"):
        cc = C[k]
        L.append(f"| {lab[k]} | {cc['train']['below']}/{cc['train']['n']} | {cc['train']['gm_ratio']:.2f} | "
                 f"{cc['train_points']['below']}/{cc['train_points']['n']} | {cc['train_points']['gm_ratio']:.2f} | "
                 f"{cc['heldout']['below']}/{cc['heldout']['n']} | {cc['all']['below']}/{cc['all']['n']} |")
    L += ["", "Verdicts that change against the encoder's tokens: "
          + "; ".join(f"{k}: {', '.join(v) if v else 'none'}" for k, v in flips.items())]
    (out / "table.md").write_text("\n".join(L) + "\n")

    # ── LaTeX: Table 2's columns plus the two settings (errors; ratios) ──────────────────────────────────────────
    def head(cols):
        return [r"\begin{tabular}{@{}llll" + "r" * cols + "@{}}", r"\toprule"]
    sub_mark = r"$^{\S}$"

    def lead(x):
        return (f"{name(x['ds'])} & {x['qty']} & {x['model']}~\\citep{{{x['cite']}}} & {PT.METRIC_TEX[x['metric']]}"
                + (f", $t_{{{x['t']}}}$" if x["t"] is not None else ""))

    def opt_cell(x, v):
        mark = sub_mark if isinstance(x.get("subset"), int) else ""
        return v + mark + (r"$^{\ddagger}$" if not x.get("complete", True) else "")
    E = head(4) + [r" & & & & \multicolumn{4}{c}{error (\%)} \\", r"\cmidrule(l){5-8}",
                   r"dataset & quantity & operator & metric & operator & Ariadne & optimized tokens & "
                   r"$n_{\max}=16$ \\", r"\midrule"]
    Q = head(4) + [r" & & & & & \multicolumn{3}{c}{operator / Ariadne} \\", r"\cmidrule(l){6-8}",
                   r"dataset & quantity & operator & metric & operator (\%) & Ariadne & optimized tokens & "
                   r"$n_{\max}=16$ \\", r"\midrule"]
    last = None
    for x in R:
        if x["typ"] != last:
            E.append(r"\multicolumn{8}{@{}l}{\emph{" + PT.TYPE_TEX[x["typ"]] + r"}} \\")
            Q.append(r"\multicolumn{8}{@{}l}{\emph{" + PT.TYPE_TEX[x["typ"]] + r"}} \\")
            last = x["typ"]
        eb = lambda v: "--" if v is None else (r"\textbf{" + f(v) + "}" if v > x["pub"] else f(v))      # noqa: E731
        rb = lambda v: "--" if v is None else (f"{x['pub'] / v:.1f}" if x["pub"] / v >= 1          # noqa: E731
                                               else r"\textbf{" + f"{x['pub'] / v:.2f}" + "}")
        E.append(f"{lead(x)} & {f(x['pub'])} & {eb(x['enc'])} & {opt_cell(x, eb(x.get('opt')))} & {eb(x.get('n16'))} \\\\")
        Q.append(f"{lead(x)} & {f(x['pub'])} & {rb(x['enc'])} & {opt_cell(x, rb(x.get('opt')))} & {rb(x.get('n16'))} \\\\")
    foot = [r"\midrule",
            r"\multicolumn{5}{@{}l}{training comparisons below the operator} & "
            + " & ".join(f"{C[k]['train']['below']}/{C[k]['train']['n']}" for k in SETTINGS) + r" \\",
            r"\multicolumn{5}{@{}l}{geometric mean, operator / Ariadne (training)} & "
            + " & ".join(f"{C[k]['train']['gm_ratio']:.1f}" for k in SETTINGS) + r" \\",
            r"\bottomrule", r"\end{tabular}"]
    (out / "operator_opt.tex").write_text("\n".join(E + foot) + "\n")
    (out / "operator_opt_ratios.tex").write_text("\n".join(Q + foot) + "\n")
    M = {"OpOptTrainBelow": C["opt"]["train"]["below"], "OpOptTrainCount": C["opt"]["train"]["n"],
         "OpOptTrainRatio": f"{C['opt']['train']['gm_ratio']:.1f}", "OpOptHeldBelow": C["opt"]["heldout"]["below"],
         "OpNsixTrainBelow": C["n16"]["train"]["below"], "OpNsixTrainCount": C["n16"]["train"]["n"],
         "OpNsixTrainRatio": f"{C['n16']['train']['gm_ratio']:.1f}", "OpNsixHeldBelow": C["n16"]["heldout"]["below"],
         "OpNsixHeldCount": C["n16"]["heldout"]["n"],
         "OpNsixGridTrainBelow": C["n16_or_grid"]["train"]["below"],
         "OpNsixGridTrainCount": C["n16_or_grid"]["train"]["n"]}
    (out / "numbers.tex").write_text("% generated by scripts/joint/operator_opt_table.py -- do not edit by hand\n"
                                     + "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()) + "\n")
    (out / "summary.json").write_text(json.dumps(dict(rows=R, counts=C, flips=flips, checks=checks, macros=M),
                                                 indent=1, default=float))
    print("\n".join(L))
    print(json.dumps(checks, indent=1, default=float))
    print("wrote", out)


if __name__ == "__main__":
    main()
