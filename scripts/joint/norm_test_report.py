#!/usr/bin/env python
"""Normalization test (2 Nov 2026): tables, figures and numbers for renders/normalization_test/README.md.

Inputs (renders/normalization_test/):
  eval/<arm>/<dataset>.json + <dataset>_items.npz   eval_joint.py --per-item (full test splits)
  diag/<arm>.json                                    norm_test_diag.py (patch statistics, amplitude usage, scan)
  <runs>/<run>/metrics.jsonl                          the fine-tunes' validation curves
arms: A_zs / B_zs = the unmodified Ariadne checkpoint under arm A (per-dataset constants) / arm B (global per-variable
constants); A_ft_s<k> / B_ft_s<k> = fine-tuned under that arm, seed k. Reference: the paper's evaluation
renders/joint_eval_public/Ariadne_public_fields_geo (A_zs must reproduce it).

Outputs: tables.md, results.json, fig_*.png in renders/normalization_test.
  python scripts/joint/norm_test_report.py [--runs $SCRATCH/ariadne/normalization_test/runs]
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

LIVE = Path(".")
R = LIVE / "renders" / "normalization_test"
PAPER = LIVE / "renders" / "joint_eval_public" / "Ariadne_public_fields_geo"
S = Path("/path/to/scratch/ariadne/normalization_test")
DATASETS = ["riemann2d", "pdebench_cns2d", "well_tgc64"]
LABEL = {"riemann2d": "RiemannCurved", "pdebench_cns2d": "PDEBench CNS", "well_tgc64": "The Well TGC"}
SEEDS = (0, 1)
B_DRAWS = 2000
CURVE_FIELDS = [("riemann2d", "mean"), ("riemann2d", "rho"), ("riemann2d", "p"), ("pdebench_cns2d", "mean"),
                ("well_tgc64", "mean"), ("well_tgc64", "density"), ("well_tgc64", "pressure"),
                ("well_tgc64", "temperature")]


class EvalSet:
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


def rel(E, T, j):
    """Relative L1 (%) of field index j, or 'mean' (over fields) / 'pooled' (one sum over fields)."""
    if j == "mean":
        return 100.0 * float(np.mean(E.sum(0) / T.sum(0)))
    if j == "pooled":
        return 100.0 * E.sum() / T.sum()
    return 100.0 * E[:, j].sum() / T[:, j].sum()


def ratio_ci(Ea, Ta, Eb, Tb, rng):
    """Paired item bootstrap of B / A per field, for the mean over fields and the pooled value.
    -> {field index | 'mean' | 'pooled': (ratio, lo, hi)} (95 % interval)."""
    k = Ea.shape[0]
    W = rng.multinomial(k, np.full(k, 1.0 / k), size=B_DRAWS).astype(np.float64)
    ra = (W @ Ea) / (W @ Ta)                       # (B, F) per-field relative L1 per draw
    rb = (W @ Eb) / (W @ Tb)
    draws = {j: (ra[:, j], rb[:, j]) for j in range(Ea.shape[1])}
    draws["mean"] = (ra.mean(1), rb.mean(1))
    draws["pooled"] = ((W @ Ea.sum(1)) / (W @ Ta.sum(1)), (W @ Eb.sum(1)) / (W @ Tb.sum(1)))
    out = {}
    for j, (da, db) in draws.items():
        lr = np.log(db / da)
        out[j] = (rel(Eb, Tb, j) / rel(Ea, Ta, j), float(np.exp(np.percentile(lr, 2.5))),
                  float(np.exp(np.percentile(lr, 97.5))))
    return out


def resolution(d, fs, half=5):
    """(level spacing of the token-only mean head at the field's median patch mean, the patch-mean change worth 1 % of
    the field's mean |x|, their ratio) in model units; None without a scan."""
    if "scan" not in d:
        return None, None, None
    med = np.asarray(d["scan"]["per_level"]["m0_median"], np.float64)
    mu50 = fs["ranges"]["mu"]["p50"]
    a = int(np.argmin(np.abs(med - mu50)))
    lo, hi = max(0, a - half), min(len(med) - 1, a + half)
    spacing = abs(med[hi] - med[lo]) / max(hi - lo, 1)
    step = fs.get("step_1pct")              # per-item constants (C, D): the diagnostic's median over leaves
    if step is None:
        dxdy = fs["scale"] * (np.cosh(mu50 / fs["c"]) if fs["kind"] == "asinh" else 1.0)
        step = 0.01 * fs["mean_abs_x"] / dxdy
    return float(spacing), float(step), float(step / spacing) if spacing > 0 else None


def fmt(x, nd=3):
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def fr(r):
    return "–" if r is None else f"{r[0]:.2f} [{r[1]:.2f}, {r[2]:.2f}]"


def val_curve(path):
    """metrics.jsonl -> {dataset: {"step": [...], "mean": [...], field: [...]}} (validation rel-L1 %, physical)."""
    out = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("kind") != "val":
            continue
        for n, v in r["per_dataset"].items():
            d = out.setdefault(n, {"step": [], "mean": [], "pooled": []})
            d["step"].append(r["step"]); d["mean"].append(v["relL1_mean"]); d["pooled"].append(v["relL1_pooled"])
            for f, x in v["relL1_phys"].items():
                d.setdefault(f, []).append(x)
    return out


def gpu_hours():
    """Elapsed GPU time of every job in RUNS.txt (copies that exited at their run-once guard included)."""
    rows = [l.split() for l in (S / "RUNS.txt").read_text().splitlines() if l.strip()] if (S / "RUNS.txt").exists() else []
    ids = ",".join(r[2] for r in rows)
    if not ids:
        return None
    q = subprocess.run(["sacct", "-j", ids, "-X", "-n", "-P", "--format=JobID,JobName,State,ElapsedRaw,NodeList"],
                       capture_output=True, text=True).stdout
    per, tot = {}, 0.0
    for line in q.splitlines():
        jid, name, state, el, node = line.split("|")
        h = int(el or 0) / 3600.0
        tot += h
        key = name.replace("nt_", "")
        per.setdefault(key, 0.0)
        per[key] += h
    return dict(total=tot, per_key=per)


SIDE_BITS = 64      # one (center, scale) pair in float32 per field and item (C) or trajectory (D)


def frames_per_trajectory(n):
    """Test items per member (the frames a D trajectory's side information is spread over)."""
    p = S / "itemnorm" / f"{n}_test_items.npz"
    if not p.exists():
        return None
    m = np.load(p)["member"]
    return len(m) / len(np.unique(m))


def bits_table(ev, res):
    """Bits per point and field: nominal (23 bits per token) and entropy-coded (H(code) + H(level) per token, the
    field's empirical entropies on the diagnostic items), plus the side information of arms C and D."""
    stages = [("zero-shot", ["A_zs", "B_zs", "C_zs", "D_zs"]), ("20k, seed 0", ["A_ft_s0", "B_ft_s0", "C_ft_s0", "D_ft_s0"])]
    diags = {a: json.loads((R / "diag" / f"{a}.json").read_text()) for _, arms in stages for a in arms
             if (R / "diag" / f"{a}.json").exists()}
    if not diags:
        return []
    L = ["## Bits per point and field\n",
         "Nominal = 23 bits per token (8,192 codes x 1,024 levels) x tokens / points. Entropy-coded = (H(code) + H(level)) "
         "per token x tokens / points, with the field's empirical code and level entropies on the diagnostic items (512 "
         "per 2D set, 64 for TGC); an entropy coder with these marginal statistics would reach it. Side information: "
         f"{SIDE_BITS} bits (center and scale in float32) per field and item for C, per field and trajectory for D (spread "
         "over the trajectory's frames in the test split: RiemannCurved 21, PDEBench 11, TGC 2); A and B need none. "
         "Every entropy-coded number below includes the side information.\n",
         "| dataset | field | tokens / point | nominal (A, B) | side C | side D | entropy-coded zero-shot A / B / C / D | "
         "entropy-coded 20k A / B / C / D |", "|---|---|---|---|---|---|---|---|"]
    res["bits"] = {}
    for n in DATASETS:
        a0 = next((a for a in ("A_zs", "A_ft_s0") if ev[a].has(n)), None)
        if a0 is None:
            continue
        js = ev[a0].json(n)
        tpp = js["tokens_per_field"]["mean"] / js["points_per_item"]["mean"]
        bpt = js["bits_per_token"]
        fpt = frames_per_trajectory(n)
        side = dict(A=0.0, B=0.0, C=SIDE_BITS / js["points_per_item"]["mean"],
                    D=(SIDE_BITS / (js["points_per_item"]["mean"] * fpt)) if fpt else None)
        for k, f in enumerate(js["fields"]):
            cells, rec = [], {}
            for _, arms in stages:
                vals = []
                for a in arms:
                    fs = diags.get(a, {}).get("datasets", {}).get(n, {}).get("fields", {}).get(f)
                    if fs is None or side[a[0]] is None:
                        vals.append("–")
                        continue
                    h = fs["morph"]["entropy_bits"] + fs["amplitude"]["entropy_bits"]
                    b = h * tpp + side[a[0]]
                    rec[a] = dict(entropy_bits_per_token=h, bits_per_point=b)
                    vals.append(f"{b:.3f}")
                cells.append(" / ".join(vals))
            res["bits"].setdefault(n, {})[f] = dict(rec, nominal=bpt * tpp, side=side)
            L.append(f"| {LABEL[n] if k == 0 else ''} | {f} | {tpp:.4f} | {bpt * tpp:.3f} | {side['C']:.4f} | "
                     f"{fmt(side['D'], 5)} | {cells[0]} | {cells[1]} |")
    return L + [""]


KEY_FIELDS = [("riemann2d", "rho"), ("riemann2d", "u"), ("riemann2d", "p"), ("pdebench_cns2d", "density"),
              ("pdebench_cns2d", "pressure"), ("pdebench_cns2d", "Vx"), ("well_tgc64", "density"),
              ("well_tgc64", "pressure"), ("well_tgc64", "temperature"), ("well_tgc64", "velocity_x")]


def condensed_diag(diags, groups, title):
    """Key fields x a few diagnostics; each cell lists the arms of `groups` (e.g. zero-shot arms; fine-tuned arms)."""
    groups = [[a for a in g if a in diags] for g in groups]
    groups = [g for g in groups if g]
    if not groups:
        return []
    short = {"riemann2d": "Riemann", "pdebench_cns2d": "PDEBench", "well_tgc64": "TGC"}
    head = "; ".join(" / ".join(a for a in g) for g in groups)
    L = [f"**{title}** (each cell: {head})\n",
         "| field | amplitude levels used | levels per 1 % step | token-only mean error % | reconstructed patch-mean "
         "error % | outer levels % | log-std MAE (nats, token-only) | rel-L1 % (these items) |",
         "|---|---|---|---|---|---|---|---|"]
    for n, f in KEY_FIELDS:
        cols = [[] for _ in range(7)]
        for g in groups:
            vals = [[] for _ in range(7)]
            for a in g:
                fs = diags[a]["datasets"].get(n, {}).get("fields", {}).get(f)
                if fs is None:
                    for v in vals:
                        v.append("–")
                    continue
                per = resolution(diags[a], fs)[2]
                e = fs["errors"]
                vals[0].append(f"{fs['amplitude']['levels_used']}")
                vals[1].append("–" if per is None else (f"{per:.2f}" if per >= 0.01 else f"{per:.0e}"))
                vals[2].append(f"{e['tok']['mean_err_pct']:.2f}")
                vals[3].append(f"{e['rec']['mean_err_pct']:.2f}")
                vals[4].append(f"{100 * fs['amplitude']['outer_frac']:.2f}")
                vals[5].append(f"{e['tok']['logstd_mae']:.3f}")
                vals[6].append(f"{fs['relL1']:.3f}")
            for c, v in zip(cols, vals):
                c.append(" / ".join(v))
        L.append(f"| {short[n]} {f} | " + " | ".join("; ".join(c) for c in cols) + " |")
    return L + [""]


def spread_table():
    """Spread of the per-sample (C) and per-initial-frame (D) statistics on the test split, in units of the field's
    per-dataset scale (from item_norm_tables.py)."""
    p = S / "itemnorm" / "spread.json"
    if not p.exists():
        return []
    sp = json.loads(p.read_text())
    L = ["## What a downstream model would see in the side information (test split)\n",
         "Per field: the per-sample statistics (C, one per frame) and the initial-frame statistics (D, one per "
         "trajectory). Centers: std over samples / trajectories in units of the per-dataset scale sigma_A. Scales "
         f"(floored at {sp['floor_frac']:g} sigma_A): coefficient of variation and p1 / p50 / p99 in units of sigma_A; "
         "floor = share of samples / trajectories at the floor. D drift = where a trajectory's later frames sit in "
         "its initial-frame units: (frame center - initial center) / initial scale and frame scale / initial scale, "
         "p1 / p50 / p99 over frames.\n",
         "| dataset | field | C: center std | C: scale CV | C: scale p1 / p50 / p99 | C: floor % | D: center std | "
         "D: scale CV | D: scale p1 / p50 / p99 | D: floor % | D drift: center p1 / p50 / p99 | D drift: scale ratio "
         "p1 / p50 / p99 |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    q = lambda v: " / ".join(f"{x:.3g}" for x in v)                                   # noqa: E731
    for n in DATASETS:
        d = sp["datasets"].get(n, {}).get("test", {})
        for k, (f, r) in enumerate(d.items()):
            c, dd = r["C"], r["D"]
            L.append(f"| {LABEL[n] if k == 0 else ''} | {f} | {c['center_std']:.3f} | {c['scale_cv']:.2f} | "
                     f"{q(c['scale_p1_p50_p99'])} | {100 * c['floor_frac']:.1f} | {dd['center_std']:.3f} | "
                     f"{dd['scale_cv']:.2f} | {q(dd['scale_p1_p50_p99'])} | {100 * dd['floor_frac']:.1f} | "
                     f"{q(dd['frame_center_drift_p1_p50_p99'])} | {q(dd['frame_scale_ratio_p1_p50_p99'])} |")
    return L + [""]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=str(S / "runs"))
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    arms = (["A_zs", "B_zs"] + [f"{a}_ft_s{s}" for a in "AB" for s in SEEDS] + [f"{a}_ft50k_s0" for a in "AB"]
            + ["C_zs", "D_zs", "C_ft_s0", "D_ft_s0"])
    ev = {a: EvalSet(R / "eval" / a) for a in arms}
    paper = EvalSet(PAPER)
    res = dict(datasets={}, arms=[a for a in arms if all(ev[a].has(n) for n in DATASETS)])
    T1 = ["## Zero-shot: the unmodified checkpoint under A and B (relative L1 %, physical units, full test splits)\n",
          "paper = renders/joint_eval_public/Ariadne_public_fields_geo. B/A with a 95 % paired bootstrap interval over "
          "the test items (test-set noise only). The paper's headline is the mean over fields for the 2D sets and the "
          "pooled value for TGC (bold); the pooled TGC value is dominated by temperature (|x| ~ 400).\n",
          "| dataset | field | paper | A | B | B/A |", "|---|---|---|---|---|---|"]
    T2 = ["## Fine-tuned under each arm (relative L1 %, physical units, full test splits)\n",
          "20k: seeds 0 and 1 (mean, each seed in parentheses), B/A per seed with its 95 % paired bootstrap interval; "
          "A s1/s0 = arm A's seed-to-seed ratio (the training-noise reference). 50k: seed 0, same recipe over a 50k-step "
          "schedule.\n",
          "| dataset | field | A zero-shot | A 20k | B 20k | B/A 20k (s0; s1) | A s1/s0 | A 50k | B 50k | B/A 50k |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    T3 = ["## Arms C (per sample) and D (per trajectory, initial frame) vs A (relative L1 %, full test splits)\n",
          "Zero-shot = the unmodified checkpoint; 20k = seed 0 of the same fine-tune recipe. Ratios against arm A at the "
          "same stage, with 95 % paired bootstrap intervals over the test items.\n",
          "| dataset | field | A zero-shot | C zero-shot | C/A | D zero-shot | D/A | A 20k | C 20k | C/A | D 20k | D/A |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n in DATASETS:
        if not paper.has(n):
            continue
        typ = paper.json(n)["type"]
        rec = dict(type=typ, fields={})
        loaded = {a: ev[a].items(n) for a in arms if ev[a].has(n)}
        ip, Ep, Tp, jp = paper.items(n)
        fields = list(jp["fields"])
        rows = fields + ["mean", "pooled"]
        for a, (ia, Ea, Ta, ja) in loaded.items():
            if not np.array_equal(ia, ip):
                raise SystemExit(f"{n}/{a}: other test items than the paper's evaluation")
        pair = lambda a, b: (ratio_ci(*loaded[a][1:3], *loaded[b][1:3], rng)          # noqa: E731
                             if {a, b} <= set(loaded) else None)
        cmp_zs = pair("A_zs", "B_zs")
        cmp_ft = {s: pair(f"A_ft_s{s}", f"B_ft_s{s}") for s in SEEDS}
        cmp_ft = {s: c for s, c in cmp_ft.items() if c}
        cmp_50 = pair("A_ft50k_s0", "B_ft50k_s0")
        seedA = pair("A_ft_s0", "A_ft_s1")
        cmp_cd = {k: pair(a, b) for k, (a, b) in dict(C_zs=("A_zs", "C_zs"), D_zs=("A_zs", "D_zs"),
                                                      C_ft=("A_ft_s0", "C_ft_s0"), D_ft=("A_ft_s0", "D_ft_s0")).items()}
        head = "pooled" if typ == "grid3d" else "mean"
        for k, f in enumerate(rows):
            j = k if k < len(fields) else f
            v = {a: rel(E, T, j) for a, (_, E, T, _) in loaded.items()}
            v["paper"] = rel(Ep, Tp, j)
            fa = [v[f"A_ft_s{s}"] for s in SEEDS if f"A_ft_s{s}" in v]
            fb = [v[f"B_ft_s{s}"] for s in SEEDS if f"B_ft_s{s}" in v]
            r = dict(values=v, zs=cmp_zs[j] if cmp_zs else None, ft={s: c[j] for s, c in cmp_ft.items()},
                     ft50k=cmp_50[j] if cmp_50 else None, seedA=seedA[j] if seedA else None,
                     A_ft=float(np.mean(fa)) if fa else None, B_ft=float(np.mean(fb)) if fb else None,
                     cd={k: (c[j] if c else None) for k, c in cmp_cd.items()})
            rec["fields"][f] = r
            name = (f"**{f} over fields**" if f == head else f"{f} over fields") if f in ("mean", "pooled") else f
            lab = LABEL[n] if k == 0 else ""
            T1.append(f"| {lab} | {name} | {fmt(v['paper'])} | {fmt(v.get('A_zs'))} | {fmt(v.get('B_zs'))} | "
                      f"{fr(r['zs'])} |")
            ftr = "; ".join(f"{c[j][0]:.2f} [{c[j][1]:.2f}, {c[j][2]:.2f}]" for s, c in cmp_ft.items()) or "–"
            fa_s = f"{r['A_ft']:.3f} ({', '.join(f'{x:.3f}' for x in fa)})" if fa else "–"
            fb_s = f"{r['B_ft']:.3f} ({', '.join(f'{x:.3f}' for x in fb)})" if fb else "–"
            T2.append(f"| {lab} | {name} | {fmt(v.get('A_zs'))} | {fa_s} | {fb_s} | {ftr} | "
                      f"{f'{seedA[j][0]:.2f}' if seedA else '–'} | {fmt(v.get('A_ft50k_s0'))} | "
                      f"{fmt(v.get('B_ft50k_s0'))} | {fr(r['ft50k'])} |")
            cd = r["cd"]
            T3.append(f"| {lab} | {name} | {fmt(v.get('A_zs'))} | {fmt(v.get('C_zs'))} | {fr(cd['C_zs'])} | "
                      f"{fmt(v.get('D_zs'))} | {fr(cd['D_zs'])} | {fmt(v.get('A_ft_s0'))} | {fmt(v.get('C_ft_s0'))} | "
                      f"{fr(cd['C_ft'])} | {fmt(v.get('D_ft_s0'))} | {fr(cd['D_ft'])} |")
        res["datasets"][n] = rec
    L = T1 + [""] + T2 + [""] + T3 + [""]
    L += bits_table(ev, res)
    L += spread_table()

    # ── diagnostics ─────────────────────────────────────────────────────────
    diags = {a: json.loads((R / "diag" / f"{a}.json").read_text()) for a in arms if (R / "diag" / f"{a}.json").exists()}
    res["diag_arms"] = list(diags)
    if diags:
        L.append("## Condensed diagnostics\n")
        L.append("Key fields only (full tables below). Errors in physical units relative to sum |x| (the rel-L1 "
                 "denominator); token-only = the tokenizer's stat heads on the token alone; reconstructed = the mean of "
                 "the decoded values in the patch; levels per 1 % step = the patch-mean change worth 1 % of the field's "
                 "mean |x| divided by the token's amplitude-level spacing there; outer = share of patches on the 8 "
                 "outermost amplitude levels per side (saturation).\n")
        L += condensed_diag(diags, [["A_zs", "B_zs"], ["A_ft_s0", "B_ft_s0"], ["A_ft50k_s0", "B_ft50k_s0"]],
                            "A vs B: zero-shot; 20k (seed 0); 50k")
        L += condensed_diag(diags, [["A_zs", "C_zs", "D_zs"], ["A_ft_s0", "C_ft_s0", "D_ft_s0"]],
                            "A vs C vs D: zero-shot; 20k (seed 0)")
        L.append("## Patch statistics carried by the tokens\n")
        L.append("Per (dataset, field) on evenly spaced test items (512 per 2D set, 64 for TGC). mu, sigma = the true "
                 "patch mean and log-std in the arm's model units; floor = share of patches whose std is floor-dominated "
                 "(var < 1e-4^2 in model units). Errors are in physical units relative to sum |x| (the rel-L1 "
                 "denominator): tok = the tokenizer's stat heads on the token alone, rec = the reconstruction's own "
                 "patch mean / std; log-std MAE in nats (tok head).\n")
        L.append("| dataset | field | arm | mu p1 / p50 / p99 | log-std p1 / p50 / p99 | floor % | mean err tok / rec % | "
                 "std err tok / rec % | log-std MAE | rel-L1 % (these items) |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for n in DATASETS:
            first = True
            fields = next((list(d["datasets"][n]["fields"]) for d in diags.values() if n in d["datasets"]), [])
            for f in fields:
                for a, d in diags.items():
                    fs = d["datasets"].get(n, {}).get("fields", {}).get(f)
                    if not fs:
                        continue
                    mu, ls, e = fs["ranges"]["mu"], fs["ranges"]["logstd"], fs["errors"]
                    L.append(f"| {LABEL[n] if first else ''} | {f} | {a} | {mu['p1']:.4g} / {mu['p50']:.4g} / "
                             f"{mu['p99']:.4g} | {ls['p1']:.2f} / {ls['p50']:.2f} / {ls['p99']:.2f} | "
                             f"{100 * fs['floor_frac']:.1f} | {e['tok']['mean_err_pct']:.3f} / {e['rec']['mean_err_pct']:.3f} | "
                             f"{e['tok']['std_err_pct']:.3f} / {e['rec']['std_err_pct']:.3f} | {e['tok']['logstd_mae']:.3f} | "
                             f"{fs['relL1']:.3f} |")
                    first = False
        L.append("")
        L.append("## Amplitude levels\n")
        L.append("1,024 amplitude levels per token (+ 8,192 morphology codes). used = levels used by the field's "
                 "patches; band = levels whose median decoded mean (token-only head, over all codes) lies inside "
                 "the field's 1-99 % patch-mean band; outer = share of patches on the 8 outermost levels per side; "
                 "rho(amp, mu) = Spearman correlation of level and true patch mean; tokens in box = tokens (of 8.4 M) "
                 "whose token-only (mean, log-std) fall inside the field's 1-99 % box.\n")
        L.append("level spacing = change of the median token-only mean per amplitude level at the field's median patch "
                 "mean (model units, over +-5 levels); 1 % step = the patch-mean change that moves the field by 1 % of "
                 "its mean |x| (0.01 mean|x| / scale for untransformed fields); levels per 1 % step < 1 means the "
                 "amplitude alone cannot resolve the mean to 1 %, the morphology code has to refine it.\n")
        L.append("| dataset | field | arm | levels used | entropy (bits) | level p1 / p50 / p99 | band levels | outer % | "
                 "rho(amp, mu) | rho(amp, log-std) | tokens used | tokens in box | level spacing | 1 % step | "
                 "levels per 1 % step |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for n in DATASETS:
            first = True
            fields = next((list(d["datasets"][n]["fields"]) for d in diags.values() if n in d["datasets"]), [])
            for f in fields:
                for a, d in diags.items():
                    fs = d["datasets"].get(n, {}).get("fields", {}).get(f)
                    if not fs:
                        continue
                    am = fs["amplitude"]
                    band = None
                    if "scan" in d:
                        med = np.asarray(d["scan"]["per_level"]["m0_median"])
                        lo, hi = fs["ranges"]["mu"]["p1"], fs["ranges"]["mu"]["p99"]
                        band = int(((med >= lo) & (med <= hi)).sum())
                    box = d.get("scan", {}).get("boxes", {}).get(f"{n}/{f}", {}).get("tokens_in_box")
                    sm, ss = am["spearman_mu"], am["spearman_logstd"]
                    sp, st1, per = resolution(d, fs)
                    fs["resolution"] = dict(level_spacing=sp, step_1pct=st1, levels_per_1pct=per)
                    L.append(f"| {LABEL[n] if first else ''} | {f} | {a} | {am['levels_used']} | {am['entropy_bits']:.2f} | "
                             f"{am['pct']['p1']:.0f} / {am['pct']['p50']:.0f} / {am['pct']['p99']:.0f} | "
                             f"{band if band is not None else '–'} | {100 * am['outer_frac']:.2f} | "
                             f"{fmt(sm, 3)} | {fmt(ss, 3)} | {fs['tokens_used']:,} | "
                             f"{f'{box:,}' if box is not None else '–'} | {fmt(sp, 4)} | {fmt(st1, 5)} | "
                             f"{fmt(per, 2)} |")
                    first = False
        L.append("")
        L.append("## What a token can express on its own (codebook scan, token-only stat heads)\n")
        L.append("| arm | mean head m0: p0 / p1 / p50 / p99 / p100 | log-std head s0: p0 / p1 / p50 / p99 / p100 |")
        L.append("|---|---|---|")
        for a, d in diags.items():
            if "scan" not in d:
                continue
            m0, s0 = d["scan"]["m0"], d["scan"]["s0"]
            L.append(f"| {a} | {m0['p0']:.2f} / {m0['p1']:.2f} / {m0['p50']:.2f} / {m0['p99']:.2f} / {m0['p100']:.2f} | "
                     f"{s0['p0']:.2f} / {s0['p1']:.2f} / {s0['p50']:.2f} / {s0['p99']:.2f} / {s0['p100']:.2f} |")
        L.append("")

    # ── curves ──────────────────────────────────────────────────────────────
    curves = {}
    for a in "ABCD":
        for s in SEEDS:
            c = val_curve(Path(args.runs) / f"NormTest_{a}_s{s}" / "metrics.jsonl")
            if c:
                curves[f"{a}_s{s}"] = c
        c = val_curve(Path(args.runs) / f"NormTest_{a}_s0_50k" / "metrics.jsonl")
        if c:
            curves[f"{a}_s0_50k"] = c
    res["curves"] = curves
    if curves:
        L.append("## Validation curves (32 fixed windows per dataset; rel-L1 % in physical units)\n")
        L.append("The fixed validation windows are the same for both arms. Step 0 = the unmodified checkpoint under that "
                 "arm's transforms. mean = mean over the dataset's fields.\n")
        for tag, pick in (("20k-step fine-tunes", lambda r: not r.endswith("50k")),
                          ("50k-step fine-tunes", lambda r: r.endswith("50k"))):
            runs = {r: c for r, c in curves.items() if pick(r)}
            if not runs:
                continue
            steps = sorted({st for c in runs.values() for d in c.values() for st in d["step"]})
            every = 4000 if tag.startswith("20k") else 10000
            show = [st for st in steps if st % every == 0 or st == steps[-1]]
            L.append(f"**{tag}**\n")
            L.append("| dataset / field | run | " + " | ".join(f"{st // 1000}k" for st in show) + " |")
            L.append("|---|---|" + "---|" * len(show))
            for n, f in CURVE_FIELDS:
                for k, (run, c) in enumerate(sorted(runs.items())):
                    if n not in c or f not in c[n]:
                        continue
                    d = dict(zip(c[n]["step"], c[n][f]))
                    L.append(f"| {(LABEL[n] + ' / ' + f) if k == 0 else ''} | {run} | "
                             + " | ".join(fmt(d.get(st), 3) for st in show) + " |")
            L.append("")
    gh = gpu_hours()
    res["gpu_hours"] = gh
    if gh:
        L.append(f"## Cost\n\nGPU time of all jobs (sacct elapsed, every raced copy included): **{gh['total']:.2f} GPU-h**.\n")
        L.append("| job | GPU-h |")
        L.append("|---|---|")
        for k, v in sorted(gh["per_key"].items()):
            L.append(f"| {k} | {v:.2f} |")
        L.append("")
    (R / "tables.md").write_text("\n".join(L))
    (R / "results.json").write_text(json.dumps(res, indent=1, default=float))
    print(f"[report] -> {R / 'tables.md'}, {R / 'results.json'}")
    if not args.no_figures:
        figures(res, diags, curves)


def figures(res, diags, curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"A": "#1f6fb4", "B": "#d4552b", "C": "#2e9a4a", "D": "#8a4fbf"}
    # 1. validation curves
    if curves:
        nc = 4
        nr = int(np.ceil(len(CURVE_FIELDS) / nc))
        fig, axs = plt.subplots(nr, nc, figsize=(3.9 * nc, 3.0 * nr), constrained_layout=True, squeeze=False)
        sty = {"s0": ("-", 1.3), "s1": (":", 1.3), "s0_50k": ("--", 1.0)}
        for ax, (n, f) in zip(axs.ravel(), CURVE_FIELDS):
            for run, c in sorted(curves.items()):
                if n in c and f in c[n]:
                    ls, lw = sty[run.split("_", 1)[1]]
                    ax.plot(np.asarray(c[n]["step"]) / 1000, c[n][f], color=col[run[0]], ls=ls, lw=lw,
                            label=f"arm {run[0]}, {run.split('_', 1)[1].replace('_', ', ')}")
            ax.set_yscale("log"); ax.set_xlabel("fine-tune step (k)"); ax.set_title(f"{LABEL[n]} / {f}", fontsize=9)
            ax.set_ylabel("val rel-L1 (%)"); ax.grid(alpha=0.3, which="both"); ax.tick_params(labelsize=7)
        for ax in axs.ravel()[len(CURVE_FIELDS):]:
            ax.axis("off")
        axs.ravel()[0].legend(fontsize=7)
        fig.savefig(R / "fig_val_curves.png", dpi=150); plt.close(fig)
    # 2. amplitude level -> decoded mean (scan) with the fields' patch-mean bands, every arm
    stages = [("zero-shot", [a for a in ("A_zs", "B_zs", "C_zs", "D_zs") if a in diags]),
              ("fine-tuned 20k, seed 0", [a for a in ("A_ft_s0", "B_ft_s0", "C_ft_s0", "D_ft_s0") if a in diags])]
    stages = [(t, arms) for t, arms in stages if arms]
    if "A_zs" in diags and "scan" in diags["A_zs"] and stages:
        short = {"riemann2d": "Riemann", "pdebench_cns2d": "PDEBench", "well_tgc64": "TGC"}
        fig, axs = plt.subplots(1, 1 + len(stages), figsize=(4.6 + 5.6 * len(stages), 6.4), constrained_layout=True,
                                gridspec_kw=dict(width_ratios=[1.0] + [1.25] * len(stages)))
        ax = axs[0]
        pl = diags["A_zs"]["scan"]["per_level"]
        lv = np.arange(len(pl["m0_median"]))
        ax.fill_between(lv, pl["m0_min"], pl["m0_max"], color="0.85", lw=0, label="range over the 8,192 codes")
        ax.plot(lv, pl["m0_median"], color="k", lw=1.1, label="Ariadne (all arms zero-shot): median over codes")
        for a in ("A_ft_s0", "B_ft_s0", "C_ft_s0", "D_ft_s0"):
            if a in diags and "scan" in diags[a]:
                ax.plot(lv, diags[a]["scan"]["per_level"]["m0_median"], color=col[a[0]], ls="--", lw=1.0,
                        label=f"fine-tuned {a[0]} (20k, seed 0)")
        ax.set_xlim(0, 1023); ax.set_xlabel("amplitude level"); ax.set_ylabel("token-only decoded patch mean (model units)")
        ax.set_title("the amplitude level carries the patch mean", fontsize=9); ax.grid(alpha=0.3); ax.legend(fontsize=7)
        lo_t, hi_t = diags["A_zs"]["scan"]["m0"]["p0"], diags["A_zs"]["scan"]["m0"]["p100"]
        XL = (-12.0, 14.0)
        rows = [(n, f) for n in DATASETS for f in diags[stages[0][1][0]]["datasets"].get(n, {}).get("fields", {})]
        for ax, (title, arms) in zip(axs[1:], stages):
            k = len(arms)
            for i, (n, f) in enumerate(rows):
                for j, a in enumerate(arms):
                    fs = diags[a]["datasets"].get(n, {}).get("fields", {}).get(f)
                    if fs is None:
                        continue
                    dy = (j - (k - 1) / 2) * 0.2
                    mu = fs["ranges"]["mu"]
                    p1, p99 = max(mu["p1"], XL[0]), min(mu["p99"], XL[1])
                    ax.plot([p1, max(p99, p1 + 0.02)], [i + dy] * 2, color=col[a[0]], lw=3, solid_capstyle="butt")
                    if XL[0] < mu["p50"] < XL[1]:
                        ax.plot([mu["p50"]], [i + dy], "|", color="k", ms=5)
                    over = f" (p99 {mu['p99']:.3g})" if mu["p99"] > XL[1] else ""
                    ax.text(min(max(mu["p99"], -2.0), XL[1]) + 0.15, i + dy, f"{fs['amplitude']['levels_used']}{over}",
                            va="center", fontsize=5.5, color=col[a[0]])
            for x in (lo_t, hi_t):
                ax.axvline(x, color="0.4", ls=":", lw=0.9)
            ax.set_yticks(range(len(rows))); ax.set_yticklabels([f"{short[n]}/{f}" for n, f in rows], fontsize=8)
            ax.invert_yaxis(); ax.set_xlim(*XL)
            ax.set_xlabel("true patch mean p1-p99, model units (| median; dotted: token mean range)", fontsize=8)
            ax.set_title(f"{title}: " + ", ".join(f"{a[0]}" for a in arms) + " (numbers = amplitude levels used)",
                         fontsize=9)
            ax.grid(alpha=0.3, axis="x")
        handles = [plt.Line2D([], [], color=col[c], lw=3, label=f"arm {c}") for c in "ABCD"]
        axs[-1].legend(handles=handles, fontsize=7, loc="lower right")
        fig.savefig(R / "fig_amplitude_scan.png", dpi=150); plt.close(fig)
    # 3. amplitude histograms per field, every arm of a stage
    for tag, arms in (("zs", ["A_zs", "B_zs", "C_zs", "D_zs"]), ("ft_s0", ["A_ft_s0", "B_ft_s0", "C_ft_s0", "D_ft_s0"])):
        arms = [a for a in arms if a in diags]
        if len(arms) < 2:
            continue
        fl = [(n, f) for n in DATASETS for f in diags[arms[0]]["datasets"].get(n, {}).get("fields", {})]
        nc = 4
        nr = int(np.ceil(len(fl) / nc))
        fig, axs = plt.subplots(nr, nc, figsize=(3.4 * nc, 2.3 * nr), constrained_layout=True)
        for ax, (n, f) in zip(axs.ravel(), fl):
            for a in arms:
                fs = diags[a]["datasets"].get(n, {}).get("fields", {}).get(f)
                if fs is None:
                    continue
                h = np.asarray(fs["amplitude"]["hist"], np.float64)
                ax.step(np.arange(len(h)), h / h.sum(), where="mid", color=col[a[0]], lw=0.9,
                        label=f"{a} ({int((h > 0).sum())} levels)")
            ax.set_yscale("log"); ax.set_title(f"{LABEL[n]} / {f}", fontsize=8); ax.legend(fontsize=5.5)
            ax.tick_params(labelsize=7)
        for ax in axs.ravel()[len(fl):]:
            ax.axis("off")
        fig.savefig(R / f"fig_amplitude_hist_{tag}.png", dpi=150); plt.close(fig)
    print(f"[report] figures -> {R}")


if __name__ == "__main__":
    main()
