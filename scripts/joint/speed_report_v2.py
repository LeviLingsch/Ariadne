#!/usr/bin/env python
"""Speed benchmark v2 report: raw_v2.json of scripts/joint/bench_speed_v2.py -> speed_table.txt, speed_summary.json
(schema read by scripts/joint/results_report.py: rows[] with case / model / prec / tokens_per_field_B1 / b1 / best_enc /
best_dec), speed_bars.png.

  python scripts/joint/speed_report_v2.py --raw renders/speed_benchmark/v2/raw_v2.json [--spread raw_b1.json ...]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

CASE_ORDER = ["riemann", "tg", "shear", "cone16", "cone128", "nasa"]
CASE_TITLE = {"riemann": "RiemannCurved 128^2 (1,024 tokens/field)", "tg": "Taylor-Green 32^3 (4,096 tokens/field)",
              "shear": "Shear 64^3 (32,768 tokens/field for the conv; 32,768 leaves for the GNN)",
              "cone16": "Cone mesh, n_max 16", "cone128": "Cone mesh, n_max 128", "nasa": "NASA-CRM surface, n_max 24"}
PRECS = ["fp32", "tf32", "bf16"]
CONV = {"riemann": "native 2D Phaedra (conv)", "tg": "conv tg16 (Phaedra_TG_16cubed)", "shear": "conv 2x (Phaedra_IEUShear_2x)"}
MAIN_GNN = {"riemann": "CtxDec_riemann_p4_encctx", "tg": "CtxDec_tg_p2_encctx", "shear": "CtxDec_shear_p2_encctx_lr1e4"}
OLD = " [old attn]"


def f2(x, d=2):
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def rng(vals, d=2, suf=""):
    v = [x for x in vals if x is not None and np.isfinite(x)]
    if not v:
        return "-"
    lo, hi = min(v), max(v)
    return f"{lo:.{d}f}{suf}" if abs(hi - lo) < 10 ** -d else f"{lo:.{d}f}-{hi:.{d}f}{suf}"


class Res:
    def __init__(self, j):
        self.j = j
        self.recs = [r for r in j.get("records", [])]
        self.ok = [r for r in self.recs if not r.get("error")]

    def runners(self, case=None):
        out = []
        for c in CASE_ORDER:
            if case is not None and c != case:
                continue
            for r in self.recs:
                if r["case"] == c and r["runner"] not in out:
                    out.append(r["runner"])
        return out

    def get(self, runner, prec, B=None):
        m = [r for r in self.ok if r["runner"] == runner and r["prec"] == prec and (B is None or r["B"] == B)]
        return m[0] if (B is not None and m) else (m if B is None else None)

    def best(self, runner, prec, d):
        m = self.get(runner, prec)
        if not m:
            return None
        key = "enc_tokens_per_s" if d == "enc" else "dec_points_per_s"
        return max(m, key=lambda r: r[key])

    def fail(self, runner, prec):
        m = [r for r in self.recs if r["runner"] == runner and r["prec"] == prec and r.get("error")]
        return m[0] if m else None


def rngl(pairs, d=2, suf=""):
    """[(value, label)] -> 'lo (label) - hi (label)'."""
    v = [(x, l) for x, l in pairs if x is not None and np.isfinite(x)]
    if not v:
        return "-"
    lo, hi = min(v), max(v)
    if abs(hi[0] - lo[0]) < 10 ** -d:
        return f"{lo[0]:.{d}f}{suf}"
    return f"{lo[0]:.{d}f}{suf} ({lo[1]}) to {hi[0]:.{d}f}{suf} ({hi[1]})"


def short(run):
    return run.replace(" (Phaedra_IEUShear_2x)", "").replace(" (Phaedra_TG_16cubed)", "").replace(" (patch-local)", " patch-local")


def ratio_word(t_gnn, t_conv):
    """time ratio -> 'conv 3.1x faster' / 'GNN 1.4x faster'."""
    if not t_gnn or not t_conv:
        return "-"
    r = t_gnn / t_conv
    return f"conv {r:.2f}x faster" if r >= 1 else f"GNN {1 / r:.2f}x faster"


def build(j, spread=None):
    R = Res(j)
    env = j.get("env", {})
    L = []
    S = dict(env=env, rows=[], headline={}, attention={}, train=[], cone_cpu=[], pou=[], ranges={}, compile=[])
    L.append("TOKENIZER SPEED BENCHMARK v2 -- patch-graph (GNN) tokenizers vs conv Phaedra tokenizers")
    L.append(f"ONE job, ONE node: job {env.get('job')} on {env.get('node')} ({env.get('gpu')}; {env.get('nvidia_smi', '')}), "
             f"torch {env.get('torch')}, CUDA {env.get('cuda')}, cuDNN {env.get('cudnn')}, {env.get('cpus')} CPU threads; "
             f"started {env.get('start')}.")
    L.append("Every number below comes from this one run (scripts/joint/bench_speed_v2.py, raw: raw_v2.json).")
    L.append("")
    L.append("What is timed: GPU wall time, torch.cuda.synchronize() around every call, warm-up, median of >= 10 calls, "
             "inference_mode. encode = normalised field on the GPU -> tokens (dequantised latent + FSQ indices); decode = "
             "token latents -> field at every point. conv encode = encoder -> quant_conv -> both FSQs only (no commitment / "
             "entropy loss). GNN geometry (leaves, kNN graph, PoU pairs) is CPU work outside the GPU timings.")
    L.append("Precisions: fp32 = torch defaults (matmul TF32 off, cuDNN conv TF32 on); tf32 = + TF32 matmuls; bf16 = "
             "torch.autocast(bfloat16). GNN bf16 = the joint-run configuration: bf16 autocast with an FP32 quantizer "
             "(encoder head + FSQs), fp32 stat heads and fp32-accumulating index_add_ (ariadne/model/mixed_precision.py). "
             "conv bf16 = plain autocast, as the conv tokenize / eval code runs it.")
    L.append("conv 'fixed' = the current code (q/k/v .contiguous() before SDPA -> fused kernel) = what is deployed now. "
             "conv '[old attn]' = the pre-fix forward swapped in at run time (SDPA math fallback), for reference only.")
    L.append("")

    # ── attention fix checks ──
    L.append("=" * 118)
    L.append("1. ATTENTION FIX: fused kernel, numerical equivalence, token path")
    L.append("=" * 118)
    cc = j.get("code_check", {})
    L.append(f"code check: {json.dumps(cc)}")
    for s in j.get("sdpa", []):
        if s.get("error"):
            L.append(f"  [sdpa] {s.get('runner')}: ERROR {s['error'][:200]}")
            continue
        for p in ("fp32", "bf16"):
            d = s.get(p, {})
            fo = {k: v for k, v in (d.get("fixed_ops") or {}).items() if k.startswith("aten::_scaled") or "fmha" in k.lower()
                  or "flash" in k.lower() or "efficient" in k.lower()} if isinstance(d.get("fixed_ops"), dict) else d.get("fixed_ops")
            oo = {k: v for k, v in (d.get("old_ops") or {}).items() if k.startswith("aten::_scaled") or "math" in k.lower()} \
                if isinstance(d.get("old_ops"), dict) else d.get("old_ops")
            L.append(f"  [{p}] {s['runner']}: restricted to FLASH+EFFICIENT -> fixed: {d.get('fixed_fused_only')}; "
                     f"old: {d.get('old_fused_only')}")
            L.append(f"         dispatched ops, fixed: {fo}")
            L.append(f"         dispatched ops, old  : {oo}")
    S["attention"]["sdpa"] = j.get("sdpa", [])
    L.append("")
    L.append("old vs fixed attention, same weights and input (B=1): tokens identical %, decode of the SAME latent (max |diff|, "
             "rel-L1), fixed run-to-run max |diff|, field rel-L1 % fixed / old")
    for e in j.get("equiv", []):
        if e.get("error"):
            L.append(f"  {e.get('runner')} {e.get('prec')} B={e.get('B')}: {e['error']}")
            continue
        L.append(f"  {e['runner']:32s} {e['prec']:5s} B={e['B']}: tokens {100 * e['tok_agree_both']:.3f}% (morph "
                 f"{100 * e['tok_agree_morph']:.3f} / amp {100 * e['tok_agree_amp']:.3f}); decode same latent max "
                 f"{e['dec_same_latent_max_abs']:.2e}, rel-L1 {e['dec_same_latent_rel_l1']:.2e} (run-to-run "
                 f"{e['dec_fixed_run2run_max_abs']:.1e}); relL1 {e['relL1_fixed']:.4f} / {e['relL1_old']:.4f} %")
    S["attention"]["equiv"] = j.get("equiv", [])
    L.append("")
    L.append("tokens-only conv encode vs the model's own encode (commitment + entropy loss): tokens identical? time")
    for t in j.get("tokens", []):
        if t.get("error"):
            L.append(f"  {t.get('runner')} {t.get('prec')} B={t.get('B')}: {t['error']}")
            continue
        L.append(f"  {t['runner']:32s} {t['prec']:5s} B={t['B']}: tokens identical {t['tokens_identical']}, latent identical "
                 f"{t['latent_identical']}; encode with losses {1e3 * t['enc_full_s']:.2f} ms vs tokens only "
                 f"{1e3 * t['enc_tokens_s']:.2f} ms (+{t['loss_overhead_pct']:.0f}%)")
    S["attention"]["tokens"] = j.get("tokens", [])
    L.append("")

    # ── main table ──
    L.append("=" * 118)
    L.append("2. MAIN TABLE (ms per CALL at B=1; best batch by throughput; memory = working MiB of the call)")
    L.append("=" * 118)
    for case in CASE_ORDER:
        rs = R.runners(case)
        if not rs:
            continue
        L.append(f"\n--- {CASE_TITLE[case]} ---" + ("  (B=1 = one field of the first test item; batches are item-major, "
                                                   "all fields of an item; best = max tokens/s (enc), points/s (dec))"
                                                   if case in ("cone16", "cone128", "nasa") else ""))
        for run in rs:
            p = j.get("params", {}).get(run, {})
            L.append(f"  {run}   params enc {p.get('enc', 0):,} dec {p.get('dec', 0):,}; tokens/field "
                     f"{p.get('tokens_per_sample', 0):,.0f}; points/field {p.get('points_per_sample', 0):,.0f}")
            for prec in PRECS:
                b1 = R.get(run, prec, 1)
                be, bd = R.best(run, prec, "enc"), R.best(run, prec, "dec")
                fl = R.fail(run, prec)
                if b1 is None:
                    if fl:
                        L.append(f"    {prec:5s} B={fl['B']}: {fl['error'][:80]}")
                    continue
                ag = (f" tok=fp32 {100 * b1['tok_agree_both']:.1f}% (m {100 * b1['tok_agree_morph']:.1f}/a "
                      f"{100 * b1['tok_agree_amp']:.1f})") if "tok_agree_both" in b1 else ""
                fail = f"  [stopped: B={fl['B']} {fl['error'][:20]}]" if fl else ""
                if case in ("cone16", "cone128", "nasa"):       # items differ in size: throughput in tokens / points
                    best = (f"best enc {be['enc_tokens_per_s'] / 1e3:8.0f}k tok/s @B{be['B']:<3d} ({be['enc_mem_work_mib']:.0f} MiB)"
                            f"  dec {bd['dec_points_per_s'] / 1e6:6.2f}M pts/s @B{bd['B']:<3d} ({bd['dec_mem_work_mib']:.0f} MiB)")
                else:
                    best = (f"best enc {be['enc_samples_per_s']:8.1f} f/s @B{be['B']:<3d} ({be['enc_ms_per_sample']:.2f} ms/f, "
                            f"{be['enc_mem_work_mib']:.0f} MiB)  dec {bd['dec_samples_per_s']:8.1f} f/s @B{bd['B']:<3d} "
                            f"({bd['dec_ms_per_sample']:.2f} ms/f, {bd['dec_mem_work_mib']:.0f} MiB)")
                L.append(f"    {prec:5s} B=1 enc {1e3 * b1['enc_s']:8.2f} ms ({b1['enc_mem_work_mib']:7.0f} MiB)  dec "
                         f"{1e3 * b1['dec_s']:8.2f} ms ({b1['dec_mem_work_mib']:7.0f} MiB) | {best} | relL1 "
                         f"{b1['relL1_pct']:.3f}%{ag}{fail}")
                S["rows"].append(dict(case=case, model=run, prec=prec, family=b1["family"], attn=("old" if run.endswith(OLD)
                                                                                                 else "fixed") if b1["family"] == "conv" else None,
                                      tokens_per_field_B1=b1["tokens"], points_per_field_B1=b1["points"],
                                      b1=dict(enc_ms=1e3 * b1["enc_s"], dec_ms=1e3 * b1["dec_s"],
                                              enc_mem_mib=b1["enc_mem_work_mib"], dec_mem_mib=b1["dec_mem_work_mib"],
                                              enc_peak_mib=b1["enc_mem_peak_mib"], dec_peak_mib=b1["dec_mem_peak_mib"],
                                              relL1_pct=b1["relL1_pct"], tok_agree_fp32=b1.get("tok_agree_both")),
                                      best_enc=dict(B=be["B"], samples_per_s=be["enc_samples_per_s"],
                                                    tokens_per_s=be["enc_tokens_per_s"], ms_per_sample=be["enc_ms_per_sample"],
                                                    mem_mib=be["enc_mem_work_mib"]),
                                      best_dec=dict(B=bd["B"], samples_per_s=bd["dec_samples_per_s"],
                                                    points_per_s=bd["dec_points_per_s"], ms_per_sample=bd["dec_ms_per_sample"],
                                                    mem_mib=bd["dec_mem_work_mib"]),
                                      stopped=dict(B=fl["B"], why=fl["error"][:100]) if fl else None))
                if case in ("cone16", "cone128", "nasa"):
                    S["rows"][-1]["note"] = ("mesh: batches are item-major (all fields of one test item, then the next); B=1 "
                                             "is one field of the first item. best_* is the batch with the most tokens/s "
                                             "(enc) / points/s (dec); its samples_per_s mixes items of different sizes and "
                                             "can be BELOW the B=1 fields/s (Cone: the B=16 batch contains the 301k-point "
                                             "item). Compare meshes by tokens_per_s / points_per_s.")
    L.append("")

    # ── headline ──
    L.append("=" * 118)
    L.append("3. HEADLINE RATIOS (grids; conv fixed = deployed now vs the case's main GNN; per call at B=1, per field at the "
             "best batch)")
    L.append("=" * 118)
    H = {}
    for case in ("riemann", "tg", "shear"):
        cv, gn = CONV[case], MAIN_GNN[case]
        if not R.get(cv, "bf16"):
            continue
        H[case] = {}
        for prec in PRECS:
            c1, g1, o1 = R.get(cv, prec, 1), R.get(gn, prec, 1), R.get(cv + OLD, prec, 1)
            ce, cd, ge, gd = R.best(cv, prec, "enc"), R.best(cv, prec, "dec"), R.best(gn, prec, "enc"), R.best(gn, prec, "dec")
            oe, od = R.best(cv + OLD, prec, "enc"), R.best(cv + OLD, prec, "dec")
            if not (c1 and g1):
                continue
            h = dict(b1_enc_ms=dict(conv=1e3 * c1["enc_s"], gnn=1e3 * g1["enc_s"], conv_old=1e3 * o1["enc_s"] if o1 else None),
                     b1_dec_ms=dict(conv=1e3 * c1["dec_s"], gnn=1e3 * g1["dec_s"], conv_old=1e3 * o1["dec_s"] if o1 else None),
                     best_enc_ms_per_field=dict(conv=ce["enc_ms_per_sample"], gnn=ge["enc_ms_per_sample"],
                                                conv_old=oe["enc_ms_per_sample"] if oe else None, conv_B=ce["B"], gnn_B=ge["B"],
                                                conv_old_B=oe["B"] if oe else None),
                     best_dec_ms_per_field=dict(conv=cd["dec_ms_per_sample"], gnn=gd["dec_ms_per_sample"],
                                                conv_old=od["dec_ms_per_sample"] if od else None, conv_B=cd["B"], gnn_B=gd["B"],
                                                conv_old_B=od["B"] if od else None))
            h["gnn_over_conv"] = dict(b1_enc=g1["enc_s"] / c1["enc_s"], b1_dec=g1["dec_s"] / c1["dec_s"],
                                      best_enc=ge["enc_ms_per_sample"] / ce["enc_ms_per_sample"],
                                      best_dec=gd["dec_ms_per_sample"] / cd["dec_ms_per_sample"])
            if o1:
                h["gnn_over_conv_old"] = dict(b1_enc=g1["enc_s"] / o1["enc_s"], b1_dec=g1["dec_s"] / o1["dec_s"],
                                              best_enc=ge["enc_ms_per_sample"] / oe["enc_ms_per_sample"] if oe else None,
                                              best_dec=gd["dec_ms_per_sample"] / od["dec_ms_per_sample"] if od else None)
                h["old_over_fixed"] = dict(b1_enc=o1["enc_s"] / c1["enc_s"], b1_dec=o1["dec_s"] / c1["dec_s"],
                                           b1_enc_mem=o1["enc_mem_work_mib"] / max(c1["enc_mem_work_mib"], 1e-9),
                                           b1_dec_mem=o1["dec_mem_work_mib"] / max(c1["dec_mem_work_mib"], 1e-9))
            H[case][prec] = h
            L.append(f"  {case:8s} {prec:5s} B=1  enc: conv {h['b1_enc_ms']['conv']:.2f} vs GNN {h['b1_enc_ms']['gnn']:.2f} ms "
                     f"-> {ratio_word(g1['enc_s'], c1['enc_s'])};  dec: conv {h['b1_dec_ms']['conv']:.2f} vs GNN "
                     f"{h['b1_dec_ms']['gnn']:.2f} ms -> {ratio_word(g1['dec_s'], c1['dec_s'])}")
            L.append(f"  {'':8s} {'':5s} best enc: conv {ce['enc_ms_per_sample']:.2f} ms/f @B{ce['B']} vs GNN "
                     f"{ge['enc_ms_per_sample']:.2f} @B{ge['B']} -> {ratio_word(ge['enc_ms_per_sample'], ce['enc_ms_per_sample'])};"
                     f"  dec: conv {cd['dec_ms_per_sample']:.2f} @B{cd['B']} vs GNN {gd['dec_ms_per_sample']:.2f} @B{gd['B']} -> "
                     f"{ratio_word(gd['dec_ms_per_sample'], cd['dec_ms_per_sample'])}")
            if o1:
                L.append(f"  {'':8s} {'':5s} [old attn conv, B=1: enc {1e3 * o1['enc_s']:.2f} ms ({o1['enc_mem_work_mib']:.0f} MiB), "
                         f"dec {1e3 * o1['dec_s']:.2f} ms ({o1['dec_mem_work_mib']:.0f} MiB): fix = {o1['enc_s'] / c1['enc_s']:.2f}x / "
                         f"{o1['dec_s'] / c1['dec_s']:.2f}x faster; vs GNN the OLD conv was: enc "
                         f"{ratio_word(g1['enc_s'], o1['enc_s'])}, dec {ratio_word(g1['dec_s'], o1['dec_s'])}]")
    S["headline"] = H
    # fastest GNN variant per grid case (bf16, B=1 and best)
    L.append("\n  fastest GNN variant of each grid case (bf16):")
    for case in ("riemann", "tg", "shear"):
        gs = [r for r in R.runners(case) if not r.startswith(("native", "conv"))]
        for d in ("enc", "dec"):
            b1s = [(R.get(g, "bf16", 1), g) for g in gs]
            b1s = [(x[f"{d}_s"], g) for x, g in b1s if x]
            bes = [(R.best(g, "bf16", d), g) for g in gs]
            bes = [(x[f"{d}_ms_per_sample"], g, x["B"]) for x, g in bes if x]
            cv = R.get(CONV[case], "bf16", 1)
            cb = R.best(CONV[case], "bf16", d)
            if b1s and cv:
                t, g = min(b1s)
                tb, gb, Bb = min(bes)
                L.append(f"    {case:8s} {d}: B=1 {g} {1e3 * t:.2f} ms vs conv {1e3 * cv[d + '_s']:.2f} -> "
                         f"{ratio_word(t, cv[d + '_s'])};  best {gb} {tb:.2f} ms/f @B{Bb} vs conv "
                         f"{cb[d + '_ms_per_sample']:.2f} @B{cb['B']} -> {ratio_word(tb, cb[d + '_ms_per_sample'])}")
    L.append("")

    # ── FLOPs ──
    L.append("=" * 118)
    L.append("4. FLOPs per field (FlopCounterMode, B=1, fp32: matmuls, convolutions, attention only)")
    L.append("=" * 118)
    fl = {}
    for case in CASE_ORDER:
        for run in R.runners(case):
            b = R.get(run, "fp32", 1)
            if b and b.get("enc_gflop") is not None:
                fl[run] = (b["enc_gflop"], b["dec_gflop"])
                L.append(f"  {run:44s} enc {b['enc_gflop']:9.2f} GFLOP  dec {b['dec_gflop']:9.2f} GFLOP")
    fr = {}
    for case in ("riemann", "tg", "shear"):
        cv = fl.get(CONV[case])
        gs = [g for g in R.runners(case) if g in fl and not g.startswith(("native", "conv"))]
        if cv and gs:
            fr[case] = dict(enc=[cv[0] / fl[g][0] for g in gs], dec=[cv[1] / fl[g][1] for g in gs], gnns=gs)
            L.append(f"  {case}: conv / GNN FLOP ratio, encode {rng(fr[case]['enc'], 1, 'x')}, decode "
                     f"{rng(fr[case]['dec'], 1, 'x')} (over {', '.join(gs)})")
    S["ranges"]["flop_ratio_conv_over_gnn_B1_fp32"] = fr
    L.append("")

    # ── GNN stage shares ──
    L.append("=" * 118)
    L.append("5. GNN STAGE SHARES (share of the summed stage times; stages timed separately)")
    L.append("=" * 118)
    shares = []
    for p in j.get("parts", []):
        if p.get("error"):
            L.append(f"  {p.get('runner')} {p.get('prec')} B={p.get('B')}: {p['error'][:100]}")
            continue
        es, ds_ = p["enc_stages"], p["dec_stages"]
        te, td = sum(es.values()) or 1, sum(ds_.values()) or 1
        L.append(f"  {p['runner']:34s} {p['prec']:5s} B={p['B']:<3d} encode: " +
                 ", ".join(f"{k} {100 * v / te:.0f}%" for k, v in es.items()))
        L.append(f"  {'':34s} {'':5s} {'':5s} decode: " + ", ".join(f"{k} {100 * v / td:.0f}%" for k, v in ds_.items()))
        if p.get("variants"):
            L.append(f"  {'':34s} {'':5s} {'':5s} variants (ms): " +
                     ", ".join(f"{k} {1e3 * v:.2f}" for k, v in p["variants"].items()))
        shares.append(dict(runner=p["runner"], prec=p["prec"], B=p["B"],
                           enc={k: v / te for k, v in es.items()}, dec={k: v / td for k, v in ds_.items()},
                           variants=p.get("variants")))
    S["ranges"]["stage_shares"] = shares
    L.append("")

    # ── precision gains + token identity ──
    L.append("=" * 118)
    L.append("6. PRECISION: speed-up vs fp32 (same B) and tokens identical to fp32")
    L.append("=" * 118)
    pg = []
    for case in CASE_ORDER:
        for run in R.runners(case):
            for prec in ("tf32", "bf16"):
                for r in (R.get(run, prec) or []):
                    f = R.get(run, "fp32", r["B"])
                    if not f:
                        continue
                    pg.append(dict(runner=run, case=case, family=r["family"], prec=prec, B=r["B"],
                                   enc_x=f["enc_s"] / r["enc_s"], dec_x=f["dec_s"] / r["dec_s"],
                                   tok=r.get("tok_agree_both"), morph=r.get("tok_agree_morph"), amp=r.get("tok_agree_amp")))
    for run in dict.fromkeys(g["runner"] for g in pg):
        for prec in ("tf32", "bf16"):
            g = [x for x in pg if x["runner"] == run and x["prec"] == prec]
            if not g:
                continue
            L.append(f"  {run:44s} {prec}: enc x{rng([x['enc_x'] for x in g])}, dec x{rng([x['dec_x'] for x in g])} over B "
                     f"{[x['B'] for x in g]}; tokens = fp32 {rng([100 * x['tok'] for x in g if x['tok'] is not None], 1, '%')} "
                     f"(B=1: {f2(100 * g[0]['tok'], 1) if g[0]['B'] == 1 and g[0]['tok'] is not None else '-'}%)")
    S["ranges"]["precision"] = pg
    L.append("")

    # ── compile ──
    L.append("=" * 118)
    L.append("7. torch.compile (bf16; conv = fixed attention; eager baseline measured in the same call sequence)")
    L.append("=" * 118)
    for c in j.get("compile", []):
        if c.get("error"):
            L.append(f"  {c['runner']:44s} B={c['B']:<3d} {c['mode']:15s} FAILED {c['error'][:120]}")
            continue
        L.append(f"  {c['runner']:44s} B={c['B']:<3d} {c['mode']:15s} enc {1e3 * c['enc_s']:8.2f} ms (eager "
                 f"{1e3 * c['enc_eager_s']:8.2f}, x{c['enc_eager_s'] / c['enc_s']:.2f})  dec {1e3 * c['dec_s']:8.2f} ms (eager "
                 f"{1e3 * c['dec_eager_s']:8.2f}, x{c['dec_eager_s'] / c['dec_s']:.2f})  compile {c['enc_compile_s']:.0f}+"
                 f"{c['dec_compile_s']:.0f} s  relL1 {c['relL1_pct']:.3f}%")
        S["compile"].append(dict(runner=c["runner"], case=c["case"], family=c["family"], B=c["B"], mode=c["mode"],
                                 enc_ms=1e3 * c["enc_s"], dec_ms=1e3 * c["dec_s"], enc_eager_ms=1e3 * c["enc_eager_s"],
                                 dec_eager_ms=1e3 * c["dec_eager_s"], enc_x=c["enc_eager_s"] / c["enc_s"],
                                 dec_x=c["dec_eager_s"] / c["dec_s"]))
    L.append("")

    # ── meshes: CPU ──
    L.append("=" * 118)
    L.append("8. MESH CPU COST per item (same items for the conv grid route and the GNN geometry; Lustre I/O excluded)")
    L.append("=" * 118)
    geo = j.get("geometry", {})
    cg = j.get("conegrid") or {}
    cg_items = {r["item"]: r for r in cg.get("items", [])}
    for k, v in geo.items():
        if not v.get("items"):
            L.append(f"  {k}: leaves {v.get('leaves_s', 0):.3f} s, geometry total {v.get('leaves_geometry_total_s', 0):.3f} s "
                     f"(kNN {v.get('knn_edges_s', 0):.3f}, PoU pairs 1 thr {v.get('pou_pairs_1thr_s', 0):.3f} / "
                     f"{v.get('threads')} thr {v.get('pou_pairs_nthr_s', 0):.3f}); {v.get('n_leaves', 0):,} leaves, "
                     f"{v.get('n_pou_pairs', 0):,} pairs ({v.get('pairs_per_point', 0):.2f}/pt) -- built ONCE per resolution")
            continue
        L.append(f"  {k}")
        for it in v["items"]:
            gnn = it["build_cells_s"] + it["canonical_s"] + it["leaves_geometry_total_s"]
            g1 = it["build_cells_s"] + it["canonical_s"] + it["knn_edges_s"] + it["pou_pairs_1thr_s"]
            row = dict(case=k.split(" ")[0], item=it["item"], n_points=it["n_points"], n_leaves=it["n_leaves"],
                       n_pou_pairs=it["n_pou_pairs"], gnn_geometry_nthr_s=gnn, gnn_geometry_1thr_s=g1,
                       pou_pairs_1thr_s=it["pou_pairs_1thr_s"], pou_pairs_nthr_s=it["pou_pairs_nthr_s"])
            s = (f"    item {it['item']:4d}: {it['n_points']:8,} pts {it['n_leaves']:7,} leaves {it['n_pou_pairs']:9,} pairs | GNN "
                 f"geometry {gnn:.3f} s ({it['threads']} thr; 1 thr ~{g1:.3f} s; PoU pairs {it['pou_pairs_nthr_s']:.3f} / "
                 f"1 thr {it['pou_pairs_1thr_s']:.3f})")
            if k.startswith("cone") and it["item"] in cg_items:
                c = cg_items[it["item"]]
                grid = c["interp_in_s_all_fields"] + c.get("interp_out_s_all_fields", 0)
                row.update(grid_route_s=grid, grid_interp_in_s=c["interp_in_s_all_fields"],
                           grid_interp_out_s=c.get("interp_out_s_all_fields"), grid_over_gnn_nthr=grid / gnn,
                           grid_over_gnn_1thr=grid / g1)
                s += f" | grid route interp {grid:.3f} s (in {c['interp_in_s_all_fields']:.3f} + out " \
                     f"{c.get('interp_out_s_all_fields', 0):.3f}) = {grid / gnn:.2f}x the GNN geometry ({grid / g1:.2f}x at 1 thr)"
            L.append(s)
            S["cone_cpu"].append(row)
        for cs in ("cone16", "cone128"):
            if k.startswith(cs):
                rows = [r for r in S["cone_cpu"] if r["case"] == cs and "grid_route_s" in r]
                if rows:
                    gm = float(np.mean([r["grid_route_s"] for r in rows])); nm = float(np.mean([r["gnn_geometry_nthr_s"] for r in rows]))
                    n1 = float(np.mean([r["gnn_geometry_1thr_s"] for r in rows]))
                    L.append(f"    mean over the SAME {len(rows)} items: grid route {gm:.3f} s vs GNN geometry {nm:.3f} s "
                             f"(8 thr) / {n1:.3f} s (1 thr) -> {gm / nm:.2f}x / {gm / n1:.2f}x; per item "
                             f"{rng([r['grid_over_gnn_nthr'] for r in rows], 2, 'x')}")
                    S["ranges"][f"{cs}_grid_over_gnn_geometry"] = dict(mean_grid_s=gm, mean_gnn_nthr_s=nm, mean_gnn_1thr_s=n1,
                                                                        ratio_nthr=gm / nm, ratio_1thr=gm / n1,
                                                                        items=[r["item"] for r in rows])
    if cg.get("items"):
        L.append("  conv grid route GPU (2D Phaedra at 128^2, fixed attention, B = 4 fields): " + "; ".join(
            f"item {r['item']}: " + ", ".join(f"{p} {1e3 * r.get(f'gpu_encode_s_{p}_B4', float('nan')):.2f}/"
                                              f"{1e3 * r.get(f'gpu_decode_s_{p}_B4', float('nan')):.2f} ms"
                                              for p in PRECS if f"gpu_encode_s_{p}_B4" in r) for r in cg["items"][:1]))
        L.append("  grid route rel-L1 % per field (item: p/rho/v1/v2): " + "; ".join(
            f"{r['item']}: " + "/".join(f"{v:.2f}" for v in r.get("relL1_pct_fields", {}).values()) for r in cg["items"]))
    L.append("")

    # ── cached PoU ──
    L.append("=" * 118)
    L.append("9. CACHED PoU PAIRS (joint-cache sidecars, ariadne/joint/pou_cache.py) -- per item")
    L.append("=" * 118)
    for p in j.get("pou", []):
        if p.get("error"):
            L.append(f"  {p.get('runner')}: ERROR {p['error'][:300]}")
            continue
        L.append(f"  {p['runner']} on {p['dataset']} (n_max {p['n_max']}, base_div {p['base_div']:g}, overlap {p['overlap']}, "
                 f"knn {p['knn']}); {p.get('pou_summary')}")
        live_geo = next((v for k, v in geo.items() if k.startswith(p["case"] + " ")), {})
        live_items = {it["item"]: it for it in live_geo.get("items", [])}
        for it in p["items"]:
            if it.get("error"):
                L.append(f"    item {it['item']}: ERROR {it['error'][:300]}")
                continue
            lv = live_items.get(it["item"], {})
            live_t = lv.get("build_cells_s", 0) + lv.get("canonical_s", 0) + lv.get("leaves_geometry_total_s", 0)
            ident = all(it.get("identical_to_live", {}).values())
            nf = len([k for k in it if k.startswith("gpu_decode_live_bf16")])
            dl = next((v for k, v in it.items() if k.startswith("gpu_decode_live_bf16")), None)
            dc = next((v for k, v in it.items() if k.startswith("gpu_decode_cached_bf16")), None)
            fill = next((v for k, v in it.items() if k.startswith("gpu_fill_pou_on_device")), None)
            L.append(f"    item {it['item']:4d} (joint test #{it['joint_index']}, {it['n_points']:,} pts, points max|diff| "
                     f"{it.get('points_max_abs_diff')}): sidecar {it['pou_status']}; geometry identical to live {ident}"
                     f"{'' if ident else ' ' + json.dumps(it.get('identical_to_live'))}")
            L.append(f"        CPU per item: live (v1 path, 8 thr) {live_t:.3f} s | cached, warm {it['cached_geometry_warm_s']:.3f} s "
                     f"(cold, 1st open {it['cached_geometry_cold_s']:.3f} s) = {live_t / it['cached_geometry_warm_s']:.1f}x less | "
                     f"same leaves + live pairs 8 thr {it['cache_leaves_live_pairs_nthr_s']:.3f} s")
            L.append(f"        cached steps (warm): points {it['step_points_read_s']:.3f}, patch cache {it['step_patch_cache_s']:.3f}, "
                     f"canonical {it['step_canonical_s']:.3f}, pairs from sidecar {it['step_pou_pairs_from_sidecar_s']:.3f} s; "
                     f"u on the GPU instead: CPU {it['cached_u_on_device_cpu_s']:.3f} s + GPU fill {1e3 * (fill or float('nan')):.2f} ms")
            L.append(f"        GPU decode (bf16, all fields of the item): live geometry {1e3 * (dl or float('nan')):.2f} ms vs cached "
                     f"{1e3 * (dc or float('nan')):.2f} ms; fp32 output max|cached - live| {it.get('decode_cached_vs_live_max_abs_fp32')}")
            S["pou"].append(dict(runner=p["runner"], item=it["item"], n_points=it["n_points"], status=it["pou_status"],
                                 identical=ident, live_geometry_s=live_t, cached_warm_s=it["cached_geometry_warm_s"],
                                 cached_cold_s=it["cached_geometry_cold_s"], cached_u_on_device_cpu_s=it["cached_u_on_device_cpu_s"],
                                 gpu_decode_live_bf16_s=dl, gpu_decode_cached_bf16_s=dc,
                                 decode_cached_vs_live_max_abs_fp32=it.get("decode_cached_vs_live_max_abs_fp32")))
    L.append("")

    # ── training ──
    L.append("=" * 118)
    L.append("10. CONV TRAINING STEP, old vs fixed attention (bf16 autocast forward = accelerate mixed_precision='bf16'; "
             "per-GPU batch of the config; random init)")
    L.append("  peak (fwd+bwd) = max allocated memory during forward + backward, measured before the optimizer's first step, "
             "so the optimizer state (AdEMAMix, as both systems use: up to 3 fp32 buffers = +12 bytes/param) is NOT included; EMA, grad clipping and data loading are not run.")
    L.append("=" * 118)
    tr = j.get("train", [])
    for name in dict.fromkeys(t.get("model") for t in tr):
        g = {t.get("attn"): t for t in tr if t.get("model") == name}
        fx, od = g.get("fixed"), g.get("old")
        if fx is None:
            L.append(f"  {name}: {json.dumps(g)[:300]}")
            continue

        def desc(t):
            if t is None:
                return "-"
            if t.get("error"):
                return f"{t['error']} {t.get('oom_msg', '')[:90]}"
            return (f"fwd+bwd {1e3 * t['fwd_bwd_s']:8.1f} ms, +optimizer step {1e3 * t['fwd_bwd_step_s']:8.1f} ms "
                    f"({t['samples_per_s']:.1f} samples/s), peak (fwd+bwd) {t['fwd_bwd_mem_peak_mib'] / 1024:.2f} GiB")
        L.append(f"  {name}  B={fx['B']} input {fx.get('input')} params {fx.get('params', 0):,} (optimizer state, not in the "
                 f"peak: up to +{12 * fx.get('params', 0) / 2 ** 30:.2f} GiB)")
        L.append(f"    fixed: {desc(fx)}")
        L.append(f"    old  : {desc(od)}")
        row = dict(model=name, B=fx["B"], fixed=fx, old=od)
        if od and not od.get("error") and not fx.get("error"):
            row.update(step_speedup=od["fwd_bwd_step_s"] / fx["fwd_bwd_step_s"], fwd_bwd_speedup=od["fwd_bwd_s"] / fx["fwd_bwd_s"],
                       mem_ratio=od["fwd_bwd_mem_peak_mib"] / fx["fwd_bwd_mem_peak_mib"])
            L.append(f"    -> the fix makes the training step {row['step_speedup']:.2f}x faster (fwd+bwd {row['fwd_bwd_speedup']:.2f}x) "
                     f"and uses {row['mem_ratio']:.1f}x less peak memory; loss first call fixed {fx.get('loss_first'):.6f} vs old "
                     f"{od.get('loss_first'):.6f}")
        S["train"].append(row)
    L.append("")

    if spread:
        L.append("=" * 118)
        L.append("11. NODE-TO-NODE SPREAD (B=1, same code, other jobs/nodes vs this run)")
        L.append("=" * 118)
        for sp in spread:
            R2 = Res(sp)
            e2 = sp.get("env", {})
            diffs = []
            for r in R2.ok:
                if r["B"] != 1:
                    continue
                a = R.get(r["runner"], r["prec"], 1)
                if a:
                    diffs.append((r["runner"], r["prec"], r["enc_s"] / a["enc_s"], r["dec_s"] / a["dec_s"], a["case"]))
            L.append(f"  job {e2.get('job')} on {e2.get('node')}: time ratio other/main, encode {rng([d[2] for d in diffs])}, "
                     f"decode {rng([d[3] for d in diffs])} over {len(diffs)} (runner, prec) pairs")
            for lab, cases, precs in (("small grids (riemann, tg), bf16", ("riemann", "tg"), ("bf16",)),
                                      ("small grids (riemann, tg), fp32 + tf32", ("riemann", "tg"), ("fp32", "tf32")),
                                      ("shear + meshes, all precisions", ("shear", "cone16", "cone128", "nasa"), PRECS)):
                v = [d for d in diffs if d[4] in cases and d[1] in precs]
                if v:
                    L.append(f"     {lab}: encode {rng([d[2] for d in v])}, decode {rng([d[3] for d in v])} "
                             f"(conv and GNN rows together; <1 = faster on {e2.get('node')})")
            for d in diffs:
                L.append(f"     {d[0]:44s} {d[1]:5s} enc x{d[2]:.2f} dec x{d[3]:.2f}")
            diffs = [d[:4] for d in diffs]
            L.append(f"  B=1 headline pairs on {e2.get('node')} (vs this run):")
            hl = []
            for case in ("riemann", "tg", "shear"):
                for prec in PRECS:
                    c2, g2 = R2.get(CONV[case], prec, 1), R2.get(MAIN_GNN[case], prec, 1)
                    c1, g1 = R.get(CONV[case], prec, 1), R.get(MAIN_GNN[case], prec, 1)
                    if c2 and g2 and c1 and g1:
                        L.append(f"     {case:8s} {prec:5s} encode {ratio_word(g2['enc_s'], c2['enc_s'])} (here "
                                 f"{ratio_word(g1['enc_s'], c1['enc_s'])}); decode {ratio_word(g2['dec_s'], c2['dec_s'])} (here "
                                 f"{ratio_word(g1['dec_s'], c1['dec_s'])})")
                        hl.append(dict(case=case, prec=prec, gnn_over_conv_enc=g2["enc_s"] / c2["enc_s"],
                                       gnn_over_conv_dec=g2["dec_s"] / c2["dec_s"]))
            S.setdefault("spread", []).append(dict(env=e2, ratios=diffs, headline_b1=hl))
    head = summary(R, S, j)
    S["summary_lines"] = head
    return "\n".join(L[:8] + ["=" * 118, "0. SUMMARY (every figure from the tables below, labelled with precision and batch)",
                              "=" * 118] + head + [""] + L[8:]) + "\n", S


def summary(R, S, j):
    """Plain-language summary lines computed from the tables."""
    out = []
    H = S["headline"]
    name = {"riemann": "RiemannCurved 128^2", "tg": "Taylor-Green 32^3", "shear": "Shear 64^3"}
    out.append("Headline (conv with the fixed attention = deployed now, vs the case's main GNN, same job/node):")
    for case in ("riemann", "tg", "shear"):
        if case not in H:
            continue
        for prec in ("bf16", "fp32", "tf32"):
            h = H[case].get(prec)
            if not h:
                continue
            g = h["gnn_over_conv"]
            out.append(f"  {name[case]:20s} {prec}: B=1 encode {ratio_word(g['b1_enc'], 1)}, decode {ratio_word(g['b1_dec'], 1)}; "
                       f"best batch encode {ratio_word(g['best_enc'], 1)}, decode {ratio_word(g['best_dec'], 1)} "
                       f"({MAIN_GNN[case]} vs {CONV[case]})")
    # same-B comparison at every batch size both models ran (review 30 Sep: the GNN's lead on Taylor-Green is B=1 only)
    for case in ("riemann", "tg", "shear"):
        for prec in ("bf16", "fp32"):
            pb = []
            for c in sorted((r for r in R.ok if r["runner"] == CONV[case] and r["prec"] == prec), key=lambda r: r["B"]):
                g = R.get(MAIN_GNN[case], prec, c["B"])
                if g:
                    pb.append((c["B"], g["enc_s"] / c["enc_s"], g["dec_s"] / c["dec_s"]))
            if pb:
                out.append(f"  {name[case]:20s} {prec} per batch, GNN time / conv time at the same B (>1 = conv faster): encode "
                           + ", ".join(f"B{b} {e:.2f}" for b, e, _ in pb) + "; decode "
                           + ", ".join(f"B{b} {d:.2f}" for b, _, d in pb))
    out.append("  NOTE fp32 = torch defaults: cuDNN convolutions (the bulk of the conv models) already run on TF32 tensor cores, "
               "while the GNN's matmuls run in full fp32. tf32 (TF32 matmuls too) is the like-for-like full-precision "
               "comparison; bf16 is the deployed setting. B=1 grid rows are kernel-launch bound (see section 11).")
    out.append("  With the OLD (unfused) conv attention, as v1 measured it:")
    for case in ("riemann", "tg", "shear"):
        h = H.get(case, {}).get("bf16")
        if h and h.get("gnn_over_conv_old"):
            g = h["gnn_over_conv_old"]
            out.append(f"  {name[case]:20s} bf16: B=1 encode {ratio_word(g['b1_enc'], 1)}, decode {ratio_word(g['b1_dec'], 1)}")
    out.append("Attention fix, conv inference (old / fixed time at B=1 and per field at each version's best batch; working memory old / fixed at B=1):")
    for case in ("riemann", "tg", "shear"):
        for prec in ("fp32", "bf16"):
            h = H.get(case, {}).get(prec)
            if h and h.get("old_over_fixed"):
                o = h["old_over_fixed"]
                be, bd = h.get("best_enc_ms_per_field", {}), h.get("best_dec_ms_per_field", {})
                bb = (f"; best batch (per field) encode x{be['conv_old'] / be['conv']:.2f} (B{be['conv_old_B']} -> B{be['conv_B']}), "
                      f"decode x{bd['conv_old'] / bd['conv']:.2f} (B{bd['conv_old_B']} -> B{bd['conv_B']})"
                      if be.get("conv_old") and bd.get("conv_old") else "")
                out.append(f"  {CONV[case]:34s} {prec}: encode x{o['b1_enc']:.2f}, decode x{o['b1_dec']:.2f} faster with the fix "
                           f"(<1 = slower); memory x{o['b1_enc_mem']:.1f} / x{o['b1_dec_mem']:.1f} less{bb}")
    tr = [t for t in S["train"] if t.get("step_speedup")]
    fails = [t for t in S["train"] if t.get("old") and t["old"].get("error")]
    if tr or fails:
        out.append("Attention fix, conv TRAINING step (fwd + bwd + optimizer step, bf16 autocast, config batch; peak = max "
                   "allocated during fwd + bwd, before the optimizer state exists):")
        for t in S["train"]:
            fx, od = t["fixed"], t.get("old")
            if t.get("step_speedup"):
                out.append(f"  {t['model']:50s} B={t['B']}: {1e3 * od['fwd_bwd_step_s']:.1f} -> {1e3 * fx['fwd_bwd_step_s']:.1f} ms "
                           f"(x{t['step_speedup']:.2f}), peak {od['fwd_bwd_mem_peak_mib'] / 1024:.2f} -> "
                           f"{fx['fwd_bwd_mem_peak_mib'] / 1024:.2f} GiB")
            elif od and od.get("error") and not fx.get("error"):
                out.append(f"  {t['model']:50s} B={t['B']}: old = {od['error']} on 24 GiB; fixed {1e3 * fx['fwd_bwd_step_s']:.1f} ms, "
                           f"peak {fx['fwd_bwd_mem_peak_mib'] / 1024:.2f} GiB")
    fr = S["ranges"].get("flop_ratio_conv_over_gnn_B1_fp32", {})
    for c, v in fr.items():
        pe = list(zip(v["enc"], map(short, v["gnns"])))
        pd = list(zip(v["dec"], map(short, v["gnns"])))
        out.append(f"FLOPs per field, conv / GNN (B=1, fp32), {name[c]}: encode {rngl(pe, 1, 'x')}; decode {rngl(pd, 1, 'x')}")
    sh = [x for x in S["ranges"].get("stage_shares", []) if x["runner"].startswith("CtxDec")]
    for prec in ("fp32", "bf16"):
        for Bsel, lab in ((lambda s: s["B"] == 1, "B=1"), (lambda s: s["B"] != 1, "best B (>1)")):
            parts = []
            for key, part, sh_name in (("per-leaf GNN encoder", "enc", "per-leaf encoder / encode"),
                                       ("encoder-context hops", "enc", "encoder-context hops / encode"),
                                       ("FiLM field on PoU pairs", "dec", "PoU field / decode"),
                                       ("stat heads + token mixer", "dec", "token mixer / decode")):
                v = [(100 * x[part][key], short(x["runner"]) + (f" B{x['B']}" if x["B"] != 1 else ""))
                     for x in sh if key in x[part] and x["prec"] == prec and Bsel(x)]
                if v:
                    parts.append(f"{sh_name} {rngl(v, 0, '%')}")
            if parts:
                out.append(f"GNN stage shares (context models), {prec} {lab}: " + "; ".join(parts))
    pg = [x for x in S["ranges"].get("precision", []) if not x["runner"].endswith(OLD)]
    for prec in ("bf16", "tf32"):
        for run in dict.fromkeys(x["runner"] for x in pg):
            g = [x for x in pg if x["runner"] == run and x["prec"] == prec]
            if not g:
                continue
            b1 = next((x for x in g if x["B"] == 1), None)
            bb = max(g, key=lambda x: x["B"])
            tok = [100 * x["tok"] for x in g if x["tok"] is not None]
            out.append(f"{prec} vs fp32, {short(run)}: B=1 encode x{f2(b1['enc_x']) if b1 else '-'}, decode "
                       f"x{f2(b1['dec_x']) if b1 else '-'}; B={bb['B']} encode x{bb['enc_x']:.2f}, decode x{bb['dec_x']:.2f}; "
                       f"tokens identical to fp32 {rng(tok, 1, '%')} over B {[x['B'] for x in g]}")
    cp = S["compile"]
    for fam in ("gnn", "conv"):
        for mode in ("default", "reduce-overhead"):
            g = [c for c in cp if c["family"] == fam and c["mode"] == mode]
            if g:
                out.append(f"torch.compile {mode}, {fam} (bf16) vs eager: encode "
                           f"{rngl([(c['enc_x'], short(c['runner']) + ' B' + str(c['B'])) for c in g], 2, 'x')}; decode "
                           f"{rngl([(c['dec_x'], short(c['runner']) + ' B' + str(c['B'])) for c in g], 2, 'x')}")
    for case in ("riemann", "tg", "shear"):
        for c in [c for c in cp if c["runner"] == CONV[case]]:
            g = next((x for x in cp if x["runner"] == MAIN_GNN[case] and x["B"] == c["B"] and x["mode"] == c["mode"]), None)
            if g:
                out.append(f"compiled ({c['mode']}, bf16, B={c['B']}), {name[case]}: encode conv {c['enc_ms']:.2f} vs GNN "
                           f"{g['enc_ms']:.2f} ms -> {ratio_word(g['enc_ms'], c['enc_ms'])}; decode conv {c['dec_ms']:.2f} vs GNN "
                           f"{g['dec_ms']:.2f} ms -> {ratio_word(g['dec_ms'], c['dec_ms'])}")
    for cs in ("cone16", "cone128"):
        r = S["ranges"].get(f"{cs}_grid_over_gnn_geometry")
        if r:
            out.append(f"Cone CPU per item ({cs} leaves), the SAME items {r['items']}: conv grid route interpolation "
                       f"{r['mean_grid_s']:.3f} s vs GNN geometry {r['mean_gnn_nthr_s']:.3f} s (8 threads) / "
                       f"{r['mean_gnn_1thr_s']:.3f} s (1 thread) = {r['ratio_nthr']:.2f}x / {r['ratio_1thr']:.2f}x")
    po = [p for p in S["pou"] if p.get("cached_warm_s")]
    for run in dict.fromkeys(p["runner"] for p in po):
        g = [p for p in po if p["runner"] == run]
        dd = [p.get("decode_cached_vs_live_max_abs_fp32") for p in g if p.get("decode_cached_vs_live_max_abs_fp32") is not None]
        out.append(f"Cached PoU pairs, {run}: per-item CPU geometry {rng([p['live_geometry_s'] for p in g], 3, ' s')} live -> "
                   f"{rng([p['cached_warm_s'] for p in g], 3, ' s')} cached (warm; "
                   f"{rng([p['live_geometry_s'] / p['cached_warm_s'] for p in g], 1, 'x')} less) / "
                   f"{rng([p['cached_cold_s'] for p in g], 3, ' s')} cold first open "
                   f"({rng([p['live_geometry_s'] / p['cached_cold_s'] for p in g], 1, 'x')} less), identical geometry "
                   f"{all(p['identical'] for p in g)}, sidecar status {sorted({p['status'] for p in g})}"
                   + (f"; fp32 decode max|cached - live| <= {max(dd):.1e} (index_add_ atomics; geometry arrays "
                      f"bit-identical)" if dd else ""))
    return out


def bars(S, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cases = [c for c in ("riemann", "tg", "shear") if c in S["headline"]]
    if not cases:
        return
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    cols = {"conv (fixed, deployed)": ("#2a6fb0", "conv"), "conv (old attention)": ("#9bbbe0", "conv_old"),
            "GNN (main)": ("#d9822b", "gnn")}
    for row, (kind, ylab) in enumerate((("b1_{d}_ms", "ms per call, B=1, bf16"),
                                        ("best_{d}_ms_per_field", "ms per field at the best batch, bf16"))):
        for ax, d in zip(axes[row], ("enc", "dec")):
            x = np.arange(len(cases))
            w = 0.26
            for k, (lab, (col, key)) in enumerate(cols.items()):
                v = [S["headline"][c].get("bf16", {}).get(kind.format(d=d), {}).get(key) or np.nan for c in cases]
                ax.bar(x + (k - 1) * w, v, w, label=lab, color=col)
                for xi, vi in zip(x, v):
                    if np.isfinite(vi):
                        ax.text(xi + (k - 1) * w, vi, f"{vi:.1f}", ha="center", va="bottom", fontsize=7)
            ax.set_xticks(x, [{"riemann": "Riemann 128²", "tg": "Taylor-Green 32³", "shear": "Shear 64³"}[c] for c in cases])
            ax.set_ylabel(ylab)
            ax.set_title({"enc": "encode", "dec": "decode"}[d] + (" (B=1)" if row == 0 else " (best batch)"))
            ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="renders/speed_benchmark/v2/raw_v2.json")
    ap.add_argument("--spread", nargs="*", default=[])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    raw = Path(a.raw)
    j = json.loads(raw.read_text())
    sp = [json.loads(Path(p).read_text()) for p in a.spread]
    txt, S = build(j, sp)
    out = Path(a.out) if a.out else raw.parent
    (out / "speed_table.txt").write_text(txt)
    (out / "speed_summary.json").write_text(json.dumps(S, indent=1, default=float))
    try:
        bars(S, out / "speed_bars.png")
    except Exception as e:                                  # noqa: BLE001
        print("bars failed:", e)
    print(txt)


if __name__ == "__main__":
    main()
