#!/usr/bin/env python
"""Merge the raw_*.json files of bench_tokenizer_speed.py into the speed table (txt + json) and a bar chart.

  python scripts/joint/speed_report.py --dir renders/speed_benchmark
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

CASE_ORDER = ["riemann", "tg", "shear", "cone16", "cone128", "nasa"]
CASE_TITLE = {"riemann": "RiemannCurved 128^2 (1,024 tokens/field)", "tg": "Taylor-Green 32^3 (4,096 tokens/field)",
              "shear": "Shear 64^3 (32,768 tokens/field)", "cone16": "Cone mesh, n_max 16",
              "cone128": "Cone mesh, n_max 128", "nasa": "NASA-CRM surface, n_max 24"}
PRECS = ["fp32", "tf32", "bf16"]
SO_FAR = {
    "native 2D Phaedra (conv)": "fp32 (torch defaults: cuDNN TF32 convs on, matmul TF32 off; reconstruct2d, no autocast)",
    "conv 2x (Phaedra_IEUShear_2x)": "bf16 autocast (eval_patch_gnn_ae.conv_recon / tokenize_dataset)",
    "conv tg16 (Phaedra_TG_16cubed)": "bf16 autocast (eval_patch_gnn_ae.conv_recon)",
    "_gnn": "fp32, no autocast, matmul TF32 off (eval_tok_pointclouds / eval_context_decoder[_3d]; the 3D eval sets "
            "allow_tf32=False explicitly). Trained with TF32 matmuls on (train_context_decoder / train_patch_gnn_ae).",
}


def fmt_n(x, d=1):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "-"
    for u, s in ((1e9, "G"), (1e6, "M"), (1e3, "k")):
        if abs(x) >= u:
            return f"{x / u:.{d}f}{s}"
    return f"{x:.{d}f}"


def load(d):
    res = dict(records=[], parts=[], profile={}, geometry={}, params={}, compile=[], selfcheck={}, conegrid=None,
               env={})
    for f in sorted(Path(d).glob("raw_*.json")):
        if "smoke" in f.name:
            continue
        j = json.loads(f.read_text())
        tag = f.stem[4:]
        comp = j.get("compile", [])
        if tag == "compile":                      # its CUDA-graph runs failed (output reuse); compile_ro redoes them
            comp = [c for c in comp if c.get("mode") != "reduce-overhead"]
        j["compile"] = comp
        res["records"] += j.get("records", [])
        res["parts"] += j.get("parts", [])
        res["profile"].update(j.get("profile", {}))
        res["geometry"].update(j.get("geometry", {}))
        res["params"].update(j.get("params", {}))
        res["compile"] += j.get("compile", [])
        res["selfcheck"][tag] = j.get("selfcheck")
        res["env"][tag] = j.get("env")
        if j.get("conegrid"):
            res["conegrid"] = j["conegrid"]
    return res


def runners_in_order(res):
    seen = []
    for c in CASE_ORDER:
        for r in res["records"]:
            if r["case"] == c and r["runner"] not in seen:
                seen.append(r["runner"])
    return seen


def pick(res, runner, prec, B=None, best=None):
    ok = [r for r in res["records"] if r["runner"] == runner and r["prec"] == prec and not r.get("error")]
    if not ok:
        return None
    if B is not None:
        m = [r for r in ok if r["B"] == B]
        return m[0] if m else None
    key = "enc_tokens_per_s" if best == "enc" else "dec_points_per_s"
    return max(ok, key=lambda r: r[key])


def main_table(res):
    L = []
    rows_json = []
    hdr = (f"{'model':38s} {'prec':5s} {'params enc/dec':>15s} {'tok/field':>9s} {'pts/field':>9s} | "
           f"{'enc B=1':>9s} {'dec B=1':>9s} {'encMiB':>7s} {'decMiB':>7s} | "
           f"{'enc best fields/s':>18s} {'dec best fields/s':>18s} | {'enc tok/s':>9s} {'dec pts/s':>9s} | {'relL1%':>7s} {'tok=fp32':>8s}")
    for case in CASE_ORDER:
        rs = [r for r in runners_in_order(res) if res["params"].get(r, {}).get("case") == case]
        if not rs:
            continue
        L.append(f"\n--- {CASE_TITLE[case]}")
        L.append(hdr)
        for run in rs:
            p = res["params"][run]
            for prec in PRECS:
                r1 = pick(res, run, prec, B=1)
                be = pick(res, run, prec, best="enc")
                bd = pick(res, run, prec, best="dec")
                if r1 is None and be is None:
                    continue
                oom = [r["B"] for r in res["records"] if r["runner"] == run and r["prec"] == prec and r.get("error")]
                e1 = f"{1e3 * r1['enc_s']:8.2f}m" if r1 else "-"
                d1 = f"{1e3 * r1['dec_s']:8.2f}m" if r1 else "-"
                em = f"{r1['enc_mem_work_mib']:7.0f}" if r1 else "-"
                dm = f"{r1['dec_mem_work_mib']:7.0f}" if r1 else "-"
                ebs = f"{be['enc_samples_per_s']:9.1f}/s @B{be['B']:<4d}" if be else "-"
                dbs = f"{bd['dec_samples_per_s']:9.1f}/s @B{bd['B']:<4d}" if bd else "-"
                agr = f"{100 * r1['tok_agree_both']:7.2f}%" if r1 and "tok_agree_both" in r1 else ("   ref  " if prec == "fp32" else "-")
                L.append(f"{run:38s} {prec:5s} {fmt_n(p['enc']):>7s}/{fmt_n(p['dec']):<7s} {fmt_n(r1['tokens'] if r1 else p['tokens_per_sample']):>9s} "
                         f"{fmt_n(r1['points'] if r1 else p['points_per_sample']):>9s} | {e1:>9s} {d1:>9s} {em:>7s} {dm:>7s} | {ebs:>18s} {dbs:>18s} | "
                         f"{fmt_n(be['enc_tokens_per_s']) if be else '-':>9s} {fmt_n(bd['dec_points_per_s']) if bd else '-':>9s} | "
                         f"{r1['relL1_pct'] if r1 else float('nan'):7.3f} {agr:>8s}"
                         + (f"   (stopped at B={oom[0]}: {'OOM' if 'OOM' in str([r.get('error') for r in res['records'] if r['runner'] == run and r['prec'] == prec and r.get('error')]) else 'error'})" if oom else ""))
                rows_json.append(dict(model=run, case=case, prec=prec, family=p["family"], params=dict(enc=p["enc"], dec=p["dec"]),
                                      tokens_per_field_B1=r1["tokens"] if r1 else None, points_per_field_B1=r1["points"] if r1 else None,
                                      tokens_per_field_pool_mean=p["tokens_per_sample"], points_per_field_pool_mean=p["points_per_sample"],
                                      b1=dict(enc_ms=1e3 * r1["enc_s"], dec_ms=1e3 * r1["dec_s"],
                                              enc_work_mib=r1["enc_mem_work_mib"], dec_work_mib=r1["dec_mem_work_mib"],
                                              enc_peak_mib=r1["enc_mem_peak_mib"], dec_peak_mib=r1["dec_mem_peak_mib"],
                                              enc_gflop=r1.get("enc_gflop"), dec_gflop=r1.get("dec_gflop")) if r1 else None,
                                      best_enc=dict(B=be["B"], samples_per_s=be["enc_samples_per_s"], tokens_per_s=be["enc_tokens_per_s"],
                                                    points_per_s=be["enc_points_per_s"],
                                                    ms_per_field=1e3 * (r1["tokens"] if r1 else be["tokens"] / be["B"]) / be["enc_tokens_per_s"],
                                                    work_mib=be["enc_mem_work_mib"]) if be else None,
                                      best_dec=dict(B=bd["B"], samples_per_s=bd["dec_samples_per_s"], tokens_per_s=bd["dec_tokens_per_s"],
                                                    points_per_s=bd["dec_points_per_s"],
                                                    ms_per_field=1e3 * (r1["points"] if r1 else bd["points"] / bd["B"]) / bd["dec_points_per_s"],
                                                    work_mib=bd["dec_mem_work_mib"]) if bd else None,
                                      relL1_pct_at_best_enc_B=be["relL1_pct"] if be else None,
                                      tok_agree_vs_fp32=be.get("tok_agree_both") if be else None,
                                      amp_agree_vs_fp32=be.get("tok_agree_amp") if be else None,
                                      stopped_at=oom[0] if oom else None))
    return L, rows_json


def precision_table(res):
    L = ["\n=== PRECISION EFFECTS (same fields, same batch = the largest B run in all three precisions): rel-L1 of the "
         "benchmark fields, and tokens identical to fp32 (morph index, amp index); |d amp| = mean |amp level change|",
         f"{'model':38s} {'B':>4s} {'relL1 fp32':>10s} {'tf32':>7s} {'bf16':>7s} | {'tf32 morph/amp same':>20s} "
         f"{'bf16 morph/amp same':>20s} {'bf16 |d amp|':>12s}"]
    for run in runners_in_order(res):
        Bs = [set(r["B"] for r in res["records"] if r["runner"] == run and r["prec"] == p and not r.get("error"))
              for p in PRECS]
        common = set.intersection(*Bs) if all(Bs) else set()
        if not common:
            continue
        B = max(common)
        r = {p: pick(res, run, p, B=B) for p in PRECS}
        L.append(f"{run:38s} {B:4d} {r['fp32']['relL1_pct']:10.3f} {r['tf32']['relL1_pct']:7.3f} {r['bf16']['relL1_pct']:7.3f} | "
                 f"{100 * r['tf32']['tok_agree_morph']:9.1f}/{100 * r['tf32']['tok_agree_amp']:5.1f} %    "
                 f"{100 * r['bf16']['tok_agree_morph']:9.1f}/{100 * r['bf16']['tok_agree_amp']:5.1f} %  "
                 f"{r['bf16']['amp_abs_dlevel_mean']:12.3f}")
    return L


def flops_table(res):
    L = ["\n=== GEMM/conv FLOPs per field (torch FlopCounterMode, B=1 fp32; counts matmul/conv/SDPA only)",
         f"{'model':38s} {'enc GFLOP':>10s} {'dec GFLOP':>10s} {'enc GFLOP/token':>16s} {'dec kFLOP/point':>16s}"]
    for run in runners_in_order(res):
        r = pick(res, run, "fp32", B=1)
        if not r or r.get("enc_gflop") is None:
            continue
        L.append(f"{run:38s} {r['enc_gflop']:10.2f} {r['dec_gflop']:10.2f} {r['enc_gflop'] / r['tokens']:16.5f} "
                 f"{1e6 * r['dec_gflop'] / r['points']:16.1f}")
    return L


def parts_table(res):
    L = ["\n=== WHERE THE GNN TIME GOES (stage timings: each stage timed alone on precomputed inputs, median ms per call;"
         " variants = full encode / decode with a component switched off)"]
    for p in res["parts"]:
        if p.get("error"):
            L.append(f"{p['runner']} {p['prec']} B={p['B']}: {p['error']}")
            continue
        tot_e = sum(p["enc_stages"].values()); tot_d = sum(p["dec_stages"].values())
        L.append(f"\n{p['runner']}  [{p['prec']}, B={p['B']}]" + ("   (n_max > 16: the stage split encodes with a plainer "
                 "chunking than the real encode_leaves path, so its 'per-leaf GNN encoder' is SLOWER than 'encode (full)')"
                 if any(k in p['runner'] for k in ("n128", "nasa")) else ""))
        if "variants_token_agreement" in p:
            L.append(f"  (encode_leaves tokens identical to the padded path: {100 * p['variants_token_agreement']:.2f}%)")
        L.append("  encode: " + ";  ".join(f"{k} {1e3 * v:.2f} ms ({100 * v / tot_e:.0f}%)" for k, v in p["enc_stages"].items()))
        L.append("  decode: " + ";  ".join(f"{k} {1e3 * v:.2f} ms ({100 * v / tot_d:.0f}%)" for k, v in p["dec_stages"].items()))
        L.append("  variants: " + ";  ".join(f"{k} {1e3 * v:.2f} ms" for k, v in p["variants"].items()))
    return L


def geometry_table(res):
    L = ["\n=== CPU GEOMETRY (leaves, kNN leaf graph, PoU pairs); grids: once per resolution (cacheable); meshes: per item"]
    for k, g in res["geometry"].items():
        if "items" in g:
            m = g["mean"]
            L.append(f"\n{k}  (mean of {len(g['items'])} items; {m['n_points']:,.0f} points, {m['n_leaves']:,.0f} leaves, "
                     f"{m['n_edges']:,.0f} edges, {m['n_pou_pairs']:,.0f} PoU pairs = {m['pairs_per_point']:.2f}/point)")
            L.append(f"   I/O (Lustre, excluded) {m['io_s']:.2f} s" + (f"  dedup {m['dedup_s']:.2f} s" if m.get("dedup_s") else "")
                     + f"  build_cells {m['build_cells_s']:.3f} s  canonical {m['canonical_s']:.3f} s  knn_edges "
                     f"{m['knn_edges_s']:.3f} s  pou_pairs {m['pou_pairs_1thr_s']:.3f} s (1 thread) / "
                     f"{m['pou_pairs_nthr_s']:.3f} s ({g['items'][0]['threads']} threads)")
            geo = m["build_cells_s"] + m["canonical_s"] + m["leaves_geometry_total_s"]
            L.append(f"   => geometry per item {geo:.3f} s (leaves_geometry {m['leaves_geometry_total_s']:.3f} s at "
                     f"{g['items'][0]['threads']} threads) + collate {m['collate_all_fields_s']:.3f} s + H2D "
                     f"{m['h2d_all_fields_s']:.3f} s for all {int(m['n_fields'])} field(s)")
        else:
            L.append(f"\n{k}: {g['n_leaves']:,} leaves, {g['n_edges']:,} edges, {g['n_pou_pairs']:,} PoU pairs "
                     f"({g['pairs_per_point']:.2f}/point)")
            L.append(f"   leaves {g['leaves_s']:.3f} s  knn_edges {g['knn_edges_s']:.3f} s  pou_pairs "
                     f"{g['pou_pairs_1thr_s']:.3f} s (1 thr) / {g['pou_pairs_nthr_s']:.3f} s ({g['threads']} thr)  "
                     f"leaves_geometry total {g['leaves_geometry_total_s']:.3f} s  collate {g['collate_s']:.3f} s  "
                     f"H2D {g['h2d_s']:.3f} s  -- once per resolution")
    return L


def conegrid_table(res):
    c = res["conegrid"]
    if not c:
        return []
    m = c["mean"]
    nf = len(c["fields"])
    L = ["\n=== CONV GRID ROUTE ON THE CONE (interpolate to 128^2 -> native 2D Phaedra -> interpolate back; 1,024 tokens "
         f"per field; mean of {len(c['items'])} items, {m['n_points']:,.0f} points/item, all {nf} fields at once)"]
    L.append(f"   CPU interp-in (Delaunay + linear, 4 fields) {m['interp_in_s_all_fields']:.3f} s   CPU interp-out (RGI) "
             f"{m['interp_out_s_all_fields']:.3f} s")
    for prec in ("fp32", "tf32", "bf16"):
        k1, k2 = f"gpu_encode_s_{prec}_B{nf}", f"gpu_decode_s_{prec}_B{nf}"
        if k1 in m:
            L.append(f"   GPU {prec}: encode {1e3 * m[k1]:.2f} ms  decode {1e3 * m[k2]:.2f} ms  (B = {nf} fields)")
    L.append(f"   => per item ({nf} fields): {m['interp_in_s_all_fields'] + m['interp_out_s_all_fields']:.2f} s CPU + "
             f"{1e3 * (m.get(f'gpu_encode_s_bf16_B{nf}', np.nan) + m.get(f'gpu_decode_s_bf16_B{nf}', np.nan)):.1f} ms GPU (bf16)")
    errs = [np.mean(list(r["relL1_pct_fields"].values())) for r in c["items"]]
    L.append(f"   rel-L1 (fp32, field mean) per item: {', '.join(f'{e:.2f}%' for e in errs)}")
    return L


def compile_table(res):
    if not res["compile"]:
        return []
    L = ["\n=== torch.compile (bf16 autocast; ms per call, eager in brackets; compile = first-call seconds)"]
    for r in res["compile"]:
        if r.get("error"):
            L.append(f"{r['runner']:38s} B={r['B']:<4d} {r['mode']:15s} FAILED: {r['error'][:200]}")
            continue
        L.append(f"{r['runner']:38s} B={r['B']:<4d} {r['mode']:15s} enc {1e3 * r['enc_s']:8.2f} ({1e3 * r['enc_eager_s']:8.2f}) "
                 f"x{r['enc_eager_s'] / r['enc_s']:.2f}   dec {1e3 * r['dec_s']:8.2f} ({1e3 * r['dec_eager_s']:8.2f}) "
                 f"x{r['dec_eager_s'] / r['dec_s']:.2f}   compile {r['enc_compile_s']:.0f}+{r['dec_compile_s']:.0f} s  "
                 f"relL1 {r['relL1_pct']:.3f}%")
    return L


def profile_table(res):
    if not res["profile"]:
        return []
    L = ["\n=== KERNEL PROFILE (bf16): CUDA kernels launched per call, summed kernel time vs wall time "
         "(busy < 1 = launch / host bound); per-kernel tables in profile_*.txt"]
    for k, v in res["profile"].items():
        for d in ("encode", "decode"):
            x = v.get(d) or {}
            if "kernels_per_call" in x:
                L.append(f"{k:52s} {d:6s} {x['kernels_per_call']:7.0f} kernels  {x['kernel_ms_per_call']:8.2f} ms kernels  "
                         f"{x['wall_ms']:8.2f} ms wall  busy {x['gpu_busy_frac']:.2f}")
    return L


def chart(res, rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"conv": "#2a78d6", "gnn": "#eb6834"}
    labs, fam, vals = [], [], {k: [] for k in ("e1", "d1", "eb", "db")}
    seps = []
    for case in CASE_ORDER:
        rr = [r for r in rows if r["case"] == case and r["prec"] == "bf16"]
        if not rr:
            continue
        if labs:
            seps.append(len(labs) - 0.5)
        for r in rr:
            labs.append(r["model"]); fam.append(r["family"])
            vals["e1"].append(r["b1"]["enc_ms"] if r["b1"] else np.nan)
            vals["d1"].append(r["b1"]["dec_ms"] if r["b1"] else np.nan)
            vals["eb"].append(r["best_enc"]["ms_per_field"] if r["best_enc"] else np.nan)
            vals["db"].append(r["best_dec"]["ms_per_field"] if r["best_dec"] else np.nan)
        cg = res.get("conegrid")
        if case == "cone16" and cg:
            m, nf = cg["mean"], len(cg["fields"])
            e, d = m.get(f"gpu_encode_s_bf16_B{nf}"), m.get(f"gpu_decode_s_bf16_B{nf}")
            if e is not None:
                labs.append(f"Cone grid route: 2D Phaedra @128^2 (GPU part, B={nf})"); fam.append("conv")
                for k, v in (("e1", e), ("eb", e), ("d1", d), ("db", d)):
                    vals[k].append(1e3 * v / nf)
    if not labs:
        return
    y = np.arange(len(labs))[::-1]
    fig, axs = plt.subplots(1, 4, figsize=(20, 0.42 * len(labs) + 2.2), sharey=True)
    titles = {"e1": "encode, batch 1\n(ms per field)", "d1": "decode, batch 1\n(ms per field)",
              "eb": "encode, best batch\n(ms per field = 1 / throughput)",
              "db": "decode, best batch\n(ms per field = 1 / throughput)"}
    for ax, k in zip(axs, ("e1", "d1", "eb", "db")):
        v = np.array(vals[k], float)
        ax.barh(y, v, color=[col[f] for f in fam], height=0.62, edgecolor="white", linewidth=1)
        ax.set_xscale("log")
        for yi, vi in zip(y, v):
            if np.isfinite(vi):
                ax.text(vi * 1.08, yi, f"{vi:.3g}", va="center", fontsize=8, color="#52514e")
        for s in seps:
            ax.axhline(len(labs) - 1 - s, color="#c3c2b7", lw=0.8)
        ax.set_title(titles[k], fontsize=10, color="#0b0b0b")
        ax.grid(axis="x", which="major", color="#e6e5e0", lw=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        lo, hi = np.nanmin(v[v > 0]), np.nanmax(v)
        ax.set_xlim(lo / 2, hi * 4)
    axs[0].set_yticks(y)
    axs[0].set_yticklabels(labs, fontsize=9)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=col["conv"], label="conv Phaedra"), Patch(color=col["gnn"], label="patch GNN")],
               loc="upper right", ncol=2, fontsize=9, frameon=False, bbox_to_anchor=(0.995, 0.995))
    fig.suptitle("Tokenizer speed on one RTX 4090, bf16 autocast: GPU time per field, CPU geometry excluded "
                 "(lines separate datasets; log scale; the Cone grid route's CPU interpolation is NOT in its bar)",
                 fontsize=11, x=0.42)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out / "speed_bars.png", dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="./renders/speed_benchmark")
    args = ap.parse_args()
    out = Path(args.dir)
    res = load(out)
    L = ["TOKENIZER SPEED BENCHMARK: patch-graph GNN vs conv Phaedra, one RTX 4090",
         f"env: {json.dumps(res['env'])}",
         "encode = z-scored field on GPU -> FSQ tokens on GPU; decode = dequantized latents on GPU -> field at every point on "
         "GPU. GPU wall time with synchronize, warm-up 3, median of >= 10 calls. CPU geometry excluded (see below).",
         "fp32 = torch defaults (cuDNN TF32 convs ON, matmul TF32 OFF); tf32 = + TF32 matmuls; bf16 = autocast bfloat16.",
         "encMiB/decMiB = peak working memory of one call at B=1 (peak allocated minus allocated before the call).",
         "best = batch with the highest throughput over the sweep: encode by tokens/s, decode by points/s (= fields/s on "
         "grids). B counts fields; a mesh batch = consecutive test items x all their fields, so mesh fields differ in size: "
         "tok/field and pts/field are the B=1 field's (first test item), and the chart's best-batch ms/field is that field's "
         "size divided by the best throughput.",
         "relL1% = reconstruction error of the B=1 field (the first benchmark field of the case: a sanity check, NOT the "
         "reference eval sets); tok=fp32 = share of that field's tokens (morph AND amp index) identical to the fp32 run. "
         "See PRECISION EFFECTS for many-field numbers.",
         f"patched-reduction self-check (fp32 bitwise == original code): {res['selfcheck']}"]
    L.append("\n=== PRECISION EACH MODEL WAS EVALUATED AT SO FAR")
    for k, v in SO_FAR.items():
        L.append(f"   {'all patch-GNN models' if k == '_gnn' else k}: {v}")
    L.append("\n=== MAIN TABLE")
    t, rows = main_table(res)
    L += t
    L += precision_table(res)
    L += flops_table(res)
    L += parts_table(res)
    L += geometry_table(res)
    L += conegrid_table(res)
    L += compile_table(res)
    L += profile_table(res)
    txt = "\n".join(L)
    (out / "speed_table.txt").write_text(txt + "\n")
    (out / "speed_summary.json").write_text(json.dumps(dict(rows=rows, parts=res["parts"], geometry=res["geometry"],
                                                            conegrid=res["conegrid"], compile=res["compile"],
                                                            profile=res["profile"], env=res["env"],
                                                            precision_so_far=SO_FAR), indent=1, default=float))
    chart(res, rows, out)
    print(txt)


if __name__ == "__main__":
    main()
