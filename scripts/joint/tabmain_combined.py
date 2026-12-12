#!/usr/bin/env python
"""tab:main restructured (user request 6 Nov 2026): per dataset the relative L1 error and the mean encoding time per
sample of seven codecs at Ariadne's bits, in two groups.

  discrete tokenizers: one model for every dataset, tab:main's errors on the FULL test splits (paper_tables.py's own
      sources and rules, cross-checked against report/paper/tables/main_results.tex):
        Ariadne   the pre-trained model (renders/joint_eval_public/Ariadne_public_fields_geo)
        CNN       the matched CNN, the paper's route per dataset (renders/cnn_matched_public)
        SP        the Supernode Perceiver (renders/joint_eval_public/TokenSet_public_vq8192_qkn)
  fitted per dataset or per sample: every codec on the SAME test items of a dataset, the INR study's (32 grid / mesh
      items, 16 surface / volume items; PDEBench CNS without inr_baseline.EXCLUDE_ITEMS; elasticity rubber all 256 test
      items, as its 32-item subset misses the stress spikes that dominate its full-test error):
        Ariadne fine-tuned   per-dataset fine-tune (renders/compression_finetune), the encoder's tokens
        Ariadne optimized    its tokens optimized per sample by renders/codeopt_fast's fixed recipe c_a50sl (50 soft-to-
                             hard annealing steps + 1 local sweep through the compiled decoder; the same 23-bit tokens)
        SIREN                COIN at Ariadne's bits, per dataset the variant and step budget with the lowest error
        neurcomp             grids only: the 64^3 grids (step-matched recipe) and, since 9 Nov, the 2D grids (the
                             paper's 8 layers / 9-bit clusters cannot fit 2D fields at Ariadne's bits: depth, cluster
                             bits and learning rate are chosen, the best setting over the test items as for SIREN)
Error: tab:main's headline (eval_joint.py): relative L1 in physical units, per field pooled over the items; pooled over
the dynamic fields on 3D grids, the mean over the fields elsewhere.
Encoding time per sample: the MEAN over the INR study's items on one RTX 4090 (+ the job's 8 CPU cores) of all work
that turns a new sample into its stored code (data loading excluded for every codec):
  Ariadne / SP tokens  the CPU leaf tree (built per new geometry) and windows (leaf point tables, kNN leaf graph), the
                       batch to the GPU, the GPU encoder + quantizer. NOT the partition-of-unity pairs: only Ariadne's
                       decoder reads them (the INR study's summary.json counted them in its "CPU geometry of a new
                       sample", t_geometry); SP's decoder finds its own neighbours on the GPU.
  CNN                  the interpolation structure onto its grid (2D meshes: Delaunay weights; surfaces / volumes:
                       8-nearest-point IDW weights), the values onto the grid, the GPU encoder + quantizers
                       (inr_baseline.py cnntime)
  Ariadne optimized    the CPU geometry including the PoU pairs (the optimization decodes) + the GPU encoder and
                       optimization (code_opt_eval.py's encode_decode + quant_opt); the first item of each job is left
                       out of the mean (torch.compile, 15-50 s once per process)
  SIREN                the single-item fit of the chosen variant and budget (+ its quantization-aware steps)
  neurcomp             the per-field fits + k-means
-> <render>/tabmain_combined.json, table_tabmain_combined.md, tabmain_combined.tex (Table 1's body, booktabs: errors
   only, no per-cell times; the paper session places and captions it), tabmain_combined_macros.tex (\Cmb* macros)

  python scripts/joint/tabmain_combined.py [--runs $SCRATCH/ariadne/inr_baseline/runs] [--render renders/inr_baseline]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def load_module(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


TM = load_module("inr_tabmain", HERE / "inr_tabmain.py")     # loads inr_baseline (IB) with _REPORT = True
IB = TM.IB
LS = load_module("latent_settings_figure", HERE / "latent_settings_figure.py")

EVALS = REPO / "renders" / "joint_eval_public"
CNN = REPO / "renders" / "cnn_matched_public"
FT_SUMMARY = REPO / "renders" / "compression_finetune" / "summary.json"
MAIN_TEX = REPO / "report" / "paper" / "tables" / "main_results.tex"
TYPES = ["grid2d", "grid3d", "mesh2d", "surface3d", "volume3d"]
TYPE_NAME = {"grid2d": "2D grids", "grid3d": "3D grids", "mesh2d": "2D meshes and point clouds",
             "surface3d": "3D surfaces", "volume3d": "3D volume point clouds"}
FULL_TEST = {"olbc_sqh_rubber"}        # the right group on the whole test split
FAST_VARIANT = "c_a50sl"
CODEC_KEYS = ["ariadne", "cnn", "sp", "ft", "opt", "siren", "neurcomp"]
LABEL = dict(ariadne="Ariadne", cnn="CNN", sp="SP", ft="Ariadne fine-tuned", opt="Ariadne optimized", siren="SIREN",
             neurcomp="neurcomp")


def jl(path):
    return IB.read_jsonl(path)          # EXCLUDE_ITEMS dropped (report mode)


# 12 Nov 2026 (user): one metric everywhere: the mean over the fields of each field's relative L1 (pooled over
# items and points). True restores the old 3D-grid headline (one sum over the fields), kept for reproduction.
POOL_3D = False
def headline_pairs(pairs, pooled):
    return TM.headline(pairs, pooled)


def mean(v):
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


def gmean(v):
    v = [x for x in v if x is not None and x > 0]
    return float(np.exp(np.mean(np.log(v)))) if v else None


def fmt_err(x):
    """paper_tables.fmt: 3 decimals below 1, 2 below 10, 1 above."""
    if x is None or not math.isfinite(x):
        return "--"
    nd = 3 if x < 1 else (2 if x < 10 else 1)
    return f"{x:.{nd}f}"


def fmt_time(t, tex=False):
    """Two significant digits in ms / s / min / h."""
    if t is None:
        return "--"
    sp = r"\," if tex else " "
    for unit, scale, lim in (("ms", 1e-3, 1.0), ("s", 1.0, 100.0), ("min", 60.0, 6000.0), ("h", 3600.0, float("inf"))):
        if t < lim:
            v = t / scale
            s = f"{v:.0f}" if v >= 9.95 else f"{v:#.2g}"        # 22 ms, 2.4 s, 1.0 s
            return f"{s}{sp}{unit}"
    return "--"


# ── times ───────────────────────────────────────────────────────────────────
def token_time(rows, pairs=False):
    """Mean encoding time per new sample from inr_baseline.py ariadne rows (Ariadne or SP): per item the GPU encoder,
    the batch to the GPU and the per-item CPU work (windows, leaf bookkeeping, per-sample constants) + the leaf tree of
    a new geometry (its mean over the items whose geometry was built; items of a shared mesh reuse it) [+ the PoU
    pairs, `pairs`=True: the decoder's geometry, for codecs that decode while encoding]."""
    if not rows:
        return None, {}
    tm = [r["timing"] for r in rows]
    built = [t for t in tm if not t.get("geometry_reused")] or tm
    per_item = mean([t.get("encode", 0) + t.get("prep", 0) + t.get("windows", 0) + t.get("tree_pairs_other", 0)
                     + t.get("norm", 0) for t in tm])
    tree = mean([t.get("tree", 0) for t in built])
    pr = mean([t.get("pairs", 0) for t in built])
    parts = dict(gpu_encoder=mean([t.get("encode", 0) for t in tm]), to_gpu=mean([t.get("prep", 0) for t in tm]),
                 cpu_windows=mean([t.get("windows", 0) + t.get("tree_pairs_other", 0) + t.get("norm", 0) for t in tm]),
                 cpu_tree=tree, cpu_pou_pairs=pr, n_items=len(tm), geometry_built=len(built))
    return per_item + tree + (pr if pairs else 0.0), parts


def cnn_time(rows):
    if not rows:
        return None, {}
    tm = [r["timing"] for r in rows]
    parts = dict(geometry=mean([t.get("geometry", 0) for t in tm]), prep=mean([t.get("prep", 0) for t in tm]),
                 gpu_encoder=mean([t.get("encode", 0) for t in tm]), n_items=len(tm),
                 gpu=sorted({r["meta"]["gpu"] for r in rows}))
    return mean([t["total"] for t in tm]), parts


def opt_rows(path, items):
    """code_opt_eval rows of the items, in file order, with the job-start flag (the first row of each job carries the
    one-off torch.compile). Every job runs its items in ascending order, so a job's block starts at the first row and
    wherever the item index decreases (renders/codeopt_fast's shard 0/2 rows first, then this study's other half)."""
    rows = [r for r in (json.loads(x) for x in Path(path).read_text().splitlines() if x.strip())] \
        if Path(path).exists() else []
    out, prev = [], None
    for k, r in enumerate(rows):
        out.append((r, k == 0 or prev is None or r["item"] < prev))
        prev = r["item"]
    excl = set(IB.EXCLUDE_ITEMS.get(rows[0]["dataset"], ())) if rows else set()
    return [(r, s) for r, s in out if r["item"] in items and r["item"] not in excl]


def opt_point(rows_s, ft_rows, pooled):
    """Fast optimized tokens: error (quant_opt) and tokens error (quant, the fast decoder) over the items; time = mean
    over the non-first items of GPU encode + optimization + the CPU geometry incl. PoU pairs (the fine-tuned rows)."""
    rows = [r for r, _ in rows_s]

    def err(key):
        return headline_pairs([(x["field"], x["abs_err"], x["abs_true"]) for r in rows for x in r["records"][key]],
                              pooled)
    gpu = [sum(b["seconds"]["encode_decode"] + b["seconds"]["quant_opt"] for b in r["diag"])
           for r, s in rows_s if not s]
    gpu_first = [sum(b["seconds"]["encode_decode"] + b["seconds"]["quant_opt"] for b in r["diag"])
                 for r, s in rows_s if s]
    cpu_all, parts = token_time(ft_rows, pairs=True)
    cpu = cpu_all - parts["gpu_encoder"] if cpu_all is not None else None   # the encoder is in encode_decode
    t = mean(gpu) + cpu if (gpu and cpu is not None) else None
    return dict(err=err("quant_opt"), err_tokens_fast_decoder=err("quant"), t_encode=t, gpu_mean=mean(gpu),
                gpu_median=float(np.median(gpu)) if gpu else None, gpu_max=max(gpu) if gpu else None,
                compile_items=len(gpu_first), compile_item_gpu=gpu_first, cpu_geometry=cpu, n_items=len(rows),
                items=sorted(r["item"] for r in rows), timed_items=len(gpu))


def siren_point(name, D, rate, items, pooled, runs):
    """SIREN's best variant and budget by the headline on the items (inr_tabmain.siren_best_headline's choice) with
    its MEAN single-item fit time (main runs fitted one item at a time; else the timing runs of the same config)."""
    a = argparse.Namespace(out=str(runs), siren_tag="main", timing_tag="timing")
    best = TM.siren_best_headline(name, D, rate, items, pooled, a)
    if not best:
        return None
    cfg, st = next((c, s) for c, s, _k, lab in IB.SIREN_VARIANTS if lab == best["variant"])
    qat = st.endswith("qat")
    rf = rate.replace("*", "x")

    def solo(tag, its=None):
        rr = [r for r in jl(Path(runs) / "siren" / tag / cfg / name / f"{rf}.jsonl")
              if r["steps"] == best["steps"] and r["batch"] == 1 and (its is None or r["item"] in its)]
        return [r["t_fit"] + ((r.get("t_qat") or 0) if qat else 0) for r in rr]
    t = solo("main", items)
    src = "main (single-item fits)"
    if not t:
        t, src = solo("timing"), "timing runs (single-item fits of the same config)"
    return dict(best, cfg=cfg, storage=st, t_encode=mean(t), t_encode_median=float(np.median(t)) if t else None,
                timed_items=len(t), timing_from=src)


NEURCOMP_TAG = {"grid3d": "long", "grid2d": "grid2d"}


def neurcomp_point(name, rate, items, pooled, runs, typ="grid3d"):
    """NeurComp on the items, one row per item and setting (depth, cluster bits, learning rate): the setting with the
    lowest error among those run on every item (the 64^3 grids' step-matched runs have one setting; the 2D grids'
    test runs the settings chosen on validation items), its mean per-field fits + k-means time per sample."""
    rr = [r for r in jl(Path(runs) / "neurcomp" / NEURCOMP_TAG[typ] / name / f"{rate}.jsonl") if r["item"] in items]
    by = defaultdict(list)
    for r in rr:
        by[(r.get("n_layers", 8), r["cluster_bits"], r.get("lr_setting", "rule"))].append(r)
    best = None
    for (nl, b, lrs), rs in by.items():
        if len({r["item"] for r in rs}) < len(items):
            continue
        e = headline_pairs([(x["field"], x["abs_err"], x["abs_true"]) for r in rs for x in r["fields"]], pooled)
        if best is None or e < best["err"]:
            best = dict(err=e, t_encode=mean([r["timing"]["encode"] for r in rs]), n_items=len(rs),
                        n_layers=nl, cluster_bits=b, lr_setting=lrs, width=rs[0]["width"], passes=rs[0].get("passes"),
                        recipe=f"{rs[0].get('passes')} passes, {nl} layers of width {rs[0]['width']}, {b}-bit weight "
                               f"clusters, lr {lrs}")
    return best


# ── the table ───────────────────────────────────────────────────────────────
def main_tex_values():
    """tab:main's printed Ariadne / CNN / SP strings per row label (the cross-check)."""
    out = {}
    if not MAIN_TEX.exists():
        return out
    for line in MAIN_TEX.read_text().splitlines():
        if "surface error" in line:                    # the geometry block (SuperWing, DrivAerNet++ again) follows
            break
        cells = [c.strip() for c in line.rstrip("\\ ").split("&")]
        if len(cells) == 6 and not line.startswith(r"\multicolumn") and "tokens" not in line:
            out[cells[0]] = [re.sub(r"\\textbf\{(.*)\}", r"\1", c) for c in cells[3:6]]
    return out


def build(a):
    from ariadne.joint.registry import load_registry
    reg = load_registry()
    S = json.loads((Path(a.render) / "summary.json").read_text())
    ftsum = json.loads(FT_SUMMARY.read_text())["rows"]
    FT = {r["dataset"]: r for r in (ftsum.values() if isinstance(ftsum, dict) else ftsum)}
    cnn_rows = {r["dataset"]: r for r in json.loads((CNN / "summary.json").read_text())["rows"]}
    texv = main_tex_values()
    runs = Path(a.runs)
    res = dict(created=time.strftime("%Y-%m-%dT%H:%M:%S"), script="scripts/joint/tabmain_combined.py",
               metric=("relative L1 (%), tab:main's headline (eval_joint.py): per field pooled over the items; pooled "
                       "over the dynamic fields on 3D grids, the mean over fields elsewhere") if POOL_3D else
                      ("relative L1 (%): per field pooled over the items and points, the mean over the fields "
                       "(every data type; 12 Nov 2026)"),
               time="mean encoding time per sample on one RTX 4090 (+ 8 CPU cores); see the script's docstring",
               groups=[], checks=[])
    for typ in TYPES:
        G = dict(type=typ, group=TYPE_NAME[typ], datasets=[])
        for n in LS.ORDER[typ]:
            pooled = POOL_3D and typ == "grid3d"
            hl = (lambda js: js["pooled_relL1"] if pooled else js["mean_relL1"])
            D = S["datasets"][n]
            rate = D["main_rate"]
            items = set(D["items"]) - set(IB.EXCLUDE_ITEMS.get(n, ()))
            ja = json.loads((EVALS / "Ariadne_public_fields_geo" / f"{n}.json").read_text())
            js = json.loads((EVALS / "TokenSet_public_vq8192_qkn" / f"{n}.json").read_text())
            if js["eval_set"]["n_items"] != ja["eval_set"]["n_items"]:
                raise RuntimeError(f"{n}: SP evaluated other items than Ariadne")
            cr = cnn_rows[n]
            tj = json.loads((CNN / "test" / f"{n}.json").read_text())["routes"][cr["route"]]
            row = dict(dataset=n, name=LS.NAMES[n], held_out=reg[n]["role"] == "heldout", type=typ, rate=rate,
                       bits_per_point=ja["bits_per_point"], tokens_per_field=ja["tokens_per_field"]["mean"],
                       n_test=ja["eval_set"]["n_items"])
            # left: tab:main's full-test errors + mean encoding times on the INR study's items
            pre_rows = [r for r in jl(runs / "ariadne" / "pre" / n / f"{rate}.jsonl") if r["item"] in items]
            sp_rows = [r for r in jl(runs / "ariadne" / "sp" / n / f"{rate}.jsonl") if r["item"] in items]
            cn_rows = [r for r in jl(runs / "cnn" / cr["route"] / f"{n}.jsonl") if r["item"] in items]
            t_pre, p_pre = token_time(pre_rows)
            t_sp, p_sp = token_time(sp_rows)
            t_cn, p_cn = cnn_time(cn_rows)
            row["ariadne"] = dict(err=hl(ja), t_encode=t_pre, time_parts=p_pre, n_items=ja["eval_set"]["n_items"],
                                  t_encode_with_pou_pairs=token_time(pre_rows, pairs=True)[0])
            row["cnn"] = dict(err=hl(tj), route=cr["route"], t_encode=t_cn, time_parts=p_cn,
                              n_items=ja["eval_set"]["n_items"], interp_floor=cr.get("interp_relL1"))
            row["sp"] = dict(err=hl(js), t_encode=t_sp, time_parts=p_sp, n_items=js["eval_set"]["n_items"])
            # SP's timed run against its test evaluation on the timed items (same windows, protocol and truth sums;
            # the errors agree up to run-to-run token flips of SP's bf16 encoder, which has atomic float sums)
            if sp_rows:
                z = np.load(EVALS / "TokenSet_public_vq8192_qkn" / f"{n}_items.npz", allow_pickle=True)
                zi = {int(i): k for k, i in enumerate(z["items"])}
                fl = [str(f) for f in z["fields"]]
                ref = [(x["field"], *z["sums"][zi[r["item"]], fl.index(x["field"])]) for r in sp_rows for x in r["fields"]]
                e_t = headline_pairs([(x["field"], x["abs_err"], x["abs_true"]) for r in sp_rows for x in r["fields"]],
                                     pooled)
                e_r = headline_pairs([(f, float(e), float(t)) for f, e, t in ref], pooled)
                row["sp"]["check_vs_test_eval"] = dict(timed=e_t, test_eval=e_r, rel_dev=e_t / e_r - 1 if e_r else None,
                                                       n_items=len(sp_rows))
            if texv:
                lab = LS.NAMES[n] + ("$^{*}$" if row["held_out"] else "")
                want = texv.get(lab)
                got = [fmt_err(row[k]["err"]) for k in ("ariadne", "cnn", "sp")]
                ok = want == got
                res["checks"].append(dict(dataset=n, main_results_tex=want, recomputed=got, ok=ok))
            # right: the same items for every codec
            its = set(range(ja["eval_set"]["n_items"])) if n in FULL_TEST else items
            row["right_items"] = dict(n=len(its), which="all test items" if n in FULL_TEST else "the INR study's items")
            ft_rows = [r for r in jl(runs / "ariadne" / "ft" / n / f"{rate}.jsonl") if r["item"] in items]
            t_ft, p_ft = token_time(ft_rows)
            if n in FULL_TEST:
                ft_err = FT[n]["err"]["ariadne_ft"]["pooled" if pooled else "mean"]   # compression_finetune: the full test split
                ft_src = "renders/compression_finetune (eval_joint, all test items)"
            else:
                ft_err = headline_pairs([(x["field"], x["abs_err"], x["abs_true"]) for r in ft_rows
                                         for x in r["fields"]], pooled)
                ft_src = "inr_baseline ariadne --tag ft (eval_joint's evaluation, the INR study's items)"
            row["ft"] = dict(err=ft_err, t_encode=t_ft, time_parts=p_ft, n_items=len(its), source=ft_src,
                             t_encode_with_pou_pairs=token_time(ft_rows, pairs=True)[0])
            # the pre-trained model on the right group's items (the fine-tune's gain on the same items)
            row["pre_same"] = dict(
                err=hl(ja) if n in FULL_TEST else headline_pairs(
                    [(x["field"], x["abs_err"], x["abs_true"]) for r in pre_rows for x in r["fields"]], pooled),
                n_items=len(its), source="tab:main's full test" if n in FULL_TEST else "inr_baseline ariadne --tag pre")
            ors = opt_rows(runs / "code_opt_fast" / FAST_VARIANT / f"{n}.jsonl", its)
            got_items = {r["item"] for r, _ in ors}
            row["opt"] = (dict(opt_point(ors, ft_rows, pooled), variant=FAST_VARIANT)
                          if got_items >= set(its) - set(IB.EXCLUDE_ITEMS.get(n, ())) and ors else
                          dict(err=None, t_encode=None, n_items=len(got_items), pending=True))
            row["siren"] = siren_point(n, D, rate, its, pooled, runs)
            row["neurcomp"] = (neurcomp_point(n, rate, items, pooled, runs, typ) if typ in NEURCOMP_TAG else None)
            G["datasets"].append(row)
        res["groups"].append(G)
    res["summary"] = summarize(res)
    return res


def pairwise(rows, k_, ref_):
    """Error and time ratios of codec k_ over ref_ on the rows with both errors: gm, counts (ref_ more accurate)."""
    e, t, wins, n = [], [], 0, 0
    for r in rows:
        A, B = r.get(k_), r.get(ref_)
        if A and B and A.get("err") and B.get("err"):
            e.append(A["err"] / B["err"])
            n += 1
            wins += A["err"] > B["err"]
            if A.get("t_encode") and B.get("t_encode"):
                t.append(A["t_encode"] / B["t_encode"])
    return dict(n=n, err_ratio_gmean=gmean(e), err_ratio_min=min(e) if e else None, err_ratio_max=max(e) if e else None,
                ref_more_accurate=wins, time_ratio_gmean=gmean(t), time_ratio_min=min(t) if t else None,
                time_ratio_max=max(t) if t else None)


SUMMARY_GROUPS = {"grid2d": ("grid2d",), "grid3d": ("grid3d",), "mesh2d": ("mesh2d",), "surface3d": ("surface3d",),
                  "volume3d": ("volume3d",), "surfvol": ("surface3d", "volume3d"),
                  # 2D vs 3D (user, 6 Nov: the footer's median time split, as one median over all 28 sat at the gap
                  # between the fast 2D and the slow 3D datasets and hid the optimized tokens' 17x lead on 2D)
                  "twod": ("grid2d", "mesh2d"), "threed": ("grid3d", "surface3d", "volume3d"),
                  "grids": ("grid2d", "grid3d"), "all": TYPES}
GROUP_LABEL = dict(TYPE_NAME, surfvol="surfaces + volumes", twod="2D (grids, meshes)",
                   threed="3D (grids, surfaces, volumes)", grids="2D + 3D grids", all="all")


def summarize(res):
    """Per data type, surfaces + volumes together ('surfvol') and over all datasets: every codec pair's error / time
    ratios (geometric means over the datasets with both values, min / max, counts) and per codec the median over the
    datasets of its mean encoding time per sample."""
    pairs = [("cnn", "ariadne"), ("sp", "ariadne"), ("opt", "ft"), ("siren", "ft"), ("neurcomp", "ft"),
             ("siren", "opt"), ("neurcomp", "opt"), ("ft", "pre_same"), ("opt", "pre_same"), ("ft", "siren"),
             ("opt", "siren"), ("neurcomp", "siren"), ("siren", "pre_same")]
    times = ["ariadne", "cnn", "sp", "ft", "opt", "siren", "neurcomp"]
    out = {}
    for g, types in SUMMARY_GROUPS.items():
        rows = [r for G in res["groups"] for r in G["datasets"] if G["type"] in types]
        d = {f"{a}_vs_{b}": pairwise(rows, a, b) for a, b in pairs}
        # encoding time per sample relative to the base (pre-trained) model's tokens, every codec; the median time
        for k in times:
            ref = "ariadne"          # the base (pre-trained) model's tokens for every codec (user, 6 Nov)
            t = [r[k]["t_encode"] for r in rows if r.get(k) and r[k].get("t_encode")]
            rat = [r[k]["t_encode"] / r[ref]["t_encode"] for r in rows
                   if r.get(k) and r[k].get("t_encode") and r[ref].get("t_encode")]
            d[f"time_{k}"] = dict(n=len(t), median=float(np.median(t)) if t else None, ref=ref,
                                  rel_ariadne_gmean=gmean(rat), rel_ariadne_min=min(rat) if rat else None,
                                  rel_ariadne_max=max(rat) if rat else None)
        out[g] = d
    return out


def best_marks(r, keys):
    errs = [r[k]["err"] for k in keys if r.get(k) and r[k].get("err") is not None]
    return min(errs) if errs else None


def xfmt(v):
    """A ratio for the markdown: 3 significant digits, thousands separated (2,750x not 2.75e+03x)."""
    return f"{v:,.0f}" if v >= 100 else f"{v:.3g}"


def markdown(res):
    L = ["# tab:main with encoding times (combined)", "",
         "Relative L1 (%) in tab:main's metric (pooled over the dynamic fields on 3D grids, the mean over fields "
         "elsewhere) and, in brackets, the mean encoding time per sample on one RTX 4090. One model for every dataset "
         "(left three columns): full test splits, tab:main's numbers. Fitted per dataset or per sample (right): every "
         "codec on the same test items per dataset (the INR study's 32 grid / mesh items, 16 surface / volume items; "
         "elasticity rubber all 256). Ariadne optimized = the fine-tuned model's tokens optimized per sample "
         f"({FAST_VARIANT}: 50 annealing steps + 1 local sweep, compiled decoder). Bold: the lowest error of its "
         "group. * = held out. neurcomp: grids only (n/a on meshes and point clouds). "
         "SP on Emmi-Wing surface timed on an RTX Pro 6000 (it needs > 24 GB).", "",
         "| dataset | bits / pt | Ariadne | CNN | SP | Ariadne fine-tuned | Ariadne optimized | SIREN | neurcomp |",
         "|---|---|---|---|---|---|---|---|---|"]
    for G in res["groups"]:
        L.append(f"| *{G['group']}* | | | | | | | | |")
        for r in G["datasets"]:
            cells = []
            for grp in (("ariadne", "cnn", "sp"), ("ft", "opt", "siren", "neurcomp")):
                best = best_marks(r, grp)
                for k in grp:
                    v = r.get(k)
                    if k == "neurcomp" and G["type"] not in NEURCOMP_TAG:
                        cells.append("n/a")
                    elif not v or v.get("err") is None:
                        cells.append("(running)" if (v and v.get("pending")) else "--")
                    else:
                        e = fmt_err(v["err"])
                        cells.append(f"{'**' + e + '**' if v['err'] == best else e} ({fmt_time(v.get('t_encode'))})")
            nm = r["name"].replace("--", "–") + ("*" if r["held_out"] else "")
            L.append(f"| {nm} | {r['bits_per_point']:.2f} | " + " | ".join(cells) + " |")
    s = res["summary"]

    def c(d, inv=False):
        if not d or not d["n"]:
            return "--"
        t = f"; time {xfmt(d['time_ratio_gmean'])}x" if d.get("time_ratio_gmean") else ""
        return f"{d['err_ratio_gmean']:.2f} (ref. more accurate {d['ref_more_accurate']}/{d['n']}{t})"
    L += ["", "Ratios: geometric means over the datasets with both values, A / B; 'ref. more accurate' = datasets where "
          "B has the lower error; time = A's encoding time / B's.", "",
          "| group | CNN / Ariadne | SP / Ariadne | fine-tuned / pre-trained (same items) | optimized / fine-tuned | "
          "SIREN / fine-tuned | SIREN / optimized | neurcomp / SIREN |", "|---|---|---|---|---|---|---|---|"]
    for g in SUMMARY_GROUPS:
        d = s[g]
        L.append(f"| {GROUP_LABEL[g]} | "
                 f"{c(d['cnn_vs_ariadne'])} | {c(d['sp_vs_ariadne'])} | {c(d['ft_vs_pre_same'])} | {c(d['opt_vs_ft'])} | "
                 f"{c(d['siren_vs_ft'])} | {c(d['siren_vs_opt'])} | {c(d['neurcomp_vs_siren'])} |")
    L += ["", "Median over the datasets of the mean encoding time per sample, and the geometric mean of each codec's "
          "time relative to the base (pre-trained) Ariadne's tokens:",
          "",
          "| group | " + " | ".join(LABEL[k] for k in ("ariadne", "cnn", "sp", "ft", "opt", "siren", "neurcomp")) + " |",
          "|---|" + "---|" * 7]
    for g in SUMMARY_GROUPS:
        d = s[g]
        cells = []
        for k in ("ariadne", "cnn", "sp", "ft", "opt", "siren", "neurcomp"):
            x = d[f"time_{k}"]
            cells.append("--" if not x["n"] else f"{fmt_time(x['median'])} ({xfmt(x['rel_ariadne_gmean'])}x)")
        L.append(f"| {GROUP_LABEL[g]} | " + " | ".join(cells) + " |")
    bad = [x for x in res["checks"] if not x["ok"]]
    L += ["", f"Cross-check against report/paper/tables/main_results.tex: {len(res['checks']) - len(bad)}/"
          f"{len(res['checks'])} rows identical" + (f"; differ: {', '.join(x['dataset'] for x in bad)}" if bad else "")]
    return "\n".join(L) + "\n"


def sig2(v):
    """Two significant digits (ratios): 0.78, 1.2, 3.3, 26, 264."""
    if v is None or not math.isfinite(v):
        return "--"
    if v >= 10:
        return f"{v:.0f}"
    s = f"{v:#.2g}".rstrip(".")          # '#': keep a trailing zero (0.70, not 0.7; 12 Nov 2026)
    return s if "." in s or v >= 9.95 else f"{v:.1f}"


def latex(res, neurcomp=False, extra=None, cnn_grids=False, compression=False, after=None):
    """Table 1's body (the paper session places and captions it): dataset | bits / point | Ariadne | CNN | SP || Ariadne
    fine-tuned | Ariadne optimized | SIREN, a vertical rule between the one-model and the fitted group (user, 6 Nov).
    Bold = the lowest error within each group. Footer, every ratio relative to the pre-trained (base) Ariadne:
      error relative to Ariadne   geometric mean over the datasets of each column's error over the base model's on the
                                  same test items (left: the full test splits; right: the right group's items)
      Ariadne more accurate       left: datasets where the base model beats CNN / SP; right: datasets where the
                                  fine-tuned / optimized tokens beat SIREN
      encoding time               each column's mean time per sample over the base model's (geometric mean), and the
                                  median over the 2D datasets (grids, meshes) and over the 3D datasets (grids,
                                  surfaces, volumes).
    Opt-in (main_table_paper.py, user 7 Nov): neurcomp=True adds a NeurComp column to the fitted group (3D grids only,
    '--' elsewhere; its footer over the 3D grids); extra = preformatted LaTeX lines placed after the dataset groups and
    before the footer (rows outside the footer's statistics). The defaults reproduce the original body exactly.
    Opt-in (user, 9 Nov): cnn_grids=True shows the CNN on the 2D / 3D grids only ('--' elsewhere: off the grid its
    interpolation alone costs more than Ariadne's whole reconstruction) with its footer over the grids (summary
    'grids'; median times over 'grid2d' / 'grid3d'); compression=True replaces the bits-per-point column by the
    compression against single-precision values per field, 32 / bits, without entropy coding; after = {type: [LaTeX
    lines]} placed right after that type's rows (rows outside the footer's statistics)."""
    left, right = ("ariadne", "cnn", "sp"), ("ft", "opt", "siren") + (("neurcomp",) if neurcomp else ())
    nr = len(right)
    L = [r"\begin{tabular}{@{}lrrrr|" + "r" * nr + "@{}}", r"\toprule",
         r" & & \multicolumn{3}{c|}{one model for all datasets (full test sets)} & "
         rf"\multicolumn{{{nr}}}{{c}}{{fitted per dataset or sample (same test samples)}} \\",
         rf"\cmidrule(lr){{3-5}}\cmidrule(l){{6-{5 + nr}}}",
         r" & & & & & \multicolumn{2}{c}{Ariadne} & " + "& " * (nr - 3) + r"\\",
         r"\cmidrule(lr){6-7}",
         r"dataset & " + ("compression" if compression else "bits / point") + r" & Ariadne & CNN & SP & fine-tuned & optimized & SIREN "
         + ("& NeurComp " if neurcomp else "") + r"\\", r"\midrule"]
    for G in res["groups"]:
        # the type header spans the left block only, so the vertical rule runs through it
        L.append(r"\multicolumn{5}{@{}l|}{\emph{" + TYPE_NAME[G["type"]] + r"}} " + "& " * nr + r"\\")
        for r in G["datasets"]:
            cells = []
            no_cnn = cnn_grids and r["type"] not in ("grid2d", "grid3d")
            for grp in (left, right):
                best = best_marks(r, tuple(k for k in grp if not (no_cnn and k == "cnn")))
                for k in grp:
                    v = r.get(k)
                    if (k == "neurcomp" and r["type"] not in NEURCOMP_TAG) or (k == "cnn" and no_cnn):
                        cells.append("--")
                    elif not v or v.get("err") is None:
                        cells.append(r"\pend")
                    else:
                        e = fmt_err(v["err"])
                        cells.append(rf"\textbf{{{e}}}" if v["err"] == best else e)
            rate = f"{32 / r['bits_per_point']:.0f}$\\times$" if compression else f"{r['bits_per_point']:.2f}"
            L.append(r["name"] + ("$^{*}$" if r["held_out"] else "") + f" & {rate} & "
                     + " & ".join(cells) + r" \\")
        if after and G["type"] in after:
            L += list(after[G["type"]])
    if extra:
        L += list(extra)
    s = res["summary"]["all"]
    g = lambda d: sig2(d["err_ratio_gmean"]) if d and d["n"] else r"\pend"                 # noqa: E731
    w = lambda d: f"{d['ref_more_accurate']}/{d['n']}" if d and d["n"] else r"\pend"      # noqa: E731
    wl = lambda d: f"{d['n'] - d['ref_more_accurate']}/{d['n']}" if d and d["n"] else r"\pend"   # noqa: E731

    sc = res["summary"]["grids"] if cnn_grids else s          # the CNN's footer: over the grids only (opt-in)

    def tr(k):
        """Each column's mean time per sample relative to the base model's (geometric mean over the datasets)."""
        if k == "ariadne":
            return "1"
        x = (sc if k == "cnn" else s)[f"time_{k}"]
        return sig2(x["rel_ariadne_gmean"]) if x["n"] else r"\pend"

    def tm(grp, k):
        """The median over the group's datasets of codec k's mean encoding time per sample."""
        if cnn_grids and k == "cnn":
            grp = {"twod": "grid2d", "threed": "grid3d"}[grp]
        x = res["summary"][grp][f"time_{k}"]
        if k == "neurcomp" and not x["n"]:
            return "--"
        return fmt_time(x["median"], tex=True) if x["n"] else r"\pend"

    nc_err, nc_win = "", ""
    if neurcomp:      # NeurComp over the base model on the same items, geometric mean over the grids it covers
        rat = [r["neurcomp"]["err"] / r["pre_same"]["err"] for G in res["groups"] for r in G["datasets"]
               if r["type"] in NEURCOMP_TAG and r.get("neurcomp") and r.get("pre_same")]
        nc_err = f"& {sig2(math.exp(sum(math.log(x) for x in rat) / len(rat)))} " if rat else r"& \pend "
        nc_win = "& "
    lab = lambda t: r"\multicolumn{2}{@{}l}{" + t + "}"                                    # noqa: E731
    L += [r"\midrule",
          lab(r"error relative to Ariadne (geometric mean)") + f" & 1 & {g(sc['cnn_vs_ariadne'])} & "
          f"{g(s['sp_vs_ariadne'])} & {g(s['ft_vs_pre_same'])} & {g(s['opt_vs_pre_same'])} & "
          f"{g(s['siren_vs_pre_same'])} " + nc_err + r"\\",
          lab(r"datasets where Ariadne is more accurate") + f" & & {w(sc['cnn_vs_ariadne'])} & "
          f"{w(s['sp_vs_ariadne'])} & {wl(s['ft_vs_siren'])} & {wl(s['opt_vs_siren'])} & " + nc_win + r"\\",
          r"\midrule",
          lab(r"encoding time relative to Ariadne (geometric mean)") + " & " +
          " & ".join(tr(k) for k in left + right) + r" \\",
          lab(r"median encoding time, 2D") + " & " + " & ".join(tm("twod", k) for k in left + right) + r" \\",
          lab(r"median encoding time, 3D") + " & " + " & ".join(tm("threed", k) for k in left + right) + r" \\",
          r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L) + "\n"


def macros(res):
    """\\Cmb* macros for the text (every number it quotes from the combined table); values as printed, no units except
    the times (e.g. 22\\,ms) and no % sign on percentages."""
    S = res["summary"]
    M = []

    def put(name, val, note):
        if not re.fullmatch(r"Cmb[A-Za-z]+", name):
            raise ValueError(name)
        M.append((name, val, note))

    def wins_of_ariadne(d):          # d = ariadne_col vs siren: SIREN more accurate = ref_more_accurate
        return d["n"] - d["ref_more_accurate"]
    grp_tex = dict(GridTwo="grid2d", GridThree="grid3d", Mesh="mesh2d", Surf="surface3d", Vol="volume3d",
                   SurfVol="surfvol", TwoD="twod", ThreeD="threed", All="all")
    for tag, g in grp_tex.items():
        s = S[g]
        o, f = s["opt_vs_siren"], s["ft_vs_siren"]
        put(f"CmbN{tag}", str(o["n"] if g != "all" else f["n"]), f"datasets compared ({g})")
        put(f"CmbOptWins{tag}", str(wins_of_ariadne(o)), f"optimized tokens more accurate than SIREN ({g}, of {o['n']})")
        put(f"CmbOptCount{tag}", str(o["n"]), f"datasets with both optimized tokens and SIREN ({g})")
        put(f"CmbFtWins{tag}", str(wins_of_ariadne(f)), f"fine-tuned tokens more accurate than SIREN ({g}, of {f['n']})")
        put(f"CmbFtCount{tag}", str(f["n"]), f"datasets with both fine-tuned tokens and SIREN ({g})")
        put(f"CmbOptOverSiren{tag}", sig2(o["err_ratio_gmean"]), f"gm error optimized / SIREN ({g})")
        put(f"CmbSirenOverOpt{tag}", sig2(s["siren_vs_opt"]["err_ratio_gmean"]), f"gm error SIREN / optimized ({g})")
        put(f"CmbFtOverSiren{tag}", sig2(f["err_ratio_gmean"]), f"gm error fine-tuned / SIREN ({g})")
        for k, nm in (("ft", "Ft"), ("opt", "Opt"), ("siren", "Siren")):
            put(f"Cmb{nm}OverBase{tag}", sig2(s[f"{k}_vs_pre_same"]["err_ratio_gmean"]),
                f"gm error {LABEL[k]} / the base (pre-trained) Ariadne on the same test items ({g})")
        put(f"CmbSirenOverFt{tag}", sig2(s["siren_vs_ft"]["err_ratio_gmean"]), f"gm error SIREN / fine-tuned ({g})")
        put(f"CmbSirenTimeOverOpt{tag}", sig2(s["siren_vs_opt"]["time_ratio_gmean"]),
            f"gm encoding time SIREN / optimized ({g})")
        put(f"CmbSirenTimeOverFt{tag}", sig2(s["siren_vs_ft"]["time_ratio_gmean"]),
            f"gm encoding time SIREN / fine-tuned tokens ({g})")
        put(f"CmbOptTimeOverFt{tag}", sig2(s["opt_vs_ft"]["time_ratio_gmean"]),
            f"gm encoding time optimized / fine-tuned tokens ({g})")
        fg = s["ft_vs_pre_same"]["err_ratio_gmean"]
        og = s["opt_vs_ft"]["err_ratio_gmean"]
        put(f"CmbFtGain{tag}", f"{100 * (1 - fg):.0f}" if fg else r"\pend",
            f"error reduction of the fine-tune vs the pre-trained model on the same items, gm, % ({g})")
        put(f"CmbOptGain{tag}", f"{100 * (1 - og):.0f}" if og else r"\pend",
            f"error reduction of optimizing vs the fine-tuned tokens, gm, % ({g})")
        for k, nm in (("ariadne", "Ariadne"), ("cnn", "Cnn"), ("sp", "Sp"), ("ft", "Ft"), ("opt", "Opt"),
                      ("siren", "Siren"), ("neurcomp", "Neurcomp")):
            x = s[f"time_{k}"]
            if x["n"]:
                put(f"CmbTime{nm}{tag}", fmt_time(x["median"], tex=True),
                    f"median over the datasets of {LABEL[k]}'s mean encoding time per sample ({g})")
                put(f"CmbTimeRel{nm}{tag}", sig2(x["rel_ariadne_gmean"]),
                    f"gm encoding time of {LABEL[k]} relative to the base (pre-trained) Ariadne's tokens ({g})")
    a = S["all"]
    put("CmbCnnRatio", sig2(a["cnn_vs_ariadne"]["err_ratio_gmean"]), "gm error CNN / Ariadne (full test)")
    put("CmbSpRatio", sig2(a["sp_vs_ariadne"]["err_ratio_gmean"]), "gm error SP / Ariadne (full test)")
    put("CmbCnnWins", f"{a['cnn_vs_ariadne']['ref_more_accurate']}/{a['cnn_vs_ariadne']['n']}",
        "datasets where Ariadne is more accurate than the CNN")
    put("CmbSpWins", f"{a['sp_vs_ariadne']['ref_more_accurate']}/{a['sp_vs_ariadne']['n']}",
        "datasets where Ariadne is more accurate than SP")
    put("CmbCnnTime", sig2(a["time_cnn"]["rel_ariadne_gmean"]), "gm encoding time CNN / Ariadne's tokens")
    put("CmbSpTime", sig2(a["time_sp"]["rel_ariadne_gmean"]), "gm encoding time SP / Ariadne's tokens")
    nc = S["grid3d"]["neurcomp_vs_siren"]
    put("CmbNeurcompSirenMin", sig2(nc["err_ratio_min"]), "neurcomp / SIREN error on the 64^3 grids, min")
    put("CmbNeurcompSirenMax", sig2(nc["err_ratio_max"]), "neurcomp / SIREN error on the 64^3 grids, max")
    put("CmbNeurcompSiren", sig2(nc["err_ratio_gmean"]), "neurcomp / SIREN error on the 64^3 grids, gm")
    nco = S["grid3d"]["neurcomp_vs_opt"]
    put("CmbNeurcompOptMin", sig2(nco["err_ratio_min"]), "neurcomp / optimized tokens error on the 64^3 grids, min")
    put("CmbNeurcompOptMax", sig2(nco["err_ratio_max"]), "neurcomp / optimized tokens error on the 64^3 grids, max")
    put("CmbNeurcompWins", str(nco["n"] - nco["ref_more_accurate"]),
        f"64^3 grids where neurcomp is more accurate than the optimized tokens (of {nco['n']})")
    for tag, g in (("GridTwo", "grid2d"), ("Grids", "grids")):                 # NeurComp on the 2D grids (9 Nov)
        d = S[g]["neurcomp_vs_siren"] if g in S else None
        if d and d["n"]:
            put(f"CmbNeurcompSirenMin{tag}", sig2(d["err_ratio_min"]), f"neurcomp / SIREN error, min ({g})")
            put(f"CmbNeurcompSirenMax{tag}", sig2(d["err_ratio_max"]), f"neurcomp / SIREN error, max ({g})")
            put(f"CmbNeurcompSiren{tag}", sig2(d["err_ratio_gmean"]), f"neurcomp / SIREN error, gm ({g})")
            put(f"CmbNeurcompSirenWins{tag}", f"{d['ref_more_accurate']}/{d['n']}",
                f"datasets where SIREN is more accurate than neurcomp ({g})")
    L = [f"% generated by scripts/joint/tabmain_combined.py ({res['created']}); "
         "gm = geometric mean over the datasets with both values", ""]
    for name, val, note in M:
        L.append(rf"\newcommand{{\{name}}}{{{val}}}  % {note}")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="/path/to/scratch/ariadne/inr_baseline/runs")
    ap.add_argument("--render", default=str(REPO / "renders" / "inr_baseline"), help="the INR study's summary.json")
    ap.add_argument("--dest", default=None, help="output directory (default: --render)")
    a = ap.parse_args()
    res = build(a)
    out = Path(a.dest or a.render)
    out.mkdir(parents=True, exist_ok=True)
    (out / "tabmain_combined.json").write_text(json.dumps(res, indent=1))
    (out / "table_tabmain_combined.md").write_text(markdown(res))
    (out / "tabmain_combined.tex").write_text(latex(res))
    (out / "tabmain_combined_macros.tex").write_text(macros(res))
    bad = [x for x in res["checks"] if not x["ok"]]
    print(f"-> {out}/tabmain_combined.json, table_tabmain_combined.md, tabmain_combined.tex, "
          f"tabmain_combined_macros.tex; tab:main cross-check "
          f"{len(res['checks']) - len(bad)}/{len(res['checks'])} identical" + (f" (differ: {bad})" if bad else ""))


if __name__ == "__main__":
    main()
