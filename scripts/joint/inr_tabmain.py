"""The INR baselines on the paper's tab:main datasets, in tab:main's own metric (eval_joint.py's headline: the relative
L1 pooled over the dynamic fields on 3D grids, the mean over fields elsewhere), so the paper session can merge SIREN's
error and every codec's encoding time into tab:main (user request 5 Nov 2026).

Per dataset, on the INR study's test items (32 grid / mesh items, 16 surface / volume items; every codec on the same
items; PDEBench CNS without inr_baseline.EXCLUDE_ITEMS): Ariadne pre-trained and fine-tuned (encoder tokens), SIREN's
best variant and step budget chosen by the headline metric, neurcomp on the 64^3 grids; encoding time per sample on one
RTX 4090 (Ariadne: GPU encoder + the encoder-side CPU geometry of a new sample, leaf tree + windows; SIREN: the single-item fit; neurcomp: per-field fits +
k-means). Plus tab:main's full-test Ariadne numbers for reference (renders/joint_eval_public: pre-trained;
renders/compression_finetune: fine-tuned), and the 256^3 MHD snapshot at Ariadne's 2^3-5^3 block bits (one sample, RTX
Pro 6000; pooled over fields with each field's sum |truth|, the same for every codec, from the SIREN fits' records).
-> <render>/tabmain_inr.json, <render>/table_tabmain_inr.md

  python scripts/joint/inr_tabmain.py [--out $SCRATCH/ariadne/inr_baseline/runs] [--render renders/inr_baseline]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
spec = importlib.util.spec_from_file_location("inr_baseline", HERE / "inr_baseline.py")
IB = importlib.util.module_from_spec(spec)
sys.modules["inr_baseline"] = IB
spec.loader.exec_module(IB)
IB._REPORT = True                                            # EXCLUDE_ITEMS apply

TABMAIN = [   # tab:main's order (paper/tables/main_results.tex)
    ("2D grids", ["riemann2d", "ieu2d_gauss", "awa2d_layer", "pdebench_cns2d", "alc2d_sin"]),
    ("3D grids", ["shear3d", "gencfd_tg3d", "gencfd_cloudshock3d", "well_tgc64", "well_mhd64"]),
    ("2D meshes and point clouds", ["awa2d_csin", "gaot_naca2412", "olbc_sqh_linear", "olbc_sqh_rubber", "airfrans",
                                    "hea2d_lsin"]),
    ("3D surfaces", ["nasa_crm", "drivaernet", "superwing", "emmi_wing_surf", "hiliftaeroml_surf", "shift_crash",
                     "shift_pump", "drivaerml_surf"]),
    ("3D volume point clouds", ["emmi_wing_vol", "hiliftaeroml_vol", "superwing_vol", "drivaerml_vol"]),
]
EVAL_PRE = REPO / "renders/joint_eval_public/Ariadne_public_fields_geo"
FT_SUMMARY = REPO / "renders/compression_finetune/summary.json"


def headline(pairs, pooled):
    """pairs: (field, abs_err, abs_true) over items; non-finite entries (fields invalid on an item) are skipped, as in
    the report and eval_joint.py. pooled: one sum over fields (3D grids), else the mean over fields of each field's
    pooled relative L1."""
    E, T = defaultdict(float), defaultdict(float)
    for f, e, t in pairs:
        if math.isfinite(e) and math.isfinite(t):
            E[f] += e
            T[f] += t
    if not E:
        return None
    return 100 * sum(E.values()) / sum(T.values()) if pooled else sum(100 * E[f] / T[f] for f in E) / len(E)


def jsonl(path):
    return IB.read_jsonl(path)


def ariadne_pairs(rows, items):
    return [(x["field"], x["abs_err"], x["abs_true"]) for r in rows if r["item"] in items for x in r["fields"]]


def siren_best_headline(name, D, rate, items, pooled, a):
    """SIREN's lowest headline error over its variants and step budgets (rows covering every item)."""
    best = None
    rf = rate.replace("*", "x")
    for cfg, st, _key, label in IB.SIREN_VARIANTS:
        rows = jsonl(Path(a.out) / "siren" / "main" / cfg / name / f"{rf}.jsonl")
        by = defaultdict(list)
        for r in rows:
            if r["item"] in items and st in r["err"]:
                by[r["steps"]].append(r)
        cur = IB.siren_curve(D, a, cfg, st).get(rate, {})
        for S, rr in by.items():
            if len({r["item"] for r in rr}) < len(items):
                continue
            e = headline([(f, ae, at) for r in rr for f, ae, at in zip(r["fields"], r["err"][st]["abs_err"],
                                                                         r["err"][st]["abs_true"])], pooled)
            p = cur.get(str(S)) or {}
            if e is not None and (best is None or e < best["err"]):
                pf = sum(r["points"] * r["n_valid"] for r in rr)
                bpp = sum((r.get("bits_st") or {}).get(st, r["bits"]) for r in rr) / pf
                best = dict(err=e, variant=label, steps=int(S), bpp=bpp,
                            t_encode=p.get("t_encode"), timing_from=p.get("timing_from"))
    return best


def mhd256(a):
    """The 256^3 snapshot in tab:main's 3D-grid metric (inr_baseline.mhd256_points): per rate Ariadne's better route
    (its 2^3 tokens at 2.88 bits / cell, below that the low-pass route), SIREN and neurcomp, pooled over fields and the
    mean over fields, with encoding times."""
    M = IB.mhd256_points(a)
    if not M:
        return None
    out = []
    for r in M["rows"]:
        if r["block"] == 8:
            continue                                     # tab:main's comparison: Ariadne's 2^3-5^3 block bits
        lp, tk = r.get("lowpass"), r["tokens"]
        ari = tk if (r["block"] == 2 or not lp or lp.get("pooled") is None) else lp
        out.append(dict(block=r["block"], bits_per_cell=r["bits_per_cell"],
                        ariadne=dict(ari, route="tokens" if ari is tk else f"2^3 tokens of the {lp['grid']}^3 low-passed grid"),
                        ariadne_block_tokens=tk, siren=r.get("siren"), neurcomp=r.get("neurcomp")))
    return dict(rows=out, weights_check=M.get("weights_check"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="/path/to/scratch/ariadne/inr_baseline/runs")
    ap.add_argument("--render", default=str(REPO / "renders/inr_baseline"))
    a = ap.parse_args()
    a.siren_tag, a.timing_tag = "main", "timing"
    S = json.loads((Path(a.render) / "summary.json").read_text())
    FT = {r["dataset"]: r for r in json.loads(FT_SUMMARY.read_text())["rows"].values()} \
        if isinstance(json.loads(FT_SUMMARY.read_text())["rows"], dict) else \
        {r["dataset"]: r for r in json.loads(FT_SUMMARY.read_text())["rows"]}
    res = dict(created=__import__("time").strftime("%Y-%m-%dT%H:%M:%S"),
               metric="relative L1 (%), pooled over the dynamic fields on 3D grids, mean over fields elsewhere "
                      "(tab:main's / eval_joint.py's headline)", groups=[])
    for gname, names in TABMAIN:
        G = dict(group=gname, datasets=[])
        for n in names:
            D = S["datasets"].get(n)
            js = json.loads((EVAL_PRE / f"{n}.json").read_text())
            typ = D["type"] if D else ("grid3d" if gname == "3D grids" else None)
            pooled = gname == "3D grids"
            row = dict(dataset=n, name=IB.NAMES.get(n, n), held_out=(D or {}).get("role") == "heldout",
                       full_test=dict(n_items=js["eval_set"]["n_items"], bpp=js["bits_per_point"],
                                      ariadne=js["pooled_relL1"] if pooled else js["mean_relL1"],
                                      ariadne_ft=(FT.get(n) or {}).get("err", {}).get("ariadne_ft", {}).get("headline")))
            if D:
                mr = D["main_rate"]
                items = set(D["items"]) - set(IB.EXCLUDE_ITEMS.get(n, ()))
                row.update(rate=mr, n_items=len(items), bpp=D["ariadne"]["pre"][mr]["bpp"])
                for tag in ("pre", "ft"):
                    p = D["ariadne"].get(tag, {}).get(mr)
                    rows = jsonl(Path(a.out) / "ariadne" / tag / n / f"{mr}.jsonl")
                    row[f"ariadne_{tag}"] = None if not p else dict(
                        err=headline(ariadne_pairs(rows, items), pooled),
                        t_encode=p["t_encode"] + (p["t_geometry"] or 0) + (p["t_prep"] or 0))
                row["siren"] = siren_best_headline(n, D, mr, items, pooled, a)
                full = set(range(js["eval_set"]["n_items"])) - set(IB.EXCLUDE_ITEMS.get(n, ()))
                # SIREN on the whole test split where it was run there (elasticity rubber: its full-test error is
                # dominated by stress spikes on items outside the INR subset): comparable with tab:main's numbers
                row["siren_full_test"] = siren_best_headline(n, D, mr, full, pooled, a) if len(full) > len(items) else None
                nc = jsonl(Path(a.out) / "neurcomp" / "long" / n / f"{mr}.jsonl")
                nc = [r for r in nc if r["item"] in items]
                row["neurcomp"] = None if len({r["item"] for r in nc}) < len(items) else dict(
                    err=headline([(x["field"], x["abs_err"], x["abs_true"]) for r in nc for x in r["fields"]], pooled),
                    t_encode=float(np.mean([r["timing"]["encode"] for r in nc])), recipe="step-matched (4k steps)")
            G["datasets"].append(row)
        res["groups"].append(G)
    res["mhd256"] = mhd256(a)
    Path(a.render, "tabmain_inr.json").write_text(json.dumps(res, indent=1))
    Path(a.render, "table_tabmain_inr.md").write_text(markdown(res))
    print(f"-> {a.render}/tabmain_inr.json, table_tabmain_inr.md")


def ms(t):
    return "--" if t is None else IB.tmin(t)


def markdown(res):
    f3 = lambda x: "--" if x is None else f"{x:#.3g}"
    L = ["# SIREN and neurcomp on tab:main's datasets", "",
         "Relative L1 (%) in tab:main's metric (pooled over the dynamic fields on 3D grids, the mean over fields "
         "elsewhere). Columns 'full test': tab:main's numbers (all test items). The other columns: every codec on the "
         "INR study's items (32 grid / mesh, 16 surface / volume test items), encoding time per sample on one RTX 4090 "
         "in brackets (Ariadne: GPU encoder + the encoder-side CPU geometry of a new sample, leaf tree + windows; SIREN: the single-item fit of its best "
         "variant and step budget; neurcomp: step-matched recipe, per-field fits + k-means). Bits: Ariadne's / "
         "SIREN's per point and field. '--': not run.", "",
         "| dataset | items | bits / pt | Ariadne, full test | fine-tuned, full test | SIREN, full test | "
         "Ariadne (same items) | fine-tuned (same items) | SIREN (same items) | SIREN / Ariadne fine-tuned | neurcomp |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    ratios, ratios_pre, speed = defaultdict(list), defaultdict(list), defaultdict(list)
    for G in res["groups"]:
        L.append(f"| *{G['group']}* | | | | | | | | | | |")
        for r in G["datasets"]:
            ft_full = r["full_test"]["ariadne_ft"]
            pre, ft, s, nc = r.get("ariadne_pre"), r.get("ariadne_ft"), r.get("siren"), r.get("neurcomp")
            name = r["name"] + ("*" if r["held_out"] else "")
            bits = f"{r['bpp']:.2f} / {s['bpp']:.2f}" if (s and r.get("bpp")) else (f"{r['bpp']:.2f}" if r.get("bpp") else "--")
            c_pre = f"{f3(pre['err'])} ({ms(pre['t_encode'])})" if pre else "--"
            c_ft = f"{f3(ft['err'])} ({ms(ft['t_encode'])})" if ft else "--"
            c_s = f"{f3(s['err'])} ({ms(s['t_encode'])})" if s else "--"
            c_r = f"{s['err'] / ft['err']:.2f}" if (s and ft) else "--"
            c_n = f"{f3(nc['err'])} ({ms(nc['t_encode'])})" if nc else ("n/a" if not G["group"].startswith("3D grids") else "--")
            if s and ft:
                ratios[G["group"]].append(s["err"] / ft["err"]); ratios["all"].append(s["err"] / ft["err"])
                if pre:
                    ratios_pre[G["group"]].append(s["err"] / pre["err"]); ratios_pre["all"].append(s["err"] / pre["err"])
                if s["t_encode"] and ft["t_encode"]:
                    speed[G["group"]].append(s["t_encode"] / ft["t_encode"]); speed["all"].append(s["t_encode"] / ft["t_encode"])
            sf = r.get("siren_full_test")
            L.append(f"| {name} | {r.get('n_items', '--')} | {bits} | {f3(r['full_test']['ariadne'])} | {f3(ft_full)} | "
                     f"{f3(sf['err']) if sf else '--'} | {c_pre} | {c_ft} | {c_s} | {c_r} | {c_n} |")
    gm = lambda x: float(np.exp(np.mean(np.log(x))))
    L += ["", "SIREN against Ariadne on the same items, as tab:main's summary rows (SIREN's error relative to Ariadne's, "
          "geometric mean over the datasets with both; datasets where Ariadne is more accurate; SIREN's encoding time "
          "relative to Ariadne's, geometric mean and range):", "",
          "| group | datasets | SIREN / Ariadne pre-trained | SIREN / Ariadne fine-tuned | fine-tuned more accurate | "
          "SIREN's time / Ariadne's |", "|---|---|---|---|---|---|"]
    for g in [G["group"] for G in res["groups"]] + ["all"]:
        if ratios.get(g):
            sp = f"{gm(speed[g]):.0f}x ({min(speed[g]):.0f}-{max(speed[g]):.0f}x)" if speed.get(g) else "--"
            L.append(f"| {g} | {len(ratios[g])} | {gm(ratios_pre[g]):.2f} | {gm(ratios[g]):.2f} | "
                     f"{sum(x > 1 for x in ratios[g])} | {sp} |")
    M = res.get("mhd256")
    if M:
        L += ["", "The 256^3 MHD snapshot (one sample, 16.8M cells, 7 fields; RTX Pro 6000 for every codec), pooled over "
              "fields (in brackets: the mean over fields, the time):", "",
              "| bits / cell (block) | Ariadne | SIREN | neurcomp |", "|---|---|---|---|"]
        for r in M["rows"]:
            c = lambda v: "--" if not v else f"{f3(v['pooled'])} ({f3(v['mean'])}, {ms(v['t_encode'])})"
            L.append(f"| {r['bits_per_cell']:.2f} ({r['block']}^3) | {c(r.get('ariadne'))} | {c(r.get('siren'))} | "
                     f"{c(r.get('neurcomp'))} |")
        if M.get("weights_check"):
            w = M["weights_check"]
            L += ["", f"Weights check: mhd_large's own pooled 2^3 error {w['mhd_large_pooled']:.4f} %, recomputed from "
                  f"per-field errors with the SIREN record's |truth| sums {w['recomputed']:.4f} %."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
