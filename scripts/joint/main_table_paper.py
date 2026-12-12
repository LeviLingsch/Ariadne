#!/usr/bin/env python3
"""Table 1 of the Ariadne paper (6 Nov 2026): the combined table of fields and geometry.

Fields: the booktabs body written by the INR study (renders/inr_baseline/tabmain_combined.tex: Ariadne, CNN, SP on the
full test splits | Ariadne fine-tuned, Ariadne optimized, SIREN on a subset), used verbatim, and its macros
(renders/inr_baseline/tabmain_combined_macros.tex, prefix \\Cmb), copied into the paper's numbers.
Geometry: surface error (acc, mean over the items, in median point spacings) at n_max 32 of
  Ariadne's encoder tokens, G-PCC (best mode per item: octree, + MLS, trisoup) and Draco   (rd_table.json)
  | SparsePCGC fine-tuned (better of raw / + MLS per item), Ariadne's optimized tokens, SIREN-SDF
  (learned_codec/rd_table.json, rd_table.json, siren_sdf.json), all read off at Ariadne's bits per point.
Ratios in the footer and macros are dataset-level (ratio of dataset means), geometric means over the datasets, as
paper_tables.py does for the field rows; the SIREN-SDF ratios against the optimized tokens quoted in the appendix are
siren_sdf.json's geometric means over the items.
7 Nov 2026 (user): a NeurComp column in the fitted group (the INR study's 3D-grid fits, '--' elsewhere) and a block of
rows beyond the training data, outside the footer's statistics, with the numbers that exist (no new runs):
  ERA5 (text macros only; dropped from the table by the user, 7 Nov) Ariadne zero-shot on the common 0.25 deg truth (renders/era5_zeroshot_public/runs/
                              fine_public), HEALPix log-log interpolated between N_side 48 and 64 to the image's 23,400
                              tokens; CNN = the Poseidon-pretrained 2D Phaedra tokenizer (cnn_grid, lat-lon only).
                              Area-weighted relative L1 of the anomaly, mean over the levels, then over the 6 variables.
  convective boundary layer   Ariadne zero-shot, 2^3 blocks, h_P = 1/64 (renders/cbl_frame/summary.json): relative L1
                              of the anomaly, mean over the test snapshots, then over u, v, w, temperature.
  The field body is tabmain_combined.latex(res, neurcomp=True, ...) on tabmain_combined.json; the script first
  checks that latex(res) reproduces the INR study's tabmain_combined.tex.
9 Nov 2026 (user): the CNN on the 2D / 3D grids only (cnn_grids), compression against single precision instead of
bits per point (fields: 32 / bits per point and field; geometry: 96 / bits per surface point, octree included; no
entropy coding), the boundary layer as the last 3D-grid row marked $^{\dagger}$ (still outside the footer), and the
geometry footer's count of the optimized tokens against SIREN under the SIREN column.
12 Nov 2026 (user): the boundary layer is one more held-out 3D grid ($^{*}$, footnote $^{\dagger}$: 128^3, error of
the anomaly) and enters the footer like every other row (its runs recorded no encoding times, so the time rows are
over the other datasets); Tab* macros carry the counts and ratios of the table with it (29 datasets, 7 held out).

  python scripts/joint/main_table_paper.py            # -> report/paper/tables/main_combined.tex, report/paper/numbers_combined.tex
"""
import argparse
import json
import math
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
GEO = ["abc", "thingi10k", "gso", "superwing", "drivaernet", "nasa_crm"]
GEO_ACC = "acc_all"     # 12 Nov 2026 (user): surface error over every decoded vertex, as paper_tables.GEO_ACC
GEO_NAME = {"abc": "ABC", "thingi10k": "Thingi10K", "gso": "GSO", "superwing": "SuperWing",
            "drivaernet": "DrivAerNet++", "nasa_crm": "NASA CRM$^{*}$"}
SHAPES = ["abc", "thingi10k", "gso"]
SHORT = {
    "one model for all datasets (full test sets)": "one model (full test sets)",
    "fitted per dataset or sample (same test samples)": "fitted (test subset)",
    "{error relative to Ariadne (geometric mean)}": "{error / Ariadne (geom.\\ mean)}",
    "{datasets where Ariadne is more accurate}": "{Ariadne more accurate}",
    "{encoding time relative to Ariadne (geometric mean)}": "{encoding time / Ariadne (geom.\\ mean)}",
    "& Ariadne & CNN & SP &": "& Ariadne & Phaedra & SP &",      # user (12 Nov): the CNN column is called Phaedra
}
ERA5_RUNS = REPO / "renders/era5_zeroshot_public/runs/fine_public"
ERA5_VARS = ["geopotential", "temperature", "u_component_of_wind", "v_component_of_wind", "specific_humidity",
             "vertical_velocity"]
ERA5_MATCH = 23400                      # the lat-lon image's tokens per snapshot
CBL_SUMMARY = REPO / "renders/cbl_frame/summary.json"
CBL_BASELINES = REPO / "renders/cbl_baselines/summary.json"     # cbl_baselines.py report (user 7 Nov: every method)
CBL_FIELDS = ["u", "v", "w", "temperature"]
CMB = ["CmbFtGainAll", "CmbOptGainAll", "CmbSirenOverFtAll", "CmbFtWinsAll", "CmbFtCountAll", "CmbSirenTimeOverFtAll", "CmbOptWinsAll", "CmbOptCountAll", "CmbSirenTimeOverOptAll", "CmbNeurcompSirenMin", "CmbNeurcompSirenMax"]


def gmean(xs):
    xs = list(xs)
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def load_module(name, path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def era5_vars(cfg):
    """{variable: area-weighted anomaly rel-L1 (%), mean over the 13 levels} and the tokens per snapshot of one run."""
    d = json.loads((ERA5_RUNS / f"{cfg}.json").read_text())
    return {v: mean(d[v]["anom_relL1"]) for v in ERA5_VARS}, int(d["tokens_per_snapshot"]), d


def beyond(fmt_err):
    """Rows beyond the training data (zero-shot), outside the footer, and the macros the text quotes."""
    M = {}
    cnn, t_c, dc = era5_vars("cnn_grid")
    ll, t_l, dl = era5_vars("grid128")
    h48, t48, _ = era5_vars("hpx_n48_xg")
    h64, t64, _ = era5_vars("hpx_n64_xg")
    assert t_c == t_l == ERA5_MATCH and t48 < ERA5_MATCH < t64
    for d in (dc, dl):                                      # the runs' own summary = mean over variables and levels
        assert abs(mean(era5_vars(d["config"])[0].values()) - float(d["mean_anom_relL1"])) < 1e-3   # per-level values stored to 4 decimals
    f = (math.log(ERA5_MATCH) - math.log(t48)) / (math.log(t64) - math.log(t48))
    hpx = {v: math.exp((1 - f) * math.log(h48[v]) + f * math.log(h64[v])) for v in ERA5_VARS}
    e_cnn, e_ll, e_hpx = (mean(x.values()) for x in (cnn, ll, hpx))
    M["GenEraCnnRatio"] = f"{gmean(ll[v] / cnn[v] for v in ERA5_VARS):.2f}"         # gm over the variables
    M["GenEraHpxGain"] = f"{100 * (1 - gmean(hpx[v] / ll[v] for v in ERA5_VARS)):.1f}"
    bits_e = float(dl["bits_per_token"]) * ERA5_MATCH / (13 * 240 * 120)   # 13 levels of the 240 x 120 image
    cbl = json.loads(CBL_SUMMARY.read_text())
    assert cbl["chosen"] == "h64"
    cf = {k: float(cbl["test"]["per_field"][k]["new"]) for k in CBL_FIELDS}
    e_cbl = mean(cf.values())
    vel = [cf[k] for k in ("u", "v", "w")]
    M["GenCblVelMin"], M["GenCblVelMax"] = f"{min(vel):.1f}", f"{max(vel):.1f}"
    M["GenCblT"] = f"{cf['temperature']:.2f}"
    d = "--"
    # user 7 Nov: ERA5 stays in the text only (its macros above); the table gets the boundary layer with every method
    # (cbl_baselines.py report; '\\pend' until a method's runs are in, bold = the lowest of each group)
    cells = dict(ariadne=e_cbl)
    if CBL_BASELINES.exists():
        mb = json.loads(CBL_BASELINES.read_text())["methods"]
        if "ariadne" in mb:
            assert abs(mb["ariadne"]["cell"] - e_cbl) < 1e-6, (mb["ariadne"]["cell"], e_cbl)
        cells.update({k: v["cell"] for k, v in mb.items() if k != "ariadne"})

    def grp(keys):
        have = [cells[k] for k in keys if k in cells]
        lo = min(have) if len(have) > 1 else None
        return [(f"\\textbf{{{fmt_err(cells[k])}}}" if cells[k] == lo else fmt_err(cells[k])) if k in cells
                else r"\pend" for k in keys]
    row = grp(("ariadne", "cnn", "sp")) + grp(("ft", "opt", "siren", "neurcomp"))
    base = [cells[k] / e_cbl for k in ("cnn", "sp", "siren", "neurcomp") if k in cells]
    if len(base) == 4:                     # every other method's error / the pre-trained Ariadne's (text, sec 4.2)
        M["GenCblBaseMin"], M["GenCblBaseMax"] = f"{min(base):.1f}", f"{max(base):.1f}"
    rows = [f"Convective boundary layer$^{{\\dagger}}$ & {32 / (23 / 8):.0f}$\\times$ & " + " & ".join(row) + r" \\"]
    print(f"ERA5 per variable (%): CNN {cnn}\n lat-lon {ll}\n HEALPix@{ERA5_MATCH} {hpx}")
    print(f"ERA5 means: CNN {e_cnn:.3f} lat-lon {e_ll:.3f} HEALPix {e_hpx:.3f}; CBL {cf} mean {e_cbl:.3f}")
    return rows, M, cells


def geometry(rd, learned, siren):
    rows, M = [], {}
    rat_g, rat_d, rat_p, rat_ps, rat_os, rat_bs, rel_base = [], [], [], [], [], [], []
    pgd = {}                                                           # SparsePCGC-ft / G-PCC per set
    for ds in GEO:
        enc = [r for r in rd["per_item"] if r["dataset"] == ds and r["n_max"] == 32 and r["kind"] == "encoder"]
        opt = [r for r in rd["per_item"] if r["dataset"] == ds and r["n_max"] == 32 and r["kind"] == "optimised"]
        lrn = [r for r in learned["per_item"] if r["dataset"] == ds and r["n_max"] == 32 and r["kind"] == "encoder"]
        assert enc and opt and lrn, ds
        a = mean(r["acc"] for r in enc)
        o = mean(r["acc"] for r in opt)
        g = mean(min(v for v in (r.get(f"{m}|acc") for m in ("G-PCC octree", "G-PCC + MLS", "G-PCC trisoup"))
                     if v is not None) for r in enc)
        dr = [r["Draco|acc"] for r in enc if r.get("Draco|acc") is not None]
        assert len(dr) == len(enc), ds          # Draco covers every item at n_max 32 (else paper_tables' dagger rule)
        d = mean(dr)
        p = mean(min(v for v in (r.get("SparsePCGC-ft|acc"), r.get("SparsePCGC-ft + MLS|acc")) if v is not None)
                 for r in lrn)
        sm = siren["summary"][f"A|{ds}|32"]
        s = float(sm["acc"])
        assert abs(float(sm["enc|acc"]) - a) < 2e-3 and abs(float(sm["opt|acc"]) - o) < 2e-3, ds  # same items
        bits = mean(r["bits_per_point"] for r in enc)
        left, right = (a, g, d), (p, o, s)
        bl = lambda v, grp: f"\\textbf{{{v:.3f}}}" if v == min(grp) else f"{v:.3f}"   # noqa: E731
        f4 = lambda v, grp: (f"\\textbf{{{v:.4f}}}" if v == min(grp) else f"{v:.4f}") if v < 0.01 else bl(v, grp)  # noqa: E731
        rows.append(f"{GEO_NAME[ds]} & {96 / bits:.0f}$\\times$ & " + " & ".join(f4(v, left) for v in left) + " & "
                    + " & ".join(f4(v, right) for v in right) + r" \\")
        rat_g.append(g / a); rat_d.append(d / a); rat_p.append(p / s); rat_os.append(o / s)
        rat_bs.append(min(g, d, p) / s)
        pgd[ds] = p / g
        rel_base.append((p / a, o / a, s / a))                         # the fitted columns against the base tokens
        if ds in SHAPES:
            rat_ps.append(p / g)
    # SparsePCGC-ft relative to Ariadne's encoder tokens, dataset-level
    pa = []
    for ds in GEO:
        enc = [r for r in rd["per_item"] if r["dataset"] == ds and r["n_max"] == 32 and r["kind"] == "encoder"]
        lrn = [r for r in learned["per_item"] if r["dataset"] == ds and r["n_max"] == 32 and r["kind"] == "encoder"]
        pa.append(mean(min(v for v in (r.get("SparsePCGC-ft|acc"), r.get("SparsePCGC-ft + MLS|acc")) if v is not None)
                       for r in lrn) / mean(r["acc"] for r in enc))
    M["GeoMainPcgcRatio"] = f"{gmean(pa):.1f}"
    gains = [100 * (1 - x) for x in rat_ps]
    M["GeoPcgcGainMin"], M["GeoPcgcGainMax"] = f"{min(gains):.0f}", f"{max(gains):.0f}"
    M["GeoSirenCodecMin"], M["GeoSirenCodecMax"] = f"{min(rat_bs):.1f}", f"{max(rat_bs):.0f}"
    ro = {ds: float(siren["summary"][f"A|{ds}|32"]["ratio_opt"]) for ds in GEO}   # SIREN / opt, gm over items
    lose = [ro[ds] for ds in GEO if ro[ds] > 1]
    win = [1 / ro[ds] for ds in GEO if ro[ds] < 1]
    rng = lambda v, k=1: (f"{min(v):.{k}f}", f"{max(v):.{k}f}") if v else (r"\pend", r"\pend")   # noqa: E731
    M["GeoSirenOptLoseMin"], M["GeoSirenOptLoseMax"] = rng(lose)
    M["GeoSirenOptWinMin"], M["GeoSirenOptWinMax"] = rng(win)       # empty since the all-vertex metric (12 Nov 2026)
    # 12 Nov 2026 (all-vertex metric): SIREN against Ariadne's tokens and the codecs on every set
    M["GeoSirenOptWins"] = str(len(win))                            # sets where SIREN beats the optimized tokens
    # dataset means over the items, as Table 1's geometry block (SIREN / Ariadne's encoder / optimized tokens)
    M["GeoSirenOverOptMin"], M["GeoSirenOverOptMax"] = rng([1 / x for x in rat_os])
    se = [rb_[2] for rb_ in rel_base]
    M["GeoSirenOverEncMin"], M["GeoSirenOverEncMax"] = rng(se)
    M["GeoSirenOverEncGm"] = f"{gmean(se):.1f}"
    M["GeoSirenBeatsCodec"] = str(sum(x > 1 for x in rat_bs))       # sets where SIREN beats the strongest codec
    # share of decoded vertices farther than 3 s from the true surface (n_max 32, mean over the items per set)
    st_s = [100 * mean(x["stray"] for x in siren["per_item"] if x["dataset"] == ds and x["n_max"] == 32 and x["arm"] == "A")
            for ds in GEO]
    st_a = [100 * mean(r["stray"] for r in rd["per_item"] if r["dataset"] == ds and r["n_max"] == 32
                       and r["kind"] == "encoder") for ds in GEO]
    g2 = lambda v: f"{v:.2g}"                                        # noqa: E731
    M["GeoSirenStrayMin"], M["GeoSirenStrayMax"], M["GeoAriStrayMax"] = g2(min(st_s)), g2(max(st_s)), g2(max(st_a))
    # app:geometry-rd (12 Nov 2026: were typed by hand): the strongest classical codec's error over Ariadne's, geometric
    # mean over the items (rd_table summary 'best|acc|ratio' = Ariadne / codec), leaves of 64, 32 and 16 points
    S, L = rd["summary"], learned["summary"]
    inv = lambda key, ds, nm, kind, src=S: 1 / src[f"{ds}|{nm}|{kind}"][key]                  # noqa: E731
    f_ = lambda v: f"{v:.0f}" if v >= 9.95 else f"{v:.1f}"                                     # noqa: E731
    tag = {"abc": "ABC", "thingi10k": "Thingi", "gso": "GSO", "superwing": "SW", "drivaernet": "DN", "nasa_crm": "CRM"}
    allr = {k: [] for k in ("encoder", "optimised", "encoder_pts", "optimised_pts", "learned")}
    for ds in GEO:
        v = [inv("best|acc|ratio", ds, nm, "encoder") for nm in (64, 32, 16)]
        M[f"GeoRdEnc{tag[ds]}"] = f"{f_(v[0])}, {f_(v[1])} and {f_(v[2])}"
        for nm in (64, 32, 16):
            allr["encoder"].append(inv("best|acc|ratio", ds, nm, "encoder"))
            allr["optimised"].append(inv("best|acc|ratio", ds, nm, "optimised"))
            allr["learned"].append(inv("best+learned_ft|acc|ratio", ds, nm, "optimised", L))
            if ds in SHAPES:
                allr["encoder_pts"].append(inv("best|acc|ratio", ds, nm, "encoder_pts"))
                allr["optimised_pts"].append(inv("best|acc|ratio", ds, nm, "optimised_pts"))
    for k, name in (("encoder", "Enc"), ("optimised", "Opt"), ("encoder_pts", "PtsEnc"), ("optimised_pts", "PtsOpt"),
                    ("learned", "LearnedOpt")):
        M[f"GeoRd{name}Min"], M[f"GeoRd{name}Max"] = f_(min(allr[k])), f_(max(allr[k]))
    bits = [S[f"{ds}|{nm}|encoder"]["bits_per_point"] for ds in GEO for nm in (64, 32, 16)]
    M["GeoRdBitsMin"], M["GeoRdBitsMax"] = f"{min(bits):.1f}", f"{max(bits):.0f}"
    M["GeoPcgcGainDN"] = f"{100 * (1 - pgd['drivaernet']):.0f}"          # SparsePCGC-ft against G-PCC, n_max 32
    M["GeoPcgcLossSW"] = f"{100 * (pgd['superwing'] - 1):.0f}"
    # footer (user, 6 Nov 2026): every column relative to Ariadne's base tokens; wins: the base tokens against G-PCC,
    # Draco and SparsePCGC, the optimized tokens against SIREN; no header row across the rule base | fitted
    rb = list(zip(*rel_base))
    foot = [r"\midrule",
            r"\multicolumn{2}{@{}l}{error / Ariadne (geom.\ mean)} & 1 & "
            + f"{gmean(rat_g):.1f} & {gmean(rat_d):.1f} & {gmean(rb[0]):.1f} & {gmean(rb[1]):.2f} & {gmean(rb[2]):.2f}"
            + r" \\",
            r"\multicolumn{2}{@{}l}{Ariadne more accurate} & & "
            + f"{sum(x > 1 for x in rat_g)}/6 & {sum(x > 1 for x in rat_d)}/6 & {sum(x > 1 for x in rb[0])}/6 & & "
            + f"{sum(x < 1 for x in rat_os)}/6" + r" \\"]
    head = [r"\midrule",
            r"geometry & compression & Ariadne & G-PCC & Draco & SparsePCGC & Ariadne opt. & SIREN \\",
            r"\midrule"]
    return head + rows + foot, M


def times_table(res, tmc):
    """12 Nov 2026 (user): per-dataset mean encoding time per sample of every Table-1 method (the footer's data,
    tabmain_combined.json), and SIREN's time over the fine-tuned Ariadne's (the text's 20x to 8,000x).
    Phaedra and NeurComp on the grids only, as in Table 1; the boundary layer recorded no times."""
    keys = ("ariadne", "cnn", "sp", "ft", "opt", "siren", "neurcomp")
    grids = ("grid2d", "grid3d")
    L = [r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
         r" & \multicolumn{3}{c}{one model} & \multicolumn{4}{c}{fitted per dataset or sample} & SIREN / \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-8}",
         r"dataset & Ariadne & Phaedra & SP & fine-tuned & optimized & SIREN & NeurComp & fine-tuned \\", r"\midrule"]
    ratios = []
    for G in res["groups"]:
        L.append(r"\multicolumn{9}{@{}l}{\emph{" + tmc.TYPE_NAME[G["type"]] + r"}} \\")
        for r in G["datasets"]:
            cells = []
            for k in keys:
                v = (r.get(k) or {}).get("t_encode")
                off = k in ("cnn", "neurcomp") and r["type"] not in grids
                cells.append("--" if off or not v else tmc.fmt_time(v, tex=True))
            q = r["siren"]["t_encode"] / r["ft"]["t_encode"]
            ratios.append(q)
            cells.append(f"{q:,.0f}".replace(",", "{,}"))
            L.append(r["name"] + ("$^{*}$" if r["held_out"] else "") + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L) + "\n", min(ratios), max(ratios)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fields", default=str(REPO / "renders/inr_baseline/tabmain_combined.tex"))
    ap.add_argument("--fields-json", default=str(REPO / "renders/inr_baseline/tabmain_combined.json"))
    ap.add_argument("--fields-macros", default=str(REPO / "renders/inr_baseline/tabmain_combined_macros.tex"))
    ap.add_argument("--rd", default=str(REPO / "renders/geometry_rd_public/rd_table.json"))
    ap.add_argument("--learned", default=str(REPO / "renders/geometry_rd_public/learned_codec/rd_table.json"))
    ap.add_argument("--siren", default=str(REPO / "renders/geometry_rd_public/siren_sdf.json"))
    ap.add_argument("--report", default=str(REPO / "report"))
    ap.add_argument("--whole-rows", default=None, help="opt-in (user, 3 Dec): full_volume.py batch-report JSON; one "
                    "whole-sample row under each subsampled dataset (scripts/joint/whole_sample_rows.py)")
    a = ap.parse_args()
    rd, learned, siren = (json.loads(Path(p).read_text()) for p in (a.rd, a.learned, a.siren))
    for p_, js_ in ((a.rd, rd), (a.learned, learned), (a.siren, siren)):   # one geometry metric (paper_tables.GEO_ACC)
        if js_.get("acc_metric", "acc") != GEO_ACC:
            raise SystemExit(f"{p_}: geometry metric {js_.get('acc_metric', 'acc')}, the paper uses {GEO_ACC}")
    geo, M = geometry(rd, learned, siren)
    tmc = load_module("tabmain_combined", REPO / "scripts/joint/tabmain_combined.py")
    res = json.loads(Path(a.fields_json).read_text())
    fpath = Path(a.fields)
    assert tmc.latex(res) == fpath.read_text(), "tabmain_combined.json and .tex disagree: rerun tabmain_combined.py"
    extra, MB, cells = beyond(tmc.fmt_err)
    M.update(MB)
    # 12 Nov (user): the boundary layer as one more held-out 3D grid, in the footer's statistics
    import copy
    res2 = copy.deepcopy(res)
    g3 = [G for G in res2["groups"] if G["type"] == "grid3d"][0]
    assert set(cells) == {"ariadne", "cnn", "sp", "ft", "opt", "siren", "neurcomp"}, sorted(cells)
    g3["datasets"].append(dict(dataset="cbl", name="Convective boundary layer$^{*\\dagger}$", held_out=False,
                               type="grid3d", bits_per_point=23 / 8, pre_same=dict(err=cells["ariadne"]),
                               **{k: dict(err=v) for k, v in cells.items()}))
    res2["summary"] = tmc.summarize(res2)
    rows2 = [r for G in res2["groups"] for r in G["datasets"]]
    S2 = res2["summary"]
    sf, so, sp, gc = S2["all"]["siren_vs_ft"], S2["all"]["opt_vs_siren"], S2["all"]["sp_vs_ariadne"], S2["grids"]["cnn_vs_ariadne"]
    M.update(TabNumDatasets=len(rows2), TabNumHeldout=sum(r["held_out"] for r in rows2) + 1,
             TabCnnWins=gc["ref_more_accurate"], TabCnnCount=gc["n"], TabSpWins=sp["ref_more_accurate"],
             TabSpCount=sp["n"], TabSpRatio=f"{sp['err_ratio_gmean']:.1f}",
             TabFtGain=f"{100 * (1 - S2['all']['ft_vs_pre_same']['err_ratio_gmean']):.0f}",
             TabSirenOverFt=f"{sf['err_ratio_gmean']:.2f}", TabSirenWinsFt=sf["n"] - sf["ref_more_accurate"], TabFtWinsSiren=sf["ref_more_accurate"],
             TabSirenCount=sf["n"], TabOptWinsSiren=so["n"] - so["ref_more_accurate"])
    full = tmc.latex(res2, neurcomp=True, cnn_grids=True, compression=True)
    first = full.splitlines()[0]
    drop = (r"\begin{tabular}", r"\end{tabular}", r"\bottomrule")    # whole lines (the column spec has braces)
    body = "\n".join(l for l in full.splitlines() if not l.strip().startswith(drop)).rstrip() + "\n"
    for old, new in SHORT.items():          # shorter labels so that the table fits the text width
        if old not in body:
            print(f"warning: label not found in the INR study's body: {old}")
        body = body.replace(old, new)
    # user (12 Nov): the data-type headers in bold italics
    body = re.sub(r"\\multicolumn\{5\}\{@\{\}l\|\}\{\\emph\{([^}]*)\}\}",
                  lambda m: r"\multicolumn{5}{@{}l|}{\textbf{\emph{" + m.group(1) + "}}}", body)
    spec = re.match(r"\\begin\{tabular\}\{(.*)\}\s*$", first)      # column spec (rule base | fitted)
    colspec = spec.group(1)
    out = [r"\begin{tabular}{" + colspec + "}", body.rstrip()] + geo + [r"\bottomrule", r"\end{tabular}"]
    rep = Path(a.report)
    text = "\n".join(out) + "\n"
    if a.whole_rows:                        # opt-in: rows outside the footer statistics
        ws = load_module("whole_sample_rows", REPO / "scripts/joint/whole_sample_rows.py")
        text, done = ws.apply(text, json.loads(Path(a.whole_rows).read_text()))
        print(f"whole-sample rows: {done}")
    (rep / "paper" / "tables" / "main_combined.tex").write_text(text)
    tt, qmin, qmax = times_table(res, tmc)               # per-dataset encoding times (appendix, tab:main-times)
    (rep / "paper" / "tables" / "main_times.tex").write_text(tt)
    M.update(TimeSirenFtMin=f"{qmin:.0f}", TimeSirenFtMax=f"{qmax:,.0f}".replace(",", "{,}"))
    lines = ["% generated by scripts/joint/main_table_paper.py: geometry rows of Table 1 (dataset-level ratios at n_max 32)"]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()]
    mpath = Path(a.fields_macros)
    if mpath.exists():
        lines += ["% from the INR study (renders/inr_baseline/tabmain_combined_macros.tex)", mpath.read_text().rstrip()]
    # the combined-table numbers the text quotes; \pend until the INR study defines them (or under other names)
    lines += ["% fallbacks: \\pend until defined above"]
    lines += [f"\\providecommand{{\\{k}}}{{\\pend}}" for k in CMB]
    (rep / "paper" / "numbers_combined.tex").write_text("\n".join(lines) + "\n")
    for k, v in M.items():
        print(k, v)
    print("fields: INR study body + NeurComp + beyond the training data | macros:", mpath.exists())


if __name__ == "__main__":
    main()
