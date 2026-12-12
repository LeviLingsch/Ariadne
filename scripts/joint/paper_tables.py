#!/usr/bin/env python
"""Tables and number macros of the Ariadne paper draft (27 Oct 2026), generated from the evaluation outputs so that
every number in the text and tables comes from one place:

  renders/joint_eval_public/Ariadne_public_fields_geo       Ariadne, full test splits (quantized, the standard eval)
  renders/joint_eval_public/Ariadne_public_fields_geo_cont  the same, decoded from the encoder's continuous embedding
  renders/joint_eval_public/Ariadne_public_fields           the fields-only control model (cost of the geometry stream)
  renders/gaot_ae/{A,B,N}/<dataset>.json                    GAOT-AE baselines (A: matched bits, VQ; B: continuous; N: GAOT)
  renders/joint_eval_public/TokenSet_public_{vq8192_qkn,vq8192_qkn_bypass,cont_qkn}
                                                            Supernode Perceiver (SP): quantized, its continuous latents,
                                                            trained without quantization (eval_tokenset.py)
  $SCRATCH/ariadne/code_opt/final, .../geometry_aligned   the four latent settings (code_opt_eval.py, token_search.py)
  renders/operator_threshold_opt/summary.json               tab:operator: optimized tokens, n_max 16 (operator_opt_table.py)
  renders/inr_baseline/summary.json                         per-sample neural fields (SIREN, meta-INR) against Ariadne
                                                            pre-trained / fine-tuned / optimized tokens (inr_paper.py)
  renders/end_to_end_compression/{summary.json,table.tex}   whole CFD surface samples as tokens (e2e_paper.py)
  $SCRATCH/ariadne/joint_cache/<dataset>/manifest.json    split sizes

Writes into <report>/paper/: numbers.tex (\\newcommand macros) and tables/{main_results, cnn_types, latent_types,
latent_datasets, datasets, full_results, geometry, gaot, operator, sp_types, inr, e2e}.tex. Columns of baselines that are still being rerun on public data print
\\pend.

  python scripts/joint/paper_tables.py --report ./report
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
TYPES = ["grid2d", "grid3d", "mesh2d", "surface3d", "volume3d"]
SP_RUNS = {"sp": "TokenSet_public_vq8192_qkn",              # Supernode Perceiver, quantized like Ariadne (23 bits)
           "spb": "TokenSet_public_vq8192_qkn_bypass",      # the same checkpoint decoded from its continuous latents
           "spc": "TokenSet_public_cont_qkn"}               # trained and evaluated without quantization
TYPE_TEX = {"grid2d": "2D grids", "grid3d": "3D grids", "mesh2d": "2D meshes and point clouds",
            "surface3d": "3D surfaces", "volume3d": "3D volume point clouds", "geometry": "Geometry"}
SOURCE = {   # citation keys of the datasets (None: still to be confirmed)
    "riemann2d": "herde2024poseidon", "ieu2d_gauss": "herde2024poseidon", "awa2d_layer": "herde2024poseidon",
    "alc2d_sin": "herde2024poseidon", "pdebench_cns2d": "takamoto2022pdebench", "shear3d": "raonic2026gencfd",
    "gencfd_tg3d": "raonic2026gencfd", "gencfd_cloudshock3d": "raonic2026gencfd,lye2020alsvinn",
    "well_tgc64": "ohana2024well,hirashima2023",
    "well_mhd64": "ohana2024well,burkhart2020cats", "awa2d_csin": "mousavi2025rigno", "hea2d_lsin": "mousavi2025rigno",
    "gaot_naca2412": "wen2025gaot", "olbc_sqh_linear": "mousavi2026olbc", "olbc_sqh_rubber": "mousavi2026olbc",
    "airfrans": "bonnet2022airfrans", "nasa_crm": "bekemeyer2025aasm,hines2023crm", "drivaernet": "elrefaie2024drivaernetpp",
    "superwing": "yang2025superwing", "emmi_wing_surf": "paischer2025emmi", "hiliftaeroml_surf": "ashton2026hiliftaeroml",
    "shift_crash": "luminary2026shiftcrash", "shift_pump": "luminary2026shiftpump", "drivaerml_surf": "ashton2024drivaerml",
    "emmi_wing_vol": "paischer2025emmi", "hiliftaeroml_vol": "ashton2026hiliftaeroml", "superwing_vol": "yang2025superwing",
    "drivaerml_vol": "ashton2024drivaerml", "abc": "koch2019abc", "thingi10k": "zhou2016thingi10k",
    "gso": "downs2022gso",
}
# licences as read on 27 Oct 2026 (renders/provenance/README.md); the table drops the CC version, which is 4.0 for all
LICENCE = json.loads((REPO / "renders/provenance/licences.json").read_text())


# Published test errors of neural operators trained on our datasets (literature check of 26-27 Oct 2026; each value
# was read from the cited paper's table; quotes, metric definitions and URLs in renders/operator_threshold/
# published_errors.md). Ariadne's error is recomputed in the paper's metric from the per-item sums
# of eval_joint.py --per-item (<dataset>_items.npz):
#   medL1z   RIGNO / GAOT: per sample sum|e| / sum|x - mu| (values z-scored with GAOT's global constants), median over
#            the samples per component, then the mean over the components; at time index t (their t14)
#   medL1dev the same, centred on our dataset mean (no GAOT constants for this dataset)
#   medL2    OLBC: per sample the mean over the fields of the relative L2 error, median over the samples (OLBC also
#            excludes the 0.2 % largest true values per sample; we do not, which can only raise Ariadne's error)
#   meanL2   per sample the relative L2 error of the quantity (vectors: over all components together), mean over the
#            samples; with several scalar fields, the mean over the fields of that
#   meanL2c  the same relative to the deviation from the dataset mean: for absolute static pressure, where the paper
#            scores the pressure coefficient C_p (HiLiftAeroML). Emmi-Wing's pressure (also absolute) is left out:
#            its paper does not say which reference its relative error uses
# 12 Nov 2026 (user): one metric everywhere: the mean over the fields of each field's relative L1 (pooled over
# items and points). True restores the old 3D-grid headline (one sum over the fields), kept for reproduction.
POOL_3D = False
# 12 Nov 2026 (user): the geometry's surface error is the mean distance over EVERY decoded vertex ("acc_all"), not over
# those within 3 point spacings ("acc", the earlier metric, kept for reproduction). The geometry_rd_public rd_table.json
# read here must be written with the same metric (report --acc-all).
GEO_ACC = "acc_all"
OPERATOR = [  # (dataset, quantity, fields, metric, t, model, cite key, published error %)
    ("ieu2d_gauss", "velocity", ("u", "v"), "medL1z", 14, "GAOT", "wen2025gaot", 2.29),
    ("awa2d_layer", "displacement", ("u",), "medL1z", 14, "GAOT", "wen2025gaot", 5.40),
    ("alc2d_sin", "phase field", ("u",), "medL1z", 14, "RIGNO", "mousavi2025rigno", 0.01),
    ("pdebench_cns2d", "all fields", ("density", "pressure", "Vx", "Vy"), "meanL2", None, "DPOT", "hao2024dpot", 1.31),
    ("awa2d_csin", "displacement", ("u",), "medL1z", 14, "GAOT", "wen2025gaot", 4.65),
    ("hea2d_lsin", "temperature", ("u",), "medL1z", 14, "RIGNO", "mousavi2025rigno", 0.04),
    ("gaot_naca2412", "density", ("density",), "medL1dev", None, "GAOT", "wen2025gaot", 6.66),
    ("olbc_sqh_linear", "all fields", ("u_x", "u_y", "s_xx", "s_xy", "s_yy"), "medL2", None, "OLBC", "mousavi2026olbc",
     8.03),
    ("olbc_sqh_rubber", "all fields", ("u_x", "u_y", "s_xx", "s_xy", "s_yy"), "medL2", None, "OLBC", "mousavi2026olbc",
     10.7),
    ("nasa_crm", "$C_p$", ("PressureCoefficient",), "meanL2", None, "Transolver-3", "zhou2026transolver3", 8.71),
    ("nasa_crm", "$C_f$", (["cfx", "cfy", "cfz"],), "meanL2", None, "Transolver-3", "zhou2026transolver3", 5.85),
    ("drivaernet", "pressure", ("pressure",), "meanL2", None, "AB-UPT", "alkin2025abupt", 13.79),
    ("drivaernet", "wall shear", (["wss_x", "wss_y", "wss_z"],), "meanL2", None, "AB-UPT", "alkin2025abupt", 21.49),
    ("emmi_wing_surf", "wall shear", (["wss_x", "wss_y", "wss_z"],), "meanL2", None, "Transformer", "paischer2025emmi",
     4.2),
    ("hiliftaeroml_surf", "pressure", ("pressure",), "meanL2c", None, "GeoTransolver", "ashton2026hiliftaeroml", 4.52),
    ("hiliftaeroml_surf", "wall shear", (["wss_x", "wss_y", "wss_z"],), "meanL2", None, "GeoTransolver",
     "ashton2026hiliftaeroml", 8.66),
    ("drivaerml_surf", "pressure", ("pressure",), "meanL2", None, "Transolver-3", "zhou2026transolver3", 3.71),
    ("drivaerml_surf", "wall shear", (["wss_x", "wss_y", "wss_z"],), "meanL2", None, "Transolver-3", "zhou2026transolver3",
     5.85),
    ("emmi_wing_vol", "velocity", (["velocity_x", "velocity_y", "velocity_z"],), "meanL2", None, "Transformer",
     "paischer2025emmi", 3.4),
    ("hiliftaeroml_vol", "pressure", ("pressure",), "meanL2c", None, "GeoTransolver", "ashton2026hiliftaeroml", 5.00),
    ("hiliftaeroml_vol", "velocity", (["velocity_x", "velocity_y", "velocity_z"],), "meanL2", None, "GeoTransolver",
     "ashton2026hiliftaeroml", 7.17),
    ("drivaerml_vol", "pressure", ("pressure",), "meanL2", None, "Transolver-3", "zhou2026transolver3", 5.72),
    ("drivaerml_vol", "velocity", (["velocity_x", "velocity_y", "velocity_z"],), "meanL2", None, "Transolver-3",
     "zhou2026transolver3", 4.14),
]
# 8 Nov 2026 (review): HiLiftAeroML's benchmark scores the complete native surfaces / volumes, area-weighted on the
# surface, and the pressure coefficient (freestream reference); our items are subsampled and the data hold the absolute
# pressure (meanL2c centres it on the dataset mean). These rows are shown as approximate and left out of every count.
APPROX = {"hiliftaeroml_surf", "hiliftaeroml_vol"}
# 8 Nov 2026 (review): the OLBC plates in OLBC's metric, the 0.2 % largest true values of each sample and component
# excluded (olbc_masked.py -> renders/olbc_masked/summary.json); used for these rows when that file exists.
MASKED_TEX = r"median rel.\ $L^2$$^{\P}$"
METRIC_TEX = {"medL1z": r"median rel.\ $L^1$", "medL1dev": r"median rel.\ $L^1$", "medL2": r"median rel.\ $L^2$",
              "meanL2": r"mean rel.\ $L^2$", "meanL2c": r"mean rel.\ $L^2$$^{\dagger}$"}


def operator_metric(z, fields, metric, t):
    """Ariadne's error (%) in a published metric, from the per-item sums of one dataset (see OPERATOR)."""
    F, item = z["field"], z["item"]
    keep = np.ones(len(F), bool) if t is None else (z["time"] == t)
    items = np.unique(item[keep])
    pos = {k: i for i, k in enumerate(items)}

    def per_item(key, flist):                       # (n_items,) sums over the listed fields, nan where missing
        out = np.full(len(items), np.nan)
        for f in flist:
            sel = keep & (F == f)
            v = np.zeros(len(items))
            v[[pos[i] for i in item[sel]]] = z[key][sel]
            ok = np.zeros(len(items), bool)
            ok[[pos[i] for i in item[sel]]] = True
            out = np.where(ok, np.nan_to_num(out) + v, out)
        return out
    if metric in ("medL1z", "medL1dev"):
        dev = "abs_dev_gaot" if metric == "medL1z" else "abs_dev_manifest"
        return 100 * float(np.mean([np.nanmedian(per_item("abs_err", [f]) / per_item(dev, [f])) for f in fields]))
    rel = []                                        # per quantity: per-item relative L2
    ref = "sq_dev_manifest" if metric == "meanL2c" else "sq_true"
    for q in fields:
        flist = list(q) if isinstance(q, list) else [q]
        rel.append(np.sqrt(per_item("sq_err", flist) / per_item(ref, flist)))
    rel = np.array(rel)
    if metric == "medL2":
        return 100 * float(np.nanmedian(np.nanmean(rel, axis=0)))
    return 100 * float(np.mean([np.nanmean(r) for r in rel]))           # meanL2, meanL2c


def load_module(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def gmean(x):
    x = np.asarray([v for v in x if v is not None and v > 0], np.float64)
    return float(np.exp(np.log(x).mean())) if x.size else float("nan")


def fmt(x, nd=None):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "--"
    if nd is None:
        nd = 3 if x < 1 else (2 if x < 10 else 1)
    return f"{x:.{nd}f}"


def split_items(man, split):
    """Items of a split in a joint_cache manifest (a dict with n_items, or a bare count)."""
    v = (man.get("splits") or {}).get(split, 0)
    return int(v.get("n_items", 0)) if isinstance(v, dict) else int(v or 0)


def num(x):
    return f"{x:,.0f}".replace(",", "{,}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", default="./report")
    ap.add_argument("--evals", default=str(REPO / "renders" / "joint_eval_public"))
    ap.add_argument("--gaot", default=str(REPO / "renders" / "gaot_ae"))
    ap.add_argument("--cnn", default=str(REPO / "renders" / "cnn_matched_public"),
                    help="cnn_matched_eval.py outputs of the CNN baselines (summary.json, test/<dataset>.json)")
    ap.add_argument("--code-opt", default=str(SCRATCH / "code_opt" / "final"))
    # 12 Nov 2026: the reruns whose rows carry acc_all (GEO_ACC; snapshot geometry_accall); the earlier runs are
    # code_opt/geometry_aligned/{shapes,cfd} and levelset_mesh/ft_eval/joint_geo_final (windowed acc only)
    ap.add_argument("--geometry", default=f"{SCRATCH}/code_opt/geometry_aligned_v2/shapes,{SCRATCH}/code_opt/geometry_aligned_v2/cfd")
    ap.add_argument("--geo-bench", default=str(SCRATCH / "levelset_mesh" / "ft_eval" / "joint_geo_final_v2"),
                    help="levelset_mesh_eval.py outputs of Ariadne on the 72 corpus shapes (n_max 16 / 32 / 64)")
    ap.add_argument("--operator-opt", default=str(REPO / "renders" / "operator_threshold_opt"),
                    help="operator_opt_table.py output (summary.json): tab:operator with optimized tokens and n_max 16")
    ap.add_argument("--inr", default=str(REPO / "renders" / "inr_baseline" / "summary.json"),
                    help="inr_baseline.py summary: the INR comparison's macros and tables/inr.tex (skipped if missing)")
    ap.add_argument("--geo-rd", default=str(REPO / "renders" / "geometry_rd_public" / "rd_table.json"),
                    help="geometry_rd_public.py rd_table.json: Table 1's geometry block (Ariadne vs G-PCC / Draco at "
                         "n_max 32, encoder tokens; skipped if missing)")
    ap.add_argument("--olbc-masked", default=str(REPO / "renders" / "olbc_masked" / "summary.json"),
                    help="olbc_masked.py summary: tab:operator's OLBC rows in OLBC's metric (skipped if missing)")
    ap.add_argument("--token-stats", default=str(REPO / "renders" / "token_stats_split" / "summary.json"),
                    help="token_stats_split.py summary: what the amplitude level and the morphology code carry "
                         "(macros Ts*; skipped if missing)")
    ap.add_argument("--e2e", default=str(REPO / "renders" / "end_to_end_compression"),
                    help="end_to_end_compression.py report dir: macros and tables/e2e.tex (skipped if missing)")
    a = ap.parse_args()
    from ariadne.joint.registry import load_registry
    LS = load_module("latent_settings_figure", HERE / "latent_settings_figure.py")
    CO = load_module("code_opt_eval", HERE / "code_opt_eval.py")
    reg = load_registry()
    out = Path(a.report) / "paper"
    (out / "tables").mkdir(parents=True, exist_ok=True)
    ev = Path(a.evals)

    def name(n, held=None):
        held = reg[n]["role"] == "heldout" if held is None and n in reg else bool(held)
        return LS.NAMES.get(n, n) + ("$^{*}$" if held else "")

    def headline(js, typ):
        return js["pooled_relL1"] if (POOL_3D and typ == "grid3d") else js["mean_relL1"]
    cnn_sum = Path(a.cnn) / "summary.json"
    cnn_rows = {r["dataset"]: r for r in json.loads(cnn_sum.read_text())["rows"]} if cnn_sum.exists() else {}
    R = {}
    for typ in TYPES:
        for n in LS.ORDER[typ]:
            js = {k: json.loads((ev / d / f"{n}.json").read_text()) for k, d in
                  (("q", "Ariadne_public_fields_geo"), ("c", "Ariadne_public_fields_geo_cont"),
                   ("fo", "Ariadne_public_fields"))}
            g = {}
            for arm in ("A", "B", "N"):
                f = Path(a.gaot) / arm / f"{n}.json"
                if f.exists():
                    g[arm] = json.loads(f.read_text())["mean_relL1"]
            man = json.loads((SCRATCH / "joint_cache" / n / "manifest.json").read_text())
            R[n] = dict(typ=typ, role=reg[n]["role"], q=headline(js["q"], typ), c=headline(js["c"], typ),
                        fo=headline(js["fo"], typ), bpp=js["q"]["bits_per_point"],
                        tok=js["q"]["tokens_per_field"]["mean"], pts=js["q"]["points_per_item"]["mean"],
                        fields=js["q"]["fields"], n_test=js["q"]["eval_set"]["n_items"],
                        n_train=split_items(man, "train"), gaot=g, cnn=None, cnn_floor=None, sp=None, spb=None, spc=None,
                        cb=js["q"].get("codebook_usage"))
            for k, d in SP_RUNS.items():                 # SP: same items and tokens as Ariadne, or not compared
                f = ev / d / f"{n}.json"
                if f.exists():
                    sj = json.loads(f.read_text())
                    if (sj["eval_set"]["n_items"] != js["q"]["eval_set"]["n_items"]
                            or abs(sj["tokens_per_field"]["mean"] - js["q"]["tokens_per_field"]["mean"]) > 0.5):
                        raise RuntimeError(f"{n}: {d} evaluated other items or another token count than Ariadne")
                    R[n][k] = headline(sj, typ)
            cr = cnn_rows.get(n)
            if cr:                     # the CNN's selected route, with Ariadne's headline (pooled on 3D grids)
                if abs(cr["ariadne_relL1"] - js["q"]["mean_relL1"]) > 1e-6 * max(1.0, js["q"]["mean_relL1"]):
                    raise RuntimeError(f"{n}: the CNN comparison used another evaluation of Ariadne")
                tj = json.loads((Path(a.cnn) / "test" / f"{n}.json").read_text())["routes"][cr["route"]]
                R[n].update(cnn=headline(tj, typ), cnn_floor=cr["interp_relL1"], cnn_ari_mean=cr["ariadne_relL1"])

    # ── Table 1: main results ────────────────────────────────────────────────
    # GAOT-AE is not in Table 1 (user, 28 Oct): it is trained per dataset, Ariadne on all at once -> appendix only
    L = [r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
         r" & & & \multicolumn{3}{c}{relative $L^1$ error (\%)} \\",
         r"\cmidrule(l){4-6}",
         r"dataset & tokens / field & bits / point & Ariadne & CNN & SP \\", r"\midrule"]
    for typ in TYPES:
        L.append(r"\multicolumn{6}{@{}l}{\emph{" + TYPE_TEX[typ] + r"}} \\")
        for n in LS.ORDER[typ]:
            r = R[n]
            best = min(v for v in (r["q"], r["cnn"], r["sp"]) if v is not None)
            bf = lambda v: (f"\\textbf{{{fmt(v)}}}" if v == best else fmt(v))           # noqa: E731
            cn = bf(r["cnn"]) if r["cnn"] is not None else r"\pend"
            sp = bf(r["sp"]) if r["sp"] is not None else r"\pend"
            L.append(f"{name(n)} & {num(r['tok'])} & {r['bpp']:.2f} & {bf(r['q'])} & {cn} & {sp} \\\\")
    cr_ = [r["cnn"] / r["q"] for r in R.values() if r["cnn"] is not None]
    sr_ = [r["sp"] / r["q"] for r in R.values() if r["sp"] is not None]
    gm_ = lambda v: f"{gmean(v):.1f}" if v else r"\pend"                                  # noqa: E731
    wins_ = lambda v: f"{sum(x > 1 for x in v)}/{len(v)}" if v else r"\pend"              # noqa: E731
    L += [r"\midrule",
          r"\multicolumn{3}{@{}l}{error relative to Ariadne (geometric mean)} & 1 & " + gm_(cr_) + " & " + gm_(sr_)
          + r" \\",
          r"\multicolumn{3}{@{}l}{datasets where Ariadne is more accurate} & & " + wins_(cr_) + " & " + wins_(sr_)
          + r" \\"]
    # geometry block (user, 5 Nov): Ariadne's encoder tokens at n_max 32 against the strongest G-PCC mode (octree,
    # + MLS, trisoup; per item) and Draco, each read off its own curve at Ariadne's bits per point (geometry_rd_public)
    if Path(a.geo_rd).exists():
        GR = json.loads(Path(a.geo_rd).read_text())
        if GR.get("acc_metric", "acc") != GEO_ACC:
            raise SystemExit(f"{a.geo_rd}: geometry metric {GR.get('acc_metric', 'acc')}, the paper uses {GEO_ACC}")
        L += [r"\midrule", r" & & & \multicolumn{3}{c}{surface error (point spacings)} \\", r"\cmidrule(l){4-6}",
              r"geometry & & bits / point & Ariadne & G-PCC & Draco \\", r"\midrule"]
        gr_g, gr_d = [], []
        for n in LS.ORDER["geometry"]:
            its = [r for r in GR["per_item"] if r["dataset"] == n and r["n_max"] == 32 and r["kind"] == "encoder"]
            if not its:
                continue
            ari = float(np.mean([r["acc"] for r in its]))
            gp = [min(v for v in (r.get(f"{m}|acc") for m in ("G-PCC octree", "G-PCC + MLS", "G-PCC trisoup"))
                      if v is not None) for r in its]
            dr = [(r["Draco|acc"], r["acc"]) for r in its if r.get("Draco|acc") is not None]
            g_ = float(np.mean(gp))
            d_ = float(np.mean([d for d, _ in dr])) if 2 * len(dr) >= len(its) else None
            gr_g.append(g_ / ari)                 # dataset-level ratios, as the field rows' geometric means
            if d_ is not None:
                gr_d.append(float(np.mean([d for d, _ in dr])) / float(np.mean([x for _, x in dr])))
            best = min(v for v in (ari, g_, d_) if v is not None)
            bf = lambda v: "--" if v is None else (f"\\textbf{{{v:.3f}}}" if v == best else f"{v:.3f}")  # noqa: E731
            dstar = r"$^{\ddagger}$" if d_ is not None and len(dr) < len(its) else ""
            L.append(f"{name(n, n in LS.GEO_HELDOUT)} & & {np.mean([r['bits_per_point'] for r in its]):.2f} & "
                     f"{bf(ari)} & {bf(g_)} & {bf(d_)}{dstar} \\\\")
        L += [r"\midrule",
              r"\multicolumn{3}{@{}l}{error relative to Ariadne (geometric mean)} & 1 & "
              + f"{gmean(gr_g):.1f} & {gmean(gr_d):.1f} \\\\",
              r"\multicolumn{3}{@{}l}{datasets where Ariadne is more accurate} & & "
              + f"{sum(x > 1 for x in gr_g)}/{len(gr_g)} & {sum(x > 1 for x in gr_d)}/{len(gr_d)} \\\\"]
        M_geo_main = dict(GeoMainGpccRatio=f"{gmean(gr_g):.1f}", GeoMainDracoRatio=f"{gmean(gr_d):.1f}")
    else:
        M_geo_main = {}
    L += [r"\bottomrule", r"\end{tabular}"]
    (out / "tables" / "main_results.tex").write_text("\n".join(L) + "\n")

    # ── appendix: codebook usage of the encoder's tokens on the test sets ─────
    L = [r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
         r" & \multicolumn{2}{c}{codes used} & \multicolumn{3}{c}{entropy of the tokens (bits)} \\",
         r"\cmidrule(lr){2-3}\cmidrule(l){4-6}",
         r"dataset & morphology & amplitude & morphology & amplitude & token \\", r"\midrule"]
    for typ in TYPES:
        L.append(r"\multicolumn{6}{@{}l}{\emph{" + TYPE_TEX[typ] + r"}} \\")
        for n in LS.ORDER[typ]:
            cb = R[n]["cb"]
            if cb:
                L.append(f"{name(n)} & {num(cb['morph_codes_used'])} & {num(cb['amp_codes_used'])} & "
                         f"{cb['morph_bits']:.1f} & {cb['amp_bits']:.1f} & {cb['effective_bits']:.1f} \\\\")
    L += [r"\midrule", r"capacity & 8{,}192 & 1{,}024 & 13.0 & 10.0 & 23.0 \\", r"\bottomrule", r"\end{tabular}"]
    (out / "tables" / "codebook.tex").write_text("\n".join(L) + "\n")
    cbs = [R[n]["cb"] for n in R if R[n]["cb"]]

    # ── appendix: the CNN baselines per data type ─────────────────────────────
    cnn_r = {n: R[n]["cnn"] / R[n]["q"] for n in R if R[n]["cnn"] is not None}
    ROUTE = {"p2d": "2D Phaedra", "conv2x": "3D Phaedra, $2^3$", "conv4x": "3D Phaedra, $4^3$"}
    L = [r"\begin{tabular}{@{}llrcc@{}}", r"\toprule",
         r"data type & Phaedra route & datasets & Phaedra / Ariadne & interpolation alone worse \\",   # (12 Nov: Table 1's name)
         r"\midrule"]
    for typ in TYPES:
        sel = [n for n in LS.ORDER[typ] if n in cnn_r]
        if not sel:
            continue
        rts = sorted({cnn_rows[n]["route"] for n in sel})
        route = " / ".join(ROUTE.get(x, x) for x in rts) + (" on tiles" if typ == "mesh2d" else "")
        fl = [n for n in sel if R[n]["cnn_floor"] is not None]
        fa = f"{sum(R[n]['cnn_floor'] > R[n]['q'] for n in fl)} of {len(fl)}" if fl else "--"
        rr = [cnn_r[n] for n in sel]
        L.append(f"{TYPE_TEX[typ]} & {route} & {len(sel)} & {gmean(rr):.2f} ({min(rr):.2f}--{max(rr):.2f}) & {fa} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (out / "tables" / "cnn_types.tex").write_text("\n".join(L) + "\n")

    # ── appendix: SP per data type, quantized and continuous ──────────────────
    SP_PAIRS = (("sp", "q"), ("spb", "c"), ("spc", "c"))      # SP vs Ariadne tokens / continuous latents
    sp_r = {k: {n: R[n][k] / R[n][a_] for n in R if R[n][k] is not None} for k, a_ in SP_PAIRS}
    L = [r"\begin{tabular}{@{}lrccc@{}}", r"\toprule",
         r" & & \multicolumn{3}{c}{SP / Ariadne, geometric mean (range)} \\", r"\cmidrule(l){3-5}",
         r"data type & datasets & tokens & continuous latents & SP trained continuous \\", r"\midrule"]
    cell = lambda v: f"{gmean(v):.2f} ({min(v):.2f}--{max(v):.2f})" if v else r"\pend"      # noqa: E731
    for typ in TYPES:
        sel = [n for n in LS.ORDER[typ] if n in sp_r["sp"]]
        if sel:
            L.append(f"{TYPE_TEX[typ]} & {len(sel)} & "
                     + " & ".join(cell([sp_r[k][n] for n in sel if n in sp_r[k]]) for k, _ in SP_PAIRS) + r" \\")
    if sp_r["sp"]:
        L += [r"\midrule", f"all & {len(sp_r['sp'])} & " + " & ".join(cell(list(sp_r[k].values())) for k, _ in SP_PAIRS)
              + r" \\", r"Ariadne more accurate & & "
              + " & ".join(f"{sum(x > 1 for x in sp_r[k].values())} of {len(sp_r[k])}" for k, _ in SP_PAIRS) + r" \\"]
    L += [r"\bottomrule", r"\end{tabular}"]
    (out / "tables" / "sp_types.tex").write_text("\n".join(L) + "\n")

    # ── the four latent settings ─────────────────────────────────────────────
    rows = {}
    for n, r in R.items():
        f = Path(a.code_opt) / f"{n}.jsonl"
        if not f.exists():
            continue
        J = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
        st = J[-1]["settings"]
        J = [x for x in J if x["settings"] == st]
        s = CO.summarise(J, r["typ"])
        rows[n] = dict(typ=r["typ"], role=r["role"], n=len(J), **{m: s[m]["headline"] for m in CO.MODES})
    geo = CO.geometry_summary([Path(d) for d in a.geometry.split(",") if d], acc_key=GEO_ACC)
    # items planned per dataset (code_opt_eval --max-items; geometry: token_search eval); fewer = still running
    PLAN = {"grid2d": 32, "grid3d": 32, "mesh2d": 32, "surface3d": 16, "volume3d": 16}
    GEO_PLAN = {"abc": 24, "thingi10k": 24, "gso": 24, "superwing": 16, "drivaernet": 8, "nasa_crm": 8}
    chg = lambda x, y: "--" if not x or y is None else f"${100 * (y / x - 1):.0f}$\\%"           # noqa: E731
    run = lambda k, plan: f"{k}" + (r"$^{\ddagger}$" if plan and k < plan else "")              # noqa: E731
    L = [r"\begin{tabular}{@{}lrrrrrrr@{}}", r"\toprule",
         r" & & \multicolumn{2}{c}{quantized} & \multicolumn{2}{c}{continuous} & \multicolumn{2}{c}{optimized vs encoder} \\",
         r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(l){7-8}",
         r"dataset & items & encoder & optimized & encoder & optimized & quantized & continuous \\", r"\midrule"]
    for typ in TYPES:
        L.append(r"\multicolumn{8}{@{}l}{\emph{" + TYPE_TEX[typ] + r"} (relative $L^1$ error, \%)} \\")
        for n in LS.ORDER[typ]:
            if n in rows:
                x = rows[n]
                L.append(f"{name(n)} & {run(x['n'], PLAN.get(typ))} & {fmt(x['quant'])} & {fmt(x['quant_opt'])} & "
                         f"{fmt(x['cont'])} & {fmt(x['cont_opt'])} & {chg(x['quant'], x['quant_opt'])} & "
                         f"{chg(x['cont'], x['cont_opt'])} \\\\")
    L.append(r"\multicolumn{8}{@{}l}{\emph{Geometry} (acc: distance to the true surface, point spacings)} \\")
    for n in LS.ORDER["geometry"]:
        if n in geo:
            s = geo[n]["summary"]
            acc = {m: s[m]["acc"] if m in s else None for m in CO.MODES}
            L.append(f"{name(n, n in LS.GEO_HELDOUT)} & {run(geo[n]['n_items'], GEO_PLAN.get(n))} & "
                     + " & ".join(fmt(acc[m], 4) if acc[m] is not None else "--" for m in CO.MODES)
                     + f" & {chg(acc['quant'], acc['quant_opt'])} & {chg(acc['cont'], acc['cont_opt'])} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (out / "tables" / "latent_datasets.tex").write_text("\n".join(L) + "\n")

    # per type: geometric mean of the error ratios to the encoder's tokens
    def ratios(sel, key):
        return gmean([rows[n][key] / rows[n]["quant"] for n in sel])
    L = [r"\begin{tabular}{@{}lrccc@{}}", r"\toprule",
         r" & datasets & quantized, & continuous, & continuous, \\",
         r"data type & & optimized & encoder & optimized \\", r"\midrule"]
    allf = [n for n in rows]
    for typ in TYPES:
        sel = [n for n in rows if rows[n]["typ"] == typ]
        L.append(f"{TYPE_TEX[typ]} & {len(sel)} & {ratios(sel, 'quant_opt'):.2f} & {ratios(sel, 'cont'):.2f} & "
                 f"{ratios(sel, 'cont_opt'):.2f} \\\\")
    gsel = [n for n in geo if all(m in geo[n]["summary"] for m in CO.MODES)]
    gr = {m: gmean([geo[n]["summary"][m]["acc"] / geo[n]["summary"]["quant"]["acc"] for n in gsel]) for m in CO.MODES}
    L += [r"\midrule", f"all fields & {len(allf)} & {ratios(allf, 'quant_opt'):.2f} & {ratios(allf, 'cont'):.2f} & "
          f"{ratios(allf, 'cont_opt'):.2f} \\\\",
          f"geometry (acc) & {len(gsel)} & {gr['quant_opt']:.2f} & {gr['cont']:.2f} & {gr['cont_opt']:.2f} \\\\",
          r"\bottomrule", r"\end{tabular}"]
    (out / "tables" / "latent_types.tex").write_text("\n".join(L) + "\n")

    # ── geometry: the shape corpora at three leaf sizes, the aerodynamic bodies at n_max 32 ─────────────
    def geo_rows(dirs, label):
        out = []
        for d in dirs:
            for f in sorted(Path(d).glob("*.json")):
                js = json.loads(f.read_text())
                js = js[0] if isinstance(js, list) else js
                out += [dict(dataset=js["dataset"], item=js["item"], n_max=r["n_max"], acc=r[GEO_ACC],
                             missed=r["missed"], bpp=r["bits_per_point"])
                        for r in js.get("rows", []) if r.get("label") == label and not r.get("valley")]
        return out
    G = {}
    for r in geo_rows([a.geo_bench], "joint_geo") + geo_rows([d for d in a.geometry.split(",")[1:] if d], "encoder"):
        G.setdefault((r["dataset"], r["n_max"]), []).append(r)
    gm = {k: dict(n=len(v), bpp=float(np.mean([r["bpp"] for r in v])), missed=100 * float(np.mean([r["missed"] for r in v])),
                  acc=float(np.nanmean([np.nan if r["acc"] is None else r["acc"] for r in v]))) for k, v in G.items()}
    L = [r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
         r"dataset & test items & $n_{\max}$ & bits / point & acc (spacings) & missed (\%) \\", r"\midrule"]
    for head, names, sizes in ((r"Shape corpora", ("abc", "thingi10k", "gso"), (16, 32, 64)),
                               (r"Aerodynamic bodies", ("superwing", "drivaernet", "nasa_crm"), (32,))):
        L.append(r"\multicolumn{6}{@{}l}{\emph{" + head + r"}} \\")
        for n in names:
            for i, k in enumerate(sizes):
                if (n, k) not in gm:
                    continue
                g = gm[(n, k)]
                lab = name(n, n in LS.GEO_HELDOUT) if i == 0 else ""
                items = str(g["n"]) if i == 0 else ""
                L.append(f"{lab} & {items} & {k} & {g['bpp']:.2f} & {g['acc']:.3f} & {g['missed']:.1f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (out / "tables" / "geometry.tex").write_text("\n".join(L) + "\n")
    shp = [gm[(n, 32)] for n in ("abc", "thingi10k", "gso") if (n, 32) in gm]

    # ── appendix: the three GAOT-AE arms against Ariadne's tokens and continuous embedding ──────────────
    L = [r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
         r" & \multicolumn{2}{c}{Ariadne} & \multicolumn{3}{c}{GAOT} \\", r"\cmidrule(lr){2-3}\cmidrule(l){4-6}",
         r"dataset & tokens & continuous & AE, tokens & AE, continuous & own latent grid \\", r"\midrule"]
    for typ in TYPES[2:]:
        rows_t = [n for n in LS.ORDER[typ] if R[n]["gaot"]]
        if rows_t:
            L.append(r"\multicolumn{6}{@{}l}{\emph{" + TYPE_TEX[typ] + r"}} \\")
        for n in rows_t:
            r = R[n]
            L.append(f"{name(n)} & {fmt(r['q'])} & {fmt(r['c'])} & "
                     + " & ".join(fmt(r["gaot"][k]) if k in r["gaot"] else r"\pend" for k in "ABN") + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (out / "tables" / "gaot.tex").write_text("\n".join(L) + "\n")

    # ── reconstruction against the published operator-learning errors (tab:operator) ─────────────────────
    # + optimized tokens and n_max 16 (operator_opt_table.py: the same operator_metric on code_opt_eval --per-item
    # records and on the n_max sweep's n16 records); bold there where the operator is more accurate
    opt_sum = Path(a.operator_opt) / "summary.json"
    opt_js = json.loads(opt_sum.read_text()) if opt_sum.exists() else None
    opt_rows = {(r["ds"], r["qty"]): r for r in opt_js["rows"]} if opt_js else {}
    masked = json.loads(Path(a.olbc_masked).read_text()) if Path(a.olbc_masked).exists() else {}
    L = [r"\begin{tabular}{@{}llllrrrrr@{}}", r"\toprule",
         r" & & & & \multicolumn{2}{c}{error (\%)} & & \multicolumn{2}{c}{Ariadne, error (\%)} \\",
         r"\cmidrule(lr){5-6}\cmidrule(l){8-9}",
         r"dataset & quantity & operator & metric & operator & Ariadne & ratio & optimized tokens & $n_{\max}=16$ \\",
         r"\midrule"]
    OP = []
    last = None
    for ds, qty, fields, metric, t, model, cite, pub in OPERATOR:
        z = np.load(ev / "Ariadne_public_fields_geo" / f"{ds}_items.npz", allow_pickle=True)
        ari = operator_metric(z, fields, metric, t)
        xo = opt_rows.get((ds, qty), {})
        if xo and abs(xo["enc"] - ari) > 1e-9 * ari:
            raise RuntimeError(f"{ds} {qty}: {opt_sum} used another evaluation of Ariadne")
        mk = masked.get(ds)
        mtex = METRIC_TEX[metric]
        if mk is not None:                          # OLBC's exclusion of the largest true values (olbc_masked.py)
            # without the mask the rerun reproduces the official evaluation (linear 2e-5, rubber 0.19 %: its singular
            # stresses amplify bf16 differences); the optimized tokens are those of the same rerun (rubber 2.2 % off the
            # earlier run without the mask: the annealing is not bitwise reproducible on GPU)
            if abs(mk["checks"]["official_enc"] - ari) > 1e-9 * ari or abs(mk["checks"]["enc_unmasked_vs_official"]) > 5e-3:
                raise RuntimeError(f"{ds}: {a.olbc_masked} does not reproduce the official evaluation without the mask")
            ari, mtex = mk["masked"]["enc"], MASKED_TEX
            xo = dict(xo, opt=mk["masked"]["opt"], n16=mk["masked"]["n16"])
        OP.append(dict(ds=ds, qty=qty, pub=pub, ari=ari, held=R[ds]["role"] == "heldout", opt=xo.get("opt"),
                       n16=xo.get("n16"), approx=ds in APPROX))
        typ = R[ds]["typ"]
        if typ != last:
            L.append(r"\multicolumn{9}{@{}l}{\emph{" + TYPE_TEX[typ] + r"}} \\")
            last = typ
        r_ = pub / ari
        eb = lambda v: r"\textbf{" + fmt(v) + "}" if v > pub else fmt(v)                         # noqa: E731
        oc = r"\pend" if not opt_js else "--" if xo.get("opt") is None else (
            eb(xo["opt"]) + (r"$^{\S}$" if isinstance(xo.get("subset"), int) else "")
            + ("" if xo.get("complete", True) else r"$^{\ddagger}$"))
        nc = r"\pend" if not opt_js else "--" if xo.get("n16") is None else eb(xo["n16"])
        L.append(f"{name(ds)}" + (r"$^{\approx}$" if ds in APPROX else "") + f" & {qty} & {model}~\\citep{{{cite}}} & {mtex}"
                 + (f", $t_{{{t}}}$" if t is not None else "") + f" & {fmt(pub)} & {fmt(ari)} & "
                 + (f"{r_:.1f}" if r_ >= 1 else r"\textbf{" + f"{r_:.2f}" + "}") + f" & {oc} & {nc} \\\\")
    OPc = [o for o in OP if not o["approx"]]           # the counted comparisons (APPROX left out)
    op_tr = [o["pub"] / o["ari"] for o in OPc if not o["held"]]
    op_s = {k: [o["pub"] / o[k] for o in OPc if not o["held"] and o.get(k)] for k in ("ari", "opt", "n16")}
    if opt_js:
        L += [r"\midrule",
              r"\multicolumn{5}{@{}l}{training comparisons where Ariadne is more accurate (without $^{\approx}$)} & "
              + " & & ".join(f"{sum(x > 1 for x in op_s[k])}/{len(op_s[k])}" for k in ("ari", "opt")) + " & "
              + f"{sum(x > 1 for x in op_s['n16'])}/{len(op_s['n16'])} \\\\",
              r"\multicolumn{5}{@{}l}{operator / Ariadne, geometric mean over them} & "
              + " & & ".join(f"{gmean(op_s[k]):.1f}" for k in ("ari", "opt")) + f" & {gmean(op_s['n16']):.1f} \\\\"]
    L += [r"\bottomrule", r"\end{tabular}"]
    (out / "tables" / "operator.tex").write_text("\n".join(L) + "\n")
    op_ho = {k: [o["pub"] / o[k] for o in OPc if o["held"] and o.get(k)] for k in ("opt", "n16")}
    tok16 = [c["n16_tokens_per_field"] / c["n32_tokens_per_field"] for c in (opt_js or {}).get("checks", {}).values()
             if "n16_tokens_per_field" in c]

    # ── appendix: datasets and full results ──────────────────────────────────
    L = [r"\begin{tabular}{@{}llrrrrll@{}}", r"\toprule",
         r"dataset & fields & points / item & train items & test items & tokens / field & source & license \\",
         r"\midrule"]
    for typ in TYPES:
        L.append(r"\multicolumn{8}{@{}l}{\emph{" + TYPE_TEX[typ] + r"}} \\")
        for n in LS.ORDER[typ]:
            r = R[n]
            src = (r"\citep{" + SOURCE[n] + "}") if SOURCE.get(n) else r"\todo{source}"
            tr = num(r["n_train"]) if r["role"] == "train" else "--"
            lic = LICENCE[n].replace(" 4.0", "").replace("none stated", "none") if n in LICENCE else r"\todo{licence}"
            L.append(f"{name(n)} & {len(r['fields'])} & {num(r['pts'])} & {tr} & {num(r['n_test'])} & {num(r['tok'])} & "
                     f"{src} & {lic} \\\\")
        if typ == "grid3d":   # 12 Nov 2026: the held-out 128^3 boundary layer, counted with the 3D grids (app:datasets:
            # u, v, w, T; ten test snapshots; 2^3 blocks; GenCFD's public release, CC BY 4.0); not in the registry
            L.append(r"Convective boundary layer$^{*}$ & 4 & " + f"{num(128 ** 3)} & -- & 10 & {num((128 // 2) ** 3)} & "
                     r"\citep{raonic2026gencfd,raonic2026gencfddata} & CC BY \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (out / "tables" / "datasets.tex").write_text("\n".join(L) + "\n")

    L = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
         r" & & \multicolumn{3}{c}{relative $L^1$ error (\%), full test split} \\", r"\cmidrule(l){3-5}",
         r"dataset & bits / point & Ariadne & continuous embedding & fields-only model \\", r"\midrule"]
    for typ in TYPES:
        L.append(r"\multicolumn{5}{@{}l}{\emph{" + TYPE_TEX[typ] + r"}} \\")
        for n in LS.ORDER[typ]:
            r = R[n]
            L.append(f"{name(n)} & {r['bpp']:.2f} & {fmt(r['q'])} & {fmt(r['c'])} & {fmt(r['fo'])} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (out / "tables" / "full_results.tex").write_text("\n".join(L) + "\n")

    # ── number macros ────────────────────────────────────────────────────────
    tr = [n for n in R if R[n]["role"] == "train"]
    ho = [n for n in R if R[n]["role"] == "heldout"]
    geo_cost_tr = gmean([R[n]["q"] / R[n]["fo"] for n in tr])
    geo_cost_ho = gmean([R[n]["q"] / R[n]["fo"] for n in ho])
    qc = gmean([R[n]["c"] / R[n]["q"] for n in R])
    bpp = [R[n]["bpp"] for n in R]
    red_q = [100 * (1 - rows[n]["quant_opt"] / rows[n]["quant"]) for n in rows]
    red_c = [100 * (1 - rows[n]["cont_opt"] / rows[n]["cont"]) for n in rows]
    ga = [R[n]["gaot"]["A"] / R[n]["q"] for n in R if "A" in R[n]["gaot"]]
    gb = [R[n]["gaot"]["B"] / R[n]["q"] for n in R if "B" in R[n]["gaot"]]
    gn = [R[n]["gaot"]["N"] / R[n]["q"] for n in R if "N" in R[n]["gaot"]]
    below1 = sum(R[n]["q"] < 1 for n in R)
    below5 = sum(R[n]["q"] < 5 for n in R)
    M = {
        "NumDatasets": len(R), "NumTrain": len(tr), "NumHeldout": len(ho),
        "GeoCostTrain": f"{100 * (geo_cost_tr - 1):.1f}", "GeoCostHeldout": f"{100 * (geo_cost_ho - 1):.1f}",
        "QuantGain": f"{100 * (1 - qc):.0f}",
        "BitsMin": f"{min(bpp):.2f}", "BitsMax": f"{max(bpp):.2f}", "BitsMedian": f"{np.median(bpp):.2f}",
        "CompressMin": f"{32 / max(bpp):.0f}", "CompressMax": f"{32 / min(bpp):.0f}",
        "BelowOne": below1, "BelowFive": below5,
        "OptTokMedian": f"{np.median(red_q):.0f}", "OptTokMin": f"{min(red_q):.0f}", "OptTokMax": f"{max(red_q):.0f}",
        "OptContMedian": f"{np.median(red_c):.0f}", "OptContMin": f"{min(red_c):.0f}", "OptContMax": f"{max(red_c):.0f}",
        "GaotRatio": f"{gmean(ga):.1f}", "GaotCount": len(ga),
        "GaotWins": sum(x > 1 for x in ga),
        "GaotBRatio": f"{gmean(gb):.1f}", "GaotBCount": len(gb), "GaotBWins": sum(x > 1 for x in gb),
        "GaotNRatio": f"{gmean(gn):.1f}", "GaotNCount": len(gn), "GaotNWins": sum(x > 1 for x in gn),
        "OpCount": len(OPc), "OpBelow": sum(o["ari"] < o["pub"] for o in OPc),
        "OpTrainCount": len(op_tr), "OpTrainBelow": sum(x > 1 for x in op_tr), "OpTrainRatio": f"{gmean(op_tr):.1f}",
        "GeoAccShapesMin": f"{min(g['acc'] for g in shp):.3f}", "GeoAccShapesMax": f"{max(g['acc'] for g in shp):.3f}",
        "GeoMissShapesMin": f"{min(g['missed'] for g in shp):.1f}",
        "GeoMissShapesMax": f"{max(g['missed'] for g in shp):.1f}",
        "GeoBitsShapesMin": f"{min(g['bpp'] for g in shp):.1f}", "GeoBitsShapesMax": f"{max(g['bpp'] for g in shp):.1f}",
        "GeoAccSW": f"{gm[('superwing', 32)]['acc']:.3f}", "GeoAccDN": f"{gm[('drivaernet', 32)]['acc']:.3f}",
        "GeoAccCRM": f"{gm[('nasa_crm', 32)]['acc']:.3f}",
        "CodesUsedMin": num(min(c["morph_codes_used"] for c in cbs)),
        "CodesUsedMax": num(max(c["morph_codes_used"] for c in cbs)),
        "LevelsUsedMin": num(min(c["amp_codes_used"] for c in cbs)),
        "LevelsUsedMax": num(max(c["amp_codes_used"] for c in cbs)),
        "TokenEntropyMin": f"{min(c['effective_bits'] for c in cbs):.1f}",
        "TokenEntropyMax": f"{max(c['effective_bits'] for c in cbs):.1f}",
        "SPRatio": f"{gmean(list(sp_r['sp'].values())):.1f}", "SPCount": len(sp_r["sp"]),
        "SPWins": sum(x > 1 for x in sp_r["sp"].values()),
        "SPRatioTrain": f"{gmean([x for n, x in sp_r['sp'].items() if R[n]['role'] == 'train']):.1f}",
        "SPRatioHeldout": f"{gmean([x for n, x in sp_r['sp'].items() if R[n]['role'] == 'heldout']):.1f}",
        "SPBypassRatio": f"{gmean(list(sp_r['spb'].values())):.1f}", "SPBypassWins": sum(x > 1 for x in sp_r["spb"].values()),
        "SPContRatio": f"{gmean(list(sp_r['spc'].values())):.1f}", "SPContWins": sum(x > 1 for x in sp_r["spc"].values()),
        "CNNRatio": f"{gmean(list(cnn_r.values())):.1f}", "CNNCount": len(cnn_r),
        "CNNWins": sum(x > 1 for x in cnn_r.values()),
        "CNNGridWins": sum(x > 1 for n, x in cnn_r.items() if R[n]['typ'] in ("grid2d", "grid3d")),
        "CNNGridCount": sum(R[n]['typ'] in ("grid2d", "grid3d") for n in cnn_r),
        "CNNRatioGrid": f"{gmean([x for n, x in cnn_r.items() if R[n]['typ'] in ('grid2d', 'grid3d')]):.1f}",  # 9 Nov: Table 1 shows the CNN on grids only
        "CNNRatioGridTwo": f"{gmean([x for n, x in cnn_r.items() if R[n]['typ'] == 'grid2d']):.2f}",
        "CNNRatioGridThree": f"{gmean([x for n, x in cnn_r.items() if R[n]['typ'] == 'grid3d']):.2f}",
        "CNNGridThreeMin": f"{100 * (min(x for n, x in cnn_r.items() if R[n]['typ'] == 'grid3d') - 1):.0f}",
        "CNNGridThreeMax": f"{100 * (max(x for n, x in cnn_r.items() if R[n]['typ'] == 'grid3d') - 1):.0f}",
        "CNNRatioMesh": f"{gmean([x for n, x in cnn_r.items() if R[n]['typ'] == 'mesh2d']):.1f}",
        "CNNRatioSurface": f"{gmean([x for n, x in cnn_r.items() if R[n]['typ'] == 'surface3d']):.1f}",
        "CNNRatioVolume": f"{gmean([x for n, x in cnn_r.items() if R[n]['typ'] == 'volume3d']):.0f}",
        "CNNFloorAbove": sum(R[n]["cnn_floor"] > R[n]["q"] for n in cnn_r if R[n]["cnn_floor"] is not None),
        "CNNFloorCount": sum(R[n]["cnn_floor"] is not None for n in cnn_r),
        "QuantTypeGrid": f"{100 * (1 - gmean([R[n]['c'] / R[n]['q'] for n in R if R[n]['typ'].startswith('grid')])):.0f}",
        "QuantTypePoint": f"{100 * (1 - gmean([R[n]['c'] / R[n]['q'] for n in R if not R[n]['typ'].startswith('grid')])):.0f}",
    }
    if opt_js:                                   # tab:operator with optimized tokens and n_max 16
        for k, tag in (("opt", "Opt"), ("n16", "Nsix")):
            M.update({f"Op{tag}TrainBelow": sum(x > 1 for x in op_s[k]), f"Op{tag}TrainCount": len(op_s[k]),
                      f"Op{tag}TrainRatio": f"{gmean(op_s[k]):.1f}", f"Op{tag}HeldBelow": sum(x > 1 for x in op_ho[k]),
                      f"Op{tag}HeldCount": len(op_ho[k])})
        M.update(OpNsixTokMin=f"{min(tok16):.1f}", OpNsixTokMax=f"{max(tok16):.1f}",   # the encoder's tokens on the
                 OpNsixEncBelow=sum(o["pub"] > o["ari"] for o in OPc if not o["held"] and o.get("n16")))  # same rows
    M.update(M_geo_main)
    if Path(a.token_stats).exists():             # what the two codes carry (token_stats_split.py)
        ts = json.loads(Path(a.token_stats).read_text())
        rg, md = ts["range"], ts["median"]
        # the swaps' mean squared change relative to the variance of the prediction (= 2 x the total-effect index;
        # an independent value gives 2): in %, for the part the prediction should not depend on, else as a factor
        M.update(TsCount=len(ts["rows"]), TsMeanCodeMax=f"{200 * rg['st_m0_code'][1]:.1f}",
                 TsStdAmpMax=f"{200 * rg['st_s0_amp'][1]:.1f}", TsMeanAmpMin=f"{2 * rg['st_m0_amp'][0]:.1f}",
                 TsStdCodeMin=f"{2 * rg['st_s0_code'][0]:.1f}", TsCorrMeanMin=f"{rg['corr_m0_mean'][0]:.2f}",
                 TsCorrStdMin=f"{rg['corr_s0_logstd'][0]:.2f}", TsRMeanAmpMed=f"{md['r2_mean_amp']:.2f}",
                 TsRStdCodeMed=f"{md['r2_logstd_code']:.2f}", TsRMeanCodeMed=f"{md['r2_mean_code']:.2f}",
                 TsRStdAmpMed=f"{md['r2_logstd_amp']:.2f}")
    if Path(a.inr).exists():                     # per-sample neural fields against Ariadne (inr_paper.py)
        IP = load_module("inr_paper", HERE / "inr_paper.py")
        inr_rows = IP.collect(a.inr)
        M.update(IP.macros(inr_rows))
        (out / "tables" / "inr.tex").write_text(IP.table_tex(inr_rows))
    e2e = Path(a.e2e)
    if (e2e / "summary.json").exists():         # whole CFD surface samples as tokens (e2e_paper.py)
        EE = load_module("e2e_paper", HERE / "e2e_paper.py")
        M.update(EE.macros(e2e / "summary.json"))
        (out / "tables" / "e2e.tex").write_text((e2e / "table.tex").read_text())
    txt = ["% generated by scripts/joint/paper_tables.py -- do not edit by hand"]
    txt += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()]
    (out / "numbers.tex").write_text("\n".join(txt) + "\n")
    for k, v in M.items():
        print(f"{k:16s} {v}")
    print("wrote", out)


if __name__ == "__main__":
    main()
