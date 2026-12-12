#!/usr/bin/env python
"""Frequency content of every dataset (renders/inr_baseline; user requests 5 Nov 2026: choose datasets where Ariadne's
local tokens should beat a global INR, then order the datasets from low- to high-frequency content by the slope of the
energy spectrum). Per valid field of a few evenly spaced test items, at the data's own sampling (what both codecs see):
  zeta2  slope of the second-order structure function S2(r) = <|u(x + r) - u(x)|^2> in log-log space over r = 2, 4, 8
         sample spacings (grids: shifts along each axis; point sets: the pairs within those distances (bins of a factor
         sqrt 2) of 2,000 random points, the spacing = the median nearest-neighbour distance). For an energy spectrum
         E(k) ~ k^-beta (1 < beta < 3), S2 ~ r^(beta - 1): beta_eff = zeta2 + 1 orders every data type on one scale.
         A field smooth at these scales gives zeta2 = 2 (beta_eff 3, the cap), a jump 1 (beta 2), Kolmogorov
         turbulence 2/3 (beta 5/3). Point sets weight the pairs by points (dense regions count more).
  beta   (grids) minus the log-log slope of the shell-summed energy spectrum E(k) over k = k_N / 8 ... k_N / 2 (Hann
         window on every axis, which removes the jump of the FFT's periodic extension). Steep (large) = smooth; it is
         not capped, so it also orders the smooth grids.
  rough, conc, hf  the earlier screen: mean jump to the nearest sample / mean absolute deviation; the share of those
         jumps in the top 1 % of points; (grids) the spectral energy share above k_N / 4.
Mean over the valid fields per item, median over the items. -> <out>/sharpness.json, sharpness.md (sorted by beta_eff,
with each codec's error where the INR study has it) and sharpness_order.png / sharpness_vs_ratio.png.

  JOINT_REGISTRY=$ZS/registry_dynemb_zeroshot.yaml python scripts/joint/inr_sharpness.py --zs-root $ZS/joint_cache \
      --mhd256 $RAW/MHD_256_test_Ma_2_Ms_2_t090.h5 --out renders/inr_baseline
  python scripts/joint/inr_sharpness.py --plot-only --out renders/inr_baseline      # re-join newer INR results
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FOUR = Path("/path/to/scratch/ariadne/code_opt/final/table.json")
MHD256_RUNS = Path("/path/to/scratch/ariadne/inr_baseline/runs/mhd256")
MHD256_ARIADNE = HERE.parents[1] / "renders/mhd_large/summary.json"
SHIFTS = (2, 4, 8)


def load(name, path):
    import importlib.util
    import sys
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def loglog_slope(r, s):
    r, s = np.asarray(r, np.float64), np.asarray(s, np.float64)
    ok = (r > 0) & (s > 0) & np.isfinite(s)
    return float(np.polyfit(np.log(r[ok]), np.log(s[ok]), 1)[0]) if ok.sum() >= 2 else float("nan")


def rough_conc(v, mad):
    if not mad > 0:
        return float("nan"), float("nan")
    s = np.sort(v)[::-1]
    top = max(1, int(round(0.01 * len(s))))
    return float(v.mean() / mad), float(s[:top].sum() / max(s.sum(), 1e-300))


def grid_metrics(u):
    """u: one field on its grid -> dict(zeta2, beta, rough, conc, hf)."""
    u = np.asarray(u, np.float64)
    if not u.std() > 0:
        return None
    v = np.zeros(u.shape)
    for ax in range(u.ndim):
        pad = [(0, 0)] * u.ndim
        pad[ax] = (0, 1)
        v += np.pad(np.abs(np.diff(u, axis=ax)), pad)
    v /= u.ndim
    rough, conc = rough_conc(v.ravel(), np.abs(u - u.mean()).mean())
    s2 = [np.mean([np.mean((np.take(u, range(r, u.shape[ax]), ax) - np.take(u, range(0, u.shape[ax] - r), ax)) ** 2)
                   for ax in range(u.ndim)]) for r in SHIFTS]
    F0 = np.abs(np.fft.fftn(u - u.mean())) ** 2
    kf = np.sqrt(sum(g ** 2 for g in np.meshgrid(*[np.fft.fftfreq(n) for n in u.shape], indexing="ij")))
    hf = float(F0[kf > 0.125].sum() / F0[kf > 0].sum())
    w = np.ones(u.shape)
    for ax, n in enumerate(u.shape):
        sh = [1] * u.ndim
        sh[ax] = n
        w = w * np.hanning(n).reshape(sh)
    P = np.abs(np.fft.fftn((u - u.mean()) * w)) ** 2
    kb = np.rint(np.sqrt(sum(g ** 2 for g in np.meshgrid(*[np.fft.fftfreq(n) * n for n in u.shape],
                                                          indexing="ij")))).astype(np.int64)
    E = np.bincount(kb.ravel(), P.ravel())
    kN = min(u.shape) // 2
    k = np.arange(max(2, kN // 8), kN // 2 + 1)
    return dict(zeta2=loglog_slope(SHIFTS, s2), beta=-loglog_slope(k, E[k]), rough=rough, conc=conc, hf=hf)


def point_metrics(pts, x, ok, rng, nq=2000, cap=3000):
    """pts (N, d), x (N, F) -> dict per valid field (zeta2, rough, conc) from point pairs (module docstring). The
    separations are in each query point's LOCAL spacing h_q (mean distance to its 4 nearest neighbours): adaptive point
    sets (refined near walls) are then measured at their own resolution, as Ariadne's leaves (a fixed number of points)
    and SIREN's quantile warp see them; a global spacing mixes dense sharp regions (small r) with coarse smooth ones
    (large r) and can even give a negative slope. On a uniform grid or mesh both are the same."""
    from scipy.spatial import cKDTree
    tree = cKDTree(pts)
    dk, ik = tree.query(pts, k=5)
    inn = ik[:, 1]
    hloc = dk[:, 1:5].mean(1)
    q = rng.choice(len(pts), min(nq, len(pts)), replace=False)
    q = q[hloc[q] > 0]
    r_c = np.array(SHIFTS, np.float64)
    lo, hi = r_c / np.sqrt(2), r_c * np.sqrt(2)
    S = np.zeros((len(SHIFTS), x.shape[1]))
    D = np.zeros(len(SHIFTS))
    C = np.zeros(len(SHIFTS))
    for qi, js in zip(q, tree.query_ball_point(pts[q], r=hi[-1] * hloc[q])):
        js = np.asarray(js, np.int64)
        if len(js) > cap:
            js = rng.choice(js, cap, replace=False)
        d = np.linalg.norm(pts[js] - pts[qi], axis=1) / hloc[qi]          # in local spacings
        du = (x[js] - x[qi]) ** 2
        for b in range(len(SHIFTS)):
            m = (d >= lo[b]) & (d < hi[b])
            if m.any():
                S[b] += du[m].sum(0)
                D[b] += d[m].sum()
                C[b] += m.sum()
    h = float(np.median(hloc))
    out = []
    for f in range(x.shape[1]):
        u = x[:, f]
        if not ok[f] or not u.std() > 0:
            continue
        rough, conc = rough_conc(np.abs(u - u[inn]), np.abs(u - u.mean()).mean())
        s2 = np.where(C > 0, S[:, f] / np.maximum(C, 1), np.nan)
        out.append(dict(zeta2=loglog_slope(np.where(C > 0, D / np.maximum(C, 1), np.nan), s2), rough=rough, conc=conc,
                        beta=float("nan"), hf=float("nan")))
    return out, dict(spacing=h, pairs=C.tolist())


def summarize(per_item):
    keys = ("zeta2", "beta", "rough", "conc", "hf")
    P = np.array([[np.nanmean([m[k] for m in ms]) if ms else np.nan for k in keys] for ms in per_item], np.float64)
    med = {k: (float(np.nanmedian(P[:, j])) if np.isfinite(P[:, j]).any() else None) for j, k in enumerate(keys)}
    med["beta_eff"] = None if med["zeta2"] is None else med["zeta2"] + 1
    return med


def compute(a):
    from ariadne.joint.registry import load_registry
    IB = load("inr_baseline", HERE / "inr_baseline.py")
    reg = load_registry()
    rng = np.random.default_rng(0)
    res = {}
    names = reg.names(a.datasets)
    for name in names:
        if name.startswith("zs_") and not a.zs_root:
            continue
        if name.startswith("zs_ctl") or name.startswith("zs_pdebench"):     # controls / variants not in the study
            continue
        t0 = time.time()
        ds, codec, typ = IB.open_dataset(name, a.zs_root if name.startswith("zs_") else a.joint_root)
        items = IB.select(ds.n_items("test"), a.items)
        per_item, extra = [], {}
        for i in items:
            it = IB.load_item(ds, codec, "test", i)
            x, ok = it["x"], it["valid"]
            if ds.kind == "grid":
                G = [int(g) for g in ds.grid_shape]
                ms = [grid_metrics(x[:, f].reshape(G)) for f in range(x.shape[1]) if ok[f]]
                per_item.append([m for m in ms if m])
            else:
                ms, extra = point_metrics(it["pts"], x, ok, rng)
                per_item.append(ms)
        res[name] = dict(type=typ, role=reg[name].get("role"), items=items, points=int(len(it["x"])),
                         **summarize(per_item), **({"pairs": extra} if extra else {}))
        r = res[name]
        IB.log(f"[sharp] {name:22s} {typ:10s} zeta2 {r['zeta2']:.3f} beta {r['beta'] if r['beta'] is not None else float('nan'):.2f} "
               f"hf {r['hf'] if r['hf'] is not None else float('nan'):.4f} ({time.time() - t0:.0f} s)")
    if a.mhd256:
        ML = load("mhd_large", HERE / "mhd_large.py")
        x, _ = ML.read_snapshot(a.mhd256)
        ms = [grid_metrics(x[f]) for f in ML.FIELDS]
        res["well_mhd256"] = dict(type="grid3d", role="heldout", items=[0], points=int(x[ML.FIELDS[0]].size),
                                  **summarize([[m for m in ms if m]]))
        IB.log(f"[sharp] well_mhd256 zeta2 {res['well_mhd256']['zeta2']:.3f} beta {res['well_mhd256']['beta']:.2f}")
    return res


def join_errors(res, summary_path):
    """Each dataset's errors from the INR study (main rate, complete runs only): Ariadne pre-trained / fine-tuned and
    SIREN's best variant at its best budget; the 256^3 snapshot from mhd_large + inr_mhd256."""
    four = json.loads(FOUR.read_text()) if FOUR.exists() else {}
    S = json.loads(Path(summary_path).read_text()) if Path(summary_path).exists() else {"datasets": {}}
    for name, r in res.items():
        q = four.get(name, {}).get("summary", {})
        r["ariadne_tokens_4set"] = (q.get("quant") or {}).get("headline")
        D = S["datasets"].get(name)
        r.update(ariadne_pre=None, ariadne_ft=None, siren=None)
        if D:
            mr, N = D["main_rate"], len(D.get("items") or [])
            full = lambda p: p["mean_relL1"] if p and p.get("n_items", 0) >= N else None
            r["ariadne_pre"] = full(D["ariadne"].get("pre", {}).get(mr))
            r["ariadne_ft"] = full(D["ariadne"].get("ft", {}).get(mr))
            best = None
            for key, rates in D["siren"].items():
                if key.startswith(S["siren_tag"] + "/"):
                    for v in rates.get(mr, {}).values():
                        e = full(v)
                        if e is not None and (best is None or e < best):
                            best = e
            r["siren"] = best
    if "well_mhd256" in res and MHD256_ARIADNE.exists():
        rows = [json.loads(l) for f in sorted(MHD256_RUNS.glob("b2*.jsonl")) for l in open(f)]
        rows = [x for x in rows if x["rate"] == "b2"]
        res["well_mhd256"].update(ariadne_pre=json.loads(MHD256_ARIADNE.read_text())["levels"]["2"]["mean_relL1"],
                                  ariadne_ft=None,
                                  siren=min(x["err"]["fp16f"]["mean_relL1"] for x in rows) if rows else None)
    for r in res.values():
        ref = r["ariadne_ft"] if r["ariadne_ft"] is not None else r["ariadne_pre"]
        r["siren_over_ariadne"] = (r["siren"] / ref) if (r["siren"] and ref) else None
        r["ratio_ref"] = "fine-tuned" if r["ariadne_ft"] is not None else "pre-trained"
    return res


LABEL = {"zs_ce_rm": "CE-RM", "zs_ce_rpui": "CE-RPUI", "zs_gce_rt": "GCE-RT", "zs_ce_kh": "CE-KH", "zs_ce_rp": "CE-RP",
         "zs_ce_gauss": "CE-Gauss", "zs_ns_sines": "NS-Sines", "zs_ns_pwc": "NS-PwC", "zs_ns_svs": "NS-SVS",
         "zs_ns_bb": "NS-BB", "zs_fns_kf": "FNS-KF", "zs_wave_gauss": "Wave-Gauss", "well_mhd256": "well_mhd256 (256³)"}
COLORS = {"grid2d": "#2a78d6", "grid3d": "#e34948", "mesh2d": "#1baf7a", "surface3d": "#eb6834", "volume3d": "#6250d6"}


def write_report(res, out):
    def fmt(v, spec):
        return "" if v is None or v != v else format(v, spec)

    order = sorted(res, key=lambda n: (res[n]["beta_eff"] if res[n]["beta_eff"] is not None else 9,
                                       res[n]["beta"] if res[n]["beta"] is not None else 99))
    L = ["# Frequency content per dataset (spectral slope)", "",
         "Sorted from the most high-frequency content (flat spectrum) to the least (scripts/joint/inr_sharpness.py). "
         "beta_eff = 1 + the log-log slope of the second-order structure function over 2-8 sample spacings: the slope of "
         "an equivalent energy spectrum E(k) ~ k^-beta_eff, defined on every data type and capped at 3 (smooth at these "
         "scales). beta = the energy spectrum's own slope over k_N/8 ... k_N/2 (grids, Hann window; uncapped). "
         "Reference slopes: a jump 2, Kolmogorov 5/3, 2D enstrophy cascade 3. Errors: rel. L1 (%) at Ariadne's main "
         "rate on the INR study's items; ratio = SIREN / Ariadne (fine-tuned where available, else pre-trained; > 1: "
         "Ariadne better).", "",
         "| dataset | type | beta_eff | beta (grids) | hf share | top-1 % share | Ariadne pre-trained | Ariadne fine-tuned "
         "| SIREN | SIREN / Ariadne |", "|---|---|---|---|---|---|---|---|---|---|"]
    for n in order:
        r = res[n]
        L.append(f"| {LABEL.get(n, n)} | {r['type']} | {fmt(r['beta_eff'], '.2f')} | {fmt(r['beta'], '.2f')} | "
                 f"{fmt(r['hf'], '.4f')} | {fmt(r['conc'], '.3f')} | {fmt(r['ariadne_pre'], '.3g')} | "
                 f"{fmt(r['ariadne_ft'], '.3g')} | {fmt(r['siren'], '.3g')} | {fmt(r['siren_over_ariadne'], '.2f')} |")
    (out / "sharpness.md").write_text("\n".join(L) + "\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(7.0, 0.16 * len(order) + 0.9))
    for y, n in enumerate(order[::-1]):
        r = res[n]
        if r["beta_eff"] is None:
            continue
        ax.barh(y, r["beta_eff"], color=COLORS.get(r["type"], "#898781"), height=0.7)
        q = r["siren_over_ariadne"]
        if q is not None:
            ax.text(r["beta_eff"] + 0.03, y, ("Ariadne " if q > 1 else "SIREN ") + f"{max(q, 1 / q):.2f}×",
                    va="center", fontsize=5.6, color="#0b0b0b" if q > 1 else "#898781")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([LABEL.get(n, n) for n in order[::-1]], fontsize=5.8)
    ax.set_xlabel("effective spectral slope β = 1 + ζ₂ (structure function, 2–8 spacings; 3 = smooth)")
    ax.set_xlim(0.4, 3.6)
    for xv, lab in ((5 / 3, "Kolmogorov"), (2.0, "jump"), (3.0, "smooth")):
        ax.axvline(xv, color="#c3c2b7", lw=0.6, ls=":")
        ax.text(xv, len(order) - 0.3, lab, fontsize=5.4, color="#52514e", ha="center")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label=t) for t, c in COLORS.items()], fontsize=5.6, frameon=False,
              loc="lower right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"sharpness_order.{ext}", dpi=250)
    plt.close(fig)
    pts = [(n, r) for n, r in res.items() if r["siren_over_ariadne"] is not None and r["beta_eff"] is not None]
    if pts:
        fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9))
        for ax, key, xl in ((axs[0], "beta_eff", "effective spectral slope β = 1 + ζ₂ (all data types)"),
                            (axs[1], "beta", "energy-spectrum slope β (grids)")):
            for n, r in pts:
                if r.get(key) is None:
                    continue
                ax.scatter(r[key], r["siren_over_ariadne"], s=16, color=COLORS.get(r["type"], "#898781"),
                           marker="o" if r["ratio_ref"] == "fine-tuned" else "s", zorder=3)
                ax.annotate(LABEL.get(n, n), (r[key], r["siren_over_ariadne"]), xytext=(3, 2),
                            textcoords="offset points", fontsize=4.8)
            ax.axhline(1, color="#898781", lw=0.7, ls="--")
            ax.set_yscale("log")
            ax.set_xlabel(xl)
            ax.set_ylabel("SIREN error / Ariadne error (> 1: Ariadne better)")
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(out / f"sharpness_vs_ratio.{ext}", dpi=250)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", default="all")
    ap.add_argument("--items", type=int, default=4)
    ap.add_argument("--joint-root", default=None)
    ap.add_argument("--zs-root", default=None, help="caches of the unseen 2D sets (JOINT_REGISTRY = their registry copy)")
    ap.add_argument("--mhd256", default=None, help="the 256^3 MHD_256 test snapshot (.h5)")
    ap.add_argument("--summary", default=str(HERE.parents[1] / "renders/inr_baseline/summary.json"))
    ap.add_argument("--plot-only", action="store_true", help="reuse <out>/sharpness.json, re-join the errors")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    old = json.loads((out / "sharpness.json").read_text()) if (out / "sharpness.json").exists() else {}
    res = old if a.plot_only else {**old, **compute(a)}       # a partial run updates its datasets only
    res = join_errors(res, a.summary)
    (out / "sharpness.json").write_text(json.dumps(res, indent=1))
    write_report(res, out)
    print(f"[sharp] -> {out / 'sharpness.md'}", flush=True)


if __name__ == "__main__":
    main()
