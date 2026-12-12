"""Side-by-side render of Ariadne and its ablations on one test item per data type (7 Oct 2026, user request).

Columns: truth, the Phaedra CNN where one applies (native 2D Phaedra on the 128^2 grid, conv Phaedra 2x on shear; on
Cone the 2D CNN through a 128^2 grid, zero-shot), Ariadne v1, v2q (binary, 2^20 codes, stopped at step 184k), and the
four 13-bit codebooks continued from v2q for 112k steps: A FSQ [8,8,8,4,4], B binary 13 bits, C v1's FSQ
[5,4,4,3,3,3,2,2], F learned codebook 8,192 x 8. Per data type one row shows the field, the next |prediction - truth|
on a colour scale shared across the row. Error scale as in ariadne_figures.py: linear up to the largest p99.5, log
(floor max/300) when the methods' p99.5 differ by more than 4x or the error is heavy-tailed (p99.5 > 25 x median).
Titles give that item's relative L1 error for the field shown. Views as in ariadne_figures.py: mid z-slice (shear),
window x [-1.5, 6.5], y [-3, 3] (Cone), top view (CRM), the zoomed slab around the activity-weighted median z (TEAM 7).
Reads the ariadne_figures.py render caches (all rendered with the same test items); the CNN reconstruction comes from
A's cache (CNN_CACHE).
  python scripts/joint/variant_compare.py --out fig.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
from matplotlib.colors import LogNorm, Normalize
from matplotlib.path import Path as MPath

C = Path("/path/to/scratch/ariadne/ariadne_figures")
# Ariadne (the final model) and its ablations, as named in the report; keys are the internal run names
MODELS = [("F", "Ariadne\nlearned, 8,192 codes", C / "Ariadne_v2q_F_vq8192_final"),
          ("v1", "narrow model\n1x width, FSQ 8,640", C / "Ariadne_v1m_final"),
          ("v2q", "binary 20-bit\n2^20 codes, 184k steps", C / "Ariadne_v2q_step184000"),
          ("A", "FSQ [8,8,8,4,4]\n8,192 codes", C / "Ariadne_v2q_A_fsq88844_final"),
          ("C", "FSQ [5,4,4,3,3,3,2,2]\n8,640 codes", C / "Ariadne_v2q_C_fsqv1_final"),
          ("B", "binary 13-bit\n8,192 codes", C / "Ariadne_v2q_B_bin13_final")]
CNN_CACHE = C / "Ariadne_v2q_A_fsq88844_final"
ROWS = [("riemann2d", "rho", "RiemannCurved, density\n2D grid"),
        ("shear3d", "u", "cylindrical shear, u\n3D grid, mid z-slice"),
        ("cone2d", "rho", "Cone, density\n2D adaptive mesh"),
        ("nasa_crm", "PressureCoefficient", "NASA CRM, pressure coeff.\n3D surface, top view"),
        ("team7_cc", "B_real_z", "TEAM 7, B_z (real)\n3D volume, slab")]
CNN_LABEL = {"p2d_grid": "Phaedra 2D CNN\nin-distribution", "conv3d": "Phaedra 3D CNN\nin-distribution",
             "p2d_route": "Phaedra 2D CNN via a\n128x128 grid, zero-shot"}
CONE_W = (-1.5, 6.5, -3.0, 3.0)
ASP = 1.32                                     # slab panel width / height, as in ariadne_figures.py


def load(cache, ds):
    return np.load(cache / f"{ds}_render.npz", allow_pickle=True), json.load(open(cache / f"{ds}.json"))


def slab(pts, truth, ax_=2):
    """ariadne_figures._display_selection for volume3d: slab around the activity-weighted median, zoomed."""
    c = pts[:, ax_]
    act = np.abs(truth - np.median(truth))
    o = np.argsort(c)
    cw = np.cumsum(act[o])
    z0 = float(c[o][np.searchsorted(cw, 0.5 * cw[-1])]) if cw[-1] > 0 else float(np.median(c))
    ext = float(c.max() - c.min())
    th = 0.015 * ext
    m = np.abs(c - z0) <= th
    while m.sum() < min(800, len(c)) and th < 0.5 * ext:
        th *= 1.25
        m = np.abs(c - z0) <= th
    oth = [a for a in range(3) if a != ax_]
    P, a_s = pts[m][:, oth], act[m]
    hot = a_s >= 0.05 * np.percentile(a_s, 99.5) if a_s.size and np.percentile(a_s, 99.5) > 0 else np.ones(len(P), bool)
    lo, hi = np.percentile(P[hot], [0.5, 99.5], axis=0)
    flo, fhi = P.min(0), P.max(0)
    cen = (lo + hi) / 2
    half = np.maximum(0.5 * (hi - lo) * 1.12, 0.15 * (fhi - flo))
    if half[0] < ASP * half[1]:
        half[0] = ASP * half[1]
    else:
        half[1] = half[0] / ASP
    lim = (cen[0] - half[0], cen[0] + half[0], cen[1] - half[1], cen[1] + half[1])
    inview = m & (pts[:, oth[0]] >= lim[0]) & (pts[:, oth[0]] <= lim[1]) & (pts[:, oth[1]] >= lim[2]) & \
        (pts[:, oth[1]] <= lim[3])
    return inview, lim, z0, th


def cone_tri(xy, body):
    x0, x1, y0, y1 = CONE_W
    m = (xy[:, 0] >= x0 - 0.3) & (xy[:, 0] <= x1 + 0.3) & (xy[:, 1] >= y0 - 0.3) & (xy[:, 1] <= y1 + 0.3)
    p = xy[m]
    tri = mtri.Triangulation(p[:, 0], p[:, 1])
    t = tri.triangles
    e = np.max(np.stack([np.linalg.norm(p[t[:, i]] - p[t[:, (i + 1) % 3]], axis=1) for i in range(3)]), axis=0)
    inside = MPath(body).contains_points(p[t].mean(1)) if body is not None else np.zeros(len(t), bool)
    tri.set_mask(inside | (e > 0.25))
    inwin = (xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1)
    return tri, m, inwin


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dpi", type=int, default=110)
    args = ap.parse_args()
    cols = [("truth", "truth"), (MODELS[0][0], MODELS[0][1]), ("cnn", "Phaedra CNN")] + \
        [(k, lab) for k, lab, _ in MODELS[1:]]
    nc, nd = len(cols), len(ROWS)
    hr = []
    for r in range(nd):
        hr += [1, 1] + ([0.42] if r < nd - 1 else [])
    W, H = 2.05 * nc + 1.3, 1.62 * sum(hr) + 1.35
    fig = plt.figure(figsize=(W, H))
    fig.text(0.012, 1 - 0.16 / H, "Ariadne, its ablations and the Phaedra CNNs on one test item per data type",
             ha="left", va="top", fontsize=15, fontweight="bold")
    fig.text(0.012, 1 - 0.47 / H, "Ablations: the narrow model (a quarter of the width, FSQ codebook); the binary 20-bit "
             "model Ariadne was continued from (30 bits/token, stopped at 184k steps); three fixed 13-bit codebooks "
             "continued from it like Ariadne.\nUpper row of each pair: the field; lower row: |prediction - truth| on a "
             "colour scale shared across the row. rel-L1: this item, this field. Bold: lowest rel-L1 in the row.",
             ha="left", va="top", fontsize=9.5, color="#444444", linespacing=1.5)
    gs = fig.add_gridspec(len(hr), nc + 1, height_ratios=hr, width_ratios=[1] * nc + [0.06], hspace=0.06, wspace=0.05,
                          left=0.075, right=0.962, top=1 - 1.3 / H, bottom=0.008)
    summary = {}
    for r, (ds, field, title) in enumerate(ROWS):
        g0 = 3 * r
        cnn_npz, cnn_j = load(CNN_CACHE, ds)
        cnn_ren = cnn_j["render"]
        cnn_lab = CNN_LABEL.get((cnn_j.get("cnn") or {}).get("kind"), "Phaedra CNN")
        truth = np.asarray(cnn_npz[f"truth/{field}"], np.float64)
        preds, rels = {}, {}
        if f"cnn/{field}" in cnn_npz.files:
            preds["cnn"] = np.asarray(cnn_npz[f"cnn/{field}"], np.float64)
            rels["cnn"] = (cnn_ren.get("cnn_relL1") or {}).get(field)
        for k, _, cache in MODELS:
            z, j = load(cache, ds)
            ren = j["render"]
            if ren["item"] != cnn_ren["item"]:
                raise SystemExit(f"{cache.name}/{ds}: render item {ren['item']} != {cnn_ren['item']}")
            if np.abs(np.asarray(z[f"truth/{field}"], np.float64) - truth).max() > 1e-4 * (np.abs(truth).max() + 1e-12):
                raise SystemExit(f"{cache.name}/{ds}: truth differs from the reference cache")
            preds[k] = np.asarray(z[f"ariadne/{field}"], np.float64)
            rels[k] = ren["ariadne_relL1"][field]
        summary[ds] = dict(item=cnn_ren["item"], field=field, relL1={k: round(v, 3) for k, v in rels.items()
                                                                     if v is not None})
        errs = {k: np.abs(v - truth) for k, v in preds.items()}
        # ── view / displayed selection ──
        sel = slice(None)
        if ds == "cone2d":
            xy, body = cnn_npz["coords"], cnn_npz["body"]
            tri, msub, sel = cone_tri(xy, body)
        elif ds == "nasa_crm":
            P3 = cnn_npz["coords"]
            order = np.argsort(P3[:, 2])
        elif ds == "team7_cc":
            P3 = cnn_npz["coords"]
            sel, lim, z0, th = slab(P3, truth)
            summary[ds]["slab"] = dict(z0=round(z0, 4), half=round(th, 4), n=int(sel.sum()))
        tv = truth[sel]
        lo, hi = np.percentile(tv, [0.5, 99.5])
        if lo < 0 < hi and min(-lo, hi) > 0.15 * max(-lo, hi):
            vnorm, cmap = Normalize(-max(-lo, hi), max(-lo, hi)), "RdBu_r"
        else:
            vnorm, cmap = Normalize(lo, hi), "viridis"
        p99 = {k: float(np.percentile(e[sel], 99.5)) for k, e in errs.items()}
        emax = max(p99.values())
        ref = errs["A"][sel]
        elog = (min(p99.values()) > 0 and emax / min(p99.values()) > 4.0) or \
            (np.percentile(ref, 50) > 0 and p99["A"] / np.percentile(ref, 50) > 25.0)
        enorm = LogNorm(emax / 300.0, emax) if elog else Normalize(0.0, emax)
        summary[ds]["error_scale"] = ("log" if elog else "linear") + f", max {emax:.3g}"
        best = min((v, k) for k, v in rels.items() if v is not None)[1]
        for c, (k, lab) in enumerate(cols):
            for half in (0, 1):
                ax = fig.add_subplot(gs[g0 + half, c])
                ax.set_xticks([]); ax.set_yticks([])
                for s in ax.spines.values():
                    s.set_linewidth(0.4); s.set_color("#999999")
                if half == 1 and k == "truth":
                    ax.set_axis_off()
                    ax.text(0.5, 0.5, f"|error|\n{'log' if elog else 'linear'} scale,\nshared across\nthe row",
                            ha="center", va="center", fontsize=9, color="#555555", transform=ax.transAxes)
                    continue
                if k != "truth" and k not in preds:
                    ax.set_facecolor("#f2f2f2")
                    ax.text(0.5, 0.5, "no CNN\nfor this\ndata type", ha="center", va="center", fontsize=9,
                            color="#777777", transform=ax.transAxes)
                    if half == 0:
                        ax.set_title("Phaedra CNN\n", fontsize=8.5)
                    continue
                v = truth if k == "truth" else (preds[k] if half == 0 else errs[k])
                if half == 1 and elog:
                    v = np.maximum(v, enorm.vmin)
                kw = dict(cmap=cmap, norm=vnorm) if half == 0 else dict(cmap="magma", norm=enorm)
                if ds in ("riemann2d", "shear3d"):
                    ax.imshow(v.T, origin="lower", interpolation="nearest", **kw)
                elif ds == "cone2d":
                    ax.tripcolor(tri, v[msub], shading="gouraud", rasterized=True, **kw)
                    ax.add_patch(plt.Polygon(body, closed=True, fc="#d9d9d9", ec="none"))
                    ax.set_xlim(*CONE_W[:2]); ax.set_ylim(*CONE_W[2:]); ax.set_aspect("equal")
                elif ds == "nasa_crm":
                    ax.scatter(P3[order, 0], P3[order, 1], c=v[order], s=0.04, linewidths=0, rasterized=True, **kw)
                    ax.set_aspect("equal"); ax.margins(0.02)
                else:                                  # as ariadne_figures.py: strongest values drawn last
                    vs = v[sel]
                    o = np.argsort(vs if half == 1 else np.abs(vs - 0.5 * (vnorm.vmin + vnorm.vmax)))
                    ax.scatter(P3[sel, 0][o], P3[sel, 1][o], c=vs[o], s=float(np.clip(9e3 / max(len(vs), 1), 1.5, 20)),
                               linewidths=0, rasterized=True, **kw)
                    ax.set_xlim(*lim[:2]); ax.set_ylim(*lim[2:]); ax.set_aspect("equal")
                    ax.set_facecolor("#f7f7f5")
                if half == 0:
                    rel = "\n" if k == "truth" else f"\nrel-L1 {rels[k]:.2f} %"
                    ax.set_title((cnn_lab if k == "cnn" else lab) + rel, fontsize=8.5,
                                 fontweight="bold" if k == best else "normal",
                                 color="#1a5fb4" if k == "F" else "black")
                if c == 0 and half == 0:
                    ax.set_ylabel(title, fontsize=9.5)
        for half in (0, 1):
            cax = fig.add_subplot(gs[g0 + half, nc])
            fig.colorbar(plt.cm.ScalarMappable(norm=vnorm if half == 0 else enorm, cmap=cmap if half == 0 else "magma"),
                         cax=cax)
            cax.tick_params(labelsize=7)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=args.dpi, facecolor="white")
    Path(args.out).with_suffix(".json").write_text(json.dumps(summary, indent=1))
    print("wrote", args.out, json.dumps(summary))


if __name__ == "__main__":
    main()
