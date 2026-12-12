#!/usr/bin/env python
"""One test sample per dataset reconstructed by Ariadne under the four latent settings of code_opt_eval.py
(26 Oct 2026): quantized / continuous x the encoder's latents / latents optimised for the decoder.

Fields (code_opt_eval.py compute --sample-mid --keep -> <samples>/<dataset>_<item>.npz): one PNG per dataset, the
dataset's first field; top row the truth and the four reconstructions on the truth's 1-99 % colour range, bottom row
the four absolute errors on one shared scale (logarithmic when the errors are heavy-tailed or their means differ by
more than 4x) and, bottom left, the item's error averaged over all its fields. 2D grids: the field; 3D grids: the z
slice where the truth varies most; 2D meshes: the points (zoomed to the bulk of the points when a far field dominates
the extent); 3D surfaces: a 3D view; volumes: a slab around the mid plane of the second axis, zoomed to its points.
Geometry (token_search.py eval --keep-dir -> <keep>/<dataset>_<item>.npz, rows from its --out JSONs): the true surface
points and, per setting, the decoded surface samples coloured by their distance to the true surface (point spacings).
Titles carry the relative L1 error of the field shown (fields) or acc / missed surface (geometry).

  python scripts/joint/latent_settings_figure.py --samples <dir> --geometry <keep dir> --geo-json <dir>,<dir> \\
      --out report/figures/latent_settings
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

MODES = ("quant", "quant_opt", "cont", "cont_opt")
ACC_ALL = False          # --acc-all
TITLE = {"quant": "quantized, encoder", "quant_opt": "quantized, optimized", "cont": "continuous, encoder",
         "cont_opt": "continuous, optimized"}
NAMES = {
    "riemann2d": "RiemannCurved", "ieu2d_gauss": "IEU Gauss", "awa2d_layer": "Acoustic, layered",
    "pdebench_cns2d": "PDEBench CNS", "alc2d_sin": "Allen--Cahn",
    "shear3d": "Cylindrical shear", "gencfd_tg3d": "Taylor--Green (GenCFD)", "gencfd_cloudshock3d": "Cloud--shock",
    "well_tgc64": "The Well, gravity cooling", "well_mhd64": "The Well MHD",
    "awa2d_csin": "Acoustic, disk", "hea2d_lsin": "Heat, L-domain", "gaot_naca2412": "NACA 2412 (GAOT)",
    "olbc_sqh_linear": "Elasticity, linear", "olbc_sqh_rubber": "Elasticity, rubber", "airfrans": "AirfRANS",
    "nasa_crm": "NASA CRM", "drivaernet": "DrivAerNet++", "superwing": "SuperWing",
    "emmi_wing_surf": "Emmi-Wing surface", "hiliftaeroml_surf": "HiLiftAeroML surface", "shift_crash": "SHIFT crash",
    "shift_pump": "SHIFT pump", "drivaerml_surf": "DrivAerML surface",
    "emmi_wing_vol": "Emmi-Wing volume", "hiliftaeroml_vol": "HiLiftAeroML volume", "superwing_vol": "SuperWing volume",
    "drivaerml_vol": "DrivAerML volume",
    "abc": "ABC", "thingi10k": "Thingi10K", "gso": "GSO",
}
ZOOM = {"airfrans": ((-0.35, 1.55), (-0.45, 0.45))}       # display windows (x, y) where a far field dominates
HELDOUT = {"alc2d_sin", "well_mhd64", "hea2d_lsin", "drivaerml_surf", "shift_pump", "drivaerml_vol"}
GEO_HELDOUT = {"nasa_crm"}


def tex_free(s):
    return s.replace("--", "-")


def err_norm(errs):
    """Shared error scale: log when heavy-tailed (p99 / median > 30) or the means differ by > 4x, else linear."""
    from matplotlib.colors import LogNorm, Normalize
    e = np.concatenate([np.asarray(x, np.float64).ravel() for x in errs])
    e = e[np.isfinite(e)]
    p50, p99, p995 = np.percentile(e, [50, 99, 99.5])
    means = [float(np.nanmean(x)) for x in errs]
    if (e > 0).any() and p50 > 0 and (p99 / p50 > 30 or max(means) / max(min(means), 1e-30) > 4):
        lo = max(float(np.percentile(e[e > 0], 5)), p995 * 1e-3)
        return LogNorm(vmin=lo, vmax=max(p995, lo * 10), clip=True), True
    return Normalize(0.0, max(float(p99), 1e-30), clip=True), False


def zoom(P, xi, yi):
    """Axis limits: the full extent, or the 1-99 % box when a far field makes the extent > 3x the bulk's."""
    out = []
    for k in (xi, yi):
        lo, hi = np.percentile(P[:, k], [1, 99])
        full = float(np.ptp(P[:, k])) or 1.0
        out.append((float(P[:, k].min()), float(P[:, k].max())) if (hi - lo) * 3 > full else (lo, hi))
    return out


VIEW = {"nasa_crm": (52, -60, 1.45)}     # 3D surface views (elevation, azimuth, zoom); default (22, -60, 1.35)
SURF_POINTS = 150000                    # 3D surfaces: points drawn per panel
SLAB = {"superwing_vol": (2, (0, 1))}   # volumes: slab normal axis and the two axes shown; default (1, (0, 2))
TRI = {"airfrans": (30, 4.0)}          # (neighbour rank, factor) of the local spacing; default (1, 6.0)


def triangulation(xy, rank=1, factor=6.0):
    """Delaunay triangulation of 2D points with the triangles masked whose longest edge exceeds `factor` x the largest
    local spacing of their vertices (the distance to the rank-th nearest neighbour): holes, concave boundaries,
    adaptive meshes. Meshes stretched about 5:1 (AirfRANS's far field) need a high rank, sparse meshes around a thin
    body (GAOT's NACA 2412) the nearest neighbour."""
    from matplotlib.tri import Triangulation
    from scipy.spatial import cKDTree
    tri = Triangulation(xy[:, 0], xy[:, 1])
    loc = cKDTree(xy).query(xy, k=rank + 1, workers=-1)[0][:, rank]
    t = tri.triangles
    e = np.max([np.linalg.norm(xy[t[:, i]] - xy[t[:, (i + 1) % 3]], axis=1) for i in range(3)], axis=0)
    tri.set_mask(e > factor * np.maximum(loc[t].max(1), 1e-12))
    return tri


def field_figure(z, out_png, max_points, rng):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, Normalize
    from matplotlib.gridspec import GridSpec
    typ, name, item = str(z["type"]), str(z["dataset"]), int(z["item"])
    fields = json.loads(str(z["fields"]))
    rel = json.loads(str(z["relL1"]))
    f = fields[0]
    true = np.asarray(z[f"{f}__true"], np.float64)
    pred = {m: np.asarray(z[f"{f}__{m}"], np.float64) for m in MODES}
    err = {m: np.abs(pred[m] - true) for m in MODES}
    gidx = np.asarray(z[f"{f}__gidx"], np.int64)
    three_d = typ == "surface3d"
    shape = tuple(int(s) for s in z["grid_shape"]) if typ in ("grid2d", "grid3d") else None
    P, sel, slc = None, None, None
    if shape is None:
        P = np.asarray(z["points"], np.float64)[gidx]
        if typ == "volume3d":                           # a slab around the mid plane of the slab axis
            ax_n = SLAB.get(name, (1, (0, 2)))[0]
            mid = np.median(P[:, ax_n])
            q5, q95 = np.percentile(P[:, ax_n], [5, 95])      # the body's extent, not the far-field box's
            w = 0.03 * float((q95 - q5) or np.ptp(P[:, ax_n]) or 1.0)
            sel = np.flatnonzero(np.abs(P[:, ax_n] - mid) < w)
            if len(sel) < 2000:
                sel = np.argsort(np.abs(P[:, ax_n] - mid))[:20000]
        else:
            sel = np.arange(len(P))
        cap = SURF_POINTS if three_d else max_points
        if len(sel) > cap and typ != "mesh2d":               # 2D meshes: every point (triangulated)
            sel = np.sort(rng.choice(sel, cap, replace=False))
        if typ in ("mesh2d", "volume3d"):                    # one triangulation of the shown points for all panels
            xi_, yi_ = (0, 1) if typ == "mesh2d" else SLAB.get(name, (1, (0, 2)))[1]
            if name in ZOOM:                                 # only the display window (+5 % margin)
                (wx0, wx1), (wy0, wy1) = ZOOM[name]
                mx, my = 0.05 * (wx1 - wx0), 0.05 * (wy1 - wy0)
                Q = P[sel]
                sel = sel[(Q[:, xi_] > wx0 - mx) & (Q[:, xi_] < wx1 + mx) & (Q[:, yi_] > wy0 - my) & (Q[:, yi_] < wy1 + my)]
            _, uq = np.unique(np.round(P[sel][:, [xi_, yi_]], 9), axis=0, return_index=True)
            sel = sel[np.sort(uq)]
            tri = triangulation(P[sel][:, [xi_, yi_]], *TRI.get(name, (1, 6.0)))
    elif typ == "grid3d":                               # the z slice where the truth varies most
        full = np.full(int(np.prod(shape)), np.nan)
        full[gidx] = true
        slc = int(np.nanargmax(np.nanstd(full.reshape(shape), axis=(0, 1))))

    def shown(v):
        if shape is None:
            return v[sel]
        full = np.full(int(np.prod(shape)), np.nan)
        full[gidx] = v
        img = full.reshape(shape)
        return (img[:, :, slc] if typ == "grid3d" else img)

    lo, hi = np.nanpercentile(shown(true), [1, 99])
    tnorm = Normalize(lo, hi if hi > lo else lo + 1e-12, clip=True)
    enorm, elog = err_norm([shown(err[m]) for m in MODES])
    ms = (0.12 if (sel is not None and len(sel) > 100000) else 0.25 if (sel is not None and len(sel) > 50000)
          else (0.8 if (sel is not None and len(sel) > 10000) else 3.0))
    fig = plt.figure(figsize=(15.0, 6.4 if three_d else 6.0), dpi=150)
    gs = GridSpec(2, 6, figure=fig, width_ratios=[1, 1, 1, 1, 1, 0.05], wspace=0.08, hspace=0.22)

    def panel(r, c, v, norm, cmap, title):
        ax = fig.add_subplot(gs[r, c], projection="3d" if three_d else None)
        if shape is not None:
            im = ax.imshow(shown(v).T, origin="lower", cmap=cmap, norm=norm, interpolation="nearest")
        elif three_d:
            im = ax.scatter(P[sel, 0], P[sel, 1], P[sel, 2], c=v[sel], s=ms, cmap=cmap, norm=norm, linewidths=0)
            el, az, zm = VIEW.get(name, (22, -60, 1.35))
            ax.view_init(elev=el, azim=az)
            ax.set_box_aspect(np.ptp(P[sel], 0) + 1e-9, zoom=zm)
            ax.set_axis_off()
        else:
            xi, yi = (0, 1) if typ == "mesh2d" else SLAB.get(name, (1, (0, 2)))[1]
            vv = v[sel]
            if isinstance(norm, LogNorm):
                vv = np.maximum(vv, norm.vmin)
            im = ax.tripcolor(tri, vv, shading="gouraud", cmap=cmap, norm=norm, rasterized=True)
            if name in ZOOM:
                (x0, x1), (y0, y1) = ZOOM[name]
            elif typ == "volume3d":                      # volumes: the bulk of the slab, around the body, at most 2.5:1
                (x0, x1), (y0, y1) = (tuple(np.percentile(P[sel, k], [5, 95])) for k in (xi, yi))
                wx, wy = x1 - x0, y1 - y0
                if wx > 2.5 * wy:
                    c = 0.5 * (y0 + y1)
                    y0, y1 = c - wx / 5.0, c + wx / 5.0
                elif wy > 2.5 * wx:
                    c = 0.5 * (x0 + x1)
                    x0, x1 = c - wy / 5.0, c + wy / 5.0
            else:
                (x0, x1), (y0, y1) = zoom(P[sel], xi, yi)
            ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)
            ax.set_aspect("equal")
        if not three_d:
            ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(title, fontsize=9)
        return im
    im_t = panel(0, 0, true, tnorm, "viridis", f"truth: {f}")
    for c, m in enumerate(MODES):
        panel(0, c + 1, pred[m], tnorm, "viridis", f"{TITLE[m]}\n{rel[m][f]:.2f}%")
        im_e = panel(1, c + 1, err[m], enorm, "magma", "|error|" + (" (log scale)" if elog else ""))
    fig.colorbar(im_t, cax=fig.add_subplot(gs[0, 5])).ax.tick_params(labelsize=7)
    fig.colorbar(im_e, cax=fig.add_subplot(gs[1, 5])).ax.tick_params(labelsize=7)
    ax = fig.add_subplot(gs[1, 0])
    ax.set_axis_off()
    lines = [f"test item {item}" + (f", z slice {slc}" if slc is not None else ""),
             f"relative L1, mean over {len(fields)} field{'s' if len(fields) > 1 else ''}:"]
    lines += [f"  {TITLE[m]}: {np.mean(list(rel[m].values())):.2f}%" for m in MODES]
    ax.text(0.0, 0.95, "\n".join(lines), va="top", ha="left", fontsize=8.5, family="monospace", transform=ax.transAxes)
    fig.suptitle(f"{tex_free(NAMES.get(name, name))}" + (" (held out)" if name in HELDOUT else "")
                 + f": field {f}", fontsize=11, y=0.995)
    fig.savefig(out_png, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def geo_mode(label):
    lab = label.split(" ", 1)[1] if label.startswith("n") and " " in label else label
    if lab == "encoder":
        return "quant"
    if lab.startswith("search"):
        return "quant_opt"
    if lab.startswith("encoder continuous"):
        return "cont"
    if lab.startswith("continuous"):
        return "cont_opt"
    return None


def geometry_figure(z, rows, out_png, max_points, rng, name, item):
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    P = np.asarray(z["P"], np.float64)
    labels = json.loads(str(z["labels"]))
    X, D = {}, {}
    for k, lab in enumerate(labels):
        m = geo_mode(lab)
        if m:
            X[m], D[m] = np.asarray(z[f"X{k}"], np.float64), np.asarray(z[f"d{k}"], np.float64)
    score = {geo_mode(r["label"]): r for r in rows if r["n_max"] == 32 and not r.get("valley") and geo_mode(r["label"])}
    norm, log_ = err_norm([D[m] for m in MODES])
    sp = np.sort(rng.choice(len(P), min(len(P), max_points), replace=False))
    fig = plt.figure(figsize=(15.0, 4.0), dpi=150)
    gs = GridSpec(1, 6, figure=fig, width_ratios=[1, 1, 1, 1, 1, 0.05], wspace=0.02)
    box = np.ptp(P, 0) + 1e-9

    def ax3(c):
        ax = fig.add_subplot(gs[0, c], projection="3d")
        el, az, _ = VIEW.get(name, (22, -60, 1.35))      # the field figures' view of the same dataset
        ax.view_init(elev=el, azim=az)
        ax.set_box_aspect(box, zoom=1.25)
        ax.set_xlim(P[:, 0].min(), P[:, 0].max()); ax.set_ylim(P[:, 1].min(), P[:, 1].max())
        ax.set_zlim(P[:, 2].min(), P[:, 2].max())
        ax.set_axis_off()
        return ax
    ms = 0.2 if len(sp) > 50000 else (0.6 if len(sp) > 10000 else 2.0)
    ax = ax3(0)
    ax.scatter(P[sp, 0], P[sp, 1], P[sp, 2], c="0.55", s=ms, linewidths=0)
    ax.set_title(f"true surface points\n{len(P):,} points", fontsize=9)
    im = None
    for c, m in enumerate(MODES):
        ax = ax3(c + 1)
        s = np.sort(rng.choice(len(X[m]), min(len(X[m]), max_points), replace=False))
        im = ax.scatter(X[m][s, 0], X[m][s, 1], X[m][s, 2], c=D[m][s], s=ms, cmap="magma", norm=norm, linewidths=0)
        r = score.get(m)
        if r and ACC_ALL:          # opt-in (12 Nov 2026): every decoded vertex; the kept distances reproduce the row's acc
            near = D[m] < 3
            assert abs(D[m][near].mean() - r["acc"]) <= 2e-4 * r["acc"], (name, m, D[m][near].mean(), r["acc"])
            r = dict(r, acc=float(D[m].mean()))
        ax.set_title(f"{TITLE[m]}\nacc {r['acc']:.3f}, missed {100 * r['missed']:.2f}%" if r else TITLE[m], fontsize=9)
    cb = fig.colorbar(im, cax=fig.add_subplot(gs[0, 5]))
    cb.ax.tick_params(labelsize=7)
    cb.set_label("distance to the true surface (point spacings)" + (", log" if log_ else ""), fontsize=7)
    fig.suptitle(f"{tex_free(NAMES.get(name, name))} geometry" + (" (held out)" if name in GEO_HELDOUT else "")
                 + f", test item {item}", fontsize=11, y=1.02)
    fig.savefig(out_png, bbox_inches="tight", facecolor="white")
    plt.close(fig)


ORDER = {
    "grid2d": ["riemann2d", "ieu2d_gauss", "awa2d_layer", "pdebench_cns2d", "alc2d_sin"],
    "grid3d": ["shear3d", "gencfd_tg3d", "gencfd_cloudshock3d", "well_tgc64", "well_mhd64"],
    "mesh2d": ["awa2d_csin", "gaot_naca2412", "olbc_sqh_linear", "olbc_sqh_rubber", "airfrans", "hea2d_lsin"],
    "surface3d": ["nasa_crm", "drivaernet", "superwing", "emmi_wing_surf", "hiliftaeroml_surf", "shift_crash",
                  "shift_pump", "drivaerml_surf"],
    "volume3d": ["emmi_wing_vol", "hiliftaeroml_vol", "superwing_vol", "drivaerml_vol"],
    "geometry": ["abc", "thingi10k", "gso", "superwing", "drivaernet", "nasa_crm"],
}
TYPE_TEX = {"grid2d": ("2D grids", "the field"), "grid3d": ("3D grids", "the $z$-slice where the truth varies most"),
            "mesh2d": ("2D meshes and point clouds", "the points, triangulated for display"),
            "surface3d": ("3D surfaces", "a 3D view of the surface points"),
            "volume3d": ("3D volume point clouds", "a slab of points around the mid plane, triangulated for display"),
            "geometry": ("geometry", "")}
PER_PAGE = {"grid2d": 3, "grid3d": 3, "mesh2d": 3, "surface3d": 3, "volume3d": 3, "geometry": 4}
PAPER_INTRO = r"""\section{Reconstructions in the four latent settings}
\label{app:renders}
\Cref{fig:ls-grid2d,fig:ls-grid3d,fig:ls-mesh2d,fig:ls-surface3d,fig:ls-volume3d,fig:ls-geometry} show one test
item per dataset, decoded by the same frozen decoder from the four latents of \cref{sec:analysis}: the evaluated item
nearest the middle of the test split (for the three shape corpora, the middle one of the 24 benchmark shapes). For
fields, the top row of each panel shows the truth and the four reconstructions of the dataset's first field on the
truth's color scale, and the bottom row the four absolute errors on one shared scale, logarithmic where marked. The
titles give the relative $L^1$ error of the field shown, and the text on the left the item's error averaged over all
its fields. For geometry, the decoded surface samples are colored by their distance to the true surface, in point
spacings; the titles give the mean of that distance (acc) and the share of true points with no decoded sample within
one spacing (missed).
"""
INTRO = r"""\section{Reconstructions under four latent settings}
\label{app:latent-settings}

Ariadne's error has two sources: the encoder, which chooses the latents, and the quantizer, which restricts them to
the codebooks. To separate them we decode each item from four latents, with the decoder frozen in all four:
\begin{itemize}
  \item \textbf{Quantized, encoder:} the tokens the encoder selects. This is the standard evaluation.
  \item \textbf{Quantized, optimized:} still one 23-bit token per patch and field, but chosen to minimize the item's
        decoded error rather than by the encoder. We use soft-to-hard annealing~\citep{agustsson2017softtohard} from
        the encoder's continuous embedding, as in encode-time latent optimization for neural
        compression~\citep{yang2020improving}. Each patch's morphology enters the decoder as a softmax mixture of its
        16 nearest codes. Its sharpness rises from 50 to 5{,}000 over 200 Adam steps, until the mixture is a single
        code. The amplitude is rounded to its level with a straight-through gradient. We keep the best hard tokens
        seen, then run one sweep of coordinate descent over the codes and amplitude levels near each patch's token.
        The number of bits is unchanged, and for fields the result can only improve on the encoder's tokens.
  \item \textbf{Continuous, encoder:} the encoder's embedding before quantization, i.e.\ the normalized morphology
        vector and the unrounded amplitude.
  \item \textbf{Continuous, optimized:} continuous embeddings optimized for the decoder, by 400 Adam steps from the
        encoder's embedding. They stay in the decoder's input domain: the morphology on the code sphere and the
        amplitude within the level range.
\end{itemize}
For fields, both optimizations minimize the reported metric of the item itself: the relative $L^1$ error in physical
units, through each field's inverse transform. For geometry they minimize the error of the coded signed distance near
the surface. The geometry figures report the distance from the decoded surface to the true one.

Both optimizations are expensive. Per item, the continuous one takes about 240 to 920 times as long as encoding and
decoding (more than 3{,}000 times for the HiLiftAeroML volume), and the discrete one 0.5 to 0.7 times as long as the
continuous one (\cref{tab:latent-settings-cost}). They measure how much a better encoder could gain with the same decoder
and codebooks; at this cost they are a diagnostic, not a practical encoder.

\input{tables/latent_settings_cost}

\Cref{fig:ls-grid2d,fig:ls-grid3d,fig:ls-mesh2d,fig:ls-surface3d,fig:ls-volume3d,fig:ls-geometry} show one test
item per dataset: the evaluated item nearest the middle of the test split (for the three shape corpora, the middle
one of the 24 benchmark shapes). For fields, the top row of each
panel shows the truth and the four reconstructions of the dataset's first field on the truth's color scale. The bottom
row shows the four absolute errors on one shared scale, logarithmic where marked. The titles give the relative $L^1$
error of the field shown, and the text on the left gives the item's error averaged over all its fields. For geometry,
the decoded surface samples are colored by their distance to the true surface, in point spacings. The titles give the
mean of that distance (acc) and the share of true points with no decoded sample within one spacing (missed).
"""


def write_latex(index, path, fig_rel="figures/latent_settings", intro=None):
    """The report section: one figure per data type, continued over pages (\\ContinuedFloat), one subfigure per
    dataset in ORDER; held-out datasets are marked. intro (opt-in): replaces INTRO (the paper's figures-only appendix)."""
    def tex_name(n, typ):
        held = (n in GEO_HELDOUT) if typ == "geometry" else (n in HELDOUT)
        return NAMES.get(n, n).replace("_", r"\_") + (r" (held out)" if held else "")
    lines = [INTRO if intro is None else intro]
    for typ in ORDER:
        have = {d["dataset"]: d for d in index.get(typ, [])}
        names = [n for n in ORDER[typ] if n in have]
        if not names:
            continue
        head, view = TYPE_TEX[typ]
        k = PER_PAGE[typ]
        pages = [names[i:i + k] for i in range(0, len(names), k)]
        for pi, page in enumerate(pages):
            lines += [r"\begin{figure}[p]"] + ([r"  \ContinuedFloat"] if pi else []) + [r"  \centering"]
            for n in page:
                d = have[n]
                cap = tex_name(n, typ) + f", test item {d['item']}"
                if typ != "geometry":
                    cap += ", field \\texttt{" + d["field"].replace("_", r"\_") + "}"
                lines += [r"  \begin{subfigure}{\textwidth}", r"    \centering",
                          r"    \includegraphics[width=" + ("0.88" if typ != "geometry" else "0.95")
                          + r"\textwidth,height=" + ("0.27" if typ != "geometry" else "0.19")   # TMLR page (6 Nov)
                          + r"\textheight,keepaspectratio]{" + f"{fig_rel}/{d['png'][:-4]}" + "}",
                          r"    \caption{" + cap + "}", r"    \label{fig:ls-" + typ + "-" + n + "}",
                          r"  \end{subfigure}"]
                if n != page[-1]:
                    lines += [r"  \par\medskip"]
            if pi == 0:
                if typ == "geometry":
                    body = ("Geometry: one test item per dataset, decoded by Ariadne from the four latents of "
                            "\\cref{app:latent-settings}. Left: the true surface points. Then the decoded surface samples "
                            "colored by their distance to the true surface, in point spacings, on one shared scale.")
                else:
                    body = (f"{head}: one test item per dataset, reconstructed by Ariadne from the four latents of "
                            f"\\cref{{app:latent-settings}}, showing {view}.")
                lines += [r"  \caption{" + body + (" Continued on the next page." if len(pages) > 1 else "") + "}",
                          r"  \label{fig:ls-" + typ + "}"]
            else:
                lines += [r"  \caption[]{" + head[0].upper() + head[1:] + " (continued).}"]
            lines += [r"\end{figure}", ""]
    lines += [r"\clearpage"]                      # all of the section's figures before the next section
    Path(path).write_text("\n".join(lines) + "\n")


def main():
    import matplotlib
    matplotlib.use("Agg")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", default="/path/to/scratch/ariadne/code_opt/samples_run/samples")
    ap.add_argument("--geometry", default="/path/to/scratch/ariadne/code_opt/geometry_samples/keep")
    ap.add_argument("--geo-json", default="/path/to/scratch/ariadne/code_opt/geometry_samples/shapes,"
                                          "/path/to/scratch/ariadne/code_opt/geometry_samples/cfd")
    ap.add_argument("--max-points", type=int, default=60000)
    ap.add_argument("--acc-all", action="store_true", help="opt-in (12 Nov 2026, the paper): geometry titles give the "
                    "mean distance over every decoded vertex (from the kept distances), not the 3 s window's")
    ap.add_argument("--only", default="", help="comma list of datasets (default: all found)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--latex", default="", help="also write the report section (from <out>/index.json) to this file")
    ap.add_argument("--latex-paper", default="",
                    help="opt-in: also write the paper's figures-only appendix (PAPER_INTRO, no method text) to this file; "
                         "with --samples '' --geometry '' --geo-json '' it only rewrites LaTeX from <out>/index.json")
    a = ap.parse_args()
    global ACC_ALL
    ACC_ALL = a.acc_all
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    only = set(x for x in a.only.split(",") if x)
    index = {}
    for f in sorted(Path(a.samples).glob("*.npz")) if a.samples else []:
        z = np.load(f)
        name = str(z["dataset"])
        if only and name not in only:
            continue
        p = out / f"{name}.png"
        field_figure(z, p, a.max_points, np.random.default_rng(0))
        index.setdefault(str(z["type"]), []).append(dict(dataset=name, item=int(z["item"]), png=p.name,
                                                         field=json.loads(str(z["fields"]))[0],
                                                         relL1=json.loads(str(z["relL1"]))))
        print("wrote", p, flush=True)
    rows_by = {}
    for d in [Path(x) for x in a.geo_json.split(",") if x]:
        for f in sorted(d.glob("*.json")):
            js = json.loads(f.read_text())
            rows_by[(js["dataset"], int(js["item"]))] = js["rows"]
    for f in sorted(Path(a.geometry).glob("*.npz")) if a.geometry else []:
        name, item = f.stem.rsplit("_", 1)
        if only and name not in only:
            continue
        p = out / f"geometry_{name}.png"
        rows = rows_by.get((name, int(item)), [])
        geometry_figure(np.load(f), rows, p, a.max_points, np.random.default_rng(0), name, int(item))
        sc = {geo_mode(r["label"]): dict(acc=r["acc"], missed=r["missed"]) for r in rows
              if r["n_max"] == 32 and not r.get("valley") and geo_mode(r["label"])}
        index.setdefault("geometry", []).append(dict(dataset=name, item=int(item), png=p.name, scores=sc))
        print("wrote", p, flush=True)
    old = json.loads((out / "index.json").read_text()) if (out / "index.json").exists() else {}
    for typ, lst in index.items():                   # merge with earlier runs (--only)
        keep = [d for d in old.get(typ, []) if d["dataset"] not in {x["dataset"] for x in lst}]
        old[typ] = keep + lst
    (out / "index.json").write_text(json.dumps(old, indent=1))
    if a.latex:
        write_latex(old, a.latex)
        print("wrote", a.latex, flush=True)
    if a.latex_paper:
        write_latex(old, a.latex_paper, intro=PAPER_INTRO)
        print("wrote", a.latex_paper, flush=True)


if __name__ == "__main__":
    main()
