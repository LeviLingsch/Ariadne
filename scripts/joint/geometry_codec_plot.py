#!/usr/bin/env python
"""Figures for scripts/joint/geometry_codec.py (CPU; PyVista off-screen).

  compare  one row per dataset: the true points, then the decoded geometry of route A (implicit squared distance on a
           per-leaf lattice) and route B (coarse sites + closest-point offsets), every decoded point coloured by its
           distance to the true surface (point-to-plane, in multiples of the median point spacing, log scale), with a
           zoomed inset of the region with the largest errors.
  rd       bits per true point against mean surface error, per dataset: the quantisation baseline Q(b), routes A and B
           with Ariadne (filled) and with the exact field (open: the route's floor without the tokenizer).

  python scripts/joint/geometry_codec_plot.py --dir $SCRATCH/ariadne/geometry_codec \
      --runs nasa_crm_22,drivaernet_<i>,superwing_507 --a A32 --b B8 --out renders/geometry_codec
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

VIEW = {"nasa_crm": "xy"}                                   # default: iso
NAME = {"nasa_crm": "NASA CRM", "drivaernet": "DrivAerNet++", "superwing": "SuperWing", "shift_crash": "SHIFT crash",
        "shift_pump": "SHIFT pump"}
INK = "#222222"


def shot(P, vals, cmap, norm, view, px, focus=None, zoom=1.35, size=2.0, rgb=None):
    import pyvista as pv
    pv.OFF_SCREEN = True
    pl = pv.Plotter(off_screen=True, window_size=px, border=False)
    pl.set_background("white")
    cl = pv.PolyData(np.asarray(P, np.float32))
    if rgb is not None:
        pl.add_mesh(cl, color=rgb, point_size=size, lighting=False, show_scalar_bar=False)
    else:
        cl["f"] = np.asarray(vals, np.float32)
        pl.add_mesh(cl, scalars="f", cmap=cmap, clim=(float(norm.vmin), float(norm.vmax)), point_size=size,
                    show_scalar_bar=False, lighting=False, log_scale=True)
    {"xy": pl.view_xy, "xz": pl.view_xz, "yz": pl.view_yz}.get(view, pl.view_isometric)()
    if focus is not None:
        pl.set_focus(focus)
    pl.camera.zoom(zoom)
    img = pl.screenshot(return_img=True)
    pl.close()
    return img


def compare(a):
    """Per dataset: an overview row (truth | A | B) and a zoom row on the region with the largest errors; every decoded
    point coloured by its distance to the true surface, one log colour scale per dataset (1st-99th percentile of both
    routes' errors), errors in multiples of the median spacing of the true points."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.ticker import LogLocator
    runs = a.runs.split(",")
    d = Path(a.dir)
    routes = [x for x in a.routes.split(",") if x]

    def columns(r):
        """(directory, tag, label prefix) per column for run index r; --a / --b may list one tag per run; with --zs-dir
        the zero-shot run's column sits left of the fine-tuned one."""
        cs = []
        for rt in routes:
            spec = a.a if rt == "a" else a.b
            tag = spec.split(",")[r] if "," in spec else spec
            cs += ([(Path(a.zs_dir), tag, "zero-shot "), (d, tag, "fine-tuned ")] if a.zs_dir else [(d, tag, "")])
        return cs

    ncol = len(columns(0))
    RH, TH = 2.75, 0.55                                       # image-row height, title band (inches)
    H = len(runs) * (2 * RH + TH + 0.25) + 0.2
    pw = 4.45                                                 # panel width (inches)
    x0 = [0.15 + c * (pw + 0.12) for c in range(ncol + 1)]
    W = x0[-1] + pw + 1.05
    fig = plt.figure(figsize=(W, H), dpi=130)

    def rows_of(dd, run):
        js_ = json.loads((dd / f"{run}.json").read_text())
        rw = {x["tag"]: x for x in js_["rows"]}
        if (dd / f"{run}_codecs.json").exists():                # B's bits with its coarse sites coded by G-PCC
            rw.update({x["tag"]: x for x in json.loads((dd / f"{run}_codecs.json").read_text())["rows"]})
        return js_, rw

    for r, run in enumerate(runs):
        cols = columns(r)
        ds = run.rsplit("_", 1)[0]
        js, _ = rows_of(d, run)
        P = np.load(d / f"{run}_truth.npz")["P"]
        view = VIEW.get(ds, "iso")
        sbar = js["sbar"]
        zs = [np.load(dd / f"{run}_{tag}.npz") for dd, tag, _ in cols]
        es = [z["d2"] / sbar for z in zs]
        both = np.concatenate(es)
        vmin = max(float(np.percentile(both, 1)), 1e-3)
        vmax = float(np.percentile(both, 99))
        norm = LogNorm(vmin, vmax)
        allX = np.concatenate([z["X"] for z in zs])
        foc = allX[np.argsort(both)[-max(50, len(both) // 2000):]].mean(0)
        top = H - 0.1 - r * (2 * RH + TH + 0.25)
        panels = [("truth", P, None, None, "")] + [(tag, z["X"], e, dd, pre) for (dd, tag, pre), z, e in zip(cols, zs, es)]
        for c, (tag, X, e, dd, pre) in enumerate(panels):
            for z_ in (0, 1):
                kw = dict(focus=None, zoom=1.3, size=1.5) if z_ == 0 else dict(focus=foc, zoom=6.0, size=5.0)
                img = (shot(X, None, None, None, view, (900, 560), rgb="#7f7f7f", **kw) if e is None else
                       shot(X, np.clip(e, vmin, vmax), "magma", norm, view, (900, 560), **kw))
                yb = top - TH - (z_ + 1) * RH
                ax = fig.add_axes([x0[c] / W, yb / H, pw / W, (RH - 0.05) / H])
                ax.imshow(img)
                ax.set_xticks([]); ax.set_yticks([])
                for s_ in ax.spines.values():
                    s_.set_visible(z_ == 1)
                    s_.set_color("#cccccc")
                if z_ == 1:
                    ax.text(0.01, 0.98, "zoom: largest errors", transform=ax.transAxes, fontsize=8, color="#666666",
                            va="top")
            if tag == "truth":
                t = f"{NAME.get(ds, ds)}\ntrue points ({len(P):,})"
            else:
                rows = rows_of(dd, run)[1]
                x = rows.get("Bg" + tag[1:], rows[tag]) if tag.startswith("B") else rows[tag]
                lab = pre + ("A: squared distance on a leaf lattice" if tag.startswith("A") else
                             f"B: {x.get('coarse_bits')}-bit sites" + (" (G-PCC)" if x["tag"].startswith("Bg") else "")
                             + " + offsets" + (f", {x['n_max']}-site leaves" if x.get("n_max", 32) != 32 else ""))
                t = (f"{lab}\n{x['bits_per_point']:.2f} bits/pt, {x.get('decoded_points', x.get('coarse_sites', 0)):,} points; error mean "
                     f"{x['accuracy_D2']['mean']:.2f}, p99 {x['accuracy_D2']['p99']:.2f}")
            fig.text(x0[c] / W, (top - 0.05) / H, t, fontsize=10, color=INK, va="top", ha="left",
                     fontweight="bold" if tag == "truth" else "normal")
        cax = fig.add_axes([(x0[ncol] + pw + 0.15) / W, (top - TH - 2 * RH + 0.3) / H, 0.12 / W, (2 * RH - 0.6) / H])
        cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap="magma"), cax=cax, extend="both")
        cb.locator = LogLocator(numticks=6)
        cb.update_ticks()
        cb.ax.tick_params(labelsize=8)
        cb.set_label("distance to true surface (median spacings)", fontsize=8.5)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    name = a.name or ("geometry_compare_zs_ft.png" if a.zs_dir else "geometry_compare.png")
    fig.savefig(out / name, dpi=130, facecolor="white")
    print("wrote", out / name)


def rd(a):
    """Two rows per dataset column: accuracy (decoded -> true surface, point-to-plane) and completeness (true points ->
    nearest decoded point), each against bits per true point."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = a.runs.split(",")
    d = Path(a.dir)
    fig, axs = plt.subplots(2, len(runs), figsize=(5.4 * len(runs), 9.8 if a.zs_dir else 8.4), dpi=120, squeeze=False)
    for c, run in enumerate(runs):
        ds = run.rsplit("_", 1)[0]
        js = json.loads((d / f"{run}.json").read_text())
        rows = list(js["rows"])
        cp = d / f"{run}_codecs.json"
        if cp.exists():
            rows += json.loads(cp.read_text())["rows"]
        by = {r["tag"]: r for r in rows}
        zrows = []
        if a.zs_dir and (Path(a.zs_dir) / f"{run}.json").exists():
            zrows = json.loads((Path(a.zs_dir) / f"{run}.json").read_text())["rows"]
            zc = Path(a.zs_dir) / f"{run}_codecs.json"
            if zc.exists():
                zrows += [x for x in json.loads(zc.read_text())["rows"] if x["tag"].startswith("B")]
        for k, (metric, ylab) in enumerate((("accuracy_D2", "accuracy: decoded -> true surface (spacings)"),
                                            ("completeness_D1", "completeness: true -> decoded points (spacings)"))):
            ax = axs[k][c]
            def curve(prefix, col, lab, ls="-", marker="o", ann=True):
                r = sorted([x for x in rows if x["tag"].startswith(prefix) and x["tag"][len(prefix):].isdigit()],
                           key=lambda x: x["bits_per_point"])
                if not r:
                    return
                b_ = [x["bits_per_point"] for x in r]
                e_ = [x[metric]["mean"] for x in r]
                ax.plot(b_, e_, ls, marker=marker, color=col, ms=3.5, lw=1.2, label=lab)
                if ann:
                    for bb, ee, x in zip(b_, e_, r):
                        ax.annotate(x["tag"][len(prefix):], (bb, ee), fontsize=6.5, color=col, xytext=(2, 3),
                                    textcoords="offset points")
            curve("Q", "#bbbbbb", "uncompressed octree (bits per coordinate)", ls="--", ann=False)
            curve("D", "#9467bd", "Draco (quantisation bits)")
            curve("G", "#ff7f0e", "G-PCC octree (depth)")
            tri = [x for x in rows if x["tag"].startswith("T")]
            if tri:
                ax.scatter([x["bits_per_point"] for x in tri], [x[metric]["mean"] for x in tri], marker="^", s=26,
                           color="#8c564b", label="G-PCC trisoup", zorder=3)
            def sel(rr, pre, suf):
                return [x for x in rr if re.fullmatch(re.escape(pre) + r"\d+" + re.escape(suf), x["tag"])]
            for pre, suf, col, lab in (("A", "", "#1f77b4", "Ariadne A: squared distance on leaf lattice"),
                                       ("Bg", "", "#2ca02c", "Ariadne B: G-PCC-coded sites + offsets"),
                                       ("Bg", "n64", "#17becf", "Ariadne B, 64-site leaves"),
                                       ("Bng", "", "#d62728", "Ariadne Bn: G-PCC sites + 1 normal offset"),
                                       ("Bng", "n64", "#e377c2", "Ariadne Bn, 64-site leaves")):
                r = sel(rows, pre, suf)
                rz = sel(zrows, pre, suf) if zrows else []
                if rz:                                          # the zero-shot model at the same bits: crosses
                    ax.scatter([x["bits_per_point"] for x in rz], [x[metric]["mean"] for x in rz], marker="x", s=34,
                               color=col, alpha=0.55, label=lab.replace("Ariadne", "zero-shot Ariadne"), zorder=4)
                    lab = lab.replace("Ariadne", "fine-tuned Ariadne")
                    for x in rz:
                        y = next((v for v in r if v["tag"] == x["tag"]), None)
                        if y is not None:
                            ax.annotate("", xy=(y["bits_per_point"], y[metric]["mean"]),
                                        xytext=(x["bits_per_point"], x[metric]["mean"]),
                                        arrowprops=dict(arrowstyle="->", color=col, alpha=0.45, lw=0.8))
                if not r:
                    continue
                ax.scatter([x["bits_per_point"] for x in r], [x[metric]["mean"] for x in r], s=40, color=col,
                           label=lab, zorder=4)
                for x in r:
                    ax.annotate(x["tag"], (x["bits_per_point"], x[metric]["mean"]), fontsize=6.5, color=col,
                                xytext=(3, -9), textcoords="offset points")
                    # the same route with the exact field, at the same bits: the gap is the tokenizer's coding error
                    ex = by.get(re.sub(r"^B(n?)g(\d+).*$", r"B\1\2", x["tag"]) + "x")
                    if ex is not None and metric in ex:
                        ax.scatter([x["bits_per_point"]], [ex[metric]["mean"]], s=40, facecolors="none",
                                   edgecolors=col, zorder=4)
                        ax.plot([x["bits_per_point"]] * 2, [ex[metric]["mean"], x[metric]["mean"]], ":", color=col,
                                lw=0.8)
            ax.set_xscale("log"); ax.set_yscale("log")
            ax.set_xlabel("bits per true point")
            ax.set_ylabel(ylab, fontsize=9)
            if k == 0:
                ax.set_title(f"{NAME.get(ds, ds)} ({js['n_points']:,} points)", fontsize=11)
            ax.grid(alpha=0.3, which="both")
            ax.set_xlim(0.1, 40)
    if a.zs_dir:                                            # more series: one legend below the panels
        hs, ls = axs[0][0].get_legend_handles_labels()
        fig.legend(hs, ls, loc="lower center", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.025))
    else:
        axs[0][0].legend(fontsize=7.5, loc="lower left")
    fig.text(0.5, 0.004, "open circles: the same Ariadne route with the exact field at the same bits (the gap is the "
             "tokenizer's coding error). Errors in multiples of the median spacing of the true points.",
             ha="center", fontsize=8.5, color="#555555")
    fig.tight_layout(rect=(0, 0.13 if a.zs_dir else 0.02, 1, 1))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    name = "geometry_rd_zs_ft.png" if a.zs_dir else "geometry_rd.png"
    fig.savefig(out / name, dpi=120, facecolor="white")
    print("wrote", out / name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--runs", required=True, help="comma list of <dataset>_<item>")
    ap.add_argument("--a", default="A32", help="route-A tag, or one tag per run (comma list)")
    ap.add_argument("--b", default="B8", help="route-B tag, or one tag per run (comma list), e.g. B9n64,B9n64,B12n64")
    ap.add_argument("--routes", default="a,b", help="compare: which routes get columns (a, b or a,b)")
    ap.add_argument("--name", default=None, help="compare: output file name (default geometry_compare[_zs_ft].png)")
    ap.add_argument("--vmin", type=float, default=0.01)
    ap.add_argument("--vmax", type=float, default=3.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--zs-dir", default=None,
                    help="optional: a second results directory (the zero-shot run): compare gets its A / B columns next "
                         "to --dir's (geometry_compare_zs_ft.png), rd its Ariadne points as crosses (geometry_rd_zs_ft.png)")
    ap.add_argument("--what", default="compare,rd")
    a = ap.parse_args()
    if "compare" in a.what:
        compare(a)
    if "rd" in a.what:
        rd(a)


if __name__ == "__main__":
    main()
