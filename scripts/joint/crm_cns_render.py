#!/usr/bin/env python
"""NASA CRM and PDEBench CNS (the two datasets where the geometry stream costs the fields most on validation, +10% /
+9.6%) reconstructed by the two final 300k checkpoints, fields-only (Ariadne_public_fields) and fields + geometry
(Ariadne_public_fields_geo), on the same test item (26 Oct 2026).

Inputs: sample_recon_figure.py compute outputs of both checkpoints (--datasets nasa_crm,pdebench_cns2d; the middle
test item, quantized tokens). One figure per dataset (CRM: one per side): rows = the fields, columns = truth /
fields-only / fields + geometry / |error| of each. Colour range: the truth's 1-99 %; errors on one scale per row (the
99th percentile of both models' errors). CRM: orthographic view from above (+z) or below (-z), points drawn in depth
order so the visible skin is on top. Titles carry each field's relative L1 (physical units, whole item).

  python scripts/joint/crm_cns_render.py --fields-only <dir> --geometry <dir> --fig renders/crm_cns
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

LABEL = {"fo": "fields-only", "geo": "fields + geometry"}


def load(d, name):
    z = np.load(Path(d) / f"{name}.npz")
    fields = json.loads(str(z["fields"]))
    rel = json.loads(str(z["relL1"]))["quant"]
    out = dict(z=z, fields=fields, rel=rel, item=int(z["item"]), gidx={})
    for f in fields:
        out[f] = dict(true=np.asarray(z[f"{f}__true"], np.float64), pred=np.asarray(z[f"{f}__quant"], np.float64))
        out["gidx"][f] = np.asarray(z[f"{f}__gidx"], np.int64)
    return out


def figure(name, runs, draw, title, path, panel=(3.0, 2.7), elog=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, Normalize
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    fo, geo = runs["fo"], runs["geo"]
    if fo["item"] != geo["item"]:
        raise SystemExit(f"{name}: different test items ({fo['item']} vs {geo['item']})")
    fields = fo["fields"]
    nr, nc = len(fields), 5
    fig, axs = plt.subplots(nr, nc, figsize=(panel[0] * nc, panel[1] * nr + 1.0), dpi=140, squeeze=False)
    for r, f in enumerate(fields):
        t = fo[f]["true"]
        if not np.allclose(t, geo[f]["true"]):
            raise SystemExit(f"{name} {f}: truths differ between the runs")
        lo, hi = np.percentile(t, [1, 99])
        e = {k: np.abs(runs[k][f]["pred"] - t) for k in ("fo", "geo")}
        ea = np.concatenate([e["fo"], e["geo"]])
        if elog:                                       # errors concentrated in few places: a log scale shows the rest
            enorm = LogNorm(vmin=max(float(np.percentile(ea, 5)), 1e-4 * float(np.percentile(ea, 99.5))) or 1e-30,
                            vmax=float(np.percentile(ea, 99.5)) or 1e-12, clip=True)
        else:
            enorm = Normalize(0.0, float(np.percentile(ea, 99)) or 1e-12, clip=True)
        tnorm = Normalize(lo, hi, clip=True)
        panels = [(t, "viridis", tnorm, f"{f}: truth"),
                  (fo[f]["pred"], "viridis", tnorm, f"{LABEL['fo']}: {fo['rel'][f]:.2f}%"),
                  (geo[f]["pred"], "viridis", tnorm, f"{LABEL['geo']}: {geo['rel'][f]:.2f}%"),
                  (e["fo"], "magma", enorm, f"|error|, {LABEL['fo']}" + (" (log scale)" if elog else "")),
                  (e["geo"], "magma", enorm, f"|error|, {LABEL['geo']}" + (" (log scale)" if elog else ""))]
        for c, (v, cm, nrm, tt) in enumerate(panels):
            ax = axs[r][c]
            im = draw(ax, fo, f, v, cm, nrm)
            ax.set_title(tt, fontsize=8.5)
            ax.set_xticks([]); ax.set_yticks([])
            cax = make_axes_locatable(ax).append_axes("right", size="4%", pad=0.04)   # same panel size everywhere
            if c in (2, 4):
                fig.colorbar(im, cax=cax).ax.tick_params(labelsize=6.5)
            else:
                cax.set_axis_off()
    mf = np.mean([fo["rel"][f] for f in fields])
    mg = np.mean([geo["rel"][f] for f in fields])
    fig.suptitle(f"{title}, test item {fo['item']}; mean relative L1 over the fields: {LABEL['fo']} {mf:.2f}%, "
                 f"{LABEL['geo']} {mg:.2f}% ({100 * (mg / mf - 1):+.1f}%)\nboth final checkpoints at 300k steps, "
                 "quantized tokens, relative L1 in physical units over the whole item", fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.8 / (panel[1] * nr + 1.0)))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fields-only", default="/path/to/scratch/ariadne/crm_cns_render/Ariadne_public_fields")
    ap.add_argument("--geometry", default="/path/to/scratch/ariadne/crm_cns_render/Ariadne_public_fields_geo")
    ap.add_argument("--fig", default="renders/crm_cns")
    ap.add_argument("--size", type=float, default=0.6, help="CRM marker size")
    a = ap.parse_args()
    fd = Path(a.fig)

    cns = {k: load(d, "pdebench_cns2d") for k, d in (("fo", a.fields_only), ("geo", a.geometry))}
    shape = tuple(int(s) for s in cns["fo"]["z"]["grid_shape"])

    def draw_grid(ax, run, f, v, cm, norm):
        img = np.full(int(np.prod(shape)), np.nan)
        img[run["gidx"][f]] = v
        return ax.imshow(img.reshape(shape).T, origin="lower", cmap=cm, norm=norm, interpolation="nearest")

    figure("pdebench_cns2d", cns, draw_grid, "PDEBench compressible Navier-Stokes 2D (128^2)", fd / "cns_final.png",
           panel=(3.0, 2.9))

    crm = {k: load(d, "nasa_crm") for k, d in (("fo", a.fields_only), ("geo", a.geometry))}
    pts = np.asarray(crm["fo"]["z"]["points"], np.float64)
    ymid = 0.5 * (pts[:, 1].min() + pts[:, 1].max())
    for side, sgn in (("upper", 1.0), ("lower", -1.0)):
        def draw_crm(ax, run, f, v, cm, norm, sgn=sgn):
            P = pts[run["gidx"][f]]
            keep = np.flatnonzero(P[:, 1] >= ymid - 2.5)   # the +y half (the aircraft is symmetric) + the fuselage
            o = keep[np.argsort(sgn * P[keep, 2])]         # far side first, the visible skin last
            im = ax.scatter(P[o, 0], P[o, 1], c=v[o], s=a.size, cmap=cm, norm=norm, linewidths=0, rasterized=True)
            ax.set_aspect("equal")
            if sgn < 0:
                ax.invert_yaxis()                          # seen from below: mirror so the view is not flipped
            return im
        figure("nasa_crm", crm, draw_crm, f"NASA CRM wing-body surface (+y half), viewed from "
               f"{'above' if sgn > 0 else 'below'}", fd / f"crm_final_{side}.png", panel=(4.6, 2.7), elog=True)


if __name__ == "__main__":
    main()
