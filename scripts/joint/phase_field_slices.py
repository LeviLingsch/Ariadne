#!/usr/bin/env python
"""Phase-field level-set targets on the corpus test objects, drawn (21 Oct 2026; exact fields, no model).

The current target is the signed distance f to the original triangles (mesh_field.MeshField: exact point-triangle
distance, sign from the angle-weighted pseudo-normal). A phase-field target squashes it:
  phi_W = W tanh(f / W)   (f, W in median spacings s; train_levelset_ft.py --field-squash W, which codes
                          W s tanh(f / (W s)): slope 1 at the surface, the same zero level, saturating at +-W)
the equilibrium profile tanh(d / (sqrt 2 eps)) of an Allen-Cahn / Cahn-Hilliard phase field with W = sqrt 2 eps, scaled
by W. Only |f| < ~W still tells where the surface is; farther out the field only says inside / outside.

compute (job; CPU): per item, the mesh / samples / s of mesh_models_render.py's decode npz (the stored frame), a slice
plane spanned by the surface's longest and thinnest principal axes (so plates are cut across), shifted along the middle
axis to the offset with the longest cross-section (so rods are cut too); f on a grid in the plane; a fine profile of f
along the thinnest axis at the column crossing the most material; the median half-size h of the item's 32-point leaves
(the encoder sees the field at 3 x 3 x 3 carriers per leaf, 2h/3 apart).
render (login node, VTK): <fig>/phase_field_<dataset>_<item>.png.

  python scripts/joint/phase_field_slices.py compute --items abc:214,abc:928 --out $SCRATCH/ariadne/levelset_mesh/phase_field
  python scripts/joint/phase_field_slices.py render --items abc:214,abc:928 --out ... --fig renders/mesh_target
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
NAME = {"abc": "ABC", "thingi10k": "Thingi10K", "gso": "GSO"}


def load_module(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def compute(a):
    from ariadne.joint.patch_cache import build_patch_cache
    SS = load_module("sdf_slices", HERE / "sdf_slices.py")
    MF = load_module("mesh_field", HERE / "mesh_field.py")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for spec in a.items.split(","):
        name, i = spec.split(":")
        t0 = time.time()
        z = np.load(Path(a.src) / f"{name}_{i}.npz")
        meta = json.loads(str(z["meta"]))
        V, F, P, s = z["mesh_V"].astype(np.float64), z["mesh_F"].astype(np.int64), z["P"].astype(np.float64), float(z["sbar"])
        mf = MF.MeshField(V, F, s, True, workers=-1)
        o, E = SS.frame(V, F)
        e1, e2, e3 = E[:, 0], E[:, 2], E[:, 1]
        off = (V - o) @ e3
        T = V[F]
        fn_ = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        fn_ /= np.maximum(np.linalg.norm(fn_, axis=1, keepdims=True), 1e-300)
        par = np.abs(fn_ @ e3) > 0.98                   # faces parallel to the slice: keep the slice 0.5 s off them
        face_off = (T[par].mean(1) - o) @ e3 if par.any() else np.zeros(0)
        best, o_best, sec = -1.0, o, None
        for t in np.linspace(off.min(), off.max(), 41)[1:-1]:
            if len(face_off) and np.abs(face_off - t).min() < 0.5 * s:
                continue
            oc = o + t * e3
            sc = SS.section(V, F, oc, e3, e1, e2)
            L = float(np.linalg.norm(sc[:, 1] - sc[:, 0], axis=1).sum()) if len(sc) else 0.0
            if L > best:
                best, o_best, sec = L, oc, sc
        o = o_best
        ext1 = np.abs((V - o) @ e1).max() * 1.08
        ext2 = max(np.abs((V - o) @ e2).max() * 1.6, 0.25 * ext1)
        u = np.linspace(-ext1, ext1, a.n)
        v = np.linspace(-ext2, ext2, int(round(a.n * ext2 / ext1)))
        U, W = np.meshgrid(u, v, indexing="ij")
        f = mf(o + U.ravel()[:, None] * e1 + W.ravel()[:, None] * e2)[0].reshape(U.shape) / s
        # profile column: crosses material cleanly (inside runs dipping below -0.02 s, at most 15% of the column within
        # 0.05 s of zero and every crossing at slope > 0.5, i.e. not grazing a face), the thinnest such run, then the
        # most runs, then the centre
        score = []
        for c in range(len(u)):
            col = f[c]
            neg = np.concatenate([[False], col < 0, [False]])
            st, en = np.flatnonzero(~neg[:-1] & neg[1:]), np.flatnonzero(neg[:-1] & ~neg[1:])
            runs = [e - b for b, e in zip(st, en) if col[b:e].min() < -0.02]
            k = np.flatnonzero(np.sign(col[1:]) != np.sign(col[:-1]))
            slope = np.abs(col[k + 1] - col[k]) / (v[1] - v[0]) * s if len(k) else np.zeros(0)
            if not runs or np.mean(np.abs(col) < 0.05) > 0.15 or (len(k) and slope.min() < 0.5):
                score.append((1e9, 0, 0.0))
                continue
            score.append((min(runs), -len(runs), abs(u[c])))
        iu = int(min(range(len(u)), key=lambda c: score[c]))
        lv = np.linspace(-ext2, ext2, a.n_line)
        lf = mf(o + u[iu] * e1 + lv[:, None] * e2)[0] / s
        lc = build_patch_cache(P, (32,), 8, 12, 12, key=f"phase_{name}_{i}")[(32, 0)]
        h = np.asarray(lc.half, np.float64) / s
        np.savez(out / f"{name}_{i}.npz", meta=json.dumps(dict(meta, sbar=s)), V=V.astype(np.float32),
                 F=F.astype(np.int32), o=o, e1=e1, e2=e2, e3=e3, U=U / s, W=W / s, f=f.astype(np.float32), sec=sec / s,
                 iu=iu, line_v=lv / s, line_f=lf.astype(np.float32), leaf_half=h.astype(np.float32))
        log(f"{name} {i}: slice {U.shape}, section {best / s:.0f} s long, profile at u = {u[iu] / s:.1f} s, "
            f"{len(h)} leaves (median half {np.median(h):.2f} s), {time.time() - t0:.0f} s")
    log("done")


def render(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    import pyvista as pv
    pv.OFF_SCREEN = True
    out, fig_dir = Path(a.out), Path(a.fig)
    fig_dir.mkdir(parents=True, exist_ok=True)
    widths = [float(x) for x in a.widths.split(",")]
    cols = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a"]
    for spec in a.items.split(","):
        name, i = spec.split(":")
        z = np.load(out / f"{name}_{i}.npz")
        meta = json.loads(str(z["meta"]))
        V, F = z["V"].astype(np.float64), z["F"].astype(np.int64)
        o, e1, e2, e3 = z["o"], z["e1"], z["e2"], z["e3"]
        U, W, f, sec = z["U"], z["W"], z["f"].astype(np.float64), z["sec"]
        s = meta["sbar"]
        iu = int(z["iu"])
        lv, lf = z["line_v"], z["line_f"].astype(np.float64)
        h = z["leaf_half"]
        hm = float(np.median(h))
        ext = (U.min(), U.max(), W.min(), W.max())
        nr = 1 + len(widths)
        aspect = (ext[3] - ext[2]) / (ext[1] - ext[0])
        stack = aspect <= 0.45                          # elongated slices: one column; squat ones: a 2 x 2 grid
        sr, sc = (nr, 1) if stack else ((nr + 1) // 2, 2)
        pw = 9.2 if sc == 1 else 4.1                    # drawn slice panel width (inches)
        fig_h = max(sr * (pw * aspect + 1.0) + 0.8, 9.0)
        fig = plt.figure(figsize=(17.5, fig_h), dpi=125)
        outer = fig.add_gridspec(1, 2, width_ratios=[2.25, 1.0], wspace=0.2)
        gs = outer[0, 0].subgridspec(sr, sc, hspace=0.45, wspace=0.28)
        gr = outer[0, 1].subgridspec(2, 1, hspace=0.3)
        # 3-D: the mesh behind the slice + the slice coloured by the signed distance
        mesh = pv.PolyData(V, np.hstack([np.full((len(F), 1), 3), F]).ravel())
        cut = mesh.clip(normal=tuple(e3), origin=tuple(o), invert=False)
        Y = o + (U * s)[..., None] * e1 + (W * s)[..., None] * e2
        grid = pv.StructuredGrid(Y[..., 0], Y[..., 1], Y[..., 2])
        grid["f"] = np.clip(f, -a.clim, a.clim).ravel(order="F")
        pl = pv.Plotter(off_screen=True, window_size=(800, 800), border=False)
        pl.set_background("white")
        pl.add_mesh(cut if cut.n_points else mesh, color="#d0d0d0", smooth_shading=False, specular=0.3, ambient=0.3)
        pl.add_mesh(grid, scalars="f", cmap="RdBu_r", clim=(-a.clim, a.clim), opacity=0.85, show_scalar_bar=False)
        R = np.abs((V - o) @ e1).max()
        pl.camera_position = [tuple(o + 3.2 * R * (-e3 * 0.85 + e2 * 0.35 + e1 * 0.4)), tuple(o), tuple(e2)]
        img = pl.screenshot(return_img=True)
        pl.close()
        ax3 = fig.add_subplot(gr[0, 0])
        ax3.imshow(img)
        ax3.axis("off")
        ax3.set_title(f"{NAME.get(name, name)} {i}: mesh cut open at the slice (front half removed),\nslice coloured by "
                      "the signed distance", fontsize=9)
        # slices
        for r in range(nr):
            ax = fig.add_subplot(gs[r // sc, r % sc])
            if r == 0:
                im = ax.imshow(np.clip(f, -a.clim, a.clim).T, origin="lower", extent=ext, cmap="RdBu_r",
                               vmin=-a.clim, vmax=a.clim, interpolation="nearest")
                ax.contour(U, W, f, levels=np.arange(-a.clim, a.clim + 1e-9, 2.0), colors="k", linewidths=0.3,
                           alpha=0.45)
                tt = (f"current target: signed distance f to the triangles (spacings)\ncolour clipped at +-{a.clim:g}, "
                      "grey lines every 2 spacings")
                cl = "f / s"
            else:
                w = widths[r - 1]
                phi = np.tanh(f / w)
                im = ax.imshow(phi.T, origin="lower", extent=ext, cmap="RdBu_r", vmin=-1, vmax=1,
                               interpolation="nearest")
                ax.contour(U, W, f, levels=[-w, w], colors="k", linewidths=0.6, linestyles=":")
                tt = (f"phase field, width W = {w:g} s: tanh(f / W) (coded as W tanh(f / W))\ndotted: |f| = W, the band "
                      "that still locates the surface")
                cl = "tanh(f / W)"
            ax.contour(U, W, f, levels=[0], colors="k", linewidths=1.1)
            ax.add_collection(LineCollection(sec, colors="#ffcc00", linewidths=1.3))
            ax.axvline(U[iu, 0], color="#2ca02c", lw=1.0, ls="--")
            ax.set_aspect("equal")
            ax.set_xlim(ext[0], ext[1])
            ax.set_ylim(ext[2], ext[3])
            ax.tick_params(labelsize=7)
            ax.set_ylabel("thinnest axis (s)", fontsize=8)
            if r >= nr - sc:
                ax.set_xlabel("longest axis (spacings s)", fontsize=8)
            ax.set_title(tt, fontsize=8.5)
            cb = plt.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
            cb.ax.tick_params(labelsize=7)
            cb.set_label(cl, fontsize=7)
        # profile across the material at the green line, with the carrier spacing of typical leaves
        axp = fig.add_subplot(gr[1, 0])
        sp = 2.0 * hm / 3.0
        crossings = lv[:-1][np.sign(lf[:-1]) != np.sign(lf[1:])]
        if len(crossings):
            x0 = crossings[0]
            pad = max(1.5 * sp, 3.0)
            lo_, hi_ = max(lv.min(), crossings.min() - pad), min(lv.max(), crossings.max() + pad)
        else:
            x0, lo_, hi_ = 0.0, lv.min(), lv.max()
        m = (lv >= lo_) & (lv <= hi_)
        axp.plot(lv[m], np.clip(lf[m], -a.ylim, a.ylim), color="k", lw=1.8, label="signed distance f")
        for w, c in zip(widths, cols):
            axp.plot(lv[m], w * np.tanh(lf[m] / w), color=c, lw=1.4, label=f"phase field W = {w:g}: W tanh(f / W)")
        for x in crossings:
            axp.axvline(x, color="#ffcc00", lw=2.0, zorder=0)
        k0 = np.ceil((lo_ - x0) / sp)
        for t in x0 + sp * np.arange(k0, (hi_ - x0) / sp + 1):
            axp.plot([t, t], [-a.ylim, -a.ylim + 0.35], color="0.3", lw=1.0)
        axp.axhline(0, color="0.6", lw=0.6)
        axp.set_ylim(-a.ylim, a.ylim)
        axp.set_xlim(lo_, hi_)
        axp.tick_params(labelsize=7)
        axp.set_xlabel("position along the thinnest axis at the green line (spacings)", fontsize=8)
        axp.set_ylabel("coded field (spacings; slope 1 at the surface)", fontsize=8)
        axp.legend(fontsize=7, loc="lower right")
        axp.set_title(f"profile at the green line (yellow = surface crossings)\nbottom ticks: carrier spacing 2h/3 = "
                      f"{sp:.1f} s of a median 32-point leaf", fontsize=8.5)
        span = crossings.max() - crossings.min() if len(crossings) else 0.0
        if len(crossings) and span < 0.35 * (hi_ - lo_):   # zoom on the material: the inside dip of thin walls
            zl, zh = crossings.min() - max(0.5, 0.4 * span), crossings.max() + max(0.5, 0.4 * span)
            mz = (lv >= zl) & (lv <= zh)
            dip = float(max(0.1, np.abs(lf[mz]).max()))
            ins = axp.inset_axes([0.06, 0.58, 0.42, 0.38])
            ins.plot(lv[mz], lf[mz], color="k", lw=1.6)
            for w, c in zip(widths, cols):
                ins.plot(lv[mz], w * np.tanh(lf[mz] / w), color=c, lw=1.2)
            for x in crossings:
                ins.axvline(x, color="#ffcc00", lw=1.5, zorder=0)
            ins.axhline(0, color="0.6", lw=0.6)
            ins.set_xlim(zl, zh)
            ins.set_ylim(-min(dip, 1.5), min(dip, 1.5))
            ins.tick_params(labelsize=6)
            ins.set_title(f"zoom: deepest inside value {lf[mz].min():+.2f} s", fontsize=7)
        fig.suptitle(f"{NAME.get(name, name)} {i} ({meta.get('tag', '')}, {meta.get('n_points', 0):,} points): the exact "
                     f"level-set targets, signed distance vs phase field (no model). Yellow = the mesh's cross-section, "
                     f"black = zero level (identical for all)", fontsize=10.5)
        p = fig_dir / f"phase_field_{name}_{i}.png"
        fig.savefig(p, facecolor="white", bbox_inches="tight")
        plt.close(fig)
        log("wrote", p)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["compute", "render"])
    ap.add_argument("--items", default="abc:214,abc:928,abc:688,thingi10k:472,abc:457,thingi10k:222,gso:83")
    ap.add_argument("--src", default="/path/to/scratch/ariadne/levelset_mesh/render_all",
                    help="mesh_models_render.py decode npz (mesh, samples, s)")
    ap.add_argument("--n", type=int, default=520, help="slice grid points along the longest axis")
    ap.add_argument("--n-line", type=int, default=4000)
    ap.add_argument("--widths", default="1,0.5,0.25")
    ap.add_argument("--clim", type=float, default=8.0)
    ap.add_argument("--ylim", type=float, default=3.0)
    ap.add_argument("--out", default="/path/to/scratch/ariadne/levelset_mesh/phase_field")
    ap.add_argument("--fig", default="renders/mesh_target")
    a = ap.parse_args()
    compute(a) if a.mode == "compute" else render(a)


if __name__ == "__main__":
    main()
