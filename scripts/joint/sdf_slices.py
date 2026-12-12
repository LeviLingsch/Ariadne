#!/usr/bin/env python
"""How the mesh level-set target is defined: slices through the original corpus meshes (20 Oct 2026).

target(q) = sign(q) * min over triangles |q - closest point on the triangle|
sign(q)   = - where the generalised winding number w(q) > 0.5 (inside), + otherwise
w(q)      = sum over triangles of the signed solid angle the triangle subtends at q / 4 pi (1 inside a closed,
            outward-oriented mesh, 0 outside; for an open mesh it varies smoothly and 0.5 is the natural cut)

compute (GPU): per item (mesh_target.py's npz: the converter's normalised, outward-oriented mesh), a slice plane through
the mesh's area centroid spanned by its longest principal axis and its thinnest one (so plates and spokes are cut
across), and on a grid in that plane: unsigned distance to the triangles, winding number, signed distance; the mesh's
cross-section (triangle / plane intersection segments); example query points with their closest points on the mesh.
--open: the same slice for modified copies of the first item's mesh: a hole punched through one skin, and the whole
skin facing +thin axis removed (an open sheet).
render (login node, VTK): <fig>/sdf_slices.png (per item: 3-D cut view with the coloured slice, the signed distance on
the slice with arrows to the closest points, the winding number) and <fig>/sdf_open_shapes.png.

  python scripts/joint/sdf_slices.py compute --items abc:928,abc:688,abc:457 --mesh-dir $SCRATCH/ariadne/mesh_target \
      --open --out $SCRATCH/ariadne/sdf_slices
  python scripts/joint/sdf_slices.py render --items abc:928,abc:688,abc:457 --out $SCRATCH/ariadne/sdf_slices \
      --fig renders/mesh_target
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


def frame(V, F):
    """area centroid + principal axes of the surface (longest first)."""
    T = V[F]
    area = 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
    cen = T.mean(1)
    c = (area[:, None] * cen).sum(0) / area.sum()
    X = cen - c
    C = (area[:, None, None] * X[:, :, None] * X[:, None, :]).sum(0) / area.sum()
    w, U = np.linalg.eigh(C)
    return c, U[:, ::-1]


def section(V, F, o, nrm, e1, e2):
    """triangle / plane intersection segments in plane coordinates (n, 2, 2)."""
    d = (V - o) @ nrm
    s = np.sign(d[F])
    cut = (s.max(1) > 0) & (s.min(1) < 0)
    segs = []
    for f in F[cut]:
        pts = []
        for a, b in ((0, 1), (1, 2), (2, 0)):
            da, db = d[f[a]], d[f[b]]
            if (da > 0) != (db > 0):
                t = da / (da - db)
                p = V[f[a]] + t * (V[f[b]] - V[f[a]])
                pts.append([(p - o) @ e1, (p - o) @ e2])
        if len(pts) == 2:
            segs.append(pts)
    return np.asarray(segs).reshape(-1, 2, 2)


def slice_fields(MT, V, F, sbar, o, e1, e2, half1, half2, n, device):
    msdf = MT.MeshSDF(V, F, sbar, device)
    u = np.linspace(-half1, half1, n)
    v = np.linspace(-half2, half2, int(round(n * half2 / half1)))
    U, W = np.meshgrid(u, v, indexing="ij")
    Y = o + U.ravel()[:, None] * e1 + W.ravel()[:, None] * e2
    d = msdf.unsigned(Y)
    w = msdf.winding(Y)
    return msdf, U, W, (d / sbar).reshape(U.shape), w.reshape(U.shape)


def closest_points(MT, msdf, Q):
    _, nb = msdf.tree.query(Q, msdf.k, workers=-1)
    cand = msdf.fid[nb]
    best, X = np.full(len(Q), np.inf), np.zeros_like(Q)
    for j in range(cand.shape[1]):
        T = msdf.V[msdf.F[cand[:, j]]]
        Xj = MT.closest_on_triangles(Q, T[:, 0], T[:, 1], T[:, 2])
        dj = np.linalg.norm(Q - Xj, axis=1)
        m = dj < best
        best[m], X[m] = dj[m], Xj[m]
    return X, best


def compute(a):
    MT = load_module("mesh_target", HERE / "mesh_target.py")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    first = None
    for spec in a.items.split(","):
        name, i = spec.split(":")
        z = np.load(Path(a.mesh_dir) / f"{name}_{i}.npz")
        meta = json.loads(str(z["meta"]))
        V, F, s = z["mesh_V"].astype(np.float64), z["mesh_F"].astype(np.int64), float(z["sbar"])
        o, E = frame(V, F)
        e1, e2, e3 = E[:, 0], E[:, 2], E[:, 1]          # slice spanned by the longest and the thinnest axis
        ext1 = np.abs((V - o) @ e1).max() * 1.08
        ext2 = max(np.abs((V - o) @ e2).max() * 1.6, 0.25 * ext1)
        t0 = time.time()
        msdf, U, W, d, w = slice_fields(MT, V, F, s, o, e1, e2, ext1, ext2, a.n, a.device)
        sgn = np.where(w > 0.5, -1.0, 1.0)
        sec = section(V, F, o, e3, e1, e2)
        # example queries: a few outside, a few inside, a few close to thin parts
        flat = np.stack([U.ravel(), W.ravel()], 1)
        sd = (sgn * d).ravel()
        pick = []
        for lo_, hi_, k in ((1.5, 12.0, 5), (-12.0, -0.6, 4), (0.3, 1.5, 3)):
            cand = np.flatnonzero((sd > lo_) & (sd < hi_))
            if len(cand):
                pick += rng.choice(cand, min(k, len(cand)), replace=False).tolist()
        Q = o + flat[pick, 0:1] * e1 + flat[pick, 1:2] * e2
        X, dq = closest_points(MT, msdf, Q)
        np.savez(out / f"{name}_{i}.npz", meta=json.dumps(dict(meta, sbar=s)), V=V.astype(np.float32),
                 F=F.astype(np.int32), o=o, e1=e1, e2=e2, e3=e3, U=U, W=W, d=d, w=w, sec=sec, Q=Q, X=X,
                 q_uv=flat[pick], x_uv=np.stack([(X - o) @ e1, (X - o) @ e2], 1), x_off=(X - o) @ e3,
                 q_sd=sd[pick])
        log(f"{name} {i}: slice {U.shape}, {len(sec)} section segments, {time.time() - t0:.0f} s")
        if first is None:
            first = (name, i, V, F, s, o, e1, e2, e3, ext1, ext2)
    if a.open and first is not None:
        name, i, V, F, s, o, e1, e2, e3, ext1, ext2 = first
        T = V[F]
        fn = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-300)
        cen = T.mean(1)
        top = fn @ e2 > 0.7                                # the skin facing +thin axis (e2 = thinnest axis)
        hole_c = cen[top][np.argmin(np.linalg.norm(cen[top] - o, axis=1))]
        r = 0.15 * ext1
        oh = o + ((hole_c - o) @ e3) * e3                  # slice through the hole, normal = the middle axis e3
        variants = {"closed": F,
                    "hole": F[~(top & (np.linalg.norm(cen - hole_c, axis=1) < r))],
                    "one skin removed": F[~top]}
        res = {}
        for k, Fv in variants.items():
            _, U, W, d, w = slice_fields(MT, V, Fv, s, oh, e1, e2, ext1, max(0.35 * ext1, 6 * s), a.n, a.device)
            res[k] = (d, w, section(V, Fv, oh, e3, e1, e2), len(Fv))
            log(f"open-shape variant {k}: {len(Fv):,} faces")
        np.savez(out / "open_shapes.npz", meta=json.dumps(dict(dataset=name, item=int(i), sbar=s, hole_c=hole_c.tolist(),
                                                               hole_r=r, variants=list(variants))), U=U, W=W,
                 **{f"{k}_{f}": v for k, (d, w, sec, nf) in res.items() for f, v in
                    (("d", d), ("w", w), ("sec", sec), ("nf", np.array(nf)))},
                 V=V.astype(np.float32), **{f"{k}_F": Fv.astype(np.int32) for k, Fv in variants.items()},
                 o=oh, e1=e1, e2=e2, e3=e3, hole_c=hole_c)
    log("done")


def render(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import TwoSlopeNorm
    import pyvista as pv
    pv.OFF_SCREEN = True
    out, fig_dir = Path(a.out), Path(a.fig)
    fig_dir.mkdir(parents=True, exist_ok=True)
    files = [out / f"{s.replace(':', '_')}.npz" for s in a.items.split(",")]
    files = [f for f in files if f.exists()]
    clim = a.clim
    fig, axs = plt.subplots(len(files), 3, figsize=(17, 5.0 * len(files)), dpi=120, squeeze=False,
                            gridspec_kw=dict(width_ratios=[1.0, 1.25, 1.25]))
    for r, f in enumerate(files):
        z = np.load(f)
        meta = json.loads(str(z["meta"]))
        V, F = z["V"].astype(np.float64), z["F"].astype(np.int64)
        o, e1, e2, e3 = z["o"], z["e1"], z["e2"], z["e3"]
        U, W, d, w = z["U"], z["W"], z["d"], z["w"]
        sd = np.where(w > 0.5, -d, d)
        # 3-D: the mesh with the half in front of the slice removed + the coloured slice
        mesh = pv.PolyData(V, np.hstack([np.full((len(F), 1), 3), F]).ravel())
        cut = mesh.clip(normal=tuple(e3), origin=tuple(o), invert=False)   # keep the +e3 half; camera on the -e3 side
        Y = o + U[..., None] * e1 + W[..., None] * e2
        grid = pv.StructuredGrid(Y[..., 0], Y[..., 1], Y[..., 2])
        grid["sd"] = np.clip(sd, -clim, clim).ravel(order="F")
        pl = pv.Plotter(off_screen=True, window_size=(800, 800), border=False)
        pl.set_background("white")
        pl.add_mesh(cut, color="#d0d0d0", smooth_shading=False, specular=0.3, ambient=0.3)
        pl.add_mesh(grid, scalars="sd", cmap="RdBu_r", clim=(-clim, clim), opacity=0.85, show_scalar_bar=False)
        pl.camera_position = [tuple(o + 3.2 * np.abs((V - o) @ e1).max() * (-e3 * 0.85 + e2 * 0.35 + e1 * 0.4)),
                              tuple(o), tuple(e2)]
        img = pl.screenshot(return_img=True)
        pl.close()
        ax = axs[r][0]
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(f"{NAME.get(meta['dataset'], meta['dataset'])} {meta['item']}: mesh cut open at the slice (front "
                     f"half removed)\nslice coloured by the signed distance", fontsize=8.5)
        s = meta["sbar"]
        ext = (U.min() / s, U.max() / s, W.min() / s, W.max() / s)
        # signed distance on the slice + closest-point arrows
        ax = axs[r][1]
        im = ax.imshow(np.clip(sd, -clim, clim).T, origin="lower", extent=ext, cmap="RdBu_r",
                       norm=TwoSlopeNorm(0, -clim, clim), interpolation="nearest")
        ax.contour(U / s, W / s, sd, levels=np.arange(-clim, clim + 1e-9, 2.0), colors="k", linewidths=0.35,
                   alpha=0.5)
        ax.contour(U / s, W / s, sd, levels=[0], colors="k", linewidths=1.2)
        sec = z["sec"] / s
        ax.add_collection(LineCollection(sec, colors="#ffcc00", linewidths=1.6))
        for (qu, qv), (xu, xv), off, val in zip(z["q_uv"] / s, z["x_uv"] / s, z["x_off"] / s, z["q_sd"]):
            col = "#1f3a93" if val < 0 else "#7a0019"
            ax.annotate("", xy=(xu, xv), xytext=(qu, qv), arrowprops=dict(arrowstyle="->", color=col, lw=1.2))
            ax.plot(qu, qv, "o", ms=4, color=col)
            ax.text(qu, qv, f" {val:+.1f}" + (f"\n (closest pt {abs(off):.1f} s off the slice)" if abs(off) > 0.3 else ""),
                    fontsize=6.5, color=col, va="bottom")
        ax.set_xlabel("spacings along the longest axis", fontsize=8)
        ax.set_ylabel("spacings along the thinnest axis", fontsize=8)
        ax.set_aspect("equal")
        ax.set_title("signed distance to the triangles (spacings): + outside, - inside\nyellow = the mesh's cross-section, "
                     "black = zero level; arrows: query -> closest point on the mesh", fontsize=8.5)
        plt.colorbar(im, ax=ax, fraction=0.03, pad=0.01).ax.tick_params(labelsize=7)
        # winding number
        ax = axs[r][2]
        im = ax.imshow(np.clip(w, -0.25, 1.25).T, origin="lower", extent=ext, cmap="PuOr", vmin=-0.25, vmax=1.25,
                       interpolation="nearest")
        ax.contour(U / s, W / s, w, levels=[0.5], colors="k", linewidths=1.2)
        ax.add_collection(LineCollection(sec, colors="#ffcc00", linewidths=1.2))
        ax.set_aspect("equal")
        ax.set_xlabel("spacings along the longest axis", fontsize=8)
        ax.set_title("inside / outside: generalised winding number w\n(1 inside, 0 outside; sign = - where w > 0.5, "
                     "black contour)", fontsize=8.5)
        plt.colorbar(im, ax=ax, fraction=0.03, pad=0.01).ax.tick_params(labelsize=7)
    fig.suptitle("The mesh level-set target: signed distance to the original triangles, sign from the winding number "
                 f"(colour clipped at +-{clim:g} spacings)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    p = fig_dir / "sdf_slices.png"
    fig.savefig(p, facecolor="white")
    plt.close(fig)
    log("wrote", p)
    # open shapes
    fo = out / "open_shapes.npz"
    if fo.exists():
        z = np.load(fo)
        meta = json.loads(str(z["meta"]))
        s = meta["sbar"]
        U, W = z["U"], z["W"]
        ext = (U.min() / s, U.max() / s, W.min() / s, W.max() / s)
        ks = meta["variants"]
        V = z["V"].astype(np.float64)
        fig, axs = plt.subplots(3, len(ks), figsize=(6.0 * len(ks), 11.5), dpi=120, squeeze=False,
                                gridspec_kw=dict(height_ratios=[1.1, 1, 1]))
        o, e1, e2, e3 = z["o"], z["e1"], z["e2"], z["e3"]
        for c, k in enumerate(ks):
            d, w, sec = z[f"{k}_d"], z[f"{k}_w"], z[f"{k}_sec"] / s
            Fv = z[f"{k}_F"].astype(np.int64)
            mesh = pv.PolyData(V, np.hstack([np.full((len(Fv), 1), 3), Fv]).ravel())
            pl = pv.Plotter(off_screen=True, window_size=(800, 700), border=False)
            pl.set_background("white")
            pl.add_mesh(mesh, color="#d0d0d0", smooth_shading=False, specular=0.3, ambient=0.3, show_edges=False)
            plane = pv.Plane(center=tuple(o), direction=tuple(e3), i_size=2.2 * np.abs((V - o) @ e1).max(),
                             j_size=2.2 * np.abs((V - o) @ e2).max() + 6 * s)
            pl.add_mesh(plane, color="#2ca02c", opacity=0.25)
            pl.camera_position = [tuple(o + 3.0 * np.abs((V - o) @ e1).max() * (e2 * 0.75 - e3 * 0.45 + e1 * 0.5)),
                                  tuple(o), tuple(np.cross(e1, e2))]
            img = pl.screenshot(return_img=True)
            pl.close()
            axs[0][c].imshow(img)
            axs[0][c].axis("off")
            axs[0][c].set_title(f"{k}: {len(Fv):,} triangles (green = slice)", fontsize=9)
            ax = axs[1][c]
            im = ax.imshow(np.clip(w, -0.25, 1.25).T, origin="lower", extent=ext, cmap="PuOr", vmin=-0.25, vmax=1.25,
                           interpolation="nearest", aspect="auto")
            ax.contour(U / s, W / s, w, levels=[0.5], colors="k", linewidths=1.2)
            ax.add_collection(LineCollection(sec, colors="#ffcc00", linewidths=1.4))
            ax.set_title("winding number w (black: w = 0.5)", fontsize=9)
            plt.colorbar(im, ax=ax, fraction=0.03, pad=0.01).ax.tick_params(labelsize=7)
            ax = axs[2][c]
            sd = np.where(w > 0.5, -d, d)
            im = ax.imshow(np.clip(sd, -a.clim_open, a.clim_open).T, origin="lower", extent=ext, cmap="RdBu_r",
                           norm=TwoSlopeNorm(0, -a.clim_open, a.clim_open), interpolation="nearest", aspect="auto")
            ax.contour(U / s, W / s, sd, levels=[0], colors="k", linewidths=1.2)
            ax.add_collection(LineCollection(sec, colors="#ffcc00", linewidths=1.4))
            ax.set_title("signed distance with that sign (black: zero level)", fontsize=9)
            ax.set_xlabel("spacings along the longest axis", fontsize=8)
            plt.colorbar(im, ax=ax, fraction=0.03, pad=0.01).ax.tick_params(labelsize=7)
        axs[1][0].set_ylabel("spacings across the plate", fontsize=8)
        axs[2][0].set_ylabel("spacings across the plate", fontsize=8)
        fig.suptitle(f"Inside / outside when the shape is not closed ({NAME.get(meta['dataset'])} {meta['item']}, slice "
                     "through the hole); yellow = what is left of the mesh in the slice", fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        p = fig_dir / "sdf_open_shapes.png"
        fig.savefig(p, facecolor="white")
        plt.close(fig)
        log("wrote", p)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["compute", "render"])
    ap.add_argument("--items", default="abc:928,abc:688,abc:457")
    ap.add_argument("--mesh-dir", default="/path/to/scratch/ariadne/mesh_target")
    ap.add_argument("--open", action="store_true")
    ap.add_argument("--n", type=int, default=420, help="slice grid points along the longest axis")
    ap.add_argument("--clim", type=float, default=12.0)
    ap.add_argument("--clim-open", type=float, default=4.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fig", default="renders/mesh_target")
    a = ap.parse_args()
    compute(a) if a.mode == "compute" else render(a)


if __name__ == "__main__":
    main()
