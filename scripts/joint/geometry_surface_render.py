#!/usr/bin/env python
"""Surface renders of geometry_codec.py reconstructions with the deviation from the true surface exaggerated
(16 Oct 2026; CPU, PyVista off-screen).

Per item: the TRUE surface (the test item's points; oriented normals from the raw source file, turned outward by the
sign of sum (p - c) . n dA), and for every model the RECONSTRUCTED surface, drawn as the true surface displaced by
k x the reconstruction's signed normal deviation delta(p) (k = --exaggerate), coloured by delta itself (not
exaggerated). delta is the deviation FIELD of the decoded points, interpolated over the true surface:
  every decoded point x has the signed distance e = n_j . (x - p_j) to the tangent plane of its nearest true point j
  (geometry_codec.py's accuracy metric, with its sign) and a foot point x - e n_j; charts = the item's own n_max=64
  leaves (split by normal orientation where a leaf spans two sheets, e.g. a thin trailing edge); in each chart's
  tangent plane the foot points of the leaf box expanded by 2.5 (normals within ~78 degrees of the chart's) carry e,
  interpolated at the chart's true points with a piecewise-LINEAR interpolant (Delaunay of the foot points, the
  scattered-data analogue of bilinear). Points outside the convex hull of the chart's foot points take the nearest
  foot point's e.
  Interpolating the deviation rather than the decoded heights keeps the surface's own curvature out of the
  interpolation error (heights interpolated over a leading edge one spacing in radius add their own error).
Surfaces:
  structured items (detected: the points form an n_i x n_j grid in storage order, e.g. SuperWing 128 x 256): the
  displaced grid itself (bilinear quads; --upsample > 1 refines it by linear interpolation);
  unstructured items (DrivAerNet++, NASA CRM: no connectivity in the source files): a triangulation of the true points
  from the same charts (2-D Delaunay in each chart's tangent plane, triangles kept whose centroid lies in the chart's
  leaf box expanded by 1.15, so neighbouring charts overlap instead of leaving cracks; long or folded triangles
  removed), i.e. piecewise LINEAR between the true points (the triangle analogue of bilinear).
Normals: the source files' mesh normals (outward). geometry_codec.py's accuracy metric uses PCA normals of the 16
nearest true points instead, which are wrong on anisotropic grids (SuperWing: rows 5.4 spacings apart, so the
neighbours are nearly collinear; logged per item), so the deviations here can differ from its accuracy numbers.
Text per item: true points, uncompressed size (float32 xyz, 96 bits per point), tokens, compressed size (G-PCC-coded
coarse sites + 23-bit tokens), compression ratio, and the mean |deviation| of the decoded points (source normals).

  python scripts/joint/geometry_surface_render.py --dirs zero-shot=$R/zeroshot fine-tuned=$R/geo_b64 \
      --runs superwing_507:B9n64,drivaernet_76:B9n64,nasa_crm_22:B12n64 --exaggerate 10,100 \
      --cache $R/surface --out renders/geometry_codec_ft
Output: <out>/geometry_surface_<--name>_x<k>.png per exaggeration factor; charts / deviations cached in --cache.
Opt-in --header heightfield: columns from scripts/joint/heightfield_render_points.py (per-patch height fields: Ariadne
token, naive token, G-PCC at the nearest rate); the item header then describes the height-field bit budget.
--header levelset: columns from scripts/joint/levelset_render_points.py (exact floors of the level set and the height
field); the header describes both bit budgets (nominal: exact coefficients, counted as one 23-bit token each).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import Delaunay, cKDTree

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from ariadne.joint.format import JointDataset                                       # noqa: E402
from ariadne.joint.registry import load_registry                                    # noqa: E402

NAME = {"nasa_crm": "NASA CRM", "drivaernet": "DrivAerNet++", "superwing": "SuperWing"}
INK = "#222222"
BITS_PER_TOKEN = 23.0


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ── truth ────────────────────────────────────────────────────────────────────────────────────────────────────────────
def truth(name, item):
    """-> P (N, 3), outward unit normals (N, 3), the n64 leaf cache, extent, item record."""
    ds = JointDataset(name)
    it = ds.item("test", item)
    g = ds.geometry("test", item)
    P = np.asarray(g.points, np.float64)
    src = Path(load_registry()[name]["source"])
    if name == "nasa_crm":
        path = src / ("test" if it["tag"].startswith("test_") else "train") / f"{it['tag']}.h5"
        kn, kp, ka = ["NormalX", "NormalY", "NormalZ"], ["CoordinateX", "CoordinateY", "CoordinateZ"], "Surface"
    else:
        path = src / f"{it['tag']}.h5"
        s = "geometry/surface_points_"
        kn, kp, ka = [s + "normals_x", s + "normals_y", s + "normals_z"], [s + "x", s + "y", s + "z"], None
    with h5py.File(path, "r") as f:
        N = np.stack([f[k][:] for k in kn], 1).astype(np.float64)
        Q = np.stack([f[k][:] for k in kp], 1).astype(np.float64)
        w = f[ka][:].astype(np.float64) if ka else np.ones(len(Q))
    ext = float(g.extent)
    if Q.shape != P.shape or not np.allclose(Q, P, atol=1e-6 * ext):
        raise SystemExit(f"{name} {item}: source points {path} differ from the joint item")
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    sgn = np.sign(np.sum(w * ((P - P.mean(0)) * N).sum(1)))              # divergence theorem: > 0 for outward normals
    return P, N * sgn, ds.cache("test", item, 64, 0), ext, it, str(path), float(sgn)


def grid_shape(P, sbar):
    """(n_i, n_j) if the points form a structured grid in storage order, else None."""
    n = len(P)
    if np.median(np.linalg.norm(P[1:] - P[:-1], axis=1)) > 3 * sbar:
        return None
    for s in range(16, n // 16 + 1):
        if n % s:
            continue
        d = np.linalg.norm(P[s:] - P[:-s], axis=1)
        if np.median(d) < 8 * sbar and np.percentile(d, 90) < 12 * sbar:
            row = np.linalg.norm(P.reshape(n // s, s, 3)[:, 1:] - P.reshape(n // s, s, 3)[:, :-1], axis=2)
            if np.percentile(row, 99) < 12 * sbar:
                return n // s, s
    return None


# ── charts ───────────────────────────────────────────────────────────────────────────────────────────────────────────
def frame(n):
    a = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    t1 = np.cross(n, a)
    t1 /= np.linalg.norm(t1)
    return t1, np.cross(n, t1)


def charts(P, N, lc):
    """-> list of (own true-point ids, chart normal, leaf id): the n64 leaves, split by normal orientation where the
    leaf's normals do not agree (two sheets of a thin part, or a sharp edge)."""
    perm, count = np.asarray(lc.perm, np.int64), np.asarray(lc.count, np.int64)
    start = np.concatenate([[0], np.cumsum(count)[:-1]])
    out = []
    for l in range(len(count)):
        ids = perm[start[l]:start[l] + count[l]]
        nl = N[ids]
        m = nl.mean(0)
        if np.linalg.norm(m) > 0.5 and (nl @ (m / np.linalg.norm(m))).min() > 0.3:
            out.append((ids, m / np.linalg.norm(m), l))
            continue
        _, V = np.linalg.eigh(nl.T @ nl)
        e = V[:, -1]
        for sel in (nl @ e >= 0, nl @ e < 0):
            if sel.any():
                mm = nl[sel].mean(0)
                out.append((ids[sel], mm / max(np.linalg.norm(mm), 1e-12), l))
    return out


def box_lists(tree, center, half):
    return tree.query_ball_point(center, r=half, p=np.inf, workers=-1)


def deviations(P, N, lc, ch, X, expand=2.5):
    """Signed normal deviation delta (N,) of the reconstruction X (decoded points) at every true point, + the method
    used per point (0 linear, 2 nearest). Each decoded point x has the signed distance e = n_j . (x - p_j) to the
    tangent plane of its nearest true point j (the accuracy metric with its sign) and the foot point x - e n_j on that
    plane; e is interpolated over the true surface at the true points: per chart, piecewise-linear (Delaunay) in the
    chart's tangent plane over the foot points of the leaf box expanded by `expand` (normals within ~78 degrees),
    the nearest foot point's e outside their convex hull."""
    j = cKDTree(P).query(X, workers=-1)[1]
    e = ((X - P[j]) * N[j]).sum(1)
    F, NF = X - e[:, None] * N[j], N[j]
    center, half = np.asarray(lc.center, np.float64), np.asarray(lc.half, np.float64)
    nbr = box_lists(cKDTree(F), center, expand * half)
    tF = cKDTree(F)
    delta = np.full(len(P), np.nan)
    how = np.zeros(len(P), np.int8)
    for ids, n, l in ch:
        cand = np.asarray(nbr[l], np.int64)
        cand = cand[NF[cand] @ n > 0.2] if len(cand) else cand
        t1, t2 = frame(n)
        o = P[ids].mean(0)
        uv = np.stack([(P[ids] - o) @ t1, (P[ids] - o) @ t2], 1)
        val = np.full(len(ids), np.nan)
        if len(cand) >= 4:
            D = F[cand] - o
            try:
                val = LinearNDInterpolator(np.stack([D @ t1, D @ t2], 1), e[cand])(uv)
            except Exception:                                   # degenerate (collinear) chart: nearest below
                pass
        bad = ~np.isfinite(val)
        if bad.any():                                           # outside the foot points' hull: nearest foot point
            val[bad] = e[tF.query(P[ids][bad], workers=-1)[1]]
            how[ids[bad]] = 2
        delta[ids] = val
    return delta, how


def triangulate(P, N, lc, ch, sbar, expand=1.5, keep=1.25):
    """Triangles of the true points from the charts (module docstring) -> (T, 3) int64, consistently wound with N.
    Per chart: 2-D Delaunay of the chart's points and those of its leaf box expanded by `expand` (normals within ~78
    degrees), in the chart's tangent plane; kept: triangles whose centroid lies in the leaf box expanded by `keep`
    (neighbouring charts overlap instead of leaving cracks) and whose longest edge is at most max(3 x the vertices'
    8th-neighbour distance, the leaf width) (anisotropic grids such as the CRM wing have legitimate edges many
    neighbour distances long); then triangles folded against the vertex normals (|cos| < 0.3) are removed."""
    center, half = np.asarray(lc.center, np.float64), np.asarray(lc.half, np.float64)
    nbr = box_lists(cKDTree(P), center, expand * half)
    k8 = cKDTree(P).query(P, 9, workers=-1)[0][:, -1]               # local spacing scale (8th neighbour)
    tris = []
    for ids, n, l in ch:
        cand = np.asarray(nbr[l], np.int64)
        cand = np.union1d(cand[N[cand] @ n > 0.2], ids)
        if len(cand) < 3:
            continue
        t1, t2 = frame(n)
        uv = np.stack([P[cand] @ t1, P[cand] @ t2], 1)
        try:
            s = Delaunay(uv).simplices
        except Exception:
            continue
        T = cand[s]
        cen = P[T].mean(1)
        inside = (np.abs(cen - center[l]) <= keep * half[l]).all(1)
        a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
        emax = np.max(np.stack([np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1),
                                np.linalg.norm(a - c, axis=1)]), 0)
        short = emax <= np.maximum(3.0 * k8[T].max(1), 2.0 * half[l])
        tris.append(T[inside & short])
    T = np.unique(np.sort(np.concatenate(tris), axis=1), axis=0)
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    tn = np.cross(b - a, c - a)
    tn /= np.maximum(np.linalg.norm(tn, axis=1, keepdims=True), 1e-300)
    vn = N[T].mean(1)
    cos = (tn * vn).sum(1) / np.maximum(np.linalg.norm(vn, axis=1), 1e-12)
    ok = np.abs(cos) > 0.3
    T = T[ok]
    flip = cos[ok] < 0
    T[flip] = T[flip][:, [0, 2, 1]]
    return T


def mesh_stats(T, n):
    """(boundary-edge fraction, non-manifold-edge fraction, vertices in no triangle)."""
    E = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1)
    _, cnt = np.unique(E, axis=0, return_counts=True)
    return float((cnt == 1).mean()), float((cnt > 2).mean()), int(n - len(np.unique(T)))


# ── meshes ───────────────────────────────────────────────────────────────────────────────────────────────────────────
def surface_mesh(P, N, delta, k, shape, T, up):
    """pyvista mesh of P + k delta N with point scalar 'delta' (the structured grid, or the triangulation)."""
    import pyvista as pv
    Y = P + k * delta[:, None] * N
    if shape is not None:
        from scipy.ndimage import zoom
        ni, nj = shape
        G = Y.reshape(ni, nj, 3)
        Z = [zoom(G[..., c], up, order=1, mode="nearest") for c in range(3)]
        dz = zoom(delta.reshape(ni, nj), up, order=1, mode="nearest")
        m = pv.StructuredGrid(*Z)
        m["delta"] = dz.ravel(order="F")
        return m.extract_surface()
    faces = np.hstack([np.full((len(T), 1), 3, np.int64), T]).ravel()
    m = pv.PolyData(Y, faces)
    m["delta"] = delta
    fn = np.cross(Y[T[:, 1]] - Y[T[:, 0]], Y[T[:, 2]] - Y[T[:, 0]])     # area-weighted, wound along N
    vn = np.zeros_like(Y)
    for c in range(3):
        np.add.at(vn, T[:, c], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-300)
    m.point_data["Normals"] = vn
    m.point_data.active_normals_name = "Normals"
    return m


def shot(mesh, view, px, clim=None, grey=False, focus=None, zoom=1.3, cam=None):
    """-> (image, camera). cam = (camera_position, view_angle): reuse it (every panel of an item is framed like its
    true surface). Meshes with point normals (triangulations) are Phong-shaded with them (vtkPolyDataNormals'
    consistency pass would flip whole regions of the overlapping chart seams); structured grids get PyVista's smooth
    shading."""
    import pyvista as pv
    pv.OFF_SCREEN = True
    pl = pv.Plotter(off_screen=True, window_size=px, border=False)
    pl.set_background("white")
    own = "Normals" in mesh.point_data
    kw = dict(specular=0.2, specular_power=20, ambient=0.25)
    kw.update(dict(smooth_shading=False, interpolation="phong") if own else dict(smooth_shading=True))
    if grey:
        pl.add_mesh(mesh, color="#c4c4c4", **kw)
    else:
        pl.add_mesh(mesh, scalars="delta", cmap="RdBu_r", clim=clim, show_scalar_bar=False, **kw)
    if cam is not None:
        pl.camera_position = cam[0]
        pl.camera.view_angle = cam[1]
    else:
        if view == "crm":                                       # oblique view from above the nose-left side
            pl.view_xy()
            fp, dist = np.asarray(pl.camera.focal_point), pl.camera.distance
            d = np.array([-0.45, -0.75, 0.6])
            pl.camera_position = [tuple(fp + dist * d / np.linalg.norm(d)), tuple(fp), (0.0, 0.0, 1.0)]
        else:
            {"xy": pl.view_xy, "xz": pl.view_xz, "yz": pl.view_yz}.get(view, pl.view_isometric)()
        if focus is not None:
            pl.set_focus(focus)
        pl.camera.zoom(zoom)
    img = pl.screenshot(return_img=True)
    cam = (pl.camera_position, pl.camera.view_angle)
    pl.close()
    return img, cam


# ── main ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dirs", nargs="+", required=True, help="label=results dir (geometry_codec.py output with the "
                                                            "decoded points <run>_<tag>.npz), one column each")
    ap.add_argument("--runs", required=True, help="comma list of <dataset>_<item>:<tag>, e.g. superwing_507:B9n64")
    ap.add_argument("--exaggerate", default="10,100")
    ap.add_argument("--upsample", type=int, default=1, help="(bi)linear upsampling of structured grids (1 = the grid)")
    ap.add_argument("--cache", required=True, help="directory for triangulations / deviations")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="B64_maxbits")
    ap.add_argument("--check-normals", action="store_true",
                    help="log the angle between geometry_codec.py's PCA normals and the source-mesh normals")
    ap.add_argument("--no-render", action="store_true", help="only build the caches (triangulations, deviations)")
    ap.add_argument("--header", choices=["routeB", "heightfield", "levelset"], default="routeB",
                    help="item header text: route B (geometry_codec.py) or height field (heightfield_render_points.py)")
    ap.add_argument("--clim-from", default=None,
                    help="comma list of column labels whose deviations set the colour range (default: every column; "
                         "the others saturate)")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    TB = load_module("geometry_codec_table", Path(__file__).resolve().parent / "geometry_codec_table.py")
    dirs = [x.split("=", 1) for x in a.dirs]
    runs = [r.split(":") for r in a.runs.split(",")]
    cache = Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    ks = [float(x) for x in a.exaggerate.split(",")]

    items = []
    for run, tag in runs:
        ds, item = run.rsplit("_", 1)
        t0 = time.time()
        P, N, lc, ext, it, src, sgn = truth(ds, int(item))
        sbar = float(np.median(cKDTree(P).query(P, 2, workers=-1)[0][:, 1]))
        shape = grid_shape(P, sbar)
        ch = charts(P, N, lc)
        if a.check_normals:
            GC = load_module("geometry_codec", Path(__file__).resolve().parent / "geometry_codec.py")
            ang = np.degrees(np.arccos(np.clip(np.abs((GC.Surface(P).N * N).sum(1)), 0, 1)))
            log(f"{run}: angle between the codec's PCA normals and the source-mesh normals: median "
                f"{np.median(ang):.1f}, p90 {np.percentile(ang, 90):.1f}, fraction > 30 deg {np.mean(ang > 30):.3f}")
        log(f"{run}: {len(P):,} points, {len(lc.count):,} n64 leaves -> {len(ch):,} charts; normals from {src} "
            f"({'flipped to outward' if sgn < 0 else 'outward'}); "
            + (f"structured grid {shape[0]} x {shape[1]}" if shape else "unstructured"))
        T = None
        if shape is None:
            cf = cache / f"{run}_tri.npz"
            if cf.exists():
                T = np.load(cf)["T"]
            else:
                T = triangulate(P, N, lc, ch, sbar)
                np.savez_compressed(cf, T=T)
            be, nm, nu = mesh_stats(T, len(P))
            log(f"  triangulation: {len(T):,} triangles ({len(T) / len(P):.2f} per point); edges on one triangle "
                f"{100 * be:.2f}%, on > 2 {100 * nm:.2f}%; points in no triangle {nu:,}")
        cols = []
        for lab, d in dirs:
            z = np.load(Path(d) / f"{run}_{tag}.npz")
            X = z["X"].astype(np.float64)
            cf = cache / f"{run}_{tag}_{Path(d).name}_dev.npz"
            if cf.exists():
                zz = np.load(cf)
                delta, how = zz["delta"], zz["how"]
            else:
                delta, how = deviations(P, N, lc, ch, X)
                np.savez_compressed(cf, delta=delta, how=how)
            js = json.loads((Path(d) / f"{run}.json").read_text())
            rows = {r["tag"]: r for r in js["rows"]}
            cp = Path(d) / f"{run}_codecs.json"
            codecs = json.loads(cp.read_text())["rows"] if cp.exists() else []
            rows.update({r["tag"]: r for r in codecs})
            log(f"  {lab}: {len(X):,} decoded points; interpolated |delta| mean {np.abs(delta).mean() / sbar:.3f} "
                f"spacings (linear {np.mean(how == 0):.4f}, nearest {np.mean(how == 2):.4f}); codec accuracy metric "
                f"({'PCA' if a.header == 'routeB' else 'source'} normals) {rows[tag]['accuracy_D2']['mean']:.3f}")
            jx = cKDTree(P).query(X, workers=-1)[1]
            ex = np.abs(((X - P[jx]) * N[jx]).sum(1)) / sbar          # decoded points vs the source-normal planes
            cols.append(dict(label=lab, delta=delta / sbar, X=X, rows=rows, codecs=codecs, how=how,
                             e_mean=float(ex.mean()), e_p99=float(np.percentile(ex, 99))))
        items.append(dict(run=run, ds=ds, item=int(item), tag=tag, P=P, N=N, sbar=sbar, shape=shape, T=T, cols=cols,
                          ext=ext, load_s=time.time() - t0))

    if a.no_render:
        return
    for k in ks:
        RH, TH, PW = 2.75, 1.25, 4.45
        ncol = 1 + len(dirs)
        x0 = [0.15 + c * (PW + 0.12) for c in range(ncol)]
        W = x0[-1] + PW + 1.25
        H = len(items) * (2 * RH + TH + 0.25) + 0.2
        fig = plt.figure(figsize=(W, H), dpi=130)
        for r, itm in enumerate(items):
            sb, ds, tag = itm["sbar"], itm["ds"], itm["tag"]
            view = "crm" if ds == "nasa_crm" else "iso"
            cf = set(a.clim_from.split(",")) if a.clim_from else None
            allabs = np.concatenate([np.abs(c["delta"]) for c in itm["cols"] if cf is None or c["label"] in cf])
            c99 = float(np.percentile(allabs, 99))
            clim = (-c99, c99)
            Pd = itm["P"]
            foc = Pd[np.argsort(np.abs(itm["cols"][-1]["delta"]))[-max(50, len(Pd) // 2000):]].mean(0)
            meshes = [("truth", surface_mesh(Pd, itm["N"], np.zeros(len(Pd)), 0.0, itm["shape"], itm["T"], a.upsample))]
            for c in itm["cols"]:
                meshes.append((c["label"], surface_mesh(Pd, itm["N"], c["delta"] * sb, k, itm["shape"], itm["T"],
                                                        a.upsample)))
                meshes[-1][1]["delta"] = meshes[-1][1]["delta"] / sb if itm["shape"] is not None else c["delta"]
            top = H - 0.1 - r * (2 * RH + TH + 0.25)
            cams = {}
            for ci, (lab, m) in enumerate(meshes):
                for z_ in (0, 1):
                    kw = dict(focus=None, zoom=1.3) if z_ == 0 else dict(focus=foc, zoom=6.0)
                    img, cam = shot(m, view, (900, 560), clim=clim, grey=(lab == "truth"), cam=cams.get(z_), **kw)
                    cams.setdefault(z_, cam)
                    yb = top - TH - (z_ + 1) * RH
                    ax = fig.add_axes([x0[ci] / W, yb / H, PW / W, (RH - 0.05) / H])
                    ax.imshow(img)
                    ax.set_xticks([]); ax.set_yticks([])
                    for s_ in ax.spines.values():
                        s_.set_visible(z_ == 1)
                        s_.set_color("#cccccc")
                    if z_ == 1:
                        ax.text(0.01, 0.98, "zoom: largest deviations", transform=ax.transAxes, fontsize=8,
                                color="#666666", va="top")
                if lab == "truth":
                    t = ("true surface" + (f" (bilinear on its {itm['shape'][0]} x {itm['shape'][1]} grid)"
                                           if itm["shape"] else " (linear on a triangulation of the true points)"))
                else:
                    c = itm["cols"][ci - 1]
                    x = c["rows"][tag]
                    t = (f"{lab} reconstruction, deviation x{k:g}\ndecoded points: |deviation| mean {c['e_mean']:.3f}, "
                         f"p99 {c['e_p99']:.2f}\ninterpolated surface: |deviation| mean {np.abs(c['delta']).mean():.3f}")
                fig.text(x0[ci] / W, (top - TH + 0.05) / H, t, fontsize=9.5, color=INK, va="bottom", ha="left")
            # the item's header: sizes, tokens, errors
            n = len(Pd)
            raw_b = 12 * n
            errs = " | ".join(f"{c['label']} {c['e_mean']:.3f}" for c in itm["cols"])
            kb = lambda b: f"{b / 1e3:,.1f} kB"                   # noqa: E731
            head = (f"{NAME.get(ds, ds)}, test item {itm['item']}: {n:,} true points; uncompressed {kb(raw_b)} "
                    f"(float32 x, y, z = 96 bits per point)")
            if a.header == "heightfield":
                g = next(c["rows"][tag] for c in itm["cols"] if "patches" in c["rows"][tag])
                gp = next((c["rows"][tag] for c in itm["cols"] if "depth" in c["rows"][tag]), None)
                comp_b = g["bits_per_point"] * n / 8
                sub = (f"height field, {g['n_max']}-point patches: {g['patches']:,} patches x (8-bit normal + one 23-bit "
                       f"token) = {kb((g['normal_bits'] + g['token_bits']) / 8)} + leaf tree {kb(g['tree_bits'] / 8)} + "
                       f"split boxes ({g['split_leaves']:,} split leaves) {kb(g['split_bits'] / 8)} = {kb(comp_b)} "
                       f"({g['bits_per_point']:.2f} bits per point, {raw_b / comp_b:.1f}x smaller)"
                       + (f"; G-PCC at its nearest rate: depth {gp['depth']}, {gp['bits_per_point']:.2f} bits per point"
                          if gp else ""))
            elif a.header == "levelset":
                ls = next(c["rows"][tag] for c in itm["cols"] if c["rows"][tag].get("rep") == "levelset")
                hf = next((c["rows"][tag] for c in itm["cols"] if c["rows"][tag].get("rep") == "heightfield"), None)
                comp_b = ls["bits_per_point"] * n / 8
                sub = (f"level set, {ls['n_max']}-pt leaves: {ls['leaves']:,} x 23-bit token + leaf tree = {kb(comp_b)} "
                       f"({ls['bits_per_point']:.2f} b/pt, {raw_b / comp_b:.1f}x smaller)"
                       + (f"; height field, {hf['n_max']}-pt patches: {hf['patches']:,} x (8 + 23 bits) + tree + split "
                          f"boxes = {kb(hf['bits_per_point'] * n / 8)} ({hf['bits_per_point']:.2f} b/pt)" if hf else "")
                       + "; floors = exact coefficients, counted as one token each")
            else:
                c0 = itm["cols"][-1]
                gtag = "Bg" + tag[1:]
                g = c0["rows"].get(gtag, c0["rows"][tag])
                tok = int(round(g["token_bits"] / BITS_PER_TOKEN))
                leaves = int(g.get("leaves", tok // 3))
                side_b, tok_b = g["side_bits"] / 8, g["token_bits"] / 8
                comp_b = side_b + tok_b
                sub = (f"route B, {g.get('coarse_bits')}-bit sites, {g.get('n_max', 32)}-site leaves: {tok:,} tokens "
                       f"({leaves:,} leaves x 3 offset fields, 23 bits each = {kb(tok_b)}) + G-PCC-coded sites "
                       f"{kb(side_b)} = {kb(comp_b)} ({g['bits_per_point']:.2f} bits per point, {raw_b / comp_b:.1f}x "
                       f"smaller); decodes {g.get('coarse_sites', 0):,} points")
            err = (f"mean |deviation| of the decoded points from the true surface (median spacings, source-mesh normals): "
                   f"{errs}")
            fig.text(0.15 / W, (top - 0.02) / H, head, fontsize=11, color=INK, va="top", ha="left", fontweight="bold")
            fig.text(0.15 / W, (top - 0.30) / H, sub, fontsize=9.5, color=INK, va="top", ha="left")
            fig.text(0.15 / W, (top - 0.52) / H, err, fontsize=9.5, color=INK, va="top", ha="left")
            cax = fig.add_axes([(x0[-1] + PW + 0.15) / W, (top - TH - 2 * RH + 0.3) / H, 0.12 / W, (2 * RH - 0.6) / H])
            cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=Normalize(*clim), cmap="RdBu_r"), cax=cax,
                              extend="both")
            cb.ax.tick_params(labelsize=8)
            cb.set_label("signed deviation from the true surface\n(median spacings; + = outside; not exaggerated)",
                         fontsize=8)
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        f = out / f"geometry_surface_{a.name}_x{k:g}.png"
        fig.savefig(f, dpi=130, facecolor="white")
        plt.close(fig)
        log(f"wrote {f}")


if __name__ == "__main__":
    main()
