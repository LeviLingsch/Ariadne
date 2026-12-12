#!/usr/bin/env python
"""What the native 2D Phaedra tokenizer sees and returns on the CEU Cone: one unstructured-mesh
test item projected onto 128^2 grid(s), tokenized (quantized), and interpolated back.

Rows
  single  ONE 128^2 grid over the points' bounding box (1,024 tokens), the round trip of
          phaedra2d_baseline.pointcloud_baseline.
  tiled   kx x ky windows, each its own 128^2 grid (1,024 tokens each), n_tiles = patch-GNN
          (n_max 16) token count of this item / 1024 (approximately budget-matched: kx*ky is a
          rounding of n_tiles). The tiling of eval_tok_pointclouds.tiled_baseline is reproduced
          step by step so the per-tile grids can be drawn; both rows are checked against the
          library functions they mirror.
  gnn     the patch-GNN tokenizer (PatchTok_cone, n_max 16, the leaves of the pooled evaluation)
          on the same item, no grid: (b) shows its quadtree leaves (= tokens), (e)/(f) its
          quantized recon and error at the points.
Columns
  (a) truth at the mesh points      (b) truth projected onto the grid
  (c) 2D Phaedra recon on the grid  (d) |c - b| on the grid (tokenizer error alone)
  (e) c interpolated to the points  (f) |e - truth| at the points
Error decomposition per row (rel-L1 in physical units, sum|err| / sum|truth|, in %)
  interp_only  points -> grid -> points with the tokenizer removed
  tok_grid     recon vs projected grid over all grid nodes; also over "fluid" nodes (outside the
               cone) and "data" nodes (outside the cone and not nearest-filled). Nodes inside the
               cone hold no data: Delaunay-bridged across the body on the single grid, mostly
               nearest-neighbour fill (outside each tile's hull) on the tiles that cut the cone.
               The figures mask them (grey).
  tok_points   recon vs interp_only, both at the points, relative to the truth
  total        recon at the points vs truth
Two figures per field: the whole [-15,15]^2 domain and the near-body window. Grey = no data
(inside the cone, or between tile grids). All error panels share one log colour scale.

  python scripts/render_cone_grid_projection.py --field rho p        # GPU recommended
  python scripts/render_cone_grid_projection.py --field rho --replot # redraw from the cache
  python scripts/render_cone_grid_projection.py --gnn-ckpt ''         # grid rows only
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.collections import PolyCollection
from matplotlib.colors import LogNorm, Normalize
from matplotlib.patches import Polygon, Rectangle
from matplotlib.path import Path as MPath
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import Delaunay, cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_tok_pointclouds as E                      # noqa: E402  (read-only import)
from ariadne.dataloader.pointcloud_patches import (RECOMMENDED, build_cells, field_stats,  # noqa: E402
                                                     make_source, reconstruct_item)

p2d = E.p2d
BITS_PER_TOKEN = 23.08
BODY = np.array([[-0.5, 0.0], [0.5, 0.5], [0.5, -0.5]])   # cone cross-section (apex upstream), checked per item
NEAR_BODY = (-1.5, 3.0, -1.5, 1.5)
H_RADIUS = 0.5                                            # "near body" = within this distance of the wall
GNN_CKPT = "/path/to/home/ariadne/AE/PatchTok_cone/ckpt.pt"
NODATA = "0.55"                                           # axes background = no data; on neither colormap
E_DECADES = 3                                             # log error scale spans [emax / 10^3, emax]
E_FLOOR = 1e-30                                           # keeps exact zeros under the scale, not masked


def rel(pred, true):
    return 100.0 * float(np.abs(np.asarray(pred, np.float64) - true).sum() / np.abs(np.asarray(true, np.float64)).sum())


def dist_to_body(P):
    d = []
    for i in range(3):
        a, b = BODY[i], BODY[(i + 1) % 3]
        ab = b - a
        t = np.clip(((P - a) @ ab) / (ab @ ab), 0.0, 1.0)
        d.append(np.linalg.norm(P - (a + t[:, None] * ab), axis=1))
    return np.min(d, 0)


def in_body(P, shrink=1.0):
    c = BODY.mean(0)
    return MPath(c + shrink * (BODY - c)).contains_points(P)


def tile_layout(xy, n_tiles):
    """Verbatim tiling of eval_tok_pointclouds.tiled_baseline."""
    lo, hi = xy.min(0), xy.max(0)
    ext = hi - lo
    kx = max(1, int(round(np.sqrt(n_tiles * ext[0] / ext[1]))))
    ky = max(1, int(round(n_tiles / kx)))
    ij = np.minimum(((xy - lo) / ext * [kx, ky]).astype(int), [kx - 1, ky - 1])
    return lo, ext, kx, ky, ij[:, 0] * ky + ij[:, 1]


def round_trip(xy, vals, handle, mu, sd):
    """phaedra2d_baseline._pointcloud_round_trips for one column, keeping the grids."""
    xs, ys, G, n_fill = p2d._scatter_to_grid(xy, vals[:, None])
    mean = np.broadcast_to(np.asarray(mu, np.float64), (1,))
    std = np.broadcast_to(np.asarray(sd, np.float64), (1,))
    Gn = np.moveaxis((G - mean) / (std + p2d.NORM_EPS), -1, 0).astype(np.float32)
    R = p2d.reconstruct2d(handle, Gn, quantized=True)
    R = np.moveaxis(np.asarray(R, np.float64), 0, -1) * std + mean
    fill = nearest_filled(xy, xs, ys)
    if int(fill.sum()) != n_fill:
        print(f"WARNING: nearest-fill mask has {int(fill.sum())} nodes, _scatter_to_grid reported {n_fill}")
    return dict(xs=xs, ys=ys, G=G[..., 0], R=R[..., 0], n_fill=n_fill, fill=fill,
                body=in_body(grid_nodes(xs, ys)).reshape(len(xs), len(ys)),
                rec=p2d._grid_to_points(xs, ys, R, xy)[:, 0],
                interp=p2d._grid_to_points(xs, ys, G, xy)[:, 0])


def grid_nodes(xs, ys):
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    return np.stack([X.ravel(), Y.ravel()], 1)


def nearest_filled(xy, xs, ys):
    """Grid nodes that phaedra2d_baseline._scatter_to_grid fills by nearest neighbour: outside the
    Delaunay hull of the unique points (same LinearNDInterpolator lookup, NaN = outside)."""
    uniq = np.unique(xy, axis=0)
    g = LinearNDInterpolator(Delaunay(uniq), np.zeros(len(uniq)))(grid_nodes(xs, ys))
    return ~np.isfinite(g).reshape(len(xs), len(ys))


def grid_metrics(pairs):
    """pairs of (G, R, body, fill) -> tok_grid over all / fluid (~body) / data (~body & ~fill) nodes
    plus node counts. Pooled over the pairs (tiles)."""
    acc = {k: [0.0, 0.0] for k in ("all", "fluid", "data")}
    n = dict(n_nodes_in_body=0, n_in_body_nearest_filled=0, n_nearest_fill=0, n_nearest_fill_fluid=0)
    for G, R, b, f in pairs:
        e, t = np.abs(R - G), np.abs(G)
        for k, sel in (("all", slice(None)), ("fluid", ~b), ("data", ~b & ~f)):
            acc[k][0] += e[sel].sum(); acc[k][1] += t[sel].sum()
        n["n_nodes_in_body"] += int(b.sum()); n["n_in_body_nearest_filled"] += int((b & f).sum())
        n["n_nearest_fill"] += int(f.sum()); n["n_nearest_fill_fluid"] += int((~b & f).sum())
    return dict(tok_grid=100 * acc["all"][0] / acc["all"][1], tok_grid_fluid=100 * acc["fluid"][0] / acc["fluid"][1],
                tok_grid_data=100 * acc["data"][0] / acc["data"][1], **n)


# ------------------------------------------------------------------------------ compute
def compute(field, item, handle, src, stats, model=None, dev=None):
    t0 = time.time()
    mu, sd = stats[field]
    pts, v = src.load("test", item, field)            # float32, exactly what reconstruct_item returns
    xy, truth, N = pts.astype(np.float64), v.astype(np.float64), len(pts)
    cfg = RECOMMENDED["cone"]
    n_tok = len(build_cells(pts, cfg["n_max"], cfg["base_div"]))

    n_inside = int(in_body(xy, 0.999).sum())
    dw = dist_to_body(xy)
    n_wall = int((dw < 1e-4).sum())
    if n_inside or n_wall < 50:
        print(f"WARNING: body triangle does not fit item {item}: {n_inside} points inside, {n_wall} on the wall")
    dnn = cKDTree(xy).query(xy, k=2)[0][:, 1]
    near = dw < H_RADIUS
    h_body = float(np.median(dnn[near]))

    # ---- single grid
    S = round_trip(xy, truth, handle, mu, sd)
    ref, aux = p2d.pointcloud_baseline(pts, v, handle, (mu, sd), quantized=True, return_aux=True)
    single = dict(
        tokens=1024, interp_only=rel(S["interp"], truth),
        **grid_metrics([(S["G"], S["R"], S["body"], S["fill"])]),
        tok_points=100 * float(np.abs(S["rec"] - S["interp"]).sum() / np.abs(truth).sum()),
        total=rel(S["rec"], truth), dx=float(S["xs"][1] - S["xs"][0]), dy=float(S["ys"][1] - S["ys"][0]),
        check_pointcloud_baseline=dict(total=rel(ref, truth), max_abs_diff_recon=float(np.abs(S["rec"] - ref).max()),
                                       interp_only=rel(aux["interp_only"], truth),
                                       max_abs_diff_grid=float(np.abs(S["G"] - aux["grid"][..., 0]).max())))

    # ---- tiled grid (budget-matched)
    lo, ext, kx, ky, key = tile_layout(xy, n_tok / 1024)
    rec_t, int_t = np.empty(N), np.empty(N)
    tiles, n_small = [], 0
    for c in np.unique(key):
        sel = np.flatnonzero(key == c)
        if len(sel) < 16:
            rec_t[sel] = int_t[sel] = v[sel].mean(); n_small += 1
            continue
        T = round_trip(xy[sel], truth[sel], handle, mu, sd)
        rec_t[sel], int_t[sel] = T["rec"], T["interp"]
        T.update(c=int(c), n=len(sel))
        tiles.append(T)
    ref_t, used = E.tiled_baseline(pts, v, handle, (mu, sd), n_tok / 1024)
    dxt = np.array([t["xs"][1] - t["xs"][0] for t in tiles])
    dyt = np.array([t["ys"][1] - t["ys"][0] for t in tiles])
    body_tiles = [t["c"] for t in tiles if t["body"].any()]
    tiled = dict(
        tokens=1024 * len(tiles), n_tiles_target=n_tok / 1024, kx=kx, ky=ky, n_tiles_tokenized=len(tiles),
        n_tiles_mean_only=n_small, token_ratio_vs_gnn=1024 * len(tiles) / n_tok, interp_only=rel(int_t, truth),
        **grid_metrics([(t["G"], t["R"], t["body"], t["fill"]) for t in tiles]),
        tok_points=100 * float(np.abs(rec_t - int_t).sum() / np.abs(truth).sum()), total=rel(rec_t, truth),
        dx_median=float(np.median(dxt)), dy_median=float(np.median(dyt)),
        dx_range=[float(dxt.min()), float(dxt.max())], dy_range=[float(dyt.min()), float(dyt.max())],
        tile_rect=[float(ext[0] / kx), float(ext[1] / ky)],
        tiles_cutting_body={str(t["c"]): dict(n_in_body=int(t["body"].sum()),
                                              n_in_body_nearest_filled=int((t["body"] & t["fill"]).sum()))
                            for t in tiles if t["c"] in body_tiles},
        check_tiled_baseline=dict(total=rel(ref_t, truth), tokens=int(used),
                                  max_abs_diff_recon=float(np.abs(rec_t - ref_t).max())))

    # ---- patch-GNN tokenizer on the same item (no grid), leaves of the pooled evaluation
    gnn, g_arr = None, {}
    if model is not None:
        r = reconstruct_item(E.tok_fn(model), src, "test", item, field, stats, cfg["n_max"], cfg["base_div"],
                             chunk=max(16, int(4e6 // cfg["n_max"] ** 2)), device=dev)
        if not np.array_equal(r["truth"], v):
            raise RuntimeError("reconstruct_item returned a different point order / truth")
        g_rec = np.asarray(r["recon"], np.float64)
        gnn = dict(ckpt=None, n_max=cfg["n_max"], base_div=cfg["base_div"], tokens=int(r["n_tokens"]),
                   bits_per_point=BITS_PER_TOKEN * r["n_tokens"] / N, total=rel(g_rec, truth),
                   tokens_base_div10=int(len(build_cells(pts, cfg["n_max"], 10))))
        g_arr = dict(g_rec=g_rec, g_center=r["cells"].center, g_half=r["cells"].half)

    samp, step = (int(x) for x in src._items["test"][item])
    meta = dict(field=field, item=int(item), describe=f"cone sample {samp} step {step}", n_points=int(N),
                n_raw_nodes=int(src.n_points[src.global_step("test", item)]),
                stats=[float(mu), float(sd)], gnn_tokens=int(n_tok), gnn_leaves=cfg,
                bits_per_point=dict(single=BITS_PER_TOKEN * 1024 / N, tiled=BITS_PER_TOKEN * tiled["tokens"] / N,
                                    gnn=BITS_PER_TOKEN * n_tok / N),
                body=dict(triangle=BODY.tolist(), points_strictly_inside=n_inside, wall_points=n_wall),
                mesh_h=dict(near_body_median_nn=h_body, near_body_radius=H_RADIUS, near_body_points=int(near.sum()),
                            wall_0p05_median_nn=float(np.median(dnn[dw < 0.05])), min_nn=float(dnn.min()),
                            global_median_nn=float(np.median(dnn))),
                grid_over_mesh_h=dict(single=single["dx"] / h_body, tiled=tiled["dx_median"] / h_body),
                tiling=dict(lo=lo.tolist(), ext=ext.tolist()),
                single=single, tiled=tiled, gnn=gnn, seconds=time.time() - t0)
    arrays = dict(pts=xy, truth=truth, s_xs=S["xs"], s_ys=S["ys"], s_G=S["G"], s_R=S["R"], s_rec=S["rec"],
                  s_interp=S["interp"], s_fill=S["fill"], t_rec=rec_t, t_interp=int_t,
                  t_xs=np.stack([t["xs"] for t in tiles]), t_ys=np.stack([t["ys"] for t in tiles]),
                  t_G=np.stack([t["G"] for t in tiles]), t_R=np.stack([t["R"] for t in tiles]),
                  t_fill=np.stack([t["fill"] for t in tiles]), **g_arr)
    return meta, arrays


def report(m):
    s, t = m["single"], m["tiled"]
    print(f"\n== {m['describe'].split(' (')[0]}, field {m['field']} (mean {m['stats'][0]:.4f}, std {m['stats'][1]:.4f}), "
          f"{m['n_points']:,} points")
    print(f"   body triangle {BODY.tolist()}: {m['body']['points_strictly_inside']} points strictly inside, "
          f"{m['body']['wall_points']} on the wall")
    h = m["mesh_h"]
    print(f"   mesh spacing (NN distance): median within {H_RADIUS} of the body {h['near_body_median_nn']:.5f} "
          f"({h['near_body_points']:,} pts), within 0.05 {h['wall_0p05_median_nn']:.5f}, min {h['min_nn']:.5f}, "
          f"global median {h['global_median_nn']:.5f}")
    print(f"   GNN n_max {m['gnn_leaves']['n_max']} leaves: {m['gnn_tokens']:,} tokens -> n_tiles "
          f"{t['n_tiles_target']:.2f} -> {t['kx']}x{t['ky']} tiles, {t['n_tiles_tokenized']} tokenized, "
          f"{t['n_tiles_mean_only']} mean-only")
    print(f"   grid spacing: single dx {s['dx']:.4f} dy {s['dy']:.4f} ({m['grid_over_mesh_h']['single']:.1f}x near-body h); "
          f"tile dx {t['dx_median']:.4f} dy {t['dy_median']:.4f} (median; rect {t['tile_rect'][0]:.3f}x"
          f"{t['tile_rect'][1]:.3f}, {m['grid_over_mesh_h']['tiled']:.1f}x near-body h)")
    print(f"   {'row':8s}{'tokens':>8s}{'bits/pt':>9s}{'interp_only':>13s}{'tok_grid':>10s}{'(fluid)':>9s}"
          f"{'(data)':>9s}{'tok_points':>12s}{'total':>9s}   check")
    cs, ct = s["check_pointcloud_baseline"], t["check_tiled_baseline"]
    for name, r, bpp, chk in [("single", s, m["bits_per_point"]["single"],
                               f"pointcloud_baseline {cs['total']:.4f}% max|d| {cs['max_abs_diff_recon']:.2e}"),
                              ("tiled", t, m["bits_per_point"]["tiled"],
                               f"tiled_baseline {ct['total']:.4f}% ({ct['tokens']:,} tok) max|d| {ct['max_abs_diff_recon']:.2e}")]:
        print(f"   {name:8s}{r['tokens']:8,d}{bpp:9.3f}{r['interp_only']:12.3f}%{r['tok_grid']:9.3f}%"
              f"{r['tok_grid_fluid']:8.3f}%{r['tok_grid_data']:8.3f}%{r['tok_points']:11.3f}%{r['total']:8.3f}%   {chk}")
    g = m.get("gnn")
    if g:
        print(f"   {'gnn':8s}{g['tokens']:8,d}{g['bits_per_point']:9.3f}{'-':>13s}{'-':>10s}{'-':>9s}{'-':>9s}{'-':>12s}"
              f"{g['total']:8.3f}%   n_max {g['n_max']} base_div {g['base_div']} (base_div 10: "
              f"{g['tokens_base_div10']:,} tokens)")
    print(f"   tiled tokens / GNN tokens = {t['token_ratio_vs_gnn']:.3f}")
    for name, r in (("single", s), ("tiles", t)):
        print(f"   {name}: {r['n_nodes_in_body']} grid nodes inside the body ({r['n_in_body_nearest_filled']} of them "
              f"nearest-filled), {r['n_nearest_fill']} nearest-filled nodes in total ({r['n_nearest_fill_fluid']} outside the body)")
    if t.get("tiles_cutting_body"):
        print("   tiles cutting the body: " + ", ".join(f"{c}: {d['n_in_body']} in body / {d['n_in_body_nearest_filled']} "
                                                       f"nearest-filled" for c, d in t["tiles_cutting_body"].items()),
              flush=True)


# ------------------------------------------------------------------------------ render
def _imgrid(a, xs, ys, A, **kw):
    """Pixels centred on the grid nodes, G[i, j] = f(xs[i], ys[j])."""
    dx, dy = xs[1] - xs[0], ys[1] - ys[0]
    return a.imshow(A.T, origin="lower", extent=[xs[0] - dx / 2, xs[-1] + dx / 2, ys[0] - dy / 2, ys[-1] + dy / 2],
                    interpolation="nearest", **kw)


def _efloor(e):
    """|err| for a LogNorm: exact zeros go under the scale (drawn in the lowest colour), not masked."""
    return np.maximum(e, E_FLOOR)


def render(m, A, tri, view, out):
    field, s, t, g = m["field"], m["single"], m["tiled"], m.get("gnn")
    xy, truth = A["pts"], A["truth"]
    lo, ext = np.array(m["tiling"]["lo"]), np.array(m["tiling"]["ext"])
    win = NEAR_BODY if view == "nearbody" else (lo[0], lo[0] + ext[0], lo[1], lo[1] + ext[1])
    cen = xy[tri.triangles].mean(1)
    mask = in_body(cen)
    if view == "nearbody":
        pad = 0.25
        mask |= (cen[:, 0] < win[0] - pad) | (cen[:, 0] > win[1] + pad) | (cen[:, 1] < win[2] - pad) | (cen[:, 1] > win[3] + pad)
    tri.set_mask(mask)

    def inwin(P):
        return (P[:, 0] >= win[0]) & (P[:, 0] <= win[1]) & (P[:, 1] >= win[2]) & (P[:, 1] <= win[3])
    pw = inwin(xy)
    vmin, vmax = np.percentile(truth[pw], [0.5, 99.5])
    h = m["mesh_h"]["near_body_median_nn"]

    def grid_rows(xs_l, ys_l, G_l, R_l):
        """(xs, ys, G, R, body) per grid; error percentile over in-window nodes outside the body."""
        grids, eg = [], []
        for xs, ys, G, R in zip(xs_l, ys_l, G_l, R_l):
            nodes = grid_nodes(xs, ys)
            b = in_body(nodes).reshape(G.shape)
            grids.append((xs, ys, G, R, b))
            eg.append(np.abs(R - G)[inwin(nodes).reshape(G.shape) & ~b])
        eg = np.concatenate(eg)
        return grids, (np.percentile(eg, 99.5) if eg.size else 0.0)

    rows = []
    # single grid
    e_pts = np.abs(A["s_rec"] - truth)
    grids, eg99 = grid_rows([A["s_xs"]], [A["s_ys"]], [A["s_G"]], [A["s_R"]])
    rows.append(dict(
        kind="grid", label=f"SINGLE 128$^2$ grid (whole bbox)\n1,024 tokens\n{m['bits_per_point']['single']:.3f} bits/pt",
        grids=grids, rec=A["s_rec"], err=e_pts, emax=max(np.percentile(e_pts[pw], 99.5), eg99), r=s,
        spacing=f"dx={s['dx']:.3f}, dy={s['dy']:.3f} = {m['grid_over_mesh_h']['single']:.0f}x mesh h near body",
        what="128$^2$ grid", tiles=False))
    # tiled
    e_pts = np.abs(A["t_rec"] - truth)
    grids, eg99 = grid_rows(A["t_xs"], A["t_ys"], A["t_G"], A["t_R"])
    dtok = 100 * (t["tokens"] / m["gnn_tokens"] - 1)
    gnote = (f"(GNN n_max 16: {m['gnn_tokens']:,} tok, {m['bits_per_point']['gnn']:.2f} bits/pt"
             + (f", {g['total']:.2f}% on this item)" if g else ")"))
    rows.append(dict(
        kind="grid", label=f"TILED {t['kx']}x{t['ky']} x 128$^2$\napprox. budget-matched ({dtok:+.0f}% tokens)\n"
                           f"{t['tokens']:,} tokens, {m['bits_per_point']['tiled']:.2f} bits/pt\n{gnote}",
        grids=grids, rec=A["t_rec"], err=e_pts, emax=max(np.percentile(e_pts[pw], 99.5), eg99), r=t,
        spacing=f"tile dx={t['dx_median']:.4f}, dy={t['dy_median']:.4f} = {m['grid_over_mesh_h']['tiled']:.1f}x mesh h near body",
        what=f"{t['kx']}x{t['ky']} tiles of 128$^2$", tiles=True))
    # patch-GNN tokenizer (no grid)
    if g and "g_rec" in A:
        e_pts = np.abs(A["g_rec"] - truth)
        rows.append(dict(
            kind="gnn", label=f"PATCH GNN tokenizer (no grid)\nn_max {g['n_max']} quadtree leaves\n"
                              f"{g['tokens']:,} tokens, {g['bits_per_point']:.2f} bits/pt",
            rec=A["g_rec"], err=e_pts, emax=np.percentile(e_pts[pw], 99.5), r=g, tiles=False))

    # one log error scale for every error panel in the figure
    emax = max(R["emax"] for R in rows)
    enorm = LogNorm(vmin=emax / 10 ** E_DECADES, vmax=emax)
    ekw = dict(cmap="magma", norm=enorm)                 # masked (no-data) pixels stay transparent -> grey
    vkw = dict(cmap="RdBu_r", vmin=vmin, vmax=vmax)

    aspect = (win[3] - win[2]) / (win[1] - win[0])
    pw_in = 3.25
    nr = len(rows)
    fig, ax = plt.subplots(nr, 6, figsize=(6 * pw_in + 2.6, nr * (pw_in * aspect + 0.95) + 1.3), layout="constrained",
                           squeeze=False)
    for i, R in enumerate(rows):
        a = ax[i]
        for j in range(6):
            a[j].set_facecolor(NODATA)
        a[0].tripcolor(tri, truth, shading="gouraud", rasterized=True, **vkw)
        r = R["r"]
        if R["kind"] == "grid":
            for xs, ys, G, Rg, b in R["grids"]:
                _imgrid(a[1], xs, ys, np.ma.masked_where(b, G), **vkw)
                _imgrid(a[2], xs, ys, np.ma.masked_where(b, Rg), **vkw)
                _imgrid(a[3], xs, ys, np.ma.masked_where(b, _efloor(np.abs(Rg - G))), **ekw)
            titles = [f"(a) truth at {m['n_points']:,} mesh points",
                      f"(b) truth projected onto {R['what']}\n{R['spacing']}\nround trip w/o tokenizer: {r['interp_only']:.2f}%",
                      f"(c) 2D Phaedra (quantized) recon on grid",
                      f"(d) |(c) - (b)| on grid = tokenizer alone\n{r['tok_grid']:.2f}% (fluid nodes {r['tok_grid_fluid']:.2f}%)",
                      f"(e) (c) interpolated back to the points\ntotal {r['total']:.2f}%",
                      f"(f) |(e) - truth| at the points: {r['total']:.2f}%\n(tokenizer part at points {r['tok_points']:.2f}%)"]
        else:
            a[1].tripcolor(tri, truth, shading="gouraud", rasterized=True, **vkw)
            c, hh = A["g_center"], A["g_half"]
            sel = ((c[:, 0] + hh >= win[0]) & (c[:, 0] - hh <= win[1]) & (c[:, 1] + hh >= win[2]) & (c[:, 1] - hh <= win[3]))
            c, hh = c[sel], hh[sel][:, None]
            boxes = np.stack([c + hh * np.array(d) for d in ((-1, -1), (1, -1), (1, 1), (-1, 1))], 1)
            a[1].add_collection(PolyCollection(boxes, facecolors="none", edgecolors="k",
                                               linewidths=0.15 if view == "full" else 0.3, rasterized=True))
            for j in (2, 3):
                a[j].set_axis_off()
            a[2].text(1.03, 0.5, "no grid projection:\nthe patch GNN encodes the mesh points\nof each leaf directly "
                                 f"(<= {r['n_max']} points/token,\n23.08 bits/token, same quantizer as 2D Phaedra)",
                      transform=a[2].transAxes, ha="center", va="center", fontsize=9, in_layout=False)
            titles = [f"(a) truth at {m['n_points']:,} mesh points",
                      f"(b) GNN tokens = {r['tokens']:,} quadtree leaves\n(outlined over the truth)",
                      "", "",
                      f"(e) GNN (quantized) recon at the points\ntotal {r['total']:.2f}%",
                      f"(f) |(e) - truth| at the points: {r['total']:.2f}%"]
        a[4].tripcolor(tri, R["rec"], shading="gouraud", rasterized=True, **vkw)
        a[5].tripcolor(tri, _efloor(R["err"]), shading="gouraud", rasterized=True, **ekw)
        for j in range(6):
            a[j].set_xlim(win[0], win[1]); a[j].set_ylim(win[2], win[3]); a[j].set_aspect("equal")
            a[j].set_xticks([]); a[j].set_yticks([])
            a[j].set_title(titles[j], fontsize=8.5)
            if R["kind"] == "gnn" and j in (2, 3):
                continue
            err_panel = j in (3, 5)
            a[j].add_patch(Polygon(BODY, closed=True, fill=False, ec="cyan" if err_panel else "k",
                                   lw=1.0 if err_panel else 0.7))
            if R["tiles"] and j in (1, 2, 3, 5):
                for q in range(1, t["kx"]):
                    a[j].axvline(lo[0] + ext[0] * q / t["kx"], color="tab:green", lw=0.6)
                for q in range(1, t["ky"]):
                    a[j].axhline(lo[1] + ext[1] * q / t["ky"], color="tab:green", lw=0.6)
        if view == "full":
            a[0].add_patch(Rectangle((NEAR_BODY[0], NEAR_BODY[2]), NEAR_BODY[1] - NEAR_BODY[0],
                                     NEAR_BODY[3] - NEAR_BODY[2], fill=False, ec="k", lw=0.8, ls="--"))
        a[0].set_ylabel(R["label"], fontsize=9)
    fig.colorbar(ScalarMappable(Normalize(vmin, vmax), "RdBu_r"), ax=ax.ravel().tolist(), shrink=0.6, pad=0.005,
                 aspect=35, extend="both").set_label(f"{field} (0.5-99.5 percentile in view)", fontsize=9)
    fig.colorbar(ScalarMappable(enorm, "magma"), ax=ax.ravel().tolist(), shrink=0.6, pad=0.005, aspect=35,
                 extend="both").set_label(f"|err| {field} (log, shared by all error panels)", fontsize=9)
    where = ("whole domain (dashed box = near-body window)" if view == "full"
             else f"near-body window x{list(NEAR_BODY[:2])} y{list(NEAR_BODY[2:])}")
    gline = f"    GNN n_max {g['n_max']} ({g['tokens']:,} tokens): total {g['total']:.2f}%" if g and "g_rec" in A else ""
    fig.suptitle(
        f"CEU Cone, test item {m['item']} ({m['describe'].split(' (')[0]}, {m['n_points']:,} merged nodes), {field}: "
        f"native 2D Phaedra through a grid projection -- {where}\n"
        f"single grid: interp-only {s['interp_only']:.2f}% | tokenizer on grid {s['tok_grid']:.2f}% | total {s['total']:.2f}%    "
        f"tiled: interp-only {t['interp_only']:.2f}% | tokenizer on grid {t['tok_grid']:.2f}% | total {t['total']:.2f}%"
        f"{gline}    (rel-L1, physical units, this item only)\n"
        f"mesh h near body = {h:.4f} (median NN distance within {H_RADIUS} of the cone, outlined). Value colours shared by "
        f"all panels; error colours: one log scale ({E_DECADES} decades) shared by all error panels. Grid pixels are "
        f"centred on the grid nodes.\nGrey = no data: inside the cone (grid nodes there are masked: Delaunay-bridged on "
        f"the single grid, mostly nearest-neighbour fill on the {len(t.get('tiles_cutting_body', {})) or 4} tiles that cut "
        f"the cone), or between tile grids (each tile's grid spans only its own points' bounding box; no points lie there). "
        f"Green lines = tile boundaries.",
        fontsize=10)
    path = out / f"cone_grid_projection_{field}{'' if view == 'full' else '_nearbody'}.png"
    fig.savefig(path, dpi=110, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    print(f"wrote {path} (error scale {enorm.vmin:.2e} .. {enorm.vmax:.3f})", flush=True)
    return str(path)


# ------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--field", nargs="+", default=["rho"])
    ap.add_argument("--item", type=int, default=639, help="test item (default: last of the 8 evaluated)")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "renders" / "tok_pointclouds"))
    ap.add_argument("--cache-dir", default=str(Path(os.environ.get("SCRATCH", "/tmp")) / "ariadne" / "cone_grid_projection"))
    ap.add_argument("--replot", action="store_true", help="redraw from the cache, no model")
    ap.add_argument("--device", default=None)
    ap.add_argument("--gnn-ckpt", default=GNN_CKPT, help="patch-GNN tokenizer for the third row ('' to skip)")
    args = ap.parse_args()
    out, cache = Path(args.out), Path(args.cache_dir)
    out.mkdir(parents=True, exist_ok=True); cache.mkdir(parents=True, exist_ok=True)
    handle = src = stats = model = dev = None
    if not args.replot:
        import torch
        dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        t0 = time.time()
        handle = p2d.load_phaedra2d(dev)
        print(f"[load] Phaedra_AE_FSQ_4x4 on {dev} in {time.time() - t0:.0f}s: {handle.load_info}", flush=True)
        if args.gnn_ckpt:
            model = E.load_tok(args.gnn_ckpt, dev)
            print(f"[load] patch-GNN tokenizer {args.gnn_ckpt}", flush=True)
        src = make_source("cone")
        stats = field_stats(src)
    tri = None
    for field in args.field:
        cf = cache / f"cone_item{args.item}_{field}.npz"
        if args.replot:
            z = np.load(cf, allow_pickle=False)
            meta = json.loads(str(z["meta"])); A = {k: z[k] for k in z.files if k != "meta"}
        else:
            meta, A = compute(field, args.item, handle, src, stats, model, dev)
            if meta["gnn"]:
                meta["gnn"]["ckpt"] = args.gnn_ckpt
            np.savez_compressed(cf, meta=json.dumps(meta), **A)
        report(meta)
        if tri is None:
            tri = mtri.Triangulation(A["pts"][:, 0], A["pts"][:, 1])
        meta["figures"] = [render(meta, A, tri, v, out) for v in ("full", "nearbody")]
        (out / f"cone_grid_projection_{field}.json").write_text(json.dumps(meta, indent=1))
        print("wrote", out / f"cone_grid_projection_{field}.json", flush=True)


if __name__ == "__main__":
    main()
