#!/usr/bin/env python
"""Zero-shot quick look: continuous patch GNNs on datasets they never saw.

Datasets (one item each):
  riemann  CEU_2D_RiemannCurvedLowRes, rho, 128^2 grid       -> 2x2 cells
  cone     CEU_2D_Cone, rho, adaptive unstructured 2D mesh    -> quadtree cells, <= 4 points
  crm      NASA-CRM, pressure coefficient, 3D surface cloud   -> octree cells,   <= 8 points

2D cells are EXTRUDED to z = +/-0.5 (each point duplicated), so a full 2x2 cell becomes
exactly the 2^3 cube configuration the shear-trained GNN was trained on; one copy of the
reconstruction is kept. Cells are adaptive: any cell holding more than n_max points is
split (quadtree / octree) until it fits, so every patch fits the 9-channel latent and no
point is dropped.

Continuous models only (no quantization): this is a transfer quick look, not a tokenizer
benchmark. Both models are PatchGNNAE, latent 9, meanstd -- the per-patch normalisation
makes them indifferent to each dataset's global scale.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import torch

from ariadne.model.patch_gnn_ae import PatchGNNAE


def load_ae(path, dev):
    ck = torch.load(path, map_location=dev)
    c = ck["config"]
    m = PatchGNNAE(latent_dim=c["latent_dim"], norm_mode=c["norm_mode"], d=c["d"], n_layers=c["layers"],
                   dec_width=c["dec_width"], dec_layers=c["dec_layers"], knn=c.get("knn")).to(dev)
    m.load_state_dict(ck["model"]); m.eval()
    return m


def build_cells(points, n_max, base_div=32, max_depth=12):
    """Adaptive quadtree/octree leaves. Returns list of (point_idx array, center, half)."""
    dim = points.shape[1]
    lo = points.min(0); hi = points.max(0)
    ext = float((hi - lo).max()) * (1 + 1e-9) + 1e-12
    h0 = ext / base_div
    leaves = []
    active = np.arange(len(points))
    for L in range(max_depth + 1):
        if active.size == 0:
            break
        h = h0 / 2 ** L
        k = np.floor((points[active] - lo) / h).astype(np.int64)
        keys, inv, cnt = np.unique(k, axis=0, return_inverse=True, return_counts=True)
        inv = inv.ravel()
        fits = cnt[inv] <= n_max
        last = L == max_depth
        order = np.argsort(inv, kind="stable")
        bounds = np.concatenate([[0], np.cumsum(cnt)])
        for c in range(len(keys)):
            if cnt[c] <= n_max or last:
                idx = active[order[bounds[c]:bounds[c + 1]]]
                center = lo + (keys[c] + 0.5) * h
                for s in range(0, len(idx), n_max):          # overflow at max depth: chunk, never drop
                    leaves.append((idx[s:s + n_max], center, h / 2))
        active = active[~fits] if not last else np.array([], dtype=np.int64)
    return leaves


@torch.no_grad()
def run_cells(model, points, vals, leaves, dim, extrude, dev, chunk=8192):
    n_in = 4 if (dim == 2 and extrude) else None
    N = max(len(l[0]) for l in leaves) * (2 if (dim == 2 and extrude) else 1)
    out = np.empty_like(vals)
    for s in range(0, len(leaves), chunk):
        batch = leaves[s:s + chunk]
        B = len(batch)
        pos = np.zeros((B, N, 3), np.float32); val = np.zeros((B, N), np.float32)
        mask = np.zeros((B, N), bool)
        for b, (idx, c, half) in enumerate(batch):
            loc = (points[idx] - c) / half
            n = len(idx)
            if dim == 2 and extrude:
                pos[b, :n, :2] = loc; pos[b, :n, 2] = -0.5
                pos[b, n:2 * n, :2] = loc; pos[b, n:2 * n, 2] = 0.5
                val[b, :n] = vals[idx]; val[b, n:2 * n] = vals[idx]
                mask[b, :2 * n] = True
            else:
                pos[b, :n, :dim] = loc; val[b, :n] = vals[idx]; mask[b, :n] = True
        P = torch.from_numpy(pos).to(dev); V = torch.from_numpy(val).to(dev); M = torch.from_numpy(mask).to(dev)
        lat = model.encode(P, V, M)
        rec = model.decode(lat, P).float().cpu().numpy()
        for b, (idx, c, half) in enumerate(batch):
            out[idx] = rec[b, :len(idx)]
    return out


def load_riemann(member=9999, t=20, field="rho"):
    with h5py.File("/path/to/raw_data/synthetic/CEU_2D_RiemannCurvedLowRes.nc", "r", swmr=True) as h:
        g = h[field][member, t].astype(np.float32)
    n = g.shape[0]
    xs = (np.arange(n) + 0.5) / n
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    return np.stack([X.ravel(), Y.ravel()], 1), g.ravel(), g


def load_cone(sample=0, step_in_sample=40, field="rho"):
    p = "/path/to/raw_data/unstruct_data/bluff_unsteady/CEU_2D_Cone.vtkhdf"
    with h5py.File(p, "r") as h:
        V, S = h["VTKHDF"], h["VTKHDF"]["Steps"]
        so = h["SampleOffsets"][:]
        st = int(so[sample]) + step_in_sample
        assert st < int(so[sample + 1]), "step outside this sample"
        po, n = int(S["PointOffsets"][st]), int(V["NumberOfPoints"][st])
        do = int(S["PointDataOffsets"][field][st])
        pts = V["Points"][po:po + n][:, :2].astype(np.float64)
        v = V["PointData"][field][do:do + n].astype(np.float32)
    # merge the ~35% duplicated element-boundary nodes (4th-order Lagrange quads stored per
    # element); keeping them hands the tokenizer near-identical copies and inflates the count
    from ariadne.dataloader.pointcloud_patches import _dedup
    first, inv, cnt = _dedup(pts)
    return pts[first], (np.bincount(inv, weights=v) / cnt).astype(np.float32), st


def load_crm(i=0, split="test", field="PressureCoefficient"):
    d = Path("/path/to/raw_data/unstruct_data/nasa_crm") / split
    f = sorted(d.glob("*.h5"))[i]
    with h5py.File(f, "r") as h:
        pts = np.stack([h["CoordinateX"][:], h["CoordinateY"][:], h["CoordinateZ"][:]], 1).astype(np.float64)
        v = h[field][:].astype(np.float32)
    return pts, v, f.name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="NAME=CKPT")
    ap.add_argument("--out", default="eval_out/zeroshot_pc")
    # cell sizes: defaults are NON-compressive (<= 2-4 points per 9-channel token);
    # --riemann-cell 4 --cone-nmax 16 --crm-nmax 24 gives ~1 channel per value or fewer
    ap.add_argument("--riemann-cell", type=int, default=2)
    ap.add_argument("--cone-nmax", type=int, default=4)
    ap.add_argument("--crm-nmax", type=int, default=8)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    models = [(s.split("=", 1)[0], load_ae(s.split("=", 1)[1], dev)) for s in args.models]

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri

    def z(v):                       # global z-score (the meanstd models are per-patch scale-invariant anyway)
        mu, sd = float(v.mean()), float(v.std()) + 1e-12
        return (v - mu) / sd, mu, sd

    def rl1(a, b):
        return 100 * np.abs(a - b).sum() / np.abs(b).sum()

    # ---------------- RiemannCurved: 2x2 grid cells, extruded ----------------
    pts, v, grid = load_riemann()
    vn, mu, sd = z(v)
    n = grid.shape[0]
    rc = args.riemann_cell
    leaves = []
    for i in range(0, n, rc):
        for j in range(0, n, rc):
            ii = np.array([(i + a) * n + (j + b) for a in range(rc) for b in range(rc)])
            c = np.array([(i + rc / 2) / n, (j + rc / 2) / n]); leaves.append((ii, c, rc / 2 / n))
    recs = {nm: run_cells(m, pts, vn, leaves, 2, True, dev) * sd + mu for nm, m in models}
    print(f"[riemann] {len(leaves)} tokens ({n//rc}x{n//rc}), {rc*rc} values each -> DOF {9/(rc*rc):.3f}")
    fig, ax = plt.subplots(2, 1 + len(models), figsize=(4.2 * (1 + len(models)), 8.2))
    vmin, vmax = np.percentile(grid, [1, 99])
    ax[0, 0].imshow(grid, cmap="RdBu_r", vmin=vmin, vmax=vmax); ax[0, 0].set_title("truth (rho)")
    ax[1, 0].axis("off")
    for k, (nm, r) in enumerate(recs.items()):
        g = r.reshape(n, n); e = rl1(r, v)
        print(f"[riemann] {nm:24s} rel-L1 {e:6.3f}%")
        ax[0, k + 1].imshow(g, cmap="RdBu_r", vmin=vmin, vmax=vmax); ax[0, k + 1].set_title(f"{nm}\nrel-L1 {e:.2f}%")
        ax[1, k + 1].imshow(np.abs(g - grid), cmap="magma"); ax[1, k + 1].set_title("|error|")
    for a in ax.ravel(): a.set_xticks([]); a.set_yticks([])
    fig.suptitle(f"Zero-shot: CEU 2D RiemannCurved (rho), member 9999 t=20 -- {rc}x{rc} cells extruded (DOF {9/(rc*rc):.2f})", fontsize=12)
    fig.tight_layout(); fig.savefig(out / f"zeroshot_riemann{args.tag}.png", dpi=120); plt.close(fig)

    # ---------------- Cone: adaptive unstructured 2D mesh ----------------
    pts, v, st = load_cone()
    vn, mu, sd = z(v)
    leaves = build_cells(pts, n_max=args.cone_nmax, base_div=64)
    counts = np.array([len(l[0]) for l in leaves])
    print(f"[cone] step {st}: {len(pts):,} points -> {len(leaves):,} tokens | points/token "
          f"min {counts.min()} median {np.median(counts):.0f} max {counts.max()} | mean DOF {9*len(leaves)/len(pts):.3f}")
    recs = {nm: run_cells(m, pts, vn, leaves, 2, True, dev) * sd + mu for nm, m in models}
    tri = mtri.Triangulation(pts[:, 0], pts[:, 1])
    win = (-4, 8, -5, 5)
    fig, ax = plt.subplots(2, 1 + len(models), figsize=(4.6 * (1 + len(models)), 7.6))
    vmin, vmax = np.percentile(v, [1, 99.5])
    ax[0, 0].tripcolor(tri, v, cmap="RdBu_r", vmin=vmin, vmax=vmax, shading="gouraud"); ax[0, 0].set_title("truth (rho)")
    ax[1, 0].scatter(pts[:, 0], pts[:, 1], s=0.02, c="k"); ax[1, 0].set_title(f"mesh: {len(pts):,} points")
    for k, (nm, r) in enumerate(recs.items()):
        e = rl1(r, v)
        print(f"[cone] {nm:24s} rel-L1 {e:6.3f}%")
        ax[0, k + 1].tripcolor(tri, r, cmap="RdBu_r", vmin=vmin, vmax=vmax, shading="gouraud")
        ax[0, k + 1].set_title(f"{nm}\nrel-L1 {e:.2f}%")
        ax[1, k + 1].tripcolor(tri, np.abs(r - v), cmap="magma", shading="gouraud"); ax[1, k + 1].set_title("|error|")
    for a in ax.ravel():
        a.set_xlim(win[0], win[1]); a.set_ylim(win[2], win[3]); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
    fig.suptitle(f"Zero-shot: CEU 2D Cone (rho), unstructured adaptive mesh, global step {st} -- quadtree cells <= {args.cone_nmax} points, mean DOF {9*len(leaves)/len(pts):.2f}",
                 fontsize=12)
    fig.tight_layout(); fig.savefig(out / f"zeroshot_cone{args.tag}.png", dpi=120); plt.close(fig)

    # ---------------- NASA-CRM: 3D surface point cloud ----------------
    pts, v, fname = load_crm()
    vn, mu, sd = z(v)
    leaves = build_cells(pts, n_max=args.crm_nmax, base_div=32)
    counts = np.array([len(l[0]) for l in leaves])
    print(f"[crm] {fname}: {len(pts):,} points -> {len(leaves):,} tokens | points/token "
          f"min {counts.min()} median {np.median(counts):.0f} max {counts.max()} | mean DOF {9*len(leaves)/len(pts):.3f}")
    recs = {nm: run_cells(m, pts, vn, leaves, 3, False, dev) * sd + mu for nm, m in models}
    for nm, r in recs.items():
        print(f"[crm] {nm:24s} rel-L1 {rl1(r, v):6.3f}%")
    import pyvista as pv
    pv.OFF_SCREEN = True
    pv.global_theme.background = "white"; pv.global_theme.font.color = "black"
    cols = [("truth (Cp)", v)] + [(f"{nm}\nrel-L1 {rl1(r, v):.2f}%", r) for nm, r in recs.items()]
    cols += [(f"|error| {nm}", np.abs(r - v)) for nm, r in recs.items()]
    clim = tuple(np.percentile(v, [1, 99]))
    pl = pv.Plotter(off_screen=True, shape=(1, len(cols)), window_size=(520 * len(cols), 560), border=False)
    cloud = pv.PolyData(pts.astype(np.float32))
    for c, (title, arr) in enumerate(cols):
        pl.subplot(0, c)
        cc = cloud.copy(); cc["f"] = arr.astype(np.float32)
        err = title.startswith("|error|")
        pl.add_mesh(cc, scalars="f", cmap="magma" if err else "RdBu_r",
                    clim=(0, float(np.percentile(arr, 99))) if err else clim,
                    point_size=2.0, render_points_as_spheres=False, show_scalar_bar=(c == 0 or err),
                    scalar_bar_args=dict(title="Cp" if not err else "|err|", vertical=True, position_x=0.85))
        pl.add_text(title, position="upper_edge", font_size=10)
        pl.view_isometric(); pl.camera.zoom(1.3)
    pl.link_views()
    pl.screenshot(str(out / f"zeroshot_crm{args.tag}.png")); pl.close()
    print("wrote", out)


if __name__ == "__main__":
    main()
