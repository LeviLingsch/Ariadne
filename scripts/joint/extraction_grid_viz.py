#!/usr/bin/env python
"""The extraction lattice of the signed level-set decode, drawn (21 Oct 2026): why thin parts are missed.

levelset_codec.decode_signed evaluates the decoded field on a node lattice per leaf (spacing <= grid * s, at most
cap / grid cells per axis) and puts a surface vertex on every lattice edge whose two nodes have opposite signs. A wall
thinner than a cell can fall between two nodes of the same sign and is then never found, even with the exact field.

decode (GPU job): one item (seeded rotation and leaves as levelset_mesh_eval.py). The leaf of the first --nmax tree
that holds the most surface the exact field misses at grid 1 is the focus; the slice is the lattice plane of each
row's leaf nearest the focus point, normal to the lattice axis most aligned with the part's local direction (PCA of
the leaf's points). Rows: the exact signed mesh field, then --model at each --nmax (the leaf that holds the focus
point); columns: --grid. Per panel: the row's field on a fine grid of the plane, the exact field (true section), and
the lattice nodes of the plane.
render (login node, VTK): <fig>/extraction_grid_<dataset>_<item>.png (3D context + the slices).

  JOINT_REGISTRY=ariadne/joint/registry_new_shapes.yaml python scripts/joint/extraction_grid_viz.py decode \
      --item abc:214 --model $AE/Ariadne_lsft_mesh_signed/ckpt_final.pt --nmax 32,16,8 --out <dir>
  python scripts/joint/extraction_grid_viz.py render --item abc:214 --out <dir> --fig renders/mesh_target
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))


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


def lattice_m(half, sbar, grid, cap):
    return int(np.clip(np.ceil(2 * half / (grid * sbar)), 2, int(round(cap / grid))))


def plane_points(c, h, ax, z, g1):
    """Points of the plane x_ax = z over the leaf's (u, v) = the other two axes at local coordinates g1 x g1."""
    a1, a2 = [d for d in range(3) if d != ax]
    U, V = np.meshgrid(g1, g1, indexing="ij")
    Y = np.empty((U.size, 3))
    Y[:, ax], Y[:, a1], Y[:, a2] = z, c[a1] + h * U.ravel(), c[a2] + h * V.ravel()
    return Y


def decode(a):
    import torch
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation
    from ariadne.joint.format import JointDataset
    from ariadne.joint.patch_cache import build_patch_cache
    from ariadne.joint.registry import load_registry
    EV = load_module("levelset_shapes_eval", HERE / "levelset_shapes_eval.py")
    MF = load_module("mesh_field", HERE / "mesh_field.py")
    LC, LS, GC = EV.LC, EV.LS, EV.GC
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = a.device if torch.cuda.is_available() else "cpu"
    coder = GC.Coder(a.model, dev)
    name, i = a.item.split(":")
    i = int(i)
    ds = JointDataset(name)
    patch = load_registry()[name].get("patch") or {}
    bd, md, kn = patch.get("base_div", 8), patch.get("max_depth", 12), patch.get("knn", 12)
    member = int(ds.item("test", i)["member"])
    it = LC.Item(ds, "test", i, bd, nearest_side=True, field_k=2)
    R = Rotation.random(random_state=zlib.crc32(f"{name}_{i}_{a.seed}".encode())).as_matrix()
    EV.rotate_item(it, R, True, 2)
    mesh_s = MF.MeshField.from_npz(Path(a.meshes) / name / f"{member}.npz", it.sbar, True, R=R, workers=-1)
    it.field = mesh_s
    s, P = it.sbar, it.P
    nmaxes = [int(x) for x in a.nmax.split(",")]
    grids = [float(x) for x in a.grid.split(",")]
    lcs, owns = {}, {}
    for nm in nmaxes:
        lcs[nm] = build_patch_cache(P, (nm,), bd, md, kn, key=f"eval_{name}_{i}")[(nm, 0)]
        _, _, owns[nm], two = LS.leaf_info(lcs[nm], it.N, len(P), 70.0)
        if nm == nmaxes[0]:
            two0 = two
    # focus: the leaf of the first tree with the most surface the exact field misses at grid 1
    nm0, lc0 = nmaxes[0], lcs[nmaxes[0]]
    _, X = LC.evaluate_item(it, lc0, "signed", a.k, None, two0[owns[nm0]], cap=a.cap, grid=1.0)
    missed = cKDTree(X).query(P)[0] > s if len(X) else np.ones(len(P), bool)
    L0 = int(np.bincount(owns[nm0][missed], minlength=len(lc0.center)).argmax()) if missed.any() else 0
    pts = P[owns[nm0] == L0]
    w, v = np.linalg.eigh(np.cov((pts - pts.mean(0)).T))
    axis_dir = v[:, -1]
    ax = int(np.argmax(np.abs(axis_dir)))
    sel = missed & (owns[nm0] == L0)
    cand = P[sel] if sel.any() else pts
    p0 = cand[np.argmin(np.abs(cand[:, ax] - np.median(pts[:, ax])))]
    j0 = int(np.argmin(np.linalg.norm(P - p0, axis=1)))
    log(f"{name} {i}: sbar {s:.4g}, focus leaf {L0} of n{nm0} ({sel.sum()} of {len(pts)} points missed by the exact "
        f"field at grid 1), part direction {np.round(axis_dir, 2)}, slice normal axis {ax}")
    z = dict(mesh_V=mesh_s.V.astype(np.float32), mesh_F=mesh_s.F.astype(np.int32), P=P.astype(np.float32),
             missed=missed)
    rows = [("exact", nm0)] + [("model", nm) for nm in nmaxes]
    meta = dict(dataset=name, item=i, member=member, tag=ds.item("test", i)["tag"], sbar=s, n_points=int(len(P)),
                ax=ax, p0=p0.tolist(), focus_leaf=L0, focus_nmax=nm0, grids=grids, rows=[], cap=a.cap,
                model=a.model, part_dir=axis_dir.tolist())
    flds = {}
    for r, (kind, nm) in enumerate(rows):
        lc = lcs[nm]
        L = int(owns[nm][j0])
        c, h = np.asarray(lc.center, np.float64)[L], float(np.asarray(lc.half, np.float64)[L])
        if kind == "model" and nm not in flds:
            flds[nm] = LC.AsField(it, lc, "signed", a.k, coder)
        fn = (lambda Y: mesh_s(Y)[0]) if kind == "exact" else (lambda Y, f_=flds.get(nm), L_=L: f_(Y, np.full(len(Y), L_)))
        row = dict(kind=kind, nmax=nm, leaf=L, center=c.tolist(), half=h, panels=[])
        for g in grids:
            m = lattice_m(h, s, g, a.cap)
            g1 = np.linspace(-1 - LC.CLIP, 1 + LC.CLIP, m + 1)
            k0 = int(np.argmin(np.abs(c[ax] + h * g1 - p0[ax])))
            zp = c[ax] + h * g1[k0]
            nodes = fn(plane_points(c, h, ax, zp, g1)).reshape(m + 1, m + 1)
            gf = np.linspace(-1 - LC.CLIP, 1 + LC.CLIP, a.fine)
            Yf = plane_points(c, h, ax, zp, gf)
            bg = fn(Yf).reshape(a.fine, a.fine)
            ex = bg if kind == "exact" else mesh_s(Yf)[0].reshape(a.fine, a.fine)
            key = f"r{r}_g{g:g}"
            z[f"{key}_nodes"], z[f"{key}_bg"], z[f"{key}_ex"] = (nodes / s).astype(np.float32), (bg / s).astype(
                np.float32), (ex / s).astype(np.float32)
            row["panels"].append(dict(grid=g, m=m, z=zp, key=key, cell=2 * h / m / s))
            log(f"  row {kind} n{nm} leaf {L} (half {h / s:.1f} s), grid {g:g}: lattice {m} cells, plane {k0}, "
                f"{(nodes < 0).sum()} of {nodes.size} nodes inside")
        if r == 0:                                    # 3D context: the focus leaf's whole lattice at grid 1
            m = lattice_m(h, s, 1.0, a.cap)
            g1 = np.linspace(-1 - LC.CLIP, 1 + LC.CLIP, m + 1)
            G = np.stack(np.meshgrid(g1, g1, g1, indexing="ij"), -1).reshape(-1, 3)
            Yn = c + h * G
            z["ctx_nodes"], z["ctx_f"] = Yn.astype(np.float32), (mesh_s(Yn)[0] / s).astype(np.float32)
        meta["rows"].append(row)
    z["leaf_center"] = np.asarray(lc0.center, np.float32)
    z["leaf_half"] = np.asarray(lc0.half, np.float32)
    np.savez(out / f"grid_{name}_{i}.npz", meta=json.dumps(meta), **z)
    log("wrote", out / f"grid_{name}_{i}.npz")


def crop_white(img, pad=6):
    nz = np.argwhere((np.asarray(img)[..., :3] < 250).any(-1))
    if not len(nz):
        return img
    (r0, c0), (r1, c1) = nz.min(0), nz.max(0)
    return img[max(r0 - pad, 0):r1 + pad, max(c0 - pad, 0):c1 + pad]


def box_lines(c, h):
    import pyvista as pv
    return pv.Box(bounds=(c[0] - h, c[0] + h, c[1] - h, c[1] + h, c[2] - h, c[2] + h)).extract_all_edges()


def render(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pyvista as pv
    pv.OFF_SCREEN = True
    name, i = a.item.split(":")
    z = np.load(Path(a.out) / f"grid_{name}_{i}.npz")
    meta = json.loads(str(z["meta"]))
    s, ax = meta["sbar"], meta["ax"]
    a1, a2 = [d for d in range(3) if d != ax]
    rows, grids = meta["rows"], meta["grids"]
    V, F = z["mesh_V"].astype(np.float64), z["mesh_F"].astype(np.int64)
    mesh = pv.PolyData(V, np.hstack([np.full((len(F), 1), 3), F]).ravel())
    r0 = rows[0]
    c0, h0 = np.asarray(r0["center"]), r0["half"]
    zp0 = r0["panels"][0]["z"]

    def shot(zoom_box):
        pl = pv.Plotter(off_screen=True, window_size=(900, 800), border=False)
        pl.set_background("white")
        pl.add_mesh(mesh, color="#b8b8b8", opacity=0.55 if zoom_box else 1.0, smooth_shading=False)
        if zoom_box:
            Yn, fn = z["ctx_nodes"].astype(np.float64), z["ctx_f"]
            pl.add_points(Yn[fn > 0], color="#9a9a9a", point_size=4, render_points_as_spheres=True, opacity=0.35)
            if (fn < 0).any():
                pl.add_points(Yn[fn < 0], color="#1f4e9c", point_size=11, render_points_as_spheres=True)
            pl.add_mesh(box_lines(c0, h0), color="#d62728", line_width=3)
        else:
            C, H = z["leaf_center"].astype(np.float64), z["leaf_half"].astype(np.float64)
            for c, h in zip(C, H):
                pl.add_mesh(box_lines(c, h), color="#cfcfcf", line_width=1)
            pl.add_mesh(box_lines(c0, h0), color="#d62728", line_width=4)
        b = np.array([c0 - 1.3 * h0, c0 + 1.3 * h0])
        pc = c0.copy()
        pc[ax] = zp0
        nrm = np.zeros(3)
        nrm[ax] = 1
        pl.add_mesh(pv.Plane(center=pc, direction=nrm, i_size=2.2 * h0, j_size=2.2 * h0), color="#ff9900", opacity=0.35)
        if zoom_box:
            pl.reset_camera(bounds=(b[0, 0], b[1, 0], b[0, 1], b[1, 1], b[0, 2], b[1, 2]))
        pl.view_vector(np.array([1.0, 0.7, 0.5]))
        if zoom_box:
            pl.reset_camera(bounds=(b[0, 0], b[1, 0], b[0, 1], b[1, 1], b[0, 2], b[1, 2]))
            pl.camera.zoom(1.1)
        img = pl.screenshot(return_img=True)
        pl.close()
        return img

    nr, nc = len(rows), len(grids)
    fig = plt.figure(figsize=(4.3 * max(nc, 2) + 0.6, 4.6 + 4.1 * nr), dpi=130)
    gs = fig.add_gridspec(nr + 1, nc, height_ratios=[1.0] + [1] * nr, hspace=0.32, wspace=0.12)
    top = gs[0, :].subgridspec(1, 2, wspace=0.02)
    for k, (zb, tt) in enumerate([(False, f"the part with its {len(z['leaf_center'])} leaves (<= "
                                          f"{meta['focus_nmax']} points each)\nred = the focus leaf, orange = the slice"),
                                  (True, "the focus leaf's extraction lattice at grid 1\n(blue = node inside the part, "
                                         "grey = outside)")]):
        axm = fig.add_subplot(top[0, k])
        axm.imshow(crop_white(shot(zb)))
        axm.axis("off")
        axm.set_title(tt, fontsize=9)
    lab = {"exact": "exact signed mesh distance", "model": "model (signed mesh target)"}
    im = None
    for r, row in enumerate(rows):
        c, h = np.asarray(row["center"]), row["half"]
        for k, pn in enumerate(row["panels"]):
            axp = fig.add_subplot(gs[r + 1, k])
            nodes, bg, ex = z[f"{pn['key']}_nodes"], z[f"{pn['key']}_bg"], z[f"{pn['key']}_ex"]
            m = pn["m"]
            g1 = np.linspace(-1, 1, m + 1) * h / s
            ext = [-h / s, h / s, -h / s, h / s]
            im = axp.imshow(bg.T, origin="lower", extent=ext, cmap="RdBu_r", vmin=-a.vlim, vmax=a.vlim,
                            interpolation="bilinear")
            gf = np.linspace(-1, 1, bg.shape[0]) * h / s
            if (ex < 0).any() and (ex > 0).any():
                axp.contour(gf, gf, ex.T, [0], colors="k", linewidths=1.6)
            if row["kind"] == "model" and (bg < 0).any() and (bg > 0).any():
                axp.contour(gf, gf, bg.T, [0], colors="#e7298a", linewidths=1.4, linestyles="--")
            U, Vv = np.meshgrid(g1, g1, indexing="ij")
            for ln in g1:
                axp.axvline(ln, color="0.55", lw=0.3, zorder=1)
                axp.axhline(ln, color="0.55", lw=0.3, zorder=1)
            ins = nodes < 0
            ms = max(2.0, 26.0 / m)
            axp.plot(U[~ins], Vv[~ins], "o", ms=ms * 0.55, mfc="none", mec="0.35", mew=0.5, zorder=2)
            axp.plot(U[ins], Vv[ins], "o", ms=ms, mfc="#1f4e9c", mec="white", mew=0.5, zorder=3)
            xs = []                                    # in-plane lattice edges with a sign change -> MC vertices
            for d in range(2):
                f0 = nodes[:-1, :] if d == 0 else nodes[:, :-1]
                f1 = nodes[1:, :] if d == 0 else nodes[:, 1:]
                cr = (f0 > 0) != (f1 > 0)
                t = f0[cr] / (f0[cr] - f1[cr])
                ii, jj = np.nonzero(cr)
                if d == 0:
                    xs.append(np.stack([g1[ii] + t * (g1[ii + 1] - g1[ii]), g1[jj]], 1))
                else:
                    xs.append(np.stack([g1[ii], g1[jj] + t * (g1[jj + 1] - g1[jj])], 1))
            xs = np.concatenate(xs) if xs else np.zeros((0, 2))
            if len(xs):
                axp.plot(xs[:, 0], xs[:, 1], "x", color="#ff7f00", ms=max(3.0, ms * 0.9), mew=1.4, zorder=4)
            axp.set_xlim(ext[0], ext[1])
            axp.set_ylim(ext[2], ext[3])
            axp.set_aspect("equal")
            axp.tick_params(labelsize=7)
            if k == 0:
                axp.set_ylabel(f"{lab[row['kind']]}\nleaf <= {row['nmax']} points (side {2 * h / s:.1f} s)\n"
                               f"axis {'xyz'[a2]} (spacings)", fontsize=8.5)
            if r == nr - 1:
                axp.set_xlabel(f"axis {'xyz'[a1]} (spacings)", fontsize=8)
            axp.set_title(f"grid {pn['grid']:g} s: {m} cells per axis (cell {pn['cell']:.2f} s)\n"
                          f"{int(ins.sum())} nodes inside, {len(xs)} vertices in this plane", fontsize=8.5)
    cax = fig.add_axes([0.92, 0.08, 0.012, 0.25])
    fig.colorbar(im, cax=cax, label="field / spacing (blue = inside)")
    fig.suptitle(f"{meta['dataset'].upper()} {meta['item']} ({meta['tag']}): the decode's extraction lattice on a "
                 f"slice normal to {'xyz'[ax]} through a thin part\nBlack = true section (exact signed distance = 0); "
                 f"pink dashed = model's zero level; filled dots = lattice nodes inside, hollow = outside;\norange x = a "
                 f"vertex (sign change between two neighbouring nodes). A part thinner than a cell can sit between "
                 f"same-sign nodes and is then not found.", fontsize=9.5, y=0.995)
    p = Path(a.fig) / f"extraction_grid_{name}_{i}.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    log("wrote", p)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["decode", "render"])
    ap.add_argument("--item", default="abc:214")
    ap.add_argument("--model", default="/path/to/work/ariadne/AE/Ariadne_lsft_mesh_signed/ckpt_final.pt")
    ap.add_argument("--meshes", default="/path/to/scratch/ariadne/shapes/meshes")
    ap.add_argument("--nmax", default="32,16,8")
    ap.add_argument("--grid", default="1,0.5,0.25")
    ap.add_argument("--cap", type=int, default=24)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--fine", type=int, default=240, help="background samples per axis of a slice")
    ap.add_argument("--vlim", type=float, default=2.0, help="colour range of the field (spacings)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="/path/to/scratch/ariadne/levelset_mesh/grid_viz")
    ap.add_argument("--fig", default="renders/mesh_target")
    a = ap.parse_args()
    decode(a) if a.mode == "decode" else render(a)


if __name__ == "__main__":
    main()
