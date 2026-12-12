#!/usr/bin/env python
"""Surface renders of the shape-corpus level-set fine-tunes (19 Oct 2026): DrivAerML test car 0 (whole car + close-ups
of its thin parts) and shape-corpus test items, the exact field and each model side by side.

Two steps (VTK renders only on the login node, the decode needs a GPU):
  decode  one model (or the exact field) on the given test items, exactly as levelset_shapes_eval.py decodes them
          (same items, same seeded rotation of the shape corpus, same leaves; the n_max row is checked against the
          eval's stored row when it exists), then the deviation field of the decoded points over the true surface
          (geometry_surface_render.deviations: signed normal distance of every decoded point to its nearest true point's
          tangent plane, interpolated piecewise-linearly over the true surface in the n64 charts). The first job to
          reach an item also stores its true surface (points, normals, triangulation from the same charts, the
          thin-part mask). Shape-corpus items are stored rotated back to their own frame (deviations are invariant).
  render  per figure, column 1 = the true surface with the thin-part leaves (normals more than 70 deg from the leaf
          mean, i.e. two skins or a knife edge in one leaf; the eval's "two-sided" leaves) in orange, then one column
          per model:
          car figure: the decoded surface samples themselves (decode stores them), coloured by |e| = distance to the
          nearest true point's tangent plane (the accuracy metric), stray samples (more than 3 spacings from every
          true point, outside the accuracy metric) in red; rows = an oblique overview, the underbody and close-ups
          (--car-regions; each cropped to a ball so nothing in front hides it). The surface-interpolated deviation
          of the shapes figure is not used on the car: stray samples there (7% of true points read more than 3
          spacings even for the exact field) paint whole patches;
          shapes figure: one row per item, oblique view, each model's surface = true surface + 1 x the deviation
          field (geometry_surface_render.deviations), coloured by the signed deviation in median point spacings (red:
          decoded surface outside the true one, blue: inside).

  decode: JOINT_REGISTRY=ariadne/joint/registry_new_shapes.yaml python scripts/joint/levelset_shapes_render.py decode \
              --items drivaerml_surf:0,abc:457 --model cfd=$AE/Ariadne_lsft_sdn3_k2_symthin/ckpt_final.pt \
              --field-k 2 --nearest-side --cache $SCRATCH/ariadne/levelset_shapes/render
          (--model exact: the exact field)
  render: python scripts/joint/levelset_shapes_render.py render --car drivaerml_surf:0 --shapes abc:457,gso:83 \
              --cache $SCRATCH/ariadne/levelset_shapes/render --out renders/levelset_shapes
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

LABEL = {"exact": "exact field (floor)", "cfd": "CFD only (SW + DN)", "mix": "CFD + shapes", "only": "shapes only"}
NAME = {"abc": "ABC", "thingi10k": "Thingi10K", "gso": "GSO", "drivaerml_surf": "DrivAerML"}
S = Path(os.environ.get("SCRATCH", "/path/to/scratch")) / "ariadne/levelset_shapes"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_module(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def save_atomic(path, **arrays):
    tmp = path.with_name(f"{path.stem}.tmp{os.getpid()}.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


# ── decode ───────────────────────────────────────────────────────────────────────────────────────────────────────────
def decode(a):
    import torch
    from scipy.spatial.transform import Rotation
    from ariadne.joint.format import JointDataset
    from ariadne.joint.patch_cache import build_patch_cache
    from ariadne.joint.registry import load_registry
    EV = load_module("levelset_shapes_eval", HERE / "levelset_shapes_eval.py")
    GSR = load_module("geometry_surface_render", HERE / "geometry_surface_render.py")
    LC, LS, GC = EV.LC, EV.LS, EV.GC
    cache = Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    lab, ck = a.model.split("=", 1) if "=" in a.model else (a.model, None)
    coder = None
    if ck:
        coder = GC.Coder(ck, a.device if torch.cuda.is_available() else "cpu")
        log(f"model {lab}: {ck} (step {coder.step})")
    reg = load_registry()
    for spec in a.items.split(","):
        name, i = spec.split(":")
        i = int(i)
        f = cache / f"{name}_{i}_{lab}.npz"
        if f.exists():
            continue
        t0 = time.time()
        ds, e = JointDataset(name), reg[name]
        patch = e.get("patch") or {}
        shape = bool((e.get("special") or {}).get("geometry_only"))
        it = LC.Item(ds, "test", i, patch.get("base_div", 8), nearest_side=a.nearest_side, field_k=a.field_k)
        R = np.eye(3)
        if shape:                                   # levelset_shapes_eval.py's rotation of this item
            R = Rotation.random(random_state=zlib.crc32(f"{name}_{i}_{a.seed}".encode())).as_matrix()
            EV.rotate_item(it, R, a.nearest_side, a.field_k)
            lcs = build_patch_cache(it.P, (a.nmax, 64), patch.get("base_div", 8), patch.get("max_depth", 12),
                                    patch.get("knn", 12), key=f"eval_{name}_{i}")
            lc, lc64 = lcs[(a.nmax, 0)], lcs[(64, 0)]
        else:
            lc, lc64 = ds.cache("test", i, a.nmax, 0), ds.cache("test", i, 64, 0)
        _, _, own, two = LS.leaf_info(lc, it.N, len(it.P), 70.0)
        row, X = LC.evaluate_item(it, lc, "signed", a.k, coder, two[own])
        row.update(label=lab, n_max=a.nmax, ckpt=ck)
        ev = S / ("corpus" if shape else "dml") / lab / f"{name}_{i}.json"
        ref = None
        if ev.exists():
            ref = next((r for r in json.loads(ev.read_text())["rows"] if r["n_max"] == a.nmax), None)
        log(f"{name} {i} {lab}: n{a.nmax} acc {row['accuracy']['mean']:.4f} (eval "
            f"{'-' if ref is None else format(ref['accuracy']['mean'], '.4f')}), {row['bits_per_point']:.3f} b/pt, "
            f"{len(X):,} decoded points, {time.time() - t0:.0f} s")
        ch = GSR.charts(it.P, it.N, lc64)
        delta, how = GSR.deviations(it.P, it.N, lc64, ch, X)
        truth = cache / f"{name}_{i}_truth.npz"
        if not truth.exists():
            T = GSR.triangulate(it.P, it.N, lc64, ch, it.sbar)
            save_atomic(truth, P=(it.P @ R).astype(np.float32), N=(it.N @ R).astype(np.float32), T=T.astype(np.int32),
                        thin=two[own], own=own.astype(np.int32), sbar=it.sbar, R=R,
                        tag=ds.item("test", i)["tag"])
            log(f"  truth: {len(it.P):,} points, {len(T):,} triangles")
        save_atomic(f, delta=(delta / it.sbar).astype(np.float32), how=how, row=json.dumps(row),
                    X=(X @ R).astype(np.float32))
        log(f"  deviation: mean |delta| {np.nanmean(np.abs(delta)) / it.sbar:.3f} spacings, "
            f"{100 * (how == 2).mean():.1f}% nearest-foot, {time.time() - t0:.0f} s total")
    log("done")


# ── render ───────────────────────────────────────────────────────────────────────────────────────────────────────────
def load(cache, name, i, labels):
    t = np.load(cache / f"{name}_{i}_truth.npz")
    tr = {k: t[k] for k in t.files}
    cols = {}
    for lab in labels:
        f = cache / f"{name}_{i}_{lab}.npz"
        if f.exists():
            z = np.load(f)
            cols[lab] = (z["delta"].astype(np.float64), json.loads(str(z["row"])),
                         z["X"].astype(np.float64) if "X" in z.files else None)
    return tr, cols


def mesh(P, N, T, **scalars):
    """pyvista PolyData of the triangulation with area-weighted vertex normals (wound along N) + point scalars."""
    import pyvista as pv
    faces = np.hstack([np.full((len(T), 1), 3, np.int64), T]).ravel()
    m = pv.PolyData(P, faces)
    fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    vn = np.zeros_like(P)
    for c in range(3):
        np.add.at(vn, T[:, c], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-300)
    m.point_data["Normals"] = vn
    m.point_data.active_normals_name = "Normals"
    for k, v in scalars.items():
        m[k] = v
    return m


def crop(P, T, c, r):
    """triangles with every vertex within r of c, reindexed -> (keep point ids, T')."""
    inside = np.linalg.norm(P - c, axis=1) <= r
    T = T[inside[T].all(1)]
    ids = np.unique(T)
    remap = np.full(len(P), -1, np.int64)
    remap[ids] = np.arange(len(ids))
    return ids, remap[T]


def snap(m, scalars, cmap, clim, cam, px):
    import pyvista as pv
    pv.OFF_SCREEN = True
    pl = pv.Plotter(off_screen=True, window_size=px, border=False)
    pl.set_background("white")
    pl.add_mesh(m, scalars=scalars, cmap=cmap, clim=clim, show_scalar_bar=False, smooth_shading=False,
                interpolation="phong", specular=0.2, specular_power=20, ambient=0.25)
    pos, focal, up, angle = cam
    pl.camera_position = [tuple(pos), tuple(focal), tuple(up)]
    pl.camera.view_angle = angle
    img = pl.screenshot(return_img=True)
    pl.close()
    return img


PCMAP, STRAY = "viridis", "#e41a1c"


def snap_points(X, e, Xs, clim, cam, px, ps):
    """decoded samples X coloured by |e| (PCMAP), stray samples Xs in red."""
    import pyvista as pv
    pv.OFF_SCREEN = True
    pl = pv.Plotter(off_screen=True, window_size=px, border=False)
    pl.set_background("white")
    if len(X):
        pl.add_points(X, scalars=e, cmap=PCMAP, clim=clim, show_scalar_bar=False, render_points_as_spheres=True,
                      point_size=ps)
    if len(Xs):
        pl.add_points(Xs, color=STRAY, render_points_as_spheres=True, point_size=ps * 1.3)
    pos, focal, up, angle = cam
    pl.camera_position = [tuple(pos), tuple(focal), tuple(up)]
    pl.camera.view_angle = angle
    img = pl.screenshot(return_img=True)
    pl.close()
    return img


def camera(P, d, up, fill=1.0, angle=30.0):
    """camera looking along -d at the centre of P, distance so P's extent across the view fills about `fill`."""
    d = np.asarray(d, np.float64) / np.linalg.norm(d)
    c = 0.5 * (P.min(0) + P.max(0))
    u = np.asarray(up, np.float64)
    u = u - (u @ d) * d
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    Q = P - c
    half = max(np.abs(Q @ u).max(), np.abs(Q @ v).max() / 1.25)          # panels are 5:4
    dist = half / np.tan(np.radians(angle / 2)) / fill + np.abs(Q @ d).max()
    return c + dist * d, c, u, angle


def panel_grid(imgs, row_titles, col_titles, clim, out, title, cell=(3.2, 2.6), cmap="RdBu_r", lo=None,
               cb_label="signed deviation of the decoded surface (median point spacings; red = outside, blue = inside)"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    nr, nc = len(imgs), len(imgs[0])
    fig, axs = plt.subplots(nr, nc, figsize=(cell[0] * nc, cell[1] * nr + 0.9), dpi=150, squeeze=False)
    for r in range(nr):
        for c in range(nc):
            ax = axs[r][c]
            ax.axis("off")
            if imgs[r][c] is not None:
                ax.imshow(imgs[r][c])
            if r == 0 or col_titles[r][c]:
                ax.set_title(col_titles[r][c], fontsize=7.5)
        axs[r][0].text(-0.04, 0.5, row_titles[r], transform=axs[r][0].transAxes, rotation=90, ha="right",
                       va="center", fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0.0, 0.07, 1.0, 0.97))
    cax = fig.add_axes((0.3, 0.045, 0.4, 0.01))
    cb = fig.colorbar(ScalarMappable(Normalize(-clim if lo is None else lo, clim), cmap), cax=cax,
                      orientation="horizontal")
    cb.set_label(cb_label, fontsize=7.5)
    cb.ax.tick_params(labelsize=7)
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    log("wrote", out)


def col_title(lab, row, thin_only=False):
    acc = row["accuracy"]["mean"]
    t = (row.get("two_sided") or {}).get("accuracy")
    s = f"{LABEL.get(lab, lab)}\nacc {acc:.3f}"
    if t is not None:
        s += f", thin {t:.3f}"
    return s


def dense_surface(name, i, P, k=16, chunk=1_000_000):
    """DrivAerML: the full-resolution source surface the item was subsampled from (geometry_codec.dense_pca_normals'
    file; the item's points are checked to be source points) -> (D, normals(j) = unoriented PCA normals of D[j] over
    its k nearest source points, computed lazily)."""
    import h5py
    from scipy.spatial import cKDTree
    from ariadne.joint.format import JointDataset
    from ariadne.joint.registry import load_registry
    tag = JointDataset(name).item("test", i)["tag"]
    path = Path(load_registry()[name]["source"]) / f"{tag}.h5"
    with h5py.File(path, "r") as f:
        D = np.stack([f["geometry/surface_points_" + c][:] for c in "xyz"], 1).astype(np.float64)
    tD = cKDTree(D)
    dd = tD.query(P, workers=8)[0]
    if dd.max() > 1e-6 * float(np.ptp(P, 0).max()):
        raise SystemExit(f"{path}: item points are not source points (max distance {dd.max():.3g})")
    log(f"reference: {path} ({len(D):,} points)")
    Nd, done = np.zeros_like(D), np.zeros(len(D), bool)

    def normals(j):
        u = np.unique(j)
        new = u[~done[u]]
        for a in range(0, len(new), chunk):
            q = new[a:a + chunk]
            nb = tD.query(D[q], k, workers=8)[1]
            X = D[nb] - D[nb].mean(1, keepdims=True)
            Nd[q] = np.linalg.eigh(np.einsum("nki,nkj->nij", X, X))[1][:, :, 0]
        done[new] = True
        return Nd[j]
    return D, normals


def render(a):
    from matplotlib.colors import ListedColormap
    cache, out = Path(a.cache), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    labels = a.labels.split(",")
    thin_cmap = ListedColormap(["#c8c8c8", "#ff8c1a"])
    px = (640, 512)
    if a.car:
        from scipy.spatial import cKDTree
        name, i = a.car.split(":")
        tr, cols = load(cache, name, int(i), labels)
        P, N, T, sb = tr["P"].astype(np.float64), tr["N"].astype(np.float64), tr["T"].astype(np.int64), float(tr["sbar"])
        thin = tr["thin"].astype(bool)
        tree = cKDTree(P)
        ref, RN, dense = P, N, None
        if a.dense:                                 # the full-resolution source surface as the reference
            ref, dense = dense_surface(name, int(i), P)
            tree = cKDTree(ref)
        pts = {}                                    # label -> (decoded points, |e| in spacings, stray mask, row)
        for lab, (_, row, X) in cols.items():
            if X is None:
                log(f"car {lab}: no decoded points stored (decode before X was saved); skipped")
                continue
            dist, j = tree.query(X, workers=8)
            n = RN[j] if dense is None else dense(j)
            e = np.abs(((X - ref[j]) * n).sum(1)) / sb
            pts[lab] = (X, e, dist > 3 * sb, row)
            log(f"car {lab}: {len(X):,} decoded points, mean |e| (within 3 spacings of the reference) "
                f"{e[dist <= 3 * sb].mean():.4f} (eval row {row['accuracy']['mean']:.4f}), stray "
                f"{100 * (dist > 3 * sb).mean():.2f}%")
        views = [("overview", (-1.0, -1.1, 0.7), (0, 0, 1), None, None),
                 ("underbody", (0.0, 0.0, -1.0), (1, 0, 0), None, None)]
        for spec in a.car_regions.split(";"):
            nm, v = spec.split(":")
            v = [float(x) for x in v.split(",")]
            d = np.array(v[4:7])
            views.append((nm, d, (0, 0, 1) if abs(d[2]) / np.linalg.norm(d) < 0.9 else (1, 0, 0), np.array(v[:3]), v[3]))
        rng = np.random.default_rng(0)
        imgs, rt, ct = [], [], []
        for vname, d, up, c, r in views:
            ids, Tv = (np.arange(len(P)), T) if c is None else crop(P, T, c, r)
            cam = camera(P[ids], d, up, fill=1.0 if c is None else 0.9)
            row_imgs = [snap(mesh(P[ids], N[ids], Tv, thin=thin[ids].astype(float)), "thin", thin_cmap, (0, 1), cam,
                             px)]
            row_ct = [f"true surface ({len(P):,} pts)\nthin-part leaves orange ({100 * thin.mean():.0f}% of pts)"
                      if c is None and not imgs else
                      ("" if c is None else f"{len(ids):,} true pts, {100 * thin[ids].mean():.0f}% in thin leaves")]
            for lab in labels:
                if lab not in pts:
                    row_imgs.append(None)
                    row_ct.append(f"{LABEL.get(lab, lab)}\n(not decoded)" if not imgs else "")
                    continue
                X, e, stray, row = pts[lab]
                if c is None:
                    sel = rng.choice(len(X), min(len(X), a.max_points), replace=False)
                    ps = 1.5
                else:
                    sel = np.flatnonzero(np.linalg.norm(X - c, axis=1) <= r)
                    ps = 3.0
                ok = sel[~stray[sel]]
                row_imgs.append(snap_points(X[ok], e[ok], X[sel[stray[sel]]], (0, a.clim_car), cam, px, ps))
                if not imgs:
                    t = (row.get("two_sided") or {}).get("accuracy")
                    row_ct.append(f"{LABEL.get(lab, lab)}\neval acc {row['accuracy']['mean']:.3f}, thin {t:.3f}\n"
                                  f"|e| {e[~stray].mean():.3f}, stray {100 * stray.mean():.1f}%")
                elif c is not None:
                    row_ct.append(f"|e| {e[ok].mean():.2f}, stray {100 * stray[sel].mean():.1f}%" if len(sel) else "")
                else:
                    row_ct.append("")
            imgs.append(row_imgs)
            rt.append(vname)
            ct.append(row_ct)
            log(f"car view {vname}: {len(ids):,} true points")
        bits = next(iter(pts.values()))[3]["bits_per_point"]
        what = (f"the full-resolution source surface ({len(ref):,} pts)" if dense is not None else "the item's points")
        panel_grid(imgs, rt, ct, a.clim_car, out / "drivaerml_car_thin.png",
                   f"DrivAerML test car {i} (held out): decoded surface samples of the signed level set at {a.nmax}-point "
                   f"leaves, {bits:.2f} bits/pt, median spacing s = {sb * 1e3:.1f} mm; |e| and stray measured against "
                   f"{what}", cell=(3.4, 2.75), cmap=PCMAP, lo=0.0,
                   cb_label="|e| = point-to-plane distance of a decoded sample to the reference surface (s); "
                            "red: stray samples more than 3 s from it")
    if a.shapes:
        imgs, rt, ct = [], [], []
        for spec in a.shapes.split(","):
            name, i = spec.split(":")
            tr, cols = load(cache, name, int(i), labels)
            P, N, T = tr["P"].astype(np.float64), tr["N"].astype(np.float64), tr["T"].astype(np.int64)
            sb, thin = float(tr["sbar"]), tr["thin"].astype(bool)
            cam = camera(P, (-1.0, -1.2, 0.8), (0, 0, 1), fill=0.95)
            row_imgs = [snap(mesh(P, N, T, thin=thin.astype(float)), "thin", thin_cmap, (0, 1), cam, px)]
            row_ct = [f"true surface ({len(P):,} pts)\nthin-part leaves orange ({100 * thin.mean():.0f}% of pts)"]
            for lab in labels:
                if lab not in cols:
                    row_imgs.append(None)
                    row_ct.append(f"{LABEL.get(lab, lab)}\n(not decoded)")
                    continue
                dl, row, _ = cols[lab]
                dv = np.nan_to_num(dl)
                row_imgs.append(snap(mesh(P + (dv * sb)[:, None] * N, N, T, delta=dv), "delta", "RdBu_r",
                                     (-a.clim_shapes, a.clim_shapes), cam, px))
                row_ct.append(col_title(lab, row))
            bits = next(iter(cols.values()))[1]["bits_per_point"]
            imgs.append(row_imgs)
            rt.append(f"{NAME.get(name, name)} {i}\n{str(tr['tag'])}\n{bits:.2f} b/pt")
            ct.append(row_ct)
            log(f"shape {name} {i}: {len(P):,} points")
        panel_grid(imgs, rt, ct, a.clim_shapes, out / "shapes_examples.png",
                   f"Shape-corpus test items (held out), signed level set at {a.nmax}-point leaves; "
                   "accuracy in median spacings", cell=(3.2, 2.75))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    d = sp.add_parser("decode")
    d.add_argument("--items", required=True, help="dataset:item list (test split)")
    d.add_argument("--model", required=True, help="LABEL=CKPT, or exact")
    d.add_argument("--nmax", type=int, default=32)
    d.add_argument("--k", type=int, default=3)
    d.add_argument("--field-k", type=int, default=2)
    d.add_argument("--nearest-side", action="store_true")
    d.add_argument("--seed", type=int, default=0, help="levelset_shapes_eval.py --seed (the rotations)")
    d.add_argument("--device", default="cuda")
    d.add_argument("--cache", required=True)
    r = sp.add_parser("render")
    r.add_argument("--car", default="", help="dataset:item for the car figure")
    r.add_argument("--shapes", default="", help="dataset:item list for the shapes figure")
    r.add_argument("--labels", default="exact,cfd,mix,only")
    r.add_argument("--nmax", type=int, default=32, help="(title only) the decode's n_max")
    r.add_argument("--car-regions", default="front wheel:0.0,-0.8,-0.03,0.42,0,-1,0.12;"
                   "side mirror:0.99,-1.0,0.74,0.17,-0.6,-1,0.45;underbody tunnel:1.0,0.0,-0.03,0.32,0,0,-1",
                   help="close-ups 'name:cx,cy,cz,radius,dx,dy,dz;...' (view from c + t d), DrivAerML car 0 defaults")
    r.add_argument("--max-points", type=int, default=1_500_000, help="decoded samples drawn in the whole-car views")
    r.add_argument("--dense", action="store_true",
                   help="car: measure |e| / stray against the full-resolution source surface (DrivAerML items are a "
                        "random subsample of a mesh-vertex cloud; their spacing varies 50x)")
    r.add_argument("--clim-car", type=float, default=1.0, help="|e| colour range of the car (spacings)")
    r.add_argument("--clim-shapes", type=float, default=0.5)
    r.add_argument("--cache", required=True)
    r.add_argument("--out", required=True)
    a = ap.parse_args()
    decode(a) if a.cmd == "decode" else render(a)


if __name__ == "__main__":
    main()
