#!/usr/bin/env python
"""Renders of reconstructed shapes: plain octree cubes vs side-aware patches (levelset_sidepatch.py) at an equal token
count, as SURFACES (the zero level of the decoded field, marching cubes on a --res spacing grid restricted to the leaf
boxes) and as POINTS (the decoded surface samples the eval scores: levelset_codec.decode_signed + levelset_geometry.thin),
next to the target (the exact training field's zero level) and the true points (20 Oct 2026).

decode (GPU): per item -> <out>/<dataset>_<item>.npz with, per column, mesh vertices / faces and points, each coloured
later by its point-to-plane distance to the nearest true point (spacings).
render (login node, VTK): <fig>/sidepatch_<items>_surfaces.png and ..._points.png.
Shape-corpus items are decoded in the eval's seeded rotation (--rotate auto; CAD faces would otherwise lie on the leaf
faces and the decoding lattice, where the zero level is missed) and stored rotated back for display. Grid nodes outside
every leaf box take the nearest decoded value (sign kept), so the band's edge adds no surface.

  JOINT_REGISTRY=ariadne/joint/registry_new_shapes.yaml python scripts/joint/sidepatch_render.py decode \
      --items abc:457,abc:688,abc:928 --model mix=$AE/Ariadne_lsft_shapes_mix/ckpt_final.pt --out $SCRATCH/.../render
  python scripts/joint/sidepatch_render.py render --out $SCRATCH/.../render --fig renders/levelset_sidepatch
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

COLS = [("truth", "true points / target surface\n(exact training field)"), ("plain", "plain cubes"),
        ("side", "side-aware patches\n(equal tokens)")]
NAME = {"abc": "ABC", "thingi10k": "Thingi10K", "gso": "GSO", "superwing": "SuperWing", "drivaernet": "DrivAerNet++"}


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


def own_leaves(Y, center, half, k=16):
    _, nb = cKDTree(center).query(Y, min(k, len(center)), workers=-1)
    nb = np.atleast_2d(nb)
    own = np.full(len(Y), -1, np.int64)
    for j in range(nb.shape[1]):
        c = nb[:, j]
        inside = (own < 0) & (np.abs(Y - center[c]) <= half[c, None] * (1 + 1e-9)).all(1)
        own[inside] = c[inside]
    return own


def mc_surface(fn, center, half, lo, hi, res, chunk=2_000_000, band_only=False):
    """zero level of fn on a res-spaced grid over [lo, hi], evaluated only inside the leaf boxes -> (verts, faces).
    band_only (opt-in, 21 Oct 2026): marching cubes only on cubes whose 8 corners are inside the leaf boxes. Without it,
    the nearest-value fill outside the boxes extrudes any inside region that reaches a box face (mesh parts the samples
    do not cover) into flat fins far from the surface."""
    from skimage import measure
    n = np.ceil((hi - lo) / res).astype(int) + 1
    axes = [lo[d] + res * np.arange(n[d]) for d in range(3)]
    F = np.full(tuple(n), np.nan, np.float32)
    G = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    for a in range(0, len(G), chunk):
        Y = G[a:a + chunk]
        own = own_leaves(Y, center, half)
        ok = own >= 0
        v = np.full(len(Y), np.nan)
        if ok.any():
            v[ok] = fn(Y[ok], own[ok])
        F.reshape(-1)[a:a + chunk] = v
    from scipy.ndimage import distance_transform_edt
    bad = ~np.isfinite(F)
    mask = None
    if band_only and bad.any():
        ok = ~bad
        m8 = np.zeros_like(ok)
        m8[:-1, :-1, :-1] = (ok[:-1, :-1, :-1] & ok[1:, :-1, :-1] & ok[:-1, 1:, :-1] & ok[:-1, :-1, 1:]
                             & ok[1:, 1:, :-1] & ok[1:, :-1, 1:] & ok[:-1, 1:, 1:] & ok[1:, 1:, 1:])
        mask = m8
    if bad.any():                    # outside the leaf band: the nearest decoded value (keeps its sign, no fake level)
        idx = distance_transform_edt(bad, return_distances=False, return_indices=True)
        F = F[tuple(idx)]
    if mask is not None and not ((F[mask] > 0).any() and (F[mask] < 0).any()):
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    verts, faces, _, _ = measure.marching_cubes(F, 0.0, spacing=(res, res, res), mask=mask)
    return verts + lo, faces


def mc_leaves(fn, center, half, res, cap=48, max_q=4_000_000):
    """Opt-in (21 Oct 2026): the zero level of fn extracted per leaf, on each leaf's own (m + 1)^3 node lattice
    (spacing <= res, at most cap cells per axis) -> (verts, faces). Independent of the object's size (a global grid of
    a large item is coarser than its leaves) and never outside the leaf boxes; patches of neighbouring leaves meet at
    the shared box faces."""
    from skimage import measure
    center, half = np.asarray(center, np.float64), np.asarray(half, np.float64)
    m_all = np.clip(np.ceil(2 * half / res).astype(np.int64), 2, cap)
    Vs, Fs, nv = [], [], 0
    for m in np.unique(m_all):
        lv = np.flatnonzero(m_all == m)
        g1 = np.linspace(-1.0, 1.0, m + 1)
        xg = np.stack(np.meshgrid(g1, g1, g1, indexing="ij"), -1).reshape(-1, 3)
        step = max(1, max_q // len(xg))
        for a in range(0, len(lv), step):
            ls = lv[a:a + step]
            Y = (center[ls, None, :] + half[ls, None, None] * xg[None]).reshape(-1, 3)
            F = np.asarray(fn(Y, np.repeat(ls, len(xg))), np.float32).reshape(len(ls), m + 1, m + 1, m + 1)
            for j, l in enumerate(ls):
                Fl = F[j]
                if not ((Fl > 0).any() and (Fl < 0).any()):
                    continue
                v, f, _, _ = measure.marching_cubes(Fl, 0.0, spacing=(2 * half[l] / m,) * 3)
                Vs.append(v + center[l] - half[l])
                Fs.append(f + nv)
                nv += len(v)
    if not Vs:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    return np.concatenate(Vs), np.concatenate(Fs)


def decode(a):
    import torch
    from ariadne.joint.format import JointDataset
    from ariadne.joint.patch_cache import build_patch_cache
    from ariadne.joint.registry import load_registry
    SP = load_module("levelset_sidepatch", HERE / "levelset_sidepatch.py")
    LC, LS, GC = SP.LC, SP.LS, SP.GC
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = a.device if torch.cuda.is_available() else "cpu"
    lab, ck = a.model.split("=", 1)
    coder = GC.Coder(ck, dev)
    log(f"model {lab}: {ck} (step {coder.step})")
    reg = load_registry()
    for spec in a.items.split(","):
        name, i = spec.split(":")
        i = int(i)
        f = out / f"{name}_{i}.npz"
        if f.exists():
            continue
        t0 = time.time()
        ds = JointDataset(name)
        patch = reg[name].get("patch") or {}
        bd, md, kn = patch.get("base_div", 8), patch.get("max_depth", 12), patch.get("knn", 12)
        it = LC.Item(ds, "test", i, bd, nearest_side=True, field_k=2)
        R = None
        if a.rotate == "yes" or (a.rotate == "auto" and (reg[name].get("special") or {}).get("geometry_only")):
            import zlib                              # levelset_shapes_eval / levelset_sidepatch's seeded rotation
            from scipy.spatial.transform import Rotation
            EV = load_module("levelset_shapes_eval", HERE / "levelset_shapes_eval.py")
            R = Rotation.random(random_state=zlib.crc32(f"{name}_{i}_0".encode())).as_matrix()
            EV.rotate_item(it, R, True, 2)
        P, N, s = it.P, it.N, it.sbar
        lo, hi = P.min(0) - 2 * s, P.max(0) + 2 * s
        res = max(a.res * s, float((hi - lo).max()) / a.max_grid)
        lc0 = (ds.cache("test", i, a.nmax, 0) if R is None else
               build_patch_cache(P, (a.nmax,), bd, md, kn, key=f"eval_{name}_{i}")[(a.nmax, 0)])
        c0, h0 = np.asarray(lc0.center, np.float64), np.asarray(lc0.half, np.float64)
        # side-aware patches at the plain token count (as levelset_sidepatch.run)
        target, best = len(c0), None
        for nb_ in list(range(a.nmax, 2 * a.nmax)) + list(range(2 * a.nmax, 4 * a.nmax + 1, 2)):
            lc = build_patch_cache(P, (nb_,), bd, md, kn, key=f"side_{name}_{i}")[(nb_, 0)]
            two, axis, groups = SP.side_split(lc, N)
            tot = len(lc.count) + int(two.sum())
            if best is None or abs(tot - target) < abs(best[0] - target):
                best = (tot, nb_, lc, two, axis, groups)
            if tot <= target:
                break
        tot, nb_, lc, two, axis, groups = best
        c1, h1 = np.asarray(lc.center, np.float64), np.asarray(lc.half, np.float64)
        fields = {"truth": (lambda Y, own: it.field(Y)[0], c0, h0),
                  "plain": (LC.AsField(it, lc0, "signed", 3, coder), c0, h0),
                  "side": (SP.SidePatchField(it, lc, coder, two, axis, groups, knn=kn), c1, h1)}
        Rb = np.eye(3) if R is None else R                    # rotated frame -> the item's own frame (display)
        res_d = dict(P=(P @ Rb).astype(np.float32), N=(N @ Rb).astype(np.float32), sbar=s, res=res)
        meta = dict(dataset=name, item=i, tag=ds.item("test", i)["tag"], n_points=int(len(P)), rotated=R is not None,
                    tokens_plain=int(len(c0)), tokens_side=int(tot), cubes_side=int(len(c1)), split=int(two.sum()),
                    n_max_side=int(nb_), res_s=res / s)
        for col, (fn, cc, hh) in fields.items():
            t1 = time.time()
            V, Fc = mc_surface(fn, cc, hh, lo, hi, res)
            res_d[f"{col}_V"], res_d[f"{col}_F"] = (V @ Rb).astype(np.float32), Fc.astype(np.int32)
            if col != "truth":
                X, _ = LC.decode_signed(fn, cc, hh, s)
                Xt = LS.thin(X, it.lo, s)
                d, j = it.tree.query(Xt, workers=-1)
                e = np.abs(((Xt - P[j]) * N[j]).sum(1)) / s
                res_d[f"{col}_X"], res_d[f"{col}_e"] = (Xt @ Rb).astype(np.float32), e.astype(np.float32)
                meta[f"{col}_acc"] = float(e[d < 3 * s].mean())
                meta[f"{col}_stray"] = float((d >= 3 * s).mean())
            log(f"{name} {i} {col}: {len(V):,} mesh vertices, {len(Fc):,} faces"
                + (f", {len(res_d[col + '_X']):,} decoded points, acc {meta[col + '_acc']:.3f}" if col != "truth" else "")
                + f" ({time.time() - t1:.0f} s)")
        np.savez(f, meta=json.dumps(meta), **res_d)
        log(f"  {time.time() - t0:.0f} s")
    log("done")


def render(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pyvista as pv
    pv.OFF_SCREEN = True
    out, fig_dir = Path(a.out), Path(a.fig)
    fig_dir.mkdir(parents=True, exist_ok=True)
    files = [out / f"{s.replace(':', '_')}.npz" for s in a.items.split(",")]
    files = [f for f in files if f.exists()]
    px = (700, 600)
    clim = (0.0, a.clim)

    def shot(add, cam):
        pl = pv.Plotter(off_screen=True, window_size=px, border=False)
        pl.set_background("white")
        add(pl)
        if cam is None:
            pl.view_isometric()
            pl.camera.azimuth = 30
            pl.camera.elevation = 15
            pl.camera.zoom(1.25)
        else:
            pl.camera_position, pl.camera.view_angle = cam
        img = pl.screenshot(return_img=True)
        cam = (pl.camera_position, pl.camera.view_angle)
        pl.close()
        return img, cam

    for kind in ("surfaces", "points"):
        fig, axs = plt.subplots(len(files), 3, figsize=(13.5, 4.3 * len(files)), dpi=130, squeeze=False)
        for r, f in enumerate(files):
            z = np.load(f)
            meta = json.loads(str(z["meta"]))
            P, N, s = z["P"].astype(np.float64), z["N"].astype(np.float64), float(z["sbar"])
            tree = cKDTree(P)
            cam = None
            for c, (col, title) in enumerate(COLS):
                if kind == "surfaces":
                    V, Fc = z[f"{col}_V"].astype(np.float64), z[f"{col}_F"].astype(np.int64)
                    mesh = pv.PolyData(V, np.hstack([np.full((len(Fc), 1), 3), Fc]).ravel())
                    d, j = tree.query(V, workers=-1)
                    mesh["e"] = np.minimum(np.abs(((V - P[j]) * N[j]).sum(1)) / s, d / s)
                    add = lambda pl, m=mesh: pl.add_mesh(m, scalars="e", cmap="viridis", clim=clim,       # noqa: E731
                                                         show_scalar_bar=False, smooth_shading=True,
                                                         specular=0.2, ambient=0.2)
                    sub = f"{len(Fc):,} triangles (zero level)"
                else:
                    if col == "truth":
                        X, e = P, np.zeros(len(P))
                        sub = f"{len(P):,} true points"
                    else:
                        X, e = z[f"{col}_X"].astype(np.float64), z[f"{col}_e"].astype(np.float64)
                        sub = f"{len(X):,} decoded points"
                    add = lambda pl, X=X, e=e: pl.add_points(X, scalars=e, cmap="viridis", clim=clim,     # noqa: E731
                                                             render_points_as_spheres=True,
                                                             point_size=a.point_size, show_scalar_bar=False)
                img, cam = shot(add, cam)
                ax = axs[r][c]
                ax.imshow(img)
                ax.axis("off")
                if col == "truth":
                    tt = f"{title}\n{sub}"
                else:
                    tok = meta[f"tokens_{col}"]
                    extra = f" ({meta['cubes_side']} cubes + {meta['split']} split)" if col == "side" else ""
                    tt = (f"{title}: {tok} tokens{extra}\n{sub}, acc {meta[col + '_acc']:.3f} s, "
                          f"stray {100 * meta[col + '_stray']:.1f}%")
                ax.set_title(tt, fontsize=8)
            axs[r][0].text(-0.03, 0.5, f"{NAME.get(meta['dataset'], meta['dataset'])} {meta['item']}\n{meta['tag']}",
                           transform=axs[r][0].transAxes, rotation=90, ha="right", va="center", fontsize=9)
        fig.suptitle(f"Reconstructions by the CFD + shapes level set (unchanged, zero-shot), "
                     f"{'zero-level surfaces' if kind == 'surfaces' else 'decoded surface points'}; colour = distance "
                     f"to the true surface (median spacings, 0-{a.clim:g})", fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        name = "_".join(f.stem for f in files)
        p = fig_dir / f"sidepatch_{name}_{kind}.png"
        fig.savefig(p, facecolor="white")
        plt.close(fig)
        log("wrote", p)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["decode", "render"])
    ap.add_argument("--items", default="abc:457,abc:688,abc:928")
    ap.add_argument("--model", default="")
    ap.add_argument("--nmax", type=int, default=32)
    ap.add_argument("--res", type=float, default=0.5, help="surface grid spacing (median spacings)")
    ap.add_argument("--max-grid", type=int, default=400, help="max grid nodes per axis (coarser res on big items)")
    ap.add_argument("--clim", type=float, default=1.0)
    ap.add_argument("--rotate", choices=["auto", "yes", "no"], default="auto",
                    help="auto = the eval's seeded rotation for geometry-only (shape-corpus) items; stored un-rotated")
    ap.add_argument("--point-size", type=float, default=3.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fig", default="renders/levelset_sidepatch")
    a = ap.parse_args()
    decode(a) if a.mode == "decode" else render(a)


if __name__ == "__main__":
    main()
