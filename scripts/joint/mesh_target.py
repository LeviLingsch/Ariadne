#!/usr/bin/env python
"""Mesh-based level-set target for the shape corpus (20 Oct 2026): the signed distance to the ORIGINAL triangle mesh
instead of the field built from the sampled points and normals.

The corpus items store only surface samples + face normals (ariadne/joint/converters/shapes.py); the source meshes
are still on disk (ABC OBJ in 7z chunks, Thingi10K npz, GSO zips). This reloads an item's mesh exactly as the converter
did (index record -> shape_sources.Raw -> check_member: normalised, outward-oriented), checks that the stored points
lie on it, and defines
  sdf(q) = sign * distance to the nearest triangle   (exact point-triangle distance over the faces of the 16 nearest
                                                      dense surface samples)
  sign   = - where the mesh's generalised winding number > 0.5 (inside), + outside (solid angles on the GPU)
verify (GPU): per item, on a grid restricted to a band around the surface (--band spacings; nearest-value fill
outside, sign kept), the zero levels of (a) the current training target (levelset_geometry.Field: 2 nearest same-side
tangent planes of the samples) and (b) the mesh SDF, + the mesh itself, + statistics: stored points' distance to the
mesh, share of each zero level more than 0.5 / 1 spacing from the mesh. render (login node, VTK): mesh | current target
| mesh SDF, coloured by the distance to the mesh. objects (login node): the original mesh next to the stored samples.

  JOINT_REGISTRY=ariadne/joint/registry_new_shapes.yaml python scripts/joint/mesh_target.py verify \
      --items abc:457,abc:688,abc:928 --out $SCRATCH/ariadne/mesh_target
  python scripts/joint/mesh_target.py render --items abc:457,abc:688,abc:928 --out $SCRATCH/ariadne/mesh_target \
      --fig renders/mesh_target
"""
from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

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


def load_mesh(name, member, tmp):
    """the converter's (V, F) for a shape: normalised (bbox centre 0, longest side 1) and outward-oriented."""
    from ariadne.joint.converters import shape_sources as SS
    idx = json.load(gzip.open(REPO / "ariadne/joint/index" / name / "shapes.json.gz", "rt"))
    rec = next(r for r in idx["shapes"] if int(r["member"]) == int(member))
    m = dict(member=int(rec["member"]), key=rec["key"], chunk=rec["chunk"])
    raw = SS.Raw(name, tmp)
    raw.prepare([m])
    meta = SS.thingi_meta() if name == "thingi10k" else None
    r, mesh = SS.check_member(name, m, raw, meta)
    raw.release(m)
    if mesh is None:
        raise RuntimeError(f"{name} {member}: {r.get('status')}")
    return np.asarray(mesh[0], np.float64), np.asarray(mesh[1], np.int64)


def closest_on_triangles(Q, A, B, C):
    """closest points on triangles (A, B, C) (n, 3) to Q (n, 3) (Ericson, Real-Time Collision Detection 5.1.5)."""
    ab, ac, ap = B - A, C - A, Q - A
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = Q - B
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = Q - C
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    den = np.where(np.abs(va + vb + vc) > 1e-300, va + vb + vc, 1e-300)
    v, w = vb / den, vc / den
    X = A + ab * v[:, None] + ac * w[:, None]                         # interior
    sel = (vc <= 0) & (d1 >= 0) & (d3 <= 0)                           # edge AB
    t = np.where(sel, d1 / np.where(d1 - d3 != 0, d1 - d3, 1), 0)
    X = np.where(sel[:, None], A + t[:, None] * ab, X)
    sel2 = (vb <= 0) & (d2 >= 0) & (d6 <= 0)                          # edge AC
    t = np.where(sel2, d2 / np.where(d2 - d6 != 0, d2 - d6, 1), 0)
    X = np.where(sel2[:, None], A + t[:, None] * ac, X)
    sel3 = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)           # edge BC
    t = np.where(sel3, (d4 - d3) / np.where((d4 - d3) + (d5 - d6) != 0, (d4 - d3) + (d5 - d6), 1), 0)
    X = np.where(sel3[:, None], B + t[:, None] * (C - B), X)
    X = np.where(((d1 <= 0) & (d2 <= 0))[:, None], A, X)              # vertices
    X = np.where(((d3 >= 0) & (d4 <= d3))[:, None], B, X)
    X = np.where(((d6 >= 0) & (d5 <= d6))[:, None], C, X)
    return X


class MeshSDF:
    def __init__(self, V, F, sbar, device="cuda", k=16, oversample=4.0):
        self.V, self.F, self.k, self.dev = V, F, int(k), device
        T = V[F]
        area = 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
        n = int(min(max(oversample * area.sum() / (0.5 * sbar) ** 2, 20 * len(F)), 4e7))
        rng = np.random.default_rng(0)
        fid = rng.choice(len(F), n, p=area / area.sum())
        u, v = rng.random(n), rng.random(n)
        flip = u + v > 1
        u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
        S = T[fid, 0] + u[:, None] * (T[fid, 1] - T[fid, 0]) + v[:, None] * (T[fid, 2] - T[fid, 0])
        self.fid, self.tree = fid, cKDTree(np.concatenate([S, V[F].mean(1)]))
        self.fid = np.concatenate([fid, np.arange(len(F))])

    def unsigned(self, Q, chunk=500_000):
        out = np.empty(len(Q))
        for a in range(0, len(Q), chunk):
            q = Q[a:a + chunk]
            _, nb = self.tree.query(q, self.k, workers=-1)
            cand = self.fid[nb]                                       # (n, k) candidate faces
            best = np.full(len(q), np.inf)
            for j in range(cand.shape[1]):
                T = self.V[self.F[cand[:, j]]]
                X = closest_on_triangles(q, T[:, 0], T[:, 1], T[:, 2])
                best = np.minimum(best, np.linalg.norm(q - X, axis=1))
            out[a:a + chunk] = best
        return out

    def winding(self, Q, chunk_q=512, chunk_f=32768):
        import torch
        dev = torch.device(self.dev if torch.cuda.is_available() else "cpu")
        c = self.V.mean(0)
        Tt = torch.from_numpy((self.V[self.F] - c).astype(np.float32)).to(dev)
        out = np.empty(len(Q))
        for a in range(0, len(Q), chunk_q):
            q = torch.from_numpy((Q[a:a + chunk_q] - c).astype(np.float32)).to(dev)
            acc = torch.zeros(len(q), device=dev)
            for b in range(0, len(Tt), chunk_f):
                T = Tt[b:b + chunk_f]
                A, B, C = (T[None, :, i] - q[:, None] for i in range(3))
                la, lb, lc = A.norm(dim=-1), B.norm(dim=-1), C.norm(dim=-1)
                det = (A * torch.cross(B, C, dim=-1)).sum(-1)
                den = la * lb * lc + (A * B).sum(-1) * lc + (B * C).sum(-1) * la + (C * A).sum(-1) * lb
                acc += 2.0 * torch.atan2(det, den).sum(1)
            out[a:a + len(q)] = (acc / (4 * np.pi)).cpu().numpy()
        return out

    def __call__(self, Q):
        d = self.unsigned(Q)
        w = self.winding(Q)
        return np.where(w > 0.5, -d, d)


def band_grid_mc(fn, lo, hi, res, near, band):
    """zero level of fn on a res grid over [lo, hi], evaluated where near(Y) < band (else the nearest value)."""
    from scipy.ndimage import distance_transform_edt
    from skimage import measure
    n = np.ceil((hi - lo) / res).astype(int) + 1
    axes = [lo[d] + res * np.arange(n[d]) for d in range(3)]
    G = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    F = np.full(len(G), np.nan)
    m = near(G) < band
    F[m] = fn(G[m])
    F = F.reshape(tuple(n))
    bad = ~np.isfinite(F)
    if bad.any():
        idx = distance_transform_edt(bad, return_distances=False, return_indices=True)
        F = F[tuple(idx)]
    verts, faces, _, _ = measure.marching_cubes(F.astype(np.float32), 0.0, spacing=(res, res, res))
    return verts + lo, faces


def verify(a):
    from ariadne.joint.format import JointDataset
    LS = load_module("levelset_geometry", HERE / "levelset_geometry.py")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="meshtgt_", dir=a.tmp))
    for spec in a.items.split(","):
        name, i = spec.split(":")
        i = int(i)
        f = out / f"{name}_{i}.npz"
        if f.exists():
            continue
        t0 = time.time()
        ds = JointDataset(name)
        it = ds.item("test", i)
        P = np.asarray(ds.geometry("test", i).points, np.float64)
        vals = np.asarray(it["values"], np.float64)
        N = vals[:, :3] / np.linalg.norm(vals[:, :3], axis=1, keepdims=True)
        tree = cKDTree(P)
        s = float(np.median(tree.query(P, 2, workers=-1)[0][:, 1]))
        V, F = load_mesh(name, it["member"], tmp)
        msdf = MeshSDF(V, F, s, a.device)
        dP = msdf.unsigned(P) / s
        log(f"{name} {i} (member {it['member']}): {len(P):,} points, mesh {len(V):,} vertices / {len(F):,} faces; stored "
            f"points' distance to the mesh: median {np.median(dP):.2e} s, max {dP.max():.2e} s")
        fld = LS.Field(P, N, s, tree, k=2, workers=-1, nearest_side=True, k_near=16)
        lo, hi = P.min(0) - 3 * s, P.max(0) + 3 * s
        res = max(a.res * s, float((hi - lo).max()) / a.max_grid)
        near = lambda Y: msdf.unsigned(Y) / s                                                 # noqa: E731
        res_d = dict(P=P.astype(np.float32), N=N.astype(np.float32), sbar=s, res=res, mesh_V=V.astype(np.float32),
                     mesh_F=F.astype(np.int32))
        meta = dict(dataset=name, item=i, member=int(it["member"]), tag=it["tag"], n_points=int(len(P)),
                    mesh_faces=int(len(F)), points_on_mesh_max_s=float(dP.max()), res_s=res / s)
        for col, fn in (("current", lambda Y: fld(Y)[0]), ("msdf", msdf)):
            t1 = time.time()
            Vc, Fc = band_grid_mc(fn, lo, hi, res, near, a.band)
            dv = msdf.unsigned(Vc) / s
            res_d[f"{col}_V"], res_d[f"{col}_F"], res_d[f"{col}_d"] = (Vc.astype(np.float32), Fc.astype(np.int32),
                                                                       dv.astype(np.float32))
            meta[f"{col}_off05"], meta[f"{col}_off1"] = float((dv > 0.5).mean()), float((dv > 1).mean())
            log(f"  {col} target: zero level {len(Fc):,} triangles, {100 * meta[col + '_off1']:.1f}% of its vertices "
                f"> 1 s from the mesh ({100 * meta[col + '_off05']:.1f}% > 0.5 s), {time.time() - t1:.0f} s")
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
    cols = [("mesh", "original triangle mesh (truth)"), ("current", "current target: zero level of the field\nbuilt "
            "from the points + normals"), ("mesh_sdf", "mesh target: zero level of the\nsigned distance to the mesh")]
    fig, axs = plt.subplots(len(files), 3, figsize=(13.5, 4.4 * len(files)), dpi=130, squeeze=False)
    for r, f in enumerate(files):
        z = np.load(f)
        meta = json.loads(str(z["meta"]))
        s = float(z["sbar"])
        cam = None
        for c, (col, title) in enumerate(cols):
            if col == "mesh":
                V, F, d = z["mesh_V"], z["mesh_F"], np.zeros(len(z["mesh_V"]))
                sub = f"{len(F):,} triangles; stored points within {meta['points_on_mesh_max_s']:.1e} s of it"
            else:
                key = "msdf" if col == "mesh_sdf" else "current"
                V, F, d = z[f"{key}_V"], z[f"{key}_F"], z[f"{key}_d"]
                sub = (f"{100 * meta[key + '_off1']:.1f}% of the surface > 1 s off the mesh "
                       f"({100 * meta[key + '_off05']:.1f}% > 0.5 s)")
            mesh = pv.PolyData(V.astype(np.float64), np.hstack([np.full((len(F), 1), 3), F]).ravel())
            mesh["d"] = d
            pl = pv.Plotter(off_screen=True, window_size=(700, 600), border=False)
            pl.set_background("white")
            pl.add_mesh(mesh, scalars="d", cmap="viridis", clim=(0, a.clim), show_scalar_bar=False, smooth_shading=True,
                        specular=0.2, ambient=0.2)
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
            ax = axs[r][c]
            ax.imshow(img)
            ax.axis("off")
            ax.set_title(f"{title}\n{sub}", fontsize=8)
        axs[r][0].text(-0.03, 0.5, f"{NAME.get(meta['dataset'], meta['dataset'])} {meta['item']}\n{meta['tag']}",
                       transform=axs[r][0].transAxes, rotation=90, ha="right", va="center", fontsize=9)
    fig.suptitle(f"Level-set training target: built from the sampled points vs from the original mesh (exact fields, no "
                 f"model); colour = distance to the mesh (median spacings, 0-{a.clim:g})", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    p = fig_dir / f"mesh_target_{'_'.join(f.stem for f in files)}.png"
    fig.savefig(p, facecolor="white")
    log("wrote", p)


def objects(a):
    """The objects as they are: the original triangle mesh (grey, lit) next to the stored surface samples (coloured by
    their outward normal, RGB = (n + 1) / 2), same camera."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pyvista as pv
    pv.OFF_SCREEN = True
    out, fig_dir = Path(a.out), Path(a.fig)
    fig_dir.mkdir(parents=True, exist_ok=True)
    files = [out / f"{s.replace(':', '_')}.npz" for s in a.items.split(",")]
    files = [f for f in files if f.exists()]
    fig, axs = plt.subplots(len(files), 2, figsize=(10, 4.6 * len(files)), dpi=130, squeeze=False)
    for r, f in enumerate(files):
        z = np.load(f)
        meta = json.loads(str(z["meta"]))
        V, F = z["mesh_V"].astype(np.float64), z["mesh_F"].astype(np.int64)
        P, N = z["P"].astype(np.float64), z["N"].astype(np.float64)
        cam = None
        for c in range(2):
            pl = pv.Plotter(off_screen=True, window_size=(800, 700), border=False)
            pl.set_background("white")
            if c == 0:
                m = pv.PolyData(V, np.hstack([np.full((len(F), 1), 3), F]).ravel())
                pl.add_mesh(m, color="#c8c8c8", smooth_shading=False, specular=0.3, ambient=0.25)
                pl.enable_eye_dome_lighting() if a.edl else None
                title = f"original mesh: {len(V):,} vertices, {len(F):,} triangles"
            else:
                pl.add_points(P, scalars=((N + 1) / 2 * 255).astype(np.uint8), rgb=True, render_points_as_spheres=True,
                              point_size=a.point_size)
                title = f"stored samples (what the codec sees): {len(P):,} points, colour = normal"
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
            axs[r][c].imshow(img)
            axs[r][c].axis("off")
            axs[r][c].set_title(title, fontsize=8.5)
        axs[r][0].text(-0.03, 0.5, f"{NAME.get(meta['dataset'], meta['dataset'])} {meta['item']} (shape "
                       f"{meta['member']})\n{meta['tag']}", transform=axs[r][0].transAxes, rotation=90, ha="right",
                       va="center", fontsize=9)
    fig.suptitle("The shapes as stored in the source files (triangle meshes) and as sampled for the codec", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    p = fig_dir / f"objects_{'_'.join(f.stem for f in files)}.png"
    fig.savefig(p, facecolor="white")
    log("wrote", p)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["verify", "render", "objects"])
    ap.add_argument("--items", default="abc:457,abc:688,abc:928")
    ap.add_argument("--res", type=float, default=0.5)
    ap.add_argument("--max-grid", type=int, default=400)
    ap.add_argument("--band", type=float, default=6.0, help="grid evaluated within this many spacings of the mesh")
    ap.add_argument("--clim", type=float, default=1.0)
    ap.add_argument("--point-size", type=float, default=3.0)
    ap.add_argument("--edl", action="store_true", help="objects: eye-dome lighting on the mesh")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tmp", default=None, help="scratch for the extracted raw meshes (default: $TMPDIR)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fig", default="renders/mesh_target")
    a = ap.parse_args()
    {"verify": verify, "render": render, "objects": objects}[a.mode](a)


if __name__ == "__main__":
    main()
