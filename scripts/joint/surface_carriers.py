#!/usr/bin/env python
"""Surface-following carriers for the level-set encoder (21 Oct 2026), drawn against the regular 3 x 3 x 3 lattice.

The level-set route samples the signed distance f at a k^3 lattice per leaf (geometry_codec.lattice_offsets; k = 3:
27 carriers at -2/3, 0, 2/3 of the half-size h). Few of them lie near the surface, and a wall thinner than their
spacing (2h/3) is usually seen by none. Ariadne's encoder takes any point set per leaf (positions + values), so the
carriers can follow the surface instead:
  surface   n_s points per leaf spread evenly over the surface inside the leaf box: farthest-point sampling of a dense
            area-uniform sampling of the source mesh (mesh_field.MeshField's samples; face normals, outward), or of the
            leaf's stored points and their normals when there is no mesh (CFD sets)
  offsets   p +- delta n for delta in --offsets (both sides of the surface; in median spacings s by default, so thin
            walls are probed at their own scale; '<v>h' = fractions of the leaf half-size)
  values    the exact signed distance f at every carrier (0 on the surface samples: their information is their
            position; +-delta at offsets on a simple surface, less or of the other sign where a thin wall, an edge or
            another part is closer)
render (login node, CPU + VTK): per item, the object with its leaves, then two focus leaves (the leaf with the
largest normal spread, i.e. a thin part or sharp edge, and a typical leaf), each with the lattice carriers and the
surface-following carriers coloured by f; and per item the near-surface statistics of both carrier sets over all
leaves -> <fig>/surface_carriers_<dataset>_<item>.png, <fig>/surface_carriers_stats.md.

eval (GPU): zero-shot with a lattice-trained model: per test item (levelset_mesh_eval.py's items, rotations, metrics)
the lattice and every --schemes carrier set (SCHEMES: surface points per leaf, offsets, + lattice) encode the same
leaves with the same model; output <out>/<dataset>_<item>.json, `report` -> summary_table.md.

  python scripts/joint/surface_carriers.py render --items abc:688,abc:214 --fig renders/mesh_target/carriers
  JOINT_REGISTRY=ariadne/joint/registry_new_shapes.yaml python scripts/joint/surface_carriers.py eval \
      --runs abc:24,thingi10k:24,gso:24 --nmax 16,32 --out $SCRATCH/ariadne/levelset_mesh/carriers_eval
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


def fps(X, k, seed=0):
    """farthest-point sampling: indices of k points of X spread evenly (all of them if len(X) <= k)."""
    if len(X) <= k:
        return np.arange(len(X))
    rng = np.random.default_rng(seed)
    idx = [int(rng.integers(len(X)))]
    d = np.linalg.norm(X - X[idx[0]], axis=1)
    for _ in range(k - 1):
        j = int(np.argmax(d))
        idx.append(j)
        d = np.minimum(d, np.linalg.norm(X - X[j], axis=1))
    return np.asarray(idx)


def own_box(Y, center, half):
    """leaf whose box contains each point (-1: none); octree leaves are disjoint (sidepatch_render.own_leaves)."""
    return load_module("sidepatch_render", HERE / "sidepatch_render.py").own_leaves(Y, center, half)


def parse_offsets(spec):
    """'0.25s,1s' -> [(0.25, 's'), (1.0, 's')]: offsets in median spacings (s) or leaf half-sizes (h)."""
    out = []
    for t in spec.split(","):
        t = t.strip()
        out.append((float(t[:-1]), t[-1]) if t[-1] in "sh" else (float(t), "h"))
    return out


def surface_carriers(center, half, S, SN, own_S, n_surf=16, offsets=((0.25, "s"), (1.0, "s")), sbar=1.0,
                     leaves=None, pad=False):
    """-> positions (M, 3), owner leaf (M,), kind (M,: 0 surface, +-(j+1) offset j outward / inward).
    S, SN: dense surface samples and their outward normals, own_S: their leaf (-1: none); offsets (value, unit):
    unit 's' = median spacings sbar, 'h' = the leaf's half-size."""
    Y, own, kind = [], [], []
    order = np.argsort(own_S, kind="stable")
    so = own_S[order]
    L = len(center) if leaves is None else None
    todo = range(L) if leaves is None else leaves
    for l in todo:
        a, b = np.searchsorted(so, l), np.searchsorted(so, l, side="right")
        ids = order[a:b]
        if len(ids) == 0:
            continue
        sel = ids[fps(S[ids], n_surf, seed=int(l))]
        if pad and len(sel) < n_surf:                 # a fixed count per leaf (training batches): repeat samples
            sel = np.resize(sel, n_surf)
        p, n = S[sel], SN[sel]
        Y.append(p)
        kind.append(np.zeros(len(p), np.int64))
        for j, (dlt, unit) in enumerate(offsets):
            step = dlt * (sbar if unit == "s" else half[l])
            for sg in (1, -1):
                Y.append(p + sg * step * n)
                kind.append(np.full(len(p), sg * (j + 1), np.int64))
        own.append(np.full(len(p) * (1 + 2 * len(offsets)), l, np.int64))
    return np.concatenate(Y), np.concatenate(own), np.concatenate(kind)


def lattice_carriers(center, half, k=3, leaves=None):
    g = (np.arange(k) + 0.5) / k * 2.0 - 1.0
    U = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    ls = np.arange(len(center)) if leaves is None else np.asarray(leaves)
    return (center[ls, None, :] + half[ls, None, None] * U[None]).reshape(-1, 3), np.repeat(ls, len(U))


# carrier schemes for the encoder (zero-shot with a lattice-trained model, or for training): (surface points per leaf,
# offsets, keep the 3 x 3 x 3 lattice as well)
SCHEMES = {"surf80": (16, "0.25s,1s", False), "surf36": (12, "0.5s", False), "latsurf": (16, "0.25s", True)}


def leaf_owners(lc, n):
    own = np.empty(n, np.int64)
    own[np.asarray(lc.perm, np.int64)] = np.repeat(np.arange(lc.n_leaves), np.asarray(lc.count, np.int64))
    return own


def build_carriers(lc, scheme, sbar, P, N, S=None, SN=None, pad=True):
    """-> carriers (M, 3) grouped by leaf, count per leaf (L,). Surface samples: S / SN (mesh samples, outward
    normals; mesh_field.MeshField's coarse samples Sc, about 4 per s^2) inside each leaf box; leaves without any (or no
    mesh): the leaf's stored points P / N. pad: the same count in every leaf (samples repeated where too few)."""
    n_surf, off, with_lat = SCHEMES[scheme]
    center, half = np.asarray(lc.center, np.float64), np.asarray(lc.half, np.float64)
    L = len(center)
    own_P = leaf_owners(lc, len(P))
    if S is None:
        S_, SN_, own_S = P, N, own_P
    else:
        own_S = own_box(S, center, half)
        miss = np.bincount(own_S[own_S >= 0], minlength=L) == 0
        add = miss[own_P]
        S_, SN_, own_S = np.concatenate([S, P[add]]), np.concatenate([SN, N[add]]), np.concatenate([own_S, own_P[add]])
    Y, own, _ = surface_carriers(center, half, S_, SN_, own_S, n_surf, parse_offsets(off), sbar, pad=pad)
    if with_lat:
        Yl, ol = lattice_carriers(center, half)
        Y, own = np.concatenate([Yl, Y]), np.concatenate([ol, own])
    order = np.argsort(own, kind="stable")
    return Y[order], np.bincount(own, minlength=L)


def carrier_field(it, lc, car, count, coder, stats=None, inside=0.0):
    """levelset_codec.AsField (signed) whose encoder sees the given carriers (grouped by leaf, `count` per leaf).
    stats = (mu, sd): normalise the carrier values with these instead of their own mean / std (e.g. the lattice's, the
    scale the lattice-trained model saw)."""
    from types import SimpleNamespace
    LC = load_module("levelset_codec", HERE / "levelset_codec.py")
    GC = LC.GC

    class CarrierField(LC.AsField):
        def __init__(self):
            self.it, self.kind, self.k, self.coder, self.squash = it, "signed", 0, coder, 0.0
            self.center, self.half = np.asarray(lc.center, np.float64), np.asarray(lc.half, np.float64)
            self.depth, L = np.asarray(lc.depth), len(lc.center)
            self.car = np.asarray(car, np.float64)
            self.own_c = np.repeat(np.arange(L), count)
            f, _ = it.field(self.car)
            ell = GC.length_scale(self.car, self.own_c, self.center, self.half, self.depth)
            self.sig = LC.inside_field(f, inside) / ell
            start = np.concatenate([[0], np.cumsum(count)[:-1]])
            cells = SimpleNamespace(idx=np.arange(len(self.car)), start=start, count=np.asarray(count, np.int64),
                                    center=self.center, half=self.half)
            self.lv = coder.leaves(self.car, cells, self.depth, lc.edge_src, lc.dst(), int(np.max(count)))

        def __call__(self, Y, own):
            if stats is None:
                return super().__call__(Y, own)
            mu, sd = stats                            # Coder.code with fixed normalisation statistics
            out = np.empty(len(Y))
            for i in range(0, len(Y), coder.chunk_q):
                y, o = Y[i:i + coder.chunk_q], np.asarray(own[i:i + coder.chunk_q], np.int64)
                p_pt, p_leaf, p_u, p_own = GC.pou_pairs(y, self.lv["center"], self.lv["half"], self.lv["depth"],
                                                        GC.OVERLAP, own=o, workers=16)
                geo = dict(self.lv["geo"], p_pt=p_pt, p_leaf=p_leaf, p_u=p_u, p_own=p_own, q_leaf=o,
                           q_slot=np.zeros(len(y), np.int64), q_gidx=np.zeros(len(y), np.int64), n_q=len(y))
                w = GC.finish(geo, self.lv["idx"], ((self.sig - mu) / sd).astype(np.float32), 1.0,
                              dict(geometry_codec=True), extent=it.ext)
                preds, _ = coder.ev.run([w], collect_tokens=False)
                out[i:i + len(y)] = mu + sd * preds[0]
            ell = GC.length_scale(Y, own, self.center, self.half, self.depth)
            return out * ell
    return CarrierField()


def lattice_stats(it, lc, inside=0.0):
    """mean / std of the lattice carriers' sigma = f / ell (what Coder.code normalises the lattice by)."""
    LC = load_module("levelset_codec", HERE / "levelset_codec.py")
    GC = LC.GC
    center, half, depth = np.asarray(lc.center, np.float64), np.asarray(lc.half, np.float64), np.asarray(lc.depth)
    U = GC.lattice_offsets(3)
    car = (center[:, None, :] + half[:, None, None] * U[None]).reshape(-1, 3)
    own = np.repeat(np.arange(len(center)), len(U))
    sig = LC.inside_field(it.field(car)[0], inside) / GC.length_scale(car, own, center, half, depth)
    return float(sig.mean()), float(sig.std() + 1e-30)


def decode_points(it, fld, fd=0.25, refine=2, cap=24):
    """the eval's signed decode (marching-cubes vertices + Newton refine, thinned) of any field object."""
    LC = load_module("levelset_codec", HERE / "levelset_codec.py")
    X, _ = LC.decode_signed(fld, fld.center, fld.half, it.sbar, fd, refine, cap)
    return LC.LS.thin(X, it.lo, it.sbar)


def evaluate(a):
    """zero-shot: the same model, tree and bits; only the encoder's carriers change (lattice vs SCHEMES)."""
    import zlib
    import torch
    from scipy.spatial.transform import Rotation
    from ariadne.joint.format import JointDataset
    from ariadne.joint.patch_cache import build_patch_cache
    from ariadne.joint.registry import load_registry
    EV = load_module("levelset_shapes_eval", HERE / "levelset_shapes_eval.py")
    MF = load_module("mesh_field", HERE / "mesh_field.py")
    ME = load_module("levelset_mesh_eval", HERE / "levelset_mesh_eval.py")
    LC, LS, GC = EV.LC, EV.LS, EV.GC
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    coder = GC.Coder(a.ckpt, a.device if torch.cuda.is_available() else "cpu")
    log(f"model {a.ckpt} (step {coder.step})")
    schemes = ["lattice"] + [x for x in a.schemes.split(",") if x]
    nmaxes = [int(x) for x in a.nmax.split(",")]
    reg = load_registry()
    for spec in a.runs.split(","):
        name, sel = spec.split(":", 1)
        ds = JointDataset(name)
        patch = reg[name].get("patch") or {}
        bd, md, kn = patch.get("base_div", 8), patch.get("max_depth", 12), patch.get("knn", 12)
        if sel.startswith("="):
            items = [int(x) for x in sel[1:].split(";") if x]
        else:
            rng = np.random.default_rng([a.seed, zlib.crc32(name.encode())])
            items = sorted(rng.choice(ds.n_items("test"), int(sel), replace=False).tolist())
        for i in items:
            f = out / f"{name}_{i}.json"
            if f.exists():
                continue
            t0 = time.time()
            member = int(ds.item("test", i)["member"])
            it = LC.Item(ds, "test", int(i), bd, nearest_side=True, field_k=2)
            R = Rotation.random(random_state=zlib.crc32(f"{name}_{i}_{a.seed}".encode())).as_matrix()
            EV.rotate_item(it, R, True, 2)
            s0, n0 = it.sbar, len(it.P)
            if a.dense_level:                         # opt-in: leaves from a point set of the mesh (as levelset_mesh_eval)
                MF.densify(it, *MF.load_frame(Path(a.meshes) / name / f"{member}.npz", R), a.dense_level, a.seed,
                           a.dense_mode)
            mesh_s = MF.MeshField.from_npz(Path(a.meshes) / name / f"{member}.npz", it.sbar, True, R=R, workers=-1)
            it.field = mesh_s
            rows = []
            for nm in nmaxes:
                lc = build_patch_cache(it.P, (nm,), bd, md, kn, key=f"eval_{name}_{i}")[(nm, 0)]
                _, _, own, two = LS.leaf_info(lc, it.N, len(it.P), 70.0)
                tb, _, _ = GC.octree_bits_leaves(np.asarray(lc.center), np.asarray(lc.half), it.lo, it.ext, bd)
                for sc in schemes:
                    if sc == "lattice":
                        _, X = LC.evaluate_item(it, lc, "signed", a.k, coder, two[own])
                        ncar = 27 * lc.n_leaves
                    else:
                        base, _, norm = sc.partition("+")     # <scheme>+latnorm: the lattice's normalisation
                        car, count = build_carriers(lc, base, it.sbar, it.P, it.N, mesh_s.Sc, mesh_s.fn[mesh_s.Scf])
                        st = lattice_stats(it, lc) if norm == "latnorm" else None
                        X = decode_points(it, carrier_field(it, lc, car, count, coder, st))
                        ncar = int(count.sum())
                    rows.append(dict(label=sc, n_max=nm, leaves=lc.n_leaves, carriers_per_leaf=ncar / lc.n_leaves,
                                     bits_per_point=float((tb + 23 * lc.n_leaves) / len(it.P)),
                                     bits_total=float(tb + 23 * lc.n_leaves),
                                     **ME.mesh_scores(mesh_s, X, it.P, s0 if a.dense_level else it.sbar, two[own],
                                                      max(s0, it.sbar) if a.dense_level else None)))
            f.write_text(json.dumps(dict(dataset=name, item=int(i), member=member, n_points=int(len(it.P)),
                                         sbar=it.sbar, stored_points=n0, stored_sbar=s0, dense_level=a.dense_level,
                                         dense_mode=a.dense_mode if a.dense_level else None,
                                         dense_counts=getattr(it, "densify_counts", None), rows=rows,
                                         seconds=time.time() - t0), indent=1))
            log(f"{name} {i}: {len(it.P):,} pts, {time.time() - t0:.0f} s | " + " | ".join(
                f"n{r['n_max']} {r['label']} {'-' if r['acc'] is None else format(r['acc'], '.3f')}/"
                f"{100 * r['missed']:.0f}%" for r in rows))
    log("done")


def leaf_stats(f, own, L, s):
    """per-leaf near-surface statistics of a carrier set (f in world units)."""
    fs = f / s
    cnt = np.bincount(own, minlength=L)
    near = np.bincount(own, (np.abs(fs) < 0.5).astype(float), L)
    neg = np.bincount(own, (fs < 0).astype(float), L) > 0
    pos = np.bincount(own, (fs > 0).astype(float), L) > 0
    return cnt, near, neg & pos


def item_data(name, i, meshes, n_max, base_div):
    from ariadne.joint.format import JointDataset
    from ariadne.joint.patch_cache import build_patch_cache
    EV = load_module("levelset_shapes_eval", HERE / "levelset_shapes_eval.py")
    MF = load_module("mesh_field", HERE / "mesh_field.py")
    ds = JointDataset(name)
    it = EV.LC.Item(ds, "test", i, base_div, nearest_side=True, field_k=2)
    member = int(ds.item("test", i).get("member", -1))
    mf = MF.MeshField.from_npz(Path(meshes) / name / f"{member}.npz", it.sbar, True, workers=-1)
    lc = build_patch_cache(it.P, (n_max,), base_div, 12, 12, key=f"carriers_{name}_{i}")[(n_max, 0)]
    return ds, it, mf, lc


def render(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pyvista as pv
    pv.OFF_SCREEN = True
    LS = load_module("levelset_geometry", HERE / "levelset_geometry.py")
    AL = load_module("adaptive_leaves_eval", HERE / "adaptive_leaves_eval.py")
    fig_dir = Path(a.fig)
    fig_dir.mkdir(parents=True, exist_ok=True)
    offsets = parse_offsets(a.offsets)
    olab = ", ".join(f"+-{v:g} {u}" for v, u in offsets)
    stats_md = ["| item | leaves | carriers / leaf (lattice / surface) | within 0.5 s of the surface, per leaf | thin-part "
                "leaves: carriers on both sides of the surface | all leaves: both sides |",
                "|---|---:|---:|---:|---:|---:|"]
    for spec in a.items.split(","):
        name, i = spec.split(":")
        i = int(i)
        t0 = time.time()
        ds, it, mf, lc = item_data(name, i, a.meshes, a.nmax, 8)
        s = it.sbar
        center, half = np.asarray(lc.center, np.float64), np.asarray(lc.half, np.float64)
        L = len(center)
        S, SN = mf.S, mf.fn[mf.Sf]
        own_S = own_box(S, center, half)
        Yl, ol = lattice_carriers(center, half)
        Ys, os_, ks = surface_carriers(center, half, S, SN, own_S, a.n_surf, offsets, s)
        fl, fsurf = mf(Yl)[0], mf(Ys)[0]
        spread = AL.normal_spread(lc, it.N)
        two = LS.leaf_info(lc, it.N, len(it.P), 70.0)[3]
        cl, nl, bl = leaf_stats(fl, ol, L, s)
        cs, ns_, bs = leaf_stats(fsurf, os_, L, s)
        stats_md.append(f"| {name} {i} | {L} | {cl.mean():.0f} / {cs.mean():.0f} | {nl.mean():.1f} / {ns_.mean():.1f} | "
                        f"{100 * bl[two].mean():.0f}% / {100 * bs[two].mean():.0f}% ({two.sum()} leaves) | "
                        f"{100 * bl.mean():.0f}% / {100 * bs.mean():.0f}% |")
        log(stats_md[-1])
        # focus leaves: the largest normal spread among well-filled leaves (thin part / sharp edge), and a typical one
        cnt = np.asarray(lc.count)
        full = np.flatnonzero(cnt >= 0.6 * a.nmax)
        fA = int(full[np.argmax(spread[full])]) if len(full) else int(np.argmax(spread))
        med = np.median(spread[full]) if len(full) else np.median(spread)
        fB = int(full[np.argmin(np.abs(spread[full] - med))]) if len(full) else 0
        V, F = mf.V, mf.F
        mesh = pv.PolyData(V, np.hstack([np.full((len(F), 1), 3), F]).ravel())

        def box(l, e=1.0):
            c, h = center[l], half[l] * e
            return pv.Box(bounds=(c[0] - h, c[0] + h, c[1] - h, c[1] + h, c[2] - h, c[2] + h))

        cam_dir = np.array([1.0, 0.75, 0.55])
        cam_dir /= np.linalg.norm(cam_dir)

        def shot(add, focus=None, size=(760, 700)):
            pl = pv.Plotter(off_screen=True, window_size=size, border=False)
            pl.set_background("white")
            add(pl)
            if focus is None:
                pl.view_vector(cam_dir)
                pl.reset_camera()
                pl.camera.zoom(1.15)
            else:
                c, h = center[focus], half[focus]
                pl.camera_position = [tuple(c + 5.2 * h * cam_dir), tuple(c), (0, 0, 1)]
            img = pl.screenshot(return_img=True)
            pl.close()
            return img

        def overview(pl):
            pl.add_mesh(mesh, color="#c8c8c8", smooth_shading=False)
            for l in range(L):
                pl.add_mesh(box(l).extract_all_edges(), color="#d9d9d9", line_width=1)
            pl.add_mesh(box(fA).extract_all_edges(), color="#d62728", line_width=4)
            pl.add_mesh(box(fB).extract_all_edges(), color="#1f77b4", line_width=4)

        def leaf_view(l, which):
            def add(pl):
                clip = mesh.clip_box(box(l, 1.6).bounds, invert=False)
                pl.add_mesh(clip, color="#b0b0b0", opacity=0.35, smooth_shading=False)
                pl.add_mesh(box(l).extract_all_edges(), color="#555555", line_width=2)
                if which == "lattice":
                    m = ol == l
                    Y, f = Yl[m], fl[m] / s
                    sz = 22
                else:
                    m = os_ == l
                    Y, f, k = Ys[m], fsurf[m] / s, ks[m]
                    sz = 13
                    out_ = k == len(offsets)                 # normal segments from -delta_max to +delta_max
                    in_ = k == -len(offsets)
                    if out_.any() and in_.any():
                        seg = np.empty((2 * out_.sum(), 3))
                        seg[0::2], seg[1::2] = Y[out_], Y[in_]
                        pl.add_mesh(pv.line_segments_from_points(seg), color="#777777", line_width=1)
                pc = pv.PolyData(Y)
                pc["f"] = np.sign(f) * np.sqrt(np.minimum(np.abs(f) / a.clim, 1.0))
                if which == "surface":
                    pc = pc.extract_points(k != 0, adjacent_cells=False) if (k != 0).any() else pc
                    pc["f"] = (np.sign(f) * np.sqrt(np.minimum(np.abs(f) / a.clim, 1.0)))[k != 0]
                pl.add_mesh(pc, scalars="f", cmap="RdBu_r", clim=(-1, 1), render_points_as_spheres=True,
                            point_size=sz, show_scalar_bar=False)
                if which == "surface":
                    m0 = (os_ == l) & (ks == 0)
                    pl.add_mesh(pv.PolyData(Ys[m0]), color="#111111", render_points_as_spheres=True, point_size=11)
            return add

        fig = plt.figure(figsize=(17, 11.5), dpi=120)
        gs = fig.add_gridspec(2, 3, width_ratios=[1.05, 1, 1], wspace=0.04, hspace=0.12)
        ax = fig.add_subplot(gs[:, 0])
        ax.imshow(shot(overview, size=(760, 1050)))
        ax.axis("off")
        ax.set_title(f"{name.upper()} {i}: {L} leaves of <= {a.nmax} points\nred = thin / sharp focus leaf, blue = "
                     f"typical leaf", fontsize=10)
        for r, (l, lab) in enumerate(((fA, "thin / sharp leaf"), (fB, "typical leaf"))):
            for c, which in enumerate(("lattice", "surface")):
                axx = fig.add_subplot(gs[r, 1 + c])
                axx.imshow(shot(leaf_view(l, which), focus=l))
                axx.axis("off")
                if which == "lattice":
                    m = ol == l
                    f = fl[m] / s
                    tt = (f"{lab} (normal spread {spread[l]:.0f} deg)\n3x3x3 lattice: 27 carriers, "
                          f"{int((np.abs(f) < 0.5).sum())} within 0.5 s of the surface, {int((f < 0).sum())} inside")
                else:
                    m = os_ == l
                    f = fsurf[m] / s
                    tt = (f"surface-following: {int((m & (ks == 0)).sum())} surface points (black), offsets {olab}\n"
                          f"{int(m.sum())} carriers, {int((np.abs(f) < 0.5).sum())} within 0.5 s, {int((f < 0).sum())} "
                          f"inside")
                axx.set_title(tt, fontsize=9)
        sm = plt.cm.ScalarMappable(cmap="RdBu_r", norm=plt.Normalize(-1, 1))
        cax = fig.add_axes([0.92, 0.3, 0.01, 0.4])
        tv = np.array([-a.clim, -0.5, -0.1, 0, 0.1, 0.5, a.clim])
        cb = fig.colorbar(sm, cax=cax, ticks=np.sign(tv) * np.sqrt(np.abs(tv) / a.clim))
        cb.ax.set_yticklabels([f"{t:g}" for t in tv])
        cb.set_label("signed distance f / spacing (square-root scale; blue = inside)")
        fig.suptitle(f"Encoder carriers: the regular 3x3x3 lattice vs surface-following points (h = leaf half-size; "
                     f"grey segments = the normal lines of the offsets)", fontsize=11)
        p = fig_dir / f"surface_carriers_{name}_{i}.png"
        fig.savefig(p, facecolor="white", bbox_inches="tight")
        plt.close(fig)
        log(f"wrote {p} ({time.time() - t0:.0f} s)")
    (fig_dir / "surface_carriers_stats.md").write_text("\n".join(stats_md) + "\n")
    print("\n".join(stats_md))


def report(a):
    rows = []
    for f in sorted(Path(a.out).glob("*.json")):
        js = json.loads(f.read_text())
        rows += [dict(r, dataset=js["dataset"], item=js["item"]) for r in js["rows"]]
    md = ["| dataset | leaves | carriers | items | carriers / leaf | bits/pt | acc (mesh) | missed | stray |",
          "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for ds in sorted({r["dataset"] for r in rows}) + ["all"]:
        for nm in sorted({r["n_max"] for r in rows}):
            for lab in dict.fromkeys(r["label"] for r in rows):
                sel = [r for r in rows if (ds == "all" or r["dataset"] == ds) and r["n_max"] == nm and r["label"] == lab]
                if not sel:
                    continue
                m = lambda k: np.nanmean([np.nan if r[k] is None else r[k] for r in sel])   # noqa: E731
                md.append(f"| {ds} | {nm} | {lab} | {len(sel)} | {m('carriers_per_leaf'):.0f} | {m('bits_per_point'):.2f} | "
                          f"{m('acc'):.3f} | {100 * m('missed'):.2f}% | {100 * m('stray'):.2f}% |")
    txt = "\n".join(md) + "\n"
    print(txt)
    (Path(a.out) / "summary_table.md").write_text(txt)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["render", "eval", "report"])
    ap.add_argument("--items", default="abc:688,abc:214,abc:928,thingi10k:472")
    ap.add_argument("--runs", default="abc:24,thingi10k:24,gso:24", help="eval: as levelset_mesh_eval.py")
    ap.add_argument("--ckpt", default="/path/to/work/ariadne/AE/Ariadne_lsft_mesh_signed/ckpt_final.pt")
    ap.add_argument("--schemes", default="surf80,surf36,latsurf", help="eval: carrier schemes besides the lattice")
    ap.add_argument("--nmax", default="32", help="render: one n_max; eval: a list")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="/path/to/scratch/ariadne/levelset_mesh/carriers_eval")
    ap.add_argument("--meshes", default="/path/to/scratch/ariadne/shapes/meshes")
    ap.add_argument("--n-surf", type=int, default=16)
    ap.add_argument("--offsets", default="0.25s,1s",
                    help="render: normal offsets, <v>s = v median spacings, <v>h = v leaf half-sizes")
    ap.add_argument("--clim", type=float, default=1.5)
    ap.add_argument("--dense-level", type=int, default=0,
                    help="eval, opt-in: leaves from a point set of the mesh at this corpus level (mesh_field.densify); "
                         "metrics in the stored spacing, as levelset_mesh_eval.py --dense-level")
    ap.add_argument("--dense-mode", choices=["iso", "vfill"], default="vfill", help="--dense-level point set")
    ap.add_argument("--fig", default="renders/mesh_target/carriers")
    a = ap.parse_args()
    if a.mode == "render":
        a.nmax = int(a.nmax)
        render(a)
    elif a.mode == "eval":
        evaluate(a)
    else:
        report(a)


if __name__ == "__main__":
    main()
