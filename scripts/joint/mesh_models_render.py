#!/usr/bin/env python
"""Renders of shape-corpus reconstructions by the mesh-target level-set models (20 Oct 2026): per item, the original
mesh, the exact field, and each model, as SURFACES (zero level of the decoded field by marching cubes on a grid
restricted to the leaf boxes; unsigned fields: the level d = --ulevel spacings, a thin shell around the decoded
surface) and as POINTS (the decoded samples the eval scores), coloured by the distance to the original mesh.
Items, rotations and leaves as levelset_mesh_eval.py (seeded rotation; display rotated back).

decode (GPU): --model LABEL=CKPT:TARGET:KIND (as levelset_mesh_eval.py; KIND phase<W> = the signed mesh distance squashed
to W s tanh(f / (W s)), exact rows also store the band's inner edge f = -W s, drawn as a third row) -> <out>/<dataset>_<item>.npz
render (login node, VTK): <fig>/mesh_models_<dataset>_<item>.png
Opt-in (22 Oct 2026): decode --store-closest also stores each surface vertex's / sample's closest true-surface point;
render --amplify K then draws them K x farther from it (deviations magnified; colour stays the true distance, so pass
--clim 1 / K); merge --parts d1,d2,... joins per-model decode outputs of the same items (one job per model) into --out.

  JOINT_REGISTRY=ariadne/joint/registry_new_shapes.yaml python scripts/joint/mesh_models_render.py decode \
      --items abc:214 --model mesh_signed=$AE/Ariadne_lsft_mesh_signed/ckpt_final.pt:mesh:signed ... --out <dir>
  python scripts/joint/mesh_models_render.py render --items abc:214 --out <dir> --fig renders/mesh_target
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
ORDER = ["exact_cfd", "exact_cfd_tri", "cfd_prev", "corpus_signed", "recipe_points", "recipe_surface",
         "recipe_mesh", "recipe_latsurf_points", "recipe_latsurf", "enc_tokens", "search_tokens", "search_valley", "cfd_symthin", "cfd_surf80", "cfd_shapes_mix", "lattice", "surf36", "surf80", "latsurf", "exact_points", "old_points_target", "exact_mesh_signed", "mesh_signed", "exact_mesh_unsigned", "mesh_unsigned",
         "exact_phase1", "mesh_phase1", "exact_phase0.5", "mesh_phase0.5", "exact_phase0.25", "mesh_phase0.25"]
TITLE = {"exact_cfd_tri": "exact field: signed distance\nto the triangulated surface",
         "cfd_prev": "previous CFD model\n(trained on SuperWing + DrivAerNet)",
         "corpus_signed": "previous shape-corpus model\n(signed mesh distance, 24k steps)",
         "recipe_points": "new recipe (vertex + fill leaves,\ngradient 0.3, 96k), point field",
         "recipe_surface": "new recipe, fed the distance\nto the triangulated surface",
         "recipe_mesh": "new recipe (run A: vertex + fill\nleaves, gradient 0.3, 96k)",
         "recipe_latsurf": "run B: run A + lattice\n+ surface carriers",
         "recipe_latsurf_points": "run B (lattice + surface\ncarriers), point field",
         "enc_tokens": "signed mesh model,\nthe encoder's tokens", "search_tokens": "same model,\nsearched tokens (same bits)",
         "search_valley": "searched tokens\n+ valley search (0.3 s)", "cfd_surf80": "CFD level-set model trained\nwith surface-following carriers", "lattice": "signed mesh model,\nencoder sees the 3x3x3 lattice", "surf36": "same model (zero-shot),\n12 surface pts +- 0.5 s",
         "surf80": "same model (zero-shot),\n16 surface pts +- 0.25, 1 s", "latsurf": "same model (zero-shot),\nlattice + 16 surface pts +- 0.25 s",
         "exact_cfd": "exact field: target built\nfrom the points (as trained)",
         "cfd_symthin": "level-set model trained\non SuperWing + DrivAerNet++", "cfd_shapes_mix": "level-set model trained\non CFD + shape corpus",
         "exact_mesh_signed": "exact field: signed\ndistance to the mesh", "exact_mesh_unsigned": "exact field: absolute\ndistance to the mesh",
         "exact_points": "exact field: OLD target\n(built from the points)", "mesh_signed": "model trained on the\nsigned mesh distance",
         "mesh_unsigned": "model trained on the\nabsolute mesh distance", "old_points_target": "OLD model (target built\nfrom the points)"}


def title(col, meta):
    if col in TITLE:
        return TITLE[col]
    w = meta.get(col, {}).get("W")
    if w is not None:
        return (f"exact field: phase field\nW = {w:g} s, W tanh(f / W)" if col.startswith("exact")
                else f"model trained on the\nphase field, W = {w:g} s")
    return col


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


def decode(a):
    import torch
    from scipy.spatial.transform import Rotation
    from ariadne.joint.format import JointDataset
    from ariadne.joint.patch_cache import build_patch_cache
    from ariadne.joint.registry import load_registry
    EV = load_module("levelset_shapes_eval", HERE / "levelset_shapes_eval.py")
    MF = load_module("mesh_field", HERE / "mesh_field.py")
    SR = load_module("sidepatch_render", HERE / "sidepatch_render.py")
    LC, LS, GC = EV.LC, EV.LS, EV.GC
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = a.device if torch.cuda.is_available() else "cpu"
    reg = load_registry()
    methods, coders = [], {}
    for m in a.model:
        lab, rest = m.split("=", 1)
        ck, target, kind = rest.rsplit(":", 2)
        if ck != "exact" and ck not in coders:
            coders[ck] = GC.Coder(ck, dev)
        kind, _, carriers = kind.partition("@")                       # signed@<scheme>: surface_carriers.SCHEMES
        sq = float(kind[5:]) if kind.startswith("phase") else 0.0      # phase<W>: --field-squash W (signed)
        ins = float(kind[6:]) if kind.startswith("inside") else 0.0    # inside<K>: --inside-slope K (signed)
        cor = float(kind[6:]) if kind.startswith("corner") else 0.0    # corner<K>: --corner-slope K (signed)
        methods.append((lab, ck, target, "signed" if (sq or ins or cor) else kind, sq, carriers, ins, cor))
    for spec in a.items.split(","):
        name, i = spec.split(":")
        i = int(i)
        t0 = time.time()
        ds = JointDataset(name)
        patch = reg[name].get("patch") or {}
        bd, md, kn = patch.get("base_div", 8), patch.get("max_depth", 12), patch.get("knn", 12)
        member = int(ds.item("test", i).get("member", -1))
        it = LC.Item(ds, "test", i, bd, nearest_side=True, field_k=2)
        if a.truth_tri:                               # no cached source mesh: the triangulated true points, stored frame
            GS = load_module("geometry_surface_render", HERE / "geometry_surface_render.py")
            R = np.eye(3)
            lc64 = ds.cache("test", i, 64, 0)
            shape = GS.grid_shape(it.P, it.sbar)      # structured items (SuperWing): the grid's own quads
            if shape is not None:
                ni, nj = shape
                q = np.arange(ni * nj).reshape(ni, nj)
                a0, b0, c0, d0 = q[:-1, :-1].ravel(), q[:-1, 1:].ravel(), q[1:, 1:].ravel(), q[1:, :-1].ravel()
                T = np.concatenate([np.stack([a0, b0, c0], 1), np.stack([a0, c0, d0], 1)])
            else:
                T = GS.triangulate(it.P, it.N, lc64, GS.charts(it.P, it.N, lc64), it.sbar)
            # wind every triangle outward by the stored normals (distances unchanged; makes the sign usable as a target)
            T = np.asarray(T, np.int64)
            fn = np.cross(it.P[T[:, 1]] - it.P[T[:, 0]], it.P[T[:, 2]] - it.P[T[:, 0]])
            flip = (fn * it.N[T].sum(1)).sum(1) < 0
            T[flip] = T[flip][:, [0, 2, 1]]
            mesh_s = mesh_u = MF.MeshField(it.P, T, it.sbar, True, workers=-1)
            log(f"{name} {i}: true surface = {len(T):,} triangles of the {len(it.P):,} true points")
        else:
            mp = Path(a.meshes) / name / f"{member}.npz"
            R = Rotation.random(random_state=zlib.crc32(f"{name}_{i}_{a.seed}".encode())).as_matrix()
            EV.rotate_item(it, R, True, 2)
            s_stored = it.sbar
            if a.dense_level:                         # opt-in: leaves from a dense iso sampling of the mesh
                m0 = MF.MeshField.from_npz(mp, it.sbar, True, R=R, workers=-1)
                MF.densify(it, m0.V, m0.F, a.dense_level, a.seed, a.dense_mode)
            mesh_s = MF.MeshField.from_npz(mp, it.sbar, True, R=R, workers=-1)
            mesh_u = MF.MeshField.from_npz(mp, it.sbar, False, R=R, workers=-1)
        point_field = it.field
        lc = build_patch_cache(it.P, (a.nmax,), bd, md, kn, key=f"eval_{name}_{i}")[(a.nmax, 0)]
        _, _, own, two = LS.leaf_info(lc, it.N, len(it.P), 70.0)
        center, half = np.asarray(lc.center, np.float64), np.asarray(lc.half, np.float64)
        s = it.sbar
        # metric / colour spacing: the stored one (comparable with the stored-point figures); missed within the larger
        # of the stored and the resampled spacing (decoded samples are thinned at the resampled one)
        sm = s_stored if (a.dense_level and not a.truth_tri) else s
        s_miss = max(sm, s)
        lo, hi = it.P.min(0) - 2 * s, it.P.max(0) + 2 * s
        res = max(a.res * s, float((hi - lo).max()) / a.max_grid)
        z = dict(P=(it.P @ R).astype(np.float32), N=(it.N @ R).astype(np.float32), sbar=s,
                 mesh_V=(mesh_s.V @ R).astype(np.float32), mesh_F=mesh_s.F.astype(np.int32))
        meta = dict(dataset=name, item=i, member=member, tag=ds.item("test", i)["tag"], n_points=int(len(it.P)),
                    truth="points" if a.truth_tri else "mesh", dense_level=a.dense_level, metric_sbar=sm,
                    dense_mode=a.dense_mode, dense_counts=getattr(it, "densify_counts", None),
                    resampled_sbar=s,
                    leaves=int(len(center)), nmax=a.nmax, labels=[m[0] for m in methods], ulevel=a.ulevel)
        ts_cache = {}
        for lab, ck, target, kind, sq, carriers, ins, cor in methods:
            it.field = point_field if target == "points" else (mesh_s if kind == "signed" else mesh_u)
            if cor:
                it.field = MF.SharpField(it.field, cor)
            coder = None if ck == "exact" else coders[ck]
            carriers, _, vopt = carriers.partition("+v")   # '<carriers>+v<tau>': also the decode's valley search
            vt = float(vopt) if vopt else 0.0
            if carriers in ("search", "enc"):           # opt-in: encode-time token search (or the encoder's tokens)
                TS = load_module("token_search", HERE / "token_search.py")
                if ck not in ts_cache:
                    ts_cache[ck] = TS.TokenSearch(coder)
                fs, f0, sinfo = TS.search_field(it, lc, coder, ts_cache[ck], mesh_s)
                fld = fs if carriers == "search" else f0
                X, _ = LC.decode_signed(fld, fld.center, fld.half, it.sbar, valley=vt)
                X = LS.thin(X, it.lo, it.sbar)
                tb, _, _ = GC.octree_bits_leaves(center, half, it.lo, it.ext, bd)
                row = dict(bits_per_point=float((tb + 23 * len(center)) / len(it.P)))
                log(f"{name} {i} {lab}: search objective {sinfo['loss'][0]:.4f} -> {sinfo['loss'][-1]:.4f}, "
                    f"{100 * sinfo['changed']:.0f}% of tokens changed")
            elif carriers:                            # opt-in: the encoder sees surface-following carriers
                SC = load_module("surface_carriers", HERE / "surface_carriers.py")
                S_, SN_ = (None, None) if a.truth_tri else (mesh_s.Sc, mesh_s.fn[mesh_s.Scf])   # as trained
                car, count = SC.build_carriers(lc, carriers, it.sbar, it.P, it.N, S_, SN_)
                fld = SC.carrier_field(it, lc, car, count, coder, SC.lattice_stats(it, lc, ins), ins)
                X = SC.decode_points(it, fld)
                tb, _, _ = GC.octree_bits_leaves(center, half, it.lo, it.ext, bd)
                row = dict(bits_per_point=float((tb + 23 * len(center)) / len(it.P)))
            else:
                row, X = LC.evaluate_item(it, lc, kind, a.k, coder, two[own], squash=sq,
                                          bisect=a.bisect if kind == "signed" else 0, inside=ins)
                fld = LC.AsField(it, lc, kind, a.k, coder, squash=sq, inside=ins)
            if kind == "signed":
                fn = fld
            else:                                     # unsigned: decoded s = d^2 / 2 -> shell d = ulevel spacings
                fn = lambda Y, o, f_=fld: np.sqrt(2 * np.maximum(f_(Y, o), 0.0)) - a.ulevel * s       # noqa: E731
            if a.surface == "leaves":                 # opt-in: per-leaf extraction (large items)
                V, Fc = SR.mc_leaves(fn, center, half, a.leaf_res * s)
            else:
                V, Fc = SR.mc_surface(fn, center, half, lo, hi, res, band_only=not a.fill_outside)
            cX, _, dX = mesh_s.closest(X) if len(X) else (np.zeros((0, 3)), None, np.zeros(0))
            cV, _, dV = mesh_s.closest(V) if len(V) else (np.zeros((0, 3)), None, np.zeros(0))
            if a.store_closest:                       # opt-in: closest true-surface points (render --amplify)
                z[f"{lab}_cX"], z[f"{lab}_cV"] = (cX @ R).astype(np.float32), (cV @ R).astype(np.float32)
            z[f"{lab}_X"], z[f"{lab}_dX"] = (X @ R).astype(np.float32), (dX / sm).astype(np.float32)
            z[f"{lab}_V"], z[f"{lab}_F"], z[f"{lab}_dV"] = (V @ R).astype(np.float32), Fc.astype(np.int32), (dV / sm).astype(np.float32)
            near = dX / sm < 3
            from scipy.spatial import cKDTree
            dc = cKDTree(X).query(it.P)[0] / s_miss if len(X) else np.full(len(it.P), np.inf)
            meta[lab] = dict(acc=float((dX / sm)[near].mean()) if near.any() else None, missed=float((dc > 1).mean()),
                             n=int(len(X)), bits=row["bits_per_point"])
            if sq:                                    # the band's inner edge f = -W (where the target saturates inside)
                meta[lab]["W"] = sq
                if ck == "exact":
                    try:
                        Vi, Fi = SR.mc_surface(lambda Y, o: mesh_s(Y)[0] + sq * s, center, half, lo, hi, res,
                                                band_only=not a.fill_outside)
                    except ValueError:                # the field never reaches -W: every part is thinner than 2 W
                        Vi, Fi = np.zeros((0, 3)), np.zeros((0, 3), np.int64)
                    z[f"{lab}_inV"], z[f"{lab}_inF"] = (Vi @ R).astype(np.float32), Fi.astype(np.int32)
            log(f"{name} {i} {lab}: {len(X):,} samples, acc {meta[lab]['acc']}, missed {meta[lab]['missed']:.3f}, "
                f"{len(Fc):,} triangles")
        it.field = point_field
        np.savez(out / f"{name}_{i}.npz", meta=json.dumps(meta), **z)
        log(f"  {time.time() - t0:.0f} s")


def render(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pyvista as pv
    pv.OFF_SCREEN = True
    out, fig_dir = Path(a.out), Path(a.fig)
    fig_dir.mkdir(parents=True, exist_ok=True)
    for spec in a.items.split(","):
        f = out / f"{spec.replace(':', '_')}.npz"
        z = np.load(f)
        meta = json.loads(str(z["meta"]))
        labels = sorted(meta["labels"], key=lambda l: ORDER.index(l) if l in ORDER else len(ORDER))
        cols = ["mesh"] + labels
        band = [c for c in labels if f"{c}_inV" in z.files]
        nrow = 3 if band else 2                         # phase-field targets: + the band's inner edge f = -W
        fig, axs = plt.subplots(nrow, len(cols), figsize=(3.6 * len(cols), 3.8 * nrow), dpi=130, squeeze=False)
        cam = None
        s_m = float(meta.get("metric_sbar") or z["sbar"])

        def amplified(D):                               # --amplify, displacement capped at --amplify-cap spacings
            D = a.amplify * D
            if a.amplify_cap:
                n = np.linalg.norm(D, axis=1, keepdims=True)
                D = D * np.minimum(1.0, a.amplify_cap * s_m / np.maximum(n, 1e-30))
            return D

        def shot(add):
            nonlocal cam
            pl = pv.Plotter(off_screen=True, window_size=(700, 650), border=False)
            pl.set_background("white")
            add(pl)
            if cam is None:
                pl.view_isometric()
                pl.camera.azimuth = 30
                pl.camera.elevation = 15
                pl.camera.zoom(a.zoom)
            else:
                pl.camera_position, pl.camera.view_angle = cam
            img = pl.screenshot(return_img=True)
            cam = (pl.camera_position, pl.camera.view_angle)
            pl.close()
            return img
        for c, col in enumerate(cols):
            for r in range(nrow):
                if r == 2:
                    ax = axs[r][c]
                    ax.axis("off")
                    if col in band:
                        Vi, Fi = z[f"{col}_inV"].astype(np.float64), z[f"{col}_inF"].astype(np.int64)
                        V0, F0 = z["mesh_V"].astype(np.float64), z["mesh_F"].astype(np.int64)
                        m0 = pv.PolyData(V0, np.hstack([np.full((len(F0), 1), 3), F0]).ravel())

                        def add_in(pl, Vi=Vi, Fi=Fi, m0=m0):
                            pl.add_mesh(m0, color="#bbbbbb", opacity=0.18, smooth_shading=False)
                            if len(Fi):
                                pl.add_mesh(pv.PolyData(Vi, np.hstack([np.full((len(Fi), 1), 3), Fi]).ravel()),
                                            color="#2c5f9e", smooth_shading=True, specular=0.2, ambient=0.3)
                        ax.imshow(shot(add_in))
                        ax.set_title(f"band's inner edge f = -{meta[col]['W']:g} s (blue; grey = mesh)\nmissing where "
                                     f"the part is thinner than {2 * meta[col]['W']:g} s", fontsize=8.5)
                    elif c == 0:
                        ax.text(0.5, 0.5, "phase-field targets only:\nthe surface where the target\nsaturates inside "
                                "(tanh(f / W) < -0.76)", ha="center", va="center", fontsize=9, transform=ax.transAxes)
                    continue
                if col == "mesh":
                    if r == 0:
                        V, F = z["mesh_V"].astype(np.float64), z["mesh_F"].astype(np.int64)
                        m = pv.PolyData(V, np.hstack([np.full((len(F), 1), 3), F]).ravel())
                        img = shot(lambda pl, m=m: pl.add_mesh(m, color="#c8c8c8", smooth_shading=False, specular=0.3,
                                                                 ambient=0.25))
                        tt = (f"true surface (triangulated\nstored points), {len(F):,} triangles"
                              if meta.get("truth") == "points" else f"original mesh\n{len(F):,} triangles")
                    else:
                        P = z["P"].astype(np.float64)
                        img = shot(lambda pl, P=P: pl.add_points(P, color="#333333", render_points_as_spheres=True,
                                                                 point_size=a.point_size))
                        tt = f"stored samples\n{len(P):,} points"
                else:
                    mm = meta[col]
                    if r == 0:
                        V, F, d = z[f"{col}_V"].astype(np.float64), z[f"{col}_F"].astype(np.int64), z[f"{col}_dV"]
                        if a.amplify != 1 and f"{col}_cV" in z.files:       # opt-in: deviations magnified
                            C = z[f"{col}_cV"].astype(np.float64)
                            V = C + amplified(V - C)
                        if len(F):
                            m = pv.PolyData(V, np.hstack([np.full((len(F), 1), 3), F]).ravel())
                            m["d"] = d
                            img = shot(lambda pl, m=m: pl.add_mesh(m, scalars="d", cmap="viridis", clim=(0, a.clim),
                                                                   show_scalar_bar=False, smooth_shading=True,
                                                                   specular=0.2, ambient=0.25))
                        else:
                            img = np.ones((650, 700, 3))
                        unsigned = "unsigned" in col
                        tt = (f"{title(col, meta)}\n" + (f"shell |d| = {meta['ulevel']:g} s" if unsigned else
                                                          "zero level"))
                    else:
                        X, d = z[f"{col}_X"].astype(np.float64), z[f"{col}_dX"]
                        if a.amplify != 1 and f"{col}_cX" in z.files:
                            C = z[f"{col}_cX"].astype(np.float64)
                            X = C + amplified(X - C)
                        img = shot(lambda pl, X=X, d=d: pl.add_points(X, scalars=np.minimum(d, a.clim), cmap="viridis",
                                                                      clim=(0, a.clim), render_points_as_spheres=True,
                                                                      point_size=a.point_size, show_scalar_bar=False))
                        acc = "-" if mm["acc"] is None else f"{mm['acc']:.3f}"
                        tt = f"decoded samples: {mm['n']:,}\nacc {acc} s, missed {100 * mm['missed']:.0f}%"
                ax = axs[r][c]
                ax.imshow(img)
                ax.axis("off")
                ax.set_title(tt, fontsize=8.5)
        dl = meta.get("dense_level")
        fig.suptitle(f"{meta['dataset'].upper()} {meta['item']} ({meta['tag']}" + (
                     (f"; leaves from the mesh's vertices + fill at level {dl}" if meta.get("dense_mode") == "vfill" else
                      f"; leaves from a level-{dl} resampling of the mesh") if dl else "") + f", {meta['n_points']:,} points, "
                     f"{meta['leaves']} leaves of <= {meta['nmax']} points, one 23-bit token each);\ncolour = distance "
                     f"to the {'true surface' if meta.get('truth') == 'points' else 'original mesh'} (0-{a.clim:g} "
                     f"{'STORED ' if dl else ''}spacings)"
                     + (f"; deviations from it drawn {a.amplify:g}x larger" if a.amplify != 1 else "")
                     + (f" (at most {a.amplify_cap:g} spacings)" if a.amplify != 1 and a.amplify_cap else ""), fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        p = fig_dir / f"mesh_models_{f.stem}{a.tag}.png"
        fig.savefig(p, facecolor="white")
        plt.close(fig)
        log("wrote", p)


def merge(a):
    """Opt-in: join per-model decode outputs (--parts dirs, same items / leaves) into one npz per item in --out."""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for spec in a.items.split(","):
        stem = spec.replace(":", "_")
        zs = [np.load(Path(d) / f"{stem}.npz") for d in a.parts.split(",")]
        metas = [json.loads(str(z["meta"])) for z in zs]
        base = {k: zs[0][k] for k in ("P", "N", "sbar", "mesh_V", "mesh_F")}
        meta = dict(metas[0], labels=[])
        z_out = dict(base)
        for z, m in zip(zs, metas):
            if z["P"].shape != base["P"].shape or m["leaves"] != metas[0]["leaves"]:
                raise SystemExit(f"{stem}: parts differ (points / leaves)")
            for lab in m["labels"]:
                meta["labels"].append(lab)
                meta[lab] = m[lab]
                z_out.update({k: z[k] for k in z.files if k.startswith(f"{lab}_")})
        np.savez(out / f"{stem}.npz", meta=json.dumps(meta), **z_out)
        log(f"merged {stem}: {meta['labels']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["decode", "render", "merge"])
    ap.add_argument("--items", default="abc:214")
    ap.add_argument("--model", action="append", default=[])
    ap.add_argument("--meshes", default="/path/to/scratch/ariadne/shapes/meshes")
    ap.add_argument("--nmax", type=int, default=32)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--res", type=float, default=0.25, help="surface grid spacing (spacings)")
    ap.add_argument("--max-grid", type=int, default=420)
    ap.add_argument("--ulevel", type=float, default=0.3, help="unsigned fields: shell level (spacings)")
    ap.add_argument("--clim", type=float, default=1.0)
    ap.add_argument("--zoom", type=float, default=1.0)
    ap.add_argument("--point-size", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dense-mode", choices=["iso", "vfill"], default="iso",
                    help="--dense-level point set: iso resampling, or vfill = mesh vertices + large-triangle centroids "
                         "+ fill (mesh_field.vertex_fill_points)")
    ap.add_argument("--dense-level", type=int, default=0,
                    help="opt-in: leaves from an iso sampling of the mesh at corpus level L (mesh_field.densify)")
    ap.add_argument("--surface", choices=["grid", "leaves"], default="grid",
                    help="surfaces by marching cubes on one grid over the item (grid) or per leaf (leaves: large items)")
    ap.add_argument("--leaf-res", type=float, default=0.5, help="--surface leaves: lattice spacing (spacings)")
    ap.add_argument("--truth-tri", action="store_true",
                    help="datasets without cached source meshes (SuperWing, DrivAerNet++, NASA CRM): the reference "
                         "surface = geometry_surface_render's triangulation of the true points; no rotation")
    ap.add_argument("--fill-outside", action="store_true",
                    help="old surfaces: marching cubes also on the nearest-value fill outside the leaf boxes (fins)")
    ap.add_argument("--bisect", type=int, default=0, help="opt-in: signed decoded samples by B edge bisections")
    ap.add_argument("--store-closest", action="store_true",
                    help="decode, opt-in: also store the closest true-surface points (render --amplify)")
    ap.add_argument("--amplify", type=float, default=1.0,
                    help="render, opt-in: draw decoded surfaces / samples this many times farther from the truth")
    ap.add_argument("--amplify-cap", type=float, default=0.0,
                    help="render, opt-in: cap the drawn (amplified) displacement at this many spacings")
    ap.add_argument("--tag", default="", help="render: figure file-name suffix")
    ap.add_argument("--parts", default="", help="merge: per-model decode output dirs (comma list)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fig", default="renders/mesh_target")
    a = ap.parse_args()
    {"decode": decode, "render": render, "merge": merge}[a.mode](a)


if __name__ == "__main__":
    main()
