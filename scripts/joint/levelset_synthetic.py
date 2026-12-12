#!/usr/bin/env python
"""Controlled sharpness test of the geometry codecs on synthetic surfaces (18 Oct 2026).

The user asked for "several examples of curves" coded "as they become sharper". Synthetic point clouds with a roughly
isotropic spacing s = 1 and exact outward normals; the sharpness is the radius of curvature R in units of s:
  cyl      an array of parallel cylinders of radius R (one curvature direction), R in 1 .. 100;
  sph      an array of spheres of radius R (doubly curved), R in 1 .. 100;
  fil<a>   a fillet: two half-planes meeting at an interior angle a (90; also 45, 135), joined by a circular arc of
           radius R, extruded; R = 0 is a sharp crease;
  le       a leading edge: an extruded ellipse with semi-axes A (chord / 2) and B (thickness / 2), leading-edge radius
           R = B^2 / A; swept at thickness 20 s (le_t20) and, separately, the thickness at chord 100 s (le_c100: two
           skins 1 .. 16 spacings apart).
Every item is coded exactly like a real test item: the octree leaves of build_patch_cache (n_max 16 / 32 / 64,
base_div 8), bits per point as for the real items. Methods:
  ls_ft          the side-aware signed level-set fine-tune (default $AE/Ariadne_lsft_sdn3; --ls LABEL=CKPT:FIELD_K,
                 repeatable, adds others such as the 4- / 2-neighbour fields; --ls-squash LABEL=C for a model
                 trained with train_levelset_ft.py --field-squash C)
  ls_exact_k<k>  the exact side-aware field with k neighbours through the same dense decoder (no tokenizer)
  hf_ft          the height-field Ariadne fine-tune ($AE/Ariadne_hfft_ext), heightfield_ariadne functions unchanged
  hf_exact       the height-field floor (heightfield_geometry.run_config, bilinear 3 x 3, 8-bit normals)
  gpcc           G-PCC at the octree depth whose rate is closest to the level set's at 32-point leaves (the better of
                 raw and + MLS)
Every item is rigidly rotated by a fixed random rotation (seeded by its name) before coding: an axis-aligned flat sheet
lies exactly on the bounding-box faces, i.e. on octree leaf faces, where a tiny decoding offset clips the whole sheet
away (first run, 18 Oct). Distances and plots are computed back in the shape's own frame.
Free edges of open shapes (extrusion ends, fillet strip ends) are excluded: a level set extends a sheet past its edge,
which is not a curvature effect; samples whose nearest true point lies within 3 s of a free edge are not scored and
completeness is over the interior points.
Error = the TRUE distance of each decoded sample to the analytic surface (not the nearest true point's tangent plane),
over samples within 3 s of a true point, in units of s; completeness = true points -> nearest decoded sample;
per leaf (n_max 32) the error of the samples nearest to its points against kappa_max h (the true curvature x the leaf
half-size).

  python scripts/joint/levelset_synthetic.py run --families fil90,le_t20 --out $SCRATCH/ariadne/levelset_synth
  python scripts/joint/levelset_synthetic.py report --out $SCRATCH/ariadne/levelset_synth --render renders/levelset_curvature
"""
from __future__ import annotations

import argparse
import copy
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

from ariadne.joint.patch_cache import build_patch_cache                             # noqa: E402


def load_module(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


CV = load_module("levelset_curvature", HERE / "levelset_curvature.py")
LC, LS, GC = CV.LC, CV.LS, CV.GC
AE = CV.AE
FAMILIES = {
    "cyl": [1, 2, 3, 5, 10, 30, 100],
    "sph": [1, 2, 3, 5, 10, 30, 100],
    "fil90": [0, 0.5, 1, 2, 3, 5, 10, 30, 100],
    "fil45": [0, 1, 3, 10, 30],
    "fil135": [0, 1, 3, 10, 30],
    "le_t20": [0.5, 1, 2, 3, 5, 10],
    "le_c100": [1, 2, 4, 8, 16],                 # thickness / s at chord 100 s
}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ── synthetic surfaces ───────────────────────────────────────────────────────────────────────────────────────────────
def resample(curve, s=1.0):
    """Dense 2-D polyline -> points at arc-length spacing s (closed curves: last point = first point)."""
    seg = np.linalg.norm(np.diff(curve, axis=0), axis=1)
    t = np.concatenate([[0], np.cumsum(seg)])
    n = max(int(round(t[-1] / s)), 3)
    u = np.linspace(0, t[-1], n + 1)
    return np.stack([np.interp(u, t, curve[:, 0]), np.interp(u, t, curve[:, 1])], 1), t[-1]


def extrude(xy, nxy, kap, length, s=1.0):
    """2-D cross-section samples (+ normals, curvature) -> 3-D points extruded along z at spacing s."""
    z = np.arange(0.0, length + 1e-9, s)
    P = np.concatenate([np.c_[xy, np.full(len(xy), zz)] for zz in z])
    N = np.concatenate([np.c_[nxy, np.zeros(len(xy))] for _ in z])
    return P, N, np.tile(kap, len(z))


def fillet_curve(alpha_deg, R, W, dense=0.02):
    """Two half-planes of length W meeting at interior angle alpha, joined by an arc of radius R -> dense 2-D polyline
    with normals (outward = convex side) and curvature."""
    beta = np.radians(180.0 - alpha_deg)                       # turning angle
    if R <= 0:
        a = np.array([[-W, 0.0], [0.0, 0.0]])
        d2 = np.array([np.cos(beta), np.sin(beta)])
        pts = np.concatenate([np.linspace(a[0], a[1], int(W / dense)),
                              np.linspace([0, 0], W * d2, int(W / dense))[1:]])
    else:
        th = np.linspace(0, beta, max(int(R * beta / dense), 2))
        arc = np.stack([R * np.sin(th), R * (1 - np.cos(th))], 1)
        end = arc[-1]
        d2 = np.array([np.cos(beta), np.sin(beta)])
        pts = np.concatenate([np.linspace([-W, 0.0], [0.0, 0.0], int(W / dense))[:-1], arc,
                              np.linspace(end, end + W * d2, int(W / dense))[1:]])
    return pts


def ellipse_curve(A, B, dense=0.02):
    per = np.pi * (3 * (A + B) - np.sqrt((3 * A + B) * (A + 3 * B)))
    th = np.linspace(0, 2 * np.pi, max(int(per / dense), 64))
    return np.stack([A * np.cos(th), B * np.sin(th)], 1)


def curve_normals_kappa(xy):
    """Normals (rotated tangents, oriented outward later) and curvature of a polyline from finite differences."""
    d1 = np.gradient(xy, axis=0)
    d2 = np.gradient(d1, axis=0)
    sp = np.linalg.norm(d1, axis=1)
    t = d1 / np.maximum(sp, 1e-12)[:, None]
    n = np.stack([t[:, 1], -t[:, 0]], 1)
    kap = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.maximum(sp, 1e-12) ** 3
    return n, kap


def make(family, x, s=1.0, target=18000):
    """-> dict(P, N, kappa, ref, kind, ...): ref = what the exact surface distance needs."""
    if family in ("cyl", "sph"):
        R = float(x)
        if family == "cyl":
            nth = max(int(round(2 * np.pi * R / s)), 8)
            th = np.arange(nth) * 2 * np.pi / nth
            ring = np.stack([R * np.cos(th), R * np.sin(th)], 1)
            L = 60.0
            P1, N1, K1 = extrude(ring, ring / R, np.full(nth, 1 / R), L, s)
        else:
            n = max(int(round(4 * np.pi * R * R / s ** 2)), 12)
            i = np.arange(n) + 0.5
            phi, th = np.arccos(1 - 2 * i / n), np.pi * (1 + 5 ** 0.5) * i
            S = np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)
            P1, N1, K1 = R * S, S, np.full(n, 1 / R)
        copies = max(1, int(np.ceil(target / len(P1))))
        side = int(np.ceil(copies ** (1 / 2 if family == "cyl" else 1 / 3)))
        gap = 2 * R + 10 * s
        centers = []
        for c in range(copies):
            if family == "cyl":
                centers.append([gap * (c % side), gap * (c // side), 0.0])
            else:
                centers.append([gap * (c % side), gap * ((c // side) % side), gap * (c // side ** 2)])
        centers = np.array(centers)
        P = np.concatenate([P1 + c for c in centers])
        return dict(P=P, N=np.tile(N1, (copies, 1)), kappa=np.tile(K1, copies), kind=family, R=R, centers=centers,
                    length=60.0 if family == "cyl" else None)
    if family.startswith("fil"):
        alpha, R = float(family[3:]), float(x)
        W = 80.0
        dense = fillet_curve(alpha, R, W)
        xy, _ = resample(dense, s)
        n, kap = curve_normals_kappa(dense)
        nn = cKDTree(dense).query(xy)[1]
        nxy, kxy = n[nn], kap[nn]
        kxy = np.where(kxy > 1e-6, 1 / max(R, 1e-9), 0.0) if R > 0 else np.where(np.linalg.norm(xy, axis=1) < 0.5 * s,
                                                                                    10.0 / s, 0.0)
        flip = np.sign((nxy * (xy - xy.mean(0))).sum())                 # outward = away from the centroid (convex side)
        P, N, K = extrude(xy, nxy * flip, kxy, 80.0, s)
        return dict(P=P, N=N, kappa=K, kind="extruded", dense=dense, R=R, alpha=alpha)
    if family.startswith("le"):
        if family == "le_t20":
            B, R = 10.0, float(x)
            A = B * B / R
        else:
            A, B = 50.0, float(x) / 2
            R = B * B / A
        dense = ellipse_curve(A, B)
        xy, _ = resample(dense, s)
        xy = xy[:-1]
        nxy = np.stack([xy[:, 0] / A ** 2, xy[:, 1] / B ** 2], 1)
        nxy /= np.linalg.norm(nxy, axis=1, keepdims=True)
        kxy = A * B / (A ** 2 * np.sin(np.arctan2(xy[:, 1] / B, xy[:, 0] / A)) ** 2
                       + B ** 2 * np.cos(np.arctan2(xy[:, 1] / B, xy[:, 0] / A)) ** 2) ** 1.5
        L = float(np.clip(target / len(xy), 20, 80))
        P, N, K = extrude(xy, nxy, kxy, L, s)
        return dict(P=P, N=N, kappa=K, kind="extruded", dense=dense, R=R, A=A, B=B, thickness=2 * B)
    raise ValueError(family)


def edges(item):
    """Free-edge flag per true point (local frame): within 3 s of an extrusion end or of a fillet strip end."""
    P = item["P"]
    e = np.zeros(len(P), bool)
    if item["kind"] in ("cyl", "extruded"):
        z = P[:, 2]
        e |= (z < z.min() + 3) | (z > z.max() - 3)
    if item["kind"] == "extruded" and "alpha" in item:
        ends = item["dense"][[0, -1]]
        e |= (np.linalg.norm(P[:, None, :2] - ends[None], axis=-1) < 3).any(1)
    return e


def rotate(item, name):
    """Apply a fixed random rotation (seeded by the item name) to P and N; item['Q'] maps local -> coded frame."""
    rng = np.random.default_rng([ord(c) for c in name])
    Q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    Q *= np.sign(np.linalg.det(Q))
    item["Q"] = Q
    item["edge"] = edges(item)
    item["P_local"] = item["P"]
    item["P"], item["N"] = item["P"] @ Q.T, item["N"] @ Q.T
    return item


def local(item, X):
    """Coded-frame points -> the shape's own frame."""
    return np.asarray(X, np.float64) @ item["Q"] if "Q" in item else np.asarray(X, np.float64)


def true_distance(item, X):
    """Exact distance of points X (coded frame) to the synthetic surface (extruded: 2-D distance to the dense
    cross-section curve)."""
    X = local(item, X)
    if item["kind"] == "sph":
        c = item["centers"][cKDTree(item["centers"]).query(X)[1]]
        return np.abs(np.linalg.norm(X - c, axis=1) - item["R"])
    if item["kind"] == "cyl":
        c = item["centers"][cKDTree(item["centers"][:, :2]).query(X[:, :2])[1]]
        return np.abs(np.linalg.norm(X[:, :2] - c[:, :2], axis=1) - item["R"])
    if "_tree" not in item:
        item["_tree"] = cKDTree(item["dense"])
    C = item["dense"]
    Y = X[:, :2]
    _, i = item["_tree"].query(Y, workers=-1)
    best = np.full(len(Y), np.inf)
    for a_, b_ in ((np.maximum(i - 1, 0), i), (i, np.minimum(i + 1, len(C) - 1))):   # the two segments at the vertex
        A, B = C[a_], C[b_]
        d = B - A
        t = np.clip(((Y - A) * d).sum(1) / np.maximum((d * d).sum(1), 1e-30), 0, 1)
        best = np.minimum(best, np.linalg.norm(Y - (A + t[:, None] * d), axis=1))
    return best


class SynthItem:
    """The attributes levelset_codec / heightfield_ariadne need from an item."""

    def __init__(self, P, N, field_k=8):
        self.P, self.N = np.asarray(P, np.float64), np.asarray(N, np.float64)
        self.lo = self.P.min(0)
        self.ext = float((self.P.max(0) - self.lo).max()) * (1 + 1e-9) + 1e-12
        self.tree = cKDTree(self.P)
        self.sbar = float(np.median(self.tree.query(self.P, 2, workers=-1)[0][:, 1]))
        self.base_div = 8
        self.field = LS.Field(self.P, self.N, self.sbar, self.tree, k=field_k, nearest_side=True,
                              k_near=max(16, 2 * field_k))


def score(item, it, X, own_leaf, kap_h, n_leaves):
    """True-distance accuracy (samples within 3 s of a true point), completeness, per-leaf errors."""
    X = np.asarray(X, np.float64)
    if len(X) == 0:
        return dict(acc=float("nan"), acc_p99=float("nan"), comp=float("inf"), missed=1.0, spurious=float("nan"),
                    samples=0), np.full(n_leaves, np.nan)
    d1, j = it.tree.query(X, workers=-1)
    edge = item.get("edge", np.zeros(len(it.P), bool))
    near = (d1 <= 3 * it.sbar) & ~edge[j]
    e = true_distance(item, X) / it.sbar
    comp = cKDTree(X).query(it.P[~edge], workers=-1)[0] / it.sbar
    lf = own_leaf[j[near]]
    s_ = np.bincount(lf, weights=e[near], minlength=n_leaves)
    c_ = np.bincount(lf, minlength=n_leaves)
    per_leaf = np.where(c_ > 0, s_ / np.maximum(c_, 1), np.nan)
    if not near.any():
        return dict(acc=float("nan"), acc_p99=float("nan"), comp=float(comp.mean()), missed=float((comp > 3).mean()),
                    spurious=1.0, samples=int(len(X))), per_leaf
    return dict(acc=float(e[near].mean()), acc_p99=float(np.percentile(e[near], 99)), comp=float(comp.mean()),
                missed=float((comp > 3).mean()), spurious=float(1 - (d1 <= 3 * it.sbar).mean()),
                samples=int(len(X))), per_leaf


def run(a):
    import torch
    dev = a.device if torch.cuda.is_available() else "cpu"
    HA = load_module("heightfield_ariadne", HERE / "heightfield_ariadne.py")
    HF = load_module("heightfield_geometry", HERE / "heightfield_geometry.py")
    BL = load_module("geometry_codec_baselines", HERE / "geometry_codec_baselines.py")
    ls_models = [("ls_ft", str(AE / "Ariadne_lsft_sdn3" / "ckpt_final.pt"), 8)]
    for x in a.ls:
        lab, rest = x.split("=", 1)
        ck, fk = rest.rsplit(":", 1)
        ls_models.append((lab, ck, int(fk)))
    coders = {lab: GC.Coder(ck, dev, chunk_q=4_000_000) for lab, ck, _ in ls_models}
    squash = {x.split("=")[0]: float(x.split("=")[1]) for x in a.ls_squash}
    hf_coder = None if a.no_hf else HA.HFCoder.from_ckpt(str(CV.CK_HF), dev)
    out = Path(a.out)
    for fam in a.families.split(","):
        for x in FAMILIES[fam]:
            name = f"{fam}_{x:g}"
            od = out / name
            od.mkdir(parents=True, exist_ok=True)
            rp = od / "rows.json"
            rows = json.loads(rp.read_text()) if rp.exists() else {}
            item = rotate(make(fam, x), name)
            it = SynthItem(item["P"], item["N"])
            np.savez_compressed(od / "truth.npz", P=item["P"].astype(np.float32), N=item["N"].astype(np.float32),
                                kappa=item["kappa"].astype(np.float32))
            caches = build_patch_cache(item["P"].astype(np.float32), (16, 32, 64), 8.0, 12, 12, key=name)
            log(f"{name}: {len(it.P):,} points, sbar {it.sbar:.3f}, extent {it.ext:.1f}")
            for nm in (16, 32, 64):
                lc = caches[(nm, 0)]
                own = np.empty(len(it.P), np.int64)
                own[np.asarray(lc.perm, np.int64)] = np.repeat(np.arange(len(lc.count)), np.asarray(lc.count, np.int64))
                kh = np.zeros(len(lc.count))
                np.maximum.at(kh, own, item["kappa"] * np.asarray(lc.half)[own])
                two = np.zeros(len(it.P), bool)

                def keep(tag, X, bits):
                    sc, pl = score(item, it, X, own, kh, len(lc.count))
                    rows[f"{tag}_n{nm}"] = dict(method=tag, n_max=nm, bits_per_point=float(bits), **sc)
                    np.savez_compressed(od / f"{tag}_n{nm}.npz", X=np.asarray(X, np.float32), per_leaf=pl, kappa_h=kh)
                    rp.write_text(json.dumps(rows, indent=1))
                    log(f"  n{nm} {tag:14s} {bits:6.3f} b/pt | acc {sc['acc']:.4f} comp {sc['comp']:.3f} "
                        f"spur {100 * sc.get('spurious', 0):.2f}%")

                for k in (8, 4, 2):
                    if f"ls_exact_k{k}_n{nm}" in rows and not a.redo:
                        continue
                    it2 = copy.copy(it)
                    it2.field = LS.Field(it.P, it.N, it.sbar, it.tree, k=k, nearest_side=True, k_near=16)
                    row, X = LC.evaluate_item(it2, lc, "signed", 3, None, two)
                    keep(f"ls_exact_k{k}", X, row["bits_per_point"])
                for lab, _, fk in ls_models:
                    if f"{lab}_n{nm}" in rows and not a.redo:
                        continue
                    it2 = copy.copy(it)
                    it2.field = LS.Field(it.P, it.N, it.sbar, it.tree, k=fk, nearest_side=True, k_near=max(16, 2 * fk))
                    row, X = LC.evaluate_item(it2, lc, "signed", 3, coders[lab], two, squash=squash.get(lab, 0.0))
                    keep(lab, X, row["bits_per_point"])
                if hf_coder is not None and (f"hf_ft_n{nm}" not in rows or a.redo):
                    X, b = CV.hf_points(HA, hf_coder, it, lc)
                    keep("hf_ft", X, b)
                if f"hf_exact_n{nm}" not in rows or a.redo:
                    r, X = HF.run_config(it.P, it.N, lc, it.sbar, 8, it.lo, it.ext, HF.Model("bilinear3"), 8, 70.0,
                                         False, keep_samples=True)
                    keep("hf_exact", X, r["bits_per_point"])
                if nm == 32 and ("gpcc_n32" not in rows or a.redo):
                    target = rows["ls_exact_k8_n32"]["bits_per_point"]
                    best = None
                    for d in range(5, 14):
                        try:
                            Xr, Ym, b = CV.gpcc_points(BL, it, d)
                        except Exception as ex:                      # noqa: BLE001
                            log(f"  gpcc depth {d}: {ex}")
                            continue
                        if best is None or abs(np.log(b / target)) < abs(np.log(best[2] / target)):
                            best = (Xr, Ym, b, d)
                        if b > 2 * target:
                            break
                    if best is not None:
                        Xr, Ym, b, d = best
                        er = score(item, it, Xr, own, kh, len(lc.count))[0]["acc"]
                        em = score(item, it, Ym, own, kh, len(lc.count))[0]["acc"]
                        keep("gpcc", Xr if er <= em else Ym, b)
                        rows["gpcc_n32"]["depth"] = int(d)
                        rows["gpcc_n32"]["variant"] = "raw" if er <= em else "mls"
                        rp.write_text(json.dumps(rows, indent=1))
            meta = {k: v for k, v in item.items() if isinstance(v, (int, float, str))}
            (od / "meta.json").write_text(json.dumps(dict(meta, name=name, family=fam, x=x, points=len(it.P),
                                                          sbar=it.sbar, extent=it.ext), indent=1))
    log("done")


# ── report ───────────────────────────────────────────────────────────────────────────────────────────────────────────
STYLE = {"ls_ft": ("#d62728", "P", "-", "level set, fine-tuned (8-neighbour field)"),
         "ls_ft_k4": ("#ff7f0e", "P", "-", "level set, fine-tuned (4-neighbour field)"),
         "ls_ft_k2": ("#8c564b", "P", "-", "level set, fine-tuned (2-neighbour field)"),
         "ls_ft_sym": ("#e377c2", "*", "-", "level set, fine-tuned + cube-symmetry augmentation"),
         "ls_ft_k2_sym": ("#2ca02c", "*", "-", "level set, fine-tuned, 2-neighbour field + symmetry aug."),
         "ls_ft_k4_sym": ("#17becf", "*", "-", "level set, fine-tuned, 4-neighbour field + symmetry aug."),
         "ls_ft_k2_symthin": ("#9467bd", "*", "-", "level set, fine-tuned, 2-nb + symmetry + density/scale aug."),
         "ls_ft_sq1": ("#bcbd22", "v", "-", "level set, fine-tuned 2-nb + sym + thin, squash C = 1"),
         "ls_ft_sq2": ("#e6550d", "v", "-", "level set, fine-tuned 2-nb + sym + thin, squash C = 2"),
         "ls_ft_sq2bw": ("#636363", "^", "-", "level set, fine-tuned 2-nb + sym + thin, squash C = 2 + band weight"),
         "ls_ft_cmpk": ("#1b9e77", "s", "-", "level set, fine-tuned 2-nb + sym + thin, composed decoder (kink)"),
         "ls_ft_cmpg": ("#d95f02", "s", "-", "level set, fine-tuned 2-nb + sym + thin, composed decoder (gate)"),
         "ls_ft_cmpka": ("#7570b3", "s", "-", "level set, fine-tuned 2-nb + sym + thin, kink head, tau 1 -> 0.01"),
         "ls_ft_shapes_mix": ("#00a087", "h", "-", "level set, fine-tuned 2-nb + sym + thin on CFD + shape corpus"),
         "ls_ft_shapes_only": ("#e7298a", "h", "-", "level set, fine-tuned 2-nb + sym + thin on the shape corpus only"),
         "ls_exact_k8": ("#d62728", "o", ":", "level set, exact field (8 neighbours)"),
         "ls_exact_k4": ("#ff7f0e", "o", ":", "level set, exact field (4 neighbours)"),
         "ls_exact_k2": ("#8c564b", "o", ":", "level set, exact field (2 neighbours)"),
         "hf_ft": ("#1f77b4", "D", "-", "height field, fine-tuned"),
         "hf_exact": ("#1f77b4", "s", ":", "height field, exact 3x3"),
         "gpcc": ("#7f7f7f", "x", "-", "G-PCC (rate of the level set at 32-pt leaves)")}
SHORT = {"ls_ft": "LS fine-tuned (8-nb field)", "ls_ft_sym": "LS fine-tuned + cube sym.",
         "ls_ft_k2_sym": "LS fine-tuned 2-nb + sym.", "ls_ft_k4_sym": "LS fine-tuned 4-nb + sym.",
         "ls_ft_k2_symthin": "LS fine-tuned 2-nb + sym. + thin", "ls_ft_k4": "LS fine-tuned (4-nb)",
         "ls_ft_sq1": "LS ... + squash C=1", "ls_ft_sq2": "LS ... + squash C=2", "ls_ft_sq2bw": "LS ... + squash C=2 + band",
         "ls_ft_cmpk": "LS ... + kink head", "ls_ft_cmpg": "LS ... + gate head", "ls_ft_cmpka": "LS ... + kink head (annealed)",
         "ls_ft_k2": "LS fine-tuned (2-nb)", "ls_exact_k8": "LS exact field (8-nb)", "ls_exact_k4": "LS exact (4-nb)",
         "ls_ft_shapes_mix": "LS fine-tuned CFD + shapes", "ls_ft_shapes_only": "LS fine-tuned shapes only",
         "ls_exact_k2": "LS exact (2-nb)", "hf_ft": "HF fine-tuned", "hf_exact": "HF exact 3x3", "gpcc": "G-PCC"}
XLAB = {"cyl": "cylinder radius R / s", "sph": "sphere radius R / s", "fil90": "fillet radius R / s (90 deg)",
        "fil45": "fillet radius R / s (45 deg)", "fil135": "fillet radius R / s (135 deg)",
        "le_t20": "leading-edge radius R / s (thickness 20 s)", "le_c100": "thickness / s (chord 100 s)"}


def report(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out, ren = Path(a.out), Path(a.render)
    ren.mkdir(parents=True, exist_ok=True)
    fams = [f for f in FAMILIES if any((out / f"{f}_{x:g}" / "rows.json").exists() for x in FAMILIES[f])]
    data = {}
    for f in fams:
        for x in FAMILIES[f]:
            p = out / f"{f}_{x:g}" / "rows.json"
            if p.exists():
                data[(f, x)] = json.loads(p.read_text())
    methods = [m for m in STYLE if any(f"{m}_n32" in r for r in data.values())]
    if a.methods:                                   # opt-in: only these (in this order)
        methods = [m for m in a.methods.split(",") if m in methods]
    # 1. error vs sharpness, per family, 32-point leaves (+ 16 / 64 as thin lines for the fine-tuned models)
    nc = len(fams)
    fig, axs = plt.subplots(2, nc, figsize=(4.6 * nc, 8.4), dpi=130, squeeze=False)
    md = ["# Synthetic sharpness test (18 Oct 2026)\n",
          "Error = true distance of the decoded samples to the analytic surface, mean over samples within 3 s, in units "
          "of the point spacing s. bits/pt as for the real items (leaf tree + 23 bits per token; height field + normals "
          "+ split boxes). 32-point leaves unless stated.\n"]
    for c, f in enumerate(fams):
        ax = axs[0][c]
        xs = [x for x in FAMILIES[f] if (f, x) in data]
        xp = [max(x, 0.25) for x in xs]                          # R = 0 (sharp crease) drawn at 0.25
        for m in methods:
            col, mk, ls_, lab = STYLE[m]
            y = [data[(f, x)].get(f"{m}_n32", {}).get("acc", np.nan) for x in xs]
            ax.plot(xp, y, mk + ls_, color=col, ms=5, lw=1.4 if ls_ == "-" else 1.0, label=lab)
            y = [100 * data[(f, x)].get(f"{m}_n32", {}).get("missed", np.nan) for x in xs]
            axs[1][c].plot(xp, np.maximum(y, 0.01), mk + ls_, color=col, ms=5, lw=1.4 if ls_ == "-" else 1.0)
        for a_ in (ax, axs[1][c]):
            a_.set_xscale("log"); a_.set_yscale("log")
            a_.set_xlabel(XLAB[f] + (" (0 at 0.25)" if 0 in xs else ""))
            a_.grid(alpha=0.3, which="both")
        ax.set_ylabel("error (spacings)")
        axs[1][c].set_ylabel("missed true points (%, > 3 spacings from any sample)")
        ax.set_title(f, fontsize=10)
        md.append(f"\n## {f}: {XLAB[f]}\n")
        md.append("| x | " + " | ".join(f"{m}: err / missed (bits)" for m in methods) + " |")
        md.append("|---:|" + "---:|" * len(methods))
        for x in xs:
            r = data[(f, x)]
            md.append(f"| {x:g} | " + " | ".join(
                "-" if f"{m}_n32" not in r else (f"{r[f'{m}_n32']['acc']:.3f} / {100 * r[f'{m}_n32'].get('missed', 1.0):.0f}% "
                                                 f"({r[f'{m}_n32']['bits_per_point']:.2f})") for m in methods) + " |")
    h, l = axs[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle("Error (top) and lost surface (bottom) vs sharpness on synthetic surfaces (32-point leaves; lower is "
                 "better)", fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    fig.savefig(ren / "synthetic_error_vs_sharpness.png")
    # 2. per-patch error vs kappa h (all families pooled), 32-point leaves
    fig, ax = plt.subplots(figsize=(7, 5), dpi=130)
    edges = np.array([0, 0.03, 0.1, 0.3, 1, 3, 10, np.inf])
    lab_e = ["~0", "0.03-0.1", "0.1-0.3", "0.3-1", "1-3", "3-10", ">10"]
    md.append("\n## Per patch (32-point leaves, all families): median leaf error vs kappa_max h\n")
    md.append("| method | " + " | ".join(lab_e) + " |")
    md.append("|---|" + "---:|" * len(lab_e))
    for m in methods:
        kh_all, e_all = [], []
        for (f, x) in data:
            p = out / f"{f}_{x:g}" / f"{m}_n32.npz"
            if p.exists():
                z = np.load(p)
                kh_all.append(z["kappa_h"])
                e_all.append(z["per_leaf"])
        if not kh_all:
            continue
        kh, e = np.concatenate(kh_all), np.concatenate(e_all)
        b = np.clip(np.searchsorted(edges, kh, side="right") - 1, 0, len(lab_e) - 1)
        med = [np.nanmedian(e[b == i]) if np.isfinite(e[b == i]).any() else np.nan for i in range(len(lab_e))]
        col, mk, ls_, lab = STYLE[m]
        ax.plot(np.arange(len(lab_e)), med, mk + ls_, color=col, label=lab)
        md.append(f"| {m} | " + " | ".join("-" if not np.isfinite(v) else f"{v:.3f}" for v in med) + " |")
    ax.set_xticks(np.arange(len(lab_e)), lab_e)
    ax.set_yscale("log")
    ax.set_xlabel("kappa_max x leaf half-size h (radians the surface turns over half a leaf)")
    ax.set_ylabel("median leaf error (spacings)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7)
    ax.set_title("Per-patch error vs how much the surface bends inside the patch (synthetic, 32-pt leaves)", fontsize=9)
    fig.tight_layout()
    fig.savefig(ren / "synthetic_patch_error_vs_kappa_h.png")
    # 3. explicit cross-sections: fillet 90 and leading edge, increasing sharpness
    show = [("fil90", [10, 3, 1, 0]), ("le_t20", [5, 2, 1, 0.5]), ("le_c100", [8, 4, 2, 1])]
    cols = [m for m in (a.cols.split(",") if a.cols else ("ls_ft", "ls_ft_sym", "ls_ft_k4", "ls_ft_k2", "ls_exact_k8",
                                                            "hf_ft", "gpcc")) if m in methods]
    rows_ = [(f, x) for f, xs in show for x in xs if (f, x) in data]
    if rows_:
        fig, axs = plt.subplots(len(rows_), len(cols), figsize=(2.6 * len(cols), 2.4 * len(rows_)), dpi=120,
                                squeeze=False)
        for i, (f, x) in enumerate(rows_):
            od = out / f"{f}_{x:g}"
            item = rotate(make(f, x), f"{f}_{x:g}")
            zt = item["P_local"]
            zmid = 0.5 * (zt[:, 2].min() + zt[:, 2].max())
            for j, m in enumerate(cols):
                ax = axs[i][j]
                ax.plot(item["dense"][:, 0], item["dense"][:, 1], "-", color="k", lw=0.8)
                p = od / f"{m}_n32.npz"
                if p.exists():
                    Xc = np.load(p)["X"].astype(np.float64)
                    X = local(item, Xc)
                    sl = np.abs(X[:, 2] - zmid) < 0.5
                    e = true_distance(item, Xc[sl])
                    sc_ = ax.scatter(X[sl, 0], X[sl, 1], c=np.clip(e, 0, 0.3), s=9, cmap="viridis", vmin=0, vmax=0.3,
                                     zorder=3)
                    r = data[(f, x)].get(f"{m}_n32", {})
                    ax.set_title(f"{SHORT.get(m, m)}\nerr {r.get('acc', np.nan):.3f}, missed "
                                 f"{100 * r.get('missed', np.nan):.0f}%, {r.get('bits_per_point', np.nan):.2f} b/pt",
                                 fontsize=6.5)
                d = item["dense"]
                if f.startswith("le"):
                    c0 = d[np.argmax(d[:, 0])]
                    w = float(np.clip(max(4.0, 3 * item["R"], 1.5 * item["B"]), 4, 25))
                    ax.set_xlim(c0[0] - 1.6 * w, c0[0] + 0.4 * w)
                    ax.set_ylim(c0[1] - w, c0[1] + w)
                else:
                    kap = curve_normals_kappa(d)[1]
                    c0 = d[np.argmax(kap)] if item["R"] > 0 else np.zeros(2)
                    w = float(np.clip(max(4.0, 1.5 * item["R"]), 4, 25))
                    ax.set_xlim(c0[0] - w, c0[0] + w)
                    ax.set_ylim(c0[1] - w, c0[1] + w)
                ax.set_aspect("equal")
                ax.tick_params(labelsize=6)
                if j == 0:
                    ax.set_ylabel(f"{f} x={x:g}", fontsize=8)
        fig.suptitle("Zoom on the sharp feature at increasing sharpness (rows): true curve (black), decoded samples within "
                     "0.5 s of the mid-plane coloured by true error (0 .. 0.3 spacing; axes in spacings s)", fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, 0.975))
        fig.savefig(ren / "synthetic_cross_sections.png")
    (ren / "synthetic_table.md").write_text("\n".join(md) + "\n")
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    log(f"wrote {ren}/synthetic_*.png, synthetic_table.md")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["run", "report"])
    ap.add_argument("--families", default=",".join(FAMILIES))
    ap.add_argument("--ls", action="append", default=[], metavar="LABEL=CKPT:FIELD_K",
                    help="more level-set checkpoints (e.g. ls_ft_k4=$AE/Ariadne_lsft_sdn3_k4/ckpt_final.pt:4)")
    ap.add_argument("--ls-squash", action="append", default=[], metavar="LABEL=C",
                    help="the --field-squash C an --ls model was trained with (levelset_codec.squash_field); default 0")
    ap.add_argument("--no-hf", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--render", default="renders/levelset_curvature")
    ap.add_argument("--cols", default="", help="report: methods shown in the cross-section figure (comma list)")
    ap.add_argument("--methods", default="", help="report: methods in the tables / curves (comma list; default all)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run(a) if a.mode == "run" else report(a)


if __name__ == "__main__":
    main()
