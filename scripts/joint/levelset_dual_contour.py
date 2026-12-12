#!/usr/bin/env python
"""Dual-contouring decode of the signed level set (19 Oct 2026): can the surface extraction recover sharp creases from
Ariadne's smooth decoded field, without retraining?

Why. The decoded field is smooth (GELU field net, partition-of-unity blending), and the zero level of a smooth field
with a non-zero gradient is a smooth surface: levelset_codec.decode_signed (marching-cubes vertices + Newton steps onto
the zero level) can only return a rounded crease (renders/levelset_curvature/field_fillet.png: radius about one spacing,
0.3-0.5 spacings inside at a 90-deg corner). A couple of spacings from the corner the decoded field is accurate, so its
tangent planes there are right; dual contouring (Ju et al. 2002) places a vertex at the least-squares intersection of
tangent planes (a QEF) and so can put it on the crease.

Pipeline (decode only; the tokens and the field are those of levelset_codec.AsField):
  1. crossings: decode_signed's own stage, unchanged: the decoded f on a node lattice per leaf, sign changes along
     lattice edges, linear interpolation, `refine` Newton steps (kept where the last step < 0.05 sbar and the total
     move < one cell). The "mc" rows are exactly decode_signed's points. Each crossing also keeps the cells its edge
     belongs to (up to 4) and the gradient of its last Newton stencil (at the refined point or, where the refinement
     was rejected, at the raw crossing): its tangent plane, with no extra field evaluations.
  2. vertices: one per active cell, or two where the cell's crossings face opposite ways (normal means at more than
     --split-deg apart: two skins of a thin part in one cell; one QEF vertex would collapse them onto their
     mid-surface). The vertex starts at the group's mass point.
  3. QEF: minimise sum_j w_j (n_j . (x - p_j))^2 over the planes of
       cell   the group's own crossings (classic DC);
       nb<r>  every crossing within r spacings of the mass point whose normal is less than --split-deg from the group's
              mean normal, Gaussian weights exp(-(d / (r/2))^2) (planes from further away, where the field is accurate);
     with a truncated pseudo-inverse around the mass point: eigenvalues below tau x the largest are dropped, so a flat
     patch (rank 1) is a projection onto its mean plane and only a real spread of normals (rank 2: crease, rank 3:
     corner) moves the vertex along it. A solution further than the cell (cell: 1.5 cell half-widths in the max norm;
     nb: r spacings) falls back to the rank-1 projection.
  Method names: [h|p]<cell|nb<r>>_t<tau>. Without a prefix, pure DC: one QEF vertex per group everywhere (on a smooth
  curved surface the projection onto a mean plane costs about curvature x spread^2, worse than the Newton points).
  Feature-only variants keep decode_signed's points everywhere except in feature groups (rank >= 2 and both faces
  present):
    h   hybrid: the feature group's crossings are replaced by its QEF vertex;
    p   projection: the group's planes are split into two faces (sign along the QEF's 2nd eigenvector), and each
        crossing moves onto the local two-plane model through the QEF vertex: max(d1, d2) = 0 where the crossings sit
        inside both planes (a convex corner, rounded inwards), min(d1, d2) = 0 otherwise; the QEF vertex is added.
  mc_g<thr>  not DC: decode_signed's points minus the crossings whose decoded gradient |grad f| (the last Newton
        stencil) is below thr. A signed distance has |grad f| = 1; near a coded crease the field grazes zero in a few
        places (stray zero-level pieces 0.5-2 spacings off the surface), with a weak gradient there.
  Pure-DC vertices count as kept where their mass point lies in the crossings' own leaf box (decode_signed's rule).
  Output points are thinned to one per sbar voxel (levelset_geometry.thin, first point wins: QEF vertices come first)
  and scored like every other row.

Finding (19 Oct 2026, renders/levelset_dual_contour/SUMMARY.md): the coded field's error at a crease is spread over
2-3 spacings (tangent planes 4-10 deg and 0.1-0.2 spacings off there), so there is no accurate plane to intersect.

Evaluation:
  synth  the synthetic sharpness items (levelset_synthetic.make / rotate: fillets 90 / 45 / 135 deg, R = 0 .. 100;
         leading edges; thin edges; cylinders, spheres), 32-point leaves. Error = the true distance to the analytic
         surface (levelset_synthetic.score), plus feature metrics around the crease / arc / leading-edge tip:
           acc_feat   mean true distance of decoded samples within 3 s of the feature line (local cross-section);
           gap        mean distance from the true feature line (sampled every s along the extrusion, free ends
                      excluded) to the nearest decoded sample: how far the decoded surface stays from the crease.
  real   test items through levelset_codec's Item / leaf caches / levelset_geometry.score, plus accuracy per
         radius-of-curvature bin (levelset_curvature.curvature / binned).
Both decode the Ariadne field (--ckpt) and the exact field (the ceiling) with every method in one pass: the lattice and
crossings are shared, the QEF variants cost little.

  python scripts/joint/levelset_dual_contour.py synth --ckpt $AE/Ariadne_lsft_sdn3_k2_symthin/ckpt_final.pt \
      --field-k 2 --out $SCRATCH/ariadne/levelset_dual_contour/synth
  python scripts/joint/levelset_dual_contour.py real --runs drivaernet_76 --ckpt ... --field-k 2 --out ...
  python scripts/joint/levelset_dual_contour.py planes --out $SCRATCH/ariadne/levelset_dual_contour   (tangent planes
      vs distance from a crease)
  python scripts/joint/levelset_dual_contour.py report --out $SCRATCH/ariadne/levelset_dual_contour \
      --render renders/levelset_dual_contour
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


SY = load_module("levelset_synthetic", HERE / "levelset_synthetic.py")
LC, LS, GC, CV = SY.LC, SY.LS, SY.GC, SY.CV
CLIP = LC.CLIP
DEFAULT_METHODS = "mc,cell_t0.05,nb2_t0.1,hcell_t0.05,hnb2_t0.1,pcell_t0.2,pnb2_t0.1,pnb2_t0.3,pnb3_t0.2"
GRAD_METHODS = "mc,mc_g0.6,mc_g0.7,mc_g0.8,mc_g0.9,hcell_t0.05"
SYNTH = {"fil90": [0, 0.5, 1, 2, 3, 10, 30], "fil45": [0, 1, 3, 10], "fil135": [0, 1, 3, 10],
         "le_t20": [0.5, 1, 2, 5], "le_c100": [1, 2, 4, 8], "cyl": [2, 3, 5, 10], "sph": [3, 5, 10]}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ── stage 1: decode_signed's crossings, with their cells and tangent planes ────────────────────────────────────────
def crossings(fn, center, half, sbar, fd=0.25, refine=2, cap=24):
    """-> dict(X refined crossing points, own leaf, ok refined, inside own box, G gradient, pc / pv (cell id, crossing)
    pairs, cells: id -> (centre, half width) via cell_geom, nodes)."""
    Xs, ls, cs, pcs, pvs, groups = [], [], [], [], [], []
    n_nodes, nv, ncell = 0, 0, 0
    for m, lv, g1, xg, F in LC._lattice(fn, center, half, sbar, cap, nodes=True):
        n_nodes += F.size
        n1 = m + 1
        F = F.reshape(len(lv), n1, n1, n1)
        xg = xg.reshape(n1, n1, n1, 3)
        base = ncell
        groups.append((base, m, lv, g1))
        for ax in range(3):
            s0, s1 = [slice(None)] * 4, [slice(None)] * 4
            s0[ax + 1], s1[ax + 1] = slice(0, -1), slice(1, None)
            f0, f1 = F[tuple(s0)], F[tuple(s1)]
            cr = (f0 > 0) != (f1 > 0)
            li, i, j, l = np.nonzero(cr)
            t = f0[cr] / (f0[cr] - f1[cr])
            p0, p1 = xg[tuple(s0[1:])][i, j, l], xg[tuple(s1[1:])][i, j, l]
            x = p0 + t[:, None] * (p1 - p0)
            L_ = lv[li]
            Xs.append(center[L_] + half[L_, None] * x)
            ls.append(L_)
            cs.append(np.full(len(L_), 2.0 / m))
            idx = np.stack([i, j, l], 1)
            vid = nv + np.arange(len(li))
            o1, o2 = [a_ for a_ in range(3) if a_ != ax]
            for d1 in (0, 1):
                for d2 in (0, 1):
                    c = idx.copy()
                    c[:, o1] -= d1
                    c[:, o2] -= d2
                    ok = (c >= 0).all(1) & (c < m).all(1)
                    pcs.append(base + li[ok] * m ** 3 + (c[ok, 0] * m + c[ok, 1]) * m + c[ok, 2])
                    pvs.append(vid[ok])
            nv += len(li)
        ncell += len(lv) * m ** 3
    if not Xs:
        return None
    X0, own = np.concatenate(Xs), np.concatenate(ls)
    cell = np.concatenate(cs) * half[own]
    X, last = X0.copy(), np.full(len(X0), np.inf)
    f, G0 = LC.stencil(fn, X0, own, half[own], fd)            # decode_signed's first Newton stencil
    G = G0
    for r_ in range(int(refine)):
        if r_ > 0:
            f, G = LC.stencil(fn, X, own, half[own], fd)
        d = (f / np.maximum((G * G).sum(1), 1e-12))[:, None] * G
        X = X - d
        last = np.linalg.norm(d, axis=1)
    if int(refine) == 0:
        ok = np.zeros(len(X0), bool)
    else:
        ok = (last < 0.05 * sbar) & (np.linalg.norm(X - X0, axis=1) < cell)
    X = np.where(ok[:, None], X, X0)
    G = np.where(ok[:, None], G, G0)                       # the last stencil sat within 0.05 sbar of an accepted point
    inside = (np.abs(X - center[own]) <= (1 + CLIP) * half[own, None]).all(1)
    return dict(X=X, own=own, ok=ok, inside=inside, G=G, pc=np.concatenate(pcs), pv=np.concatenate(pvs),
                groups=groups, nodes=int(n_nodes), center=center, half=half)


def cell_geom(cr, ids):
    """Cell ids -> (leaf, centre (n, 3), half width (n,))."""
    leaf, cen, hw = np.empty(len(ids), np.int64), np.empty((len(ids), 3)), np.empty(len(ids))
    for base, m, lv, g1 in cr["groups"]:
        sel = (ids >= base) & (ids < base + len(lv) * m ** 3)
        if not sel.any():
            continue
        r = ids[sel] - base
        li, c = r // m ** 3, r % m ** 3
        ci, cj, ck = c // (m * m), (c // m) % m, c % m
        mid = 0.5 * (g1[:-1] + g1[1:])
        L_ = lv[li]
        loc = np.stack([mid[ci], mid[cj], mid[ck]], 1)
        leaf[sel] = L_
        cen[sel] = cr["center"][L_] + cr["half"][L_, None] * loc
        hw[sel] = cr["half"][L_] * 0.5 * (g1[1] - g1[0])
    return leaf, cen, hw


# ── stage 2-3: vertex groups and the QEF ─────────────────────────────────────────────────────────────────────────────
def _sym_accumulate(gid, n, w, G):
    """sum_j w n n^T per group -> (G, 3, 3) (bincount per component)."""
    A = np.empty((G, 3, 3))
    for a_ in range(3):
        for b_ in range(a_, 3):
            A[:, a_, b_] = np.bincount(gid, weights=w * n[:, a_] * n[:, b_], minlength=G)
            A[:, b_, a_] = A[:, a_, b_]
    return A


def qef(gid, P, Nn, w, anchor, tau):
    """argmin_x sum_j w_j (n_j . (x - p_j))^2 per group, truncated pseudo-inverse around the anchor ->
    (x full, x rank-1, rank)."""
    G = len(anchor)
    A = _sym_accumulate(gid, Nn, w, G)
    d = ((P - anchor[gid]) * Nn).sum(1) * w
    r = np.stack([np.bincount(gid, weights=d * Nn[:, a_], minlength=G) for a_ in range(3)], 1)
    lam, V = np.linalg.eigh(A)                                   # ascending
    top = lam[:, -1:]
    vtr = np.einsum("gji,gj->gi", V, r)
    keep = lam > tau * np.maximum(top, 1e-30)
    inv = np.where(keep, 1.0 / np.maximum(lam, 1e-30), 0.0)
    x = anchor + np.einsum("gij,gj->gi", V, inv * vtr)
    inv1 = np.zeros_like(lam)
    inv1[:, -1] = 1.0 / np.maximum(lam[:, -1], 1e-30)
    x1 = anchor + np.einsum("gij,gj->gi", V, inv1 * vtr)
    return x, x1, keep.sum(1), V


def _solve(gi, pj, w, X, Nn, anchor, tau):
    """QEF of groups 0..len(anchor)-1 over pairs (gi, pj) plus the two-face split of their planes (by the sign along
    the QEF's 2nd eigenvector) -> (x, x rank-1, rank, face normal 1, face normal 2, both faces present)."""
    G = len(anchor)
    x, x1, rank, V = qef(gi, X[pj], Nn[pj], w, anchor, tau)
    s = ((Nn[pj] * V[gi, :, -2]).sum(1) > 0).astype(np.int64)
    key = gi * 2 + s
    kc = np.bincount(key, minlength=2 * G)
    mn = np.stack([np.bincount(key, weights=w * Nn[pj, a_], minlength=2 * G) for a_ in range(3)], 1)
    mn /= np.maximum(np.linalg.norm(mn, axis=1), 1e-12)[:, None]
    return x, x1, rank, mn[0::2], mn[1::2], (kc[0::2] > 0) & (kc[1::2] > 0)


def vertex_groups(cr, Nn, split_deg):
    """Per active cell one vertex group, two where its crossings face opposite ways -> (pair group id, pair crossing,
    group cell id)."""
    pc, pv = cr["pc"], cr["pv"]
    cells, cid = np.unique(pc, return_inverse=True)
    n = Nn[pv]
    A = _sym_accumulate(cid, n, np.ones(len(pv)), len(cells))
    dom = np.linalg.eigh(A)[1][:, :, -1]
    s = ((n * dom[cid]).sum(1) < 0).astype(np.int64)
    key = cid * 2 + s
    sums = np.stack([np.bincount(key, weights=n[:, a_], minlength=2 * len(cells)) for a_ in range(3)], 1)
    cnt = np.bincount(key, minlength=2 * len(cells))
    mA, mB = sums[0::2], sums[1::2]
    cosab = (mA * mB).sum(1) / np.maximum(np.linalg.norm(mA, axis=1) * np.linalg.norm(mB, axis=1), 1e-12)
    split = (cnt[0::2] > 0) & (cnt[1::2] > 0) & (cosab < np.cos(np.radians(split_deg)))
    key = np.where(split[cid], key, cid * 2)
    gk, gid = np.unique(key, return_inverse=True)
    return gid, pv, cells[gk // 2]


def decode_dc(cr, sbar, method, split_deg=150.0):
    """One DC variant from shared crossings: 'cell_t<tau>' or 'nb<r>_t<tau>' -> (points, info)."""
    X, own, inside = cr["X"], cr["own"], cr["inside"]
    gn = np.linalg.norm(cr["G"], axis=1)
    Nn = cr["G"] / np.maximum(gn, 1e-12)[:, None]
    use = inside & (gn > 0)                                     # a crossing outside its own leaf box is dropped (as mc)
    keep_pair = use[cr["pv"]]
    cr2 = dict(cr, pc=cr["pc"][keep_pair], pv=cr["pv"][keep_pair])
    if len(cr2["pv"]) == 0:
        return np.zeros((0, 3)), dict(vertices=0)
    gid, pv, gcell = vertex_groups(cr2, Nn, split_deg)
    G = gid.max() + 1
    cnt = np.bincount(gid, minlength=G)
    anchor = np.stack([np.bincount(gid, weights=X[pv, a_], minlength=G) for a_ in range(3)], 1) / cnt[:, None]
    mean_n = np.stack([np.bincount(gid, weights=Nn[pv, a_], minlength=G) for a_ in range(3)], 1)
    mean_n /= np.maximum(np.linalg.norm(mean_n, axis=1), 1e-12)[:, None]
    leaf, cc, hw = cell_geom(cr, gcell)
    kind, rest = (method.split("_t") + [""])[:2]
    tau = float(rest) if rest else 0.1
    variant = kind[0] if kind[0] in "hp" else "dc"
    kind = kind[1:] if variant != "dc" else kind
    if kind == "cell":
        x, x1, rank, m1, m2, both = _solve(gid, pv, np.ones(len(pv)), X, Nn, anchor, tau)
        bad = (np.abs(x - cc) > 1.5 * hw[:, None]).any(1)
    elif kind.startswith("nb"):
        r = float(kind[2:]) * sbar
        tree = cKDTree(X[use])
        idx_use = np.flatnonzero(use)
        parts = []
        for a_ in range(0, G, 100_000):                        # chunks of groups: the pair lists stay small
            lst = tree.query_ball_point(anchor[a_:a_ + 100_000], r, workers=-1)
            ln = np.fromiter((len(v) for v in lst), np.int64, len(lst))
            gi = np.repeat(np.arange(len(lst)), ln)
            pj = idx_use[np.concatenate([np.asarray(v, np.int64) for v in lst])] if ln.sum() else np.zeros(0, np.int64)
            an, mn_ = anchor[a_:a_ + len(lst)], mean_n[a_:a_ + len(lst)]
            compat = (Nn[pj] * mn_[gi]).sum(1) > np.cos(np.radians(split_deg))
            gi, pj = gi[compat], pj[compat]
            w = np.exp(-(np.linalg.norm(X[pj] - an[gi], axis=1) / (0.5 * r)) ** 2)
            parts.append(_solve(gi, pj, w, X, Nn, an, tau))
        x, x1, rank, m1, m2, both = (np.concatenate(z) for z in zip(*parts))
        bad = np.linalg.norm(x - anchor, axis=1) > r
    else:
        raise ValueError(method)
    x = np.where(bad[:, None], x1, x)
    rank = np.where(bad, 1, rank)
    info = dict(vertices=int(G), rank2=float((rank == 2).mean()), rank3=float((rank == 3).mean()),
                fallback=float(bad.mean()))
    if variant == "dc":
        return x, info
    # feature-only variants: MC + Newton points everywhere, except in feature groups (rank >= 2, two faces)
    feat = (rank >= 2) & both
    fp = feat[gid]                                             # (group, own crossing) pairs of feature groups
    first = np.unique(pv[fp], return_index=True)[1]            # each crossing handled by its first feature group
    cpv, cg = pv[fp][first], gid[fp][first]
    rest_ = np.setdiff1d(np.flatnonzero(use), cpv)
    if variant == "h":                                         # hybrid: the group's crossings -> its DC vertex
        out = np.concatenate([x[feat], X[rest_]])
    else:                                                      # projection onto the local two-plane model
        y = X[cpv]
        d1 = ((y - x[cg]) * m1[cg]).sum(1)
        d2 = ((y - x[cg]) * m2[cg]).sum(1)
        convex = np.bincount(cg, weights=d1 + d2, minlength=G) < 0     # rounded points sit inside a convex corner
        pick1 = np.where(convex[cg], d1 >= d2, d1 <= d2)               # max(d1, d2) = 0 (convex), min (concave)
        dd = np.where(pick1, d1, d2)
        mm = np.where(pick1[:, None], m1[cg], m2[cg])
        out = np.concatenate([x[feat], y - dd[:, None] * mm, X[rest_]])
        info["convex"] = float(convex[feat].mean()) if feat.any() else float("nan")
    info["feature_groups"] = float(feat.mean())
    return out, info


def decode_all(fn, center, half, sbar, methods, fd=0.25, refine=2, cap=24, split_deg=150.0):
    """-> {method: (points, info)}; 'mc' = levelset_codec.decode_signed's points exactly."""
    t0 = time.time()
    cr = crossings(fn, center, half, sbar, fd, refine, cap)
    out = {}
    if cr is None:
        return {m: (np.zeros((0, 3)), dict(vertices=0)) for m in methods}
    t1 = time.time()
    for m in methods:
        t2 = time.time()
        if m == "mc":
            X, info = cr["X"][cr["inside"]], dict(vertices=int(len(cr["X"])), refined=float(cr["ok"].mean()))
        elif m.startswith("mc_g"):                             # mc minus crossings where the field only grazes zero
            k = cr["inside"] & (np.linalg.norm(cr["G"], axis=1) >= float(m[4:]))
            X, info = cr["X"][k], dict(vertices=int(len(cr["X"])), dropped=float(1 - k.sum() / cr["inside"].sum()))
        else:
            X, info = decode_dc(cr, sbar, m, split_deg)
        info.update(nodes=cr["nodes"], seconds_field=float(t1 - t0), seconds=float(time.time() - t2))
        out[m] = (X, info)
    return out


# ── synthetic items ──────────────────────────────────────────────────────────────────────────────────────────────────
def feature_line(item):
    """Local 2-D points of the feature (crease / arc / leading-edge tip), or None (cylinders, spheres)."""
    if item["kind"] != "extruded":
        return None
    if "alpha" in item:
        R, beta = item["R"], np.radians(180.0 - item["alpha"])
        if R <= 0:
            return np.zeros((1, 2))
        th = np.linspace(0, beta, max(int(R * beta / 0.05), 2))
        return np.stack([R * np.sin(th), R * (1 - np.cos(th))], 1)
    d = item["dense"]
    return d[[np.argmax(d[:, 0])]]


def feature_metrics(item, it, X, zone=3.0):
    F2 = feature_line(item)
    if F2 is None or len(X) == 0:
        return {}
    L = SY.local(item, X)
    zl = item["P_local"][:, 2]
    z0, z1 = zl.min() + 3, zl.max() - 3
    dz = cKDTree(F2).query(L[:, :2])[0]
    d1 = it.tree.query(X, workers=-1)[0]
    sel = (dz <= zone * it.sbar) & (L[:, 2] > z0) & (L[:, 2] < z1) & (d1 <= 3 * it.sbar)
    e = SY.true_distance(item, X[sel]) / it.sbar
    zs = np.arange(z0, z1, it.sbar)
    tip = F2[[len(F2) // 2]]                                  # the crease, the arc's midpoint, or the leading-edge tip
    line = np.c_[np.repeat(tip, len(zs), 0), zs]
    gap = cKDTree(L).query(line, workers=-1)[0] / it.sbar
    return dict(acc_feat=float(e.mean()) if len(e) else float("nan"),
                acc_feat_p95=float(np.percentile(e, 95)) if len(e) else float("nan"), n_feat=int(sel.sum()),
                gap=float(gap.mean()))


def run_synth(a):
    import torch
    dev = a.device if torch.cuda.is_available() else "cpu"
    coder = GC.Coder(a.ckpt, dev, chunk_q=4_000_000)
    methods = a.methods.split(",")
    fams = {f: SYNTH[f] for f in a.families.split(",")} if a.families else SYNTH
    if a.items:
        fams = {}
        for s in a.items.split(","):
            f, x = s.rsplit("_", 1)
            fams.setdefault(f, []).append(float(x))
    out = Path(a.out)
    for fam, xs in fams.items():
        for x in xs:
            name = f"{fam}_{x:g}"
            od = out / name
            od.mkdir(parents=True, exist_ok=True)
            item = SY.rotate(SY.make(fam, x), name)
            it = SY.SynthItem(item["P"], item["N"], field_k=a.field_k)
            lc = build_patch_cache(item["P"].astype(np.float32), (a.nmax,), 8.0, 12, 12, key=name)[(a.nmax, 0)]
            own = np.empty(len(it.P), np.int64)
            own[np.asarray(lc.perm, np.int64)] = np.repeat(np.arange(len(lc.count)), np.asarray(lc.count, np.int64))
            kh = np.zeros(len(lc.count))
            rows = {}
            log(f"{name}: {len(it.P):,} points, sbar {it.sbar:.3f}")
            for src, cd in (("exact", None), ("ft", coder)):
                fld = LC.AsField(it, lc, "signed", 3, cd)
                res = decode_all(fld, fld.center, fld.half, it.sbar, methods, a.fd, a.refine, a.cap, a.split_deg)
                tree_bits, _, _ = GC.octree_bits_leaves(fld.center, fld.half, it.lo, it.ext, it.base_div)
                bits = (tree_bits + LC.TOKEN_BITS * len(fld.center)) / len(it.P)
                for m, (X, info) in res.items():
                    Xt = LS.thin(X, it.lo, it.sbar)
                    sc, _ = SY.score(item, it, Xt, own, kh, len(lc.count))
                    fm = feature_metrics(item, it, Xt)
                    rows[f"{src}_{m}"] = dict(src=src, method=m, bits_per_point=float(bits), **sc, **fm, **info)
                    np.savez_compressed(od / f"{src}_{m}.npz", X=Xt.astype(np.float32))
                    log(f"  {src:5s} {m:12s} acc {sc['acc']:.4f} comp {sc['comp']:.3f} | feature acc "
                        f"{fm.get('acc_feat', float('nan')):.3f} gap {fm.get('gap', float('nan')):.3f} | "
                        f"rank2 {info.get('rank2', 0):.3f} fallback {info.get('fallback', 0):.3f} "
                        f"({info['seconds']:.1f} s)")
            (od / "rows.json").write_text(json.dumps(rows, indent=1))
            np.savez_compressed(od / "truth.npz", P=item["P"].astype(np.float32), Q=item["Q"])
            (od / "meta.json").write_text(json.dumps(dict(name=name, family=fam, x=x, sbar=it.sbar), indent=1))
    log("done")


PLANE_BINS = [0, 0.5, 1, 1.5, 2, 3, 4, 6, 10]


def run_planes(a):
    """Are the decoded tangent planes accurate a few spacings from a crease? Per crossing (decode_signed's refined
    points and their stencil gradients): angle to the true curve normal at the nearest true point and the true distance,
    binned by the distance from the crease (local cross-section), sharp fillets."""
    import torch
    dev = a.device if torch.cuda.is_available() else "cpu"
    coder = GC.Coder(a.ckpt, dev, chunk_q=4_000_000)
    rows = {}
    for name in (a.items or "fil90_0,fil45_0,fil135_0,fil90_10").split(","):
        fam, x = name.rsplit("_", 1)
        item = SY.rotate(SY.make(fam, float(x)), name)
        it = SY.SynthItem(item["P"], item["N"], field_k=a.field_k)
        lc = build_patch_cache(item["P"].astype(np.float32), (a.nmax,), 8.0, 12, 12, key=name)[(a.nmax, 0)]
        dense = item["dense"]
        nn = SY.curve_normals_kappa(dense)[0]
        dtree = cKDTree(dense)
        z = item["P_local"][:, 2]
        for fd in (0.25, 0.1):
            for src, cd in (("exact", None), ("ft", coder)):
                fld = LC.AsField(it, lc, "signed", 3, cd)
                cr = crossings(fld, fld.center, fld.half, it.sbar, fd=fd)
                X, G = cr["X"][cr["inside"]], cr["G"][cr["inside"]]
                L, Gl = SY.local(item, X), SY.local(item, G)
                n = Gl / np.maximum(np.linalg.norm(Gl, axis=1, keepdims=True), 1e-12)
                keep = (L[:, 2] > z.min() + 3) & (L[:, 2] < z.max() - 3)
                ang = np.degrees(np.arccos(np.clip(np.abs((n[:, :2] * nn[dtree.query(L[:, :2])[1]]).sum(1)), 0, 1)))
                off = SY.true_distance(item, X) / it.sbar
                b = np.digitize(cKDTree(feature_line(item)).query(L[:, :2])[0] / it.sbar, PLANE_BINS) - 1
                r = [dict(angle=float(np.median(ang[keep & (b == k)])), offset=float(off[keep & (b == k)].mean()),
                          n=int((keep & (b == k)).sum())) if (keep & (b == k)).sum() > 5 else None
                     for k in range(len(PLANE_BINS) - 1)]
                rows[f"{name}_{src}_fd{fd:g}"] = r
                log(f"{name:9s} fd {fd:4.2f} {src:5s} | " + " ".join(
                    f"{c['angle']:5.1f}d/{c['offset']:.3f}" if c else "     -     " for c in r))
    log(f"bins (distance from the crease, spacings): {PLANE_BINS}; cells: median normal angle error / mean |offset|")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "planes.json").write_text(json.dumps(dict(bins=PLANE_BINS, rows=rows), indent=1))


# ── real items ───────────────────────────────────────────────────────────────────────────────────────────────────────
def run_real(a):
    import torch
    from ariadne.joint.format import JointDataset
    from ariadne.joint.registry import load_registry
    dev = a.device if torch.cuda.is_available() else "cpu"
    coder = GC.Coder(a.ckpt, dev, chunk_q=4_000_000)
    reg = load_registry()
    methods = a.methods.split(",")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for run in a.runs.split(","):
        ds_name, item = run.rsplit("_", 1)
        ds = JointDataset(ds_name)
        it = LC.Item(ds, "test", int(item), (reg[ds_name].get("patch") or {}).get("base_div", 8),
                     nearest_side=True, field_k=a.field_k)
        kap, _ = CV.curvature(it.P, it.N, it.tree, it.sbar)
        rad = 1.0 / np.maximum(kap, 1e-12) / it.sbar
        rbin = np.digitize(rad, CV.R_EDGES[1:-1])
        lc = ds.cache("test", int(item), a.nmax, 0)
        _, _, own, two = LS.leaf_info(lc, it.N, len(it.P), 70.0)
        rp = out / f"{run}_n{a.nmax}.json"
        rows = json.loads(rp.read_text()) if rp.exists() else {}
        log(f"{run}: {len(it.P):,} points, sbar {it.sbar:.4g}, n{a.nmax}, {len(lc.center):,} leaves")
        for src, cd in ([("exact", None)] if a.exact else []) + [("ft", coder)]:
            fld = LC.AsField(it, lc, "signed", 3, cd)
            res = decode_all(fld, fld.center, fld.half, it.sbar, methods, a.fd, a.refine, a.cap, a.split_deg)
            for m, (X, info) in res.items():
                Xt = LS.thin(X, it.lo, it.sbar)
                sc = LS.score(Xt, it.P, it.N, it.tree, it.sbar, two[own])
                bn = CV.binned(Xt, it.P, it.N, it.tree, it.sbar, rbin, len(CV.R_LABEL))
                rows[f"{src}_{m}"] = dict(src=src, method=m, **sc, bins=bn, r_label=CV.R_LABEL, **info)
                if a.save_points:
                    np.savez_compressed(out / f"{run}_n{a.nmax}_{src}_{m}.npz", X=Xt.astype(np.float32))
                rp.write_text(json.dumps(rows, indent=1, default=float))
                log(f"  {src:5s} {m:12s} acc {sc['accuracy']['mean']:.4f} comp {sc['completeness']:.3f} spur "
                    f"{100 * sc['spurious_frac']:.2f}% | R<3 {bn['acc'][0]:.3f} 3-10 {bn['acc'][1]:.3f} | "
                    f"{len(Xt):,} samples ({info['seconds']:.0f} s)")
    log("done")


# ── report ───────────────────────────────────────────────────────────────────────────────────────────────────────────
def report(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    root = Path(a.out)
    sd = root / "synth"
    rend = Path(a.render)
    rend.mkdir(parents=True, exist_ok=True)
    items = sorted([p for p in sd.iterdir() if (p / "rows.json").exists()],
                   key=lambda p: (p.name.rsplit("_", 1)[0], float(p.name.rsplit("_", 1)[1])))
    allrows = {p.name: json.loads((p / "rows.json").read_text()) for p in items}
    methods = list(dict.fromkeys(r["method"] for rows in allrows.values() for r in rows.values()))
    lines = ["# Dual contouring vs marching cubes + Newton: synthetic items, 32-point leaves", "",
             "Errors in spacings. acc = mean true distance (all samples within 3 s); feat = the same within 3 s of the "
             "crease / arc / tip; gap = distance from the true feature line to the nearest decoded sample.", ""]
    for src in ("ft", "exact"):
        lines += [f"## {'Ariadne fine-tune' if src == 'ft' else 'exact field (ceiling)'}", "",
                  "| item | " + " | ".join(f"{m} acc / feat / gap" for m in methods) + " |",
                  "|---|" + "---:|" * len(methods)]
        for name, rows in allrows.items():
            cells = []
            for m in methods:
                r = rows.get(f"{src}_{m}")
                cells.append("-" if r is None else f"{r['acc']:.3f} / {r.get('acc_feat', float('nan')):.3f} / "
                                                   f"{r.get('gap', float('nan')):.2f}")
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines.append("")
    rj = sorted(root.glob("real/*_n32.json"))
    if rj:
        lines += ["## Real test items (32-point leaves, source-normal accuracy)", "",
                  "| item | src | method | acc | comp | spurious | acc R<3 | acc 3-10 | acc 10-30 | samples |",
                  "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for p in rj:
            for k, r in json.loads(p.read_text()).items():
                b = r["bins"]["acc"]
                lines.append(f"| {p.stem} | {r['src']} | {r['method']} | {r['accuracy']['mean']:.4f} | "
                             f"{r['completeness']:.3f} | {100 * r['spurious_frac']:.2f}% | {b[0]:.3f} | {b[1]:.3f} | "
                             f"{b[2]:.3f} | {r['samples']:,} |")
        lines.append("")
    (rend / "dc_table.md").write_text("\n".join(lines))
    log(f"wrote {rend / 'dc_table.md'}")

    # cross-sections: true curve vs mc vs the chosen DC variant(s), Ariadne field
    show = [m for m in a.show.split(",") if m]
    picks = [p for p in a.items.split(",") if (sd / p).exists()]
    if not picks:
        return
    srcs = [("ft", "Ariadne level-set fine-tune"), ("exact", "exact field (ceiling)")]
    fig, axs = plt.subplots(len(srcs), len(picks), figsize=(4.0 * len(picks), 4.2 * len(srcs)), dpi=130, squeeze=False)
    sty = {"mc": dict(marker=".", ms=3.0, color="#1f77b4", ls="none", alpha=0.6)}
    pal = ["#d62728", "#2ca02c", "#ff7f0e"]
    for k, m in enumerate(show):
        sty[m] = dict(marker="o", ms=3.6, mfc="none", mew=0.7, color=pal[k % len(pal)], ls="none", alpha=0.8)
    for ri, (src, slab) in enumerate(srcs):
        for ax, name in zip(axs[ri], picks):
            fam, x = name.rsplit("_", 1)
            item = SY.make(fam, float(x))
            Q = np.load(sd / name / "truth.npz")["Q"]
            d = item["dense"]
            zl = item["P"][:, 2]
            zmid = 0.5 * (zl.min() + zl.max())
            F2 = feature_line(dict(item, kind="extruded"))
            c0 = F2[len(F2) // 2]
            w = 3.0 + (float(x) if fam.startswith("fil") else 0)
            ax.plot(d[:, 0], d[:, 1], "-", color="k", lw=1.0, label="true surface", zorder=5)
            for m in ["mc"] + show:
                p_ = sd / name / f"{src}_{m}.npz"
                if not p_.exists():
                    continue
                L = np.load(p_)["X"].astype(np.float64) @ Q
                s_ = np.abs(L[:, 2] - zmid) < 10                       # extruded: every interior slice, overlaid
                r = allrows[name].get(f"{src}_{m}", {})
                ax.plot(L[s_, 0], L[s_, 1], **sty[m],
                        label=f"{m}: feature error {r.get('acc_feat', float('nan')):.3f}")
            ax.set_xlim(c0[0] - w, c0[0] + w)
            ax.set_ylim(c0[1] - w, c0[1] + w)
            ax.set_aspect("equal")
            ax.set_title(f"{name} -- {slab}", fontsize=8.5)
            ax.legend(fontsize=6.3, loc="lower left")
            ax.tick_params(labelsize=7)
    fig.suptitle("Decoded samples near the feature, 20 spacings of the extrusion overlaid (local frame, spacings): "
                 "marching cubes + Newton (mc, dots) vs " + ", ".join(show) + " (rings)", fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    p = rend / "dc_cross_sections.png"
    fig.savefig(p)
    plt.close(fig)
    log(f"wrote {p}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["synth", "real", "planes", "report"])
    ap.add_argument("--ckpt", default=str(CV.AE / "Ariadne_lsft_sdn3_k2_symthin" / "ckpt_final.pt"))
    ap.add_argument("--field-k", type=int, default=2)
    ap.add_argument("--methods", default=DEFAULT_METHODS)
    ap.add_argument("--families", default="", help="synth: comma list of SYNTH families (default all)")
    ap.add_argument("--items", default="", help="synth: explicit <family>_<x> list; report: cross-section items")
    ap.add_argument("--runs", default="drivaernet_76")
    ap.add_argument("--nmax", type=int, default=32)
    ap.add_argument("--exact", action="store_true", help="real: also the exact field")
    ap.add_argument("--save-points", action="store_true")
    ap.add_argument("--fd", type=float, default=0.25)
    ap.add_argument("--refine", type=int, default=2)
    ap.add_argument("--cap", type=int, default=24)
    ap.add_argument("--split-deg", type=float, default=150.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--show", default="cell_t0.05,nb2_t0.1", help="report: DC variants in the cross-sections")
    ap.add_argument("--render", default="renders/levelset_dual_contour")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    {"synth": run_synth, "real": run_real, "planes": run_planes, "report": report}[a.mode](a)


if __name__ == "__main__":
    main()
