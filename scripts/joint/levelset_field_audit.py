#!/usr/bin/env python
"""Audit of the EXACT (uncoded) signed level-set field against ground truth, before any further training (19 Oct 2026).

The field every level-set model is trained to code (levelset_codec.Item.field = levelset_geometry.Field: point-to-plane
distances to the k nearest true points with their oriented normals, IDW-blended; --nearest-side keeps only the side of
the nearest point) is checked per test item on four things:

  1. normals   are the item's normals oriented OUTWARD? Ground truth where the source has the CFD fluid mesh
               (geometry/volume_points_*: SuperWing, DrivAerNet++, DrivAerML; every fluid point lies outside the body):
               the vote of the fluid points within --vote-r spacings of each item point, sign((v - p) . n). Points in
               two-sided (thin) leaves are reported separately (fluid on both sides of a thin part).
  2. outside   the field at fluid points (all outside; distance to the item's points recomputed, the volume frame
               checked: SuperWing's volume is stored mirrored in z): share with f < 0 (wrong side) and |f - dist| per
               distance band.
  3. in / out  the field at the 3^3 carriers of every n_max leaf (exactly what the token codes) and at random points in
               the leaf boxes, against the generalised winding number w of the item's oriented points (area weights from
               the 8th-neighbour distance; inside if w > 0.5, confident only where |w - 0.5| > 0.25; brute force on
               the GPU). Unsigned truth: point-to-plane distance to the nearest reference point within 1 spacing, else
               the point distance. Share of wrong signs per band, magnitude error, and the share of leaves with at
               least one wrong-signed carrier.
  4. phantoms  the exact field decoded as in the eval (levelset_codec.evaluate_item, coder None): share of decoded
               samples more than 1 / 3 spacings from the reference surface, and for the > 3 s ones: nearest item normal
               voted inward (1.), nearest item point more than 3 s away (tangent plane extended into empty leaf space),
               nearest item point in a two-sided leaf.
Reference surface: DrivAerML = the full-resolution source cloud (the item is a 262k subsample) with PCA normals; others
= the item's own points and normals.

Opt-in --orient fluid: re-orient the item normals by the fluid vote first (points without a vote take the sign that
agrees with their nearest voted neighbour), i.e. test the fix for estimated normals (DrivAerML).

  JOINT_REGISTRY=ariadne/joint/registry_new_shapes.yaml python scripts/joint/levelset_field_audit.py \
      --items superwing:507,drivaernet:76,drivaerml_surf:0 --field-k 2 --nearest-side --out $SCRATCH/.../field_audit
Output: <out>/<dataset>_<item>[_<tag>].json per item; `report` mode prints / writes the summary table.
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

BANDS = [(0, 0.5), (0.5, 1), (1, 2), (2, 4), (4, 8), (8, 16), (16, 25)]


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


def source_path(name, tag):
    from ariadne.joint.registry import load_registry
    src = Path(load_registry()[name]["source"])
    if name == "nasa_crm":
        return src / ("test" if tag.startswith("test_") else "train") / f"{tag}.h5"
    return src / f"{tag}.h5"


def fluid_points(path, tree, sbar, max_s, n, rng):
    """random fluid points within max_s spacings of the surface -> (Y, dist, info) or None (no volume mesh). The volume
    frame is checked against the surface: SuperWing stores its volume mirrored (z -> -z), so the axis flip that brings
    the fluid closest to the surface is applied, and distances are recomputed from the item's points (the stored |sdf|
    is only used to preselect when it matches)."""
    import h5py
    with h5py.File(path, "r") as f:
        if "geometry/volume_points_sdf" not in f:
            return None
        sdf = np.abs(f["geometry/volume_points_sdf"][:]).astype(np.float64)
        Y = np.stack([f["geometry/volume_points_" + c][:] for c in "xyz"], 1)
    pick = rng.choice(len(Y), min(50000, len(Y)), replace=False)
    best = None
    for ax in (None, 0, 1, 2):
        Z = Y[pick].astype(np.float64)
        if ax is not None:
            Z[:, ax] *= -1
        q = np.percentile(tree.query(Z, workers=-1)[0], 1)
        if best is None or q < best[1]:
            best = (ax, q)
    ax = best[0]
    if ax is not None:
        Y[:, ax] *= -1
    d0 = tree.query(Y[pick].astype(np.float64), workers=-1)[0]
    sdf_ok = bool(np.median(np.abs(sdf[pick] - d0)) < 0.05 * sbar)
    if sdf_ok:
        idx = np.flatnonzero(sdf < max_s * sbar)
    else:
        idx = np.arange(len(Y))
    idx = np.sort(rng.choice(idx, min(n * (1 if sdf_ok else 4), len(idx)), replace=False))
    Z = Y[idx].astype(np.float64)
    d = tree.query(Z, workers=-1)[0]
    keep = d < max_s * sbar
    Z, d = Z[keep], d[keep]
    if len(Z) > n:
        k = np.sort(rng.choice(len(Z), n, replace=False))
        Z, d = Z[k], d[k]
    info = dict(flip_axis=ax, sdf_matches_distance=sdf_ok, n=int(len(Z)),
                p1_distance_s=float(best[1] / sbar))
    return Z, d, info


def gwn(Q, P, N, A, device, chunk_q=256, chunk_p=131072):
    """generalised winding number of the oriented point set at Q (brute force, float32 on the GPU, relative coords)."""
    import torch
    c = P.mean(0)
    Pt = torch.from_numpy((P - c).astype(np.float32)).to(device)
    Wt = torch.from_numpy((N * A[:, None]).astype(np.float32)).to(device)
    eps = float(np.sqrt(np.median(A))) * 0.3
    out = np.empty(len(Q))
    for a in range(0, len(Q), chunk_q):
        q = torch.from_numpy((Q[a:a + chunk_q] - c).astype(np.float32)).to(device)
        acc = torch.zeros(len(q), device=device)
        for b in range(0, len(Pt), chunk_p):
            d = Pt[None, b:b + chunk_p] - q[:, None]                       # p - q
            r = d.norm(dim=-1).clamp_min(eps)
            acc += ((d * Wt[None, b:b + chunk_p]).sum(-1) / r ** 3).sum(1)
        out[a:a + len(q)] = (acc / (4 * np.pi)).cpu().numpy()
    return out


class SurfelField:
    """Opt-in field variant (--field-variant surfel): levelset_geometry.Field with each true point a DISC of radius r_j
    (--disc-c x its 8th-neighbour distance) in its tangent plane instead of an infinite plane: per neighbour
    d_j = sqrt(h_j^2 + max(0, rho_j - r_j)^2) signed by h_j (h = normal offset, rho = tangential offset), blended with
    Field's weights and neighbour choice. Beyond an edge or a thin tip the distance keeps growing, so the tangent plane
    no longer extends into empty space as a zero level."""

    def __init__(self, P, N, sbar, tree, k=2, nearest_side=True, k_near=16, disc_c=0.6, workers=-1):
        self.P, self.N, self.sbar, self.tree, self.k = P, N, sbar, tree, k
        self.nearest_side, self.k_near, self.workers = nearest_side, k_near, workers
        self.R = disc_c * tree.query(P, 9, workers=workers)[0][:, -1]

    def __call__(self, Y, side=None, chunk=1_000_000):
        f = np.empty(len(Y))
        for a in range(0, len(Y), chunk):
            y = Y[a:a + chunk]
            if self.nearest_side:
                dist, nb = self.tree.query(y, self.k_near, workers=self.workers)
                same = (self.N[nb] * self.N[nb[:, :1]]).sum(-1) > 0
                use = same & (np.cumsum(same, 1) <= self.k)
            else:
                dist, nb = self.tree.query(y, self.k, workers=self.workers)
                use = np.ones_like(dist, bool)
            w = use / (dist ** 2 + self.sbar ** 2)
            w /= w.sum(1, keepdims=True)
            v = y[:, None, :] - self.P[nb]
            h = (v * self.N[nb]).sum(-1)
            rho = np.sqrt(np.maximum((v * v).sum(-1) - h * h, 0.0))
            d = np.sqrt(h * h + np.maximum(rho - self.R[nb], 0.0) ** 2)
            f[a:a + chunk] = (w * np.where(h >= 0, d, -d)).sum(1)
        return f, 0.5 * f * f


class GwnSignField:
    """Opt-in field variant (--field-variant gwnsign): the trained field f (levelset_geometry.Field) with its SIGN taken
    from the generalised winding number w of the oriented points wherever w is confident (|w - 0.5| > --gwn-conf) and
    |f| > --gwn-tau spacings; near the zero level (|f| <= tau) and where w is ambiguous (inside sub-spacing plates, at
    the surface) the local sign stays, so the zero level near the surface is unchanged. Tests how much of the field's
    wrong sign (thin tips, the far skin of thin sheets) and of the decoded phantom surface a global inside/outside
    removes. Brute-force winding numbers on the GPU (slow; audit only)."""

    def __init__(self, base, P, N, A, sbar, device, tau=0.25, conf=0.25):
        self.base, self.P, self.N, self.A, self.sbar = base, P, N, A, sbar
        self.device, self.tau, self.conf = device, tau, conf

    def __call__(self, Y, side=None):
        f, s = self.base(Y)
        far = np.flatnonzero(np.abs(f) > self.tau * self.sbar)
        if len(far):
            w = gwn(Y[far], self.P, self.N, self.A, self.device)
            ok = np.abs(w - 0.5) > self.conf
            idx = far[ok]
            f[idx] = np.where(w[ok] > 0.5, -1.0, 1.0) * np.abs(f[idx])
        return f, 0.5 * f * f


def bands(dist_s, wrong, mag):
    rows = []
    for lo, hi in BANDS:
        m = (dist_s >= lo) & (dist_s < hi)
        if m.sum() == 0:
            continue
        rows.append(dict(band=f"{lo}-{hi}", n=int(m.sum()), wrong_sign=float(wrong[m].mean()),
                         mag_median=float(np.median(mag[m])), mag_p90=float(np.percentile(mag[m], 90))))
    return rows


def audit_item(a, name, i, LC, LS, GC, device):
    from ariadne.joint.format import JointDataset
    from ariadne.joint.registry import load_registry
    rng = np.random.default_rng([a.seed, i])
    t0 = time.time()
    ds, e = JointDataset(name), load_registry()[name]
    patch = e.get("patch") or {}
    it = LC.Item(ds, "test", i, patch.get("base_div", 8), nearest_side=a.nearest_side, field_k=a.field_k)
    tag = ds.item("test", i)["tag"]
    P, N, s = it.P, it.N, it.sbar
    res = dict(dataset=name, item=i, tag=tag, n_points=int(len(P)), sbar=s, field_k=a.field_k,
               nearest_side=a.nearest_side, orient=a.orient, field_variant=a.field_variant)
    lc = ds.cache("test", i, a.nmax, 0)
    _, _, own, two = LS.leaf_info(lc, N, len(P), 70.0)
    thin = two[own]
    path = source_path(name, tag)
    fl = fluid_points(path, it.tree, s, a.max_s, a.n_fluid, rng) if path.exists() else None
    if fl is not None:
        res["fluid"] = fl[2]
        log(f"{name} {i}: fluid points {fl[2]}")
        if len(fl[0]) == 0:
            fl = None
    # 1. normals vs the fluid vote
    vote = None
    if fl is not None:
        Y, dist = fl[0], fl[1]
        dv, jv = cKDTree(Y).query(P, 8, workers=-1)
        ok = dv < a.vote_r * s
        vote = np.where(ok, np.sign(((Y[jv] - P[:, None, :]) * N[:, None, :]).sum(-1)), 0).sum(1)
        has = vote != 0
        res["normals"] = dict(voted=float(has.mean()), inward=float((vote[has] < 0).mean()),
                              inward_thin=float((vote[has & thin] < 0).mean()) if (has & thin).any() else None,
                              inward_other=float((vote[has & ~thin] < 0).mean()) if (has & ~thin).any() else None)
        log(f"{name} {i}: normals voted {100 * has.mean():.1f}%, inward {100 * res['normals']['inward']:.2f}% "
            f"(thin {res['normals']['inward_thin']}, other {res['normals']['inward_other']})")
        if a.orient == "fluid":                     # the single nearest fluid point, clearly off the tangent plane
            d1, j1 = cKDTree(Y).query(P, workers=-1)
            v1 = Y[j1] - P
            h1 = (v1 * N).sum(1)
            sg = np.where((d1 < 0.5 * s) & (np.abs(h1) > 0.3 * np.maximum(d1, 1e-300)), np.sign(h1), 0.0)
            vi = np.flatnonzero(sg != 0)
            ni = np.flatnonzero(sg == 0)
            if len(ni):
                j = vi[cKDTree(P[vi]).query(P[ni], workers=-1)[1]]
                sg[ni] = np.where((N[ni] * (N[j] * sg[j, None])).sum(1) >= 0, 1.0, -1.0)
            N = N * sg[:, None]
            it.N = N
            it.field = LS.Field(P, N, s, it.tree, k=a.field_k, workers=-1, nearest_side=a.nearest_side,
                                k_near=max(16, 2 * a.field_k))
            vote = vote * sg
            res["reoriented"] = float((sg < 0).mean())
            log(f"  re-oriented {int((sg < 0).sum()):,} normals by the fluid vote")
    if a.field_variant == "surfel":
        it.field = SurfelField(P, N, s, it.tree, k=a.field_k, nearest_side=a.nearest_side,
                               k_near=max(16, 2 * a.field_k), disc_c=a.disc_c)
    elif a.field_variant == "gwnsign":
        A0 = np.pi * it.tree.query(P, 9, workers=-1)[0][:, -1] ** 2 / 8.0
        it.field = GwnSignField(it.field, P, N, A0, s, device, tau=a.gwn_tau, conf=a.gwn_conf)
    # 2. the field at fluid points (all outside)
    if fl is not None:
        Y, dist = fl[0], fl[1]
        F, _ = it.field(Y)
        res["outside"] = bands(dist / s, F < 0, np.abs(F - dist) / s)
        log(f"  outside: wrong side {100 * (F < 0).mean():.2f}% of {len(Y):,} fluid points")
    # reference surface (unsigned truth)
    if name == "drivaerml_surf":
        R = load_module("levelset_shapes_render", HERE / "levelset_shapes_render.py")
        D, dnorm = R.dense_surface(name, i, P)
        tD = cKDTree(D)

        def tdist(Q):
            dd, j = tD.query(Q, workers=-1)
            h = np.abs(((Q - D[j]) * dnorm(j)).sum(1))
            return np.where(dd < s, h, dd)
    else:
        tD = it.tree

        def tdist(Q):
            dd, j = tD.query(Q, workers=-1)
            h = np.abs(((Q - P[j]) * N[j]).sum(1))
            return np.where(dd < s, h, dd)
    # 3. carriers + random leaf points vs the winding number
    center, half = np.asarray(lc.center, np.float64), np.asarray(lc.half, np.float64)
    U = GC.lattice_offsets(3)
    car = (center[:, None, :] + half[:, None, None] * U[None]).reshape(-1, 3)
    car_leaf = np.repeat(np.arange(len(center)), len(U))
    nr = a.rand_per_leaf
    rnd = (center[:, None, :] + half[:, None, None] * rng.uniform(-1, 1, (len(center), nr, 3))).reshape(-1, 3)
    Q = np.concatenate([car, rnd])
    A = np.pi * cKDTree(P).query(P, 9, workers=-1)[0][:, -1] ** 2 / 8.0
    t1 = time.time()
    w = gwn(Q, P, N, A, device)
    log(f"  winding number at {len(Q):,} queries in {time.time() - t1:.0f} s")
    if fl is not None:                               # sanity: w at fluid points should be ~0
        wf = gwn(fl[0][:20000], P, N, A, device)
        res["gwn_fluid_check"] = dict(mean=float(wf.mean()), share_inside=float((wf > 0.5).mean()))
    sel = rng.choice(len(P), min(20000, len(P)), replace=False)       # normals vs winding number: p +- 2 s n
    wo = gwn(P[sel] + 2 * s * N[sel], P, N, A, device)
    wi = gwn(P[sel] - 2 * s * N[sel], P, N, A, device)
    one = ~thin[sel]
    res["gwn_offset_check"] = dict(outside_ok=float((wo < 0.5).mean()),
                                   inside_ok_one_sided=float((wi[one] > 0.5).mean()) if one.any() else None)
    log(f"  winding number vs normals (p +- 2 s n): outside ok {100 * (wo < 0.5).mean():.1f}%, inside ok "
        f"(one-sided leaves) {100 * res['gwn_offset_check']['inside_ok_one_sided']:.1f}%")
    F, _ = it.field(Q)
    d = tdist(Q)
    conf = np.abs(w - 0.5) > 0.25
    inside = w > 0.5
    wrong = (F < 0) != inside
    mag = np.abs(np.abs(F) - d) / s
    nc = len(car)
    res["inout"] = dict(confident=float(conf.mean()),
                        carriers=bands(d[:nc][conf[:nc]] / s, wrong[:nc][conf[:nc]], mag[:nc][conf[:nc]]),
                        random=bands(d[nc:][conf[nc:]] / s, wrong[nc:][conf[nc:]], mag[nc:][conf[nc:]]))
    bad_leaf = np.zeros(len(center), bool)
    np.logical_or.at(bad_leaf, car_leaf[conf[:nc] & wrong[:nc]], True)
    res["leaves"] = dict(n=int(len(center)), wrong_carrier=float(bad_leaf.mean()),
                         wrong_carrier_two_sided=float(bad_leaf[two].mean()) if two.any() else None,
                         wrong_carrier_one_sided=float(bad_leaf[~two].mean()), two_sided=float(two.mean()))
    log(f"  carriers: wrong sign {100 * wrong[:nc][conf[:nc]].mean():.2f}% (confident {100 * conf[:nc].mean():.0f}%), "
        f"leaves with a wrong carrier {100 * bad_leaf.mean():.1f}% (two-sided {res['leaves']['wrong_carrier_two_sided']})")
    # 4. phantoms of the exact decode
    if not a.no_decode:
        t1 = time.time()
        row, X = LC.evaluate_item(it, lc, "signed", 3, None, thin)
        dx = tdist(X) / s
        dP, jP = it.tree.query(X, workers=-1)
        ph = dx > 3
        att = dict(n=int(ph.sum()))
        if ph.any():
            jj = jP[ph]
            att.update(far_from_points=float((dP[ph] > 3 * s).mean()), thin_leaf=float(thin[jj].mean()))
            if vote is not None:
                att["normal_voted_inward"] = float((vote[jj] < 0).mean())
        sub = rng.choice(len(X), min(a.n_gwn_samples, len(X)), replace=False)
        wx = gwn(X[sub], P, N, A, device)
        pg = np.abs(wx - 0.5) > 0.4
        res["phantoms"] = dict(samples=int(len(X)), over1=float((dx > 1).mean()), over3=float(ph.mean()),
                               accuracy_eval=row["accuracy"]["mean"], attribution=att,
                               completeness_eval=row.get("completeness"), missed_eval=row.get("missed_frac"),
                               two_sided_eval=(row.get("two_sided") or {}).get("accuracy"),
                               gwn_confident=float(pg.mean()), gwn_confident_thin=float(pg[thin[jP[sub]]].mean())
                               if thin[jP[sub]].any() else None, gwn_n=int(len(sub)))
        log(f"  phantoms by winding number (|w - 0.5| > 0.4): {100 * pg.mean():.2f}% of {len(sub):,} decoded samples")
        log(f"  exact decode: {len(X):,} samples, > 1 s {100 * (dx > 1).mean():.2f}%, > 3 s {100 * ph.mean():.2f}% "
            f"(eval accuracy {row['accuracy']['mean']:.4f}), {time.time() - t1:.0f} s; phantom attribution {att}")
    res["seconds"] = time.time() - t0
    return res


def report(a):
    rows = [json.loads(f.read_text()) for f in sorted(Path(a.out).glob("*.json")) if f.name != "summary.json"]
    pc = lambda x, k=1: "-" if x is None else f"{100 * x:.{k}f}%"          # noqa: E731

    def grp(bs, ranges):
        out = []
        for lo, hi in ranges:
            sel = [b for b in bs if float(b["band"].split("-")[0]) >= lo and float(b["band"].split("-")[1]) <= hi]
            n = sum(b["n"] for b in sel)
            out.append("-" if n == 0 else f"{100 * sum(b['wrong_sign'] * b['n'] for b in sel) / n:.1f}%")
        return " / ".join(out)
    md = ["| item | normals vs fluid: inward (other / thin) | winding no.: fluid inside / p+2sn out ok / p-2sn in ok "
          "| fluid pts on wrong side (0-1 / 1-4 / 4-25 s) | carriers wrong sign (0-1 / 1-4 / >4 s) | leaves with a "
          "wrong carrier (one- / two-sided) | exact decode: phantoms by winding no. (all / thin) | > 3 s from ref. "
          "| eval acc | missed |", "|---|---|---|---|---|---|---|---|---:|---:|"]
    for r in rows:
        nm, gf, go = r.get("normals"), r.get("gwn_fluid_check"), r.get("gwn_offset_check") or {}
        nrm = "-" if nm is None else f"{pc(nm['inward_other'])} / {pc(nm['inward_thin'])}"
        gw = (f"{'-' if gf is None else pc(gf['share_inside'])} / {pc(go.get('outside_ok'))} / "
              f"{pc(go.get('inside_ok_one_sided'))}")
        out = "-" if "outside" not in r else grp(r["outside"], [(0, 1), (1, 4), (4, 25)])
        car = grp(r["inout"]["carriers"], [(0, 1), (1, 4), (4, 25)])
        lv = r["leaves"]
        ph = r.get("phantoms") or {}
        lab = f"{r['dataset']} {r['item']}" + (" (fluid-oriented)" if r.get("orient") == "fluid" else "")
        md.append(f"| {lab} | {nrm} | {gw} | {out} | {car} | {pc(lv['wrong_carrier_one_sided'])} / "
                  f"{pc(lv['wrong_carrier_two_sided'])} | {pc(ph.get('gwn_confident'), 2)} / "
                  f"{pc(ph.get('gwn_confident_thin'), 2)} | {pc(ph.get('over3'), 2)} | "
                  f"{'-' if 'accuracy_eval' not in ph else format(ph['accuracy_eval'], '.4f')} | "
                  f"{pc(ph.get('missed_eval'), 2)} |")
    txt = "\n".join(md) + "\n"
    print(txt)
    (Path(a.out) / "summary_table.md").write_text(txt)


def diagnose(a, LC, device):
    """Why carriers get the wrong sign (opt-in mode `diagnose`): for every confidently wrong-signed carrier of the
    current field, is the truth outside while the nearest true point's plane says inside, is there a point of the
    OPPOSITE skin (normal facing away from the nearest point's) among the 16 nearest that the carrier is in front of
    (h > 0) within 2x the nearest distance, and how far apart are the two skins at the nearest point (distance to the
    nearest opposite-facing true point, in spacings)."""
    from ariadne.joint.format import JointDataset
    out = []
    for spec in a.items.split(","):
        name, i = spec.split(":")
        i = int(i)
        ds = JointDataset(name)
        it = LC.Item(ds, "test", i, 8, nearest_side=a.nearest_side, field_k=a.field_k)
        P, N, s = it.P, it.N, it.sbar
        lc = ds.cache("test", i, a.nmax, 0)
        c, h = np.asarray(lc.center, np.float64), np.asarray(lc.half, np.float64)
        Q = (c[:, None, :] + h[:, None, None] * LC.GC.lattice_offsets(3)[None]).reshape(-1, 3)
        A = np.pi * it.tree.query(P, 9, workers=-1)[0][:, -1] ** 2 / 8.0
        w = gwn(Q, P, N, A, device)
        F, _ = it.field(Q)
        conf = np.abs(w - 0.5) > 0.25
        wrong = conf & ((F < 0) != (w > 0.5))
        dist, nb = it.tree.query(Q[wrong], 16, workers=-1)
        hh = ((Q[wrong][:, None, :] - P[nb]) * N[nb]).sum(-1)
        opp = (N[nb] * N[nb[:, :1]]).sum(-1) < 0
        alt = (opp & (hh > 0) & (dist <= 2 * dist[:, :1])).any(1)
        p0 = nb[:, 0]
        dd, jj = it.tree.query(P[p0], 32, workers=-1)
        sep = np.where((N[jj] * N[p0][:, None]).sum(-1) < -0.5, dd, np.inf).min(1) / s
        r = dict(dataset=name, item=i, carriers=int(len(Q)), confident=float(conf.mean()),
                 wrong=float(wrong[conf].mean()), wrong_truth_outside=float((w[wrong] < 0.5).mean()),
                 opposite_skin_in_front=float(alt.mean()), skins_within_2s=float((sep < 2).mean()),
                 skin_sep_median=float(np.median(sep)), nearest_dist_median=float(np.median(dist[:, 0]) / s))
        log(r)
        out.append(r)
    (Path(a.out) / "diagnose.json").write_text(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["run", "report", "diagnose"])
    ap.add_argument("--items", default="superwing:507,drivaernet:76,nasa_crm:22,drivaerml_surf:0")
    ap.add_argument("--field-k", type=int, default=2)
    ap.add_argument("--nearest-side", action="store_true")
    ap.add_argument("--nmax", type=int, default=32)
    ap.add_argument("--orient", choices=["data", "fluid"], default="data")
    ap.add_argument("--vote-r", type=float, default=1.0, help="fluid vote radius (spacings)")
    ap.add_argument("--max-s", type=float, default=25.0, help="fluid points within this many spacings")
    ap.add_argument("--n-fluid", type=int, default=1_000_000)
    ap.add_argument("--rand-per-leaf", type=int, default=8)
    ap.add_argument("--no-decode", action="store_true")
    ap.add_argument("--field-variant", choices=["plane", "surfel", "gwnsign"], default="plane",
                    help="plane = levelset_geometry.Field (the trained target); surfel = SurfelField; gwnsign = "
                         "GwnSignField (opt-in tests)")
    ap.add_argument("--gwn-tau", type=float, default=0.25, help="gwnsign: keep the local sign where |f| <= tau s")
    ap.add_argument("--gwn-conf", type=float, default=0.25, help="gwnsign: winding number confident if |w-0.5| > this")
    ap.add_argument("--disc-c", type=float, default=0.6, help="surfel disc radius / 8th-neighbour distance")
    ap.add_argument("--n-gwn-samples", type=int, default=200000, help="decoded samples tested by winding number")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.mode == "report":
        return report(a)
    import torch
    LC = load_module("levelset_codec", HERE / "levelset_codec.py")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = a.device if torch.cuda.is_available() else "cpu"
    if a.mode == "diagnose":
        return diagnose(a, LC, dev)
    for spec in a.items.split(","):
        name, i = spec.split(":")
        f = out / f"{name}_{i}{'_fluidorient' if a.orient == 'fluid' else ''}.json"
        if f.exists():
            continue
        res = audit_item(a, name, int(i), LC, LC.LS, LC.GC, dev)
        f.write_text(json.dumps(res, indent=1))
    log("done")


if __name__ == "__main__":
    main()
