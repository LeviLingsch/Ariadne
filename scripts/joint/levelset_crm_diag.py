#!/usr/bin/env python
"""Why does the signed level-set token (route As, scripts/joint/levelset_codec.py) not transfer to NASA CRM? (18 Oct 2026)

Diagnostics per test item and leaf size, with one Ariadne checkpoint (levelset_codec.AsField, unchanged):
  leaves   h / sbar, point count, two-sided (normals spread > 70 deg), capped (the decode lattice hits --cap cells),
           region (NASA CRM: fuselage / wing / tail by coordinates), local spacing (median 4th-neighbour distance of the
           leaf's points / sbar), log(h / extent) (the encoder context's and decoder mixer's leaf_logh), kNN-edge log
           size ratios (e_logr).
  sigma    statistics of the coded field sigma = f / ell at the carriers: item mean / std (Coder.code's normalisation),
           per-leaf std of the normalised values (what the stat heads code), |f| / h.
  encoder  relL1 of the decoded sigma at the carriers, per leaf (sum |d - s| / sum |s|), split by the leaf bins above;
           |d - s| ell in median spacings (the physical field error).
  surface  at every true point p: the decoded field's first-order distance to its zero set, |f(p)| / |grad f(p)|
           (route A's 7-point central differences, step fd h), in median spacings; the same for the exact field
           (its floor). This is the field error where the surface is, free of the dense decoder's lattice.
  variants --variants, what the encoder context and the decoder mixer see as leaf_logh (= log(h / extent) as trained;
           carrier positions, values and edge features are scale-free and do not change):
             x<s>          extent multiplied by s (leaf_logh - log s);
             med<v>        leaf_logh shifted so that the item's median is v (a decoder-side rule: the leaf tree is
                           known); med<v>clip also clips to the training range [TRAIN_LO, TRAIN_HI];
             const<v>      every leaf_logh = v (no scale information);
             suffix ov0    each query decoded in its own leaf only (no PoU blend of neighbouring leaves' predictions).
  transform --perm i,j,k / --flip a,b,c (opt-in): the item's points, normals and leaf centres are mapped to
           y_d = flip_d x_perm[d] (an axis permutation / mirror: the leaf tree stays the same tree, the carriers the same
           set); tests whether the token depends on the surface's orientation in the axis-aligned leaf frame.
  dense    --dense-nmax: levelset_codec.decode_signed's marching cubes + Newton decode (same arithmetic), keeping each
           sample's leaf; accuracy split by the owner leaf's bins and the nearest true point's region, for the first
           variant (and the exact field with --dense-exact).

  python scripts/joint/levelset_crm_diag.py --runs nasa_crm_22 --ckpt $AE/Ariadne_lsft_sdn3/ckpt_final.pt \\
      --label sdn3 --nearest-side --nmax 16 --variants x1,med-5.9,x1ov0 --dense-nmax 16 \\
      --out $SCRATCH/ariadne/levelset_crm/diag
Output: <out>/<label>_<run>.json (summaries), <out>/<label>_<run>_n<nm>.npz (per-leaf / per-point arrays).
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

from ariadne.joint.format import JointDataset                                       # noqa: E402
from ariadne.joint.registry import load_registry                                    # noqa: E402


def load_module(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


LC = load_module("levelset_codec", HERE / "levelset_codec.py")
LS, GC = LC.LS, LC.GC
H_BINS = [0, 1, 2, 4, 8, 16, np.inf]
SP_BINS = [0, 0.5, 1, 2, 4, 8, np.inf]
TRAIN_LO, TRAIN_HI = -6.8, -3.8          # leaf_logh q1 / q99 of SuperWing + DrivAerNet++ train items (n16-64)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def regions(run, P):
    """Point labels: NASA CRM fuselage / wing / tail by coordinates (fuselage radius ~3.1, tail behind x = 59); else all."""
    if not run.startswith("nasa_crm"):
        return np.zeros(len(P), np.int64), ["all"]
    ay, x = np.abs(P[:, 1]), P[:, 0]
    lab = np.where(x >= 59.0, np.where(ay >= 1.2, 2, 0), np.where(ay >= 3.0, 1, 0))
    return lab, ["fuselage", "wing", "tail"]


def bins_of(v, edges):
    return np.clip(np.searchsorted(edges, v, side="right") - 1, 0, len(edges) - 2)


def bin_names(edges):
    return [f"{edges[i]:g}-{edges[i + 1]:g}" for i in range(len(edges) - 1)]


def grouped(groups, num, den=None):
    """groups: {name: mask} -> {name: dict(n, value = sum num / sum den (or mean num), share of the total num)}."""
    out, tot = {}, float(num.sum())
    for k, m in groups.items():
        if not m.any():
            continue
        v = float(num[m].sum() / den[m].sum()) if den is not None else float(num[m].mean())
        out[k] = dict(n=int(m.sum()), value=v, share=float(num[m].sum() / max(tot, 1e-300)))
    return out


def leaf_groups(F):
    g = {"all": np.ones(len(F["h"]), bool)}
    for i, nm in enumerate(bin_names(H_BINS)):
        g[f"h/sbar {nm}"] = F["hbin"] == i
    for i, nm in enumerate(bin_names(SP_BINS)):
        g[f"spacing {nm}"] = F["spbin"] == i
    g["two-sided"], g["one-sided"] = F["two"], ~F["two"]
    g["capped"], g["uncapped"] = F["capped"], ~F["capped"]
    for i, nm in enumerate(F["region_names"]):
        g[f"region {nm}"] = F["region"] == i
    return g


def parse_variant(spec):
    """-> (kind, value, clip, overlap) of a --variants entry."""
    ov = 0.0 if spec.endswith("ov0") else None
    sp = spec[:-3] if ov is not None else spec
    clip = sp.endswith("clip")
    sp = sp[:-4] if clip else sp
    for kind in ("x", "med", "const"):
        if sp.startswith(kind):
            return kind, float(sp[len(kind):]), clip, ov
    raise SystemExit(f"bad variant {spec}")


def variant_lv(fld, ext, spec):
    """-> (fld.lv with leaf_logh replaced so that finish(..., extent=ext) yields the variant's leaf_logh, that logh)."""
    kind, v, clip, _ = parse_variant(spec)
    lh = np.log(fld.half / ext)
    if kind == "x":
        new = lh - np.log(v)
    elif kind == "med":
        new = lh - np.median(lh) + v
    else:
        new = np.full_like(lh, v)
    if clip:
        new = np.clip(new, TRAIN_LO, TRAIN_HI)
    geo = dict(fld.lv["geo"], leaf_logh=(new + np.log(ext)).astype(np.float32))
    return dict(fld.lv, geo=geo), new


def code(coder, lv, ext, sig, Y, own, overlap=None):
    old = GC.OVERLAP
    if overlap is not None:
        GC.OVERLAP = float(overlap)
    try:
        return coder.code(lv, ext, [sig], Y, own)[0]
    finally:
        GC.OVERLAP = old


def make_fn(fld, coder, lv, ext, overlap=None):
    """The decoded f at (Y, own) with the variant's leaves and (optionally) another PoU overlap for the coder's pairs;
    the length scale ell keeps the training overlap (it is part of the coded field's definition)."""
    def fn(Y, own):
        ell = GC.length_scale(Y, own, fld.center, fld.half, fld.depth)
        return code(coder, lv, ext, fld.sig, Y, own, overlap) * ell
    return fn


class MappedCache:
    """A LeafCache with its centres mapped by an axis permutation / mirror (everything else unchanged)."""

    def __init__(self, lc, perm, flip):
        self._lc = lc
        self.center = np.asarray(lc.center, np.float64)[:, perm] * flip

    def __getattr__(self, k):
        return getattr(self._lc, k)


def map_item(it, perm, flip, nearest_side):
    from scipy.spatial import cKDTree
    it.P, it.N = it.P[:, perm] * flip, it.N[:, perm] * flip
    it.tree, it.lo = cKDTree(it.P), it.P.min(0)
    it.field = LS.Field(it.P, it.N, it.sbar, it.tree, nearest_side=nearest_side)


def exact_fn(it):
    return lambda Y, own: it.field(Y)[0]


def surface_error(fn, P, own, half, sbar, fd=0.25):
    f, g = LC.stencil(fn, P, own, half[own], fd)
    gn = np.linalg.norm(g, axis=1)
    return np.abs(f) / np.maximum(gn, 1e-12) / sbar, gn


def decode_signed_owned(fn, center, half, sbar, fd=0.25, refine=2, cap=24):
    """levelset_codec.decode_signed with the owner leaf of every sample kept (same arithmetic)."""
    Xs, ls, cs = [], [], []
    for m, lv, g1, xg, F in LC._lattice(fn, center, half, sbar, cap, nodes=True):
        n1 = m + 1
        F = F.reshape(len(lv), n1, n1, n1)
        xg = xg.reshape(n1, n1, n1, 3)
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
    X0, own = np.concatenate(Xs), np.concatenate(ls)
    cell = np.concatenate(cs) * half[own]
    X, last = X0.copy(), np.full(len(X0), np.inf)
    for _ in range(int(refine)):
        f, g = LC.stencil(fn, X, own, half[own], fd)
        d = (f / np.maximum((g * g).sum(1), 1e-12))[:, None] * g
        X = X - d
        last = np.linalg.norm(d, axis=1)
    ok = (last < 0.05 * sbar) & (np.linalg.norm(X - X0, axis=1) < cell)
    X = np.where(ok[:, None], X, X0)
    inside = (np.abs(X - center[own]) <= (1 + LC.CLIP) * half[own, None]).all(1)
    return X[inside], own[inside]


def thin_owned(X, own, lo, sbar):
    """levelset_geometry.thin (first point per sbar voxel), keeping the owners."""
    q = np.floor((X - lo) / sbar).astype(np.int64) + 1
    M = q.max(0) + 2
    key = (q[:, 0] * M[1] + q[:, 1]) * M[2] + q[:, 2]
    _, i = np.unique(key, return_index=True)
    i = np.sort(i)
    return X[i], own[i]


def dense(fn, it, F, region, rnames, fd, cap):
    t0 = time.time()
    X, own = decode_signed_owned(fn, F["center"], F["half"], it.sbar, fd, 2, cap)
    X, own = thin_owned(X, own, it.lo, it.sbar)
    d1, j = it.tree.query(X, workers=-1)
    d2 = np.abs(((X - it.P[j]) * it.N[j]).sum(1)) / it.sbar
    near = d1 <= 3 * it.sbar
    g = {"all": np.ones(len(X), bool)}
    for i, nm in enumerate(bin_names(H_BINS)):
        g[f"owner h/sbar {nm}"] = F["hbin"][own] == i
    g["owner two-sided"] = F["two"][own]
    g["owner capped"] = F["capped"][own]
    for i, nm in enumerate(rnames):
        g[f"region {nm}"] = region[j] == i
    sb = bins_of(F["pt_spacing"][j], SP_BINS)
    for i, nm in enumerate(bin_names(SP_BINS)):
        g[f"nearest-point spacing {nm}"] = sb == i
    acc = {k: dict(n=int((m & near).sum()), accuracy=float(d2[m & near].mean()) if (m & near).any() else float("nan"),
                   share=float(d2[m & near].sum() / max(d2[near].sum(), 1e-300)),
                   spurious=float(1 - near[m].mean()) if m.any() else float("nan"))
           for k, m in g.items()}
    return dict(accuracy=float(d2[near].mean()), samples=int(len(X)), seconds=float(time.time() - t0),
                groups=acc), dict(X=X.astype(np.float32), own=own, d2=d2.astype(np.float32), near=near)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="nasa_crm_22")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--nearest-side", action="store_true")
    ap.add_argument("--nmax", default="16")
    ap.add_argument("--variants", default="x1", help="leaf_logh variants (docstring); the first is the dense one")
    ap.add_argument("--dense-nmax", default="", help="n_max values with the dense decode")
    ap.add_argument("--dense-exact", action="store_true", help="also the exact field's dense decode")
    ap.add_argument("--perm", default="", help="axis permutation of the item, e.g. 0,2,1 (swap y and z)")
    ap.add_argument("--flip", default="", help="axis signs of the mapped item, e.g. 1,1,-1")
    ap.add_argument("--fd", type=float, default=0.25)
    ap.add_argument("--cap", type=int, default=24)
    ap.add_argument("--chunk-q", type=int, default=4_000_000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    import torch
    coder = GC.Coder(a.ckpt, a.device if torch.cuda.is_available() else "cpu", chunk_q=a.chunk_q)
    reg = load_registry()
    variants = [x for x in a.variants.split(",") if x]
    dense_nm = {int(x) for x in a.dense_nmax.split(",") if x}
    for run in a.runs.split(","):
        ds_name, item = run.rsplit("_", 1)
        ds = JointDataset(ds_name)
        it = LC.Item(ds, "test", int(item), (reg[ds_name].get("patch") or {}).get("base_div", 8),
                     nearest_side=a.nearest_side)
        region, rnames = regions(run, it.P)                         # labels from the original coordinates
        perm = [int(x) for x in a.perm.split(",")] if a.perm else [0, 1, 2]
        flip = np.array([float(x) for x in a.flip.split(",")]) if a.flip else np.ones(3)
        mapped = perm != [0, 1, 2] or (flip != 1).any()
        if mapped:
            map_item(it, perm, flip, a.nearest_side)
        spc = np.median(it.tree.query(it.P, 5, workers=-1)[0][:, 1:], 1) / it.sbar   # local spacing / sbar
        log(f"{run}: {len(it.P):,} points, sbar {it.sbar:.4g}, extent {it.ext:.4g}; {a.label} {a.ckpt}")
        res = dict(run=run, label=a.label, ckpt=a.ckpt, sbar=it.sbar, extent=it.ext, n_points=len(it.P), perm=perm,
                   flip=flip.tolist(),
                   point_spacing_q=dict(zip(["q10", "q50", "q90", "q99"],
                                            np.percentile(spc, [10, 50, 90, 99]).round(3).tolist())),
                   rows=[])
        for nm in [int(x) for x in a.nmax.split(",") if x]:
            lc = ds.cache("test", int(item), nm, 0)
            if mapped:
                lc = MappedCache(lc, perm, flip)
            center, half, own, two = LS.leaf_info(lc, it.N, len(it.P), 70.0)
            L = len(center)
            cnt = np.bincount(own, minlength=L)
            order = np.argsort(own, kind="stable")
            cuts = np.cumsum(cnt)[:-1]
            lsp = np.array([np.median(x) for x in np.split(spc[order], cuts)])
            lreg = np.array([np.bincount(x, minlength=len(rnames)).argmax() for x in np.split(region[order], cuts)])
            hs = half / it.sbar
            F = dict(center=center, half=half, h=hs, hbin=bins_of(hs, H_BINS), spbin=bins_of(lsp, SP_BINS), two=two,
                     capped=np.ceil(2 * hs) > a.cap, region=lreg, region_names=rnames, pt_spacing=spc)
            src, dst = np.asarray(lc.edge_src, np.int64), np.asarray(lc.dst(), np.int64)
            logr = np.log(half[src] / half[dst])
            logh = np.log(half / it.ext)
            t0 = time.time()
            fld = LC.AsField(it, lc, "signed", a.k, coder)
            K = len(fld.sig) // L
            sig = fld.sig
            mu, sd = float(sig.mean()), float(sig.std())
            z = ((sig - mu) / sd).reshape(L, K)
            f_car, _ = it.field(fld.car)
            lg = leaf_groups(F)
            row = dict(n_max=nm, leaves=L, leaf=dict(
                h_over_sbar_q=np.percentile(hs, [1, 10, 50, 90, 99]).round(3).tolist(),
                logh_q=np.percentile(logh, [1, 10, 50, 90, 99]).round(3).tolist(),
                e_logr_abs_q=np.percentile(np.abs(logr), [50, 90, 99, 100]).round(3).tolist(),
                e_logr_abs_gt_ln2=float((np.abs(logr) > np.log(2) + 1e-6).mean()),
                count_q=np.percentile(cnt, [10, 50, 90]).tolist(), two_sided=float(two.mean()),
                capped=float(F["capped"].mean()), capped_points=float(cnt[F["capped"]].sum() / cnt.sum()),
                bins={k: int(m.sum()) for k, m in lg.items()}),
                sigma=dict(mu=mu, sd=sd, q=np.percentile(sig, [1, 10, 50, 90, 99]).round(4).tolist(),
                           leaf_std_q=np.percentile(z.std(1), [1, 10, 50, 90, 99]).round(4).tolist(),
                           leaf_mean_abs_q=np.percentile(np.abs(z.mean(1)), [50, 90, 99]).round(4).tolist(),
                           absf_over_h_q=np.percentile(np.abs(f_car) / np.repeat(half, K), [50, 90, 99]).round(4).tolist()),
                variants=[])
            ex_err, _ = surface_error(exact_fn(it), it.P, own, half, it.sbar, a.fd)
            pg = {"all": np.ones(len(it.P), bool)}
            for i, nmb in enumerate(bin_names(H_BINS)):
                pg[f"own h/sbar {nmb}"] = F["hbin"][own] == i
            sb = bins_of(spc, SP_BINS)
            for i, nmb in enumerate(bin_names(SP_BINS)):
                pg[f"spacing {nmb}"] = sb == i
            pg["two-sided"], pg["capped"] = two[own], F["capped"][own]
            for i, nmb in enumerate(rnames):
                pg[f"region {nmb}"] = region == i
            row["surface_exact"] = grouped(pg, ex_err)
            log(f"  n{nm}: {L} leaves, logh q1/50/99 {row['leaf']['logh_q'][0]:.2f}/{row['leaf']['logh_q'][2]:.2f}/"
                f"{row['leaf']['logh_q'][4]:.2f}, |e_logr| q99 {row['leaf']['e_logr_abs_q'][2]:.2f}; sigma mu {mu:.3f} sd "
                f"{sd:.3f}; exact surface error {row['surface_exact']['all']['value']:.4f} ({time.time() - t0:.0f} s)")
            npz = dict(h=hs, count=cnt, two=two, capped=F["capped"], region=lreg, leaf_spacing=lsp, logh=logh,
                       pt_own=own, pt_region=region, pt_spacing=spc, pt_err_exact=ex_err)
            ell = GC.length_scale(fld.car, fld.own_c, center, half, fld.depth)
            for vi, tag in enumerate(variants):
                t0 = time.time()
                ov = parse_variant(tag)[3]
                lv, lh_v = variant_lv(fld, it.ext, tag)
                d = code(coder, lv, it.ext, sig, fld.car, fld.own_c, ov)
                e = np.abs(d - sig).reshape(L, K)
                num, den = e.sum(1), np.abs(sig).reshape(L, K).sum(1)
                ferr = (e * ell.reshape(L, K)).mean(1) / it.sbar                       # |d - s| ell, spacings
                rel = {k: dict(v, value=100 * v["value"]) for k, v in grouped(lg, num, den).items()}
                ferr_g = grouped(lg, ferr)
                serr, sg = surface_error(make_fn(fld, coder, lv, it.ext, ov), it.P, own, half, it.sbar, a.fd)
                v = dict(tag=tag, logh_q=np.percentile(lh_v, [1, 50, 99]).round(3).tolist(), relL1=rel,
                         field_err_sbar=ferr_g, surface=grouped(pg, serr),
                         grad_norm_q=np.percentile(sg, [1, 10, 50, 90, 99]).round(3).tolist(),
                         seconds=float(time.time() - t0))
                row["variants"].append(v)
                npz[f"leaf_relnum_v{vi}"], npz[f"leaf_relden_v{vi}"], npz[f"pt_err_v{vi}"] = num, den, serr
                log(f"  n{nm} {tag:16s} relL1 {rel['all']['value']:.2f}% | surface error {v['surface']['all']['value']:.4f}"
                    f" (exact {row['surface_exact']['all']['value']:.4f}) | field err {ferr_g['all']['value']:.4f} sbar"
                    f" ({v['seconds']:.0f} s)")
            if nm in dense_nm:
                lv0 = variant_lv(fld, it.ext, variants[0])[0]
                todo = ([("exact", exact_fn(it))] if a.dense_exact else []) + \
                       [(variants[0], make_fn(fld, coder, lv0, it.ext, parse_variant(variants[0])[3]))]
                for tag, fn in todo:
                    dres, darr = dense(fn, it, F, region, rnames, a.fd, a.cap)
                    row.setdefault("dense", {})[tag] = dres
                    for k2, v2 in darr.items():
                        npz[f"dense_{'exact' if tag == 'exact' else 'v0'}_{k2}"] = v2
                    log(f"  n{nm} dense {tag:12s} acc {dres['accuracy']:.4f} | "
                        + ", ".join(f"{k}: {g['accuracy']:.3f} ({100 * g['share']:.0f}%)"
                                    for k, g in dres["groups"].items() if k.startswith(("owner h", "region", "owner two")))
                        + f" ({dres['seconds']:.0f} s)")
            res["rows"].append(row)
            np.savez_compressed(out / f"{a.label}_{run}_n{nm}.npz", **npz)
            (out / f"{a.label}_{run}.json").write_text(json.dumps(res, indent=1, default=float))
    log("done")


if __name__ == "__main__":
    main()
