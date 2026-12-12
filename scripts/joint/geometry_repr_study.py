#!/usr/bin/env python
"""How robust is each geometry representation to a capacity-limited token? A training-free 2-D study (20 Oct 2026).

The 23-bit token + decoder behaves like a smooth per-leaf function with about 3 modes per axis (renders/levelset_ft,
thin-part study). Here each candidate representation's TARGET is fitted in every leaf by weighted least squares with
M Legendre modes per axis (the proxy decoder), the leaf fits are blended with a partition of unity over overlapping
boxes (as Ariadne's PoU decoder), and the surface is extracted from the blend. Same leaves, same proxy, same shapes for
every representation, so differences come from the representation and its loss, not from training. Units: the point
spacing s = 1; leaves are axis-aligned squares of side --leaf (a 32-point leaf is ~6 s); shapes are rotated by 23 deg so
no feature lines up with the leaves.

Representations (columns):
  sdf       signed distance (what the level-set models code), uniform weights + surface rows f(p) = 0 (the trained
            objective: field loss at carriers + geometric loss at the true points);
  weighted  the same, with the loss weight 1 + alpha exp(-d2 / sigma) where d2 = distance to the nearest OPPOSITE-facing
            surface (large inside thin plates, in slots and at sharp tips), the user's "make the inner area count";
  hermite   the same + gradient rows grad f(p) = n(p) at the surface points (the user's gradient constraint);
  amplified g = f (1 + beta exp(-d2 / sigma)): the user's "magnetic" field, stronger where two surfaces are close; same
            zero set as f;
  twofield  leaves with two opposite-facing sides get two one-sided fields (each the point-to-plane distance to its own
            side), fitted separately and combined by max (solid between the sides) or min (air between): the split token;
  vector    closest-point vector field v(y) = c(y) - y (2 channels here, 3 tokens per leaf in 3-D), fitted per channel;
            the surface = band points projected by y + v(y) (neural-vector-field style); vector_eq: the same at equal
            bits (leaf side x sqrt 3, i.e. 3x the points per leaf);
  sdf_hi    the plain SDF with M + 2 modes (what more capacity alone would buy).
Opt-in (--reps): w_exp / w_cauchy = the SDF with the loss weight 1 + w_alpha exp(-d2 / w_sigma) or
1 + w_alpha / (1 + (d2 / w_sigma)^2), d2 = distance to the nearest opposite-facing surface (two surfaces with opposite
normals contributing); shell_<eps> = unsigned shell indicator, 0 within eps spacings of the surface and 1 elsewhere;
udf_trunc = min(distance / --udf-trunc, 1). Shell surfaces = the skeleton of the decoded low band (< 0.5, < 0.25).
Metrics per panel (feature window): acc = mean distance of the extracted surface to the true one; missed = share of the
true surface more than 0.5 s from the extraction; spurious = share of the extraction more than 1 s from the true surface.

  python scripts/joint/geometry_repr_study.py --modes 3 --out renders/geometry_repr
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import shapely
from numpy.polynomial import legendre as L
from scipy.spatial import cKDTree
from shapely import affinity
from shapely.geometry import Polygon, box

ROT = 23.0
REPS = ["sdf", "weighted", "hermite", "amplified", "twofield", "vector", "vector_eq", "sdf_hi"]
TITLE = {"sdf": "signed distance\n(current)", "weighted": "SDF, loss x(1+10 e^{-d2})\n(inner area weighted)",
         "hermite": "SDF + gradient\nconstraint at surface", "amplified": "'magnetic': f(1+4 e^{-d2})\n(2 surfaces = stronger)",
         "twofield": "two one-sided fields + max/min\n(split token: 2 tokens in 2-sided leaves)",
         "vector": "closest-point vectors\n(3 tokens / leaf in 3-D)",
         "vector_eq": "closest-point vectors,\nequal bits (leaves x sqrt 3)",
         "sdf_hi": "signed distance,\nmore modes"}


def title(rep, a):
    if rep.startswith("w_"):
        form, al, sg = rep[2:].split("@") if "@" in rep else (rep[2:], a.w_alpha, a.w_sigma)
        if form == "exp":
            return f"SDF, loss x(1+{float(al):g} e^(-d2/{float(sg):g}))\n(two opposite surfaces close)"
        return f"SDF, loss x(1+{float(al):g}/(1+(d2/{float(sg):g})^2))\n(sharp rise, long tail)"
    if rep.startswith("shell_"):
        return f"shell: 0 within {rep.split('_')[1]} s of the\nsurface, 1 elsewhere (unsigned)"
    if rep == "udf_trunc":
        return f"soft shell: min(dist / {a.udf_trunc:g} s, 1)\n(truncated unsigned distance)"
    return TITLE[rep] + (f" ({a.modes + 2} modes)" if rep == "sdf_hi" else "")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ── shapes (feature at the origin before rotation) ───────────────────────────────────────────────────────────────────
def shapes():
    out = {}
    for t in (0.5, 1.0, 2.0):
        out[f"plate t={t:g} s"] = Polygon([(-40, -t / 2), (0, -t / 2), (0, t / 2), (-40, t / 2)])
    a = np.radians(15.0)
    out["knife edge 30 deg"] = Polygon([(0, 0), (-40 * np.cos(a), -40 * np.sin(a)), (-40 * np.cos(a), 40 * np.sin(a))])
    out["crease 90 deg"] = Polygon([(0, 0), (-40, 0), (-40, -40), (0, -40)])
    g = 1.0
    out["slot gap=1 s"] = box(-40, -20, 20, 20).difference(box(0, -g / 2, 30, g / 2))
    return {k: affinity.rotate(v, ROT, origin=(0, 0)) for k, v in out.items()}


def boundary_samples(poly, ds=0.1):
    """dense boundary points + outward normals."""
    pts, nrm = [], []
    rings = [poly.exterior] + list(poly.interiors)
    for ring in rings:
        c = np.asarray(ring.coords)
        ccw = ring.is_ccw
        for a, b in zip(c[:-1], c[1:]):
            n = max(int(np.ceil(np.linalg.norm(b - a) / ds)), 1)
            u = (np.arange(n) + 0.5) / n
            pts.append(a + u[:, None] * (b - a))
            t = (b - a) / np.linalg.norm(b - a)
            nn = np.array([t[1], -t[0]]) if ccw else np.array([-t[1], t[0]])
            nrm.append(np.repeat(nn[None], n, 0))
    return np.concatenate(pts), np.concatenate(nrm)


class Target:
    """the exact fields of one shape: SDF, nearest point / normal, distance to the nearest opposite-facing surface."""

    def __init__(self, poly):
        self.poly = poly
        self.B, self.Bn = boundary_samples(poly)
        self.tree = cKDTree(self.B)

    def sdf(self, Y):
        d = shapely.distance(self.poly.boundary, shapely.points(Y))
        inside = shapely.contains_xy(self.poly, Y[:, 0], Y[:, 1])
        return np.where(inside, -d, d)

    def nearest(self, Y):
        _, j = self.tree.query(Y, workers=-1)
        return j

    def d2(self, Y, k=200):
        """distance to the nearest boundary point facing away (n . n_nearest < 0) from the nearest one."""
        dd, jj = self.tree.query(Y, k, workers=-1)
        opp = (self.Bn[jj] * self.Bn[jj[:, :1]]).sum(-1) < 0
        return np.where(opp.any(1), np.where(opp, dd, np.inf).min(1), 50.0)

    def closest_vec(self, Y):
        return self.B[self.nearest(Y)] - Y


# ── proxy decoder: per-leaf Legendre least squares + PoU blend ───────────────────────────────────────────────────────
def basis(U, M):
    """U (n, 2) in [-1, 1] -> values (n, M^2), d/du (n, M^2), d/dv (n, M^2)."""
    I = np.eye(M)
    vx = np.stack([L.legval(U[:, 0], I[i]) for i in range(M)], 1)
    vy = np.stack([L.legval(U[:, 1], I[i]) for i in range(M)], 1)
    dx = np.stack([L.legval(U[:, 0], L.legder(I[i])) if i else np.zeros(len(U)) for i in range(M)], 1)
    dy = np.stack([L.legval(U[:, 1], L.legder(I[i])) if i else np.zeros(len(U)) for i in range(M)], 1)
    V = (vx[:, :, None] * vy[:, None, :]).reshape(len(U), -1)
    Dx = (dx[:, :, None] * vy[:, None, :]).reshape(len(U), -1)
    Dy = (vx[:, :, None] * dy[:, None, :]).reshape(len(U), -1)
    return V, Dx, Dy


def leaves(T, size, window, phase=0.37):
    (x0, x1), (y0, y1) = window
    xs = np.arange(np.floor(x0 / size) - 1, np.ceil(x1 / size) + 1) * size + phase * size
    ys = np.arange(np.floor(y0 / size) - 1, np.ceil(y1 / size) + 1) * size + phase * size
    C = np.array([(x + size / 2, y + size / 2) for x in xs for y in ys])
    d = np.abs(T.sdf(C))
    return C[d < size]


class Proxy:
    def __init__(self, T, centers, size, M, overlap=1.25, ng=18):
        self.T, self.C, self.h, self.M, self.ov, self.ng = T, centers, size / 2, M, overlap, ng

    def local(self, Y, c):
        return (Y - c) / (self.ov * self.h)

    def fit_leaf(self, c, target, weight=None, surf_rows=1.0, grad_rows=0.0, surf_sel=None, surf_val=None):
        """weighted LS of `target` (callable Y -> values) in the expanded leaf box -> coefficients."""
        g = np.linspace(-1, 1, self.ng)
        U = np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
        Y = c + U * self.ov * self.h
        V, _, _ = basis(U, self.M)
        w = np.ones(len(Y)) if weight is None else weight(Y)
        rows, rhs, wts = [V], [target(Y)], [w / w.sum()]
        B, Bn = self.T.B, self.T.Bn
        m = (np.abs(B - c) <= self.ov * self.h).all(1)
        if surf_sel is not None:
            m &= surf_sel
        if m.sum() and (surf_rows or grad_rows):
            Us = self.local(B[m], c)
            Vs, Dx, Dy = basis(Us, self.M)
            ns = m.sum()
            if surf_rows:
                rows.append(Vs)
                rhs.append(np.zeros(ns) if surf_val is None else surf_val(B[m]))
                wts.append(np.full(ns, surf_rows / ns))
            if grad_rows:                                        # d/dy = d/du / (ov h)
                sc = 1.0 / (self.ov * self.h)
                rows += [Dx * sc, Dy * sc]
                rhs += [Bn[m, 0], Bn[m, 1]]
                wts += [np.full(ns, grad_rows / ns)] * 2
        A = np.concatenate(rows)
        b = np.concatenate(rhs)
        sw = np.sqrt(np.concatenate(wts))
        coef, *_ = np.linalg.lstsq(np.vstack([A * sw[:, None], 1e-4 * np.eye(A.shape[1])]),
                                   np.concatenate([b * sw, np.zeros(A.shape[1])]), rcond=None)
        return coef

    def eval_leaf(self, coef, c, Y):
        return basis(self.local(Y, c), self.M)[0] @ coef

    def blend(self, Y, per_leaf):
        """per_leaf(i, Ysub) -> values; PoU blend with cos^2 bumps over the expanded boxes."""
        num, den = np.zeros(len(Y)), np.zeros(len(Y))
        for i, c in enumerate(self.C):
            U = self.local(Y, c)
            m = (np.abs(U) < 1).all(1)
            if not m.any():
                continue
            b = np.prod(np.cos(0.5 * np.pi * U[m]) ** 2, 1)
            num[m] += b * per_leaf(i, Y[m])
            den[m] += b
        out = np.full(len(Y), np.nan)
        ok = den > 1e-9
        out[ok] = num[ok] / den[ok]
        return out


# ── representations ──────────────────────────────────────────────────────────────────────────────────────────────────
def run_rep(rep, T, P, a):
    """-> dict(field on the render grid or None, extracted points)."""
    sig = a.sigma
    if rep.startswith("w_"):                         # w_exp / w_cauchy[@alpha@sigma]: two-opposite-surfaces weight
        form, al, sg = (rep[2:].split("@") + [a.w_alpha, a.w_sigma])[:3] if "@" not in rep else rep[2:].split("@")
        al, sg = float(al), float(sg)
        if form == "exp":
            wf = lambda Y: 1.0 + al * np.exp(-T.d2(Y) / sg)                                     # noqa: E731
        else:
            wf = lambda Y: 1.0 + al / (1.0 + (T.d2(Y) / sg) ** 2)                               # noqa: E731
        co = [P.fit_leaf(c, target=T.sdf, weight=wf, surf_rows=1.0) for c in P.C]
        return dict(kind="scalar", f=lambda Y: P.blend(Y, lambda i, y: P.eval_leaf(co[i], P.C[i], y)))
    if rep.startswith("shell") or rep == "udf_trunc":  # unsigned shell fields; surface = skeleton of the low band
        if rep == "udf_trunc":
            tg, thr = (lambda Y: np.minimum(np.abs(T.sdf(Y)) / a.udf_trunc, 1.0)), 0.25
        else:
            eps = float(rep.split("_")[1])
            tg, thr = (lambda Y, e=eps: (np.abs(T.sdf(Y)) > e).astype(float)), 0.5
        co = [P.fit_leaf(c, target=tg, surf_rows=1.0) for c in P.C]
        return dict(kind="shell", thr=thr, f=lambda Y: P.blend(Y, lambda i, y: P.eval_leaf(co[i], P.C[i], y)))
    if rep in ("sdf", "sdf_hi", "weighted", "hermite"):
        Q = P if rep != "sdf_hi" else Proxy(T, P.C, 2 * P.h, P.M + 2)
        kw = dict(target=T.sdf, surf_rows=1.0)
        if rep == "weighted":
            kw["weight"] = lambda Y: 1.0 + a.alpha * np.exp(-T.d2(Y) / sig)
        if rep == "hermite":
            kw["grad_rows"] = 1.0
        co = [Q.fit_leaf(c, **kw) for c in Q.C]
        return dict(kind="scalar", f=lambda Y: Q.blend(Y, lambda i, y: Q.eval_leaf(co[i], Q.C[i], y)))
    if rep == "amplified":
        tg = lambda Y: T.sdf(Y) * (1.0 + a.beta * np.exp(-T.d2(Y) / sig))          # noqa: E731
        co = [P.fit_leaf(c, target=tg, surf_rows=1.0) for c in P.C]
        return dict(kind="scalar", f=lambda Y: P.blend(Y, lambda i, y: P.eval_leaf(co[i], P.C[i], y)))
    if rep == "twofield":
        comps = []
        for c in P.C:
            m = (np.abs(T.B - c) <= P.ov * P.h).all(1)
            nb = T.Bn[m]
            if m.sum() >= 4:
                mu = nb.mean(0)
                spread = (nb @ (mu / max(np.linalg.norm(mu), 1e-12))).min() if np.linalg.norm(mu) > 1e-6 else -1.0
            else:
                spread = 1.0
            if spread >= np.cos(np.radians(70.0)):
                comps.append(("one", P.fit_leaf(c, target=T.sdf, surf_rows=1.0), None, None))
                continue
            _, Vv = np.linalg.eigh(nb.T @ nb)
            e = None
            for cand in (Vv[:, -1], Vv[:, -2]):                  # the split direction must leave points on both sides
                if (nb @ cand >= 0).any() and (nb @ cand < 0).any():
                    e = cand
                    break
            if e is None:
                comps.append(("one", P.fit_leaf(c, target=T.sdf, surf_rows=1.0), None, None))
                continue
            sides = []
            for sgn in (1.0, -1.0):
                sel_pts = m & ((T.Bn @ e) * sgn >= 0)
                Bs, Bns = T.B[sel_pts], T.Bn[sel_pts]
                tr = cKDTree(Bs)

                def one_sided(Y, Bs=Bs, Bns=Bns, tr=tr):
                    j = tr.query(Y, workers=-1)[1]
                    return ((Y - Bs[j]) * Bns[j]).sum(1)
                sides.append(P.fit_leaf(c, target=one_sided, surf_rows=1.0, surf_sel=sel_pts))
            mid = 0.5 * (T.B[m & (T.Bn @ e >= 0)].mean(0) + T.B[m & (T.Bn @ e < 0)].mean(0))
            op = "max" if T.sdf(mid[None])[0] < 0 else "min"
            comps.append(("two", sides[0], sides[1], op))

        def leaf_val(i, y):
            kind, c0, c1, op = comps[i]
            v0 = P.eval_leaf(c0, P.C[i], y)
            if kind == "one":
                return v0
            v1 = P.eval_leaf(c1, P.C[i], y)
            return np.maximum(v0, v1) if op == "max" else np.minimum(v0, v1)
        return dict(kind="scalar", f=lambda Y: P.blend(Y, leaf_val),
                    two_sided=float(np.mean([k[0] == "two" for k in comps])))
    if rep in ("vector", "vector_eq"):
        Q = P if rep == "vector" else P.eq_bits
        cx = [Q.fit_leaf(c, target=lambda Y: T.closest_vec(Y)[:, 0], surf_rows=1.0) for c in Q.C]
        cy = [Q.fit_leaf(c, target=lambda Y: T.closest_vec(Y)[:, 1], surf_rows=1.0) for c in Q.C]
        return dict(kind="vector",
                    v=lambda Y: np.stack([Q.blend(Y, lambda i, y: Q.eval_leaf(cx[i], Q.C[i], y)),
                                          Q.blend(Y, lambda i, y: Q.eval_leaf(cy[i], Q.C[i], y))], 1))
    raise ValueError(rep)


def extract(res, grid, shape_, band=2.0):
    """-> extracted surface points (n, 2) and the field image (or |v|)."""
    from skimage import measure
    X, Yg = grid
    G = np.stack([X.ravel(), Yg.ravel()], 1)
    dx = X[1, 0] - X[0, 0]
    if res["kind"] == "shell":
        from skimage.morphology import skeletonize
        F = res["f"](G).reshape(shape_)
        sk = skeletonize(np.isfinite(F) & (np.nan_to_num(F, nan=1.0) < res["thr"]))
        ii, jj = np.nonzero(sk)
        return np.stack([X[0, 0] + ii * dx, Yg[0, 0] + jj * dx], 1), F
    if res["kind"] == "scalar":
        F = res["f"](G).reshape(shape_)
        pts = []
        for cnt in measure.find_contours(np.nan_to_num(F, nan=0.0), 0.0, mask=np.isfinite(F)):
            pts.append(np.stack([X[0, 0] + cnt[:, 0] * dx, Yg[0, 0] + cnt[:, 1] * dx], 1))
        return (np.concatenate(pts) if pts else np.zeros((0, 2))), F
    V = res["v"](G)
    nv = np.linalg.norm(V, axis=1)
    ok = np.isfinite(nv) & (nv < band)
    return G[ok] + V[ok], nv.reshape(shape_)


def metrics(E, T, window):
    (x0, x1), (y0, y1) = window
    inw = lambda Z: (Z[:, 0] > x0 + 1) & (Z[:, 0] < x1 - 1) & (Z[:, 1] > y0 + 1) & (Z[:, 1] < y1 - 1)   # noqa: E731
    Bw = T.B[inw(T.B)]
    Ew = E[inw(E)] if len(E) else E
    if len(Ew) == 0:
        return dict(acc=None, missed=1.0, spurious=0.0)
    de = shapely.distance(T.poly.boundary, shapely.points(Ew))
    dm = cKDTree(Ew).query(Bw, workers=-1)[0]
    return dict(acc=float(np.mean(de[de < 1.0])) if (de < 1).any() else None, missed=float((dm > 0.5).mean()),
                spurious=float((de > 1.0).mean()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modes", type=int, default=5, help="Legendre modes per axis of the proxy decoder (5 reproduces "
                    "the fine-tuned level set's synthetic errors: 1 s plate ~0.08, 90 deg crease ~0.03)")
    ap.add_argument("--leaf", type=float, default=6.0)
    ap.add_argument("--alpha", type=float, default=10.0)
    ap.add_argument("--beta", type=float, default=4.0)
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--reps", default=",".join(REPS), help="also: w_exp, w_cauchy, shell_<eps>, udf_trunc")
    ap.add_argument("--w-alpha", type=float, default=1000.0)
    ap.add_argument("--w-sigma", type=float, default=0.3)
    ap.add_argument("--udf-trunc", type=float, default=2.0)
    ap.add_argument("--res", type=float, default=0.05)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    reps = a.reps.split(",")
    window = ((-9.0, 7.0), (-7.0, 7.0))
    xs = np.arange(window[0][0], window[0][1] + 1e-9, a.res)
    ys = np.arange(window[1][0], window[1][1] + 1e-9, a.res)
    X, Yg = np.meshgrid(xs, ys, indexing="ij")
    S = shapes()
    fig, axs = plt.subplots(len(S), len(reps), figsize=(2.55 * len(reps), 2.35 * len(S)), dpi=150, squeeze=False)
    table = {}
    for r, (name, poly) in enumerate(S.items()):
        T = Target(poly)
        C = leaves(T, a.leaf, ((window[0][0] - 8, window[0][1] + 8), (window[1][0] - 8, window[1][1] + 8)))
        P = Proxy(T, C, a.leaf, a.modes)
        big = a.leaf * np.sqrt(3.0)                           # 3 tokens per leaf in 3-D: sqrt(3) x the leaf side
        P.eq_bits = Proxy(T, leaves(T, big, ((window[0][0] - 12, window[0][1] + 12), (window[1][0] - 12,
                                                                                      window[1][1] + 12))), big, a.modes)
        table[name] = {}
        for cidx, rep in enumerate(reps):
            t0 = time.time()
            res = run_rep(rep, T, P, a)
            E, F = extract(res, (X, Yg), X.shape)
            mt = metrics(E, T, window)
            if "two_sided" in res:
                mt["two_sided_leaves"] = res["two_sided"]
            table[name][rep] = mt
            ax = axs[r][cidx]
            if res["kind"] == "shell":
                ax.imshow(np.clip(F, -0.25, 1.25).T, origin="lower", extent=(xs[0], xs[-1], ys[0], ys[-1]),
                          cmap="magma", vmin=-0.25, vmax=1.25, interpolation="nearest")
            elif res["kind"] == "scalar":
                ax.imshow(np.clip(F, -3, 3).T, origin="lower", extent=(xs[0], xs[-1], ys[0], ys[-1]), cmap="RdBu_r",
                          vmin=-3, vmax=3, interpolation="nearest")
            else:
                ax.imshow(np.clip(F, 0, 3).T, origin="lower", extent=(xs[0], xs[-1], ys[0], ys[-1]), cmap="Greys",
                          vmin=0, vmax=3, interpolation="nearest")
            xb, yb = poly.exterior.xy
            ax.plot(xb, yb, color="k", lw=1.0)
            for ring in poly.interiors:
                ax.plot(*ring.xy, color="k", lw=1.0)
            if len(E):
                if res["kind"] in ("scalar", "shell"):
                    ax.plot(E[:, 0], E[:, 1], ".", color="#00c000", ms=0.6)
                else:
                    ax.plot(E[:, 0], E[:, 1], ".", color="#00c000", ms=0.4, alpha=0.5)
            Lp = P.eq_bits if rep == "vector_eq" else P
            for c in Lp.C:                                       # leaf boxes
                ax.add_patch(plt.Rectangle(c - Lp.h, 2 * Lp.h, 2 * Lp.h, fill=False, ec="#777777", lw=0.35, ls=":"))
            ax.set_xlim(*window[0])
            ax.set_ylim(*window[1])
            ax.set_xticks([])
            ax.set_yticks([])
            acc = "-" if mt["acc"] is None else f"{mt['acc']:.2f}"
            ax.set_xlabel(f"acc {acc}  missed {100 * mt['missed']:.0f}%  spur {100 * mt['spurious']:.0f}%", fontsize=6.5)
            if r == 0:
                ax.set_title(title(rep, a), fontsize=7)
            if cidx == 0:
                ax.set_ylabel(name, fontsize=8)
            log(f"{name:>18} {rep:>9}: {mt} ({time.time() - t0:.1f} s)")
    fig.suptitle(f"Geometry representations through a capacity-limited token (proxy: {a.modes} Legendre modes per axis "
                 f"per {a.leaf:g} s leaf, PoU-blended); black = true surface, green = extracted surface, background = "
                 f"fitted field (RdBu, +-3 s) or |v| (grey); spacing s = 1, dotted = leaves, white = no leaf", fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    f = out / f"repr_study_M{a.modes}{a.tag}.png"
    fig.savefig(f, facecolor="white")
    (out / f"repr_study_M{a.modes}{a.tag}.json").write_text(json.dumps(dict(args=vars(a), metrics=table), indent=1))
    log("wrote", f)


if __name__ == "__main__":
    main()
