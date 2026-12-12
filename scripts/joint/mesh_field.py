#!/usr/bin/env python
"""Distance to a closed triangle mesh as a level-set training field (20 Oct 2026; CPU, for the data workers).

MeshField(V, F, sbar, signed) has the interface of levelset_geometry.Field: __call__(Y, side=None) -> (f, s) with
  d(y)  = |y - x(y)|, x(y) = the closest point on the triangles (exact point-triangle distance over the faces of the
          k nearest dense surface samples; the samples are area-uniform, about --oversample per (sbar / 2)^2 of area)
  sign  = sign((y - x) . n_pseudo) with the angle-weighted pseudo-normal of the closest feature (face normal, edge
          normal = sum of the two adjacent face normals, vertex normal = angle-weighted sum; Baerentzen & Aanaes 2005):
          exact inside / outside for a closed, outward-oriented manifold mesh, and local (no winding-number sum)
  f     = sign * d (signed=True) or d (signed=False);  s = d^2 / 2 (the unsigned route's coded field)
d2(Y): distance from each query to the nearest dense sample whose face normal faces away (n . n_x < 0) from the normal
at the query's closest point: small inside and around thin plates, in slots and at sharp tips (the two-surface loss
weight of train_levelset_ft.py --pair-weight).
The corpus meshes (scripts/joint/shapes_mesh_cache.py) are in the frame of the stored samples; transform() applies the
item's rotation / cube symmetry (mirrors reverse the winding).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def closest_on_triangles(Q, A, B, C):
    """-> closest points X (n, 3) and barycentric (n, 3) w.r.t. (A, B, C) (Ericson 5.1.5, vectorised)."""
    ab, ac, ap = B - A, C - A, Q - A
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = Q - B
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = Q - C
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    den = va + vb + vc
    den = np.where(np.abs(den) > 1e-300, den, 1e-300)
    v, w = vb / den, vc / den
    bary = np.stack([1 - v - w, v, w], 1)                              # interior
    sel = (vc <= 0) & (d1 >= 0) & (d3 <= 0)                           # edge AB
    t = np.where(sel, d1 / np.where(d1 - d3 != 0, d1 - d3, 1), 0)
    bary = np.where(sel[:, None], np.stack([1 - t, t, 0 * t], 1), bary)
    sel = (vb <= 0) & (d2 >= 0) & (d6 <= 0)                           # edge AC
    t = np.where(sel, d2 / np.where(d2 - d6 != 0, d2 - d6, 1), 0)
    bary = np.where(sel[:, None], np.stack([1 - t, 0 * t, t], 1), bary)
    e43, e56 = d4 - d3, d5 - d6
    sel = (va <= 0) & (e43 >= 0) & (e56 >= 0)                         # edge BC
    t = np.where(sel, e43 / np.where(e43 + e56 != 0, e43 + e56, 1), 0)
    bary = np.where(sel[:, None], np.stack([0 * t, 1 - t, t], 1), bary)
    one = np.ones_like(d1)
    bary = np.where(((d1 <= 0) & (d2 <= 0))[:, None], np.stack([one, 0 * one, 0 * one], 1), bary)   # vertices
    bary = np.where(((d3 >= 0) & (d4 <= d3))[:, None], np.stack([0 * one, one, 0 * one], 1), bary)
    bary = np.where(((d6 >= 0) & (d5 <= d6))[:, None], np.stack([0 * one, 0 * one, one], 1), bary)
    X = bary[:, :1] * A + bary[:, 1:2] * B + bary[:, 2:3] * C
    return X, bary


def load_frame(path, R=None, perm=None, flip=None):
    """The cached mesh (V, F) in an item's current frame: rotation R, then the cube symmetry (perm, flip)."""
    z = np.load(path)
    V, F = z["V"].astype(np.float64), z["F"].astype(np.int64)
    if R is not None:
        V = V @ np.asarray(R).T
    if perm is not None:
        V = V[:, np.asarray(perm)] * np.asarray(flip, np.float64)
        det = np.linalg.det(np.eye(3)[:, np.asarray(perm)] * np.asarray(flip, np.float64))
        if det < 0:                                       # a mirror reverses the winding: keep the normals outward
            F = F[:, [0, 2, 1]]
    return V, F


class MeshField:
    def __init__(self, V, F, sbar, signed=True, k=16, oversample=4.0, max_samples=2_000_000, seed=0, workers=1):
        self.workers = int(workers)                       # kd-tree query threads (1 in data workers, -1 for evals)
        self.V, self.F = np.asarray(V, np.float64), np.asarray(F, np.int64)
        self.sbar, self.signed, self.k = float(sbar), bool(signed), int(k)
        T = self.V[self.F]
        fn = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        area = 0.5 * np.linalg.norm(fn, axis=1)
        self.fn = fn / np.maximum(2 * area[:, None], 1e-300)
        # vertex pseudo-normals: angle-weighted face normals
        vn = np.zeros_like(self.V)
        for c in range(3):
            a, b = T[:, (c + 1) % 3] - T[:, c], T[:, (c + 2) % 3] - T[:, c]
            ang = np.arccos(np.clip((a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1),
                                                                 1e-300), -1, 1))
            np.add.at(vn, self.F[:, c], ang[:, None] * self.fn)
        self.vn = vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-300)
        # edge pseudo-normals: sum of the adjacent faces' normals; face_edge[f, c] = the edge opposite corner c
        E = np.stack([self.F[:, [1, 2]], self.F[:, [2, 0]], self.F[:, [0, 1]]], 1).reshape(-1, 2)
        E.sort(1)
        uniq, inv = np.unique(E, axis=0, return_inverse=True)
        en = np.zeros((len(uniq), 3))
        np.add.at(en, inv.ravel(), np.repeat(self.fn, 3, 0))
        self.en = en / np.maximum(np.linalg.norm(en, axis=1, keepdims=True), 1e-300)
        self.face_edge = inv.reshape(-1, 3)
        # dense area-uniform samples (candidate search) + the face centroids (tiny faces are never missed)
        n = int(min(max(oversample * area.sum() / (0.5 * self.sbar) ** 2, 4 * len(self.F)), max_samples))
        rng = np.random.default_rng(seed)
        fid = rng.choice(len(self.F), n, p=area / area.sum())
        u, v = rng.random(n), rng.random(n)
        flip = u + v > 1
        u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
        S = T[fid, 0] + u[:, None] * (T[fid, 1] - T[fid, 0]) + v[:, None] * (T[fid, 2] - T[fid, 0])
        self.S = np.concatenate([S, T.mean(1)])
        self.Sf = np.concatenate([fid, np.arange(len(self.F))])
        self.tree = cKDTree(self.S)
        nc = int(min(max(4.0 * area.sum() / self.sbar ** 2, 64), len(S)))     # ~4 per sbar^2: the d2 search
        self.Sc, self.Scf = S[:nc], fid[:nc]
        self.tree_c = cKDTree(self.Sc)

    @classmethod
    def from_npz(cls, path, sbar, signed=True, R=None, perm=None, flip=None, **kw):
        V, F = load_frame(path, R, perm, flip)
        return cls(V, F, sbar, signed, **kw)

    def closest(self, Y, chunk=200_000):
        """-> closest points X, their pseudo-normals, distances."""
        Y = np.asarray(Y, np.float64)
        Xo, No, Do = np.empty_like(Y), np.empty_like(Y), np.empty(len(Y))
        for a in range(0, len(Y), chunk):
            q = Y[a:a + chunk]
            _, nb = self.tree.query(q, self.k, workers=self.workers)
            cand = self.Sf[np.atleast_2d(nb)]
            best = np.full(len(q), np.inf)
            bx, bb, bf = np.zeros_like(q), np.zeros_like(q), np.zeros(len(q), np.int64)
            for j in range(cand.shape[1]):
                f = cand[:, j]
                T = self.V[self.F[f]]
                X, bar = closest_on_triangles(q, T[:, 0], T[:, 1], T[:, 2])
                d = np.linalg.norm(q - X, axis=1)
                m = d < best
                best[m], bx[m], bb[m], bf[m] = d[m], X[m], bar[m], f[m]
            # pseudo-normal of the closest feature
            nz = bb > 1e-9
            cnt = nz.sum(1)
            pn = self.fn[bf].copy()
            e = cnt == 2                                   # on an edge: the zero barycentric is the opposite corner
            if e.any():
                c = np.argmin(bb[e], 1)
                pn[e] = self.en[self.face_edge[bf[e], c]]
            vtx = cnt == 1                                 # at a vertex
            if vtx.any():
                c = np.argmax(bb[vtx], 1)
                pn[vtx] = self.vn[self.F[bf[vtx], c]]
            Xo[a:a + chunk], No[a:a + chunk], Do[a:a + chunk] = bx, pn, best
        return Xo, No, Do

    def __call__(self, Y, side=None):
        X, n, d = self.closest(Y)
        if self.signed:
            f = np.where(((np.asarray(Y) - X) * n).sum(1) >= 0, d, -d)
        else:
            f = d
        return f, 0.5 * d * d

    def d2(self, Y, k=128, cos_max=0.0):
        """distance to the nearest surface sample facing away from the normal at the query's closest point (coarse
        samples, ~4 per sbar^2, so the k nearest reach about 3 sbar: enough for exp(-d2 / sigma), sigma ~ 0.3 sbar).
        cos_max (opt-in, 21 Oct 2026): 'facing away' = n . n_x < cos_max (default 0: more than 90 deg apart; 0.5:
        more than 60 deg, so sharp corners and edges count as well as thin parts)."""
        X, n, _ = self.closest(Y)
        dd, nb = self.tree_c.query(np.asarray(Y, np.float64), min(k, len(self.Sc)), workers=self.workers)
        opp = (self.fn[self.Scf[nb]] * n[:, None, :]).sum(-1) < cos_max
        return np.where(opp.any(1), np.where(opp, dd, np.inf).min(1), 1e9)


class SharpField:
    """Opt-in corner-aware field (--corner-slope K, 21 Oct 2026): g(y) = f(y) (1 + (K - 1) c(y)) for a signed field
    f (MeshField or levelset_geometry.Field), c in [0, 1] the sharpness of the surface at y's closest surface point x:
    the largest angle between the surface normal at x and the normals of the surface samples within `radius` spacings
    of x (mesh: the coarse samples' face normals; points: the stored points' normals), ramped linearly from theta0 to
    theta1 degrees (defaults 0.5 s, 30-60 deg, tuned on 4 corpus items: ~30% of probes near a CAD wheel, 1-2% on a box;
    a flat face: 0; a 90 deg edge: 45 deg from the edge's averaged normal; 120 deg: 60 deg). The zero level and the
    sign are unchanged; c is constant along the normal lines, so a Newton step of g equals that of f to first order.
    The unsigned part s is passed through. Every other attribute is the base field's (S, Sc, d2, closest, ...)."""

    def __init__(self, base, k, theta0=30.0, theta1=60.0, radius=0.5, kn=16):
        self.base, self.k = base, float(k)
        self.c0, self.c1 = np.radians(theta0), np.radians(theta1)
        self.radius, self.kn = float(radius), int(kn)

    def __getattr__(self, name):
        return getattr(self.__dict__["base"], name)

    def sharpness(self, Y, X=None, n=None):
        b = self.base
        r = self.radius * b.sbar
        if hasattr(b, "tree_c"):                       # mesh: coarse samples around the closest point
            if X is None:
                X, n, _ = b.closest(Y)
            dd, nb = b.tree_c.query(X, min(self.kn, len(b.Sc)), workers=b.workers)
            nn = b.fn[b.Scf[nb]]
        else:                                          # points: the stored points around the nearest one
            _, j = b.tree.query(np.asarray(Y, np.float64), 1, workers=b.workers)
            X, n = b.P[j], b.N[j]
            dd, nb = b.tree.query(X, self.kn, workers=b.workers)
            nn = b.N[nb]
        cos = np.clip((nn * n[:, None, :]).sum(-1), -1.0, 1.0)
        ang = np.where(dd <= r, np.arccos(cos), 0.0).max(1)
        return np.clip((ang - self.c0) / (self.c1 - self.c0), 0.0, 1.0)

    def __call__(self, Y, side=None):
        b = self.base
        if hasattr(b, "tree_c") and b.signed:          # one closest-point search for both the field and c
            Y = np.asarray(Y, np.float64)
            X, n, d = b.closest(Y)
            f = np.where(((Y - X) * n).sum(1) >= 0, d, -d)
            return f * (1.0 + (self.k - 1.0) * self.sharpness(Y, X, n)), 0.5 * d * d
        f, s_ = b(Y, side) if side is not None else b(Y)
        return f * (1.0 + (self.k - 1.0) * self.sharpness(Y)), s_


def vertex_fill_points(V, F, spacing, seed=0, cap=262144, workers=-1):
    """Opt-in point set (--dense-mode vfill, 21 Oct 2026): the mesh's own geometry first, then only what it lacks.
      every used vertex, with its angle-weighted pseudo-normal (the average of the adjacent faces at an edge / corner):
        the tessellation is fine where the geometry is complex, and vertices sit exactly on sharp edges and corners;
      triangle centroids that fill a gap (more than spacing / 2 from every vertex; CAD slivers along dense strips do
        not), Poisson-thinned at `spacing`, with the face normal (large flat faces, long slivers);
      fill: a Poisson-disk sampling (radius `spacing`, two-sided as the corpus sampler) of the surface still farther
        than `spacing` from any of those points.
    -> points (N, 3), outward normals (N, 3), counts dict. Exact duplicate positions are merged."""
    from scipy.spatial import cKDTree
    from ariadne.joint.converters import shape_mesh as SM
    V, F = np.asarray(V, np.float64), np.asarray(F, np.int64)
    rng = np.random.default_rng([seed, 23])
    T = V[F]
    fn = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    area2 = np.linalg.norm(fn, axis=1)
    fn = fn / np.maximum(area2[:, None], 1e-300)
    vn = np.zeros_like(V)
    for c in range(3):
        a, b = T[:, (c + 1) % 3] - T[:, c], T[:, (c + 2) % 3] - T[:, c]
        ang = np.arccos(np.clip((a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1),
                                                             1e-300), -1, 1))
        np.add.at(vn, F[:, c], ang[:, None] * fn)
    used = np.unique(F)
    Pv, Nv = V[used], vn[used] / np.maximum(np.linalg.norm(vn[used], axis=1, keepdims=True), 1e-300)
    C = T.mean(1)
    gap = np.flatnonzero(cKDTree(Pv).query(C, workers=workers)[0] > 0.5 * spacing)
    keep_c = gap[SM.poisson_select(C[gap], spacing, rng, fn[gap])] if len(gap) else np.zeros(0, np.int64)
    Pc, Nc = C[keep_c], fn[keep_c]
    base = np.concatenate([Pv, Pc])
    A = 0.5 * float(area2.sum())
    X, f = SM.random_surface_points(V, F, int(min(4 * A / spacing ** 2 + 1024, 4_000_000)), rng)
    far = cKDTree(base).query(X, workers=workers)[0] > spacing
    X, f = X[far], f[far]
    keep = SM.poisson_select(X, spacing, rng, fn[f]) if len(X) else np.zeros(0, np.int64)
    Pf, Nf = X[keep], fn[f[keep]]
    P = np.concatenate([Pv, Pc, Pf])
    N = np.concatenate([Nv, Nc, Nf])
    _, uq = np.unique(np.round(P / (1e-9 + 1e-6 * spacing)), axis=0, return_index=True)
    uq = np.sort(uq)
    P, N = P[uq], N[uq]
    if len(P) > cap:                                   # very large tessellations: a random subset (rare)
        k = np.sort(rng.choice(len(P), cap, replace=False))
        P, N = P[k], N[k]
    return P, N, dict(vertices=int(len(Pv)), centroids=int(len(Pc)), fill=int(len(Pf)), total=int(len(P)))


def densify(it, V, F, level, seed=0, mode="iso", workers=-1):
    """Opt-in (21 Oct 2026): replace a corpus item's stored points by a new point set from its (current-frame) mesh:
    mode iso: an iso sampling at corpus level L (shape_mesh.sample_shape, n_target = area L^2 clipped to [1024, 65536],
    as the converter draws its items); mode vfill: vertex_fill_points with the level's spacing 0.85 / L (the shape's
    longest bbox side is 1). The leaf tree then follows the mesh, not the stored sampling. Updates P, N (outward),
    kd-tree, median spacing, bbox; returns the stored spacing it replaced. workers: kd-tree query threads (1 in the
    training data workers)."""
    from scipy.spatial import cKDTree
    from ariadne.joint.converters import shape_mesh as SM
    V, F = np.asarray(V, np.float64), np.asarray(F, np.int64)
    s0 = it.sbar
    if mode == "vfill":
        P, N, counts = vertex_fill_points(V, F, 0.85 / level, seed, workers=workers)
        it.densify_counts = counts
    else:
        _, area = SM.face_geom(V, F)
        n_target = int(np.clip(round(float(area.sum()) * level * level), 1024, 65536))
        smp = SM.sample_shape(V, F, n_target, "iso", np.random.default_rng([seed, int(level), 11]))
        P, N = smp["points"], smp["normals"]
    it.P, it.N = np.asarray(P, np.float64), np.asarray(N, np.float64)
    it.tree = cKDTree(it.P)
    it.sbar = float(np.median(it.tree.query(it.P, 2, workers=workers)[0][:, 1]))
    it.lo = it.P.min(0)
    it.ext = float((it.P.max(0) - it.lo).max())
    return s0
