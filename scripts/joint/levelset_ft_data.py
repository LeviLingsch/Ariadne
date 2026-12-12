"""Training windows for fine-tuning Ariadne on the SIGNED level-set field (route As of scripts/joint/levelset_codec.py;
16 Oct 2026). The signed counterpart of geometry_ft_data.a_window, reusing its window / PoU / batching helpers.

Per surface item (train / val split): true points, source-mesh normals from the heightfield_normals_cache.py cache
(oriented globally outward), levelset_geometry.Field. Per leaf size n_max (the dataset's own cache, phase 0):
  carriers = the k^3 lattice per leaf (geometry_codec.lattice_offsets); coded field sigma = f / ell (f the signed IDW
  point-to-plane distance, ell = the PoU-weighted leaf length scale), normalised by its item mean / std as Coder.code
  does.
Window = the leaves nearest a random seed leaf (or the whole item), scored leaves at least 3 kNN hops from the edge
(geometry_ft_data.pick_window). Queries:
  carriers of scored leaves (sigma); "geometry sites": lattice sites near the surface (|f| < keep_tau h) and true points
  jittered by up to `jitter` spacings (where the decoder's Newton refinement evaluates: marching-cubes vertices lie
  within one lattice cell of the zero set), each with route A's 7-point central-difference stencil (step fd h). Every
  stencil point has its sigma target.
Geometric targets per site: X* = the exact field's Newton step Y - f grad f / |grad f|^2 (same stencil), its nearest
true point p* and that point's source normal n*. The trainer forms the decoded step from the predictions,
  f_j = (mu + sd y_j) ell_j (j = 0..6),  g = (f_+k - f_-k) / (2 fd h),  D = -f_0 g / max(|g|^2, 1/4) / h,
and penalises |n* . (Y + h D - p*)| / h and |Y + h D - X*| / h: precomputed c0 = n* . (Y - p*) / h, dY = (Y - X*) / h.
Micro-batch = collate_windows + g_kind 'As' + g_* tensors (gi, ell7, h, fd, mu, sd, c0, n, dY).
Opt-in scale handling (levelset_crm, 18 Oct 2026): logh = levelset_codec.leaf_logh rule for the windows' leaf_logh
(med<v> uses the item's median); logh_aug = A > 0 multiplies the extent the window's leaf_logh is computed with by
exp(U(-A, A)) per window (a random global shift of leaf_logh; the field, positions and edges are scale-free).
Opt-in control (kind="unsigned", g_kind 'Au'): route A's field sigma = s / ell^2 with the same source normals, sites
kept where sqrt(2 s) < keep_tau h, decoded step = route A's projection D = -grad s / h (central differences of
s_j = (mu + sd y_j) ell_j^2), X* = the exact field's step Y - grad s.
Opt-in thin-part handling (19 Oct 2026): squash = C > 0 (SItem / AsStream) codes g = levelset_codec.squash_field(f, C,
sbar) = C sbar tanh(f / (C sbar)) instead of f (carriers and stencil targets; the same zero level, slope 1 at it): the
token's dynamic range goes to the band near the surface, where a thin part's inside dip (-t/2 for skins t apart) lives.
X* is then the exact g's Newton step and p* = X* (a Newton step of g overshoots off the surface by about
C sbar sinh(2 d / (C sbar)) / 2 - d, so the true tangent plane would be a biased target). band = B > 0 (as_window)
adds g_qw = 1 + B [|f| < sbar] per query (true f): the trainer's field loss becomes the qw-weighted mean.
Opt-in (21 Oct 2026): carriers = a surface_carriers.SCHEMES name (SItem / AsStream): the encoder sees surface-following
carriers (fixed count per leaf; per-leaf positions in leaf_pos) normalised by the lattice's statistics, with the lattice
points kept as extra decoder queries; inside = K > 1: the coded field is levelset_codec.inside_field (slope K inside);
corner = K > 1 (AsStream): the field is mesh_field.SharpField (slope up to K at sharp edges / corners); pair may carry a
third value, the facing rule's cosine (mesh_field.MeshField.d2 cos_max); grad = (n_sites, step in spacings): gradient
stencils at that many geometry sites (gd gg_*: the trainer's --grad-weight loss on the decoded central differences).
Opt-in (22 Oct 2026): dense = (mode, levels, p) (AsStream, with mesh_root): with probability p an item's stored points
are replaced by a point set built from its mesh (SItem.densify_mesh -> mesh_field.densify: vfill = vertices + gap
centroids + fill, or an iso resample, at a level drawn from levels); its leaf trees, spacing and field follow the new
points; such items are not thinned.
Opt-in (22 Oct 2026, joint training): mesh_datasets (AsStream) = the datasets that take the mesh target from mesh_root
(default: all); the others keep the field built from their points. grid_mesh_datasets = structured-grid datasets
(SuperWing) whose field is the distance to the grid's own quads (SItem.attach_grid_mesh); they are not thinned.
"""
from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
from torch.utils.data import IterableDataset, get_worker_info

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

from ariadne.joint.format import JointDataset                                       # noqa: E402
from ariadne.joint.registry import load_registry                                    # noqa: E402
from ariadne.joint.windows import finish, window_edges                              # noqa: E402


def load_module(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


GD = load_module("geometry_ft_data", HERE / "geometry_ft_data.py")
LC = load_module("levelset_codec", HERE / "levelset_codec.py")
GC = GD.GC
STENCIL = GD.STENCIL


def thin_mask(P, ext, rng, blobs=6, max_log2=9.0, min_log2=2.0, r_lo=0.05, r_hi=0.35):
    """Density augmentation (opt-in, levelset_crm 18 Oct 2026): keep mask of a non-uniform thinning. 1..`blobs` balls
    (centres at random points, radii U(r_lo, r_hi) x extent), each keeping a fraction 2^-U(min_log2, max_log2) of its
    points (overlaps: the smallest fraction), the rest untouched: sparse regions with abrupt density changes next to
    the original sampling, as on CFD surface meshes (NASA CRM: local spacing 0.1-15 median spacings)."""
    keep = np.ones(len(P), np.float64)
    for _ in range(int(rng.integers(1, int(blobs) + 1))):
        c = P[int(rng.integers(len(P)))]
        inb = np.linalg.norm(P - c, axis=1) < ext * rng.uniform(r_lo, r_hi)
        keep[inb] = np.minimum(keep[inb], 2.0 ** -rng.uniform(min_log2, max_log2))
    return rng.random(len(P)) < keep


MappedCache = LC.MappedCache


class SItem(LC.Item):
    """LC.Item + per leaf size the carriers and the coded signed field.
    thin (opt-in dict: p + thin_mask kwargs) with rng: with probability p the item's points are thinned (thin_mask)
    and everything is rebuilt on the kept points as the codec would see such an item: kd-tree, median spacing, field
    and the n_max leaf trees (patch_cache.build_patch_cache with the dataset cache's parameters).
    sym_p (opt-in) with rng: with probability sym_p the item is mapped by a random symmetry of the cube (axis
    permutation + mirror; points, normals, leaf centres): the token is not rotation invariant, and the training items
    have one orientation each (SuperWing skins face +-y, NASA CRM's +-z).
    rot_p (opt-in, shape corpus 19 Oct 2026) with rng: with probability rot_p a uniformly random rotation instead
    (leaf trees rebuilt); AsStream applies it only to the datasets in rot_datasets."""

    def __init__(self, ds, split, i, base_div, normals, k=3, kind="signed", nearest_side=False, field_k=8, thin=None,
                 rng=None, sym_p=0.0, rot_p=0.0, squash=0.0, carriers=None, inside=0.0):
        super().__init__(ds, split, i, base_div, normals, workers=1, nearest_side=nearest_side, field_k=field_k)
        self.k, self.kind, self._a = int(k), kind, {}
        self.squash = float(squash or 0.0) if kind == "signed" else 0.0
        self.carriers = carriers if kind == "signed" else None         # opt-in surface_carriers.SCHEMES name
        self.inside = float(inside or 0.0) if kind == "signed" else 0.0  # opt-in interior slope
        self.thinned, self._lc, self.rotated, self.densified = False, {}, False, False
        if thin and rng is not None and rng.random() < float(thin.get("p", 0.0)):
            keep = thin_mask(self.P, self.ext, rng, **{k_: v for k_, v in thin.items() if k_ != "p"})
            if keep.sum() >= 256:
                from scipy.spatial import cKDTree
                self.P, self.N = self.P[keep], self.N[keep]
                self.tree = cKDTree(self.P)
                self.sbar = float(np.median(self.tree.query(self.P, 2, workers=1)[0][:, 1]))
                self.field = LC.LS.Field(self.P, self.N, self.sbar, self.tree, k=field_k, workers=1,
                                         nearest_side=nearest_side, k_near=max(16, 2 * field_k))
                self.thinned, self.kept = True, float(keep.mean())
        self.sym = None
        if rot_p and rng is not None and rng.random() < float(rot_p):
            # opt-in (shape corpus, 19 Oct 2026): a uniformly random rotation of the item (points, normals); the leaf
            # trees are rebuilt on the rotated points (leaf_cache), as for thinned items. CAD faces then no longer lie
            # on octree leaf faces, and the token sees every orientation, not only the cube's 48.
            from scipy.spatial import cKDTree
            from scipy.spatial.transform import Rotation
            R = Rotation.random(random_state=int(rng.integers(2 ** 31))).as_matrix()
            self.R = R
            self.P, self.N = self.P @ R.T, self.N @ R.T
            self.tree, self.lo = cKDTree(self.P), self.P.min(0)
            self.ext = float((self.P.max(0) - self.lo).max())
            self.field = LC.LS.Field(self.P, self.N, self.sbar, self.tree, k=field_k, workers=1,
                                     nearest_side=nearest_side, k_near=max(16, 2 * field_k))
            self.rotated = True
        if not self.rotated and sym_p and rng is not None and rng.random() < float(sym_p):
            perm, flip = rng.permutation(3), rng.choice([-1.0, 1.0], 3)
            if (perm != np.arange(3)).any() or (flip < 0).any():
                self.map_axes(perm, flip, nearest_side, field_k, workers=1)
                self.sym = (perm, flip)

    def attach_mesh(self, path, signed=True):
        """Opt-in (--mesh-target, 20 Oct 2026): the training field becomes the distance to the item's source mesh
        (mesh_field.MeshField; signed by the mesh's pseudo-normals, or unsigned), in the item's current frame (its
        rotation / cube symmetry applied to the mesh); thinning does not change it."""
        MF = load_module("mesh_field", HERE / "mesh_field.py")
        perm, flip = self.sym if self.sym is not None else (None, None)
        self.field = MF.MeshField.from_npz(path, self.sbar, signed, R=getattr(self, "R", None) if self.rotated else None,
                                           perm=perm, flip=flip)
        self.mesh_target = True

    def densify_mesh(self, path, level, mode="vfill", seed=0, signed=True):
        """Opt-in (--dense-mode, 22 Oct 2026): the item's points become a point set built from its source mesh in the
        current frame (mesh_field.densify: vfill / iso at corpus level `level`), and the training field the distance to
        that mesh at the new median spacing (as levelset_mesh_eval.py --dense-level); leaf trees are rebuilt."""
        MF = load_module("mesh_field", HERE / "mesh_field.py")
        perm, flip = self.sym if self.sym is not None else (None, None)
        V, F = MF.load_frame(path, getattr(self, "R", None) if self.rotated else None, perm, flip)
        MF.densify(self, V, F, level, seed, mode, workers=1)
        self.densified, self.thinned, self._a, self._lc = True, False, {}, {}
        self.field = MF.MeshField(V, F, self.sbar, signed)
        self.mesh_target = True

    def attach_grid_mesh(self, signed=True):
        """Opt-in (22 Oct 2026): structured-grid items (SuperWing): the training field becomes the distance to the grid's
        own quads (two triangles each, wound outward by the stored normals; geometry_surface_render.grid_shape), exact
        at the thin trailing edge where the field built from the points errs (te_decode_study.py). -> False (field
        unchanged) when the points are not a structured grid."""
        GS = load_module("geometry_surface_render", HERE / "geometry_surface_render.py")
        MF = load_module("mesh_field", HERE / "mesh_field.py")
        shape = GS.grid_shape(self.P, self.sbar)
        if shape is None:
            return False
        ni, nj = shape
        q = np.arange(ni * nj).reshape(ni, nj)
        a0, b0, c0, d0 = q[:-1, :-1].ravel(), q[:-1, 1:].ravel(), q[1:, 1:].ravel(), q[1:, :-1].ravel()
        T = np.concatenate([np.stack([a0, b0, c0], 1), np.stack([a0, c0, d0], 1)])
        fn = np.cross(self.P[T[:, 1]] - self.P[T[:, 0]], self.P[T[:, 2]] - self.P[T[:, 0]])
        flip = (fn * self.N[T].sum(1)).sum(1) < 0
        T[flip] = T[flip][:, [0, 2, 1]]
        self.field = MF.MeshField(self.P, T, self.sbar, signed)
        self.mesh_target = True
        return True

    def leaf_cache(self, n_max):
        if not (self.thinned or self.rotated or self.densified):
            lc = self.ds.cache(self.split, self.i, n_max, 0)
            return lc if self.sym is None else MappedCache(lc, *self.sym)
        if n_max not in self._lc:
            from ariadne.joint.patch_cache import build_patch_cache
            lc0 = self.ds.cache(self.split, self.i, n_max, 0)
            self._lc[n_max] = build_patch_cache(self.P, (n_max,), lc0.base_div, lc0.max_depth, lc0.knn,
                                                key=f"{'rot' if self.rotated else 'thin'}_{self.i}")[(n_max, 0)]
        return self._lc[n_max]

    def route(self, n_max, side_pass=None):
        if side_pass is not None:
            return self.side_route(n_max, int(side_pass))
        if n_max in self._a:
            return self._a[n_max]
        lc = self.leaf_cache(n_max)
        center, half = np.asarray(lc.center, np.float64), np.asarray(lc.half, np.float64)
        depth, L = np.asarray(lc.depth), len(lc.center)
        U = GC.lattice_offsets(self.k)
        K = len(U)
        car = (center[:, None, :] + half[:, None, None] * U[None]).reshape(-1, 3)
        own = np.repeat(np.arange(L), K)
        f, s = self.field(car)
        ell = GC.length_scale(car, own, center, half, depth)
        sig = (LC.inside_field(LC.squash_field(f, self.squash, self.sbar), self.inside) / ell if self.kind == "signed"
               else s / ell ** 2)
        dist = np.abs(f) if self.kind == "signed" else np.sqrt(2.0 * np.maximum(s, 0.0))     # site keep rule
        leaf_of = np.empty(len(self.P), np.int64)
        leaf_of[np.asarray(lc.perm, np.int64)] = np.repeat(np.arange(L), np.asarray(lc.count, np.int64))
        r = dict(center=center, half=half, depth=depth, src=np.asarray(lc.edge_src, np.int64), dst=lc.dst(), U=U, K=K,
                 car=car, f=f, dist=dist, sig=sig, mu=float(sig.mean()), sd=float(sig.std() + 1e-30), leaf_of=leaf_of, L=L)
        if self.carriers:
            # opt-in (21 Oct 2026): the encoder sees surface-following carriers (surface_carriers.build_carriers, a fixed
            # count K per leaf; mesh coarse samples when the field is a mesh, else the stored points); values normalised
            # by the LATTICE's mean / std, and the lattice points stay as extra decoder queries (lat) so the field away
            # from the surface keeps its supervision
            SC = load_module("surface_carriers", HERE / "surface_carriers.py")
            fld = self.field
            S_, SN_ = (fld.Sc, fld.fn[fld.Scf]) if hasattr(fld, "Sc") else (None, None)
            car2, cnt = SC.build_carriers(lc, self.carriers, self.sbar, self.P, self.N, S_, SN_, pad=True)
            K2 = int(cnt[0])
            if not (cnt == K2).all():
                raise RuntimeError("surface carriers: counts differ between leaves")
            own2 = np.repeat(np.arange(L), K2)
            f2, _ = self.field(car2)
            sig2 = (LC.inside_field(LC.squash_field(f2, self.squash, self.sbar), self.inside)
                    / GC.length_scale(car2, own2, center, half, depth))
            Upos = (car2.reshape(L, K2, 3) - center[:, None, :]) / half[:, None, None]
            r.update(U=Upos, K=K2, car=car2, f=f2, dist=np.abs(f2), sig=sig2, lat=dict(car=car, sig=sig, f=f, K=K))
        self._a[n_max] = r
        return r


def _side_route(self, n_max, p):
    """Opt-in side-aware patches (--side-patches, 20 Oct 2026; levelset_sidepatch.py): the n_max cubes, every
    two-sided cube split into its two skins, coded as two passes = the two sides of the surface. Route of pass p: its
    tokens (cube boxes), kNN graph, carriers with the ONE-SIDED field of each split patch (the trained field elsewhere),
    point -> token map (-1 for points of the other pass) and a kd-tree of the pass's points (the geometric target)."""
    key = (n_max, "side", p)
    if key in self._a:
        return self._a[key]
    from scipy.spatial import cKDTree
    SP = load_module("levelset_sidepatch", HERE / "levelset_sidepatch.py")
    if (n_max, "passes") not in self._a:
        lc = self.leaf_cache(n_max)
        two, axis, groups = SP.side_split(lc, self.N)
        self._a[(n_max, "passes")] = (lc, SP.assign_layers(lc, self.N, two, axis, groups)[0])
    lc, passes = self._a[(n_max, "passes")]
    ps = passes[p] if len(passes[p]["cube"]) else passes[1 - p]
    cb = ps["cube"]
    center = np.asarray(lc.center, np.float64)[cb]
    half = np.asarray(lc.half, np.float64)[cb]
    depth = np.asarray(lc.depth)[cb]
    T = len(cb)
    ptr, src = SP.knn_graph(center, half, int(getattr(lc, "knn", 12)))
    U = GC.lattice_offsets(self.k)
    K = len(U)
    car = (center[:, None, :] + half[:, None, None] * U[None]).reshape(-1, 3)
    own = np.repeat(np.arange(T), K)
    f = SP.side_field(self, car, np.repeat(ps["side"], K, 0))
    ell = GC.length_scale(car, own, center, half, depth)
    sig = f / ell
    leaf_of = np.full(len(self.P), -1, np.int64)
    for t, mem in enumerate(ps["members"]):
        leaf_of[mem] = t
    pts = np.flatnonzero(leaf_of >= 0)
    r = dict(center=center, half=half, depth=depth, src=src, dst=np.repeat(np.arange(T, dtype=np.int64), np.diff(ptr)),
             U=U, K=K, car=car, f=f, dist=np.abs(f), sig=sig, mu=float(sig.mean()), sd=float(sig.std() + 1e-30),
             leaf_of=leaf_of, L=T, side=ps["side"], pass_pts=pts, pass_tree=cKDTree(self.P[pts]))
    self._a[key] = r
    return r


SItem.side_route = _side_route


def as_window(item, n_max, rng, max_leaves=3000, n_car=12000, n_lat=2000, n_jit=4000, fd=0.25, keep_tau=0.75,
              jitter=1.0, meta=None, logh=None, logh_aug=0.0, band=0.0, pair=None, grad=None):
    """Route-As window -> (window dict, geometry-site dict). Side-aware items (item.side_patch): one of the two
    surface sides per window (SItem.side_route)."""
    side_pass = int(rng.integers(2)) if getattr(item, "side_patch", False) else None
    a = item.route(n_max, side_pass)
    K, U = a["K"], a["U"]
    win, in_win, sc = GD.pick_window(a["center"], a["src"], a["dst"], max_leaves, rng)
    Lw = len(win)
    edges = window_edges(dict(src=a["src"], dst=a["dst"], center=a["center"], half=a["half"]), win, in_win)
    cw, hw, dw = a["center"][win], a["half"][win], a["depth"][win]
    gcar = (win[:, None] * K + np.arange(K)[None]).ravel()
    vals = ((a["sig"][gcar] - a["mu"]) / a["sd"]).astype(np.float32)
    leaf_pos = (U[win].astype(np.float32) if U.ndim == 3 else       # opt-in per-leaf carriers (surface-following)
                np.ascontiguousarray(np.broadcast_to(U.astype(np.float32), (Lw, K, 3))))
    leaf_mask = np.ones((Lw, K), bool)
    idx = np.arange(Lw * K, dtype=np.int64).reshape(Lw, K)
    S = np.flatnonzero(sc)
    cq = GD._sub(rng, (S[:, None] * K + np.arange(K)[None]).ravel(), n_car)
    Yc, own_c, tc = a["car"][gcar[cq]], cq // K, vals[cq]
    fc = a["f"][gcar[cq]]
    if "lat" in a:                                   # opt-in surface carriers: the lattice points as extra queries
        K0 = a["lat"]["K"]
        lq = GD._sub(rng, (S[:, None] * K0 + np.arange(K0)[None]).ravel(), n_car // 2)
        gl = win[lq // K0] * K0 + lq % K0
        Yc = np.concatenate([Yc, a["lat"]["car"][gl]])
        own_c = np.concatenate([own_c, lq // K0])
        tc = np.concatenate([tc, ((a["lat"]["sig"][gl] - a["mu"]) / a["sd"]).astype(np.float32)])
        fc = np.concatenate([fc, a["lat"]["f"][gl]])
    near = np.flatnonzero(a["dist"][gcar] < keep_tau * hw[np.arange(Lw * K) // K])
    near = near[sc[near // K]]
    ls = GD._sub(rng, near, n_lat)
    gmap = np.full(a["L"], -1, np.int64)
    gmap[win] = np.arange(Lw)
    gl = np.where(a["leaf_of"] >= 0, gmap[np.maximum(a["leaf_of"], 0)], -1)
    pts = np.flatnonzero((gl >= 0) & sc[np.maximum(gl, 0)])
    js = GD._sub(rng, pts, n_jit)
    rad = jitter * item.sbar * rng.random((len(js), 1))
    Yj = item.P[js] + rad * rng.standard_normal((len(js), 3)) / np.sqrt(3.0)
    Y = np.concatenate([a["car"][gcar[ls]], Yj])
    own_s = np.concatenate([ls // K, gl[js]])
    G = len(Y)
    h = hw[own_s]
    Ys = (Y[:, None, :] + fd * h[:, None, None] * STENCIL[None]).reshape(-1, 3)
    if grad and side_pass is None:
        # opt-in gradient supervision (--grad-weight, 21 Oct 2026): at a subset of the geometry sites, 6 extra queries at
        # +-step spacings per axis; the trainer compares the decoded central-difference gradient there with the exact
        # field's (same stencil), which resolves the kinks (thin walls, creases) that the value loss lets the decoder round
        gs_ = GD._sub(rng, np.arange(G), int(grad[0]))
        dg = float(grad[1]) * item.sbar
        Yg = (Y[gs_][:, None, :] + dg * STENCIL[None, 1:]).reshape(-1, 3)
        own_g = np.repeat(own_s[gs_], 6)
    else:
        gs_, dg, Yg, own_g = np.zeros(0, np.int64), 0.0, np.zeros((0, 3)), np.zeros(0, np.int64)
    Q = np.concatenate([Yc, Ys, Yg])
    own_q = np.concatenate([own_c, np.repeat(own_s, 7), own_g])
    n7 = len(Yc) + 7 * G                              # Q = carriers | geometry stencils | gradient stencils
    geo = GD._geo_window(leaf_pos, leaf_mask, idx, hw, np.full(Lw, np.log(K)), edges, Q, own_q, cw, dw)
    ell = GD.ell_from_pairs(geo["p_pt"], geo["p_leaf"], geo["p_u"], geo["p_own"], hw, len(Q))
    signed = item.kind == "signed"
    if side_pass is None:
        f_st, s_st = item.field(Ys)
    else:
        SP = load_module("levelset_sidepatch", HERE / "levelset_sidepatch.py")
        f_st = SP.side_field(item, Ys, np.repeat(a["side"][win[own_s]], 7, 0))
        s_st = 0.5 * f_st ** 2
    sq = getattr(item, "squash", 0.0) if signed else 0.0
    g_st = LC.squash_field(f_st, sq, item.sbar) if sq else f_st
    if signed:
        g_st = LC.inside_field(g_st, getattr(item, "inside", 0.0))   # opt-in interior slope (Newton steps unchanged)
    t_st = ((g_st / ell[len(Yc):n7] if signed else s_st / ell[len(Yc):n7] ** 2) - a["mu"]) / a["sd"]
    if len(Yg):
        f_g, _ = item.field(Yg)
        g_g = LC.inside_field(LC.squash_field(f_g, sq, item.sbar) if sq else f_g, getattr(item, "inside", 0.0))
        t_g = (g_g / ell[n7:] - a["mu"]) / a["sd"]
    else:
        f_g, g_g, t_g = np.zeros(0), np.zeros(0), np.zeros(0)
    m = dict(meta or {})
    if side_pass is not None:
        m["side_pass"] = side_pass
    m.update(route="As" if signed else "Au", n_max=int(n_max), item=item.i, whole=bool(Lw == a["L"]), n_sites=int(G), n_lat=int(len(ls)),
             n_jit=int(len(js)), k=int(item.k))
    ext = item.ext * (float(np.exp(rng.uniform(-logh_aug, logh_aug))) if logh_aug else 1.0)
    w = finish(geo, idx, vals, 1.0, m, extent=ext)
    if logh and logh != "extent":
        w["leaf_logh"] = LC.leaf_logh(hw, ext, logh, ref=a["half"]).astype(np.float32)
    w["q_val"] = np.concatenate([tc, t_st, t_g]).astype(np.float32)
    f7 = (g_st if signed else s_st).reshape(G, 7)
    g = (f7[:, 1:4] - f7[:, 4:7]) / (2.0 * fd * h)[:, None]
    Xs = Y - (f7[:, 0] / np.maximum((g * g).sum(1), 0.25))[:, None] * g if signed else Y - g
    if side_pass is None:
        _, j = item.tree.query(Xs, workers=1)
    else:                                            # the geometric target: the nearest point of this side's skin
        _, jj = a["pass_tree"].query(Xs, workers=1)
        j = a["pass_pts"][jj]
    p, n = item.P[j], item.N[j]
    if sq:
        p = Xs
    gd = dict(gi=(len(Yc) + np.arange(G * 7)).reshape(G, 7), ell7=ell[len(Yc):n7].reshape(G, 7), h=h,
              fd=np.full(G, fd), mu=np.full(G, a["mu"]), sd=np.full(G, a["sd"]), c0=((Y - p) * n).sum(1) / h, n=n,
              dY=(Y - Xs) / h[:, None])
    if len(Yg):
        g6 = g_g.reshape(-1, 6)
        gd.update(gg_i=(n7 + np.arange(len(Yg))).reshape(-1, 6), gg_ell=ell[n7:].reshape(-1, 6),
                  gg_d=np.full(len(gs_), dg), gg_mu=np.full(len(gs_), a["mu"]), gg_sd=np.full(len(gs_), a["sd"]),
                  gg_ex=(g6[:, :3] - g6[:, 3:]) / (2.0 * dg))
    if band:
        fq = np.concatenate([fc, f_st, f_g])
        gd["qw"] = 1.0 + float(band) * (np.abs(fq) < item.sbar)
    if pair and hasattr(item.field, "d2"):
        # opt-in two-surface loss weight (--pair-weight alpha,sigma; 20 Oct 2026): 1 + alpha exp(-d2 / (sigma sbar)),
        # d2 = distance to the nearest surface facing away from the closest one (inside / around thin plates, slots,
        # sharp tips); the 7 stencil points of a site share the site's weight
        al, sg = pair[:2]
        cm = float(pair[2]) if len(pair) > 2 else 0.0   # opt-in third value: facing rule n . n_x < cos (default 0)
        d2 = item.field.d2(np.concatenate([Yc, Y]), cos_max=cm) if cm else item.field.d2(np.concatenate([Yc, Y]))
        wq = 1.0 + float(al) * np.exp(-d2 / (float(sg) * item.sbar))
        qw = np.concatenate([wq[:len(Yc)], np.repeat(wq[len(Yc):], 7), np.repeat(wq[len(Yc):][gs_], 6)])
        gd["qw"] = gd["qw"] * qw if "qw" in gd else qw
    return w, gd


class AsStream(IterableDataset):
    """Endless route-As micro-batches over the weighted datasets' items of `split` (one item per visit, n_max drawn per
    visit; whole-item windows twice per visit, large items `per_visit` windows)."""

    def __init__(self, datasets, root, normals_root, split="train", seed=0, nmax=(16, 32, 64), k=3, per_visit=8,
                 kw=None, kind="signed", nearest_side=False, field_k=8, thin=None, sym_p=0.0, rot_p=0.0,
                 rot_datasets=(), squash=0.0, side_patch=False, mesh_root=None, mesh_signed=True, carriers=None,
                 inside=0.0, corner=0.0, dense=None, mesh_datasets=None, grid_mesh_datasets=()):
        super().__init__()
        self.mesh_datasets = None if mesh_datasets is None else set(mesh_datasets)     # opt-in (joint training)
        self.grid_mesh_datasets = set(grid_mesh_datasets or ())
        self.carriers, self.inside, self.corner = carriers, float(inside or 0.0), float(corner or 0.0)
        self.dense = (dense[0], tuple(int(x) for x in dense[1]), float(dense[2])) if dense else None   # opt-in
        self.side_patch = bool(side_patch)
        self.mesh_root = Path(mesh_root) if mesh_root else None
        self.mesh_signed = bool(mesh_signed)
        self.root, self.normals_root, self.split, self.seed = root, normals_root, split, int(seed)
        self.names = [n for n, _ in datasets]
        w = np.array([float(x) for _, x in datasets])
        self.p = w / w.sum()
        self.nmax, self.k, self.per_visit, self.kw = tuple(nmax), int(k), int(per_visit), dict(kw or {})
        self.kind, self.nearest_side, self.field_k = kind, bool(nearest_side), int(field_k)
        self.thin, self.sym_p = (dict(thin) if thin else None), float(sym_p)
        self.rot_p, self.rot_datasets = float(rot_p), set(rot_datasets)
        self.squash = float(squash or 0.0)
        self._ds = None

    def _open(self):
        if self._ds is None:
            reg = load_registry()
            self._ds = {n: JointDataset(n, root=self.root) for n in self.names}
            self._bd = {n: GD.base_div_of(n, reg) for n in self.names}
            self._normals = LC.NormalsCache(self.normals_root)

    def visit(self, rng):
        self._open()
        name = self.names[int(rng.choice(len(self.names), p=self.p))]
        ds = self._ds[name]
        i = int(rng.integers(ds.n_items(self.split)))
        t0 = time.perf_counter()
        use_mesh = self.mesh_root is not None and (self.mesh_datasets is None or name in self.mesh_datasets)
        grid = name in self.grid_mesh_datasets
        dense = (self.dense is not None and use_mesh and rng.random() < self.dense[2])
        it = SItem(ds, self.split, i, self._bd[name], self._normals, self.k, self.kind, self.nearest_side,
                   self.field_k, thin=None if (dense or grid) else self.thin, rng=rng, sym_p=self.sym_p,
                   rot_p=self.rot_p if name in self.rot_datasets else 0.0, squash=self.squash,
                   carriers=self.carriers, inside=self.inside)
        it.side_patch = self.side_patch
        if grid:                                       # opt-in: the structured grid's own surface
            it.attach_grid_mesh(self.mesh_signed)
        elif use_mesh:                                 # opt-in --mesh-target: the source mesh's distance field
            mp = self.mesh_root / name / f"{int(ds.item(self.split, i)['member'])}.npz"
            if not mp.exists():
                return
            if dense:                                  # opt-in --dense-mode: leaves from the mesh's own point set
                it.densify_mesh(mp, int(rng.choice(self.dense[1])), self.dense[0], int(rng.integers(2 ** 31)),
                                self.mesh_signed)
            else:
                it.attach_mesh(mp, self.mesh_signed)
        if self.corner and self.kind == "signed":     # opt-in --corner-slope: steeper field at sharp features
            it.field = load_module("mesh_field", HERE / "mesh_field.py").SharpField(it.field, self.corner)
        meta = dict(ds=name, field="geometry", thinned=it.thinned, sym=it.sym is not None, rotated=it.rotated)
        if it.densified:
            meta["densified"] = True
        nm = int(rng.choice(self.nmax))
        whole = it.route(nm, 0 if self.side_patch else None)["L"] <= self.kw.get("max_leaves", 3000)
        for _ in range(2 if whole else self.per_visit):
            w, g = as_window(it, nm, rng, meta=dict(meta, load_s=time.perf_counter() - t0), **self.kw)
            yield GD.micro_batch([w], g, "As" if self.kind == "signed" else "Au")

    def __iter__(self):
        wi = get_worker_info()
        rng = np.random.default_rng([self.seed, 3, wi.id if wi else 0])
        while True:
            yield from self.visit(rng)
