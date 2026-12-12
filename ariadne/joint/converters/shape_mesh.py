"""Triangle meshes of the public shape datasets (ABC, Thingi10K, GSO; 19 Oct 2026) -> checked, outward-oriented,
scale-normalised surfaces -> surface point samples with EXACT face normals at a controlled density. numpy + scipy only.

Pipeline per shape (check_mesh, then sample_*):
  load      OBJ text (ABC trimesh_*.obj, GSO meshes/model.obj; polygons fan-triangulated, negative indices allowed) or
            the Thingi10K npz variant (vertices / facets)
  clean     faces with a repeated or out-of-range index, zero-area faces (area <= 1e-14 extent^2) and duplicate faces
            (same vertex set) are removed, unreferenced vertices dropped. Vertices are welded by position (1e-7
            extent) only when that strictly lowers the number of boundary + non-manifold edges (triangle soups);
            ABC's index topology is used as is (its patches share vertices; welding by position glues touching bodies
            into non-manifold edges)
  topology  edge -> face incidence; components = faces connected through manifold edges (exactly 2 faces);
            orientability via the doubled face graph (one node per face side; an orientable component never connects
            a face with its own flip); every component is made consistent, keeping the majority of its authored
            orientation
  outward   per closed component the sign of its enclosed volume, with the nesting parity of components inside
            other closed components (a void shell faces inwards); nesting from the generalised winding number of
            16 surface points of a component w.r.t. each bbox-overlapping closed component. Mixed or on-surface
            winding numbers = intersecting / touching bodies -> dropped (their union's surface is not the sampled
            one: internal or coincident opposite skins would be fake thin parts)
  normalise centre the bbox at 0, longest bbox side 1

Keep rules (reason strings of check_mesh):
  kept: closed (watertight) and orientable, or open but orientable with boundary edges <= OPEN_MAX_FRAC of the edges
  (small holes; its outward sign from the volume of the nearly closed surface). A mesh with at most NM_REPAIR_MAX
  (or NM_REPAIR_FRAC of its) non-manifold edges is repaired first by deleting the faces on them
  (repaired_nonmanifold_faces); the holes this leaves must pass the small-hole rule
  dropped: load_error, too_few_faces, flat, non_manifold_edges, non_orientable, open_surface, too_many_components,
  intersecting_components, open_volume_undetermined, (Thingi10K) self_intersecting_metadata, (plan stage) duplicate

Sampling (sample_shape): area-weighted random candidates (about 4 per output point) thinned by a maximal Poisson-disk
set (Luby rounds, random priorities = random sequential adsorption): blue-noise points, nearest-neighbour spacing
in [r, ~2r] among points facing less than 120 deg apart (opposite skins of a thin part do not exclude each other,
so each keeps the full density however thin the part). Modes:
  iso     one radius r calibrated so that the item has ~N points (two passes)
  aniso   the same in a space compressed by 1 / AR along a unit direction t (a principal axis of the surface): the
          spacing along t is AR x the spacing across (CFD-like stretched cells, e.g. spanwise)
  adapt   radius r0 s(x), s = max(1 / R, min(1, (1 / R + g d_sharp / r0), theta / (kappa r0))): graded refinement
          towards sharp edges (dihedral > sharp_deg, 40 by default; off for scans, whose facet creases are noise) and
          where the surface bends (kappa from the normals of a random pre-sample at 1.5x the base spacing, the
          levelset_curvature definition); base spacing = the iso radius of the level, coarsened until the item has
          at most adapt_budget x the level's points (sparser far from features)
Every point carries the outward unit normal of the face it lies on (discontinuous across sharp edges: exact).
"""
from __future__ import annotations

import io
import re
import zipfile

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

OPEN_MAX_FRAC = 1e-3          # open meshes: at most this fraction of boundary edges (small holes)
MAX_COMPONENTS = 256
MIN_FACES = 4
FLAT_RATIO = 1e-4             # smallest / longest bbox side below this: zero-thickness sheet
SHARP_DEG = 30.0
NM_REPAIR_MAX = 8             # at most this many non-manifold edges (or NM_REPAIR_FRAC of the edges) are repaired
NM_REPAIR_FRAC = 1e-4
N_TEST = 16                   # winding-number test points per component


# ── loading ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def parse_obj(data):
    """OBJ bytes -> (V (n, 3) float64, F (m, 3) int64). Only 'v' and 'f' records; polygons are fan-triangulated;
    texture / normal indices ignored; 1-based or negative (relative) indices. Fast path (numpy) for files whose 'v'
    records have exactly 3 numbers and whose faces are all positive-index triangles; otherwise line by line."""
    if isinstance(data, str):
        data = data.encode()
    lines = data.split(b"\n")
    vl = [ln[2:] for ln in lines if ln[:2] == b"v "]
    fl = [ln[2:] for ln in lines if ln[:2] == b"f "]
    if vl and fl:
        Vf = np.array(b" ".join(vl).split(), dtype=np.float64)
        ft = re.sub(rb"/\S*", b"", b" ".join(fl)).split()
        if Vf.size == 3 * len(vl) and len(ft) == 3 * len(fl):
            Ff = np.array(ft, dtype=np.int64)
            if (Ff > 0).all():
                return Vf.reshape(-1, 3), Ff.reshape(-1, 3) - 1
    return _parse_obj_slow(lines)


def _parse_obj_slow(lines):
    V, F = [], []
    nv = 0
    for line in lines:
        if line[:2] == b"v ":
            t = line.split()
            V.append((float(t[1]), float(t[2]), float(t[3])))
            nv += 1
        elif line[:2] == b"f ":
            idx = []
            for tok in line.split()[1:]:
                k = int(tok.split(b"/")[0])
                idx.append(k - 1 if k > 0 else nv + k)
            for a in range(1, len(idx) - 1):
                F.append((idx[0], idx[a], idx[a + 1]))
    return np.asarray(V, np.float64).reshape(-1, 3), np.asarray(F, np.int64).reshape(-1, 3)


def load_npz(data):
    z = np.load(io.BytesIO(data) if isinstance(data, (bytes, bytearray)) else data)
    return np.asarray(z["vertices"], np.float64).reshape(-1, 3), np.asarray(z["facets"], np.int64).reshape(-1, 3)


def load_gso_zip(path):
    with zipfile.ZipFile(path) as z:
        return parse_obj(z.read("meshes/model.obj"))


# ── cleaning / topology ──────────────────────────────────────────────────────────────────────────────────────────────
def unique_rows(A):
    """Rows of an int array -> (index of the first occurrence of every distinct row in lexicographic order, inverse,
    counts); np.unique(axis=0) without its slow void-type sort."""
    A = np.asarray(A)
    order = np.lexsort(A.T[::-1])
    S = A[order]
    new = np.ones(len(A), bool)
    new[1:] = (S[1:] != S[:-1]).any(1)
    grp = np.cumsum(new) - 1
    inv = np.empty(len(A), np.int64)
    inv[order] = grp
    first = order[new]
    return first, inv, np.bincount(grp)


def face_geom(V, F):
    c = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    a2 = np.linalg.norm(c, axis=1)
    return c / np.maximum(a2, 1e-300)[:, None], 0.5 * a2


def clean(V, F):
    """-> V, F, counts of removed faces / vertices."""
    n0 = len(F)
    ok = (F >= 0).all(1) & (F < len(V)).all(1)
    F = F[ok]
    ok = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])
    F = F[ok]
    ext = float(np.ptp(V, 0).max()) if len(V) else 0.0
    _, area = face_geom(V, F)
    F = F[area > 1e-14 * ext * ext]
    first, _, _ = unique_rows(np.sort(F, 1))
    n_dup = len(F) - len(first)
    F = F[np.sort(first)]
    used = np.zeros(len(V), bool)
    used[F.ravel()] = True
    remap = np.cumsum(used) - 1
    return V[used], remap[F], dict(faces_removed=int(n0 - len(F)), duplicate_faces=int(n_dup),
                                   vertices_unused=int((~used).sum()))


def weld(V, F, tol=1e-7):
    ext = float(np.ptp(V, 0).max())
    q = np.round((V - V.min(0)) / (tol * ext)).astype(np.int64)
    first, inv, _ = unique_rows(q)
    return V[first], inv[F]


def edges(F):
    """half-edges (3m, 2) (face = row // 3) -> unique undirected edges, inverse (3m,), faces per edge."""
    he = np.stack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1).reshape(-1, 2)
    lo, hi = he.min(1), he.max(1)
    key = lo * (int(F.max()) + 1) + hi
    uk, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    n = int(F.max()) + 1
    return he, np.stack([uk // n, uk % n], 1), inv.ravel(), cnt


def topology(F):
    he, und, inv, cnt = edges(F)
    return dict(n_edges=int(len(und)), boundary=int((cnt == 1).sum()), nonmanifold=int((cnt > 2).sum()))


def orient(F):
    """Consistent orientation over manifold edges. -> (F oriented, comp (m,) labels, n_comp, orientable (n_comp,) bool,
    closed (n_comp,) bool, edge data)."""
    m = len(F)
    he, und, inv, cnt = edges(F)
    face_of = np.arange(3 * m) // 3
    man = cnt[inv] == 2
    order = np.argsort(inv[man], kind="stable")
    hm = np.flatnonzero(man)[order].reshape(-1, 2)                    # the 2 half-edges of every manifold edge
    a, b = face_of[hm[:, 0]], face_of[hm[:, 1]]
    same_dir = (he[hm[:, 0], 0] == he[hm[:, 1], 0])                   # same direction = inconsistent pair
    adj = coo_matrix((np.ones(len(a)), (a, b)), shape=(m, m))
    n_comp, comp = connected_components(adj, directed=False)
    ra = np.concatenate([np.where(same_dir, a, a), np.where(same_dir, a + m, a + m)])
    rb = np.concatenate([np.where(same_dir, b + m, b), np.where(same_dir, b, b + m)])
    n2, c2 = connected_components(coo_matrix((np.ones(len(ra)), (ra, rb)), shape=(2 * m, 2 * m)), directed=False)
    bad = c2[:m] == c2[m:]
    orientable = np.bincount(comp, bad, minlength=n_comp) == 0
    ref = np.full(n_comp, -1, np.int64)
    ref[comp[::-1]] = np.arange(m)[::-1]                              # first face of every component
    keep = c2[:m] == c2[ref[comp]]
    nk = np.bincount(comp, keep, minlength=n_comp)
    nt = np.bincount(comp, minlength=n_comp)
    keep = np.where((nk >= nt - nk)[comp], keep, ~keep)               # keep the authored majority
    Fo = np.where(keep[:, None], F, F[:, ::-1])
    bnd_face = face_of[cnt[inv] != 2]
    closed = np.bincount(comp[bnd_face], minlength=n_comp) == 0
    return Fo, comp, int(n_comp), orientable, closed, dict(cnt=cnt, inv=inv, hm=hm, a=a, b=b)


def winding_number(Q, V, F, chunk=1_000_000):
    """Generalised winding number of points Q w.r.t. triangles F (van Oosterom-Strackee solid angles)."""
    Q = np.asarray(Q, np.float64)
    out = np.zeros(len(Q))
    step = max(1, chunk // max(len(Q), 1))
    for s in range(0, len(F), step):
        T = V[F[s:s + step]]
        A = T[None, :, 0] - Q[:, None]
        B = T[None, :, 1] - Q[:, None]
        C = T[None, :, 2] - Q[:, None]
        la, lb, lc = (np.linalg.norm(X, axis=-1) for X in (A, B, C))
        det = np.einsum("qfi,qfi->qf", A, np.cross(B, C))
        den = la * lb * lc + np.einsum("qfi,qfi->qf", A, B) * lc + np.einsum("qfi,qfi->qf", B, C) * la \
            + np.einsum("qfi,qfi->qf", C, A) * lb
        out += 2.0 * np.arctan2(det, den).sum(1)
    return out / (4.0 * np.pi)


def random_surface_points(V, F, n, rng, weights=None):
    _, area = face_geom(V, F)
    w = area if weights is None else weights
    f = rng.choice(len(F), size=n, p=w / w.sum())
    r1, r2 = np.sqrt(rng.random(n)), rng.random(n)
    T = V[F[f]]
    X = (1 - r1)[:, None] * T[:, 0] + (r1 * (1 - r2))[:, None] * T[:, 1] + (r1 * r2)[:, None] * T[:, 2]
    return X, f


def check_mesh(V, F, rng=None, extra_drop=None):
    """-> (record dict with 'status' = 'kept' or a drop reason and the mesh statistics, (V, F) normalised and
    outward-oriented or None)."""
    rng = rng if rng is not None else np.random.default_rng(0)
    rec = dict(n_vertices_raw=int(len(V)), n_faces_raw=int(len(F)))
    if extra_drop:
        rec["status"] = extra_drop
        return rec, None
    if len(F) < MIN_FACES or len(V) < 4 or not np.isfinite(V).all():
        rec["status"] = "too_few_faces" if np.isfinite(V).all() else "load_error"
        return rec, None
    V, F, cl = clean(V, F)
    rec.update(cl)
    if len(F) < MIN_FACES:
        rec["status"] = "too_few_faces"
        return rec, None
    t0 = topology(F)
    rec["welded"] = False
    if t0["boundary"] + t0["nonmanifold"] > 0:
        Vw, Fw = weld(V, F)
        Vw, Fw, _ = clean(Vw, Fw)
        if len(Fw) >= MIN_FACES:
            t1 = topology(Fw)
            if t1["boundary"] + t1["nonmanifold"] < t0["boundary"] + t0["nonmanifold"]:
                V, F, t0, rec["welded"] = Vw, Fw, t1, True
    rec.update(n_vertices=int(len(V)), n_faces=int(len(F)), **{f"edges_{k}": v for k, v in t0.items()})
    lo, hi = V.min(0), V.max(0)
    ext = float((hi - lo).max())
    side = np.sort(hi - lo)
    rec["bbox_sorted"] = (side / ext).round(6).tolist()
    if side[0] < FLAT_RATIO * ext:
        rec["status"] = "flat"
        return rec, None
    if 0 < t0["nonmanifold"] <= max(NM_REPAIR_MAX, NM_REPAIR_FRAC * t0["n_edges"]):
        # a few non-manifold edges (scan / export flaws): delete the faces on them; the holes left behind must
        # pass the small-hole rule below
        he, und, inv, cnt = edges(F)
        bad = np.zeros(len(F), bool)
        bad[(np.arange(len(he)) // 3)[cnt[inv] > 2]] = True
        V, F, _ = clean(V, F[~bad])
        t0 = topology(F)
        rec.update(repaired_nonmanifold_faces=int(bad.sum()), n_vertices=int(len(V)), n_faces=int(len(F)),
                   **{f"edges_{k}": v for k, v in t0.items()})
    if t0["nonmanifold"] > 0:
        rec["status"] = "non_manifold_edges"
        return rec, None
    if t0["boundary"] > OPEN_MAX_FRAC * t0["n_edges"]:
        rec["status"] = "open_surface"
        return rec, None
    Fo, comp, nc, orientable, closed, _ = orient(F)
    rec.update(n_components=nc, n_closed_components=int(closed.sum()))
    if not orientable.all():
        rec["status"] = "non_orientable"
        return rec, None
    if nc > MAX_COMPONENTS:
        rec["status"] = "too_many_components"
        return rec, None
    V = (V - 0.5 * (lo + hi)) / ext                                    # normalise
    nrm, area = face_geom(V, Fo)
    rec["area"] = float(area.sum())
    vol_f = np.einsum("ij,ij->i", V[Fo[:, 0]], np.cross(V[Fo[:, 1]], V[Fo[:, 2]])) / 6.0
    vol = np.bincount(comp, vol_f, minlength=nc)
    # component bboxes, nesting
    cl_ = np.full((nc, 3), np.inf)
    ch_ = np.full((nc, 3), -np.inf)
    for d in range(3):
        x = V[Fo[:, d]]
        np.minimum.at(cl_, comp, x)
        np.maximum.at(ch_, comp, x)
    depth = np.zeros(nc, np.int64)
    if nc > 1:
        tol = 1e-6
        faces_of = [np.flatnonzero(comp == c) for c in range(nc)]
        tests = {}
        for j in range(nc):
            for k in range(nc):
                if j == k or not closed[k]:
                    continue
                if (cl_[j] > ch_[k] + tol).any() or (ch_[j] < cl_[k] - tol).any():
                    continue                                           # bboxes disjoint
                if j not in tests:
                    tests[j] = random_surface_points(V, Fo[faces_of[j]], N_TEST, rng)[0]
                w = np.abs(winding_number(tests[j], V, Fo[faces_of[k]]))
                inside, outside = w > 0.75, w < 0.25
                if not (inside.all() or outside.all()):
                    rec["status"] = "intersecting_components"
                    return rec, None
                depth[j] += int(inside.all())
        rec["max_nesting"] = int(depth.max())
    want = np.where(depth % 2 == 0, 1.0, -1.0)
    if not closed.all():
        # nearly closed (small holes): the sign of the volume is still meaningful if it is not tiny
        bbox_vol = float(np.prod(np.maximum(ch_ - cl_, 1e-12), 1).max())
        if np.abs(vol[~closed]).min() < 1e-3 * bbox_vol:
            rec["status"] = "open_volume_undetermined"
            return rec, None
    flip = np.sign(vol) != want
    Fo = np.where(flip[comp][:, None], Fo[:, ::-1], Fo)
    rec["volume"] = float(np.abs(vol).sum())
    rec["flipped_components"] = int(flip.sum())
    rec["closed"] = bool(closed.all())
    rec["status"] = "kept"
    return rec, (V, Fo)


# ── surface features ─────────────────────────────────────────────────────────────────────────────────────────────────
def sharp_edges(V, F, deg=SHARP_DEG):
    """Manifold edges whose two face normals differ by more than `deg` -> (E, 2) vertex pairs (plus their angle)."""
    he, und, inv, cnt = edges(F)
    face_of = np.arange(len(he)) // 3
    man = cnt[inv] == 2
    order = np.argsort(inv[man], kind="stable")
    hm = np.flatnonzero(man)[order].reshape(-1, 2)
    nrm, _ = face_geom(V, F)
    cosang = np.einsum("ij,ij->i", nrm[face_of[hm[:, 0]]], nrm[face_of[hm[:, 1]]])
    ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
    sel = ang > deg
    return he[hm[sel, 0]], ang[sel]


def edge_points(V, E, spacing):
    """Points along segments E (E, 2) at most `spacing` apart."""
    if len(E) == 0:
        return np.zeros((0, 3))
    a, b = V[E[:, 0]], V[E[:, 1]]
    n = np.maximum(1, np.ceil(np.linalg.norm(b - a, axis=1) / spacing).astype(np.int64))
    seg = np.repeat(np.arange(len(E)), n + 1)
    t = np.concatenate([np.linspace(0, 1, k + 1) for k in n])
    return a[seg] + t[:, None] * (b - a)[seg]


def knn_curvature(P, N, k=16, q=75, cos_max=-0.5, tree=None):
    """scripts/joint/levelset_curvature.curvature (kappa only): q-th percentile over the k nearest points facing less
    than 120 deg away of |n_j - n_i| / |p_j - p_i|."""
    tree = tree or cKDTree(P)
    d, nb = tree.query(P, k + 1, workers=1)
    d, nb = d[:, 1:], nb[:, 1:]
    dot = (N[nb] * N[:, None, :]).sum(-1)
    r = np.linalg.norm(N[nb] - N[:, None, :], axis=-1) / np.maximum(d, 1e-12)
    r = np.sort(np.where(dot > cos_max, r, np.inf), axis=1)            # invalid neighbours last
    c = np.isfinite(r).sum(1)
    pos = q / 100.0 * np.maximum(c - 1, 0)                             # np.percentile's linear rule over the valid ones
    i0 = np.floor(pos).astype(np.int64)
    i1 = np.minimum(i0 + 1, np.maximum(c - 1, 0))
    rows = np.arange(len(r))
    lo, hi = r[rows, i0], r[rows, i1]
    out = lo + (pos - i0) * (np.where(np.isfinite(hi), hi, lo) - lo)
    return np.where(c > 0, out, 0.0)


def principal_axes(V, F):
    _, area = face_geom(V, F)
    c = V[F].mean(1)
    mu = (area[:, None] * c).sum(0) / area.sum()
    X = c - mu
    cov = (area[:, None, None] * X[:, :, None] * X[:, None, :]).sum(0) / area.sum()
    w, U = np.linalg.eigh(cov)
    return U[:, ::-1].T                                               # rows: longest axis first


# ── Poisson-disk thinning ────────────────────────────────────────────────────────────────────────────────────────────
def poisson_select(X, r, rng, normals=None, k_var=28, cos_opp=-0.5):
    """Maximal Poisson-disk subset of candidates X: no two kept points closer than (r_i + r_j) / 2 (r scalar or per
    point); random priorities, Luby rounds (= random sequential adsorption). -> kept indices.
    normals (opt.): only points facing less than 120 deg apart (n_i . n_j > cos_opp) conflict, so the two skins of a
    part thinner than the spacing are sampled independently, each at the full density (as a CFD surface mesh has
    one cell layer per skin); otherwise a thin part would lose points on one side."""
    n = len(X)
    tree = cKDTree(X)
    if np.ndim(r) == 0:
        pairs = tree.query_pairs(float(r), output_type="ndarray").reshape(-1, 2)
    else:
        # per-point radii: conflicts among the k nearest candidates (candidates are drawn with density ~ 1 / r^2, so
        # about 8 lie within r of a point, twice that inside a thin part; k = 28 covers ~1.5 r there, enough for the
        # smooth grading of sample_shape). Directed pairs, possibly both directions: harmless for the rounds below.
        r = np.asarray(r, np.float64)
        d, nb = tree.query(X, min(k_var + 1, n), workers=1)
        d, nb = d[:, 1:], nb[:, 1:]
        m = d < 0.5 * (r[:, None] + r[nb])
        pairs = np.stack([np.nonzero(m)[0], nb[m]], 1)
    if normals is not None and len(pairs):
        pairs = pairs[np.einsum("ij,ij->i", normals[pairs[:, 0]], normals[pairs[:, 1]]) > cos_opp]
    key = rng.random(n)
    alive = np.ones(n, bool)
    sel = np.zeros(n, bool)
    pi, pj = pairs[:, 0], pairs[:, 1]
    while alive.any():
        m = alive[pi] & alive[pj]
        pi, pj = pi[m], pj[m]
        mn = np.full(n, np.inf)
        np.minimum.at(mn, pi, key[pj])
        np.minimum.at(mn, pj, key[pi])
        s = alive & (key < mn)
        sel |= s
        alive[s] = False
        alive[pj[s[pi]]] = False
        alive[pi[s[pj]]] = False
    return np.flatnonzero(sel)


RHO = 0.62                                    # kept points per r^2 of area at ~4 candidates per output point


def _iso(Xmap, n_target, area_map, rng, normals=None):
    """Poisson-disk radius calibrated (two passes) so that about n_target candidates are kept -> (kept, radius)."""
    r = np.sqrt(RHO * area_map / n_target)
    keep = poisson_select(Xmap, r, rng, normals)
    r *= np.sqrt(len(keep) / n_target)
    keep = poisson_select(Xmap, r, rng, normals)
    if len(keep) > n_target:
        keep = rng.choice(keep, n_target, replace=False)
    return np.sort(keep), r


def sample_shape(V, F, n_target, mode="iso", rng=None, ar=1.0, axis=0, R=4.0, g=0.3, theta=0.25, n_cap=131072,
                 cand=4, adapt_budget=1.5, sharp_deg=40.0, cand_adapt=3):
    """-> dict(points (N, 3) float64, normals (N, 3) float64 (outward unit face normals), face (N,), info).
    n_target = the level's point count (iso / aniso); adapt starts from the iso radius of n_target as its base spacing
    and coarsens it until the item has at most adapt_budget x n_target points (sparser far from features)."""
    rng = rng if rng is not None else np.random.default_rng(0)
    nrm, area = face_geom(V, F)
    A = float(area.sum())
    info = dict(mode=mode, n_target=int(n_target), area=A)
    if mode in ("iso", "aniso"):
        if mode == "aniso":
            t = principal_axes(V, F)[int(axis)]
            M = np.eye(3) + (1.0 / ar - 1.0) * np.outer(t, t)
            Vm = V @ M.T
            info.update(ar=float(ar), axis=int(axis), direction=t.round(6).tolist())
        else:
            Vm = V
        _, am = face_geom(Vm, F)
        Xm, f = random_surface_points(Vm, F, cand * n_target, rng, weights=am)
        keep, r = _iso(Xm, n_target, float(am.sum()), rng, nrm[f])
        f = f[keep]
        Xm = Xm[keep]
        X = Xm if mode == "iso" else Xm @ np.linalg.inv(M).T
        info["r"] = float(r)
    elif mode == "adapt":
        r0 = np.sqrt(RHO * A / n_target)                              # base spacing = the iso radius of the level
        P0, f0 = random_surface_points(V, F, max(2048, int(A / (1.5 * r0) ** 2)), rng)
        kap = knn_curvature(P0, nrm[f0])
        t0 = cKDTree(P0)
        E = sharp_edges(V, F, sharp_deg)[0] if sharp_deg else np.zeros((0, 2), np.int64)
        S = edge_points(V, E, r0 / (2.0 * R))
        ts = cKDTree(S) if len(S) else None

        def spacing(Y):
            s = np.ones(len(Y))
            if ts is not None:
                s = np.minimum(s, 1.0 / R + g * ts.query(Y, workers=1)[0] / r0)
            s = np.minimum(s, theta / np.maximum(kap[t0.query(Y, workers=1)[1]] * r0, 1e-12))
            return np.maximum(s, 1.0 / R)

        cf = V[F].mean(1)
        sf = spacing(cf)
        n_est = RHO * float((area / sf ** 2).sum()) / (r0 * r0)
        scale = 1.0
        n_max = min(n_cap, adapt_budget * n_target)
        for _ in range(3):                                            # too many points: coarser base spacing
            if n_est <= 1.02 * n_max:
                break
            f_ = float(np.sqrt(n_est / n_max))
            scale *= f_
            r0 *= f_
            sf = spacing(cf)
            n_est = RHO * float((area / sf ** 2).sum()) / (r0 * r0)
        X, f = random_surface_points(V, F, int(cand_adapt * min(n_est, n_cap)) + 1, rng, weights=area / sf ** 2)
        keep = poisson_select(X, r0 * spacing(X), rng, nrm[f])
        X, f = X[keep], f[keep]
        info.update(r=float(r0), R=float(R), g=float(g), theta=float(theta), n_sharp_edges=int(len(E)), sharp_deg=sharp_deg,
                    base_scaled=scale)
    else:
        raise ValueError(f"unknown mode {mode!r}")
    if len(X) > n_cap:
        k = np.sort(rng.choice(len(X), n_cap, replace=False))
        X, f = X[k], f[k]
    info["n"] = int(len(X))
    return dict(points=X, normals=nrm[f], face=f, info=info)
