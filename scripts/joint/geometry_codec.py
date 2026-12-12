#!/usr/bin/env python
"""Zero-shot geometry compression with Ariadne (exploratory, 15 Oct 2026).

Ariadne codes scalar fields at known points. To code the geometry itself, the decoder must never need the exact point
positions as its queries. Two routes, both with the unchanged checkpoint:

  A  implicit field on a per-leaf lattice. Side information: the octree leaves of the true points (the dataset's own
     n_max leaves). Every leaf carries a k^3 lattice of sites known from the leaf box alone; the coded field is the
     squared distance s(y) = d(y)^2 / 2 to the surface (smooth across the surface, unlike |d|). The decoder evaluates s
     on a lattice, keeps the sites near the surface and moves each to y - grad s(y) (central differences of the decoded
     field): the closest surface point for the exact s. Iterated `--a-iters` times.
  B  coarse positions + offsets. Side information: the points quantised to a grid of spacing extent / 2^b (unique cell
     centres = the coarse sites, which are the queries and get Ariadne's usual leaves). The three coded fields are the
     closest-point offsets v(c) = p*(c) - c from each site to the surface; the decoder moves every site to c + v(c).
     Variant B-lit codes the literal residual instead: the mean of x - c over the true points in the cell.
  Bn (opt-in, --bn-bits) route B with ONE coded field: the offset t = n_c . v(c) along a normal n_c that the decoder
     computes from the coarse sites themselves (site_normals: PCA + spanning-tree orientation); decoded site c + t n_c.
     One token per leaf instead of three.

Surface model for the fields: tangent planes of the k nearest true points (PCA normals), inverse-distance weighted;
s and v are sign-invariant in the normals, and v = -grad s for fixed weights, so with exact fields A and B land on the
same surface. "exact" rows apply each route to the exact field (no tokenizer): the route's own error floor.

Metrics, in units of the median nearest-neighbour spacing of the true points (sbar) and of the longest bounding-box
side: accuracy = decoded -> truth point-to-plane distance (D2) and point-to-point (D1); completeness = truth -> decoded
D1; Hausdorff-type 99th percentiles. Bits per TRUE point: side information (octree occupancy, 8 bits per internal node
+ 1 split flag per node, no entropy coding: an upper bound) + tokens (23 bits each, one per leaf per field). Baseline
Q(b): the points quantised to cell centres at b bits per coordinate, coded with the same octree.

  python scripts/joint/geometry_codec.py --dataset nasa_crm --item 22 --out $SCRATCH/ariadne/geometry_codec
Output: <out>/<dataset>_<item>.json (all metrics) + <out>/<dataset>_<item>_<route>.npz (decoded points + errors).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from ariadne.dataloader.pointcloud_patches import canonical                         # noqa: E402
from ariadne.dataloader.region_patches import pou_pairs                             # noqa: E402
from ariadne.joint.format import JointDataset, default_root                         # noqa: E402
from ariadne.joint.model import build_from_checkpoint                               # noqa: E402
from ariadne.joint.patch_cache import build_patch_cache                             # noqa: E402
from ariadne.joint.registry import load_registry                                    # noqa: E402
from ariadne.joint.windows import KNN, OVERLAP, finish, window_edges                # noqa: E402
from ariadne.model.patch_context_decoder import pou_weight                         # noqa: E402

CKPT = "/path/to/work/ariadne/AE/Ariadne_v2q_F_vq8192/ckpt_final.pt"
BITS_PER_TOKEN = 23.0


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ── surface model ────────────────────────────────────────────────────────────────────────────────────────────────────
class Surface:
    """Tangent planes of the true points: PCA normals over k_n neighbours; fields from the k nearest planes.
    metric_normals (optional, (N, 3)): normals for the accuracy metric's planes only (errors()); the fields keep the
    PCA normals, so the coded fields and every decoded point are unchanged."""

    def __init__(self, P, k_normal=16, k_field=8, metric_normals=None):
        self.P = np.asarray(P, np.float64)
        self.tree = cKDTree(self.P)
        _, nb = self.tree.query(self.P, k_normal, workers=-1)
        Q = self.P[nb] - self.P[nb].mean(1, keepdims=True)
        _, V = np.linalg.eigh(np.einsum("nki,nkj->nij", Q, Q))
        self.N = V[:, :, 0]                                    # smallest-eigenvalue direction (sign arbitrary)
        d1, _ = self.tree.query(self.P, 2, workers=-1)
        self.sbar = float(np.median(d1[:, 1]))                 # median nearest-neighbour spacing
        self.k_field = int(k_field)
        self.N_metric = self.N if metric_normals is None else np.asarray(metric_normals, np.float64)

    def fields(self, Y):
        """-> s (Q,) squared distance / 2 and v (Q, 3) closest-point offset, both sign-invariant in the normals."""
        Y = np.asarray(Y, np.float64)
        dist, nb = self.tree.query(Y, self.k_field, workers=-1)
        w = 1.0 / (dist ** 2 + self.sbar ** 2)
        w /= w.sum(1, keepdims=True)
        n = self.N[nb]                                         # (Q, k, 3)
        h = ((Y[:, None, :] - self.P[nb]) * n).sum(-1)          # signed plane distances (sign per neighbour)
        s = 0.5 * (w * h ** 2).sum(1)
        v = -(w[..., None] * h[..., None] * n).sum(1)
        return s, v

    def errors(self, X):
        """decoded points X -> (D1, D2) to the true points / their tangent planes."""
        X = np.asarray(X, np.float64)
        d1, j = self.tree.query(X, workers=-1)
        d2 = np.abs(((X - self.P[j]) * self.N_metric[j]).sum(1))
        return d1, d2

    def completeness(self, X):
        return cKDTree(np.asarray(X, np.float64)).query(self.P, workers=-1)[0]


def orient_mst(P, N, k_orient=8):
    """Consistent orientation of unoriented normals N at points P: propagation along a minimum spanning tree of the
    k_orient-NN graph with weights 1 - |n_i . n_j| (Hoppe et al. 1992, as site_normals), then the global outward sign
    (sum (p - c) . n > 0)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import breadth_first_order, connected_components, minimum_spanning_tree
    P, n = np.asarray(P, np.float64), np.asarray(N, np.float64)
    M = len(P)
    _, nb = cKDTree(P).query(P, min(k_orient + 1, M), workers=-1)
    i = np.repeat(np.arange(M), nb.shape[1] - 1)
    j = nb[:, 1:].ravel()
    G = coo_matrix((1.0 - np.abs((n[i] * n[j]).sum(1)) + 1e-6, (i, j)), shape=(M, M)).tocsr()
    T = minimum_spanning_tree(G.maximum(G.T))
    T = (T + T.T).tocsr()
    _, lab = connected_components(T, directed=False)
    sg = [1.0] * M
    for c in np.unique(lab):
        root = int(np.flatnonzero(lab == c)[0])
        order, pred = breadth_first_order(T, root, directed=False, return_predecessors=True)
        dots = ((n[order[1:]] * n[pred[order[1:]]]).sum(1) >= 0).tolist()
        for a_, p_, ok in zip(order[1:].tolist(), pred[order[1:]].tolist(), dots):
            sg[a_] = sg[p_] if ok else -sg[p_]
    n = n * np.asarray(sg)[:, None]
    return n * np.sign(np.sum(((P - P.mean(0)) * n).sum(1)))


def dense_pca_normals(path, P, k=16):
    """DrivAerML (opt-in, 19 Oct 2026): the source file's surface_points_normals_* do not match its points (e.g. run
    11: 7,795,562 normal rows vs 7,792,715 points; rows do not correspond), so the normals of a (subsampled) item are
    estimated: PCA over the k nearest points of the full-resolution source surface (planarity l0/l1 ~ 1e-4; PCA on the
    262k-point item itself is > 30 deg off for 15% of points), oriented by orient_mst over the item's points."""
    import h5py
    g = "geometry/surface_points_"
    with h5py.File(path, "r") as f:
        D = np.stack([f[g + c][:] for c in "xyz"], 1).astype(np.float64)
    tD = cKDTree(D)
    P = np.asarray(P, np.float64)
    dd, _ = tD.query(P, workers=-1)
    if dd.max() > 1e-6 * float(np.ptp(P, 0).max()):
        raise SystemExit(f"{path}: item points are not source points (max distance {dd.max():.3g})")
    _, nb = tD.query(P, k, workers=-1)
    X = D[nb] - D[nb].mean(1, keepdims=True)
    _, V = np.linalg.eigh(np.einsum("nki,nkj->nij", X, X))
    return orient_mst(P, V[:, :, 0])


def source_normals(dataset, item, P, split="test"):
    """Unit normals of a surface item from its source file (the converters keep the source point order; checked):
    SuperWing / DrivAerNet++ geometry/surface_points_normals_*, NASA CRM NormalX/Y/Z. PCA normals of the 16 nearest
    points are wrong on anisotropic grids (SuperWing: rows 5.4 spacings apart, 45% of points > 30 deg off; CRM 34%).
    DrivAerML (drivaerml_surf): estimated from the full-resolution source surface (dense_pca_normals)."""
    import h5py
    ds = JointDataset(dataset)
    nf = (load_registry()[dataset].get("special") or {}).get("normals_fields")
    if nf:
        # opt-in (shape corpus, 19 Oct 2026; registry_new_shapes.yaml abc / thingi10k / gso): the exact outward face
        # normals are point fields of the item itself (same point order by construction): no source file is read
        N = np.asarray(ds.item(split, item)["values"], np.float64)[:, [ds.fields.index(f) for f in nf]]
        if N.shape != np.shape(P):
            raise SystemExit(f"{dataset} {split} {item}: normals {N.shape} vs points {np.shape(P)}")
        return N / np.linalg.norm(N, axis=1, keepdims=True), f"{ds.dir}/{split}[{item}] fields {','.join(nf)}"
    tag = ds.item(split, item)["tag"]
    src = Path(load_registry()[dataset]["source"])
    if dataset == "nasa_crm":
        path = src / ("test" if tag.startswith("test_") else "train") / f"{tag}.h5"
        kn, kp = ["NormalX", "NormalY", "NormalZ"], ["CoordinateX", "CoordinateY", "CoordinateZ"]
    elif dataset in ("superwing", "drivaernet", "shift_pump"):
        path = src / f"{tag}.h5"
        g = "geometry/surface_points_"
        kn, kp = [g + "normals_x", g + "normals_y", g + "normals_z"], [g + "x", g + "y", g + "z"]
    elif dataset == "drivaerml_surf":
        return dense_pca_normals(src / f"{tag}.h5", P), f"{src / f'{tag}.h5'} (dense-cloud PCA, MST-oriented)"
    else:
        raise SystemExit(f"--normals source: no source normals known for {dataset}")
    with h5py.File(path, "r") as f:
        N = np.stack([f[k][:] for k in kn], 1).astype(np.float64)
        Q = np.stack([f[k][:] for k in kp], 1).astype(np.float64)
    P = np.asarray(P, np.float64)
    if Q.shape != P.shape or not np.allclose(Q, P, atol=1e-6 * float(np.ptp(P, 0).max())):
        raise SystemExit(f"{dataset} {split} {item}: {path} points differ from the joint item")
    return N / np.linalg.norm(N, axis=1, keepdims=True), str(path)


def stats(e, sbar, ext):
    e = np.asarray(e, np.float64)
    return dict(mean=float(e.mean() / sbar), median=float(np.median(e) / sbar), p95=float(np.percentile(e, 95) / sbar),
                p99=float(np.percentile(e, 99) / sbar), max=float(e.max() / sbar), mean_over_extent=float(e.mean() / ext))


# ── bit accounting ───────────────────────────────────────────────────────────────────────────────────────────────────
def octree_bits_points(P, lo, ext, depth):
    """Occupancy-coded octree of the cells at `depth` (cell size ext / 2^depth): 8 bits per occupied internal node."""
    q = np.floor((P - lo) / ext * (1 << depth)).astype(np.int64)
    q = np.clip(q, 0, (1 << depth) - 1)
    bits, n_int = 0, 0
    for lev in range(depth):
        n = len(np.unique(q >> (depth - lev), axis=0))
        n_int += n
        bits += 8 * n
    return bits, n_int


def octree_bits_leaves(center, half, lo, ext, base_div):
    """The leaf set of Ariadne's tree (a base grid of base_div^3 cells of size ext / base_div, then octree splits):
    base-grid occupancy bitmap + per internal node 8 occupancy bits + 1 split flag per node."""
    s0 = ext / float(base_div)
    k = np.rint(np.log2(s0 / (2.0 * half))).astype(np.int64)                   # depth below the base grid
    size = s0 / (2.0 ** k)
    q = np.floor((center - lo) / size[:, None]).astype(np.int64)
    frac = (center - lo) / size[:, None] - q
    ok = bool(np.allclose(frac, 0.5, atol=1e-3))
    nodes = set()
    for kk in np.unique(k):
        sel = k == kk
        for lev in range(int(kk)):                                             # ancestors at depths 0 .. kk-1
            anc = q[sel] >> (int(kk) - lev)
            for row in np.unique(anc, axis=0):
                nodes.add((lev, *row.tolist()))
    n_int = len(nodes)
    bd = int(math.ceil(base_div))
    bits = bd ** 3 + 8 * n_int + (n_int + len(center))
    return bits, n_int, ok


# ── Ariadne on custom carriers / queries ─────────────────────────────────────────────────────────────────────────────
class Coder:
    def __init__(self, ckpt, device, chunk_q=1_000_000):
        self.dev = torch.device(device)
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.model = build_from_checkpoint(ck, self.dev)
        EJ = load_module("eval_joint", REPO / "scripts" / "joint" / "eval_joint.py")
        prec = "bf16" if self.dev.type == "cuda" else "fp32"
        self.ev = EJ.Evaluator(self.model, self.dev, prec, n_max=32)
        self.step = int(ck["step"])
        self.chunk_q = int(chunk_q)

    @staticmethod
    def leaves(carriers, cells, depth, src, dst, n_slots):
        """The value-independent leaf part of a window (encoder positions, kNN leaf graph)."""
        center, half, count = cells.center, cells.half, cells.count
        L = len(center)
        lv = dict(src=np.asarray(src, np.int64), dst=np.asarray(dst, np.int64), center=center, half=half)
        e_src, e_dst, e_rel, e_logr = window_edges(lv, np.arange(L), np.ones(L, bool))
        pos, mask, idx = canonical(carriers, cells, n_slots, leaves=np.arange(L))
        return dict(center=center, half=half, depth=np.asarray(depth), idx=idx,
                    geo=dict(leaf_pos=pos, leaf_mask=mask, leaf_logh=np.log(half).astype(np.float32),
                             leaf_logn=np.log(np.maximum(count, 1.0)).astype(np.float32), e_src=e_src, e_dst=e_dst,
                             e_rel=e_rel, e_logr=e_logr))

    def code(self, lv, extent, fields, queries, q_own):
        """fields: list of (Nc,) physical arrays at the carriers -> list of (Q,) decoded arrays (each field normalised by
        its own mean / std, as a per-field affine codec would). Queries are decoded in chunks (the encoder reruns per
        chunk on the same leaves, so the tokens are identical)."""
        out = [np.empty(len(queries)) for _ in fields]
        for i in range(0, len(queries), self.chunk_q):
            Y, own = queries[i:i + self.chunk_q], np.asarray(q_own[i:i + self.chunk_q], np.int64)
            p_pt, p_leaf, p_u, p_own = pou_pairs(Y, lv["center"], lv["half"], lv["depth"], OVERLAP, own=own,
                                                 workers=16)
            geo = dict(lv["geo"], p_pt=p_pt, p_leaf=p_leaf, p_u=p_u, p_own=p_own, q_leaf=own,
                       q_slot=np.zeros(len(Y), np.int64), q_gidx=np.zeros(len(Y), np.int64), n_q=len(Y))
            ws = []
            for f in fields:
                mu, sd = float(f.mean()), float(f.std() + 1e-30)
                ws.append(finish(geo, lv["idx"], ((f - mu) / sd).astype(np.float32), 1.0, dict(geometry_codec=True),
                                 extent=extent))
            preds, _ = self.ev.run(ws, collect_tokens=False)
            for k, f in enumerate(fields):
                mu, sd = float(f.mean()), float(f.std() + 1e-30)
                out[k][i:i + len(Y)] = mu + sd * preds[k]
        return out


def length_scale(Y, own, center, half, depth, chunk=1_000_000):
    """A smooth length scale known to the decoder from the leaf tree alone: the PoU-weighted geometric mean of the
    half-sizes of the leaves whose expanded box contains Y."""
    out = np.empty(len(Y))
    for i in range(0, len(Y), chunk):
        y, o = Y[i:i + chunk], np.asarray(own[i:i + chunk], np.int64)
        p_pt, p_leaf, p_u, p_own = pou_pairs(y, center, half, depth, OVERLAP, own=o, workers=16)
        w = pou_weight(torch.from_numpy(p_u), OVERLAP, torch.from_numpy(p_own)).double().numpy()
        num = np.bincount(p_pt, w * np.log(half[p_leaf]), minlength=len(y))
        den = np.bincount(p_pt, w, minlength=len(y))
        out[i:i + len(y)] = np.exp(num / np.maximum(den, 1e-300))
    return out


def lattice_offsets(k):
    g = (np.arange(k) + 0.5) / k * 2.0 - 1.0                   # cell centres of a k-split of [-1, 1]
    return np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)


# ── route A: squared distance on a per-leaf lattice ──────────────────────────────────────────────────────────────────
def route_a(coder, surf, lc, extent, base_div, lo, k_enc=3, k_dec=3, iters=2, keep_tau=0.75, fd=0.25, exact=False):
    center, half = np.asarray(lc.center, np.float64), np.asarray(lc.half, np.float64)
    depth, L = np.asarray(lc.depth), len(center)
    U = lattice_offsets(k_enc)
    K = len(U)
    carriers = (center[:, None, :] + half[:, None, None] * U[None]).reshape(-1, 3)
    own_c = np.repeat(np.arange(L), K)
    cells = SimpleNamespace(idx=np.arange(L * K), start=np.arange(L) * K, count=np.full(L, K, np.int64),
                            center=center, half=half)
    s_true, _ = surf.fields(carriers)
    # the coded field: s / ell^2 with ell the tree's smooth length scale (s spans ~h^2 across leaves of very different
    # size; s / ell^2 is O(1) everywhere and the decoder knows ell exactly)
    sig_true = s_true / length_scale(carriers, own_c, center, half, depth) ** 2
    lv = None if exact else coder.leaves(carriers, cells, depth, lc.edge_src, lc.dst(), K)

    def decode_s(Y, own):
        if exact:
            return surf.fields(Y)[0]
        sig = coder.code(lv, extent, [sig_true], Y, own)[0]
        return sig * length_scale(Y, own, center, half, depth) ** 2

    def grad_s(Y, own):
        """central differences with step fd * h_own along each axis -> s at Y, grad s (Q, 3)."""
        h = half[own][:, None]
        offs = np.concatenate([np.zeros((1, 3)), np.eye(3), -np.eye(3)])        # 7 stencil points
        Ys = (Y[None] + fd * h[None] * offs[:, None, :]).reshape(-1, 3)
        s7 = decode_s(Ys, np.tile(own, 7)).reshape(7, -1)
        g = (s7[1:4] - s7[4:7]).T / (2.0 * fd * h)
        return s7[0], g

    Ud = lattice_offsets(k_dec)
    Y = (center[:, None, :] + half[:, None, None] * Ud[None]).reshape(-1, 3)
    own = np.repeat(np.arange(L), len(Ud))
    s0, g = grad_s(Y, own)
    near = np.sqrt(2.0 * np.maximum(s0, 0.0)) < keep_tau * half[own]
    X, own = Y[near] - g[near], own[near]
    for _ in range(int(iters) - 1):
        _, g = grad_s(X, own)
        X = X - g
    side_bits, n_int, tree_ok = octree_bits_leaves(center, half, lo, extent, base_div)
    tok_bits = 0.0 if exact else BITS_PER_TOKEN * L
    info = dict(route="A-exact" if exact else "A", leaves=int(L), lattice_enc=int(k_enc), lattice_dec=int(k_dec),
                iters=int(iters), decoded_points=int(len(X)), kept_fraction=float(near.mean()),
                side_bits=float(side_bits), token_bits=float(tok_bits), tree_internal_nodes=int(n_int),
                tree_grid_consistent=tree_ok)
    if not exact:
        sig_dec = coder.code(lv, extent, [sig_true], carriers, own_c)[0]
        info["field_relL1_at_carriers"] = float(100 * np.abs(sig_dec - sig_true).sum() / np.abs(sig_true).sum())
    return X, info


# ── route B: coarse sites + closest-point offsets ────────────────────────────────────────────────────────────────────
def route_b(coder, surf, P, extent, lo, bits, base_div, n_max=32, literal=False, exact=False):
    cell = extent / (1 << bits)
    q = np.clip(np.floor((P - lo) / cell).astype(np.int64), 0, (1 << bits) - 1)
    uq, inv = np.unique(q, axis=0, return_inverse=True)
    inv = inv.ravel()
    C = lo + (uq + 0.5) * cell                                  # coarse sites = cell centres
    if literal:                                                 # mean residual of the true points in each cell
        V = np.zeros_like(C)
        np.add.at(V, inv, P - C[inv])
        V /= np.bincount(inv, minlength=len(C))[:, None]
    else:
        V = surf.fields(C)[1]
    side_bits, _ = octree_bits_points(C, lo, extent, bits)
    name = ("B-lit" if literal else "B") + ("-exact" if exact else "")
    info = dict(route=name, coarse_bits=int(bits), coarse_sites=int(len(C)), side_bits=float(side_bits))
    if exact:
        X = C + V
        info.update(token_bits=0.0, leaves=0)
        return X, info
    lc = build_patch_cache(C, n_max_list=(n_max,), base_div=base_div, max_depth=12, knn=KNN, key="coarse")[(n_max, 0)]
    cells = lc.to_cells()
    own = np.empty(len(C), np.int64)
    own[cells.idx] = np.repeat(np.arange(len(cells.count)), cells.count)
    lv = coder.leaves(C, cells, lc.depth, lc.edge_src, lc.dst(), n_max)
    Vd = coder.code(lv, extent, [V[:, 0], V[:, 1], V[:, 2]], C, own)
    X = C + np.stack(Vd, 1)
    L = len(cells.count)
    info.update(token_bits=float(3 * BITS_PER_TOKEN * L), leaves=int(L),
                offset_relL1=float(100 * np.abs(np.stack(Vd, 1) - V).sum() / np.abs(V).sum()))
    return X, info


# ── route Bn: coarse sites + ONE coded field (the offset along a decoder-side normal) ────────────────────────────────
def site_normals(C, k=16, k_orient=8):
    """Normals of the coarse sites computed from the sites alone (so encoder and decoder agree): PCA over the k nearest
    sites, oriented consistently by propagation along a minimum spanning tree of the k_orient-NN graph with weights
    1 - |n_i . n_j| (Hoppe et al. 1992), from the first site of every connected component."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import breadth_first_order, connected_components, minimum_spanning_tree
    C = np.asarray(C, np.float64)
    M = len(C)
    tree = cKDTree(C)
    _, nb = tree.query(C, min(k, M), workers=-1)
    Q = C[nb] - C[nb].mean(1, keepdims=True)
    _, V = np.linalg.eigh(np.einsum("nki,nkj->nij", Q, Q))
    n = V[:, :, 0].copy()
    _, nb = tree.query(C, min(k_orient + 1, M), workers=-1)
    i = np.repeat(np.arange(M), nb.shape[1] - 1)
    j = nb[:, 1:].ravel()
    w = 1.0 - np.abs((n[i] * n[j]).sum(1)) + 1e-6
    G = coo_matrix((w, (i, j)), shape=(M, M)).tocsr()
    T = minimum_spanning_tree(G.maximum(G.T))
    T = (T + T.T).tocsr()
    _, lab = connected_components(T, directed=False)
    sign = np.ones(M)
    agree = None
    for c in np.unique(lab):
        root = int(np.flatnonzero(lab == c)[0])
        order, pred = breadth_first_order(T, root, directed=False, return_predecessors=True)
        sg = sign.tolist()
        od, pr = order[1:].tolist(), pred[order[1:]].tolist()
        dots = ((n[order[1:]] * n[pred[order[1:]]]).sum(1) >= 0).tolist()
        for a_, p_, ok in zip(od, pr, dots):                       # parents precede children in BFS order
            sg[a_] = sg[p_] if ok else -sg[p_]
        sign = np.asarray(sg)
    return n * sign[:, None]


def route_bn(coder, surf, P, extent, lo, bits, base_div, n_max=32, literal=False, exact=False):
    """Route B with one coded field: t = n_c . v(c) (B) or n_c . (mean residual) (B-lit), n_c = site_normals(C);
    decoded site = c + t n_c. Side information = route B's."""
    cell = extent / (1 << bits)
    q = np.clip(np.floor((P - lo) / cell).astype(np.int64), 0, (1 << bits) - 1)
    uq, inv = np.unique(q, axis=0, return_inverse=True)
    inv = inv.ravel()
    C = lo + (uq + 0.5) * cell
    if literal:
        V = np.zeros_like(C)
        np.add.at(V, inv, P - C[inv])
        V /= np.bincount(inv, minlength=len(C))[:, None]
    else:
        V = surf.fields(C)[1]
    Nc = site_normals(C)
    t = (Nc * V).sum(1)
    side_bits, _ = octree_bits_points(C, lo, extent, bits)
    name = ("Bn-lit" if literal else "Bn") + ("-exact" if exact else "")
    info = dict(route=name, coarse_bits=int(bits), coarse_sites=int(len(C)), side_bits=float(side_bits), n_max=int(n_max))
    if exact:
        info.update(token_bits=0.0, leaves=0)
        return C + t[:, None] * Nc, info
    lc = build_patch_cache(C, n_max_list=(n_max,), base_div=base_div, max_depth=12, knn=KNN, key="coarse")[(n_max, 0)]
    cells = lc.to_cells()
    own = np.empty(len(C), np.int64)
    own[cells.idx] = np.repeat(np.arange(len(cells.count)), cells.count)
    lv = coder.leaves(C, cells, lc.depth, lc.edge_src, lc.dst(), n_max)
    td = coder.code(lv, extent, [t], C, own)[0]
    L = len(cells.count)
    info.update(token_bits=float(BITS_PER_TOKEN * L), leaves=int(L),
                offset_relL1=float(100 * np.abs(td - t).sum() / np.abs(t).sum()))
    return C + td[:, None] * Nc, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--item", type=int, default=None, help="test item (default: the figure cache's render item)")
    ap.add_argument("--cache", default="/path/to/scratch/ariadne/ariadne_figures/Ariadne_v2q_F_vq8192_full")
    ap.add_argument("--joint-root", default=None)
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--a-nmax", default="16,32,64", help="leaf sizes for route A (dataset caches)")
    ap.add_argument("--a-kenc", type=int, default=3)
    ap.add_argument("--a-kdec", type=int, default=3)
    ap.add_argument("--a-iters", type=int, default=2)
    ap.add_argument("--b-bits", default="7,8,9")
    ap.add_argument("--b-nmax", default="32",
                    help="route-B leaf sizes; 32 gives the rows B<b> / Blit<b> (and the exact rows), any other n adds "
                         "B<b>n<n> / Blit<b>n<n>")
    ap.add_argument("--bn-bits", default="",
                    help="optional route Bn (one coded field per site: the offset along a decoder-side normal) at these "
                         "bits; rows Bn<b> / Bnlit<b> (+ exact Bn<b>x / Bnlit<b>x), and Bn<b>n<n> for --b-nmax leaf sizes "
                         "other than 32")
    ap.add_argument("--q-bits", default="6,7,8,9,10,11,12")
    ap.add_argument("--save-npz", default="A32,B8", help="routes whose decoded points are saved for the figure")
    ap.add_argument("--normals", choices=["pca", "source"], default="pca",
                    help="normals of the accuracy metric's planes: pca (16 nearest true points) or source (the source "
                         "file's mesh normals, source_normals()); the coded fields always use the PCA surface model")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    reg = load_registry()
    e = reg[a.dataset]
    base_div = (e.get("patch") or {}).get("base_div", 8)
    item = a.item
    if item is None:
        item = int(json.loads((Path(a.cache) / f"{a.dataset}.json").read_text())["render"]["item"])
    ds = JointDataset(a.dataset, root=a.joint_root or str(default_root()))
    g = ds.geometry("test", item)
    P = np.asarray(g.points, np.float64)
    lo, ext = P.min(0), float(g.extent)
    log(f"{a.dataset} test item {item}: {len(P):,} points, extent {ext:.4g}, base_div {base_div}")
    mn = None
    if a.normals == "source":
        mn, npath = source_normals(a.dataset, item, P)
        log(f"accuracy metric: source-mesh normals from {npath}")
    surf = Surface(P, metric_normals=mn)
    log(f"surface model: median spacing {surf.sbar:.4g} ({surf.sbar / ext:.2e} of the extent)")
    coder = Coder(a.ckpt, a.device)
    N = len(P)
    rows, saves = [], set(a.save_npz.split(","))

    def record(X, info, tag):
        d1, d2 = surf.errors(X)
        comp = surf.completeness(X)
        bits = info["side_bits"] + info["token_bits"]
        info.update(bits_per_point=float(bits / N), side_bits_per_point=float(info["side_bits"] / N),
                    token_bits_per_point=float(info["token_bits"] / N), accuracy_D2=stats(d2, surf.sbar, ext),
                    accuracy_D1=stats(d1, surf.sbar, ext), completeness_D1=stats(comp, surf.sbar, ext), tag=tag)
        rows.append(info)
        log(f"  {tag:10s} {bits / N:7.2f} bits/pt (side {info['side_bits'] / N:.2f} + tokens "
            f"{info['token_bits'] / N:.2f}) | D2 mean {info['accuracy_D2']['mean']:.3f} p99 {info['accuracy_D2']['p99']:.3f}"
            f" | D1 {info['accuracy_D1']['mean']:.3f} | completeness {info['completeness_D1']['mean']:.3f} (x sbar)"
            f" | {len(X):,} pts")
        if tag in saves:
            np.savez_compressed(out / f"{a.dataset}_{item}_{tag}.npz", X=X.astype(np.float32), d2=d2.astype(np.float32),
                                d1=d1.astype(np.float32))

    t0 = time.time()
    for nm in [int(x) for x in a.a_nmax.split(",") if x]:
        lc = ds.cache("test", item, nm, 0)
        for exact in (True, False):
            X, info = route_a(coder, surf, lc, ext, base_div, lo, a.a_kenc, a.a_kdec, a.a_iters, exact=exact)
            info["n_max"] = nm
            record(X, info, f"A{nm}" + ("x" if exact else ""))
    b_nmax = [int(x) for x in a.b_nmax.split(",") if x]
    for b in [int(x) for x in a.b_bits.split(",") if x]:
        for literal in (False, True):
            for exact in (True, False):
                if exact or 32 in b_nmax:
                    X, info = route_b(coder, surf, P, ext, lo, b, base_div, literal=literal, exact=exact)
                    record(X, info, ("Blit" if literal else "B") + str(b) + ("x" if exact else ""))
            for nb in [n for n in b_nmax if n != 32]:
                X, info = route_b(coder, surf, P, ext, lo, b, base_div, n_max=nb, literal=literal)
                info["n_max"] = nb
                record(X, info, ("Blit" if literal else "B") + str(b) + f"n{nb}")
    for b in [int(x) for x in a.bn_bits.split(",") if x]:
        for literal in (False, True):
            pre = ("Bnlit" if literal else "Bn") + str(b)
            for exact in (True, False):
                if exact or 32 in b_nmax:
                    X, info = route_bn(coder, surf, P, ext, lo, b, base_div, literal=literal, exact=exact)
                    record(X, info, pre + ("x" if exact else ""))
            for nb in [n for n in b_nmax if n != 32]:
                X, info = route_bn(coder, surf, P, ext, lo, b, base_div, n_max=nb, literal=literal)
                record(X, info, pre + f"n{nb}")
    for b in [int(x) for x in a.q_bits.split(",") if x]:
        cell = ext / (1 << b)
        q = np.clip(np.floor((P - lo) / cell).astype(np.int64), 0, (1 << b) - 1)
        C = lo + (np.unique(q, axis=0) + 0.5) * cell
        sb, _ = octree_bits_points(C, lo, ext, b)
        record(C, dict(route="Q", coarse_bits=b, side_bits=float(sb), token_bits=0.0), f"Q{b}")
    np.savez_compressed(out / f"{a.dataset}_{item}_truth.npz", P=P.astype(np.float32), N=surf.N.astype(np.float32))
    res = dict(dataset=a.dataset, item=item, n_points=N, extent=ext, sbar=surf.sbar, base_div=base_div,
               checkpoint=a.ckpt, step=coder.step, device=a.device, wall_s=time.time() - t0, rows=rows,
               metric_normals=a.normals,
               units="errors in multiples of sbar (median nearest-neighbour spacing of the true points)")
    (out / f"{a.dataset}_{item}.json").write_text(json.dumps(res, indent=1))
    log(f"wrote {out / f'{a.dataset}_{item}.json'} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
