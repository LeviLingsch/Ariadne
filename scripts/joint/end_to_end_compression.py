#!/usr/bin/env python
"""End-to-end compression of CFD surface samples with Ariadne (4 Nov 2026): the geometry AND the fields of each test
item coded with Ariadne's own tokens, against storing the raw fp32 coordinates + fp32 fields.

The paper's compression ratios count the field tokens only (11-27x); with the coordinates stored as raw fp32
(64-96 bits per point) the ratio of the per-item-geometry datasets drops to 1.5-2.7x. Here the coordinates are replaced
by Ariadne's level-set geometry tokens (the geometry rate-distortion study, renders/geometry_rd_public): the decoder
gets a decoded surface (a point set X on it, about one sample per point spacing) and decodes the fields there.

Model: the final Ariadne (one tokenizer for fields + geometry). Items: the geometry study's CFD items (SuperWing 16,
DrivAerNet++ 0 / 21 / 43 / 64, NASA CRM 0 / 6 / 12, held out of geometry training). Surfaces only: a volume point
cloud has no surface geometry to decode (its point set is the discretisation itself).

Stream of one item (decoder order):
  frame       lo (3 floats) + extent: 128 bits
  geometry    the octree of the geometry leaves at n_max n_g (base-grid bitmap, 8 occupancy bits per internal node,
              1 split flag per node; geometry_codec.octree_bits_leaves, not entropy coded) + one 23-bit level-set token
              per leaf (token_search.py's route; the study's decoded samples X are reused, see --keep)
  field tree  the field leaves (n_max n_f, built on the stored points: the evaluation's own patches). At n_f = n_g it IS
              the geometry tree (same points, same rule; checked here) and costs nothing; otherwise it is coded
              conditionally on the geometry tree (tree_cond_bits: the n32 tree refines the n64 one and coarsens the n16
              one, so only split flags and the new nodes' occupancy are sent)
  counts      the number of stored points per field leaf: the decoder's leaf mixer reads log(count) (leaf_logn).
              Fixed length log2(n_f) bits per leaf, or entropy coded (the empirical count distribution per dataset)
  fields      F x leaves x 23 bits (the encoder's tokens = the standard evaluation, or the optimised tokens)
Variants of the field part (--variants):
  T   the field patches of the stored points, sent as above (field tree + counts)
  T0  as T, but the decoder estimates the counts from the decoded samples (count of X per leaf x N / |X|; N sent as
      32 bits): no count side information, the same tokens
  T0e as T0, and the encoder uses the same estimated counts (consistent encoder / decoder inputs; new tokens)
  R   re-derived patches: the encoder decodes the geometry itself, transfers the true fields to the decoded samples X
      (nearest stored point), builds the n32 leaves on X and codes the fields there. Zero side information (the
      decoder knows X); the token count follows |X|.
Raw reference: N x (3 x 32 + F x 32) bits.

Errors:
  geometry   geometry_rd_public.score on the decoded samples (accuracy / stray / completeness / missed / thin, in median
             point spacings s; Chamfer = (acc_all + comp) / 2), the study's protocol and truth surface
             (token_search.cfd_truth: SuperWing grid quads, else the chart triangulation of the stored points)
  fields (a) at the stored points: relative L1 in physical units per field (eval_joint's metric; T = the standard
             evaluation, which this script reproduces)
         (b) at the decoded samples X, against the truth transferred from the stored points by nearest neighbour (nn),
             and against the linear (barycentric) interpolation of the stored values on the truth surface at X's
             closest point (lin). floor = the transfer's own uncertainty: rel-L1 of lin against nn.
         (c) control (proj): the same tokens decoded at X's closest points on the TRUE surface, against lin: X's
             sampling with exact geometry, so (b) - (c) is the effect of the geometry error and (c) - (a) the effect of
             the sampling (one sample per spacing voxel instead of the stored points).

compute (GPU): one json + one npz of token / count histograms per item -> <out>/<dataset>_<item>.{json,npz}.
report: tables (per dataset), summary.json, the bits-breakdown figure, from the compute outputs.

  python scripts/joint/end_to_end_compression.py compute --runs superwing:=0;67 --keep <dir>[,<dir>..] --out <dir>
  python scripts/joint/end_to_end_compression.py report --out <dir> --render renders/end_to_end_compression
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
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

CKPT = "/path/to/work/ariadne/AE/Ariadne_public_fields_geo/ckpt_final.pt"
GEO_LABELS = {"enc": "encoder", "opt": "search k4a3s1gA200c0"}      # token_search.py rows (the study's settings)
TOKEN_BITS = 23
FRAME_BITS = 128
N_BITS = 32                       # T0: the stored point count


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


# ── trees ────────────────────────────────────────────────────────────────────────────────────────────────────────────
def tree_sets(center, half, lo, ext, base_div):
    """Leaf set of an Ariadne tree (base grid of base_div^3 cells, then octree splits) as node keys (level, i, j, k):
    -> (leaves, internal nodes), as geometry_codec.octree_bits_leaves enumerates them."""
    s0 = ext / float(base_div)
    k = np.rint(np.log2(s0 / (2.0 * np.asarray(half)))).astype(np.int64)
    size = s0 / (2.0 ** k)
    q = np.floor((np.asarray(center) - lo) / size[:, None]).astype(np.int64)
    leaves = {(int(a), *map(int, b)) for a, b in zip(k, q)}
    internal = set()
    for kk in np.unique(k):
        sel = k == kk
        for lev in range(int(kk)):
            for row in np.unique(q[sel] >> (int(kk) - lev), axis=0):
                internal.add((lev, *map(int, row)))
    return leaves, internal


def tree_cond_bits(T, K, base_div):
    """Bits of tree T (leaves, internal) given the decoder already knows tree K of the SAME points (so the base-grid
    occupancy and the child occupancy of every node K splits are known). -> (bits, rule)."""
    lT, iT = T
    lK, iK = K
    if lT == lK:
        return 0, "same tree"
    nodes = lT | iT
    if iK <= iT:                     # T refines K: a split flag for every K leaf and every new node, 8 bits per new split
        return len(nodes - iK) + 8 * len(iT - iK), "refinement"
    if iT <= iK:                     # T coarsens K: a flag for every T node that K splits; T leaves of K need none
        return len(nodes & iK), "coarsening"
    return len(nodes) + 8 * len(iT - iK), "generic"


def tree_bits(T, base_div):
    lT, iT = T
    return int(math.ceil(base_div)) ** 3 + 8 * len(iT) + len(iT) + len(lT)


def owner(Y, center, half, depth):
    """Leaf of each query: the leaf box containing it, else the leaf of smallest |y - c|_inf / h. -> (own, d / h)."""
    Y = np.asarray(Y, np.float64)
    best = np.full(len(Y), -1, np.int64)
    bd = np.full(len(Y), np.inf)
    for lev in np.unique(depth):
        sel = np.flatnonzero(depth == lev)
        h = float(half[sel].max())
        d, j = cKDTree(center[sel]).query(Y, 1, p=np.inf, workers=16)
        dn = d / h
        m = dn < bd
        best[m], bd[m] = sel[j[m]], dn[m]
    return best, bd


def closest_bary(mesh, Y, chunk=200_000):
    """mesh_field.MeshField.closest's search -> (closest face, barycentric (n, 3)) for linear interpolation of vertex
    values at the closest surface point."""
    MF = load_module("mesh_field", HERE / "mesh_field.py")
    Y = np.asarray(Y, np.float64)
    F_, B_ = np.zeros(len(Y), np.int64), np.zeros((len(Y), 3))
    for a in range(0, len(Y), chunk):
        q = Y[a:a + chunk]
        _, nb = mesh.tree.query(q, mesh.k, workers=mesh.workers)
        cand = mesh.Sf[np.atleast_2d(nb)]
        best = np.full(len(q), np.inf)
        bb, bf = np.zeros_like(q), np.zeros(len(q), np.int64)
        for j in range(cand.shape[1]):
            f = cand[:, j]
            T = mesh.V[mesh.F[f]]
            X, bar = MF.closest_on_triangles(q, T[:, 0], T[:, 1], T[:, 2])
            d = np.linalg.norm(q - X, axis=1)
            m = d < best
            best[m], bb[m], bf[m] = d[m], bar[m], f[m]
        F_[a:a + chunk], B_[a:a + chunk] = bf, bb
    return F_, B_


def hist(idx, n):
    return np.bincount(np.asarray(idx, np.int64).ravel(), minlength=n)[:n].astype(np.int64)


def thin_idx(X, lo, v):
    """levelset_geometry.thin's rule (the first sample per v voxel) -> indices into X."""
    q = np.floor((X - lo) / v).astype(np.int64) + 1
    M = q.max(0) + 2
    key = (q[:, 0] * M[1] + q[:, 1]) * M[2] + q[:, 2]
    _, i = np.unique(key, return_index=True)
    return np.sort(i)


def thin_to(X, n, s, tol=0.02):
    """The decoded samples thinned to about n carriers: voxel size v >= s by bisection (log scale) -> (indices, v)."""
    lo = X.min(0)
    if len(X) <= n:
        return np.arange(len(X)), None
    a_, b_ = float(s), float(s)
    while len(thin_idx(X, lo, b_)) > n:
        a_, b_ = b_, 2.0 * b_
    for _ in range(30):
        m_ = float(np.sqrt(a_ * b_))
        k = len(thin_idx(X, lo, m_))
        if abs(k - n) <= tol * n:
            break
        a_, b_ = (m_, b_) if k > n else (a_, m_)
    return thin_idx(X, lo, m_), m_


def entropy_bits(h, miller_madow=True):
    """Empirical entropy (bits) of a histogram; Miller-Madow bias correction (K_used - 1) / (2 n ln 2) by default (a
    few items per dataset under-sample an 8,192-code alphabet)."""
    h = np.asarray(h, np.float64)
    p = h[h > 0] / h.sum()
    H_ = float(-(p * np.log2(p)).sum())
    return H_ + ((len(p) - 1) / (2.0 * h.sum() * np.log(2.0)) if miller_madow else 0.0)


# ── Ariadne's field codec on one leaf tree ───────────────────────────────────────────────────────────────────────────
class TreeCoder:
    """The fields of one item on one leaf tree (carriers = the tree's points), as eval_joint.Evaluator.eval_point_item
    builds them; decodes the same tokens at any query set."""

    def __init__(self, model, dev, pts, lc, n_max, extent, name):
        from ariadne.dataloader.pointcloud_patches import canonical
        from ariadne.joint.pou_cache import leaves_geometry_cached
        from ariadne.joint.windows import KNN, OVERLAP, window_edges
        self.model, self.dev, self.name, self.extent = model, dev, name, float(extent)
        self.center, self.half = np.asarray(lc.center, np.float64), np.asarray(lc.half, np.float64)
        self.depth, self.count = np.asarray(lc.depth), np.asarray(lc.count, np.int64)
        L = len(self.center)
        self.L = L
        lv = dict(src=np.asarray(lc.edge_src, np.int64), dst=lc.dst(), center=self.center, half=self.half)
        edges = window_edges(lv, np.arange(L), np.ones(L, bool))
        cells = lc.to_cells()
        n_slots = max(int(n_max), int(self.count.max()))
        pos, mask, self.idx = canonical(pts, cells, n_slots, leaves=np.arange(L))
        self.geo = leaves_geometry_cached(pos, mask, self.idx, self.center, self.half, self.depth, self.count, pts,
                                          OVERLAP, KNN, pairs=None, edges=edges, workers=16)
        self.q_gidx = np.asarray(self.geo["q_gidx"], np.int64)
        self.OVERLAP = OVERLAP

    def queries(self, Y):
        """PoU pairs of an arbitrary query set (owner = the containing leaf, else the nearest) -> geo overrides."""
        from ariadne.dataloader.region_patches import pou_pairs
        own, dn = owner(Y, self.center, self.half, self.depth)
        p_pt, p_leaf, p_u, p_own = pou_pairs(Y, self.center, self.half, self.depth, self.OVERLAP, own=own, workers=16)
        return dict(p_pt=p_pt, p_leaf=p_leaf, p_u=p_u, p_own=p_own, q_leaf=own, q_slot=np.zeros(len(Y), np.int64),
                    q_gidx=np.zeros(len(Y), np.int64), n_q=len(Y)), dict(own=own, outside=float((dn > 1 + 1e-9).mean()))

    def window(self, vals_y, field, q=None, logn=None):
        from ariadne.joint.windows import finish
        geo = self.geo if q is None else dict(self.geo, **q)
        if logn is not None:
            geo = dict(geo, leaf_logn=np.asarray(logn, np.float32))
        return finish(geo, self.idx, np.asarray(vals_y, np.float32), 1.0, dict(ds=self.name, field=field),
                      extent=self.extent)

    def batch(self, w):
        from ariadne.joint.mixture import prepare
        from ariadne.joint.windows import collate_windows
        return prepare(collate_windows([w]), self.dev)

    def encode(self, w):
        import torch
        from ariadne.model.mixed_precision import precision_mode
        b = self.batch(w)
        with torch.no_grad(), precision_mode("bf16", self.dev):
            tk = self.model.tokens(b, use_ctx=(self.model.phase == "B"))
        return tk["z"].float(), tk["morph_idx"].long().cpu().numpy(), tk["amp_idx"].long().cpu().numpy(), b

    def decode(self, z, w=None, b=None):
        import torch
        from ariadne.model.mixed_precision import precision_mode
        b = self.batch(w) if b is None else b
        with torch.no_grad(), precision_mode("bf16", self.dev):
            out, _ = self.model.decode_ctx(z, b, chunk=1 << 18)     # as Evaluator.run -> model.reconstruct
        return out.double().cpu().numpy()


def code_opt_evaluator(model, dev, codec):
    """code_opt_eval.py's quant_opt (the four-setting table's optimised tokens, the final settings: soft-to-hard anneal
    from the encoder's continuous embedding, 200 steps, then the 4 codes x 3 levels polish). --steps 0: the continuous
    optimum is not needed for these tokens (anneal_from cont)."""
    import torch
    EJ = load_module("eval_joint", HERE / "eval_joint.py")
    TS = load_module("token_search", HERE / "token_search.py")
    CO = load_module("code_opt_eval", HERE / "code_opt_eval.py")
    a = SimpleNamespace(steps=0, warmup=10, lr_m=0.03, lr_a=2.0, qopt="anneal", anneal_from="cont", anneal_steps=200,
                        anneal_k=16, kappa="50,5000", anneal_lr_m=0.01, anneal_lr_a=1.0, anneal_every=10, topk=4,
                        amp_steps="-1,0,1", sweeps=1, opt_max_leaves=65536)
    Ev, _ = CO.build_evaluator(EJ, TS, torch, model, dev, a)
    ev = Ev(model, dev, "bf16", n_max=32)
    ev.codec = codec
    return ev


def find_keep(dirs, name, i):
    """{label: X} of the decoded samples of item i over the --keep dirs (first dir wins per label) + token indices."""
    X, T, P0 = {}, {}, None
    for d in dirs:
        f = Path(d) / f"{name}_{i}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        labs = json.loads(str(z["labels"]))
        P0 = z["P"] if P0 is None else P0
        for k, lab in enumerate(labs):
            if lab not in X:
                X[lab] = np.asarray(z[f"X{k}"], np.float64)
                if f"M{k}" in z:
                    T[lab] = (np.asarray(z[f"M{k}"], np.int64), np.asarray(z[f"A{k}"], np.int64))
    return X, T, P0


def rel_sums(pred, true):
    return [float(np.abs(pred - true).sum()), float(np.abs(true).sum())]


def vertex_areas(mesh, P, tree_P):
    """Area per stored point: 1/3 of its incident triangles of the truth triangulation (vertices = the stored points).
    Points in no triangle: spacing^2 x the median area / spacing^2 ratio. -> (areas (N,), share of fallbacks)."""
    T, V = np.asarray(mesh.F), np.asarray(mesh.V)
    At = 0.5 * np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1)
    a = np.bincount(T.ravel(), np.repeat(At / 3.0, 3), minlength=len(P))[:len(P)]
    bad = a <= 0
    if bad.any():
        h2 = tree_P.query(P, 2, workers=-1)[0][:, 1] ** 2
        a[bad] = h2[bad] * np.median(a[~bad] / np.maximum(h2[~bad], 1e-300))
    return a, float(bad.mean())


def wrel_sums(pred, true, w):
    """Weighted relative-L1 sums: area weights at the stored points, the stored density at decoded samples."""
    return [float((w * np.abs(pred - true)).sum()), float((w * np.abs(true)).sum())]


# ── compute ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def compute(a):
    import torch
    from ariadne.joint.format import JointDataset
    from ariadne.joint.patch_cache import build_patch_cache
    from ariadne.joint.registry import load_registry
    from ariadne.joint.transforms import FieldCodec
    LC = load_module("levelset_codec", HERE / "levelset_codec.py")
    LS, GC = LC.LS, LC.GC
    TS = load_module("token_search", HERE / "token_search.py")
    GRD = load_module("geometry_rd_public", HERE / "geometry_rd_public.py")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    coder = GC.Coder(a.ckpt, str(dev))
    model = coder.model
    ts = TS.TokenSearch(coder, exact_levels=True)
    cfg = torch.load(a.ckpt, map_location="cpu", weights_only=False)["config"]
    log(f"model {a.ckpt} (step {coder.step}, phase {model.phase}); codes {len(ts.code_dir)}, levels {ts.amp_L}")
    K_M, K_A = int(len(ts.code_dir)), int(ts.amp_L)
    reg = load_registry()
    keep_dirs = [d for d in a.keep.split(",") if d]
    n_geo = [int(x) for x in a.geo_nmax.split(",")]
    n_fld = [int(x) for x in a.field_nmax.split(",")]
    variants = a.variants.split(",")
    for spec in a.runs.split(","):
        name, sel = spec.split(":", 1)
        ds = JointDataset(name)
        e = reg[name]
        patch = e.get("patch") or {}
        bd, md, kn = patch.get("base_div", 8), patch.get("max_depth", 12), patch.get("knn", 12)
        codec = (FieldCodec.from_record(cfg["transforms"][name]) if name in cfg.get("transforms", {})
                 else FieldCodec.from_dataset(ds))
        coev = code_opt_evaluator(model, dev, codec) if a.qopt else None
        items = [int(x) for x in sel[1:].split(";") if x]
        for i in items:
            fj = out / f"{name}_{i}.json"
            if fj.exists():
                continue
            t0 = time.time()
            H = {}                                                   # histograms -> npz
            it = LC.Item(ds, "test", int(i), bd, nearest_side=True, field_k=2)
            P, N = it.P, len(it.P)
            score_mesh, is_grid = TS.cfd_truth(ds, i, it)
            if is_grid and a.grid_target:                            # SuperWing: coded against its grid surface
                it.field = score_mesh
            raw = ds.item("test", int(i))
            x = np.asarray(raw["values"], np.float64)                # (N, F) physical
            valid = np.asarray(raw["valid"], bool)
            fields = [f for f, v in zip(ds.fields, valid) if v]
            fi_of = {f: k for k, f in enumerate(ds.fields)}
            y = codec.forward_fields(ds.fields, raw["values"], axis=1)   # (N, F) y space
            Xk, Tk, P0 = find_keep(keep_dirs, name, i)
            if P0 is None or len(P0) != N or not np.allclose(P0, P, atol=1e-5 * it.ext):
                raise SystemExit(f"{name} {i}: no / mismatching decoded samples in {keep_dirs}")
            rec = dict(dataset=name, item=int(i), member=int(raw["member"]), tag=raw["tag"], n_points=N,
                       fields=fields, n_fields=len(fields), sbar=it.sbar, extent=it.ext, base_div=bd,
                       truth="grid quads" if is_grid else "chart triangulation of the stored points",
                       geo_field="grid surface" if (is_grid and a.grid_target) else "stored points + source normals",
                       raw_bits_per_point=float(3 * 32 + 32 * len(fields)), frame_bits=FRAME_BITS,
                       geometry={}, field_trees={}, at_P={}, decoded=[], notes=[])
            # ── geometry: trees, token statistics, decoded samples, scores ──────────────────────────────────────────
            gtrees, Xs = {}, {}
            for ng in n_geo:
                lc_g = build_patch_cache(P, (ng,), bd, md, kn, key=f"eval_{name}_{i}")[(ng, 0)]
                tb, _, ok = GC.octree_bits_leaves(np.asarray(lc_g.center), np.asarray(lc_g.half), it.lo, it.ext, bd)
                gtrees[ng] = tree_sets(lc_g.center, lc_g.half, it.lo, it.ext, bd)
                _, _, own_g, two = LS.leaf_info(lc_g, it.N, N, 70.0)
                two_pt = two[own_g]
                fld = LC.AsField(it, lc_g, "signed", 3, coder)       # the encoder's geometry tokens (statistics)
                mu, sd = float(fld.sig.mean()), float(fld.sig.std() + 1e-30)
                _, _, mi_g, ai_g = ts.encode(fld.lv, it.ext, (fld.sig - mu) / sd, fld.car[:1], fld.own_c[:1])
                mi_g, ai_g = mi_g.cpu().numpy(), ai_g.cpu().numpy()
                H[f"geo_n{ng}_enc_m"], H[f"geo_n{ng}_enc_a"] = hist(mi_g, K_M), hist(ai_g, K_A)
                g = dict(leaves=int(lc_g.n_leaves), tree_bits=int(tb), tree_ok=bool(ok),
                         tree_bits_check=tree_bits(gtrees[ng], bd), settings={})
                for gs, lab in GEO_LABELS.items():
                    key = f"n{ng} {lab}"
                    if key not in Xk:
                        continue
                    X = Xk[key]
                    if key in Tk:                                    # stored token indices (leaf-32 runs)
                        H[f"geo_n{ng}_{gs}_stored_m"], H[f"geo_n{ng}_{gs}_stored_a"] = hist(Tk[key][0], K_M), \
                            hist(Tk[key][1], K_A)
                        if gs == "enc":
                            g["enc_tokens_match_stored"] = float(((Tk[key][0] == mi_g) & (Tk[key][1] == ai_g)).mean())
                    sc = GRD.score(score_mesh, X, P, it.sbar, two_pt)
                    sc["chamfer"] = (None if sc["acc_all"] is None else 0.5 * (sc["acc_all"] + sc["comp"]))
                    g["settings"][gs] = sc
                    Xs[(ng, gs)] = X
                rec["geometry"][str(ng)] = g
                log(f"{name} {i}: geometry n{ng}: {lc_g.n_leaves} leaves, tree {tb / N:.3f} b/pt | " + " | ".join(
                    f"{gs} acc {v['acc']:.3f} comp {v['comp']:.3f} missed {100 * v['missed']:.2f}% ({v['n_samples']:,})"
                    for gs, v in g["settings"].items()))
            # opt-in --field-samples: the field errors on a seeded uniform subset of the decoded samples (the geometry
            # scores above and the re-derived patches use all of them)
            Xall = dict(Xs)
            if a.field_samples:
                rng = np.random.default_rng([a.seed, int(i)])
                for kx, X in list(Xs.items()):
                    if len(X) > a.field_samples:
                        Xs[kx] = X[np.sort(rng.choice(len(X), a.field_samples, replace=False))]
                rec["field_samples"] = int(a.field_samples)
            # truth at the decoded samples
            tree_P = cKDTree(P)
            aP, a_fb = vertex_areas(score_mesh, P, tree_P)          # the surface area each stored point stands for
            rec["area_weights"] = dict(rule="vertex areas of the truth triangulation (1/3 of the incident "
                                            "triangles); decoded samples: 1 / barycentric vertex area", fallback=a_fb)
            truth = {}
            for kx, X in Xs.items():
                dnn, j = tree_P.query(X, workers=-1)
                fc, bb = closest_bary(score_mesh, X)
                lin = (bb[:, :, None] * x[score_mesh.F[fc]]).sum(1)        # (n, F)
                Xp = (bb[:, :, None] * score_mesh.V[score_mesh.F[fc]]).sum(1)   # X's closest points on the truth
                truth[kx] = dict(nn=x[j], lin=lin, Xp=Xp, nn_dist=float(dnn.mean() / it.sbar),
                                 w=1.0 / np.maximum((bb * aP[score_mesh.F[fc]]).sum(1), 1e-300))   # stored density
            def rederived(var, X, tr, ng, gs):
                """X: the evaluation samples; the carriers come from ALL decoded samples Xall[(ng, gs)]."""
                from ariadne.joint.patch_cache import bbox
                XA = Xall[(ng, gs)]
                if var == "R" and len(XA) > a.r_max_points:
                    return dict(n_geo=ng, geo=gs, n_field=32, field="quant", variant=var, n_samples=len(X),
                                failed=f"skipped: {len(XA):,} decoded samples > --r-max-points {a.r_max_points:,}")
                if var == "R":
                    ci, v = np.arange(len(XA)), None
                else:
                    ci, v = thin_to(XA, N, it.sbar)
                C = XA[ci]
                lc_x = build_patch_cache(C, (32,), bd, md, kn, key=f"e2e_{name}_{i}")[(32, 0)]
                tx = TreeCoder(model, dev, C, lc_x, 32, bbox(C)[1], name)
                yx = codec.forward_fields(ds.fields, x[tree_P.query(C, workers=-1)[1]].astype(np.float32), axis=1)
                ci = np.arange(len(C))                       # yx is indexed by carrier
                qX, _ = tx.queries(X)
                qp, qpinfo = tx.queries(P)
                qxx, _ = tx.queries(tr["Xp"])
                row = dict(n_geo=ng, geo=gs, n_field=32, field="quant", variant=var, n_samples=len(X),
                           carriers=int(len(C)), thin_voxel=v, leaves=int(lc_x.n_leaves),
                           P_outside=qpinfo["outside"], err={}, at_P={})
                hm, ha = np.zeros(K_M, np.int64), np.zeros(K_A, np.int64)
                for f in fields:
                    k = fi_of[f]
                    zx, mx, ax, bx = tx.encode(tx.window(yx[ci, k], f))
                    hm += hist(mx, K_M)
                    ha += hist(ax, K_A)
                    pr = codec.inverse(f, tx.decode(zx, tx.window(yx[ci, k], f, qX)))
                    prp = codec.inverse(f, tx.decode(zx, tx.window(yx[ci, k], f, qxx)))
                    row["err"][f] = dict(nn=rel_sums(pr, tr["nn"][:, k]), lin=rel_sums(pr, tr["lin"][:, k]),
                                         proj=rel_sums(prp, tr["lin"][:, k]))
                    pp = codec.inverse(f, tx.decode(zx, tx.window(yx[ci, k], f, qp)))
                    row["at_P"][f] = rel_sums(pp, x[:, k])
                H[f"field{var}_n{ng}_{gs}_m"], H[f"field{var}_n{ng}_{gs}_a"] = hm, ha
                return row

            # ── fields ──────────────────────────────────────────────────────────────────────────────────────────────
            for nf in n_fld:
                lc_f = ds.cache("test", int(i), nf, 0)
                ftree = tree_sets(lc_f.center, lc_f.half, it.lo, it.ext, bd)
                ft = dict(leaves=int(lc_f.n_leaves), independent_bits=tree_bits(ftree, bd),
                          cond_bits={str(ng): tree_cond_bits(ftree, gtrees[ng], bd) for ng in n_geo})
                H[f"count_n{nf}"] = hist(lc_f.count, nf + 1)
                rec["field_trees"][str(nf)] = ft
                tc = TreeCoder(model, dev, P, lc_f, nf, it.ext, name)
                settings = ["quant"] + (["quant_opt"] if (coev is not None and nf == 32) else [])
                Z = {s: {} for s in settings}
                atP = {s: {} for s in settings}
                atPw = {s: {} for s in settings}                     # area-weighted (weight h_i^2)
                for f in fields:
                    k = fi_of[f]
                    w = tc.window(y[:, k], f)
                    z, mi, ai, b = tc.encode(w)
                    xt = x[tc.q_gidx, k]
                    pq = codec.inverse(f, tc.decode(z, b=b))
                    atP["quant"][f] = rel_sums(pq, xt)
                    atPw["quant"][f] = wrel_sums(pq, xt, aP[tc.q_gidx])
                    Z["quant"][f] = z
                    H.setdefault(f"field_n{nf}_quant_m", np.zeros(K_M, np.int64))
                    H.setdefault(f"field_n{nf}_quant_a", np.zeros(K_A, np.int64))
                    H[f"field_n{nf}_quant_m"] += hist(mi, K_M)
                    H[f"field_n{nf}_quant_a"] += hist(ai, K_A)
                    if "quant_opt" in settings:
                        to = time.time()
                        outs, toks, info = coev.batch(b)
                        mo, ao = toks["quant_opt"]
                        zo = torch.cat([coev.code_lat[mo], coev.amp_lat[ao][:, None]], 1)
                        po = codec.inverse(f, tc.decode(zo, b=b))
                        atP["quant_opt"][f] = rel_sums(po, xt)
                        atPw["quant_opt"][f] = wrel_sums(po, xt, aP[tc.q_gidx])
                        Z["quant_opt"][f] = zo
                        H.setdefault(f"field_n{nf}_quant_opt_m", np.zeros(K_M, np.int64))
                        H.setdefault(f"field_n{nf}_quant_opt_a", np.zeros(K_A, np.int64))
                        H[f"field_n{nf}_quant_opt_m"] += hist(mo.cpu().numpy(), K_M)
                        H[f"field_n{nf}_quant_opt_a"] += hist(ao.cpu().numpy(), K_A)
                        rec.setdefault("qopt_seconds", 0.0)
                        rec["qopt_seconds"] += time.time() - to
                rec["at_P"][str(nf)] = atP
                rec.setdefault("at_P_area", {})[str(nf)] = atPw
                for (ng, gs), X in Xs.items():
                    q, qinfo = tc.queries(X)
                    tr = truth[(ng, gs)]
                    qx, _ = tc.queries(tr["Xp"])                     # control: X's sampling on the TRUE surface
                    for s in settings:
                        row = dict(n_geo=ng, geo=gs, n_field=nf, field=s, variant="T", n_samples=len(X),
                                   outside=qinfo["outside"], nn_dist=tr["nn_dist"], err={})
                        for f in fields:
                            k = fi_of[f]
                            pr = codec.inverse(f, tc.decode(Z[s][f], tc.window(y[:, k], f, q)))
                            prp = codec.inverse(f, tc.decode(Z[s][f], tc.window(y[:, k], f, qx)))
                            row["err"][f] = dict(nn=rel_sums(pr, tr["nn"][:, k]), lin=rel_sums(pr, tr["lin"][:, k]),
                                                 floor=rel_sums(tr["lin"][:, k], tr["nn"][:, k]),
                                                 proj=rel_sums(prp, tr["lin"][:, k]),
                                                 lin_density=wrel_sums(pr, tr["lin"][:, k], tr["w"]))
                        rec["decoded"].append(row)
                    if nf == 32 and "T0" in variants:                # counts estimated from the decoded samples
                        cnt = np.bincount(qinfo["own"], minlength=tc.L) * (N / len(X))
                        logn = np.log(np.maximum(cnt, 1.0))
                        for var in ("T0", "T0e"):                    # T0e: the encoder uses the estimate too
                            row = dict(n_geo=ng, geo=gs, n_field=nf, field="quant", variant=var, n_samples=len(X),
                                       outside=qinfo["outside"], err={}, at_P={},
                                       count_ratio_median=float(np.median(np.maximum(cnt, 1.0) /
                                                                          np.maximum(tc.count, 1))))
                            hm, ha = np.zeros(K_M, np.int64), np.zeros(K_A, np.int64)
                            for f in fields:
                                k = fi_of[f]
                                if var == "T0":
                                    ze, bp = Z["quant"][f], None
                                else:
                                    ze, me, ae, bp = tc.encode(tc.window(y[:, k], f, logn=logn))
                                    hm += hist(me, K_M)
                                    ha += hist(ae, K_A)
                                pr = codec.inverse(f, tc.decode(ze, tc.window(y[:, k], f, q, logn=logn)))
                                row["err"][f] = dict(nn=rel_sums(pr, tr["nn"][:, k]), lin=rel_sums(pr, tr["lin"][:, k]))
                                pp = codec.inverse(f, tc.decode(ze, tc.window(y[:, k], f, logn=logn), b=bp))
                                row["at_P"][f] = rel_sums(pp, x[tc.q_gidx, k])
                            if var == "T0e":
                                H[f"fieldT0e_n{ng}_{gs}_m"], H[f"fieldT0e_n{ng}_{gs}_a"] = hm, ha
                            rec["decoded"].append(row)
                    for var in ([v for v in ("R", "Rm") if v in variants] if nf == 32 else []):
                        # re-derived patches on the decoded samples: R = every decoded sample a carrier (skipped
                        # above --r-max-points), Rm = the decoded samples thinned to about the stored point count
                        try:
                            rec["decoded"].append(rederived(var, X, tr, ng, gs))
                        except (RuntimeError, MemoryError) as e:             # torch.cuda.OutOfMemoryError included
                            torch.cuda.empty_cache()
                            rec["decoded"].append(dict(n_geo=ng, geo=gs, n_field=32, field="quant", variant=var,
                                                       n_samples=len(X), failed=str(e)[:300]))
                            log(f"{name} {i}: {var} n{ng} {gs} failed: {str(e)[:200]}")
                log(f"{name} {i}: fields n{nf}: {lc_f.n_leaves} leaves | at P " + " | ".join(
                    f"{s} {100 * np.mean([v[0] / v[1] for v in atP[s].values()]):.3f}%" for s in settings) +
                    f" | {time.time() - t0:.0f} s")
            rec["seconds"] = time.time() - t0
            np.savez_compressed(out / f"{name}_{i}.npz", **H)
            fj.write_text(json.dumps(rec, indent=1))
            log(f"{name} {i}: done in {rec['seconds']:.0f} s")
    log("done")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["compute", "report"])
    ap.add_argument("--runs", default="superwing:=0")
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--keep", default="", help="token_search.py --keep-dir outputs holding the decoded samples")
    ap.add_argument("--geo-nmax", default="64,32,16")
    ap.add_argument("--field-nmax", default="32,16,64")
    ap.add_argument("--variants", default="T,T0,R,Rm")
    ap.add_argument("--field-samples", type=int, default=0,
                    help="opt-in: field errors on a seeded uniform subset of at most this many decoded samples")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--r-max-points", type=int, default=2_000_000,
                    help="variant R: skipped when the decoded set is larger (memory)")
    ap.add_argument("--qopt", action="store_true", help="also the optimised field tokens (n_f = 32)")
    ap.add_argument("--no-grid-target", dest="grid_target", action="store_false",
                    help="SuperWing: geometry tokens of the stored points' field instead of the grid surface")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--render", default="", help="report: output dir (default --out)")
    ap.add_argument("--baselines", default="/path/to/scratch/ariadne/geometry_rd_public/baselines",
                    help="report: geometry_rd_public.py baselines outputs (classical codecs at Ariadne's accuracy)")
    ap.add_argument("--no-figure", action="store_true")
    ap.add_argument("--side-floats", type=int, default=0,
                    help="report, opt-in: count this many more fp32 numbers of side information per item in the "
                         "frame (8 Nov 2026 review: 3 = the geometry field's item mean and std and the median "
                         "point spacing that sets the extraction lattice)")
    ap.add_argument("--weighted", default="",
                    help="report: a light compute pass (--field-nmax 32 --variants T) whose area / density-weighted "
                         "errors are merged into records that lack them")
    ap.add_argument("--acc-all", action="store_true",
                    help="report, opt-in (12 Nov 2026, the paper): the geometry acc and the codecs' rate at the same "
                         "accuracy use the mean distance over every decoded vertex (acc_all), not the 3 s window's")
    a = ap.parse_args()
    if a.mode == "compute":
        compute(a)
    else:
        report(a)


ORDER = ["superwing", "drivaernet", "nasa_crm"]
DS_NAME = {"superwing": "SuperWing", "drivaernet": "DrivAerNet++", "nasa_crm": "NASA CRM"}
GEO_NAME = {"enc": "encoder", "opt": "optimised"}
FIELD_OF_GEO = {"enc": "quant", "opt": "quant_opt"}
GEO_OFFSET_ALL = []                                     # report: optimised - encoder geometry entropy, per dataset     # the end-to-end settings: both streams encoder / optimised
CODECS = ["G-PCC octree", "G-PCC + MLS", "G-PCC trisoup", "Draco"]


def pooled_mean(errs, key=None):
    """{field: [abs err, abs true]} summed over items -> (mean over fields of the pooled rel-L1 %, per field)."""
    pf = {f: 100.0 * (v[0] / v[1]) for f, v in errs.items()}
    return float(np.mean(list(pf.values()))), pf


def add_sums(acc, err, key=None):
    for f, v in err.items():
        v = v if key is None else v[key]
        s = acc.setdefault(f, [0.0, 0.0])
        s[0] += v[0]
        s[1] += v[1]
    return acc


def codec_rate_at(cv, metric, target):
    """Cheapest rate on a codec's operational curve whose metric reaches target (log-log interpolation between the
    neighbouring settings) -> (rate, reached). Not reached: the curve's top rate (a lower bound)."""
    pts = [(b, r[metric]) for b, r in cv if r.get(metric) is not None]
    if not pts:
        return None, False
    for k, (b, e) in enumerate(pts):
        if e <= target:
            if k == 0:
                return float(b), True
            b0, e0 = pts[k - 1]
            if e0 <= e:
                return float(b), True
            t = (np.log(e0) - np.log(target)) / (np.log(e0) - np.log(e))
            return float(np.exp(np.log(b0) + t * (np.log(b) - np.log(b0)))), True
    return float(pts[-1][0]), False


def merge_weighted(js, wj):
    """Opt-in report --weighted DIR: the area / density-weighted sums of a later light pass (compute --field-nmax 32
    --variants T, no --qopt) merged into a main record (the encoder-token rows), after checking that the unweighted
    sums of the two passes agree (same tokens, same decoded subset)."""
    a0, a1 = js["at_P"]["32"]["quant"], wj["at_P"]["32"]["quant"]
    dmax = 0.0
    for f in a0:                    # bf16 on another GPU type may flip a few tokens: agreement to 0.2 % required
        dmax = max(dmax, abs(a0[f][0] / a1[f][0] - 1.0))
        if not np.isclose(a0[f][0], a1[f][0], rtol=2e-3):
            raise SystemExit(f"{js['dataset']} {js['item']} {f}: the weighted pass differs ({a0[f]} vs {a1[f]})")
    js["at_P_area"] = {"32": {"quant": wj["at_P_area"]["32"]["quant"]}}
    key = lambda d: (d["variant"], d["n_geo"], d["geo"], d["n_field"], d["field"])     # noqa: E731
    wrows = {key(d): d for d in wj["decoded"]}
    for d in js["decoded"]:
        w = wrows.get(key(d))
        if w is None or "failed" in d:
            continue
        for f, e in d["err"].items():
            dmax = max(dmax, abs(e["lin"][0] / w["err"][f]["lin"][0] - 1.0))
            if not np.isclose(e["lin"][0], w["err"][f]["lin"][0], rtol=2e-3):
                raise SystemExit(f"{js['dataset']} {js['item']} {key(d)} {f}: the weighted pass differs")
            e["lin_density"] = w["err"][f]["lin_density"]
    js["weighted_pass_max_rel_diff"] = dmax
    return dmax


def report(a):
    GRD = load_module("geometry_rd_public", HERE / "geometry_rd_public.py")
    out = Path(a.out)
    render = Path(a.render) if a.render else out
    render.mkdir(parents=True, exist_ok=True)
    recs = {}
    wdir = Path(a.weighted) if a.weighted else None
    merged = []
    for f in sorted(out.glob("*.json")):
        js = json.loads(f.read_text())
        if wdir is not None and (wdir / f.name).exists():         # the light pass overrides any weights here
            merged.append(merge_weighted(js, json.loads((wdir / f.name).read_text())))
        recs.setdefault(js["dataset"], []).append((js, np.load(f.with_suffix(".npz"))))
    if merged:
        log(f"weighted errors merged from {wdir} for {len(merged)} items; the unweighted sums of the two passes "
            f"agree to {100 * max(merged):.3f} %")
    base = {}
    if a.baselines:
        for f in sorted(Path(a.baselines).glob("*.json")):
            js = json.loads(f.read_text())
            base[(js["dataset"], int(js["item"]))] = js
    if a.acc_all:                 # opt-in (12 Nov 2026, the paper): acc = mean over EVERY decoded vertex, both sides
        for js in base.values():
            GRD.acc_all_as_acc(js["rows"])
        for lst in recs.values():
            for js, _ in lst:
                for g in js["geometry"].values():
                    GRD.acc_all_as_acc(g["settings"].values())
    summary = dict(created=time.strftime("%Y-%m-%dT%H:%M:%S"), checkpoint=CKPT, datasets={})
    md_all = []
    for name in [n for n in ORDER if n in recs]:
        R = sorted(recs[name], key=lambda r: r[0]["item"])
        js0 = R[0][0]
        items = [r[0]["item"] for r in R]
        Ntot = float(sum(r[0]["n_points"] for r in R))
        F = js0["n_fields"]
        raw = js0["raw_bits_per_point"]
        n_geo = sorted({int(k) for r in R for k in r[0]["geometry"]}, reverse=True)
        n_fld = sorted({int(k) for r in R for k in r[0]["field_trees"]})

        def hsum(key):
            if not all(key in r[1] for r in R):
                return None
            return sum(r[1][key] for r in R)

        def H(prefix):
            m, a_ = hsum(prefix + "_m"), hsum(prefix + "_a")
            return None if m is None else entropy_bits(m) + entropy_bits(a_)
        def H_sub(prefix, sub):
            m = sum(r[1][prefix + "_m"] for r in sub)
            return entropy_bits(m) + entropy_bits(sum(r[1][prefix + "_a"] for r in sub))
        Hg, offs = {}, {}
        for ng in n_geo:
            Hg[(ng, "enc")] = H(f"geo_n{ng}_enc")
            Hg[(ng, "enc_stored")] = H(f"geo_n{ng}_enc_stored")
            sub = [r for r in R if f"geo_n{ng}_opt_stored_m" in r[1]]
            if sub:                       # the optimised tokens' extra entropy, on the items that stored them
                offs[ng] = (H_sub(f"geo_n{ng}_opt_stored", sub) - H_sub(f"geo_n{ng}_enc", sub), len(sub))
        for ng in n_geo:
            ho = H(f"geo_n{ng}_opt_stored")
            if ho is not None:
                Hg[(ng, "opt")], Hg[(ng, "opt_measured")] = ho, "measured"
            else:                         # estimated: the encoder tokens' entropy + the measured offset
                o = offs.get(ng) or (offs.get(32) if offs else None)
                o = o if o is not None else (GEO_OFFSET_ALL[0] if GEO_OFFSET_ALL else (0.0, 0))
                Hg[(ng, "opt")] = Hg[(ng, "enc")] + o[0]
                Hg[(ng, "opt_measured")] = f"estimated: encoder + {o[0]:.2f} (offset on {o[1]} items)"
        if offs:
            GEO_OFFSET_ALL.append(offs.get(32) or next(iter(offs.values())))
        Hf = {(nf, s): H(f"field_n{nf}_{s}") for nf in n_fld for s in ("quant", "quant_opt")}
        Hc = {nf: entropy_bits(hsum(f"count_n{nf}")[1:]) for nf in n_fld}
        ent = dict(geometry={f"n{ng} {gs}": Hg[(ng, gs)] for ng in n_geo for gs in ("enc", "opt")},
                   geometry_opt_measured={f"n{ng}": Hg[(ng, "opt_measured")] for ng in n_geo},
                   geometry_enc_from_stored_tokens={f"n{ng}": Hg[(ng, "enc_stored")] for ng in n_geo},
                   fields={f"n{nf} {s}": v for (nf, s), v in Hf.items() if v is not None},
                   counts={f"n{nf}": Hc[nf] for nf in n_fld})

        def bits(variant, ng, gs, nf, fs):
            """Pooled bits per stored point of each stream component (nominal, entropy-coded)."""
            c = dict(frame=0.0, geo_tree=0.0, geo_tokens=0.0, field_tree=0.0, counts=0.0, field_tokens=0.0)
            ce = dict(c)
            for js, _ in R:
                g = js["geometry"][str(ng)]
                c["frame"] += FRAME_BITS + 32 * a.side_floats     # opt-in: further fp32 side numbers per item
                c["geo_tree"] += g["tree_bits"]
                c["geo_tokens"] += TOKEN_BITS * g["leaves"]
                ce["geo_tokens"] += Hg[(ng, gs)] * g["leaves"]
                if variant in ("R", "Rm"):
                    row = [d for d in js["decoded"] if d["variant"] == variant and d["n_geo"] == ng
                           and d["geo"] == gs][0]
                    Lf = row["leaves"]
                    hf = H(f"field{variant}_n{ng}_{gs}")
                    if variant == "Rm":
                        c["counts"] += 32                    # the thinning voxel size
                        ce["counts"] += 32
                else:
                    ft = js["field_trees"][str(nf)]
                    Lf = ft["leaves"]
                    c["field_tree"] += min(ft["cond_bits"][str(ng)][0], ft["independent_bits"])
                    if variant == "T":
                        c["counts"] += Lf * math.log2(nf)
                        ce["counts"] += Lf * Hc[nf]
                    else:
                        c["counts"] += N_BITS
                        ce["counts"] += N_BITS
                    hf = H(f"fieldT0e_n{ng}_{gs}") if variant == "T0e" else Hf[(nf, fs)]
                c["field_tokens"] += TOKEN_BITS * F * Lf
                ce["field_tokens"] += hf * F * Lf
            for k in ("frame", "geo_tree", "field_tree") + (("counts",) if variant in ("T0", "T0e") else ()):
                ce[k] = c[k]
            c = {k: v / Ntot for k, v in c.items()}
            ce = {k: v / Ntot for k, v in ce.items()}
            c["total"], ce["total"] = sum(c.values()), sum(ce.values())
            return c, ce

        def geo_err(ng, gs):
            keys = ("acc", "comp", "missed", "stray", "chamfer", "thin", "n_samples")
            vals = {k: [js["geometry"][str(ng)]["settings"][gs].get(k) for js, _ in R] for k in keys}
            return {k: (float(np.mean([x for x in v if x is not None])) if any(x is not None for x in v) else None)
                    for k, v in vals.items()}

        def field_err(variant, ng, gs, nf, fs):
            atP, atPa, dec = {}, {}, {k: {} for k in ("nn", "lin", "floor", "proj", "lin_density")}
            has_area = variant == "T" and all(str(nf) in js.get("at_P_area", {}) and
                                              fs in js["at_P_area"][str(nf)] for js, _ in R)
            samples, outside = 0, []
            for js, _ in R:
                rows = [d for d in js["decoded"] if d["variant"] == variant and d["n_geo"] == ng and d["geo"] == gs
                        and d["n_field"] == nf and d["field"] == fs]
                if not rows or "failed" in rows[0]:
                    return None
                d = rows[0]
                add_sums(atP, js["at_P"][str(nf)][fs] if variant == "T" else d["at_P"])
                if has_area:
                    add_sums(atPa, js["at_P_area"][str(nf)][fs])
                for k in dec:
                    if all(k in v for v in d["err"].values()):
                        add_sums(dec[k], d["err"], k)
                    else:
                        dec[k] = None
                samples += d["n_samples"]
                outside.append(d.get("outside", d.get("P_outside", 0.0)))
            o = dict(at_P=pooled_mean(atP)[0], at_P_fields=pooled_mean(atP)[1], samples_per_point=samples / Ntot,
                     outside=float(np.mean(outside)))
            if has_area:
                o["at_P_area"], o["at_P_area_fields"] = pooled_mean(atPa)
            for k, v in dec.items():
                if v:
                    o[f"decoded_{k}"], o[f"decoded_{k}_fields"] = pooled_mean(v)
            return o

        def codec_ref(ng, gs, metric):
            """The strongest classical codec's bits per point at Ariadne's geometry metric (per item) -> pooled."""
            tot, reached, n_ok = 0.0, True, 0
            for js, _ in R:
                b = base.get((name, js["item"]))
                if b is None:
                    return None
                target = js["geometry"][str(ng)]["settings"][gs][metric]
                best, best_ok = None, False
                for m in CODECS:
                    cv = GRD.op_curve([r for r in b["rows"] if r["method"] == m])
                    for _, r in cv:
                        r["chamfer"] = GRD.chamfer(r)
                    rate, ok = codec_rate_at(cv, metric, target)
                    if rate is None:
                        continue
                    if ok and (not best_ok or rate < best):
                        best, best_ok = rate, True
                    elif not best_ok and (best is None or rate > best):
                        best = rate                      # none reached: the largest top rate (a lower bound)
                tot += best * js["n_points"]
                reached &= best_ok
                n_ok += int(best_ok)
            return dict(bits_per_point=tot / Ntot, reached_all=bool(reached), items_reached=n_ok)

        configs = []
        for ng in n_geo:
            for gs in ("enc", "opt"):
                configs.append(("T", ng, gs, 32, FIELD_OF_GEO[gs]))
        for ng in n_geo:
            for nf in n_fld:
                if nf != 32:
                    configs.append(("T", ng, "enc", nf, "quant"))
            for v in ("T0", "T0e", "R", "Rm"):
                configs.append((v, ng, "enc", 32, "quant"))
        rows = []
        for cfgk in configs:
            fe = field_err(*cfgk)
            if fe is None:
                continue
            bn, be = bits(*cfgk)
            v, ng, gs, nf, fs = cfgk
            rows.append(dict(variant=v, n_geo=ng, geo=gs, n_field=nf, field=fs, bits=bn, bits_ec=be,
                             ratio=raw / bn["total"], ratio_ec=raw / be["total"], geometry=geo_err(ng, gs),
                             fields=fe, codec_at_acc=codec_ref(ng, gs, "acc") if v == "T" and nf == 32 else None,
                             codec_at_chamfer=codec_ref(ng, gs, "chamfer") if v == "T" and nf == 32 else None))
            ca = rows[-1]["codec_at_acc"]
            if ca is not None:                       # the classical codec's geometry + Ariadne's field tokens (n32);
                tot = ca["bits_per_point"] + bn["field_tokens"]   # its decoded points ~ the stored ones: no tree / counts
                rows[-1]["codec_end_to_end"] = dict(bits_per_point=tot, ratio=raw / tot, reached_all=ca["reached_all"])
        # references: fp32 everything; fp32 coordinates + the field tokens (the paper's ratio (b))
        tok32 = sum(TOKEN_BITS * F * js["field_trees"]["32"]["leaves"] for js, _ in R) / Ntot
        tok32_ec = Hf[(32, "quant")] * tok32 / TOKEN_BITS
        refs = dict(raw=raw, fp32_coords_plus_tokens=96.0 + tok32, fp32_coords_plus_tokens_ec=96.0 + tok32_ec,
                    fields_only_tokens=tok32, fields_only_tokens_ec=tok32_ec)
        atP_std = {}
        for js, _ in R:
            add_sums(atP_std, js["at_P"]["32"]["quant"])
        for r in rows:
            r["saved_percent"] = 100.0 * (1.0 - 1.0 / r["ratio"])
        head = {}
        for r in rows:
            if r["variant"] == "T" and r["n_field"] == 32:
                head[f"leaf{r['n_geo']} {GEO_NAME[r['geo']]}"] = dict(
                    bits_per_point=r["bits"]["total"], bits_per_point_ec=r["bits_ec"]["total"], ratio=r["ratio"],
                    ratio_ec=r["ratio_ec"], saved_percent=r["saved_percent"], geometry_bits=r["bits"]["geo_tree"]
                    + r["bits"]["geo_tokens"], field_bits=r["bits"]["field_tokens"], side_bits=r["bits"]["field_tree"]
                    + r["bits"]["counts"] + r["bits"]["frame"], acc=r["geometry"]["acc"],
                    chamfer=r["geometry"]["chamfer"], field_err_stored=r["fields"]["at_P"],
                    field_err_decoded_lin=r["fields"].get("decoded_lin"),
                    field_err_decoded_nn=r["fields"].get("decoded_nn"), nn_floor=r["fields"].get("decoded_floor"),
                    field_err_true_surface=r["fields"].get("decoded_proj"),
                    field_err_stored_area_weighted=r["fields"].get("at_P_area"),
                    field_err_decoded_density_weighted=r["fields"].get("decoded_lin_density"),
                    codec_bits_same_acc=(r["codec_at_acc"] or {}).get("bits_per_point"),
                    codec_reached=(r["codec_at_acc"] or {}).get("reached_all"),
                    codec_bits_same_chamfer=(r["codec_at_chamfer"] or {}).get("bits_per_point"))
        summary["datasets"][name] = dict(items=items, n_items=len(items), points_per_item=Ntot / len(items),
                                         headline=head,
                                         fields=js0["fields"], truth=js0["truth"], geometry_field=js0["geo_field"],
                                         references=refs, entropy_bits_per_token=ent, rows=rows,
                                         field_error_at_P_standard=pooled_mean(atP_std)[0])
        md_all.append((name, rows, refs, ent))
    (render / "summary.json").write_text(json.dumps(summary, indent=1))
    write_tables(render, summary)
    if not a.no_figure:
        figure(render, summary)
    log(f"report -> {render}")


def fmt(v, p=2, none="–"):
    return none if v is None else f"{v:.{p}f}"


def write_tables(render, summary):
    VAR = {"T": "patches of the stored points (tree + counts sent)", "T0": "T, counts estimated by the decoder",
           "T0e": "T0, encoder uses the estimate too", "R": "patches re-derived on the decoded surface",
           "Rm": "R, carriers thinned to the stored point count"}
    main = ["| dataset | geometry leaf | tokens | geometry b/pt (tree + tokens) | field side info b/pt (tree + counts) | "
            "field tokens b/pt | total b/pt | ratio vs fp32 | entropy-coded b/pt | ratio | geometry acc (s) | "
            "Chamfer (s) | field error at stored points % | at decoded surface % (linear truth) | (nearest-point "
            "truth) | truth transfer floor % | stored points, area-weighted % | decoded surface, stored-density-weighted % | strongest classical geometry codec, b/pt: same accuracy / same Chamfer | "
            "end to end with that codec's geometry (same accuracy), b/pt (ratio) |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    var = ["| dataset | geometry leaf | field patches | field n_max | total b/pt | ratio | entropy-coded ratio | field "
           "tokens b/pt | field error at stored points % | at decoded surface % (linear) | (nearest) | same tokens at "
           "the decoded samples' true-surface points % |", "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    refs_md = ["| dataset | items | points / item | fields | raw fp32 b/pt | fp32 coordinates + field tokens b/pt "
               "(ratio) | field tokens only b/pt | entropy b/token: fields n32 / geometry n64, n32, n16 / counts n32 |",
               "|---|---:|---:|---:|---:|---:|---:|---|"]
    for name, d in summary["datasets"].items():
        rf, ent = d["references"], d["entropy_bits_per_token"]
        g = ent["geometry"]
        refs_md.append(f"| {DS_NAME[name]} | {d['n_items']} | {d['points_per_item']:,.0f} | {len(d['fields'])} | "
                       f"{rf['raw']:.0f} | {rf['fp32_coords_plus_tokens']:.1f} ({rf['raw'] / rf['fp32_coords_plus_tokens']:.2f}x)"
                       f" | {rf['fields_only_tokens']:.2f} | {fmt(ent['fields'].get('n32 quant'))} / "
                       + ", ".join(fmt(g.get(f'n{ng} enc')) for ng in (64, 32, 16)) +
                       f" / {fmt(ent['counts'].get('n32'))} |")
        for r in d["rows"]:
            b, be, ge, fe = r["bits"], r["bits_ec"], r["geometry"], r["fields"]
            if r["variant"] == "T" and r["n_field"] == 32:
                def cstr(ca):
                    return "–" if ca is None else (f"{ca['bits_per_point']:.2f}" if ca["reached_all"] else
                                                    f"> {ca['bits_per_point']:.2f} ({ca['items_reached']}/{d['n_items']})")
                ca = r["codec_at_acc"]
                cas = f"{cstr(ca)} / {cstr(r['codec_at_chamfer'])}"
                ce = r.get("codec_end_to_end")
                ces = "–" if ce is None else (("" if ce["reached_all"] else "> ") + f"{ce['bits_per_point']:.2f} "
                                              f"({'' if ce['reached_all'] else '< '}{ce['ratio']:.1f}x)")
                main.append(f"| {DS_NAME[name]} | {r['n_geo']} | {GEO_NAME[r['geo']]} | "
                            f"{b['geo_tree'] + b['geo_tokens']:.2f} ({b['geo_tree']:.2f} + {b['geo_tokens']:.2f}) | "
                            f"{b['field_tree'] + b['counts']:.2f} ({b['field_tree']:.2f} + {b['counts']:.2f}) | "
                            f"{b['field_tokens']:.2f} | {b['total']:.2f} | {r['ratio']:.1f}x | {be['total']:.2f} | "
                            f"{r['ratio_ec']:.1f}x | {fmt(ge['acc'], 3)} | {fmt(ge['chamfer'], 3)} | "
                            f"{fe['at_P']:.2f} | {fmt(fe.get('decoded_lin'))} | {fmt(fe.get('decoded_nn'))} | "
                            f"{fmt(fe.get('decoded_floor'))} | {fmt(fe.get('at_P_area'))} | "
                            f"{fmt(fe.get('decoded_lin_density'))} | {cas} | {ces} |")
            var.append(f"| {DS_NAME[name]} | {r['n_geo']} | {r['variant']}: {VAR[r['variant']]}"
                       f"{'' if r['geo'] == 'enc' else ' (optimised tokens)'} | {r['n_field']} | {b['total']:.2f} | "
                       f"{r['ratio']:.1f}x | {r['ratio_ec']:.1f}x | {b['field_tokens']:.2f} | {fe['at_P']:.2f} | "
                       f"{fmt(fe.get('decoded_lin'))} | {fmt(fe.get('decoded_nn'))} | {fmt(fe.get('decoded_proj'))} |")
    (render / "table.md").write_text("\n".join(main) + "\n")
    (render / "table_variants.md").write_text("\n".join(var) + "\n")
    (render / "table_references.md").write_text("\n".join(refs_md) + "\n")
    # compact paper table: one row per geometry leaf (fields n32); errors as encoder / optimised tokens (same bits)
    tex = [r"\begin{tabular}{llrrrrrccc}", r"\toprule",
           r" & & \multicolumn{3}{c}{bits per point} & \multicolumn{2}{c}{ratio vs.\ fp32} & geometry & "
           r"\multicolumn{2}{c}{field error (\%)} \\ \cmidrule(lr){3-5}\cmidrule(lr){6-7}\cmidrule(lr){9-10}",
           r"dataset & leaf & geometry & fields & total & nominal & entropy-coded & acc.\ ($s$) & stored points & "
           r"decoded surface \\", r"\midrule"]
    for name, d in summary["datasets"].items():
        rs = {(r["n_geo"], r["geo"]): r for r in d["rows"] if r["variant"] == "T" and r["n_field"] == 32}
        first = True
        for ng in sorted({k[0] for k in rs}, reverse=True):
            e, o = rs.get((ng, "enc")), rs.get((ng, "opt"))
            if e is None:
                continue
            b = e["bits"]
            pair = lambda f: f"{f(e)} / {f(o)}" if o is not None else f(e)          # noqa: E731
            tex.append(f"{DS_NAME[name] if first else ''} & {ng} & {b['geo_tree'] + b['geo_tokens']:.2f} & "
                       f"{b['field_tree'] + b['counts'] + b['field_tokens'] + b['frame']:.2f} & {b['total']:.2f} & "
                       f"{e['ratio']:.1f}$\\times$ & {e['ratio_ec']:.1f}$\\times$ & "
                       f"{pair(lambda r: fmt(r['geometry']['acc'], 3))} & {pair(lambda r: fmt(r['fields']['at_P']))} & "
                       f"{pair(lambda r: fmt(r['fields'].get('decoded_lin')))} \\\\")
            first = False
        rf = d["references"]
        tex.append(f" & \\multicolumn{{4}}{{l}}{{\\footnotesize fp32 points + field tokens: "
                   f"{rf['fp32_coords_plus_tokens']:.1f}}} & {rf['raw'] / rf['fp32_coords_plus_tokens']:.1f}$\\times$ "
                   f"& & & & \\\\")
        tex.append(r"\midrule")
    tex[-1] = r"\bottomrule"
    tex.append(r"\end{tabular}")
    (render / "table.tex").write_text("\n".join(tex) + "\n")


def figure(render, summary):
    """Bits per stored point: (a) raw fp32 vs fp32 coordinates + field tokens vs Ariadne end to end (geometry leaf
    32, encoder tokens); (b) the end-to-end stream's composition at geometry leaf 64 / 32 / 16."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    INK, INK2, GRID, AXIS = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
    C = dict(fields="#2a78d6", geo="#eb6834", gtree="#1baf7a", side="#eda100")    # validated adjacent order
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 7})
    names = list(summary["datasets"])
    H_ = 0.62
    hgt = 1.15 + 0.66 * len(names)
    fig = plt.figure(figsize=(6.5, hgt))
    b0, top = 0.42 / hgt, 1.0 - 0.52 / hgt
    ax1 = fig.add_axes([0.205, b0, 0.37, top - b0])
    ax2 = fig.add_axes([0.70, b0, 0.255, top - b0])

    def seg(ax, y, parts):
        x0 = 0.0
        for v, c in parts:
            if v > 0:
                ax.barh(y, v, left=x0, height=H_, color=c, edgecolor="white", linewidth=0.6)
            x0 += v
        return x0

    def ariadne_parts(b):
        return [(b["field_tokens"], C["fields"]), (b["geo_tokens"], C["geo"]), (b["geo_tree"], C["gtree"]),
                (b["field_tree"] + b["counts"] + b["frame"], C["side"])]

    def row(d, ng):
        r = [r for r in d["rows"] if r["variant"] == "T" and r["n_field"] == 32 and r["n_geo"] == ng
             and r["geo"] == "enc"]
        return r[0] if r else None

    def groups(ax, specs, xpad):
        yt, yl, y = [], [], 0.0
        for name, bars in specs:
            ax.text(-0.03, y - 0.62, DS_NAME[name], transform=ax.get_yaxis_transform(), ha="right", va="center",
                    fontsize=7, color=INK, fontweight="bold")
            for lab, parts, note in bars:
                tot = seg(ax, y, parts)
                ax.text(tot + xpad, y, note, va="center", fontsize=6.3, color=INK)
                yt.append(y)
                yl.append(lab)
                y += 0.8
            y += 0.65
        ax.set_yticks(yt, yl, fontsize=6.5, color=INK2)
        ax.set_ylim(y - 0.65 - 0.4, -1.05)
    specs = []
    for name in names:
        d = summary["datasets"][name]
        rf = d["references"]
        bars = [("fp32 points + fp32 fields", [(rf["raw"] - 96.0, C["fields"]), (96.0, C["geo"])], f"{rf['raw']:.0f}"),
                ("fp32 points + field tokens", [(rf["fields_only_tokens"], C["fields"]), (96.0, C["geo"])],
                 f"{rf['fp32_coords_plus_tokens']:.0f}  ({rf['raw'] / rf['fp32_coords_plus_tokens']:.1f}×)")]
        r = row(d, 32)
        if r is not None:
            bars.append(("Ariadne: geometry + fields", ariadne_parts(r["bits"]),
                         f"{r['bits']['total']:.1f}  ({r['ratio']:.0f}×)"))
        specs.append((name, bars))
    groups(ax1, specs, 4.0)
    ax1.set_xlim(0, 262)
    ax1.set_title("(a) one sample, fp32 vs. tokens (geometry leaf 32)", fontsize=7.2, color=INK, loc="left", x=-0.02)
    specs = []
    xmax = 0.0
    for name in names:
        d = summary["datasets"][name]
        bars = []
        for ng in (64, 32, 16):
            r = row(d, ng)
            if r is None:
                continue
            xmax = max(xmax, r["bits"]["total"])
            bars.append((f"geometry leaf {ng}", ariadne_parts(r["bits"]),
                         f"{r['ratio']:.0f}×  acc {r['geometry']['acc']:.3f} s"))
        specs.append((name, bars))
    groups(ax2, specs, 0.25)
    ax2.set_xlim(0, xmax * 1.75)
    ax2.set_title("(b) Ariadne's stream", fontsize=7.2, color=INK, loc="left", x=-0.02)
    for ax in (ax1, ax2):
        ax.grid(True, axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", labelsize=6.5, colors=INK2, color=AXIS)
        ax.set_xlabel("bits per stored point", fontsize=6.8, color=INK2, labelpad=2)
    hand = [Patch(color=C["fields"], label="fields"), Patch(color=C["geo"], label="geometry (points / level-set tokens)"),
            Patch(color=C["gtree"], label="geometry octree"), Patch(color=C["side"], label="field tree + counts + frame")]
    fig.legend(handles=hand, loc="upper center", ncol=4, frameon=False, fontsize=6.4, bbox_to_anchor=(0.53, 1.0),
               handlelength=1.1, columnspacing=1.2, handletextpad=0.4)
    for ext in ("png", "pdf"):
        fig.savefig(render / f"end_to_end_bits.{ext}", dpi=300)
    plt.close(fig)

if __name__ == "__main__":
    main()
