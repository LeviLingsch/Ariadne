#!/usr/bin/env python
"""Zero-training simulation of ADAPTIVE REFINEMENT for the quantized patch GNN tokenizer
(PatchGNNTokenizer, learned mode, 23.08 bits/token) on CEU Cone: is an error- or
gradient-driven partition worth building, compared with a uniform n_max?

Why no training is needed
  The Cone patch-size sweep (PatchTok_cone_n{32,64,128,256,512}, plus PatchTok_cone at
  n_max 16) uses base_div 10 over the same bounding box, and build_cells splits a cell iff it
  holds more than n_max points. So tree(16) refines tree(32) refines ... tree(512): every leaf
  at a coarser level is a union of leaves at every finer level. This script CHECKS that on
  every evaluated item and every pair of levels (all points of a finer leaf share one coarser
  leaf, and the finer box lies inside the coarser box). With a patch-LOCAL decoder a leaf's
  error depends only on its own points, so any partition mixing leaves from different levels
  is scored exactly by summing cached per-leaf errors.

Stage 1 (GPU, cached as npz under <out>/cache; skipped for files that already exist)
  For each test item, level a in {512,256,128,64,32,16} and field: reconstruct_item (the same
  path as scripts/eval_tok_pointclouds.py) and per-leaf sum|recon - truth| in physical units,
  for two model families: the per-level models (level a decoded by the model trained at
  n_max a; PatchTok_cone at 16) and the n_max-16 model at every level (zero-shot, a proxy for
  one multi-scale model); plus model-free leaf geometry and gradient indicators.
  Chunk = max(16, 4e6 // n_max^2) leaves per forward because the encoder is dense O(n^2).

Stage 2 (CPU, instant from the cache; --analysis-only re-runs just this)
  Distortion D = sum over fields of sum|err_f| / sum|truth_f| (so fields are comparable),
  plotted as mean rel-L1 % = 100 D / n_fields.
  Hierarchy: nodes = DISTINCT BOXES. A box that is a leaf at several consecutive levels (a
  single-child "relabel" chain) is ONE node; its children are the distinct boxes it splits
  into at the next level where it is not a leaf. So every move is a real split (>= 2 children).
  Model sets (which cached error a box gets):
    perlevel         per-level models, FIXED rule: a box is decoded by the finest level whose
                     tree has it as a leaf (the model whose n_max range matches its point count).
                     The decoder derives this from the mesh, so no bits. Geometry-only result.
    perlevel_coarsest  the same with the COARSEST level that has the box as a leaf (also free).
    perlevel_oracle  per-level models, the best model per box (oracle), charged
                     log2(#levels at which the box is a leaf) model-choice bits per leaf.
                     This is per-leaf MODEL SELECTION on top of partitioning.
    zeroshot16       the n_max-16 model on every box. Geometry-only result.
  Rate = tokens + side information in token-equivalents (bits / 23.08), used on every x-axis,
  in tokens-to-reach, the vs-uniform ratios and inside the rate-aware optimisers. Side info is
  the length of a decodable code, given the mesh and the level set: a DFS over the collapsed
  hierarchy from the n512 boxes (implied by the mesh) with 1 split/stop flag per REACHED box
  that has children (boxes with <= 16 points are forced stops; quadtree cells that are a leaf
  at no level are forced splits and cost nothing), plus the model-choice bits in the oracle set.
  Uniform partitions are implied by n_max: 0 side bits. At the reported target states the
  looser plain-quadtree flag code (every internal quadtree cell below the n512 partition plus a
  stop flag per leaf with > 16 points) is also given, for comparison.
  Strategies, from the n512 boxes to the n16 boxes:
    uniform   the fixed-n_max partitions (the real single-model systems)
    greedy    largest (D_box - D_children) / (rate increase) first
    maxerr    largest D_box first                               (the user's rule as stated)
    grad_h    largest h_box * sum_{p in box} |grad f|(p) first  (a priori, no model)
    grad_A    largest integral_box |grad f| dA first            (a priori, no model)
              |grad f| = sum over fields of |least-squares kNN gradient| of the z-scored
              (training-statistics) field; dA = point area pi r_k^2 / k from the kNN radius.
    thrD      threshold: split every box whose D contribution > tau (top-down fixed point)
    thrG      threshold: split every box whose gain per rate (greedy's value) > lambda
    bfos      reference, not a strategy: the nested optimal prunings (generalized BFOS / CART
              weakest link) on (rate, D). Optimal at the vertices of the lower convex hull of
              all prunings; this is CERTIFIED against an exact Lagrangian tree DP
              (min(D + lambda R, sum J_children)) and the max relative gap is reported.
  Per item (per-item normalisation) and POOLED over items (every leaf's error divided by the
  pooled per-field truth; the heap runs over all items' boxes jointly, so the adaptive
  strategies may also move tokens between items; rates are averaged per item).
  Reported: rate to reach target errors (flagged ill-conditioned when the target is within 5%
  of a curve's minimum) AND error at fixed budgets (the uniform levels' token counts).

Caveats (also written into summary.json)
  * The per-level models are each trained at their own n_max; a real system would use ONE
    multi-scale model, hence the zero-shot n16 set. Intermediate/missing checkpoints are
    labelled on every figure.
  * Leaf errors come from the patch-LOCAL decoder. With a context/seam decoder a leaf's error
    depends on its neighbours and the additivity used here no longer holds exactly.
  * greedy / maxerr / thr* need the per-leaf error, i.e. the encoder decodes each candidate
    box at every level (an encoder-side cost, no extra bits); grad_* need nothing but the input.

Usage (from the repo root, GPU node):
  python scripts/sim_adaptive_refinement.py --out renders/adaptive_refinement_sim --require-final
  python scripts/sim_adaptive_refinement.py --out renders/adaptive_refinement_sim --analysis-only
"""
from __future__ import annotations

import argparse
import heapq
import json
import textwrap
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import torch
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from scipy.spatial import cKDTree

from ariadne.dataloader.pointcloud_patches import build_cells, field_stats, make_source, reconstruct_item
from ariadne.model.patch_gnn_ae import PatchGNNTokenizer

REPO = Path(__file__).resolve().parents[1]
AE = Path("/path/to/home/ariadne/AE")
LEVELS = (512, 256, 128, 64, 32, 16)
BASE_DIV = 10
MAX_DEPTH = 12
BITS_PER_TOKEN = 23.08
REF_JSON = REPO / "renders/tok_pointclouds/tok_pointclouds_cone.json"
WINDOWS = (("wake", (-4.0, 12.0, -5.0, 5.0)), ("near body", (-1.5, 3.0, -1.5, 1.5)))
TARGETS = (1.0, 1.5, 2.0, 3.0)
ILL_COND = 1.05                      # target <= ILL_COND * curve minimum -> flagged ill-conditioned
FAMILIES = ("perlevel", "zeroshot16")
SETS = {"perlevel": "per-level models, box -> finest level that has it as a leaf (fixed rule, no model bits)",
        "perlevel_coarsest": "per-level models, box -> coarsest level that has it as a leaf (fixed rule, no model bits)",
        "perlevel_oracle": "per-level models, best model per box (oracle; log2(#levels) model bits per leaf charged)",
        "zeroshot16": "n_max-16 model at every level (zero-shot)"}
FAMILY = {"perlevel": "perlevel", "perlevel_coarsest": "perlevel", "perlevel_oracle": "perlevel",
          "zeroshot16": "zeroshot16"}
RULE = {"perlevel": "finest", "perlevel_coarsest": "coarsest", "perlevel_oracle": "oracle", "zeroshot16": "finest"}
STRATS = {"greedy": "greedy marginal gain  dD/d(rate)",
          "maxerr": "max error first",
          "grad_h": "gradient: h * sum|grad f|  (a priori)",
          "grad_A": "gradient: integral |grad f| dA  (a priori)",
          "thrD": "threshold: split while box D > tau",
          "thrG": "threshold: split while gain/rate > lambda",
          "bfos": "optimal nested pruning (BFOS, DP-certified hull)"}
HEAP_STRATS = ("greedy", "maxerr", "grad_h", "grad_A")
CURVE_STRATS = HEAP_STRATS + ("bfos",)
# reference categorical palette (dataviz skill), fixed order; uniform in ink
COL = {"greedy": "#2a78d6", "maxerr": "#eb6834", "grad_h": "#1baf7a", "grad_A": "#eda100",
       "thrD": "#e87ba4", "thrG": "#008300", "bfos": "#4a3aa7", "uniform": "#0b0b0b", "oracle_uni": "#8a8984"}
INK2 = "#52514e"


def ckpt_name(family, a):
    return "PatchTok_cone" if (family == "zeroshot16" or a == 16) else f"PatchTok_cone_n{a}"


def chunk_for(a):
    return max(16, int(4e6 // a ** 2))


# ─────────────────────────────────────────────────────────────── stage 1: per-leaf errors
def load_ckpt(name, dev, tries=4):
    """Same construction as scripts/eval_tok_pointclouds.py::load_tok, plus the training step.
    The trainer rewrites ckpt.pt in place every 2500 steps, so a failed read is retried."""
    p = AE / name / "ckpt.pt"
    if not p.exists():
        return None, None
    for t in range(tries):
        try:
            ck = torch.load(p, map_location=dev)
            break
        except Exception as e:                       # noqa: BLE001  (half-written file)
            if t == tries - 1:
                raise
            print(f"[ckpt] {name}: read failed ({e!r}); retrying", flush=True)
            time.sleep(20)
    m = PatchGNNTokenizer(**ck["config"]["tok_kw"]).to(dev)
    m.load_state_dict(ck["model"]); m.eval()
    step, total = int(ck.get("step", -1)), int(ck["config"].get("steps", -1))
    return m, dict(step=step, total_steps=total, final=bool(step >= total - 1), path=str(p))


class ItemSource:
    """Wraps a source so reconstruct_item's per-field .load() reuses ONE read of the item."""

    def __init__(self, src):
        self.src, self.key, self.pts, self.vals = src, None, None, None

    def get(self, split, i):
        if self.key != (split, i):
            self.pts, self.vals = self.src.load_all(split, int(i))
            self.key = (split, i)
        return self.pts, self.vals

    def load(self, split, i, field):
        pts, vals = self.get(split, i)
        return pts, vals[field]


def leaf_of_point(cells, N):
    lop = np.empty(N, np.int64)
    lop[cells.idx] = np.repeat(np.arange(len(cells)), cells.count)
    return lop


def point_gradients(pts, vals, fields, stats, k):
    """Inverse-distance-weighted least-squares gradients on the kNN graph. Returns
    G = sum_f |grad z_f| (z = training z-score) and a point area weight pi r_k^2 / k."""
    P = np.asarray(pts, np.float64)
    dim = P.shape[1]
    d, nb = cKDTree(P).query(P, k=k + 1, workers=-1)
    d, nb = d[:, 1:], nb[:, 1:]
    dx = P[nb] - P[:, None, :]
    w = 1.0 / np.maximum(d, 1e-12) ** 2
    wdx = w[..., None] * dx
    Ainv = np.linalg.inv(np.einsum("nki,nkj->nij", wdx, dx) + 1e-6 * np.eye(dim))
    G = np.zeros(len(P))
    for f in fields:
        mu, sd = stats[f]
        z = (vals[f].astype(np.float64) - mu) / sd
        b = np.einsum("nki,nk->ni", wdx, z[nb] - z[:, None])
        G += np.linalg.norm(np.einsum("nij,nj->ni", Ainv, b), axis=1)
    return G, np.pi * d[:, -1] ** 2 / k


def build_geometry(pts, vals, fields, stats, knn):
    """Leaves at every level + nesting check + per-leaf truth sums and gradient indicators."""
    N = len(pts)
    lo = np.asarray(pts, np.float64).min(0)
    G, area = point_gradients(pts, vals, fields, stats, knn)
    g = dict(N=np.int64(N), lo=lo, T=np.array([np.abs(vals[f].astype(np.float64)).sum() for f in fields]))
    cells, lop = {}, {}
    for a in LEVELS:
        c = build_cells(pts, a, BASE_DIV, MAX_DEPTH)
        if not np.array_equal(np.bincount(c.idx, minlength=N), np.ones(N, np.int64)):
            raise RuntimeError(f"n_max {a}: leaves do not cover every point exactly once")
        if int(c.depth.max()) >= MAX_DEPTH:
            raise RuntimeError(f"n_max {a}: a leaf reached max_depth (chunked leaves break nesting)")
        cells[a], lop[a] = c, leaf_of_point(c, N)
        key = np.rint((c.center - lo) / (2 * c.half[:, None]) - 0.5).astype(np.int64)
        if not np.allclose(lo + (key + 0.5) * 2 * c.half[:, None], c.center, rtol=0, atol=1e-9):
            raise RuntimeError("leaf centres are off the quadtree lattice")
        g.update({f"count_{a}": c.count, f"center_{a}": c.center, f"half_{a}": c.half,
                  f"depth_{a}": c.depth.astype(np.int64), f"key_{a}": key,
                  f"sumG_{a}": np.bincount(lop[a], G, len(c)),
                  f"sumGA_{a}": np.bincount(lop[a], G * area, len(c))})
        for fi, f in enumerate(fields):
            g[f"truth_{f}_{a}"] = np.bincount(lop[a], np.abs(vals[f].astype(np.float64)), len(c))
    nest = {}
    for ai, a in enumerate(LEVELS):
        for b in LEVELS[ai + 1:]:
            cb, ca = cells[b], cells[a]
            par = lop[a][cb.idx[cb.start]]                       # coarse leaf of each fine leaf's first point
            one = bool(np.array_equal(par[lop[b]], lop[a]))      # ... and of ALL its points
            inside = bool(np.all(np.abs(cb.center - ca.center[par]) + cb.half[:, None]
                                 <= ca.half[par][:, None] * (1 + 1e-9) + 1e-12))
            nest[f"{a}>{b}"] = bool(one and inside)
            g[f"parent_{a}_{b}"] = par
    return g, lop, nest


def geom_path(cache, i):
    return cache / f"geom_i{i}.npz"


def err_path(cache, name, step, a, i):
    return cache / f"err_{name}_s{step}_n{a}_i{i}.npz"


def stage_compute(args, items, fields, stats, cache, dev):
    src = make_source("cone")
    isrc = ItemSource(src)
    need = sorted({(ckpt_name(fam, a), a) for fam in FAMILIES for a in args.levels}, key=lambda t: (t[0], -t[1]))
    models, infos = {}, {}
    for name in sorted({n for n, _ in need}):
        m, info = load_ckpt(name, dev)
        if m is None:
            print(f"[skip] {name}: no ckpt.pt -- every level that needs it is skipped (labelled MISSING)", flush=True)
            continue
        models[name], infos[name] = m, info
        print(f"[ckpt] {name}: step {info['step']}/{info['total_steps']} "
              f"{'FINAL' if info['final'] else 'INTERMEDIATE'}", flush=True)
    if args.require_final:
        bad = [n for n in sorted({n for n, _ in need}) if n not in infos or not infos[n]["final"]]
        if bad:
            raise SystemExit(f"--require-final: not final or missing: {bad}")
    nest_all = {}
    for i in items:
        t0 = time.time()
        pts, vals = isrc.get("test", i)
        gp = geom_path(cache, i)
        if gp.exists():
            geom = dict(np.load(gp))
            nest = json.loads(str(geom["nest"]))
            N = len(pts)
            lop = {a: None for a in LEVELS}
        else:
            geom, lop, nest = build_geometry(pts, vals, fields, stats, args.knn)
            np.savez_compressed(gp, nest=json.dumps(nest), **geom)
            geom["nest"] = json.dumps(nest)
            N = len(pts)
        nest_all[int(i)] = nest
        print(f"[item {i}] {N:,} pts, tokens/level {[int(len(geom[f'count_{a}'])) for a in LEVELS]}, "
              f"nested all pairs: {all(nest.values())}", flush=True)
        if not all(nest.values()):
            raise RuntimeError(f"item {i}: trees are NOT nested: {nest}")
        rp = cache / f"render_i{i}.npz"
        if i == args.render_item and not rp.exists():
            lop = {a: (lop[a] if lop.get(a) is not None else leaf_of_point(build_cells(pts, a, BASE_DIV, MAX_DEPTH), N))
                   for a in LEVELS}
            np.savez_compressed(rp, pts=pts, truth=vals[args.render_field],
                                **{f"lop_{a}": lop[a].astype(np.int32) for a in LEVELS})
        for name, a in need:
            if name not in models:
                continue
            info = infos[name]
            ep = err_path(cache, name, info["step"], a, i)
            if ep.exists() and (i != args.render_item or "recon_render" in np.load(ep).files):
                continue
            L = len(geom[f"count_{a}"])
            out = dict(step=np.int64(info["step"]), total_steps=np.int64(info["total_steps"]))
            model = models[name]

            def fn(pos, val, mask, _m=model):
                return _m(pos, val, mask)[0]

            t1 = time.time()
            for f in fields:
                r = reconstruct_item(fn, isrc, "test", int(i), f, stats, a, BASE_DIV, chunk=chunk_for(a),
                                     max_depth=MAX_DEPTH, device=dev)
                c = r["cells"]
                if not np.array_equal(c.count, geom[f"count_{a}"]):
                    raise RuntimeError("reconstruct_item leaves differ from the cached geometry")
                if lop[a] is None:
                    lop[a] = leaf_of_point(c, N)
                err = np.abs(r["recon"].astype(np.float64) - r["truth"].astype(np.float64))
                out[f"e_{f}"] = np.bincount(lop[a], err, L)
                if i == args.render_item and f == args.render_field:
                    out["recon_render"] = r["recon"].astype(np.float32)
            np.savez_compressed(ep, **out)
            rel = np.mean([out[f"e_{f}"].sum() / geom["T"][k] for k, f in enumerate(fields)]) * 100
            print(f"   {name:18s} @ n{a:<3d} ({L:6,d} leaves, chunk {chunk_for(a)}): mean rel-L1 {rel:6.3f}%  "
                  f"({time.time()-t1:.1f}s)", flush=True)
        print(f"[item {i}] done in {time.time()-t0:.1f}s", flush=True)
    return infos, nest_all


# ─────────────────────────────────────────────────────────────── stage 2: loading
def pick_steps(cache, items, levels):
    """For every (ckpt, level): the largest training step cached for ALL items (None = missing)."""
    out = {}
    for name, a in {(ckpt_name(fam, a), a) for fam in FAMILIES for a in levels}:
        common = None
        for i in items:
            pre = f"err_{name}_s"
            st = {int(p.name[len(pre):].split("_")[0]) for p in cache.glob(f"{pre}*_n{a}_i{i}.npz")}
            common = st if common is None else common & st
        out[(name, a)] = max(common) if common else None
    return out


def load_all(cache, items, fields, levels):
    steps = pick_steps(cache, items, levels)
    geoms = {i: dict(np.load(geom_path(cache, i))) for i in items}
    errs, ckinfo = {}, {}
    for (name, a), st in steps.items():
        if st is None:
            continue
        for i in items:
            z = np.load(err_path(cache, name, st, a, i))
            errs[(name, a, i)] = {f: z[f"e_{f}"] for f in fields}
            if "recon_render" in z.files:
                errs[(name, a, i)]["recon_render"] = z["recon_render"]
            ckinfo[name + f"@n{a}"] = dict(step=int(z["step"]), total_steps=int(z["total_steps"]),
                                           final=bool(int(z["step"]) >= int(z["total_steps"]) - 1))
    set_levels = {s: [a for a in levels if steps.get((ckpt_name(FAMILY[s], a), a)) is not None] for s in SETS}
    return geoms, errs, set_levels, ckinfo


# ─────────────────────────────────────────────────────────────── hierarchy
class Forest:
    """Nodes = every leaf of every level (level lv[k] leaves = generation k). A node's children
    are its descendants at the NEXT finer level, stored as contiguous node ids. A single child
    is the same box at the next level (a relabel chain); collapse() merges those."""

    def __init__(self, geom, lv, item):
        L = [len(geom[f"count_{a}"]) for a in lv]
        leaf, parent, off = [np.arange(L[0])], [np.full(L[0], -1)], [0]
        ch_start, ch_count = [], []
        for k in range(len(lv) - 1):
            par_leaf = geom[f"parent_{lv[k]}_{lv[k + 1]}"]        # level-k leaf of each level-(k+1) leaf
            node_of_leaf = np.empty(L[k], np.int64)                 # level-k leaf -> node id
            node_of_leaf[leaf[k]] = off[k] + np.arange(L[k])
            pnode = node_of_leaf[par_leaf]
            order = np.argsort(pnode, kind="stable")                # children of a node contiguous
            off.append(off[k] + L[k])
            leaf.append(order); parent.append(pnode[order])
            cnt = np.bincount(pnode[order] - off[k], minlength=L[k])
            if (cnt == 0).any():
                raise RuntimeError("a leaf has no descendant at the next level")
            ch_count.append(cnt); ch_start.append(off[k + 1] + np.cumsum(cnt) - cnt)
        ch_count.append(np.zeros(L[-1], np.int64)); ch_start.append(np.zeros(L[-1], np.int64))
        self.lv = list(lv)
        self.li = np.concatenate([np.full(L[k], k) for k in range(len(lv))]).astype(np.int64)
        self.leaf = np.concatenate(leaf).astype(np.int64)
        self.parent = np.concatenate(parent).astype(np.int64)
        self.gen = self.li.copy()
        self.ch_start = np.concatenate(ch_start).astype(np.int64)
        self.ch_count = np.concatenate(ch_count).astype(np.int64)
        self.item = np.full(len(self.li), item, np.int64)
        self.depth = self._gather(geom, "depth").astype(np.int64)
        self.key = self._gather(geom, "key").astype(np.int64)
        self.half = self._gather(geom, "half")
        self.center = self._gather(geom, "center")
        self.count = self._gather(geom, "count").astype(np.int64)
        self.ind_h = self.half * self._gather(geom, "sumG")
        self.ind_A = self._gather(geom, "sumGA")
        kids = np.flatnonzero(self.parent >= 0)                   # sanity: children lie in their parent
        if not np.array_equal(self.parent[self.ch_start[self.parent[kids]]], self.parent[kids]):
            raise RuntimeError("children are not contiguous")

    def _gather(self, geom, name):
        first = geom[f"{name}_{self.lv[0]}"]
        out = np.zeros((len(self.li),) + first.shape[1:], first.dtype)
        for k, a in enumerate(self.lv):
            s = self.li == k
            out[s] = geom[f"{name}_{a}"][self.leaf[s]]
        return out


class CForest:
    """Collapsed forest: one node per DISTINCT box. mem_li / mem_leaf (n, n_levels, -1 padded)
    list the (level index, leaf index) of every level at which the box is a leaf, coarse -> fine.
    Every node with children has >= 2 of them, so every move costs >= 1 token."""
    CAT = ("gen", "ch_count", "item", "depth", "key", "half", "center", "count", "ind_h", "ind_A",
           "mem_li", "mem_leaf", "chain_len")

    @property
    def n(self):
        return len(self.gen)

    @staticmethod
    def concat(cs):
        C = CForest()
        C.lv = cs[0].lv
        off = np.cumsum([0] + [c.n for c in cs])[:-1]
        width = max(c.mem_li.shape[1] for c in cs)
        pad = lambda a: np.pad(a, ((0, 0), (0, width - a.shape[1])), constant_values=-1)
        for a in CForest.CAT:
            arrs = [getattr(c, a) for c in cs]
            setattr(C, a, np.concatenate([pad(x) for x in arrs] if a in ("mem_li", "mem_leaf") else arrs))
        C.parent = np.concatenate([np.where(c.parent >= 0, c.parent + o, -1) for c, o in zip(cs, off)])
        C.ch_start = np.concatenate([np.where(c.ch_count > 0, c.ch_start + o, 0) for c, o in zip(cs, off)])
        return C


def collapse(F):
    n = len(F.li)
    pc = np.where(F.parent >= 0, F.ch_count[np.maximum(F.parent, 0)], 2)
    top = pc >= 2                                                   # chain heads: roots or siblings of a real split
    head = np.arange(n)
    for g in range(1, int(F.gen.max()) + 1):
        s = np.flatnonzero((F.gen == g) & ~top)
        head[s] = head[F.parent[s]]
    tid = np.flatnonzero(top)
    new = np.full(n, -1, np.int64); new[tid] = np.arange(len(tid))
    cols = [tid.copy()]
    while True:
        cur = cols[-1]
        m = (cur >= 0) & (F.ch_count[np.maximum(cur, 0)] == 1)
        if not m.any():
            break
        nxt = np.full(len(tid), -1, np.int64); nxt[m] = F.ch_start[cur[m]]
        cols.append(nxt)
    M = np.stack(cols, 1)
    valid = M >= 0
    L = valid.sum(1)
    bot = M[np.arange(len(tid)), L - 1]
    C = CForest()
    C.lv = F.lv
    C.ch_count = F.ch_count[bot]
    C.ch_start = np.where(C.ch_count > 0, new[F.ch_start[bot]], 0)
    C.parent = np.where(F.parent[tid] >= 0, new[head[np.maximum(F.parent[tid], 0)]], -1)
    C.gen = np.zeros(len(tid), np.int64)
    for g in range(1, int(F.gen.max()) + 1):
        s = np.flatnonzero(F.gen[tid] == g)
        C.gen[s] = C.gen[C.parent[s]] + 1
    for a in ("item", "depth", "key", "half", "center", "count", "ind_h", "ind_A"):
        setattr(C, a, getattr(F, a)[tid])
    Mc = np.maximum(M, 0)
    C.mem_li = np.where(valid, F.li[Mc], -1)
    C.mem_leaf = np.where(valid, F.leaf[Mc], -1)
    C.chain_len = L.astype(np.int64)
    # sanity: every original node once; a chain is one box; children contiguous and >= 2
    if int(L.sum()) != n or not np.array_equal(F.depth[Mc][valid], np.repeat(C.depth, L)) \
            or not np.array_equal(F.count[Mc][valid], np.repeat(C.count, L)):
        raise RuntimeError("collapse: a relabel chain is not a single box")
    kids = np.flatnonzero(C.parent >= 0)
    p = C.parent[kids]
    if not (np.all((kids >= C.ch_start[p]) & (kids < C.ch_start[p] + C.ch_count[p]))
            and np.array_equal(np.bincount(p, minlength=C.n), C.ch_count) and np.all(C.ch_count != 1)):
        raise RuntimeError("collapse: children are not contiguous")
    return C


def node_D(C, Dlev, rule):
    """Per-box D under a decoder rule. Dlev[k] = per-leaf D at level lv[k]. Returns D, the
    (level index, leaf index) that decodes each box, and the model-choice bits per box."""
    Dm = np.full(C.mem_li.shape, np.inf)
    for k in range(len(Dlev)):
        s = C.mem_li == k
        Dm[s] = Dlev[k][C.mem_leaf[s]]
    r = np.arange(C.n)
    j = {"finest": C.chain_len - 1, "coarsest": np.zeros(C.n, np.int64), "oracle": np.argmin(Dm, 1)}[rule]
    mb = np.log2(C.chain_len) if rule == "oracle" else np.zeros(C.n)
    return Dm[r, j], C.mem_li[r, j], C.mem_leaf[r, j], mb


def uniform_boxes(C, k):
    """Boxes of the uniform level-lv[k] partition in the collapsed forest."""
    li0 = C.mem_li[:, 0]
    return (li0 <= k) & (k <= li0 + C.chain_len - 1)


def side_bits(C, mb):
    """Side bits a box costs while it is on the frontier: its stop flag (only if it could split)
    plus its model-choice bits. An expanded box costs its split flag (1 bit)."""
    return (C.ch_count > 0).astype(np.float64) + mb


def child_sums(C, x):
    kids = C.parent >= 0
    return np.bincount(C.parent[kids], x[kids], minlength=C.n)


def cell_code(item, d, key):
    """Unique int for quadtree cell (item, depth, kx, ky); kx, ky < 2^24 for base_div 10, depth < 12."""
    return ((np.asarray(item, np.int64) * 16 + d) << 48) | (key[..., 0] << 24) | key[..., 1]


def internal_cells(item, depth, key):
    """Set of internal quadtree nodes (strict ancestors, from the base_div root grid) of boxes."""
    s = set()
    for d in range(int(depth.max()) if len(depth) else 0):
        sel = depth > d
        if sel.any():
            anc = key[sel] >> (depth[sel] - d)[:, None]
            s.update(np.unique(cell_code(item[sel], d, anc)).tolist())
    return s


def quadtree_code_bits(C, fr, n_root_internal, lv_min, mb):
    """The looser plain-quadtree flag code of a frontier (for comparison only): a flag for every
    internal quadtree cell below the implied n512 partition, a stop flag for every leaf with
    more than lv_min points, plus the model-choice bits."""
    flags = len(internal_cells(C.item[fr], C.depth[fr], C.key[fr])) - n_root_internal + int((C.count[fr] > lv_min).sum())
    return float(flags + mb[fr].sum())


def run_heap(C, D, prio, sb, mb):
    """Apply splits in priority order (higher first) from the root frontier to exhaustion.
    Returns per-state tokens, side bits, rate (token-eq), D and the sequence of expanded boxes."""
    roots = np.flatnonzero(C.parent < 0)
    tokens, bits, Dt = len(roots), float(sb[roots].sum()), float(D[roots].sum())
    has = C.ch_count > 0
    Dch = child_sums(C, D)
    dbits = child_sums(C, sb) - mb            # +1 split flag -1 stop flag + children's side bits - own model bits
    heap = [(-float(prio[r]), int(r)) for r in roots if has[r]]
    heapq.heapify(heap)
    T, BB, DD, seq = [tokens], [bits], [Dt], []
    chs, chc = C.ch_start, C.ch_count
    while heap:
        _, n = heapq.heappop(heap)
        s, c = int(chs[n]), int(chc[n])
        tokens += c - 1
        bits += float(dbits[n])
        Dt += float(Dch[n] - D[n])
        for kk in range(s, s + c):
            if has[kk]:
                heapq.heappush(heap, (-float(prio[kk]), kk))
        T.append(tokens); BB.append(bits); DD.append(Dt); seq.append(n)
    T, BB = np.asarray(T, np.float64), np.asarray(BB)
    return dict(tokens=T, bits=BB, rate=T + BB / BITS_PER_TOKEN, D=np.asarray(DD), seq=np.asarray(seq, np.int64))


def greedy_priority(C, D, sb, mb):
    """Distortion decrease per unit rate increase (tokens + side-info token-eq) of each split."""
    has = C.ch_count > 0
    dR = (C.ch_count - 1) + (child_sums(C, sb) - mb) / BITS_PER_TOKEN
    return np.where(has, (D - child_sums(C, D)) / np.where(has, dR, 1.0), -np.inf)


def heap_priorities(C, D, sb, mb):
    g = greedy_priority(C, D, sb, mb)
    return {"greedy": g, "maxerr": D, "grad_h": C.ind_h, "grad_A": C.ind_A}, g


def frontier_after(C, seq, K):
    exp = np.zeros(C.n, bool)
    exp[seq[:K]] = True
    parent_split = (C.parent < 0) | (exp[np.maximum(C.parent, 0)] & (C.parent >= 0))
    return parent_split & ~exp


def run_threshold(C, D, crit, taus, sb):
    """Top-down fixed point for each tau: a box is split iff crit > tau for it AND every
    ancestor. m = running min of crit down the tree; frontier = parent split, box not."""
    c = np.where(C.ch_count > 0, crit, -np.inf)
    m = np.empty(C.n)
    for gnr in range(int(C.gen.max()) + 1):
        s = C.gen == gnr
        m[s] = c[s] if gnr == 0 else np.minimum(c[s], m[C.parent[s]])
    mp = np.where(C.parent >= 0, m[np.maximum(C.parent, 0)], np.inf)
    T, BB, DD = [], [], []
    for tau in taus:
        fr = (mp > tau) & (m <= tau)
        T.append(float(fr.sum())); DD.append(float(D[fr].sum()))
        BB.append(float((m > tau).sum() + sb[fr].sum()))
    T, BB = np.asarray(T), np.asarray(BB)
    return dict(tau=np.asarray(taus, np.float64), tokens=T, bits=BB, rate=T + BB / BITS_PER_TOKEN, D=np.asarray(DD))


def run_bfos(C, D, sb):
    """Nested optimal prunings on (rate, D) (generalized BFOS, Chou-Lookabaugh-Gray 1989 / CART
    weakest link): from the finest partition, repeatedly collapse the subtree with the smallest
    distortion increase per unit rate saved. Rate = tokens + side bits / 23.08 (a frontier box
    costs 1 token + its side bits, an expanded box its 1-bit split flag). Zero-rate collapses
    that lower D are taken most-negative-dD first (heap key (alpha, dD)). Returned coarse ->
    fine like the other curves; prune_seq is fine -> coarse."""
    n = C.n
    has = C.ch_count > 0
    rl = 1.0 + sb / BITS_PER_TOKEN
    S = np.where(has, 0.0, D).astype(np.float64)
    R = np.where(has, 1.0 / BITS_PER_TOKEN, rl)
    Nt = (~has).astype(np.int64)
    for gnr in range(int(C.gen.max()), 0, -1):
        s = np.flatnonzero(C.gen == gnr)
        np.add.at(S, C.parent[s], S[s]); np.add.at(R, C.parent[s], R[s]); np.add.at(Nt, C.parent[s], Nt[s])

    def key(t):
        dn, ds = float(R[t] - rl[t]), float(D[t] - S[t])
        if dn > 1e-12:
            return ds / dn, 0.0
        return (-np.inf if ds <= 0 else np.inf), ds

    alive, ver = has.copy(), np.zeros(n, np.int64)
    heap = [(*key(t), 0, int(t)) for t in np.flatnonzero(has)]
    heapq.heapify(heap)
    roots = C.parent < 0
    tokens, rate, Dt = int(Nt[roots].sum()), float(R[roots].sum()), float(S[roots].sum())
    T, RR, DD, seq, al = [tokens], [rate], [Dt], [], []
    par, chs, chc = C.parent, C.ch_start, C.ch_count
    while heap:
        a, _, v, t = heapq.heappop(heap)
        if not alive[t] or v != ver[t]:
            continue
        dn, dt, ds = float(R[t] - rl[t]), int(Nt[t] - 1), float(D[t] - S[t])
        tokens -= dt; rate -= dn; Dt += ds
        stack = [t]
        while stack:                                     # the collapsed subtree's nodes are gone
            u = stack.pop(); alive[u] = False
            s0 = int(chs[u])
            stack += [c for c in range(s0, s0 + int(chc[u])) if alive[c]]
        S[t], R[t], Nt[t] = D[t], rl[t], 1
        p = int(par[t])
        while p >= 0:
            S[p] += ds; R[p] -= dn; Nt[p] -= dt; ver[p] += 1
            heapq.heappush(heap, (*key(p), int(ver[p]), p))
            p = int(par[p])
        T.append(tokens); RR.append(rate); DD.append(Dt); seq.append(t); al.append(a)
    if tokens != int(roots.sum()):
        raise RuntimeError("BFOS did not end at the root partition")
    T, RR = np.asarray(T[::-1], np.float64), np.asarray(RR[::-1])
    return dict(tokens=T, rate=RR, bits=(RR - T) * BITS_PER_TOKEN, D=np.asarray(DD[::-1]),
                prune_seq=np.asarray(seq, np.int64), alpha=np.asarray(al))


def dp_hull_gap(C, D, sb, res, n_lam=80):
    """Certify BFOS: exact Lagrangian tree DP J(lambda) = sum_roots J, J(t) = min(D_t + lambda r_t,
    lambda/23.08 + sum_children J) versus min_k (D_k + lambda R_k) over the BFOS states.
    Returns the max relative gap over a lambda grid spanning the BFOS slopes (0 = optimal hull)."""
    has = C.ch_count > 0
    rl = 1.0 + sb / BITS_PER_TOKEN
    a = res["alpha"]
    a = a[np.isfinite(a) & (a > 0)]
    if a.size == 0:
        return dict(max_rel_gap=0.0, n_lambda=0)
    lams = np.unique(np.concatenate([np.quantile(a, np.linspace(0, 1, n_lam)), [a.min() * 0.5, a.max() * 2]]))
    byg = [np.flatnonzero(C.gen == g) for g in range(int(C.gen.max()) + 1)]
    roots = C.parent < 0
    gaps = []
    for lam in lams:
        J = D + lam * rl
        cs = np.zeros(C.n)
        for g in range(len(byg) - 1, -1, -1):
            s = byg[g]
            hs = s[has[s]]
            J[hs] = np.minimum(J[hs], lam / BITS_PER_TOKEN + cs[hs])
            if g > 0:
                cs += np.bincount(C.parent[s], J[s], minlength=C.n)
        Jstar = float(J[roots].sum())
        best = float(np.min(res["D"] + lam * res["rate"]))
        gaps.append((best - Jstar) / Jstar)
    return dict(max_rel_gap=float(np.max(gaps)), min_rel_gap=float(np.min(gaps)), n_lambda=int(len(lams)))


def dp_min_D(C, D):
    """Exact minimum of D over all prunings (rate unconstrained)."""
    has = C.ch_count > 0
    J = D.copy()
    for g in range(int(C.gen.max()), -1, -1):
        s = np.flatnonzero(C.gen == g)
        hs = s[has[s]]
        J[hs] = np.minimum(J[hs], child_sums(C, J)[hs]) if hs.size else J[hs]
    return float(J[C.parent < 0].sum())


def bfos_frontier(C, res, k):
    """Frontier of state k (coarse -> fine index) of a run_bfos result."""
    p = len(res["prune_seq"]) - k
    col = np.zeros(C.n, bool)
    col[res["prune_seq"][:p]] = True
    blocked = np.zeros(C.n, bool)
    for gnr in range(1, int(C.gen.max()) + 1):
        s = C.gen == gnr
        blocked[s] = blocked[C.parent[s]] | col[C.parent[s]]
    return ~blocked & (col | (C.ch_count == 0))


def tau_grid(c, n=80):
    """Quantiles of the criterion (dense where most boxes are) plus a geometric grid from the
    median to the max (dense at the coarse end, where few boxes decide the first splits)."""
    c = c[np.isfinite(c) & (c > 0)]
    if c.size == 0:
        return np.array([np.inf])
    q = np.quantile(c, np.linspace(0.0, 1.0, n))
    g = np.geomspace(max(np.median(c), 1e-300), c.max(), n)
    return np.unique(np.concatenate([[c.max() * 1.01], q * (1 - 1e-12), g * (1 - 1e-12)]))[::-1]


# ─────────────────────────────────────────────────────────────── metrics helpers
def first_reach(rate, pct, target):
    hit = np.flatnonzero(pct <= target + 1e-12)
    return int(hit[0]) if hit.size else None


def min_rate_reach(rate, pct, target):
    ok = pct <= target + 1e-12
    return int(np.flatnonzero(ok)[np.argmin(rate[ok])]) if ok.any() else None


def at_budget(rate, pct, budget, monotone=True):
    """Error at a rate budget: the last state within budget (monotone-rate curves) or the best
    state within budget (threshold sweeps)."""
    ok = rate <= budget * (1 + 1e-9)
    if not ok.any():
        return None
    return float(pct[np.flatnonzero(ok)[-1]]) if monotone else float(pct[ok].min())


def uniform_interp(tok, pct, target):
    """Tokens where the uniform curve crosses target (log-tokens linear in error), and the
    coarsest uniform level that reaches it."""
    o = np.argsort(tok)
    t, p = np.asarray(tok, float)[o], np.asarray(pct, float)[o]
    hit = np.flatnonzero(p <= target + 1e-12)
    if not hit.size:
        return None, None
    k = int(hit[0])
    if k == 0:
        return float(t[0]), int(o[0])
    f = (p[k - 1] - target) / (p[k - 1] - p[k])
    return float(np.exp(np.log(t[k - 1]) + f * (np.log(t[k]) - np.log(t[k - 1])))), int(o[k])


# ─────────────────────────────────────────────────────────────── stage 2: analysis
def analyse(args, items, fields, cache, out):
    geoms, errs, set_levels, ckinfo = load_all(cache, items, fields, args.levels)
    nf, nI = len(fields), len(items)
    Tpool = np.sum([geoms[i]["T"] for i in items], axis=0)
    pts_per_item = float(np.mean([int(geoms[i]["N"]) for i in items]))
    missing = {s: [a for a in args.levels if a not in set_levels[s]] for s in SETS}
    summary = dict(meta=dict(
        items=[int(i) for i in items], fields=list(fields), base_div=BASE_DIV, levels=list(args.levels),
        points_per_item=pts_per_item, bits_per_token=BITS_PER_TOKEN, render_item=args.render_item,
        checkpoints=ckinfo, set_levels=set_levels, missing_levels=missing, sets=SETS, strategies=STRATS,
        metric="mean over fields of pooled rel-L1 % (physical units); D = sum_f sum|err_f|/sum|truth_f|",
        rate="tokens + side information in token-equivalents (bits / 23.08), per item",
        side_info=("decodable code given the mesh and the level set: DFS over the hierarchy of distinct boxes from "
                   "the implied n512 partition, 1 split/stop flag per reached box that has children (boxes that are a "
                   "leaf at the finest level are forced stops; quadtree cells that are a leaf at no level are forced "
                   "splits), plus log2(#levels at which the box is a leaf) model-choice bits per frontier box in the "
                   "oracle set. Uniform partitions are implied by n_max: 0 bits. 'side_tok_eq_quadtree_code' is the "
                   "looser plain-quadtree flag code at the same state, for comparison."),
        ill_conditioned=f"a target is flagged when it is <= {ILL_COND} x the curve's minimum error",
        nesting={str(i): json.loads(str(geoms[i]["nest"])) for i in items},
        caveats=[
            "Per-level models are each trained at their own n_max; a real system would use ONE multi-scale model, "
            "hence the zero-shot n16 set.",
            "perlevel_oracle measures per-leaf MODEL SELECTION (an ensemble of 6 models) on top of partitioning; "
            "perlevel / perlevel_coarsest (fixed rules, free) and zeroshot16 are the geometry-only results. The two "
            "fixed rules are themselves a (free) model choice; with the finest rule the uniform partitions other than "
            "n16 are not states of the hierarchy (see uniform[].same_boxes_this_rule), with the coarsest rule only "
            "n512 is.",
            "Model-choice bits use a uniform log2(#levels) code; an entropy code of the choices could be cheaper.",
            "Leaf errors come from the patch-LOCAL decoder; with a context/seam decoder a leaf's error depends on its "
            "neighbours, so the per-leaf additivity used here is approximate.",
            "Pooled curves run each strategy jointly over all items' boxes, so adaptive strategies may also move tokens "
            "between items (uniform cannot).",
            "greedy/maxerr/threshold need the true per-box error at every level (encoder-side decoding of all "
            "candidates); gradient strategies need only the input field.",
            "Intermediate or missing sweep checkpoints (meta.checkpoints, meta.missing_levels) are labelled on every "
            "figure; intermediate ones understate the per-level models, most at the coarse levels."]),
        sets={})
    print(f"\n== nesting (all level pairs, per item): "
          f"{ {int(i): all(json.loads(str(geoms[i]['nest'])).values()) for i in items} }")
    res_all = {}
    for s in SETS:
        lv = set_levels[s]
        if not lv:
            print(f"[{s}] no levels available -- skipped")
            continue
        if missing[s]:
            print(f"[{s}] WARNING: levels missing (no cached errors): {missing[s]}")
        rule = RULE[s]
        names = {a: ckpt_name(FAMILY[s], a) for a in lv}
        ts = time.time()
        Dpool = {i: [sum(errs[(names[a], a, i)][f] / Tpool[k] for k, f in enumerate(fields)) for a in lv] for i in items}
        Ditem = {i: [sum(errs[(names[a], a, i)][f] / geoms[i]["T"][k] for k, f in enumerate(fields)) for a in lv]
                 for i in items}
        # collapsed forests and per-box D (pooled and per-item normalisation)
        cf = {i: collapse(Forest(geoms[i], lv, n_)) for n_, i in enumerate(items)}
        nodeP = {i: node_D(cf[i], Dpool[i], rule) for i in items}
        nodeI = {i: node_D(cf[i], Ditem[i], rule) for i in items}
        Cp = CForest.concat([cf[i] for i in items])
        Dp = np.concatenate([nodeP[i][0] for i in items])
        mbp = np.concatenate([nodeP[i][3] for i in items])
        sbp = side_bits(Cp, mbp)
        n_orig = sum(int(cf[i].chain_len.sum()) for i in items)
        print(f"   [{s}] rule '{rule}': {n_orig:,} leaves over all levels -> {Cp.n:,} distinct boxes")
        # uniform points (the real single-model systems) + the same boxes under this set's rule
        uni = []
        for k, a in enumerate(lv):
            tok = np.sum([len(geoms[i][f"count_{a}"]) for i in items])
            per_f = {f: 100 * np.sum([errs[(names[a], a, i)][f].sum() for i in items]) / Tpool[kf]
                     for kf, f in enumerate(fields)}
            ub = uniform_boxes(Cp, k)
            if int(ub.sum()) != tok:
                raise RuntimeError(f"uniform n{a}: {int(ub.sum())} boxes in the collapsed forest, expected {tok}")
            per_item = {int(i): dict(tokens=int(len(geoms[i][f"count_{a}"])), mean=float(100 * Ditem[i][k].sum() / nf))
                        for i in items}
            u = dict(n_max=a, ckpt=names[a], tokens_per_item=tok / nI, side_tok_eq_per_item=0.0,
                     **{f: float(v) for f, v in per_f.items()}, mean=float(np.mean(list(per_f.values()))),
                     bits_per_point=BITS_PER_TOKEN * tok / nI / pts_per_item, per_item=per_item,
                     same_boxes_this_rule=dict(mean=float(100 * Dp[ub].sum() / nf),
                                               model_tok_eq_per_item=float(mbp[ub].sum() / BITS_PER_TOKEN / nI)))
            uni.append(u)
        # oracle model choice on the uniform boxes (reference markers for the per-level sets)
        uni_oracle = None
        if FAMILY[s] == "perlevel":
            orc = [node_D(cf[i], Dpool[i], "oracle") for i in items]
            Do, mbo = np.concatenate([o[0] for o in orc]), np.concatenate([o[3] for o in orc])
            uni_oracle = []
            for k, a in enumerate(lv):
                ub = uniform_boxes(Cp, k)
                uni_oracle.append(dict(n_max=a, tokens_per_item=float(ub.sum() / nI),
                                       model_tok_eq_per_item=float(mbo[ub].sum() / BITS_PER_TOKEN / nI),
                                       rate_per_item=float((ub.sum() + mbo[ub].sum() / BITS_PER_TOKEN) / nI),
                                       mean=float(100 * Do[ub].sum() / nf)))
        # pooled runs
        pr, gprio = heap_priorities(Cp, Dp, sbp, mbp)
        pooled = {}
        for st in HEAP_STRATS:
            t0 = time.time()
            pooled[st] = run_heap(Cp, Dp, pr[st], sbp, mbp)
            print(f"   [{s}] pooled {st}: {len(pooled[st]['seq'])} splits in {time.time()-t0:.1f}s")
        t0 = time.time()
        rb = run_bfos(Cp, Dp, sbp)
        cert = dp_hull_gap(Cp, Dp, sbp, rb)
        cert["dp_min_D_pct"] = 100 * dp_min_D(Cp, Dp) / nf
        cert["bfos_min_D_pct"] = float(100 * rb["D"].min() / nf)
        pooled["bfos"] = rb
        print(f"   [{s}] pooled bfos: {len(rb['prune_seq'])} prunes in {time.time()-t0:.1f}s; DP certificate: "
              f"max rel Lagrangian gap {cert['max_rel_gap']:.2e} over {cert['n_lambda']} lambdas, "
              f"min D {cert['bfos_min_D_pct']:.4f}% (BFOS) vs {cert['dp_min_D_pct']:.4f}% (DP)")
        for st, crit in (("thrD", Dp), ("thrG", gprio)):
            pooled[st] = run_threshold(Cp, Dp, crit, tau_grid(crit), sbp)
        for r in pooled.values():
            for kk in ("tokens", "bits", "rate"):
                r[kk] = r[kk] / nI
        # per item
        per_item = {}
        for i in items:
            C = cf[i]
            Dn, dli, dlf, mb = nodeI[i]
            sb = side_bits(C, mb)
            pri, _ = heap_priorities(C, Dn, sb, mb)
            per_item[i] = {st: run_heap(C, Dn, pri[st], sb, mb) for st in HEAP_STRATS}
            per_item[i]["bfos"] = run_bfos(C, Dn, sb)
            per_item[i].update(_F=C, _D=Dn, _dec=(dli, dlf), _sb=sb, _mb=mb)
        res_all[s] = dict(uni=uni, uni_oracle=uni_oracle, pooled=pooled, per_item=per_item, lv=lv, names=names,
                          Fp=Cp, rule=rule)
        print(f"   [{s}] all runs done ({time.time()-ts:.1f}s since set start)")

        # ---- summary numbers
        roots = np.flatnonzero(Cp.parent < 0)
        n_root_int = len(internal_cells(Cp.item[roots], Cp.depth[roots], Cp.key[roots]))
        ut, up = np.array([u["tokens_per_item"] for u in uni]), np.array([u["mean"] for u in uni])
        cmin = {st: float(100 * np.min(r["D"]) / nf) for st, r in pooled.items()}
        tgt = {}
        for target in TARGETS:
            row = {}
            ti, lvl = uniform_interp(ut, up, target)
            row["uniform"] = dict(tokens_interp=ti, coarsest_level=(lv[lvl] if lvl is not None else None),
                                  tokens_at_level=(float(ut[lvl]) if lvl is not None else None),
                                  ill_conditioned=bool(target <= ILL_COND * up.min()))
            for st, r in pooled.items():
                pct = 100 * r["D"] / nf
                k = first_reach(r["rate"], pct, target) if st in CURVE_STRATS else min_rate_reach(r["rate"], pct, target)
                if k is None:
                    row[st] = None
                    continue
                if st in HEAP_STRATS:
                    fr = frontier_after(Cp, r["seq"], k)
                elif st == "bfos":
                    fr = bfos_frontier(Cp, r, k)
                else:
                    fr = None
                qt = (quadtree_code_bits(Cp, fr, n_root_int, lv[-1], mbp) / BITS_PER_TOKEN / nI) if fr is not None else None
                rate = float(r["rate"][k])
                row[st] = dict(rate=rate, tokens=float(r["tokens"][k]), side_tok_eq=float(r["bits"][k] / BITS_PER_TOKEN),
                               side_tok_eq_quadtree_code=qt, bits_per_point=BITS_PER_TOKEN * rate / pts_per_item,
                               vs_uniform=(rate / ti if ti else None),
                               ill_conditioned=bool(target <= ILL_COND * cmin[st]),
                               **({"tau_pct": float(100 * r["tau"][k] / nf)} if st.startswith("thr") else {}))
            pi = {}
            for i in items:
                u_t = np.array([u["per_item"][int(i)]["tokens"] for u in uni], float)
                u_p = np.array([u["per_item"][int(i)]["mean"] for u in uni], float)
                ti_i, _ = uniform_interp(u_t, u_p, target)
                d = {"uniform": ti_i}
                for st in CURVE_STRATS:
                    r = per_item[i][st]
                    k = first_reach(r["rate"], 100 * r["D"] / nf, target)
                    d[st] = None if k is None else float(r["rate"][k])
                pi[int(i)] = d
            row["per_item_rate"] = pi
            tgt[f"{target:g}%"] = row
        bud = {}
        for u in uni:
            b = u["tokens_per_item"]
            d = {"budget_rate_per_item": b, "uniform": u["mean"]}
            for st, r in pooled.items():
                d[st] = at_budget(r["rate"], 100 * r["D"] / nf, b, monotone=st in CURVE_STRATS)
            bud[f"n{u['n_max']}"] = d
        summary["sets"][s] = dict(
            description=SETS[s], rule=rule, levels=lv, uniform=uni, uniform_boxes_oracle_model=uni_oracle,
            tokens_to_reach=tgt, error_at_budget_pct=bud, best_mean_relL1_pct=cmin, bfos_certificate=cert,
            start_state=dict(tokens_per_item=float(pooled["greedy"]["tokens"][0]),
                             rate_per_item=float(pooled["greedy"]["rate"][0]), mean=float(100 * pooled["greedy"]["D"][0] / nf)),
            end_state=dict(tokens_per_item=float(pooled["greedy"]["tokens"][-1]),
                           rate_per_item=float(pooled["greedy"]["rate"][-1]), mean=float(100 * pooled["greedy"]["D"][-1] / nf)),
            thresholds={st: dict(tau_pct=(100 * pooled[st]["tau"] / nf).tolist(), rate_per_item=pooled[st]["rate"].tolist(),
                                 tokens_per_item=pooled[st]["tokens"].tolist(), mean_pct=(100 * pooled[st]["D"] / nf).tolist())
                        for st in ("thrD", "thrG")})
        # print
        print(f"\n== [{s}] {SETS[s]}   levels {lv}   ({_ck_label(s, res_all[s], summary)})")
        print(f"   uniform:  " + "  ".join(f"n{u['n_max']}: {u['tokens_per_item']:,.0f} tok {u['mean']:.3f}%" for u in uni))
        if uni_oracle:
            print(f"   uniform boxes, oracle model: " + "  ".join(
                f"n{u['n_max']}: {u['rate_per_item']:,.0f} rate {u['mean']:.3f}%" for u in uni_oracle))
        print(f"   start {summary['sets'][s]['start_state']}  end {summary['sets'][s]['end_state']}")
        print(f"   min mean rel-L1 on each curve: " + ", ".join(f"{k} {v:.3f}%" for k, v in cmin.items()))
        for tk, row in tgt.items():
            u = row["uniform"]
            line = (f"   reach {tk:>5s}: uniform {('%.0f' % u['tokens_interp']) if u['tokens_interp'] else '   -'}"
                    f"{'*' if u['ill_conditioned'] else ''} (interp)")
            for st in STRATS:
                v = row.get(st)
                line += f" | {st} {('%.0f' % v['rate']) if v else '-'}"
                if v and v.get("vs_uniform"):
                    line += f" (x{v['vs_uniform']:.2f})"
                if v and v["ill_conditioned"]:
                    line += "*"
            print(line)
        print("   (* = ill-conditioned: target within 5% of that curve's minimum)")
        for bk, d in bud.items():
            print(f"   at rate {d['budget_rate_per_item']:>8,.0f} ({bk}): uniform {d['uniform']:.3f}% | " +
                  " | ".join(f"{st} {d[st]:.3f}%" if d[st] is not None else f"{st} -" for st in STRATS))

    summary["repro_check"] = repro_check(errs, geoms, items, fields, Tpool)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=_json_default))
    if res_all:
        t0 = time.time()
        plot_rd(res_all, summary, items, fields, out, pts_per_item)
        plot_per_item(res_all, summary, items, fields, out)
        plot_thresholds(res_all, summary, fields, out)
        t1 = time.time()
        plot_partitions(args, res_all, summary, geoms, errs, items, fields, cache, out)
        print(f"figures: RD/threshold {t1-t0:.1f}s, partition maps {time.time()-t1:.1f}s")
    print("wrote", out)
    return summary


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def repro_check(errs, geoms, items, fields, Tpool):
    if not all(("PatchTok_cone", 16, i) in errs for i in items):
        return None
    mine = {f: 100 * sum(errs[("PatchTok_cone", 16, i)][f].sum() for i in items) / Tpool[k] for k, f in enumerate(fields)}
    mine["mean"] = float(np.mean(list(mine.values())))
    out = dict(this_script=mine, reference=None, items_match=False)
    if REF_JSON.exists():
        ref = json.loads(REF_JSON.read_text())["cone"]
        out["reference_file"] = str(REF_JSON)
        out["items_match"] = [int(i) for i in items] == [int(i) for i in ref["items"]]
        out["reference"] = ref["table"]["patch GNN tokenizer (quant)"]
        if out["items_match"]:
            out["max_abs_diff_pct"] = float(max(abs(mine[k] - out["reference"][k]) for k in mine))
    print(f"\n== repro check (PatchTok_cone, n_max 16 leaves): this script {mine}")
    if out["items_match"]:
        print(f"   eval_tok_pointclouds reference {out['reference']}  max |diff| {out['max_abs_diff_pct']:.2e} %-points")
    else:
        print("   (reference is pooled over the 8 standard items; items differ here, no comparison)")
    return out


# ─────────────────────────────────────────────────────────────── figures
def _minor_lab(v, _):
    if v <= 0:
        return ""
    m = v / 10 ** np.floor(np.log10(v))
    return f"{v:g}" if min(abs(m - x) for x in (2, 3, 5)) < 1e-6 else ""


def _log_pct_axis(ax):
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(FuncFormatter(_minor_lab))


def _thin(t, n=1500):
    if len(t) <= n:
        return np.arange(len(t))
    g = np.geomspace(max(t[0], 1e-9), t[-1], n)
    return np.unique(np.concatenate([[0], np.searchsorted(t, g).clip(0, len(t) - 1), [len(t) - 1]]))


def _ck_label(s, res, summary):
    """Checkpoint status of a set: intermediate steps and levels requested but missing."""
    ck = summary["meta"]["checkpoints"]
    parts, tot = [], set()
    for a in res["lv"]:
        c = ck.get(res["names"][a] + f"@n{a}")
        if c:
            tot.add(c["total_steps"])
            if not c["final"]:
                parts.append(f"n{a}@{c['step']}")
    miss = [a for a in summary["meta"]["levels"] if a not in res["lv"]]
    lab = []
    if parts:
        lab.append("INTERMEDIATE ckpts: " + ", ".join(parts) + (f" of {max(tot)} steps" if tot else ""))
    if miss:
        lab.append("MISSING: " + ", ".join(f"n{a}" for a in miss))
    return "; ".join(lab) if lab else "all ckpts final"


def _fig_legend(fig, axs, ncol=4, y=0.0):
    """One legend for the figure, outside the axes (no handle can sit on a curve)."""
    seen, H, L = set(), [], []
    for ax in np.ravel(axs):
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in seen:
                seen.add(l); H.append(h); L.append(l)
    fig.legend(H, L, loc="lower center", bbox_to_anchor=(0.5, y), ncol=ncol, frameon=False, fontsize=8.5)


def plot_rd(res_all, summary, items, fields, out, ppi):
    nf = len(fields)
    nS = len(res_all)
    nc = 2 if nS > 2 else nS
    nr = int(np.ceil(nS / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(7.6 * nc, 6.0 * nr + 1.2), sharey=True, squeeze=False)
    for ax in axs.ravel()[nS:]:
        ax.axis("off")
    for ax, (s, res) in zip(axs.ravel(), res_all.items()):
        for tgt in TARGETS:
            ax.axhline(tgt, color="#c3c2b7", lw=0.8, zorder=0)
        for st in HEAP_STRATS:
            r = res["pooled"][st]
            k = _thin(r["rate"])
            ax.plot(r["rate"][k], 100 * r["D"][k] / nf, color=COL[st], lw=2.0, label=STRATS[st], zorder=3)
            if st == "greedy":
                ax.plot(r["tokens"][k], 100 * r["D"][k] / nf, color=COL[st], lw=0.9, ls=(0, (4, 3)),
                        label="greedy, tokens only (side info NOT counted)", zorder=2)
        r = res["pooled"]["bfos"]
        k = _thin(r["rate"])
        ax.plot(r["rate"][k], 100 * r["D"][k] / nf, color=COL["bfos"], lw=1.1, label=STRATS["bfos"], zorder=6)
        for st, mk in (("thrD", "D"), ("thrG", "s")):
            r = res["pooled"][st]
            ax.plot(r["rate"], 100 * r["D"] / nf, ls="none", marker=mk, ms=4.5, mfc="none", mew=1.0,
                    color=COL[st], label=STRATS[st], zorder=4)
        if res["uni_oracle"]:
            uo = res["uni_oracle"]
            ax.plot([u["rate_per_item"] for u in uo], [u["mean"] for u in uo], ls="none", marker="P", ms=7,
                    color=COL["oracle_uni"], label="uniform boxes, best model per box (oracle, incl. model bits)", zorder=5)
        ut = [u["tokens_per_item"] for u in res["uni"]]
        up = [u["mean"] for u in res["uni"]]
        ax.plot(ut, up, color=COL["uniform"], lw=1.0, ls=":", marker="o", ms=8, mfc="white", mew=1.6,
                label="uniform n_max (one model, partition implied: 0 side bits)", zorder=5)
        for u in res["uni"]:
            ax.annotate(f"n{u['n_max']}", (u["tokens_per_item"], u["mean"]), textcoords="offset points",
                        xytext=(6, 6), fontsize=9, color=INK2)
        ax.set_xscale("log")
        _log_pct_axis(ax)
        ax.set_xlabel("rate per item: tokens + side-info token-equivalents (log)")
        ax.set_title(f"{SETS[s]}\n{_ck_label(s, res, summary)}", fontsize=9.5)
        sec = ax.secondary_xaxis("top", functions=(lambda t: BITS_PER_TOKEN * t / ppi, lambda b: b * ppi / BITS_PER_TOKEN))
        sec.set_xlabel("bits per point", fontsize=9, color=INK2)
        sec.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        sec.xaxis.set_minor_formatter(FuncFormatter(_minor_lab))
        ax.grid(True, which="major", color="#e6e5e0", lw=0.6)
        ax.spines[["right"]].set_visible(False)
    for ax in axs[:, 0]:
        ax.set_ylabel("mean rel-L1 over p, rho, v1, v2 (%, pooled, log)")
    _fig_legend(fig, axs, ncol=4)
    fig.suptitle(f"CEU Cone adaptive-refinement simulation: {len(items)} test items {list(map(int, items))}, "
                 f"local decoder, 23.08 bits/token (pooled over items)", fontsize=12)
    fig.tight_layout(rect=(0, 1.1 / (6.0 * nr + 1.2), 1, 1))
    fig.savefig(out / "rd_adaptive_refinement.png", dpi=130)
    plt.close(fig)


def plot_per_item(res_all, summary, items, fields, out):
    nf = len(fields)
    for s, res in res_all.items():
        nc = min(4, len(items)); nr = int(np.ceil(len(items) / nc))
        fig, axs = plt.subplots(nr, nc, figsize=(4.6 * nc, 3.8 * nr + 1.0), squeeze=False)
        for n_, i in enumerate(items):
            ax = axs[n_ // nc, n_ % nc]
            for st in CURVE_STRATS:
                r = res["per_item"][i][st]
                k = _thin(r["rate"], 800)
                ax.plot(r["rate"][k], 100 * r["D"][k] / nf, color=COL[st], lw=1.0 if st == "bfos" else 1.6,
                        label=STRATS[st], zorder=6 if st == "bfos" else 3)
            ut = [u["per_item"][int(i)]["tokens"] for u in res["uni"]]
            up = [u["per_item"][int(i)]["mean"] for u in res["uni"]]
            ax.plot(ut, up, color=COL["uniform"], lw=1.0, ls=":", marker="o", ms=6, mfc="white", mew=1.3,
                    label="uniform n_max (0 side bits)")
            ax.set_xscale("log"); _log_pct_axis(ax)
            ax.set_title(f"item {int(i)}", fontsize=10)
            ax.grid(True, which="major", color="#e6e5e0", lw=0.6)
        for n_ in range(len(items), nr * nc):
            axs[n_ // nc, n_ % nc].axis("off")
        for ax in axs[-1]:
            ax.set_xlabel("rate: tokens + side-info tok-eq (log)")
        for ax in axs[:, 0]:
            ax.set_ylabel("mean rel-L1 %")
        _fig_legend(fig, axs, ncol=3)
        wrap = int(4.6 * nc * 11)
        fig.suptitle(textwrap.fill(f"Per-item RD curves (per-item normalisation): {SETS[s]}", wrap) + "\n" +
                     textwrap.fill(_ck_label(s, res, summary), wrap), fontsize=10.5)
        fig.tight_layout(rect=(0, 0.9 / (3.8 * nr + 1.0), 1, 1))
        fig.savefig(out / f"rd_per_item_{s}.png", dpi=110); plt.close(fig)


def plot_thresholds(res_all, summary, fields, out):
    nf = len(fields)
    fig, axs = plt.subplots(1, 2, figsize=(13, 6.0))
    ls = {"perlevel": "-", "perlevel_coarsest": (0, (1, 1.2)), "perlevel_oracle": "-.", "zeroshot16": "--"}
    scol = {"perlevel": COL["greedy"], "perlevel_coarsest": COL["bfos"], "perlevel_oracle": COL["oracle_uni"],
            "zeroshot16": COL["maxerr"]}
    for ax, st, xl in ((axs[0], "thrD", "tau: max allowed box contribution to mean rel-L1 (%-points)"),
                       (axs[1], "thrG", "lambda: min gain per unit rate to split (%-points / token-eq)")):
        for s, res in res_all.items():
            r = res["pooled"][st]
            x = 100 * r["tau"] / nf
            ok = np.isfinite(x) & (x > 0)
            ax.plot(x[ok], r["rate"][ok], color=scol[s], ls=ls[s], lw=1.8)
            for u in res["uni"]:
                ax.axhline(u["tokens_per_item"], color="#c3c2b7", lw=0.6, zorder=0)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(xl, fontsize=9); ax.set_ylabel("rate per item needed (tokens + side tok-eq)")
        ax.set_title(STRATS[st], fontsize=10)
        ax.grid(True, which="major", color="#e6e5e0", lw=0.6)
    fig.legend([Line2D([], [], color=scol[s], ls=ls[s], lw=1.8) for s in res_all],
               [f"{s}: {_ck_label(s, res, summary)}" for s, res in res_all.items()],
               loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=1, frameon=False, fontsize=8.5)
    fig.suptitle("Threshold refinement: rate needed vs threshold (grey lines: uniform n512..n16 token counts); "
                 "achieved error is on the RD figure", fontsize=10)
    fig.tight_layout(rect=(0, 0.16, 1, 1)); fig.savefig(out / "threshold_sweep.png", dpi=120); plt.close(fig)


def _mask_long(tri, pts, k=7, fac=3.0):
    sp = cKDTree(pts).query(pts, k=k)[0][:, -1]
    t = tri.triangles
    e = np.stack([np.linalg.norm(pts[t[:, a]] - pts[t[:, b]], axis=1) for a, b in ((0, 1), (1, 2), (2, 0))], 1).max(1)
    tri.set_mask(e > fac * sp[t].max(1))


class _Raster:
    """Piecewise-linear interpolation of point values onto a pixel grid per window (one
    trifinder for all panels; masked hole triangles come out blank). Much faster than
    tripcolor with ~600k triangles."""

    def __init__(self, tri, windows, nx=900):
        self.tri, self.finder, self.grids = tri, tri.get_trifinder(), {}
        for w in windows:
            ny = int(round(nx * (w[3] - w[2]) / (w[1] - w[0])))
            X, Y = np.meshgrid(np.linspace(w[0], w[1], nx), np.linspace(w[2], w[3], ny))
            self.grids[w] = (X, Y)

    def __call__(self, vals, w):
        X, Y = self.grids[w]
        return mtri.LinearTriInterpolator(self.tri, vals, trifinder=self.finder)(X, Y)


def _boxes(center, half):
    x0, x1 = center[:, 0] - half, center[:, 0] + half
    y0, y1 = center[:, 1] - half, center[:, 1] + half
    return np.stack([np.stack([x0, y0], 1), np.stack([x1, y0], 1), np.stack([x1, y1], 1),
                     np.stack([x0, y1], 1), np.stack([x0, y0], 1)], 1)


def plot_partitions(args, res_all, summary, geoms, errs, items, fields, cache, out):
    i = args.render_item
    rp = cache / f"render_i{i}.npz"
    if i not in list(map(int, items)) or not rp.exists():
        print(f"[partition map] render item {i} not evaluated -- skipped")
        return
    R = np.load(rp)
    pts, truth = R["pts"].astype(np.float64), R["truth"].astype(np.float64)
    tri = mtri.Triangulation(pts[:, 0], pts[:, 1])
    _mask_long(tri, pts)
    ras = _Raster(tri, [w for _, w in WINDOWS])
    field_img = {w: ras(truth, w) for _, w in WINDOWS}
    vmin, vmax = np.percentile(truth, [0.5, 99.5])
    nf = len(fields)
    for s, res in res_all.items():
        lv, names = res["lv"], res["names"]
        if args.map_level not in lv:
            print(f"[partition map] {s}: n{args.map_level} not available -- skipped"); continue
        if any("recon_render" not in errs[(names[a], a, i)] for a in lv):
            print(f"[partition map] {s}: render recon missing -- skipped"); continue
        pi = res["per_item"][i]
        C, (dli, dlf), sb = pi["_F"], pi["_dec"], pi["_sb"]
        g = geoms[i]
        a_u = args.map_level
        budget = len(g[f"count_{a_u}"])
        lk = lv.index(a_u)
        parts = [(f"uniform n{a_u} ({names[a_u]})", [(lk, np.arange(budget))], 0.0)]
        for st in ("greedy", "grad_h"):
            r = pi[st]
            okK = np.flatnonzero(r["rate"] <= budget * (1 + 1e-9))
            K = int(okK[-1]) if okK.size else 0
            fr = np.flatnonzero(frontier_after(C, r["seq"], K))
            parts.append((STRATS[st], [(k, dlf[fr[dli[fr] == k]]) for k in range(len(lv))],
                          float(r["bits"][K] / BITS_PER_TOKEN)))
        cols = []
        for title, sel, side in parts:
            rec = np.full(len(pts), np.nan)
            cen, hal, cnt, ntok, Dsum = [], [], [], 0, 0.0
            for k, leaves in sel:
                if len(leaves) == 0:
                    continue
                a = lv[k]
                m = np.zeros(len(g[f"count_{a}"]), bool); m[leaves] = True
                pm = m[R[f"lop_{a}"]]
                rec[pm] = errs[(names[a], a, i)]["recon_render"][pm]
                cen.append(g[f"center_{a}"][leaves]); hal.append(g[f"half_{a}"][leaves]); ntok += len(leaves)
                cnt.append(g[f"count_{a}"][leaves])
                Dsum += sum(errs[(names[a], a, i)][f][leaves].sum() / g["T"][kf] for kf, f in enumerate(fields))
            assert not np.isnan(rec).any(), "partition does not cover every point"
            er = np.abs(rec - truth)
            cols.append(dict(title=title, rec=rec, err=er, boxes=_boxes(np.concatenate(cen), np.concatenate(hal)),
                             count=np.concatenate(cnt), ntok=ntok, side=side,
                             rho=100 * er.sum() / np.abs(truth).sum(), mean=100 * Dsum / nf))
        emax = float(np.percentile(cols[0]["err"], 99.5))
        rows = [("wake", WINDOWS[0][1], "field"), ("near body", WINDOWS[1][1], "field"), ("near body", WINDOWS[1][1], "err"),
                ("wake", WINDOWS[0][1], "count")]
        cnorm = LogNorm(1, max(lv))
        fig, axs = plt.subplots(len(rows), len(cols), figsize=(6.4 * len(cols) + 1.0, 4.4 * len(rows) + 1.1),
                                squeeze=False, layout="constrained")
        for c_, col in enumerate(cols):
            for r_, (wn, w, kind) in enumerate(rows):
                ax = axs[r_, c_]
                ext = (w[0], w[1], w[2], w[3])
                if kind == "field":
                    ax.imshow(field_img[w], origin="lower", extent=ext, cmap="RdBu_r", vmin=vmin, vmax=vmax,
                              interpolation="nearest")
                elif kind == "err":
                    ax.imshow(ras(col["err"], w), origin="lower", extent=ext, cmap="magma", vmin=0, vmax=emax,
                              interpolation="nearest")
                if kind == "count":
                    ax.add_collection(PolyCollection(col["boxes"][:, :4], array=col["count"], cmap="Blues", norm=cnorm,
                                                     edgecolors="#52514e", linewidths=0.15))
                else:
                    ax.add_collection(LineCollection(col["boxes"], colors="k" if kind == "field" else "#9ec5f4",
                                                     linewidths=0.35 if wn == "near body" else 0.2, alpha=0.85))
                ax.set_xlim(w[0], w[1]); ax.set_ylim(w[2], w[3]); ax.set_aspect("equal")
                ax.set_xticks([]); ax.set_yticks([])
                lab = f"[{wn}] " + {"field": "truth " + args.render_field, "err": f"|err {args.render_field}|",
                                    "count": "points per token (leaf size, log)"}[kind]
                if r_ == 0:
                    ax.set_title(f"{col['title']}\n{col['ntok']:,} tokens + {col['side']:.0f} side tok-eq | "
                                 f"{args.render_field} {col['rho']:.2f}% | mean(4 fields) {col['mean']:.2f}%\n{lab}",
                                 fontsize=9.5)
                else:
                    ax.set_title(lab, fontsize=9)
        for r_ in range(len(rows)):
            mappable = axs[r_, 0].collections[0] if rows[r_][2] == "count" else axs[r_, 0].images[0]
            cb = fig.colorbar(mappable, ax=axs[r_, :], fraction=0.02, pad=0.01)
            if rows[r_][2] == "count":
                cb.set_label("points / token", fontsize=8)
        fig.suptitle(f"Partitions at the uniform-n{a_u} rate budget ({budget:,} tok-eq incl. side info), cone test item {i} "
                     f"({len(pts):,} pts)\n{SETS[s]} | {_ck_label(s, res, summary)} -- leaf boxes over the field; "
                     f"error colour scale shared", fontsize=11)
        fig.savefig(out / f"partition_map_{s}.png", dpi=110)
        plt.close(fig)


# ─────────────────────────────────────────────────────────────── main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default=None, help="default <out>/cache")
    ap.add_argument("--n-items", type=int, default=8, help="evenly spaced cone test items (8 = the standard eval)")
    ap.add_argument("--items", type=int, nargs="*", default=None)
    ap.add_argument("--levels", type=int, nargs="*", default=list(LEVELS))
    ap.add_argument("--render-item", type=int, default=639)
    ap.add_argument("--render-field", default="rho")
    ap.add_argument("--map-level", type=int, default=128, help="partition maps at this uniform level's token count")
    ap.add_argument("--knn", type=int, default=10)
    ap.add_argument("--analysis-only", action="store_true", help="no models / GPU; use the cache")
    ap.add_argument("--compute-only", action="store_true")
    ap.add_argument("--require-final", action="store_true", help="abort unless every checkpoint is final")
    ap.add_argument("--repro-only", action="store_true",
                    help="only n_max-16 leaves with PatchTok_cone, then compare with eval_tok_pointclouds' cone numbers")
    args = ap.parse_args()
    if args.repro_only:
        args.levels = [16]
    args.levels = sorted(set(args.levels) & set(LEVELS), reverse=True)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache) if args.cache else out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    src = make_source("cone")
    fields = list(src.fields)
    stats = field_stats(src, fields=fields)
    items = (np.asarray(args.items, int) if args.items else
             np.linspace(0, src.n_items("test") - 1, args.n_items).round().astype(int))
    items = [int(i) for i in items]
    print(f"cone test items {items}; levels {args.levels}; base_div {BASE_DIV}; out {out}", flush=True)
    t0 = time.time()
    if not args.analysis_only:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"device {dev}", flush=True)
        stage_compute(args, items, fields, stats, cache, dev)
        print(f"stage 1 done in {(time.time()-t0)/60:.1f} min", flush=True)
    if args.repro_only:
        geoms, errs, _, _ = load_all(cache, items, fields, [16])
        rc = repro_check(errs, geoms, items, fields, np.sum([geoms[i]["T"] for i in items], axis=0))
        (out / "repro_check.json").write_text(json.dumps(rc, indent=1, default=_json_default))
    elif not args.compute_only:
        analyse(args, items, fields, cache, out)
    print(f"total {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
