#!/usr/bin/env python
"""Ariadne on ENTIRE native volume samples (Dec 2026): one DrivAerML test run (135-147 M nodes, 4 fields) and one
HiLiftAeroML test case (~236-242 M nodes, 6 fields), tokenized whole with the paper's model and decoded at every node.
The paper (renders/joint_eval_public/Ariadne_public_fields_geo) tokenizes random 262,144-point subsets of these items.

Steps (one Slurm job each, renders/full_volume_samples/README.md):
  inspect   paper per-item errors (<ds>_items.npz), checkpoint value transforms, raw file layout; re-extracts the paper's
            262,144-point subset of the chosen item with the converter's own reader (h5_schema.read_item_sub) and checks
            it against the paper's per-item sums (same points / values?).
  subset    GPU. The paper's subset of the item: (a) whole-item evaluation exactly as eval_joint.py
            (Evaluator.eval_point_item's geometry + Evaluator.run) -> must equal the paper's per-item numbers;
            (b) the SAME item through this script's exact core-and-halo windows (small cores) -> must equal (a);
            (c) optional log-h frame shifts.
  prep      CPU, large memory. The whole sample: every valid node (finite; HiLiftAeroML: not a zero-filled
            placeholder row), the n32 octree (build_cells, base_div 8, max_depth 16 as the paper's caches), the kNN-12
            leaf graph (knn_edges, tie-complete), the PoU pairs of every node (pou_pairs semantics, per-level trees
            built once) and the window plan (k-d cores, 6-hop in-balls). Writes <run>/geom/*.npy + windows/*.npz.
  run       GPU. Every window: encode (tokens of the window's leaves) + decode at the core nodes; core tokens and core
            reconstructions stored (every node decoded exactly once, every leaf tokenized once: asserted).
  verify    GPU. Re-decode chosen windows from the STORED token indices only (latents rebuilt from the indices): the
            tokens alone are the compressed sample, and halo tokens of one window = core tokens of another.
  report    CPU. rel-L1 per field and mean (the paper's metric) on the whole sample, on the paper's subset rows (full
            reconstruction restricted to them) and the subset-alone tokenization; near-body vs far-field bins by the
            distance to the body surface; tokens, bits per point, compression, wall time, memory; slice figures.

Exact windows. A decoded node reads the decoder contexts of its PoU candidates (leaves whose box expanded by 1 + overlap
contains it); a context reads the tokens of its 4-hop in-ball of the kNN leaf graph (decoder mixer, 4 layers); a token
reads the per-leaf features of its 2-hop in-ball (encoder context, 2 layers); features are leaf-local. A window = the
6-hop in-ball of the core nodes' PoU candidates N0, with the item's edges restricted to it: every leaf within 5 hops of
N0 then has its complete in-edge set, so every core node gets exactly the whole-item computation (up to bf16 GEMM
shape effects). log h is relative to the WHOLE item's extent (bbox longest side, as build_cells).
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CKPT = "/path/to/work/ariadne/AE/Ariadne_public_fields_geo/ckpt_final.pt"
PAPER_EVAL = Path("./renders/joint_eval_public/Ariadne_public_fields_geo")
N_MAX, BASE_DIV, MAX_DEPTH, KNN, OVERLAP = 32, 8.0, 16, 12, 0.5
ENC_HOPS_MODEL, MIX_HOPS_MODEL = 2, 4
HOPS = ENC_HOPS_MODEL + MIX_HOPS_MODEL
DATASETS = ("drivaerml_vol", "hiliftaeroml_vol")
BATCH_DATASETS = ("drivaerml_surf", "emmi_wing_vol", "superwing_vol", "drivaerml_vol", "hiliftaeroml_surf",
                  "hiliftaeroml_vol")                  # batch: whole samples of many test items


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def maxrss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20


def registry_entry(name):
    from ariadne.joint.registry import load_registry
    reg = load_registry()
    e = dict(reg[name])
    e.setdefault("name", name)
    return e


def item_file(name, member):
    if name in ("drivaerml_vol", "drivaerml_surf"):                     # one file per run: volume + surface groups
        return f"drivaerml_run_{int(member)}.h5"
    if name in ("emmi_wing_vol", "emmi_wing_surf"):                     # member = run id
        return f"emmi_wing_run_{int(member)}.h5"
    if name in ("superwing_vol", "superwing"):                          # member = sample id
        return f"superwing_{int(member):05d}.h5"
    if not name.startswith("hiliftaeroml"):
        raise ValueError(f"item_file: no file rule for {name}")
    g, a = divmod(int(member), 1000)
    return f"hiliftaeroml_geo_LHC{g:03d}_AoA_{a}.h5"


def paper_items(name, eval_dir=None):
    """The paper's per-item, per-field sums -> {item: dict(member, n, fields {f: (abs_err, abs_true, mu, sd)})}.
    eval_dir (opt-in): another model's eval_joint directory (e.g. a fine-tune's), default the paper's Ariadne."""
    z = np.load(Path(eval_dir or PAPER_EVAL) / f"{name}_items.npz", allow_pickle=False)
    out = {}
    for k in range(len(z["item"])):
        it = int(z["item"][k])
        r = out.setdefault(it, dict(item=it, member=int(z["member"][k]), n=int(z["n"][k]), fields={}))
        r["fields"][str(z["field"][k])] = dict(abs_err=float(z["abs_err"][k]), abs_true=float(z["abs_true"][k]),
                                               sq_err=float(z["sq_err"][k]), sq_true=float(z["sq_true"][k]),
                                               mu=float(z["mu_manifest"][k]), sd=float(z["sigma_manifest"][k]))
    for r in out.values():
        r["rel_l1"] = {f: 100 * v["abs_err"] / v["abs_true"] for f, v in r["fields"].items()}
        r["mean_rel_l1"] = float(np.mean(list(r["rel_l1"].values())))
    return out


def codec_for(name, ck_cfg, items=None):
    """The paper's FieldCodec: the checkpoint's recorded transform for a trained dataset (hiliftaeroml_vol), else the
    held-out rule on the manifest's calib norm (drivaerml_vol: kind none, center / scale = the manifest norm, which the
    paper's <ds>_items.npz recorded as mu_manifest / sigma_manifest; the scratch caches are purged)."""
    from ariadne.joint.transforms import FieldCodec
    tr = ck_cfg.get("transforms", {})
    if name in tr:
        return FieldCodec.from_record(tr[name]), "checkpoint transforms record"
    items = items or paper_items(name)
    r0 = next(iter(items.values()))
    recs = {f: dict(kind="none", c=None, center=v["mu"], scale=v["sd"], zmax=None, stats_split="calib",
                    threshold=100.0) for f, v in r0["fields"].items()}
    for r in items.values():                                    # constant over items (one manifest)
        for f, v in r["fields"].items():
            if (v["mu"], v["sd"]) != (recs[f]["center"], recs[f]["scale"]):
                raise RuntimeError(f"{name}/{f}: manifest norm differs between items")
    return FieldCodec(recs, dataset=name), "paper items npz mu_manifest / sigma_manifest (manifest calib norm)"


# ──────────────────────────────────────────────────────────────────────────────
# inspect
# ──────────────────────────────────────────────────────────────────────────────
def h5_tree(h, prefix=""):
    out = {}
    for k in h.keys():
        o = h[k]
        p = f"{prefix}/{k}" if prefix else k
        if hasattr(o, "keys"):
            out.update(h5_tree(o, p))
        else:
            out[p] = dict(shape=list(o.shape), dtype=str(o.dtype), contiguous=o.chunks is None)
    return out


def inspect(a):
    import h5py
    import torch
    from ariadne.joint.converters.h5_schema import layout_of, point_spec, read_item_sub
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    rep = dict(ckpt=a.ckpt, step=int(ck["step"]), model=cfg["model"], datasets_trained=cfg.get("datasets"),
               transforms={k: v for k, v in cfg.get("transforms", {}).items() if k in DATASETS})
    log("checkpoint step", ck["step"], "transforms for", list(rep["transforms"]))
    for name in DATASETS:
        items = paper_items(name)
        e = registry_entry(name)
        means = np.array([r["mean_rel_l1"] for r in items.values()])
        med = float(np.median(means))
        order = sorted(items.values(), key=lambda r: abs(r["mean_rel_l1"] - med))
        log(f"{name}: {len(items)} paper items, mean rel-L1 over items {means.mean():.3f} (median {med:.3f})")
        for r in sorted(items.values(), key=lambda r: r["item"]):
            log(f"  item {r['item']:3d} member {r['member']:6d} n {r['n']} mean {r['mean_rel_l1']:.3f} "
                + " ".join(f"{f} {v:.3f}" for f, v in r["rel_l1"].items()))
        codec, src = codec_for(name, cfg, items)
        drec = dict(n_items=len(items), mean_over_items=float(means.mean()), median=med,
                    closest_to_median=[dict(item=r["item"], member=r["member"], mean=r["mean_rel_l1"])
                                       for r in order[:5]], codec_source=src, codec=codec.record()["fields"])
        pick = order[0] if a.item is None else items[int(a.item)]
        path = Path(e["source"]) / item_file(name, pick["member"])
        drec["pick"] = dict(item=pick["item"], member=pick["member"], file=str(path), paper=pick)
        with h5py.File(path, "r") as h:
            drec["h5_tree"] = h5_tree(h)
            drec["h5_attrs"] = {k: (v.decode() if isinstance(v, bytes) else str(v)) for k, v in h.attrs.items()}
        st = os.stat(path)
        drec["file_bytes"], drec["file_mtime"] = st.st_size, time.strftime("%Y-%m-%dT%H:%M:%S",
                                                                           time.localtime(st.st_mtime))
        log(f"{name}: picked item {pick['item']} member {pick['member']} ({path.name}, {st.st_size / 1e9:.2f} GB, "
            f"mtime {drec['file_mtime']})")
        # the paper's subset, re-extracted with the converter's reader
        pp, fm, _ = layout_of(e)
        t0 = time.time()
        pts, vals, extra, attrs = read_item_sub(path, pp, fm, point_spec(e), e.get("special"))
        info = extra["_subsample"]
        cmp = {}
        for f in e["fields"]:
            v = np.asarray(vals[f], np.float64)
            p = pick["fields"][f]
            cmp[f] = dict(abs_true_now=float(np.abs(v).sum()), abs_true_paper=p["abs_true"],
                          sq_true_now=float((v * v).sum()), sq_true_paper=p["sq_true"],
                          rel_diff=float(abs(np.abs(v).sum() - p["abs_true"]) / p["abs_true"]))
        drec["subset_check"] = dict(n=int(len(pts)), n_paper=pick["n"], info=info, fields=cmp, seconds=time.time() - t0,
                                    identical=bool(len(pts) == pick["n"] and all(c["rel_diff"] < 1e-12
                                                                                  for c in cmp.values())))
        log(f"{name}: subset re-extracted ({time.time() - t0:.0f} s): n {len(pts)} (paper {pick['n']}), identical "
            f"sums: {drec['subset_check']['identical']}; " + ", ".join(f"{f} {c['rel_diff']:.2e}" for f, c in cmp.items()))
        rep[name] = drec
    (out / "inspect.json").write_text(json.dumps(rep, indent=1, default=str))
    log("wrote", out / "inspect.json")


# ──────────────────────────────────────────────────────────────────────────────
# whole-item geometry: octree, kNN leaf graph, PoU pairs (parallel, identical to the library functions)
# ──────────────────────────────────────────────────────────────────────────────
def knn_src_dst(centers, halves, k=KNN, extra=4, workers=1, chunk=1 << 22):
    """region_patches.knn_edges' (src, dst) -- the same tie-complete rule, rows in chunks, KD queries with `workers`
    threads -> identical arrays (sorted by (dst, src)). rel / logr are computed per window."""
    from scipy.spatial import cKDTree
    from ariadne.dataloader.region_patches import TIE_RTOL
    centers = np.asarray(centers, np.float64)
    L = len(centers)
    k = min(int(k), L - 1)
    tree = cKDTree(centers)
    S, D = [], []
    for a0 in range(0, L, chunk):
        rows, m = np.arange(a0, min(L, a0 + chunk), dtype=np.int64), int(extra)
        srcs, dsts = [], []
        while rows.size:
            kk = min(k + 1 + m, L)
            d, nb = tree.query(centers[rows], k=kk, workers=workers)
            d, nb = d.reshape(len(rows), kk), np.asarray(nb, dtype=np.int64).reshape(len(rows), kk)
            notself = nb != rows[:, None]
            kth = np.argmax(np.cumsum(notself, 1) >= k, axis=1)
            thr = d[np.arange(len(rows)), kth] * (1.0 + TIE_RTOL)
            done = (kk == L) | (d[:, -1] > thr)
            r, c = np.nonzero(notself & (d <= thr[:, None]) & done[:, None])
            dsts.append(rows[r]); srcs.append(nb[r, c])
            rows, m = rows[~done], 4 * m + 8
        src, dst = np.concatenate(srcs), np.concatenate(dsts)
        o = np.lexsort((src, dst))
        S.append(src[o].astype(np.int32)); D.append(dst[o].astype(np.int32))
    return np.concatenate(S), np.concatenate(D)


_PP = {}                                                  # fork-shared state of the pair workers


def _pairs_chunk(bounds):
    """Worker: pou_pairs semantics for points[a:b] against every leaf (trees per level built before the fork)."""
    import itertools
    a, b = bounds
    S = _PP
    q = S["pts"][a:b].astype(np.float64)
    own = S["own"][a:b].astype(np.int64)
    Q = len(q)
    qis, ljs = [], []
    for sel, tree, h in S["levels"]:
        lists = tree.query_ball_point(q, r=(1.0 + OVERLAP) * h * (1 + 1e-9), p=np.inf)
        lens = np.fromiter((len(x) for x in lists), dtype=np.int64, count=Q)
        n = int(lens.sum())
        if n == 0:
            continue
        qis.append(np.repeat(np.arange(Q, dtype=np.int64), lens))
        ljs.append(sel[np.fromiter(itertools.chain.from_iterable(lists), dtype=np.int64, count=n)])
    qi = np.concatenate(qis) if qis else np.zeros(0, np.int64)
    lj = np.concatenate(ljs) if ljs else np.zeros(0, np.int64)
    c, hh = S["center"], S["half"]
    u = (q[qi] - c[lj]) / hh[lj][:, None]
    inside = (np.abs(u) < 1.0 + OVERLAP).all(1)
    is_own = lj == own[qi]
    keep = inside | is_own
    qi, lj, is_own = qi[keep], lj[keep], is_own[keep]
    has = np.zeros(Q, bool)
    has[qi[is_own]] = True
    miss = np.flatnonzero(~has)
    if miss.size:
        qi = np.concatenate([qi, miss]); lj = np.concatenate([lj, own[miss]])
    o = np.lexsort((lj, qi))
    cnt = np.bincount(qi, minlength=Q)
    return a, cnt.astype(np.int32), lj[o].astype(np.int32), int(miss.size)


def pou_pairs_all(pts32, center, half, depth, own, procs=8, chunk=1 << 20):
    """Every point's PoU candidates (region_patches.pou_pairs: one L-inf ball query per tree level, strict |u| < 1 +
    overlap, the own leaf always included) as a CSR (ptr (N+1,) int64, leaf (P,) int32, ascending per point)."""
    import multiprocessing as mp
    from scipy.spatial import cKDTree
    N = len(pts32)
    _PP.clear()
    _PP.update(pts=pts32, own=own, center=np.asarray(center, np.float64), half=np.asarray(half, np.float64))
    levels = []
    for lev in np.unique(depth):
        sel = np.flatnonzero(depth == lev)
        levels.append((sel, cKDTree(_PP["center"][sel]), float(_PP["half"][sel].max())))
    _PP["levels"] = levels
    bounds = [(a, min(N, a + chunk)) for a in range(0, N, chunk)]
    cnt = np.zeros(N, np.int32)
    parts, n_miss = {}, 0
    with mp.get_context("fork").Pool(procs) as pool:
        for a, c, lj, nm in pool.imap_unordered(_pairs_chunk, bounds):
            cnt[a:a + len(c)] = c
            parts[a] = lj
            n_miss += nm
    ptr = np.zeros(N + 1, np.int64)
    np.cumsum(cnt, out=ptr[1:])
    leaf = np.empty(int(ptr[-1]), np.int32)
    for a, lj in parts.items():
        leaf[ptr[a]:ptr[a] + len(lj)] = lj
    _PP.clear()
    return ptr, leaf, n_miss


def csr_gather(ptr, arr, rows):
    """Concatenated arr[ptr[r]:ptr[r+1]] for r in rows (in order) and the per-row lengths."""
    rows = np.asarray(rows, np.int64)
    lens = ptr[rows + 1] - ptr[rows]
    tot = int(lens.sum())
    flat = np.repeat(ptr[rows] - np.cumsum(lens) + lens, lens) + np.arange(tot, dtype=np.int64)
    return arr[flat], lens


def in_ball(seeds, hops, ptr, src, L, mark=None):
    """Leaves with a directed path of <= hops edges (src -> dst) into `seeds` (the seeds included), sorted; the
    per-hop new-leaf counts. ptr / src: the in-edge CSR (in-neighbours of i = src[ptr[i]:ptr[i+1]])."""
    m = np.zeros(L, bool) if mark is None else mark
    seeds = np.unique(np.asarray(seeds, np.int64))
    m[seeds] = True
    front, sizes = seeds, [len(seeds)]
    for _ in range(int(hops)):
        nb, _ = csr_gather(ptr, src, front)
        nb = np.unique(nb[~m[nb]])
        m[nb] = True
        front = nb
        sizes.append(len(nb))
    out = np.flatnonzero(m)
    m[out] = False                                         # leave the scratch mask clean
    return out, sizes


class Item:
    """One item's whole geometry: points (N,3) f64, leaves (Cells), in-edge CSR, PoU pair CSR, extent."""

    def __init__(self, pts, cells, src, ptr, pptr, pleaf, extent):
        self.pts = np.asarray(pts, np.float64)
        self.cells, self.src, self.ptr, self.pptr, self.pleaf = cells, src, ptr, pptr, pleaf
        self.extent = float(extent)
        self.qmask = None                                   # opt-in: decode only these nodes (bool (N,))
        self.L = len(cells.count)
        self.N = len(self.pts)

    @classmethod
    def build(cls, pts32, workers=8, procs=8, log_=log, query=None):
        """query (opt-in): strictly increasing node rows that will be decoded; the PoU pairs are computed for these
        rows only (every other row gets none) and the item's qmask restricts the decoded nodes to them."""
        from ariadne.dataloader.pointcloud_patches import build_cells
        from ariadne.joint.patch_cache import bbox
        t = {}
        pts = np.asarray(pts32, np.float64)
        t0 = time.time()
        cells = build_cells(pts, N_MAX, BASE_DIV, MAX_DEPTH)
        t["octree"] = time.time() - t0
        L = len(cells.count)
        log_(f"octree: {L:,} leaves for {len(pts):,} points ({len(pts) / L:.2f} per leaf), depth "
             f"{int(cells.depth.min())}-{int(cells.depth.max())}, {t['octree']:.0f} s, maxrss {maxrss_gb():.1f} GB")
        t0 = time.time()
        src, dst = knn_src_dst(cells.center, cells.half, KNN, workers=workers)
        ptr = np.searchsorted(dst, np.arange(L + 1)).astype(np.int64)
        del dst
        t["knn"] = time.time() - t0
        log_(f"kNN graph: {len(src):,} edges ({len(src) / L:.2f} per leaf), {t['knn']:.0f} s")
        own = np.empty(len(pts), np.int32)
        own[cells.idx] = np.repeat(np.arange(L, dtype=np.int32), cells.count)
        t0 = time.time()
        if query is None:
            pptr, pleaf, n_miss = pou_pairs_all(np.asarray(pts32, np.float32), cells.center, cells.half, cells.depth,
                                                own, procs=procs)
        else:
            query = np.asarray(query, np.int64)
            if len(query) > 1 and (np.diff(query) <= 0).any():
                raise ValueError("query rows must be strictly increasing")
            qptr, pleaf, n_miss = pou_pairs_all(np.ascontiguousarray(np.asarray(pts32, np.float32)[query]),
                                                cells.center, cells.half, cells.depth, own[query], procs=procs)
            cnt = np.zeros(len(pts), np.int64)
            cnt[query] = np.diff(qptr)
            pptr = np.zeros(len(pts) + 1, np.int64)
            np.cumsum(cnt, out=pptr[1:])
            del cnt, qptr
        t["pairs"] = time.time() - t0
        nq = len(pts) if query is None else len(query)
        log_(f"PoU pairs: {len(pleaf):,} ({len(pleaf) / nq:.2f} per decoded point; own added for {n_miss}), "
             f"{t['pairs']:.0f} s, maxrss {maxrss_gb():.1f} GB")
        it = cls(pts, cells, src, ptr, pptr, pleaf, bbox(pts)[1])
        if query is not None:
            it.qmask = np.zeros(len(pts), bool)
            it.qmask[query] = True
        it.own, it.timings = own, t
        return it

    # ── windows ────────────────────────────────────────────────────────────
    def core_points(self, core):
        c = self.cells
        rows, _ = csr_gather(np.append(c.start, len(c.idx)), c.idx, core)
        return rows

    def window_of(self, core, mark=None):
        """core (sorted leaf ids) -> (W sorted leaf ids, N0 size, hop sizes)."""
        q = self.core_points(core)
        cand, _ = csr_gather(self.pptr, self.pleaf, q)
        n0 = np.union1d(np.unique(cand), core)
        W, sizes = in_ball(n0, HOPS, self.ptr, self.src, self.L, mark=mark)
        return W, len(n0), sizes

    def geometry(self, W, core):
        """Window geometry (region_patches.leaves_geometry layout) of leaves W (sorted) decoding the points of the
        core leaves (sorted subset of W): every core point exactly once, every needed leaf with its item in-edges."""
        from ariadne.dataloader.pointcloud_patches import canonical
        from ariadne.dataloader.region_patches import _pad3
        c = self.cells
        W = np.asarray(W, np.int64)
        Lw = len(W)
        gmap = np.full(self.L, -1, np.int64)
        gmap[W] = np.arange(Lw)
        pos, mask, idx = canonical(self.pts, c, N_MAX, leaves=W)
        cen, hal = c.center[W], c.half[W]
        # edges: in-edges of every window leaf whose source is in the window, sorted by (dst, src)
        s_g, lens = csr_gather(self.ptr, self.src, W)
        d_l = np.repeat(np.arange(Lw, dtype=np.int64), lens)
        s_l = gmap[s_g]
        keep = s_l >= 0
        s_l, d_l = s_l[keep], d_l[keep]
        rel = (cen[s_l] - cen[d_l]) / hal[d_l][:, None]
        logr = np.log(hal[s_l] / hal[d_l])
        # queries: the core leaves' points, (leaf, slot) order
        qsel = gmap[np.asarray(core, np.int64)]
        if (qsel < 0).any():
            raise RuntimeError("core leaf outside its window")
        rows, cols = np.nonzero(mask[qsel])
        q_leaf, q_slot = qsel[rows], cols.astype(np.int64)
        q_gidx = idx[q_leaf, q_slot]
        if self.qmask is not None:                         # --decode-rows subset: the paper's nodes only
            keep = self.qmask[q_gidx]
            q_leaf, q_slot, q_gidx = q_leaf[keep], q_slot[keep], q_gidx[keep]
        p_g, plen = csr_gather(self.pptr, self.pleaf, q_gidx)
        p_pt = np.repeat(np.arange(len(q_gidx), dtype=np.int64), plen)
        p_leaf = gmap[p_g.astype(np.int64)]
        if (p_leaf < 0).any():
            raise RuntimeError("PoU candidate outside the window")
        u = (self.pts[q_gidx[p_pt]] - cen[p_leaf]) / hal[p_leaf][:, None]
        geo = dict(leaf_pos=pos, leaf_mask=mask, leaf_logh=np.log(hal).astype(np.float32),
                   leaf_logn=np.log(np.maximum(c.count[W].astype(np.float64), 1.0)).astype(np.float32),
                   e_src=s_l, e_dst=d_l, e_rel=_pad3(rel).astype(np.float32), e_logr=logr.astype(np.float32),
                   p_pt=p_pt, p_leaf=p_leaf, p_u=_pad3(u).astype(np.float32), p_own=p_leaf == q_leaf[p_pt],
                   q_leaf=q_leaf, q_slot=q_slot, q_gidx=q_gidx, n_q=len(q_gidx))
        return geo, idx


def kd_cores(center, target, ids=None):
    """Leaves -> cores of <= target leaves by recursive median splits of the leaf centres along the longest side."""
    stack = [np.arange(len(center), dtype=np.int64) if ids is None else np.asarray(ids, np.int64)]
    out = []
    while stack:
        ids = stack.pop()
        if len(ids) <= target:
            out.append(np.sort(ids))
            continue
        cc = center[ids]
        ax = int(np.argmax(cc.max(0) - cc.min(0)))
        m = len(ids) // 2
        part = np.argpartition(cc[:, ax], m)
        stack += [ids[part[m:]], ids[part[:m]]]
    return out


def plan_windows(item, core_target, max_window, log_=log):
    """k-d cores of <= core_target leaves, split further until every window (6-hop in-ball of the core's PoU
    candidates) has <= max_window leaves. -> list of dict(core, W, n0, hops)."""
    todo = kd_cores(item.cells.center, core_target)
    mark = np.zeros(item.L, bool)
    out = []
    while todo:
        core = todo.pop(0)
        W, n0, sizes = item.window_of(core, mark=mark)
        if len(W) > max_window and len(core) > 1024:
            todo[:0] = kd_cores(item.cells.center, (len(core) + 1) // 2, ids=core)
            continue
        out.append(dict(core=core, W=W, n0=n0, hops=sizes))
    seen = np.zeros(item.L, np.int64)
    for w in out:
        seen[w["core"]] += 1
    if not (seen == 1).all():
        raise RuntimeError("cores do not partition the leaves")
    return out


# ──────────────────────────────────────────────────────────────────────────────
# model
# ──────────────────────────────────────────────────────────────────────────────
class Runner:
    """The checkpoint's model with eval_joint's precision settings; encode / decode split for the timings."""

    def __init__(self, ckpt, precision=None, chunk=1 << 18):
        import torch
        from ariadne.joint.model import build_from_checkpoint
        self.torch = torch
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.cfg = ck["config"]
        m = self.cfg["model"]
        if (int(m["enc_ctx_kw"]["n_layers"]), int(m["dec_kw"]["mix_layers"])) != (ENC_HOPS_MODEL, MIX_HOPS_MODEL):
            raise ValueError("the window halos assume 2 encoder-context and 4 decoder-mixer hops")
        self.model = build_from_checkpoint(ck, self.dev)
        if self.model.phase != "B":
            raise ValueError("expected a phase-B checkpoint")
        prec = precision or self.cfg.get("precision", {}).get("precision", "bf16")
        self.mode = "bf16" if (prec == "bf16" and self.dev.type == "cuda") else "fp32"
        self.chunk = int(chunk)
        self.step = int(ck["step"])
        self.gpu = torch.cuda.get_device_name(0) if self.dev.type == "cuda" else "cpu"

    def sync(self):
        if self.dev.type == "cuda":
            self.torch.cuda.synchronize()

    def batch(self, w):
        from ariadne.joint.mixture import prepare
        from ariadne.joint.windows import collate_windows
        return prepare(collate_windows([w]), self.dev)

    def encode_decode(self, b):
        """JointTokenizer.reconstruct (phase B) split: -> (pred y (Q,) f64, morph (L,), amp (L,), s_enc, s_dec)."""
        from ariadne.model.mixed_precision import precision_mode
        torch = self.torch
        self.sync()
        t0 = time.time()
        with torch.no_grad(), precision_mode(self.mode, self.dev):
            tk = self.model.tokens(b, use_ctx=True)
        self.sync()
        t1 = time.time()
        with torch.no_grad(), precision_mode(self.mode, self.dev):
            out, _ = self.model.decode_ctx(tk["z"], b, chunk=self.chunk)
        self.sync()
        t2 = time.time()
        return (out.double().cpu().numpy(), tk["morph_idx"].cpu().numpy(), tk["amp_idx"].cpu().numpy(), t1 - t0,
                t2 - t1)

    def decode_tokens(self, b, mi, ai):
        """Decode from stored token indices only (latents rebuilt as quantize() builds them)."""
        from ariadne.model.mixed_precision import precision_mode
        torch = self.torch
        tok = self.model.tok
        mi = torch.as_tensor(mi, device=self.dev).long()
        ai = torch.as_tensor(ai, device=self.dev).long()
        mq = tok.morph_q
        m = mq.embed[mi].float() / float(mq.scale) if hasattr(mq, "embed") else \
            mq.indices_to_codes(mi).float().reshape(len(mi), -1)
        amp = tok.amp_q.indices_to_codes(ai).float().reshape(len(ai), -1)[:, 0]
        z = torch.cat([m * float(tok.fsq_scale), (amp * float(tok.amp_scale))[:, None]], dim=1)
        self.sync()
        t0 = time.time()
        with torch.no_grad(), precision_mode(self.mode, self.dev):
            out, _ = self.model.decode_ctx(z, b, chunk=self.chunk)
        self.sync()
        return out.double().cpu().numpy(), time.time() - t0, z

    def peak_reset(self):
        if self.dev.type == "cuda":
            self.torch.cuda.reset_peak_memory_stats()

    def peak(self):
        if self.dev.type != "cuda":
            return 0.0, 0.0
        t = self.torch.cuda
        return t.max_memory_allocated() / 2 ** 30, t.max_memory_reserved() / 2 ** 30


def window_dict(geo, idx, y, name, field, extent):
    from ariadne.joint.windows import finish
    return finish(geo, idx, y, 1.0, dict(ds=name, field=field), extent=extent)


# ──────────────────────────────────────────────────────────────────────────────
# raw data
# ──────────────────────────────────────────────────────────────────────────────
def read_full(name, member):
    """Every valid node of the item (the converter's pool: finite rows, not a drop_zero_rows placeholder), the
    paper's subset as positions in that pool, and the read notes."""
    import h5py
    from ariadne.joint.converters.h5_schema import _pool_mask, layout_of, point_spec, subsample_seed
    e = registry_entry(name)
    path = Path(e["source"]) / item_file(name, member)
    pp, fm, _ = layout_of(e)
    spec = point_spec(e)
    t0 = time.time()
    with h5py.File(str(path), "r") as h:
        attrs = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in h.attrs.items()}
        pts = np.stack([np.asarray(h[p][()], dtype=np.float32) for p in pp], 1)
        vals = {f: np.asarray(h[p][()], dtype=np.float32) for f, p in fm.items()}
    t_read = time.time() - t0
    keep, cnt = _pool_mask(pts, vals, dict(e.get("special") or {}))
    pool = np.flatnonzero(keep)
    n = int(spec["n"])
    if spec["mode"] == "prefix":
        if attrs.get("point_order") != "shuffled":
            raise ValueError(f"{path}: prefix mode needs point_order == shuffled")
        sub_pos = np.arange(min(n, len(pool)), dtype=np.int64)          # the first n pool rows
    else:
        if len(pool) > n:
            sel = np.sort(np.random.default_rng(subsample_seed(spec["seed"], path.stem)).choice(pool, size=n,
                                                                                                  replace=False))
            sub_pos = np.searchsorted(pool, sel)
        else:
            sub_pos = np.arange(len(pool), dtype=np.int64)
    X = np.stack([vals[f][pool] for f in e["fields"]], 1)
    P = np.ascontiguousarray(pts[pool])
    info = dict(file=str(path), n_source=int(len(pts)), n_valid=int(len(pool)), excluded=cnt, read_s=t_read,
                point_order=attrs.get("point_order"), subset_mode=spec["mode"], subset_n=int(len(sub_pos)))
    return P, X, list(e["fields"]), sub_pos, info, pool


def surface_points(name, member, max_points=None, seed=0):
    """Body surface nodes of the item (geometry/surface_points_*, finite rows) for the near-body distance."""
    import h5py
    e = registry_entry(name)
    path = Path(e["source"]) / item_file(name, member)
    with h5py.File(str(path), "r") as h:
        S = np.stack([np.asarray(h[f"geometry/surface_points_{c}"][()], np.float32) for c in "xyz"], 1)
    S = S[np.isfinite(S).all(1)]
    if max_points and len(S) > max_points:
        S = S[np.sort(np.random.default_rng(seed).choice(len(S), max_points, replace=False))]
    return S


# ──────────────────────────────────────────────────────────────────────────────
# subset: the paper's 262,144-point item, whole-item (eval_joint) vs this script's windows
# ──────────────────────────────────────────────────────────────────────────────
def load_eval_joint():
    import importlib.util
    spec = importlib.util.spec_from_file_location("eval_joint_fv", str(HERE / "eval_joint.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def subset(a):
    import torch
    from ariadne.dataloader.pointcloud_patches import build_cells, canonical
    from ariadne.dataloader.region_patches import knn_edges, leaves_geometry, pou_pairs
    from ariadne.joint.converters.h5_schema import layout_of, point_spec, read_item_sub
    from ariadne.joint.patch_cache import bbox
    EJ = load_eval_joint()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    name = a.dataset
    items = paper_items(name, getattr(a, "paper_eval", None))
    pk = items[int(a.item)]
    e = registry_entry(name)
    path = Path(e["source"]) / item_file(name, pk["member"])
    pp, fm, _ = layout_of(e)
    pts32, vals, _, _ = read_item_sub(path, pp, fm, point_spec(e), e.get("special"))
    fields = list(e["fields"])
    t0 = time.time()                                     # this script's geometry first: it forks (no CUDA yet)
    it = Item.build(pts32, workers=8, procs=8)
    t_item = time.time() - t0
    R = Runner(a.ckpt, precision=a.precision)
    codec, csrc = codec_for(name, R.cfg, items)
    X = np.stack([vals[f] for f in fields], 1)                       # (n, F) physical f32 (as the test shard)
    Y = codec.forward_fields(fields, X, axis=1)                      # (n, F) y space f32
    pts = np.asarray(pts32, np.float64)
    ext = bbox(pts32)[1]
    rec = dict(dataset=name, item=pk["item"], member=pk["member"], file=str(path), n=int(len(pts)), extent=ext,
               codec_source=csrc, gpu=R.gpu, precision=R.mode, ckpt_step=R.step, paper=pk["rel_l1"],
               paper_mean=pk["mean_rel_l1"])
    # (a) whole item exactly as eval_joint.eval_point_item (cache leaves == build_cells, sidecar pairs == pou_pairs)
    t0 = time.time()
    cells = build_cells(pts, N_MAX, BASE_DIV, MAX_DEPTH)
    pos, mask, idx = canonical(pts, cells, N_MAX)
    geo = leaves_geometry(pos, mask, idx, cells.center, cells.half, cells.depth, cells.count, pts, OVERLAP, KNN,
                          workers=8)
    rec["whole_geometry_s"] = time.time() - t0
    L = len(cells.count)
    rec["n_leaves"] = int(L)
    ev = EJ.Evaluator(R.model, R.dev, R.mode, n_max=N_MAX)
    ws = [window_dict(geo, idx, Y[:, fi], name, f, ext) for fi, f in enumerate(fields)]
    R.peak_reset()
    t0 = time.time()
    preds, toks = ev.run(ws)
    rec["whole_model_s"] = time.time() - t0
    rec["whole_peak_gb"] = R.peak()
    q = geo["q_gidx"]
    A = {}
    for fi, f in enumerate(fields):
        xp = codec.inverse(f, preds[fi])
        xt = X[q, fi].astype(np.float64)
        A[f] = dict(abs_err=float(np.abs(xp - xt).sum()), abs_true=float(np.abs(xt).sum()), pred=xp,
                    y=preds[fi], mi=toks[fi][0], ai=toks[fi][1])
    rec["whole"] = {f: 100 * v["abs_err"] / v["abs_true"] for f, v in A.items()}
    rec["whole_mean"] = float(np.mean(list(rec["whole"].values())))
    rec["whole_vs_paper"] = {f: dict(abs_err_ratio=A[f]["abs_err"] / pk["fields"][f]["abs_err"],
                                     abs_true_ratio=A[f]["abs_true"] / pk["fields"][f]["abs_true"]) for f in fields}
    log(f"(a) whole item: {L:,} leaves; rel-L1 " + ", ".join(f"{f} {v:.4f}" for f, v in rec["whole"].items())
        + f" (mean {rec['whole_mean']:.4f}; paper {pk['mean_rel_l1']:.4f})")
    # (b) this script's machinery on the same item: library-identical geometry, then exact core-and-halo windows
    rec["item_build_s"] = t_item
    src0, dst0, _, _ = knn_edges(cells.center, cells.half, KNN)
    own = np.empty(len(pts), np.int64)
    own[cells.idx] = np.repeat(np.arange(L), cells.count)
    qi0, lj0, _, _ = pou_pairs(pts, cells.center, cells.half, cells.depth, OVERLAP, own=own, workers=8)
    rec["identical_geometry"] = dict(
        cells=bool(np.array_equal(it.cells.idx, cells.idx) and np.array_equal(it.cells.count, cells.count)
                   and np.array_equal(it.cells.center, cells.center)),
        edges=bool(np.array_equal(it.src, src0) and np.array_equal(np.repeat(np.arange(L), np.diff(it.ptr)), dst0)),
        pairs=bool(np.array_equal(it.pleaf, lj0) and np.array_equal(np.repeat(np.arange(len(pts)), np.diff(it.pptr)),
                                                                     qi0)),
        extent=bool(it.extent == ext))
    log("(b) geometry identical to the library functions:", rec["identical_geometry"])
    plan = plan_windows(it, a.core, a.max_window)
    rec["windows"] = [dict(core=len(w["core"]), W=len(w["W"]), n0=w["n0"], hops=w["hops"]) for w in plan]
    log(f"(b) {len(plan)} windows: cores {[len(w['core']) for w in plan]}, windows {[len(w['W']) for w in plan]}")
    Bp = {f: np.full(len(pts), np.nan) for f in fields}
    Bm = {f: np.full(L, -1, np.int64) for f in fields}
    Ba = {f: np.full(L, -1, np.int64) for f in fields}
    for w in plan:
        g, ix = it.geometry(w["W"], w["core"])
        cl = np.searchsorted(w["W"], w["core"])
        for fi, f in enumerate(fields):
            b = R.batch(window_dict(g, ix, Y[:, fi], name, f, it.extent))
            yp, mi, ai, _, _ = R.encode_decode(b)
            Bp[f][g["q_gidx"]] = yp
            Bm[f][w["core"]] = mi[cl]
            Ba[f][w["core"]] = ai[cl]
    cmp = {}
    for fi, f in enumerate(fields):
        if np.isnan(Bp[f]).any():
            raise RuntimeError("windows left points undecoded")
        ya = np.full(len(pts), np.nan)
        ya[q] = A[f]["y"]
        xp = codec.inverse(f, Bp[f])
        xt = X[:, fi].astype(np.float64)
        ma = np.full(L, -1, np.int64); aa = np.full(L, -1, np.int64)
        ma[np.arange(L)] = A[f]["mi"]; aa[np.arange(L)] = A[f]["ai"]
        cmp[f] = dict(rel_l1=100 * float(np.abs(xp - xt).sum() / np.abs(xt).sum()),
                      max_abs_dy=float(np.abs(Bp[f] - ya).max()), frac_y_differ=float((Bp[f] != ya).mean()),
                      tokens_identical=float(((Bm[f] == ma) & (Ba[f] == aa)).mean()))
    rec["windowed"] = cmp
    rec["windowed_mean"] = float(np.mean([v["rel_l1"] for v in cmp.values()]))
    log("(b) windowed vs whole: " + "; ".join(f"{f} rel-L1 {v['rel_l1']:.4f} max|dy| {v['max_abs_dy']:.2e} tokens "
                                             f"{100 * v['tokens_identical']:.3f}%" for f, v in cmp.items()))
    # (c) frame: log h shifted by + log(s) (leaves presented s times larger relative to the item)
    rec["frames"] = {}
    for s in [float(x) for x in a.frames.split(",") if x]:
        ws = [window_dict(geo, idx, Y[:, fi], name, f, ext / s) for fi, f in enumerate(fields)]
        preds, _ = ev.run(ws)
        r = {f: 100 * float(np.abs(codec.inverse(f, preds[fi]) - X[q, fi]).sum() / np.abs(X[q, fi].astype(
            np.float64)).sum()) for fi, f in enumerate(fields)}
        rec["frames"][f"{s:g}"] = dict(per_field=r, mean=float(np.mean(list(r.values()))))
        log(f"(c) frame s={s:g}: mean {rec['frames'][f'{s:g}']['mean']:.4f} " + ", ".join(f"{f} {v:.3f}" for f, v in r.items()))
    np.savez_compressed(out / "subset_pred.npz", q=q, **{f"whole_{f}": A[f]["pred"].astype(np.float32) for f in fields},
                        **{f"win_{f}": codec.inverse(f, Bp[f]).astype(np.float32) for f in fields})
    (out / "subset.json").write_text(json.dumps(rec, indent=1, default=float))
    log("wrote", out / "subset.json")


# ──────────────────────────────────────────────────────────────────────────────
# prep: the whole sample's geometry + window plan (CPU)
# ──────────────────────────────────────────────────────────────────────────────
GEOM_FILES = ("pts", "vals", "sdf", "sub_pos", "perm", "start", "count", "center", "half", "depth", "src", "ptr",
              "pptr", "pleaf")
PLAN_FILES = ("core_ptr", "core_ids", "win_ptr", "win_ids")


def save_plan(gdir, plan, args_rec):
    def cat(key):
        lens = [len(w[key]) for w in plan]
        return np.concatenate([[0], np.cumsum(lens)]).astype(np.int64), np.concatenate([w[key] for w in plan]).astype(
            np.int32)
    cp, ci = cat("core")
    wp, wi = cat("W")
    for k, v in dict(core_ptr=cp, core_ids=ci, win_ptr=wp, win_ids=wi).items():
        np.save(gdir / f"{k}.npy", v)
    W = np.array([len(w["W"]) for w in plan])
    C = np.array([len(w["core"]) for w in plan])
    rec = dict(args=args_rec, n_windows=len(plan), core_leaves=dict(min=int(C.min()), max=int(C.max()),
                                                                     mean=float(C.mean())),
               window_leaves=dict(min=int(W.min()), max=int(W.max()), mean=float(W.mean()), sum=int(W.sum())),
               overhead=float(W.sum() / C.sum()),
               windows=[dict(core=int(len(w["core"])), W=int(len(w["W"])), n0=int(w["n0"]), hops=[int(h) for h in
                                                                                                  w["hops"]])
                        for w in plan])
    (gdir / "plan.json").write_text(json.dumps(rec, indent=1))
    return rec


def load_item(gdir, mmap=None):
    """Item from a prep directory (arrays loaded into RAM unless mmap='r')."""
    from types import SimpleNamespace
    g = {k: np.load(gdir / f"{k}.npy", mmap_mode=mmap) for k in GEOM_FILES}
    meta = json.loads((gdir / "meta.json").read_text())
    cells = SimpleNamespace(idx=g["perm"], start=g["start"], count=g["count"], center=g["center"], half=g["half"],
                            depth=g["depth"])
    it = Item(g["pts"], cells, g["src"], g["ptr"], g["pptr"], g["pleaf"], meta["extent"])
    return it, g, meta


def load_plan(gdir):
    p = {k: np.load(gdir / f"{k}.npy") for k in PLAN_FILES}
    n = len(p["core_ptr"]) - 1
    return [dict(core=p["core_ids"][p["core_ptr"][i]:p["core_ptr"][i + 1]].astype(np.int64),
                 W=p["win_ids"][p["win_ptr"][i]:p["win_ptr"][i + 1]].astype(np.int64)) for i in range(n)]


def prep(a):
    import h5py
    gdir = Path(a.out)
    gdir.mkdir(parents=True, exist_ok=True)
    name = a.dataset
    items = paper_items(name)
    pk = items[int(a.item)]
    t_all = time.time()
    P, X, fields, sub_pos, info, pool = read_full(name, pk["member"])
    log(f"{name} member {pk['member']}: {info['n_valid']:,} valid nodes of {info['n_source']:,} (excluded "
        f"{info['excluded']}), read {info['read_s']:.0f} s, maxrss {maxrss_gb():.1f} GB")
    with h5py.File(info["file"], "r") as h:                # the file's unsigned distance to the body, every node
        sdf_all = np.asarray(h["geometry/volume_points_sdf"][()], np.float32)
        h_attrs = {k: (v.decode() if isinstance(v, bytes) else str(v)) for k, v in h.attrs.items()}
    sdf = sdf_all[pool]
    del sdf_all
    for k, v in dict(pts=P, vals=X, sdf=sdf, sub_pos=sub_pos).items():
        np.save(gdir / f"{k}.npy", v)
    it = Item.build(P, workers=a.workers, procs=a.workers)
    c = it.cells
    for k, v in dict(perm=c.idx.astype(np.int32), start=c.start.astype(np.int64), count=c.count.astype(np.int32),
                     center=c.center, half=c.half, depth=c.depth, src=it.src, ptr=it.ptr, pptr=it.pptr,
                     pleaf=it.pleaf).items():
        np.save(gdir / f"{k}.npy", v)
    t0 = time.time()
    plan = plan_windows(it, a.core, a.max_window)
    t_plan = time.time() - t0
    prec = save_plan(gdir, plan, dict(core=a.core, max_window=a.max_window))
    log(f"plan: {prec['n_windows']} windows, window leaves {prec['window_leaves']}, overhead {prec['overhead']:.2f}x, "
        f"{t_plan:.0f} s")
    meta = dict(dataset=name, item=pk["item"], member=pk["member"], fields=fields, file_attrs=h_attrs, read=info,
                N=it.N, L=it.L, n_edges=int(len(it.src)), n_pairs=int(len(it.pleaf)), extent=it.extent,
                leaf=dict(n_max=N_MAX, base_div=BASE_DIV, max_depth=MAX_DEPTH, knn=KNN, overlap=OVERLAP),
                depth_range=[int(c.depth.min()), int(c.depth.max())],
                count_hist=np.bincount(c.count.astype(np.int64), minlength=N_MAX + 1).tolist(),
                max_depth_overflow_leaves=int(((c.depth == MAX_DEPTH)).sum()),
                timings=dict(**it.timings, plan=t_plan, total=time.time() - t_all), maxrss_gb=maxrss_gb(),
                bbox=[P.min(0).tolist(), P.max(0).tolist()], subset_n=int(len(sub_pos)), paper=pk)
    (gdir / "meta.json").write_text(json.dumps(meta, indent=1, default=float))
    log(f"prep done: {it.L:,} leaves, {len(it.src):,} edges, {len(it.pleaf):,} pairs; total "
        f"{meta['timings']['total']:.0f} s, maxrss {maxrss_gb():.1f} GB")


def replan(a):
    gdir = Path(a.geom)
    it, _, _ = load_item(gdir)
    t0 = time.time()
    plan = plan_windows(it, a.core, a.max_window)
    prec = save_plan(gdir, plan, dict(core=a.core, max_window=a.max_window))
    meta = json.loads((gdir / "meta.json").read_text())
    meta["timings"]["plan"] = time.time() - t0
    (gdir / "meta.json").write_text(json.dumps(meta, indent=1, default=float))
    log(f"replan: {prec['n_windows']} windows, window leaves {prec['window_leaves']}, overhead {prec['overhead']:.2f}x")


# ──────────────────────────────────────────────────────────────────────────────
# run: encode + decode every window (GPU)
# ──────────────────────────────────────────────────────────────────────────────
def stage(gdir, files):
    """Copy the prep files to node-local $TMPDIR once (Lustre is read once)."""
    import shutil
    tmp = os.environ.get("TMPDIR")
    if not tmp:
        return gdir
    dst = Path(tmp) / "fv_geom"
    dst.mkdir(exist_ok=True)
    t0 = time.time()
    nb = 0
    for f in files:
        src = gdir / f
        if not (dst / f).exists():
            shutil.copyfile(src, dst / f)
        nb += src.stat().st_size
    log(f"staged {nb / 1e9:.1f} GB to {dst} in {time.time() - t0:.0f} s")
    return dst


def run(a):
    import concurrent.futures as cf
    import torch
    gdir = Path(a.geom)
    out = Path(a.out)
    (out / "win").mkdir(parents=True, exist_ok=True)
    files = [f"{k}.npy" for k in GEOM_FILES + PLAN_FILES] + ["meta.json", "plan.json"]
    ldir = stage(gdir, files)
    t0 = time.time()
    it, g, meta = load_item(ldir)
    plan = load_plan(ldir)
    name, fields = meta["dataset"], meta["fields"]
    if a.fields:
        fields = [f for f in fields if f in a.fields.split(",")]
    t_load = time.time() - t0
    log(f"{name}: {it.N:,} nodes, {it.L:,} leaves, {len(plan)} windows; loaded in {t_load:.0f} s, maxrss "
        f"{maxrss_gb():.1f} GB")
    R = Runner(a.ckpt, precision=a.precision, chunk=a.chunk)
    codec, csrc = codec_for(name, R.cfg)
    fi_all = meta["fields"]
    Y = {f: codec.forward(f, g["vals"][:, fi_all.index(f)]) for f in fields}       # (N,) y space f32 per field
    if a.decode_rows == "subset":                  # encode every leaf, decode the paper's subset nodes only
        it.qmask = np.zeros(it.N, bool)
        it.qmask[np.asarray(g["sub_pos"], np.int64)] = True
    for k in ("vals", "sdf", "pts", "sub_pos"):                                    # Item keeps a float64 copy of pts
        g.pop(k, None)
    ext = it.extent / float(a.frame_scale)
    todo = list(range(len(plan)))
    if a.windows:
        todo = [int(x) for x in a.windows.split(",")]
    k, n = (int(x) for x in a.shard.split("/"))
    todo = todo[k::n]
    todo = [w for w in todo if not (out / "win" / f"w{w:04d}.npz").exists()]
    log(f"shard {a.shard}: {len(todo)} windows to do; fields {fields}; frame scale {a.frame_scale:g}; GPU {R.gpu}; "
        f"precision {R.mode}")
    run_rec = dict(gpu=R.gpu, precision=R.mode, ckpt=a.ckpt, ckpt_step=R.step, codec_source=csrc, shard=a.shard,
                   decode_rows=a.decode_rows,
                   frame_scale=a.frame_scale, fields=fields, chunk=a.chunk, load_s=t_load, host=os.uname().nodename,
                   job=os.environ.get("SLURM_JOB_ID"))
    pool = cf.ThreadPoolExecutor(1)

    def build(wi):
        t = time.time()
        w = plan[wi]
        geo, idx = it.geometry(w["W"], w["core"])
        return wi, geo, idx, time.time() - t

    fut = pool.submit(build, todo[0]) if todo else None
    t_main = time.time()
    for j, wi in enumerate(todo):
        wi, geo, idx, t_geo = fut.result()
        fut = pool.submit(build, todo[j + 1]) if j + 1 < len(todo) else None
        w = plan[wi]
        cl = np.searchsorted(w["W"], w["core"])
        res = dict(q=geo["q_gidx"].astype(np.int64), core=w["core"].astype(np.int32))
        tm = dict(geometry=t_geo, batch=0.0, encode=0.0, decode=0.0)
        R.peak_reset()
        b = None
        for f in fields:
            t1 = time.time()
            if b is None:
                b = R.batch(window_dict(geo, idx, Y[f], name, f, ext))
            else:                                          # same geometry: swap the leaf values only
                lv = np.where(geo["leaf_mask"], Y[f][np.maximum(idx, 0)], 0.0).astype(np.float32)
                b["leaf_val"] = torch.from_numpy(lv).to(R.dev)
            tm["batch"] += time.time() - t1
            yp, mi, ai, te, td = R.encode_decode(b)
            tm["encode"] += te
            tm["decode"] += td
            res[f"pred_{f}"] = codec.inverse(f, yp).astype(np.float32)
            res[f"morph_{f}"] = mi[cl].astype(np.int16)
            res[f"amp_{f}"] = ai[cl].astype(np.int16)
        pk_alloc, pk_res = R.peak()
        del b
        tm.update(peak_alloc_gb=pk_alloc, peak_reserved_gb=pk_res, n_leaves=int(len(w["W"])),
                  n_core=int(len(w["core"])), n_q=int(geo["n_q"]), n_pairs=int(len(geo["p_pt"])),
                  n_edges=int(len(geo["e_src"])))
        np.savez(out / "win" / f".w{wi:04d}.tmp.npz", timings=json.dumps(tm), **res)
        os.replace(out / "win" / f".w{wi:04d}.tmp.npz", out / "win" / f"w{wi:04d}.npz")
        log(f"window {wi} ({j + 1}/{len(todo)}): {len(w['W']):,} leaves ({len(w['core']):,} core, {geo['n_q']:,} "
            f"nodes, {len(geo['p_pt']):,} pairs, {len(geo['e_src']):,} edges): geometry {t_geo:.1f} s, encode "
            f"{tm['encode']:.1f} s, decode {tm['decode']:.1f} s, peak {pk_alloc:.1f} / {pk_res:.1f} GB, maxrss "
            f"{maxrss_gb():.1f} GB")
        del geo, idx, res
    run_rec.update(wall_main=time.time() - t_main, maxrss_gb=maxrss_gb(), n_done=len(todo))
    (out / f"run_shard{k}of{n}_{os.environ.get('SLURM_JOB_ID', 'x')}.json").write_text(json.dumps(run_rec, indent=1))
    log("run done", run_rec)


def collect(out, it_L, fields, N=None):
    """Window outputs -> recon {f: (N,) f32}, tokens {f: (morph (L,), amp (L,))}, per-window timings."""
    files = sorted((Path(out) / "win").glob("w*.npz"))
    rec, tok, tms = {}, {}, []
    for fp in files:
        z = np.load(fp)
        q, core = z["q"], z["core"]
        if N is None:
            raise ValueError("N needed")
        for f in fields:
            if f not in rec:
                rec[f] = np.full(N, np.nan, np.float32)
                tok[f] = (np.full(it_L, -1, np.int16), np.full(it_L, -1, np.int16))
            if not np.isnan(rec[f][q]).all():
                raise RuntimeError(f"{fp.name}: node decoded twice")
            rec[f][q] = z[f"pred_{f}"]
            tok[f][0][core] = z[f"morph_{f}"]
            tok[f][1][core] = z[f"amp_{f}"]
        tms.append(dict(window=int(fp.stem[1:]), **json.loads(str(z["timings"]))))
    return rec, tok, tms


def verify(a):
    """Decode chosen windows from the stored token indices only and compare with the stored reconstruction."""
    gdir, out = Path(a.geom), Path(a.out)
    files = [f"{k}.npy" for k in GEOM_FILES + PLAN_FILES] + ["meta.json", "plan.json"]
    ldir = stage(gdir, files)
    it, g, meta = load_item(ldir)
    plan = load_plan(ldir)
    name, fields = meta["dataset"], meta["fields"]
    rec, tok, _ = collect(out, it.L, fields, N=it.N)
    for f in fields:
        if np.isnan(rec[f]).any() or (tok[f][0] < 0).any():
            raise RuntimeError(f"{f}: run incomplete ({int(np.isnan(rec[f]).sum())} nodes, "
                               f"{int((tok[f][0] < 0).sum())} tokens missing)")
    R = Runner(a.ckpt, precision=a.precision, chunk=a.chunk)
    codec, _ = codec_for(name, R.cfg)
    ext = it.extent / float(a.frame_scale)
    wins = [int(x) for x in a.windows.split(",")] if a.windows else \
        sorted(set(np.linspace(0, len(plan) - 1, a.n_windows).round().astype(int).tolist()))
    vf = a.fields.split(",") if a.fields else fields
    out_rec = []
    zero = np.zeros(it.N, np.float32)
    for wi in wins:
        w = plan[wi]
        geo, idx = it.geometry(w["W"], w["core"])
        b = R.batch(window_dict(geo, idx, zero, name, "tokens-only", ext))      # no values: tokens only
        for f in vf:
            yd, sec, _ = R.decode_tokens(b, tok[f][0][w["W"]], tok[f][1][w["W"]])
            xd = codec.inverse(f, yd)
            xr = rec[f][geo["q_gidx"]].astype(np.float64)
            r = dict(window=wi, field=f, n=int(len(xd)), max_abs=float(np.abs(xd - xr).max()),
                     rel_l1_diff=float(np.abs(xd - xr).sum() / np.abs(xr).sum()),
                     frac_differ_f32=float((xd.astype(np.float32) != rec[f][geo["q_gidx"]]).mean()), seconds=sec)
            out_rec.append(r)
            log(f"verify window {wi} {f}: max |d| {r['max_abs']:.3e}, rel-L1 diff {r['rel_l1_diff']:.3e}, f32 values "
                f"differ {100 * r['frac_differ_f32']:.4f} %")
        del b
    (out / "verify.json").write_text(json.dumps(dict(windows=wins, results=out_rec, gpu=R.gpu), indent=1))


# ──────────────────────────────────────────────────────────────────────────────
# batch: every test item of a point dataset whole (Dec 2026, opt-in). One job = a shard of the paper's test items; a
# forked CPU producer (started before CUDA: pou_pairs_all forks again) reads + builds the geometry and window plan of
# the next items into node-local $TMPDIR while the GPU consumer encodes / decodes the current one. Per item: the whole
# reconstruction scored on every node and on the paper's subset rows, the paper's subset-alone numbers from
# <ds>_items.npz, leaves / bits, timings; tokens (int16 per leaf and field) kept in tokens/i<item>.npz.
# ──────────────────────────────────────────────────────────────────────────────
TOKEN_BITS, MORPH_CODES, AMP_CODES = 23, 8192, 1024


def _batch_producer(name, members, tmp_root, core, max_window, procs, q, decode_rows="all"):
    try:
        from ariadne.dataloader.pointcloud_patches import build_cells
        for item, member in members:
            t0 = time.time()
            P, X, fields, sub_pos, info, pool = read_full(name, member)
            del pool
            t_read = time.time() - t0
            it = Item.build(P, workers=procs, procs=procs, log_=lambda *x: None,
                            query=sub_pos if decode_rows == "subset" else None)
            t1 = time.time()
            plan = plan_windows(it, core, max_window)
            t_plan = time.time() - t1
            t1 = time.time()                         # the paper's subset alone: its leaves (= the paper's tokens)
            sub_cells = build_cells(np.asarray(P[sub_pos], np.float64), N_MAX, BASE_DIV, MAX_DEPTH)
            t_sub = time.time() - t1
            d = Path(tmp_root) / f"i{item:04d}"
            d.mkdir(parents=True, exist_ok=True)
            c = it.cells
            for k, v in dict(pts=P, vals=X, sdf=np.zeros(0, np.float32), sub_pos=sub_pos, perm=c.idx.astype(np.int32),
                             start=c.start.astype(np.int64), count=c.count.astype(np.int32), center=c.center,
                             half=c.half, depth=c.depth, src=it.src, ptr=it.ptr, pptr=it.pptr,
                             pleaf=it.pleaf).items():
                np.save(d / f"{k}.npy", v)
            prec = save_plan(d, plan, dict(core=core, max_window=max_window))
            meta = dict(dataset=name, item=int(item), member=int(member), fields=fields, read=info, N=it.N, L=it.L,
                        n_edges=int(len(it.src)), n_pairs=int(len(it.pleaf)), extent=it.extent,
                        depth_range=[int(c.depth.min()), int(c.depth.max())], decode_rows=decode_rows,
                        max_depth_leaves=int((c.depth == MAX_DEPTH).sum()), subset_n=int(len(sub_pos)),
                        subset_leaves=int(len(sub_cells.count)), n_windows=prec["n_windows"],
                        window_leaves=prec["window_leaves"], overhead=prec["overhead"],
                        timings=dict(read=t_read, **it.timings, plan=t_plan, subset_octree=t_sub,
                                     total=time.time() - t0), producer_maxrss_gb=maxrss_gb())
            (d / "meta.json").write_text(json.dumps(meta, default=float))
            log(f"[producer {os.getpid()}] item {item} (member {member}): {it.N:,} nodes, {it.L:,} leaves, "
                f"{prec['n_windows']} windows (overhead {prec['overhead']:.2f}x); read {t_read:.0f} s, octree "
                f"{it.timings['octree']:.0f} s, kNN {it.timings['knn']:.0f} s, pairs {it.timings['pairs']:.0f} s, plan "
                f"{t_plan:.0f} s; maxrss {maxrss_gb():.1f} GB")
            del it, P, X, plan, sub_cells
            q.put((int(item), str(d)))
        q.put(None)
    except BaseException:
        import traceback
        q.put(("error", traceback.format_exc()))


def _batch_item(models, d):
    """One prepared item through every model (every window, every field; the window geometry is built once and shared)
    -> {tag: the item record}. models: list of dict(tag, R, codec, csrc, items (paper per-item records), tok_dir)."""
    import torch
    t0 = time.time()
    it, g, meta = load_item(d)
    plan = load_plan(d)
    name, fields = meta["dataset"], meta["fields"]
    X, sub_pos = np.asarray(g["vals"]), np.asarray(g["sub_pos"], np.int64)
    subset_only = meta.get("decode_rows", "all") == "subset"
    if subset_only:
        it.qmask = np.zeros(it.N, bool)
        it.qmask[sub_pos] = True
    nrow = len(sub_pos) if subset_only else it.N
    t_load = time.time() - t0
    st = {}
    for m in models:
        st[m["tag"]] = dict(Y={f: m["codec"].forward(f, X[:, fi]) for fi, f in enumerate(fields)},
                            pred={f: np.full(nrow, np.nan, np.float32) for f in fields},
                            morph=np.full((len(fields), it.L), -1, np.int16),
                            amp=np.full((len(fields), it.L), -1, np.int16),
                            tm=dict(load=t_load, geometry=0.0, batch=0.0, encode=0.0, decode=0.0), pk=[0.0, 0.0])
    t_gpu = time.time()
    t_geo = 0.0
    for w in plan:
        t1 = time.time()
        geo, idx = it.geometry(w["W"], w["core"])
        t_geo += time.time() - t1
        cl = np.searchsorted(w["W"], w["core"])
        q = geo["q_gidx"]
        rows = np.searchsorted(sub_pos, q) if subset_only else q
        if subset_only and not np.array_equal(sub_pos[rows], q):
            raise RuntimeError("decoded a node outside the subset")
        for m in models:
            R, S = m["R"], st[m["tag"]]
            R.peak_reset()
            b = None
            for fi, f in enumerate(fields):
                t1 = time.time()
                if b is None:
                    b = R.batch(window_dict(geo, idx, S["Y"][f], name, f, it.extent))
                else:                                      # same geometry: swap the leaf values only
                    lv = np.where(geo["leaf_mask"], S["Y"][f][np.maximum(idx, 0)], 0.0).astype(np.float32)
                    b["leaf_val"] = torch.from_numpy(lv).to(R.dev)
                S["tm"]["batch"] += time.time() - t1
                yp, mi, ai, te, td = R.encode_decode(b)
                S["tm"]["encode"] += te
                S["tm"]["decode"] += td
                if len(q) and not np.isnan(S["pred"][f][rows]).all():
                    raise RuntimeError("node decoded twice")
                S["pred"][f][rows] = m["codec"].inverse(f, yp)
                S["morph"][fi, w["core"]] = mi[cl]
                S["amp"][fi, w["core"]] = ai[cl]
            a_, r_ = R.peak()
            S["pk"] = [max(S["pk"][0], a_), max(S["pk"][1], r_)]
            del b
        del geo, idx
    t_gpu = time.time() - t_gpu
    out = {}
    for m in models:
        S, pk = st[m["tag"]], m["items"][meta["item"]]
        for f in fields:
            if np.isnan(S["pred"][f]).any():
                raise RuntimeError(f"{m['tag']} {f}: {int(np.isnan(S['pred'][f]).sum())} nodes not decoded")
        if (S["morph"] < 0).any() or (S["amp"] < 0).any():
            raise RuntimeError("leaves without a token")
        tm = S["tm"]
        tm["geometry"] = t_geo
        tm["gpu_phase"] = t_gpu if len(models) == 1 else tm["batch"] + tm["encode"] + tm["decode"] + t_geo / len(models)
        centres = {f: m["codec"].records[f]["center"] for f in fields}
        rec = dict(dataset=name, model=m["tag"], ckpt=m["ckpt"], paper_eval=str(m["paper_eval"]), item=meta["item"],
                   member=meta["member"], file=meta["read"]["file"], N=it.N, L=it.L,
                   n_source=meta["read"]["n_source"], excluded=meta["read"]["excluded"], extent=it.extent,
                   decode_rows=meta.get("decode_rows", "all"), subset_n=meta["subset_n"],
                   subset_leaves=meta["subset_leaves"], n_windows=meta["n_windows"],
                   window_leaves=meta["window_leaves"], overhead=meta["overhead"], depth_range=meta["depth_range"],
                   max_depth_leaves=meta["max_depth_leaves"], prep_timings=meta["timings"],
                   producer_maxrss_gb=meta["producer_maxrss_gb"], gpu_timings=tm, peak_alloc_gb=S["pk"][0],
                   peak_reserved_gb=S["pk"][1], fields=fields, sums={}, paper=pk["fields"], models_in_job=len(models))
        for fi, f in enumerate(fields):
            xt = X[:, fi]
            if subset_only:
                s_sub = field_sums(S["pred"][f], xt[sub_pos], centres[f])
                rec["sums"][f] = dict(whole=None, subset_rows=s_sub)
            else:
                rec["sums"][f] = dict(whole=field_sums(S["pred"][f], xt, centres[f]),
                                      subset_rows=field_sums(S["pred"][f][sub_pos], xt[sub_pos], centres[f]))
            p = pk["fields"][f]                        # the subset rows ARE the paper's points: same |true| sums
            rec["sums"][f]["subset_check_rel"] = (abs(rec["sums"][f]["subset_rows"]["abs_true"] - p["abs_true"])
                                                  / p["abs_true"])
        rec["subset_rows_rel_l1"] = {f: 100 * s["subset_rows"]["abs_err"] / s["subset_rows"]["abs_true"]
                                     for f, s in rec["sums"].items()}
        rec["subset_rows_mean"] = float(np.mean(list(rec["subset_rows_rel_l1"].values())))
        if subset_only:                    # the whole reconstruction scored on the paper's random / prefix node sample
            rec["whole_rel_l1"], rec["whole_mean"] = None, None
        else:
            rec["whole_rel_l1"] = {f: 100 * s["whole"]["abs_err"] / s["whole"]["abs_true"]
                                   for f, s in rec["sums"].items()}
            rec["whole_mean"] = float(np.mean(list(rec["whole_rel_l1"].values())))
        rec["paper_rel_l1"] = pk["rel_l1"]
        rec["paper_mean"] = pk["mean_rel_l1"]
        rec["subset_check_max_rel"] = max(s["subset_check_rel"] for s in rec["sums"].values())
        rec["bits_per_point_field"] = TOKEN_BITS * it.L / it.N
        rec["paper_bits_per_point_field"] = TOKEN_BITS * meta["subset_leaves"] / meta["subset_n"]
        np.savez_compressed(m["tok_dir"] / f"i{meta['item']:04d}.npz", morph=S["morph"], amp=S["amp"],
                            fields=np.array(fields))
        out[m["tag"]] = rec
    return out


def batch_items(name, a, items):
    """The batch's item list: --items, else --inr-items K (the INR study's evenly spaced K test items, Table 1's right
    group) optionally --subsample-items J of them (default_rng(--item-seed)), else every paper test item."""
    if a.items:
        return [int(x) for x in a.items.split(",")]
    order = sorted(items)
    if a.inr_items:
        k = int(a.inr_items)
        order = [order[i] for i in np.unique(np.linspace(0, len(order) - 1, k).round().astype(int))] \
            if k < len(order) else order
    if a.subsample_items and int(a.subsample_items) < len(order):
        order = sorted(np.random.default_rng(int(a.item_seed)).choice(order, int(a.subsample_items),
                                                                       replace=False).tolist())
    return [int(x) for x in order]


def batch(a):
    import multiprocessing as mp
    import queue as _queue
    import shutil
    name = a.dataset
    specs = [dict(tag=a.tag, ckpt=a.ckpt, out=Path(a.out), paper_eval=a.paper_eval or PAPER_EVAL)]
    for s in [x for x in a.also.split(",") if x]:              # tag=ckpt=out=paper_eval
        t, ck, o, pe = s.split("=")
        specs.append(dict(tag=t, ckpt=ck, out=Path(o), paper_eval=Path(pe)))
    for s in specs:
        (s["out"] / "items").mkdir(parents=True, exist_ok=True)
        (s["out"] / "tokens").mkdir(exist_ok=True)
        s["items"] = paper_items(name, s["paper_eval"])
    items = specs[0]["items"]
    order = batch_items(name, a, items)
    k, n = (int(x) for x in a.shard.split("/"))
    order = order[k::n]
    todo = [i for i in order if not all((s["out"] / "items" / f"i{i:04d}.json").exists() for s in specs)]
    log(f"{name} shard {a.shard}: {len(order)} items {order}, {len(todo)} to do; models "
        f"{[(s['tag'], s['ckpt']) for s in specs]}; decode rows {a.decode_rows}; core {a.core}, max window "
        f"{a.max_window}; producers {a.producers}")
    if not todo:
        return
    tmp_root = Path(os.environ.get("TMPDIR") or str(specs[0]["out"])) / f"fvb_{name}_{k}of{n}"
    ctx = mp.get_context("fork")                       # forked before torch / CUDA is touched in this process
    q = ctx.Queue(maxsize=max(1, int(a.lookahead)))
    npr = max(1, min(int(a.producers), len(todo)))
    procs = max(1, int(a.workers) // npr)
    prods = [ctx.Process(target=_batch_producer, args=(name, [(i, items[i]["member"]) for i in todo[j::npr]],
                                                        tmp_root, a.core, a.max_window, procs, q, a.decode_rows))
             for j in range(npr)]
    for p in prods:
        p.start()
    t_job = time.time()
    job = dict(dataset=name, shard=a.shard, host=os.uname().nodename, job=os.environ.get("SLURM_JOB_ID"),
               items=[], wait_s=0.0, decode_rows=a.decode_rows, core=a.core, max_window=a.max_window,
               producers=npr, models=[s["tag"] for s in specs])
    try:
        models = []
        for s in specs:
            R = Runner(s["ckpt"], precision=a.precision, chunk=a.chunk)
            codec, csrc = codec_for(name, R.cfg, s["items"])
            models.append(dict(tag=s["tag"], ckpt=s["ckpt"], R=R, codec=codec, csrc=csrc, items=s["items"],
                               tok_dir=s["out"] / "tokens", paper_eval=s["paper_eval"], out=s["out"]))
            log(f"model {s['tag']}: {s['ckpt']} step {R.step}, GPU {R.gpu}, precision {R.mode}, codec: {csrc}")
        job.update(gpu=models[0]["R"].gpu, precision=models[0]["R"].mode,
                   ckpt_steps={m["tag"]: m["R"].step for m in models},
                   codec_sources={m["tag"]: m["csrc"] for m in models})
        n_end = 0
        while n_end < npr:
            t1 = time.time()
            try:
                msg = q.get(timeout=30)
            except _queue.Empty:
                if not any(p.is_alive() for p in prods) and q.empty():
                    raise RuntimeError(f"producers died (exit codes {[p.exitcode for p in prods]})")
                continue
            job["wait_s"] += time.time() - t1
            if msg is None:
                n_end += 1
                continue
            if msg[0] == "error":
                raise RuntimeError("producer failed:\n" + msg[1])
            item, d = msg
            t1 = time.time()
            todo_m = [m for m in models if not (m["out"] / "items" / f"i{item:04d}.json").exists()]
            recs = _batch_item(todo_m, Path(d))
            for m in todo_m:
                rec = recs[m["tag"]]
                rec.update(gpu=m["R"].gpu, precision=m["R"].mode, ckpt_step=m["R"].step, codec_source=m["csrc"],
                           consumer_s=time.time() - t1, consumer_maxrss_gb=maxrss_gb(), job=job["job"],
                           host=job["host"])
                tmpf = m["out"] / "items" / f".i{item:04d}.tmp.json"
                tmpf.write_text(json.dumps(rec, indent=1, default=float))
                os.replace(tmpf, m["out"] / "items" / f"i{item:04d}.json")
                wm = "n/a" if rec["whole_mean"] is None else f"{rec['whole_mean']:.3f}"
                log(f"item {item} (member {rec['member']}) [{m['tag']}]: {rec['N']:,} nodes, {rec['L']:,} leaves, "
                    f"{rec['n_windows']} windows; whole {wm} % | subset rows {rec['subset_rows_mean']:.3f} | paper "
                    f"subset alone {rec['paper_mean']:.3f} | subset check {rec['subset_check_max_rel']:.1e}; GPU "
                    f"enc {rec['gpu_timings']['encode']:.0f} s, dec {rec['gpu_timings']['decode']:.0f} s, peak "
                    f"{rec['peak_reserved_gb']:.1f} GB")
            shutil.rmtree(d, ignore_errors=True)
            job["items"].append(item)
    finally:
        for p in prods:
            if p.is_alive():
                p.terminate()
            p.join()
    job.update(wall_s=time.time() - t_job, maxrss_gb=maxrss_gb())
    for s in specs:
        (s["out"] / f"job_{name}_s{k}of{n}_{job['job'] or 'x'}.json").write_text(
            json.dumps(job, indent=1, default=float))
    log("batch shard done", {k_: v for k_, v in job.items() if k_ != "items"})


def batch_report(a):
    """Pool the per-item records of each batch dataset as the paper pools its test sets (per field: sum |err| / sum
    |true| over every item and point; headline = mean over fields) -> JSON (+ per-item scatter PNG)."""
    rep = {}
    for spec in a.runs.split(","):
        name, rdir = spec.split("=")
        rdir = Path(rdir)
        recs = [json.loads(p.read_text()) for p in sorted((rdir / "items").glob("i*.json"))]
        peval = Path(recs[0].get("paper_eval") or PAPER_EVAL)
        items = paper_items(name, peval)
        fields = recs[0]["fields"]
        sub_only = any(r["sums"][f]["whole"] is None for r in recs for f in fields)
        wkey = "subset_rows" if sub_only else "whole"      # --decode-rows subset: the whole model on the subset nodes
        for r in recs:
            if r.get("whole_mean") is None:
                r["whole_mean"] = r["subset_rows_mean"]
        D = dict(n_items=len(recs), n_paper_items=len(items), missing=sorted(set(items) - {r["item"] for r in recs}),
                 items_done=sorted(r["item"] for r in recs), model=recs[0].get("model", "ariadne"),
                 ckpt=recs[0].get("ckpt", CKPT), paper_eval=str(peval),
                 whole_scored_on="the paper's subset nodes (decode-rows subset)" if sub_only else "every node")

        def pooled(get):
            per = {}
            for f in fields:
                e = sum(get(r, f)[0] for r in recs)
                t = sum(get(r, f)[1] for r in recs)
                per[f] = 100 * e / t
            return dict(per_field=per, mean=float(np.mean(list(per.values()))))
        D["whole"] = pooled(lambda r, f: (r["sums"][f][wkey]["abs_err"], r["sums"][f][wkey]["abs_true"]))
        D["subset_rows_of_whole"] = pooled(lambda r, f: (r["sums"][f]["subset_rows"]["abs_err"],
                                                         r["sums"][f]["subset_rows"]["abs_true"]))
        D["paper_subset_alone"] = pooled(lambda r, f: (r["paper"][f]["abs_err"], r["paper"][f]["abs_true"]))
        # the paper's published number over ALL its test items (= <ds>.json mean_relL1 when no item is missing)
        per = {f: 100 * sum(v["fields"][f]["abs_err"] for v in items.values()) /
               sum(v["fields"][f]["abs_true"] for v in items.values()) for f in fields}
        D["paper_all_items"] = dict(per_field=per, mean=float(np.mean(list(per.values()))))
        pj = peval / f"{name}.json"
        if pj.exists():
            D["paper_json_mean_relL1"] = json.loads(pj.read_text()).get("mean_relL1")
        D["gauge_whole"] = float(np.mean([100 * sum(r["sums"][f][wkey]["abs_err"] for r in recs) /
                                          sum(r["sums"][f][wkey]["abs_dev"] for r in recs) for f in fields]))
        wm = np.array([r["whole_mean"] for r in recs])
        pm = np.array([r["paper_mean"] for r in recs])
        sm = np.array([r["subset_rows_mean"] for r in recs])
        ratio = pm / wm
        D["per_item"] = dict(whole_mean=dict(mean=float(wm.mean()), median=float(np.median(wm)), min=float(wm.min()),
                                             max=float(wm.max())),
                             paper_over_whole=dict(median=float(np.median(ratio)), min=float(ratio.min()),
                                                   max=float(ratio.max()), gmean=float(np.exp(np.log(ratio).mean()))),
                             subset_rows_over_whole=dict(median=float(np.median(sm / wm)), min=float((sm / wm).min()),
                                                         max=float((sm / wm).max())),
                             n_whole_better=int((wm < pm).sum()))
        N = np.array([r["N"] for r in recs], np.float64)
        L = np.array([r["L"] for r in recs], np.float64)
        Ls = np.array([r["subset_leaves"] for r in recs], np.float64)
        ns = np.array([r["subset_n"] for r in recs], np.float64)
        D["size"] = dict(nodes=dict(sum=float(N.sum()), min=float(N.min()), max=float(N.max()), mean=float(N.mean())),
                         leaves=dict(sum=float(L.sum()), min=float(L.min()), max=float(L.max()), mean=float(L.mean())),
                         subset_leaves_mean=float(Ls.mean()), leaves_ratio_mean=float((L / Ls).mean()),
                         points_per_leaf=float(N.sum() / L.sum()), subset_points_per_leaf=float(ns.sum() / Ls.sum()))
        D["bits"] = dict(whole_bits_per_point_field=TOKEN_BITS * L.sum() / N.sum(),
                         paper_bits_per_point_field=TOKEN_BITS * Ls.sum() / ns.sum(),
                         whole_compression_vs_fp32=32 * N.sum() / (TOKEN_BITS * L.sum()),
                         paper_compression_vs_fp32=32 * ns.sum() / (TOKEN_BITS * Ls.sum()))
        # token entropy over the whole test set (per field: morph + amp marginal entropies)
        mc = {f: np.zeros(MORPH_CODES, np.int64) for f in fields}
        ac = {f: np.zeros(AMP_CODES, np.int64) for f in fields}
        for r in recs:
            z = np.load(rdir / "tokens" / f"i{r['item']:04d}.npz")
            for fi, f in enumerate(fields):
                mc[f] += np.bincount(z["morph"][fi].astype(np.int64), minlength=MORPH_CODES)[:MORPH_CODES]
                ac[f] += np.bincount(z["amp"][fi].astype(np.int64), minlength=AMP_CODES)[:AMP_CODES]

        def ent(c):
            p = c[c > 0] / c.sum()
            return float(-(p * np.log2(p)).sum())
        eb = {f: ent(mc[f]) + ent(ac[f]) for f in fields}
        D["bits"]["entropy_bits_per_token"] = dict(per_field=eb, mean=float(np.mean(list(eb.values()))))
        D["bits"]["entropy_bits_per_point_field"] = float(np.mean(list(eb.values()))) * L.sum() / N.sum()
        D["bits"]["morph_codes_used"] = {f: int((mc[f] > 0).sum()) for f in fields}
        gt = lambda k: float(sum(r["gpu_timings"][k] for r in recs))
        pt = lambda k: float(sum(r["prep_timings"].get(k, 0.0) for r in recs))
        D["cost"] = dict(gpu_phase_s=gt("gpu_phase"), encode_s=gt("encode"), decode_s=gt("decode"),
                         geometry_s=gt("geometry"), prep_total_s=pt("total"), prep_octree_s=pt("octree"),
                         prep_pairs_s=pt("pairs"), prep_knn_s=pt("knn"), prep_read_s=pt("read"),
                         peak_reserved_gb=float(max(r["peak_reserved_gb"] for r in recs)),
                         producer_maxrss_gb=float(max(r["producer_maxrss_gb"] for r in recs)),
                         consumer_maxrss_gb=float(max(r["consumer_maxrss_gb"] for r in recs)),
                         gpus=sorted({r["gpu"] for r in recs}), windows=dict(
                             max=int(max(r["n_windows"] for r in recs)), mean=float(np.mean([r["n_windows"] for r in recs]))),
                         overhead_mean=float(np.mean([r["overhead"] for r in recs])))
        jobs = [json.loads(p.read_text()) for p in sorted(rdir.glob("job_*.json"))]
        D["cost"]["jobs"] = [dict(job=j["job"], gpu=j.get("gpu"), wall_s=j["wall_s"], wait_s=j["wait_s"],
                                  n=len(j["items"])) for j in jobs]
        D["subset_check_max_rel"] = float(max(r["subset_check_max_rel"] for r in recs))
        D["max_depth_leaves"] = int(sum(r["max_depth_leaves"] for r in recs))
        D["items"] = [dict(item=r["item"], member=r["member"], N=r["N"], L=r["L"], whole=r["whole_mean"],
                           subset_rows=r["subset_rows_mean"], paper=r["paper_mean"]) for r in recs]
        rep[name if D["model"] == "ariadne" else f"{name} [{D['model']}]"] = D
        log(f"{name}: {len(recs)}/{len(items)} items; pooled mean rel-L1 whole {D['whole']['mean']:.3f} | subset rows "
            f"{D['subset_rows_of_whole']['mean']:.3f} | paper subset alone {D['paper_subset_alone']['mean']:.3f} (paper "
            f"json {D.get('paper_json_mean_relL1')}); bits/pt/field {D['bits']['whole_bits_per_point_field']:.3f} vs "
            f"{D['bits']['paper_bits_per_point_field']:.3f}; per-item paper/whole median "
            f"{D['per_item']['paper_over_whole']['median']:.2f}")
    Path(a.out_json).write_text(json.dumps(rep, indent=1, default=float))
    log("wrote", a.out_json)
    if a.fig:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, len(rep), figsize=(4.2 * len(rep), 4.0), squeeze=False)
        for ax, (name, D) in zip(axs[0], rep.items()):
            w = np.array([r["whole"] for r in D["items"]])
            p = np.array([r["paper"] for r in D["items"]])
            ax.scatter(p, w, s=10, alpha=0.7, color="#3b6ea8", edgecolor="none")
            lo, hi = min(w.min(), p.min()) * 0.8, max(w.max(), p.max()) * 1.25
            ax.plot([lo, hi], [lo, hi], color="0.5", lw=0.8, ls="--", label="equal")
            ax.set_xscale("log"); ax.set_yscale("log")
            ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
            ax.set_xlabel("paper: 262,144-point subset alone, mean rel-L1 (%)")
            ax.set_ylabel("whole native sample, mean rel-L1 (%)")
            ax.set_title(f"{name}: {D['n_items']} test items\npooled {D['paper_subset_alone']['mean']:.2f} % -> "
                         f"{D['whole']['mean']:.2f} %", fontsize=9)
            ax.grid(alpha=0.3, which="both", lw=0.4)
            ax.legend(fontsize=8, loc="upper left")
        fig.tight_layout()
        fp = Path(a.fig) / "batch_items_scatter.png"
        fig.savefig(fp, dpi=110, pil_kwargs=dict(optimize=True))
        log("wrote", fp)


# ──────────────────────────────────────────────────────────────────────────────
# report (CPU)
# ──────────────────────────────────────────────────────────────────────────────
BINS =(0.0, 0.01, 0.1, 1.0, np.inf)                 # distance to the body / L_aero
BIN_NAMES = ("< 0.01 L", "0.01-0.1 L", "0.1-1 L", ">= 1 L")


def field_sums(xp, xt, centre):
    xp = np.asarray(xp, np.float64)
    xt = np.asarray(xt, np.float64)
    e = xp - xt
    return dict(n=int(xt.size), abs_err=float(np.abs(e).sum()), abs_true=float(np.abs(xt).sum()),
                sq_err=float((e * e).sum()), sq_true=float((xt * xt).sum()), abs_dev=float(np.abs(xt - centre).sum()))


def sums_metrics(s):
    return dict(rel_l1=100 * s["abs_err"] / s["abs_true"], rel_l2=100 * np.sqrt(s["sq_err"] / s["sq_true"]),
                gauge_rel_l1=100 * s["abs_err"] / s["abs_dev"], n=s["n"])


def metric_block(pred, true, fields, centres, rows=None, bins=None):
    """{field: metrics} + mean over fields; rows: a subset of positions; bins: (bin id per row) -> per-bin blocks."""
    out = {}
    for fi, f in enumerate(fields):
        xp, xt = pred[f], true[:, fi]
        if rows is not None:
            xp, xt = xp[rows], xt[rows]
        out[f] = sums_metrics(field_sums(xp, xt, centres[f]))
    res = dict(per_field=out, mean_rel_l1=float(np.mean([v["rel_l1"] for v in out.values()])),
               mean_gauge_rel_l1=float(np.mean([v["gauge_rel_l1"] for v in out.values()])))
    return res


def entropy_bits(idx, n):
    c = np.bincount(np.asarray(idx, np.int64), minlength=n).astype(np.float64)
    p = c[c > 0] / c.sum()
    return float(-(p * np.log2(p)).sum())


def raster(u, v, val, box, npx, slab_spacing=None, mask_mult=3.0):
    """Nearest-node image of scattered slab nodes (u, v) on box (u0, u1, v0, v1) with npx pixels along u; pixels
    farther from their nearest node than mask_mult x that node's in-slab spacing (+1 px) are blank (inside the body)."""
    from scipy.spatial import cKDTree
    u0, u1, v0, v1 = box
    nu = int(npx)
    nv = max(1, int(round(npx * (v1 - v0) / (u1 - u0))))
    px = (u1 - u0) / nu
    P = np.stack([u, v], 1)
    tree = cKDTree(P)
    if slab_spacing is None:
        d2, _ = tree.query(P, k=2, workers=-1)
        slab_spacing = d2[:, 1]
    gu = u0 + (np.arange(nu) + 0.5) * px
    gv = v0 + (np.arange(nv) + 0.5) * (v1 - v0) / nv
    G = np.stack(np.meshgrid(gu, gv, indexing="xy"), -1).reshape(-1, 2)
    d, j = tree.query(G, k=1, workers=-1)
    out = {k: np.asarray(x)[j].reshape(nv, nu).astype(np.float64) for k, x in val.items()}
    blank = (d > mask_mult * slab_spacing[j] + px).reshape(nv, nu)
    for k in out:
        out[k][blank] = np.nan
    return out


def node_spacing(gdir, N):
    """Per-node spacing proxy from the octree: leaf edge / (points in the leaf)^(1/3) (perm is in leaf order)."""
    perm, count = np.load(gdir / "perm.npy"), np.load(gdir / "count.npy")
    half = np.load(gdir / "half.npy")
    lsp = (2.0 * half / np.cbrt(np.maximum(count, 1))).astype(np.float32)
    out = np.empty(N, np.float32)
    out[perm] = np.repeat(lsp, count)
    return out


def raster3(pts_sel, spc_sel, plane, val, box, npx, blank_mult=1.5):
    """Image on the plane: each pixel takes its nearest node in 3-D (nodes within ~1 spacing of the plane); pixels
    farther than blank_mult x that node's spacing (+ half a pixel diagonal) are blank (inside the body / no data)."""
    from scipy.spatial import cKDTree
    ax_n, c0, (iu, iv) = plane
    u0, u1, v0, v1 = box
    nu = int(npx)
    nv = max(1, int(round(npx * (v1 - v0) / (u1 - u0))))
    px = (u1 - u0) / nu
    G = np.zeros((nv * nu, 3))
    gu, gv = np.meshgrid(u0 + (np.arange(nu) + 0.5) * px, v0 + (np.arange(nv) + 0.5) * (v1 - v0) / nv, indexing="xy")
    G[:, iu], G[:, iv], G[:, ax_n] = gu.ravel(), gv.ravel(), c0
    d, j = cKDTree(pts_sel).query(G, k=1, workers=-1)
    blank = (d > blank_mult * spc_sel[j] + 0.71 * px).reshape(nv, nu)
    out = {k: np.asarray(x)[j].reshape(nv, nu).astype(np.float64) for k, x in val.items()}
    for k in out:
        out[k][blank] = np.nan
    return out


def slice_figure(plt, path, pts, true, pred, fields, show, plane, box, slab, title, npx=1100, spc=None):
    """rows = fields, columns = truth / reconstruction / error. With spc (per-node spacing): nodes within
    max(slab, spacing) of the plane, nearest node in 3-D per pixel; else nodes within slab, nearest in 2-D."""
    ax_n, c0, (iu, iv) = plane
    dpl = np.abs(pts[:, ax_n] - c0)
    near_plane = dpl < (slab if spc is None else np.maximum(slab, spc))
    pad = slab if spc is None else 0.05 * (box[1] - box[0])
    sel = np.flatnonzero(near_plane & (pts[:, iu] >= box[0] - pad) & (pts[:, iu] <= box[1] + pad)
                         & (pts[:, iv] >= box[2] - pad) & (pts[:, iv] <= box[3] + pad))
    if len(sel) > 12_000_000:
        sel = np.sort(np.random.default_rng(0).choice(sel, 12_000_000, replace=False))
    vals = {}
    for f in show:
        fi = fields.index(f)
        vals[f"t_{f}"] = true[sel, fi]
        vals[f"p_{f}"] = pred[f][sel]
    if spc is None:
        img = raster(pts[sel, iu], pts[sel, iv], vals, box, npx)
    else:
        img = raster3(pts[sel], spc[sel], plane, vals, box, npx)
    asp = (box[3] - box[2]) / (box[1] - box[0])
    fig, axs = plt.subplots(len(show), 3, figsize=(15, max(2.2, 15 / 3 * asp) * len(show) + 0.6), squeeze=False,
                            constrained_layout=True)
    ext = (box[0], box[1], box[2], box[3])
    for r, f in enumerate(show):
        t, p = img[f"t_{f}"], img[f"p_{f}"]
        lo, hi = np.nanpercentile(t, [1, 99])
        e = p - t
        em = np.nanpercentile(np.abs(e), 99)
        for c, (im, cm, vlo, vhi, lab) in enumerate([(t, "viridis", lo, hi, "truth"), (p, "viridis", lo, hi,
                                                                                         "Ariadne"),
                                                     (e, "RdBu_r", -em, em, "error")]):
            ax = axs[r, c]
            h = ax.imshow(im, origin="lower", extent=ext, cmap=cm, vmin=vlo, vmax=vhi, interpolation="nearest")
            ax.set_title(f"{f}: {lab}", fontsize=10)
            ax.set_aspect("equal")
            ax.tick_params(labelsize=7)
            fig.colorbar(h, ax=ax, shrink=0.85, pad=0.01).ax.tick_params(labelsize=7)
    how = f"within {slab:.3g} of the plane" if spc is None else "within one local spacing of the plane"
    fig.suptitle(f"{title} ({len(sel):,} nodes {how}; nearest node per pixel)", fontsize=11)
    fig.savefig(path, dpi=130, pil_kwargs=dict(optimize=True))
    plt.close(fig)
    return len(sel)


def report(a):
    import glob
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_dir = Path(a.fig)
    fig_dir.mkdir(parents=True, exist_ok=True)
    S = {}
    for spec in a.runs.split(","):
        name, rest = spec.split("=")
        gdir, rdir, sdir = (Path(x) for x in rest.split(":"))
        log(f"report {name}: {gdir} {rdir} {sdir}")
        meta = json.loads((gdir / "meta.json").read_text())
        plan = json.loads((gdir / "plan.json").read_text())
        fields = meta["fields"]
        X = np.load(gdir / "vals.npy")
        sdf = np.load(gdir / "sdf.npy")
        sub_pos = np.load(gdir / "sub_pos.npy")
        N, L = meta["N"], meta["L"]
        rec, tok, tms = collect(rdir, L, fields, N=N)
        for f in fields:
            if np.isnan(rec[f]).any() or (tok[f][0] < 0).any():
                raise RuntimeError(f"{name}/{f}: incomplete run")
        tf = rdir / "tokens.npz"                            # compact token file: int16 per leaf (prep's leaf order)
        if not tf.exists():
            np.savez(rdir / ".tokens.tmp.npz", **{f"morph_{f}": tok[f][0] for f in fields},
                     **{f"amp_{f}": tok[f][1] for f in fields})
            os.replace(rdir / ".tokens.tmp.npz", tf)
        ck_cfg = __import__("torch").load(CKPT, map_location="cpu", weights_only=False)["config"]
        codec, csrc = codec_for(name, ck_cfg)
        centres = {f: codec.records[f]["center"] for f in fields}
        Laero = float(meta["file_attrs"]["L_aero"])
        dn = sdf.astype(np.float64) / Laero
        bid = np.digitize(dn, BINS[1:-1])
        D = dict(dataset=name, item=meta["item"], member=meta["member"], file=meta["read"]["file"], N=N,
                 n_source=meta["read"]["n_source"], excluded=meta["read"]["excluded"], L_aero=Laero,
                 extent=meta["extent"], bbox=meta["bbox"], codec_source=csrc, fields=fields)
        D["whole"] = metric_block(rec, X, fields, centres)
        D["subset_rows_of_whole"] = metric_block(rec, X, fields, centres, rows=sub_pos)
        D["bins"] = {}
        sj = json.loads((sdir / "subset.json").read_text())
        sp = np.load(sdir / "subset_pred.npz")
        q = sp["q"]                                         # subset point order of the subset run
        sub_rows = sub_pos[q]                               # their rows in the whole sample
        Xs = X[sub_rows]
        ps = {f: sp[f"whole_{f}"].astype(np.float64) for f in fields}
        D["subset_alone"] = metric_block(ps, Xs, fields, centres)
        D["paper_item"] = dict(per_field=sj["paper"], mean_rel_l1=sj["paper_mean"])
        D["subset_check"] = {k: sj[k] for k in ("whole", "whole_mean", "windowed", "windowed_mean",
                                                 "identical_geometry", "frames", "n_leaves", "gpu", "whole_model_s",
                                                 "whole_peak_gb", "whole_geometry_s", "item_build_s") if k in sj}
        bsub = bid[sub_rows]
        for b, bn in enumerate(BIN_NAMES):
            rows = np.flatnonzero(bid == b)
            rs = np.flatnonzero(bsub == b)
            ent = dict(share_nodes=float(len(rows) / N), n=int(len(rows)), n_subset=int(len(rs)))
            if len(rows):
                ent["whole"] = metric_block(rec, X, fields, centres, rows=rows)
            if len(rs):
                ent["subset_alone"] = metric_block({f: ps[f][rs] for f in fields}, Xs[rs], fields, centres)
            D["bins"][bn] = ent
        # tokens and bits
        bpt = 23.0
        cu = {f: dict(morph_entropy_bits=entropy_bits(tok[f][0].astype(np.int64) & 0xFFFF, 1 << 16),
                      amp_entropy_bits=entropy_bits(tok[f][1].astype(np.int64) & 0xFFFF, 1 << 16)) for f in fields}
        D["tokens"] = dict(tokens_per_field=L, tokens_total=L * len(fields), points_per_token=N / L,
                           bits_per_token=bpt, bits_per_point_per_field=L * bpt / N, compression_vs_fp32=32 * N / (L * bpt),
                           total_bytes=L * len(fields) * bpt / 8, fp32_bytes_fields=N * len(fields) * 4,
                           fp32_bytes_coords=N * 3 * 4, entropy=cu,
                           paper_subset=dict(tokens_per_field=sj["n_leaves"], points=sj["n"],
                                             bits_per_point_per_field=sj["n_leaves"] * bpt / sj["n"]))
        # cost
        runs_j = [json.loads(Path(p).read_text()) for p in sorted(glob.glob(str(rdir / "run_shard*.json")))]
        tsum = {k: float(sum(t[k] for t in tms)) for k in ("geometry", "batch", "encode", "decode")}
        D["cost"] = dict(prep=dict(timings=meta["timings"], maxrss_gb=meta["maxrss_gb"]),
                         plan=dict(n_windows=plan["n_windows"], window_leaves=plan["window_leaves"],
                                   core_leaves=plan["core_leaves"], overhead=plan["overhead"]),
                         gpu_sums_s=tsum, gpu_per_field_s={k: tsum[k] / len(fields) for k in ("encode", "decode")},
                         peak_gpu_alloc_gb=float(max(t["peak_alloc_gb"] for t in tms)),
                         peak_gpu_reserved_gb=float(max(t["peak_reserved_gb"] for t in tms)),
                         runs=[{k: r.get(k) for k in ("gpu", "host", "job", "shard", "wall_main", "load_s", "maxrss_gb",
                                                       "n_done", "precision")} for r in runs_j],
                         windows=tms)
        vf = rdir / "verify.json"
        if vf.exists():
            v = json.loads(vf.read_text())
            D["verify"] = dict(windows=v["windows"], max_abs=max(r["max_abs"] for r in v["results"]),
                               max_rel_l1_diff=max(r["rel_l1_diff"] for r in v["results"]),
                               max_frac_differ=max(r["frac_differ_f32"] for r in v["results"]), results=v["results"])
        S[name] = D
        log(f"{name}: whole mean rel-L1 {D['whole']['mean_rel_l1']:.3f} %, subset rows {D['subset_rows_of_whole']['mean_rel_l1']:.3f}, "
            f"subset alone {D['subset_alone']['mean_rel_l1']:.3f}, paper item {sj['paper_mean']:.3f}")
        D["frame_scale"] = sorted({r.get("frame_scale") for r in runs_j})
        if a.no_slices:
            del X, rec
            continue
        # figures
        pts = np.load(gdir / "pts.npy").astype(np.float64)
        spc = node_spacing(gdir, N)
        near = sdf < 0.003 * Laero
        blo, bhi = pts[near].min(0), pts[near].max(0)
        D["body_bbox_from_nodes"] = [blo.tolist(), bhi.tolist()]
        show = ["pressure", "velocity_x", "velocity_z"]
        if name == "drivaerml_vol":
            plane = (1, 0.5 * (blo[1] + bhi[1]), (0, 2))                       # y = car centre plane, (x, z)
            pad = 0.25 * Laero
            zlo = float(pts[:, 2].min())                                       # road
            views = dict(near=((blo[0] - pad, bhi[0] + pad, zlo, bhi[2] + pad), 0.0005 * Laero),
                         wide=((blo[0] - 1.5 * Laero, bhi[0] + 4 * Laero, zlo, bhi[2] + 1.5 * Laero),
                               0.002 * Laero),
                         zoom=((blo[0] - 0.08 * Laero, blo[0] + 0.27 * Laero, zlo, zlo + 0.16 * Laero), 0.0002 * Laero))
            title = f"DrivAerML run {meta['member']}, symmetry plane y = {plane[1]:.3f} m"
        else:
            span = bhi[1] - max(blo[1], 0.0)
            y0 = max(blo[1], 0.0) + 0.55 * span            # outboard of the nacelle (0.35 cuts through it)
            ws = np.flatnonzero(near & (np.abs(pts[:, 1] - y0) < 0.01 * Laero))
            xs = np.sort(pts[ws, 0])                       # body nodes at the station: keep the first x cluster (the
            gaps = np.diff(xs)                             # wing section; the tail can cut the same station further aft)
            cut = np.flatnonzero(gaps > 1.0 * Laero)
            xmax = xs[cut[0]] if len(cut) else xs[-1]
            ws = ws[pts[ws, 0] <= xmax]
            slo, shi = pts[ws].min(0), pts[ws].max(0)
            plane = (1, y0, (0, 2))
            pad = 0.3 * Laero
            ch = shi[0] - slo[0]                                               # local chord incl. slat and flap
            le = ws[pts[ws, 0] <= slo[0] + 0.2 * ch]                           # slat + main-element leading edge
            zl, zh = pts[le, 2].min() - 0.04 * ch, pts[le, 2].max() + 0.04 * ch
            views = dict(near=((slo[0] - pad, shi[0] + pad, slo[2] - pad, shi[2] + pad), 0.0005 * Laero),
                         wide=((slo[0] - 3 * Laero, shi[0] + 6 * Laero, slo[2] - 3 * Laero, shi[2] + 3 * Laero),
                               0.002 * Laero),
                         zoom=((slo[0] - 0.04 * ch, slo[0] + 0.22 * ch, zl, zh), 0.0002 * Laero))
            title = f"HiLiftAeroML {Path(meta['read']['file']).stem[13:]}, wing section at y = {y0:.2f} m (55 % half-span)"
        D["figures"] = {}
        for vn, (box, slab) in views.items():
            for sh, tag in ((show, ""), (fields, "_all")):
                if tag and vn != "near":
                    continue
                fp = fig_dir / f"slices_{name}_{vn}{tag}{a.fig_tag}.png"
                n_sel = slice_figure(plt, fp, pts, X, rec, fields, sh, plane, box, slab, f"{title}, {vn} view",
                                     spc=spc)
                D["figures"][fp.name] = dict(box=list(box), slab=slab, n_nodes=n_sel)
                log("wrote", fp)
        del pts, X, rec, spc
    # error vs distance figure
    fig, axs = plt.subplots(1, len(S), figsize=(6.5 * len(S), 4.2), squeeze=False, constrained_layout=True)
    for ax, (name, D) in zip(axs[0], S.items()):
        xs = np.arange(len(BIN_NAMES))
        for f in D["fields"]:
            yw = [D["bins"][b]["whole"]["per_field"][f]["rel_l1"] if "whole" in D["bins"][b] else np.nan
                  for b in BIN_NAMES]
            ys = [D["bins"][b]["subset_alone"]["per_field"][f]["rel_l1"] if "subset_alone" in D["bins"][b] else np.nan
                  for b in BIN_NAMES]
            l, = ax.plot(xs, yw, "o-", label=f"{f} whole")
            ax.plot(xs, ys, "s--", color=l.get_color(), alpha=0.6, label=f"{f} 262k subset")
        ax.set_yscale("log")
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{b}\n{100 * D['bins'][b]['share_nodes']:.1f} % nodes" for b in BIN_NAMES], fontsize=8)
        ax.set_ylabel("rel-L1 %")
        ax.set_title(f"{name}: error by distance to the body (L = {D['L_aero']:.2f} m)", fontsize=10)
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=6, ncol=2)
    fig.savefig(fig_dir / f"error_vs_distance{a.fig_tag}.png", dpi=130, pil_kwargs=dict(optimize=True))
    plt.close(fig)
    Path(a.out_json).write_text(json.dumps(S, indent=1, default=float))
    log("wrote", a.out_json)


# ──────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("inspect")
    p.add_argument("--ckpt", default=CKPT)
    p.add_argument("--out", required=True)
    p.add_argument("--item", default=None, help="paper item index (default: the one closest to the median)")
    p = sub.add_parser("subset")
    p.add_argument("--ckpt", default=CKPT)
    p.add_argument("--paper-eval", default=None, help="eval_joint dir with the model's per-item subset results")
    p.add_argument("--dataset", required=True, choices=DATASETS + BATCH_DATASETS)
    p.add_argument("--item", required=True, type=int)
    p.add_argument("--out", required=True)
    p.add_argument("--precision", default=None, choices=[None, "bf16", "fp32"])
    p.add_argument("--core", type=int, default=4096, help="core leaves per window (small: many windows)")
    p.add_argument("--max-window", type=int, default=1 << 20)
    p.add_argument("--frames", default="", help="comma list of log-h frame scales s for (c), e.g. 2,4,8")
    p = sub.add_parser("prep")
    p.add_argument("--dataset", required=True, choices=DATASETS)
    p.add_argument("--item", required=True, type=int)
    p.add_argument("--out", required=True, help="geometry directory")
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    p.add_argument("--core", type=int, default=200_000)
    p.add_argument("--max-window", type=int, default=450_000)
    p = sub.add_parser("replan")
    p.add_argument("--geom", required=True)
    p.add_argument("--core", type=int, default=200_000)
    p.add_argument("--max-window", type=int, default=450_000)
    for nm in ("run", "verify"):
        p = sub.add_parser(nm)
        p.add_argument("--ckpt", default=CKPT)
        p.add_argument("--geom", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--precision", default=None, choices=[None, "bf16", "fp32"])
        p.add_argument("--chunk", type=int, default=1 << 18)
        p.add_argument("--frame-scale", type=float, default=1.0, help="log h + log(s): leaves presented s x larger")
        p.add_argument("--fields", default="")
        p.add_argument("--windows", default="", help="comma list of window ids (default: all / evenly spaced)")
        if nm == "run":
            p.add_argument("--shard", default="0/1", help="k/n: windows k, k+n, ...")
            p.add_argument("--decode-rows", default="all", choices=["all", "subset"],
                           help="subset: tokens of every leaf, reconstruction at the paper's subset nodes only")
        else:
            p.add_argument("--n-windows", type=int, default=4)
    p = sub.add_parser("report")
    p.add_argument("--runs", required=True, help="comma list name=geom_dir:run_dir:subset_dir")
    p.add_argument("--fig", required=True)
    p.add_argument("--out-json", required=True)
    p.add_argument("--fig-tag", default="", help="suffix of the figure file names")
    p.add_argument("--no-slices", action="store_true", help="metrics + error-vs-distance figure only")
    p = sub.add_parser("batch", help="whole native samples of every paper test item (a shard of them)")
    p.add_argument("--ckpt", default=CKPT)
    p.add_argument("--dataset", required=True, choices=BATCH_DATASETS)
    p.add_argument("--out", required=True)
    p.add_argument("--shard", default="0/1", help="k/n: the paper's test items k, k+n, ... (sorted)")
    p.add_argument("--items", default="", help="comma list of paper item indices (default: all)")
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    p.add_argument("--core", type=int, default=80_000)
    p.add_argument("--max-window", type=int, default=200_000)
    p.add_argument("--lookahead", type=int, default=2, help="prepared items queued ahead of the GPU")
    p.add_argument("--tag", default="ariadne", help="model tag of --ckpt in the records")
    p.add_argument("--paper-eval", default=None, help="eval_joint dir with the model's per-item subset results")
    p.add_argument("--also", default="", help="more models on the same geometry: tag=ckpt=out=paper_eval,...")
    p.add_argument("--decode-rows", default="all", choices=["all", "subset"],
                   help="subset: tokens of every leaf, reconstruction at the paper's subset nodes only")
    p.add_argument("--producers", type=int, default=1, help="parallel CPU producers (the octree is single-threaded)")
    p.add_argument("--inr-items", type=int, default=0, help="the INR study's K evenly spaced test items (Table 1)")
    p.add_argument("--subsample-items", type=int, default=0, help="a random J of the chosen items")
    p.add_argument("--item-seed", type=int, default=0)
    p.add_argument("--precision", default=None, choices=[None, "bf16", "fp32"])
    p.add_argument("--chunk", type=int, default=1 << 18)
    p = sub.add_parser("batch-report")
    p.add_argument("--runs", required=True, help="comma list name=batch_out_dir")
    p.add_argument("--out-json", required=True)
    p.add_argument("--fig", default="", help="directory of batch_items_scatter.png")
    a = ap.parse_args()
    {"inspect": inspect, "subset": subset, "prep": prep, "replan": replan, "run": run, "verify": verify,
     "report": report, "batch": batch, "batch-report": batch_report}[a.cmd](a)


if __name__ == "__main__":
    main()
