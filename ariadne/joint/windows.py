"""Training / validation / evaluation windows of the joint tokenizer, per data type (JOINT_TRAINER_DESIGN.md section 4).

Exactness requirement (section 4.1): a scored leaf's decoder input -- its own token, the tokens of its 1-hop kNN
neighbours and of every PoU candidate of its points (region_patches.context_needs) -- must equal what whole-item
evaluation gives it, with tokens that see ENC_HOPS = 2 hops of the kNN leaf graph through the encoder context. The
decoder mixer's hops 2..4 stay truncated at the window edge, as in every reference run.

  grid2d    the whole 128^2 field (4x4 pixel leaves, 1,024 per field): the window IS the evaluation graph.
  grid3d    64^3: crop 20^3 leaves (2^3 voxels) at a random leaf-aligned origin, rim 3, minus the leaves the
            dependency-box filter drops (region_streams_3d.Grid3DRegionStream(enc_hops=2) machinery, reused by
            subclassing it without its HDF5 source). 32^3 (TG): the whole volume.
  points    (mesh2d, surface3d, volume3d) the leaves nearest (by centre) to a random seed leaf, added until the window
            holds `target_points` points (48k meshes / surfaces, 64k volumes), or the whole item if smaller; scored =
            window leaves none of whose needs is in bad_2, where bad_0 = not in the window and
            bad_{k+1}[x] = bad_k[x] OR bad_k[j] for some edge j -> x (the cache's CSR). A leaf outside bad_2 has its
            2-hop in-ball inside the window, and its and its in-neighbours' in-edge sets complete, so its token is the
            whole-item token. The window's leaf graph is the cache's kNN CSR restricted to the window (identical to the
            item's for every leaf whose in-neighbours all lie in the window, i.e. every leaf that matters).
            Leaves / edges from the patch cache, PoU pairs from the sidecars (PouCache, strict under JOINT_POU_STRICT=1).
            Opt-in blocker closure (registry `window_closure: frac`, close_blockers; off = the window above): the
            window also takes the ENC_HOPS-hop in-ball of every BLOCKER, a bad_2 leaf needed by >= frac of the window's
            graph-exact leaves. For far-field volumes (hiliftaeroml_vol) a few huge, nearly empty far-field leaves
            have PoU supports covering the whole body region and kNN ~100 m away, so without it no leaf is exact.

Frame: grid pixels / voxels sit at (index + 0.5) / G in the unit square / cube (G = the longest side), so the grid
extent is 1; point items keep their stored coordinates and leaf_logh is shifted by -log(extent) (geom_extent, the
longest bounding-box side as build_cells uses it). The PoU coordinates and edge features are ratios and unaffected.

Window dicts follow the region_patches contract (with_values) plus
  leaf_dim3 (L,) f32 (1 = ambient 3D), leaf_scored (L,) bool (leaf has scored points), _meta (dict, popped by collate).
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import IterableDataset

from ariadne.dataloader.region_patches import (_pad3, collate, complete_leaves, grid_leaves, leaves_geometry,
                                                 patch_positions, pou_pairs, with_values)
from ariadne.dataloader.region_patches_3d import grid_leaves_3d, patch_positions_3d, volume_geometry
from ariadne.dataloader.region_streams_3d import Grid3DRegionStream
from ariadne.dataloader.pointcloud_patches import canonical
from ariadne.joint.pou_cache import context_needs_cached, leaves_geometry_cached

ENC_HOPS = 2
OVERLAP = 0.5
KNN = 12
GRID_BLOCK = {2: 4, 3: 2}          # grid leaf edge in cells: 4x4 in 2D, 2^3 in 3D
CROP3D, RIM3D = 20, 3


def finish(geo, idx, values, dim3, meta, extent=1.0):
    """leaves_geometry dict + values -> window dict (region_patches contract + leaf_dim3 / leaf_scored / _meta)."""
    w = with_values(geo, idx, np.asarray(values, np.float32))
    if extent != 1.0:
        w["leaf_logh"] = (w["leaf_logh"].astype(np.float64) - np.log(float(extent))).astype(np.float32)
    L = len(w["leaf_logh"])
    w["leaf_dim3"] = np.full(L, float(dim3), np.float32)
    sc = np.zeros(L, bool)
    sc[np.asarray(w["q_leaf"], np.int64)] = True
    w["leaf_scored"] = sc
    m = dict(meta)
    m.update(n_scored=int(w["n_q"]), n_enc_points=int(np.asarray(w["leaf_mask"]).sum()), n_enc_leaves=int(L),
             n_scored_leaves=int(sc.sum()))
    w["_meta"] = m
    return w


def shift_geometry(geo, centers, halves, levels, points, shift, dx, overlap=OVERLAP):
    """Opt-in leaf-frame offset of a grid window (7 Nov 2026, renders/queryable_field; train_joint --grid-offset): every
    leaf centre moves by shift * dx (shift (d,) in grid cells, |shift| <= 0.5, the same for all leaves), so each leaf
    keeps exactly its points (|u| <= 1) while they sit at u = u0 - shift dx / h instead of the aligned u0. Leaf graph,
    counts, sizes and queries are unchanged (the kNN offsets c_j - c_i are shift-invariant); the encoder positions and
    the PoU pairs of the query points are rebuilt against the shifted centres. -> a new geometry dict."""
    sh = np.asarray(shift, np.float64)
    c = np.asarray(centers, np.float64)
    if sh.shape != (c.shape[1],) or np.abs(sh).max() > 0.5 + 1e-12:
        raise ValueError(f"shift {shift} must have {c.shape[1]} components with |s| <= 0.5")
    delta = sh * float(dx)
    out = dict(geo)
    h = np.asarray(halves, np.float64)
    d3 = _pad3(delta[None])[0]                                         # (3,), 2D: z = 0
    out["leaf_pos"] = (np.asarray(geo["leaf_pos"], np.float64) - d3[None, None, :] / h[:, None, None]).astype(np.float32)
    q = np.asarray(points, np.float64)[np.asarray(geo["q_gidx"], np.int64)]
    p_pt, p_leaf, p_u, p_own = pou_pairs(q, c + delta[None], h, levels, overlap, own=np.asarray(geo["q_leaf"], np.int64))
    out.update(p_pt=p_pt, p_leaf=p_leaf, p_u=p_u, p_own=p_own)
    return out


_SR_GEO = {}


def superres_window(y, p, dx, parity, q_idx, dim3, meta, overlap=OVERLAP, knn=KNN):
    """Opt-in grid super-resolution window (7 Nov 2026, renders/queryable_field; train_joint --grid-superres): the
    ENCODER sees the stride-2 subsample y[parity::2, ...] on p^d leaves in the training frame (coarse spacing dx, the
    data type's training spacing, so leaf sizes and tokens are those of ordinary windows), and the DECODER is scored at
    the fine points q_idx (flat indices into y): the coarse points themselves and the midpoints between them (in-leaf
    u = -0.5, 0, 0.5 and the faces +-1 for 2^3 leaves), whose true values are the fine grid's. Whole coarse field,
    every leaf scored (exact). Coarse point j <-> fine index 2 j + parity at frame (j + 0.5) dx; fine index i at frame
    (0.5 + (i - parity) / 2) dx. y (fine grid, 2D or 3D, even sides), parity (d,) in {0, 1}."""
    y = np.asarray(y, np.float32)
    d = y.ndim
    par = np.asarray(parity, np.int64)
    coarse = np.ascontiguousarray(y[tuple(slice(int(a), None, 2) for a in par)])
    cs = coarse.shape
    if any(c % p for c in cs):
        raise ValueError(f"coarse grid {cs} not divisible into {p}-cell leaves")
    key = (cs, int(p), float(dx), float(overlap), int(knn))
    if key not in _SR_GEO:
        if d == 3:
            gl, geo = volume_geometry(cs, p, dx, overlap, knn)
        else:
            gl = grid_leaves(cs[0] // p, cs[1] // p, p, dx)
            L = len(gl.centers)
            pos = np.broadcast_to(patch_positions(p), (L, p * p, 3))
            geo = leaves_geometry(pos, np.ones((L, p * p), bool), gl.carve, gl.centers, gl.halves, gl.levels,
                                  gl.counts, gl.points, overlap, knn)
        _SR_GEO[key] = (gl, geo)
    gl, geo = _SR_GEO[key]
    q_idx = np.asarray(q_idx, np.int64)
    sub = np.stack(np.unravel_index(q_idx, y.shape), 1)                              # (Q, d) fine indices
    qx = (0.5 + (sub - par[None]) / 2.0) * float(dx)                                 # frame positions
    nb = np.asarray(cs) // p
    blk = np.clip(np.floor(qx / (p * dx)).astype(np.int64), 0, nb - 1)
    own = blk[:, 0] * nb[1] + blk[:, 1] if d == 2 else (blk[:, 0] * nb[1] + blk[:, 1]) * nb[2] + blk[:, 2]
    p_pt, p_leaf, p_u, p_own = pou_pairs(qx, gl.centers, gl.halves, gl.levels, overlap, own=own)
    g2 = dict(geo)
    g2.update(p_pt=p_pt, p_leaf=p_leaf, p_u=p_u, p_own=p_own, q_leaf=own, q_slot=np.zeros(len(own), np.int64),
              q_gidx=np.zeros(len(own), np.int64), n_q=len(own))
    w = finish(g2, gl.carve, coarse.ravel(), dim3, dict(meta, whole=True, origin=None, superres=True,
                                                        parity=[int(a) for a in par]))
    w["q_val"] = y.ravel()[q_idx].astype(np.float32)
    return w


def collate_windows(ws):
    """Window dicts -> one flat torch batch: region_patches.collate + leaf_win (L,) i64, meta (list), n_win."""
    metas = [w["_meta"] for w in ws]
    ws2 = [{k: v for k, v in w.items() if k != "_meta"} for w in ws]
    b = collate(ws2)
    nl = [len(w["leaf_logh"]) for w in ws2]
    b["leaf_win"] = torch.from_numpy(np.repeat(np.arange(len(ws2)), nl))
    b["meta"] = metas
    b["n_win"] = len(ws2)
    return b


# ──────────────────────────────────────────────────────────────────────────────
# grids
# ──────────────────────────────────────────────────────────────────────────────
class Grid2DBuilder:
    """Whole-field windows of a 2D grid (all leaves scored; geometry built once per resolution)."""

    def __init__(self, shape, p=4, overlap=OVERLAP, knn=KNN):
        X, Y = (int(s) for s in shape)
        if X % p or Y % p:
            raise ValueError(f"grid {shape} not divisible into {p}x{p} leaves")
        self.shape, self.p = (X, Y), int(p)
        self.dx = 1.0 / max(X, Y)
        nI, nJ = X // p, Y // p
        self.gl = grid_leaves(nI, nJ, p, self.dx)
        L = nI * nJ
        pos = np.broadcast_to(patch_positions(p), (L, p * p, 3))
        self.geo = leaves_geometry(pos, np.ones((L, p * p), bool), self.gl.carve, self.gl.centers, self.gl.halves,
                                   self.gl.levels, self.gl.counts, self.gl.points, overlap, knn)
        self.n_leaves = L

    def window(self, field, meta, shift=None):
        """field (X, Y) in y space -> window (whole field). shift (2,): opt-in leaf-frame offset in pixels
        (shift_geometry; None = the aligned leaves)."""
        geo = self.geo
        if shift is not None:
            geo = shift_geometry(geo, self.gl.centers, self.gl.halves, self.gl.levels, self.gl.points, shift, self.dx)
            meta = dict(meta, shift=[float(x) for x in shift])
        return finish(geo, self.gl.carve, np.ascontiguousarray(field, np.float32).ravel(), 0.0,
                      dict(meta, whole=True, origin=None))


class Crop3D(Grid3DRegionStream):
    """Grid3DRegionStream's crop / rim / dependency-box machinery on a G^3 volume without its HDF5 source: only
    data.G / data.dx are used by the methods reused here (edges, rim_set, scored, placements, global_ids, full_needs,
    dependency_boxes, encctx_filter, check_complete, geometry)."""

    def __init__(self, G, p=2, crop=CROP3D, rim=RIM3D, overlap=OVERLAP, knn=KNN, enc_hops=ENC_HOPS, workers=1):
        IterableDataset.__init__(self)
        self.data = SimpleNamespace(G=int(G), dx=1.0 / int(G), source=f"grid{G}")
        self.split, self.B, self.crop, self.rim, self.p = "n/a", 1, int(crop), int(rim), int(p)
        self.overlap, self.knn, self.enc_hops = float(overlap), int(knn), int(enc_hops)
        if G % p:
            raise ValueError(f"grid {G} not divisible into {p}^3 leaves")
        self.nL = G // p
        if not 1 <= self.crop < self.nL:
            raise ValueError(f"crop {crop} must be < {self.nL} leaves (use the whole volume otherwise)")
        self.gl = grid_leaves_3d(self.crop, self.crop, self.crop, self.p, self.data.dx)
        L = len(self.gl.centers)
        self.pos = np.broadcast_to(patch_positions_3d(self.p), (L, self.p ** 3, 3))
        self.mask = np.ones((L, self.p ** 3), dtype=bool)
        self._cfg, self._drop, self.n_bad, self.check_info = {}, {}, None, None
        if self.enc_hops > 0:
            self.encctx_filter(workers=workers)
        else:
            self.check_complete(workers=workers)
        for o in self.placements():               # every domain-face pattern's geometry, before workers fork
            self.geometry(self.edges(o))

    def __iter__(self):                           # not a stream here
        raise TypeError("Crop3D is a window builder, not a stream")


_BUILDERS = {}


def grid3d_builder(shape, p=2, crop=CROP3D, rim=RIM3D, overlap=OVERLAP, knn=KNN, enc_hops=ENC_HOPS, workers=1):
    """Shared per configuration (every 64^3 dataset uses the same crop geometry / filter)."""
    key = (tuple(int(s) for s in shape), p, crop, rim, float(overlap), knn, enc_hops)
    if key not in _BUILDERS:
        _BUILDERS[key] = Grid3DBuilder(shape, p, crop, rim, overlap, knn, enc_hops, workers)
    return _BUILDERS[key]


class Grid3DBuilder:
    def __init__(self, shape, p=2, crop=CROP3D, rim=RIM3D, overlap=OVERLAP, knn=KNN, enc_hops=ENC_HOPS, workers=1):
        D, H, W = (int(s) for s in shape)
        if not D == H == W:
            raise ValueError(f"expected a cubic 3D grid, got {shape}")
        self.shape, self.p, self.G = (D, H, W), int(p), D
        self.nL = D // p
        self.whole = crop >= self.nL
        if self.whole:
            self.gl, self.geo = volume_geometry(self.shape, p, 1.0 / D, overlap, knn)
            self.crop = None
            self.n_leaves = len(self.gl.centers)
        else:
            self.crop = Crop3D(D, p, crop, rim, overlap, knn, enc_hops, workers)
            self.n_leaves = len(self.crop.gl.centers)

    @property
    def check_info(self):
        return None if self.whole else self.crop.check_info

    def window(self, vol, meta, rng=None, origin=None, shift=None):
        """vol (G, G, G) in y space -> window (whole volume, or a crop at `origin` / a random origin). shift (3,):
        opt-in leaf-frame offset in voxels (shift_geometry; None = the aligned leaves). A crop's scored leaves keep
        rim 3 >= the one-leaf reach of the shifted PoU candidates (corner neighbours included) plus 2 encoder hops."""
        if self.whole:
            geo = self.geo
            if shift is not None:
                geo = shift_geometry(geo, self.gl.centers, self.gl.halves, self.gl.levels, self.gl.points, shift,
                                     1.0 / self.G)
                meta = dict(meta, shift=[float(x) for x in shift])
            return finish(geo, self.gl.carve, np.ascontiguousarray(vol, np.float32).ravel(), 1.0,
                          dict(meta, whole=True, origin=None))
        c, p, cr = self.crop.crop, self.p, self.crop
        o = np.asarray(origin if origin is not None else rng.integers(0, self.nL - c + 1, size=3), np.int64)
        px = np.ascontiguousarray(vol[o[0] * p:(o[0] + c) * p, o[1] * p:(o[1] + c) * p, o[2] * p:(o[2] + c) * p],
                                  np.float32).ravel()
        geo = cr.geometry(cr.edges(o))
        if shift is not None:
            geo = shift_geometry(geo, cr.gl.centers, cr.gl.halves, cr.gl.levels, cr.gl.points, shift, cr.data.dx)
            meta = dict(meta, shift=[float(x) for x in shift])
        return finish(geo, cr.gl.carve, px, 1.0, dict(meta, whole=False, origin=o.tolist()))


# ──────────────────────────────────────────────────────────────────────────────
# point items (meshes, surfaces, volumes)
# ──────────────────────────────────────────────────────────────────────────────
class PointItem:
    """One point item loaded for window building: values in y space (N, F) f32, points (N, d) f64, extent, and per
    (n_max, phase) the leaf cache, cached PoU pairs, context-needs CSR and edge arrays (lazily)."""

    def __init__(self, ds, split, i, codec, pou):
        self.ds, self.split, self.i, self.pou = ds, split, int(i), pou
        it = ds.item(split, i)
        self.valid = np.asarray(it["valid"], bool)
        self.member, self.time, self.tag = it["member"], it["time"], it["tag"]
        self.norm = None
        if hasattr(codec, "for_item"):        # opt-in per-item constants (joint/item_norm.py): ride in the window meta
            codec = codec.for_item(it, split, field_axis=1)
            self.norm = {f: codec.params(f) for f in ds.fields}
        self.values = codec.forward_fields(ds.fields, it["values"], axis=1)          # (N, F) y space
        g = ds.geometry(split, i)
        self.pts = np.asarray(g.points, np.float64)
        self.extent, self.n_phases, self.gid = float(g.extent), int(g.n_phases), int(g.gid)
        self.dim3 = 1.0 if ds.dim == 3 else 0.0
        self._lv = {}

    @property
    def n_points(self):
        return int(len(self.pts))

    def leaves(self, n_max, phase=0):
        k = (int(n_max), int(phase))
        if k not in self._lv:
            lc = self.ds.cache(self.split, self.i, n_max, phase)
            ip = self.pou.pairs(self.split, self.i, n_max, phase, lc=lc, points=self.pts)
            ptr, need = context_needs_cached(ip, lc)
            self._lv[k] = dict(lc=lc, ip=ip, need_ptr=ptr, need=need, src=np.asarray(lc.edge_src, np.int64),
                               dst=lc.dst(), cells=lc.to_cells(), center=np.asarray(lc.center, np.float64),
                               half=np.asarray(lc.half, np.float64), count=np.asarray(lc.count, np.int64))
        return self._lv[k]

    def drop_leaves(self, keep=()):
        for k in list(self._lv):
            if k not in keep:
                del self._lv[k]


def exact_scored(lv, win, enc_hops=ENC_HOPS):
    """Graph-exact filter: -> (in_win (L,) bool, ok (len(win),) bool = window leaves whose needs all have exact
    tokens with enc_hops encoder-context hops, bad (L,) bool = bad_{enc_hops})."""
    L = len(lv["count"])
    in_win = np.zeros(L, bool)
    in_win[win] = True
    bad = ~in_win
    src, dst = lv["src"], lv["dst"]
    for _ in range(int(enc_hops)):
        bad = bad | (np.bincount(dst, weights=bad[src].astype(np.float64), minlength=L) > 0)
    ok = complete_leaves(win, ~bad, lv["need_ptr"], lv["need"])
    return in_win, ok, bad


def close_blockers(lv, win, frac, enc_hops=ENC_HOPS):
    """Opt-in window closure: win (sorted leaf ids) plus the enc_hops-hop in-ball of every blocker, a leaf with
    bad_{enc_hops} that >= frac of the window's graph-exact (not bad_{enc_hops}) leaves need. With the blockers' in-balls
    in the window the blockers' tokens are exact, so the leaves they blocked can be scored (exact_scored still decides).
    -> sorted leaf ids (win itself when there is no blocker)."""
    L = len(lv["count"])
    _, _, bad = exact_scored(lv, win, enc_hops)
    core = win[~bad[win]]
    if not len(core):
        return win
    ptr, need = lv["need_ptr"], lv["need"]
    lens = ptr[core + 1] - ptr[core]
    nd = need[np.repeat(ptr[core] - np.cumsum(lens) + lens, lens) + np.arange(int(lens.sum()))]
    nd = nd[bad[nd]]                                  # needs are unique per leaf: the count = leaves blocked
    nb = np.bincount(nd, minlength=L)
    m = (nb > 0) & (nb >= float(frac) * len(core))
    if not m.any():
        return win
    src, dst = lv["src"], lv["dst"]
    for _ in range(int(enc_hops)):                    # in-ball: j -> x with x in the set adds j
        m = m | (np.bincount(src, weights=m[dst].astype(np.float64), minlength=L) > 0)
    m[win] = True
    return np.flatnonzero(m)


def window_leaves(lv, target_points, rng, enc_hops=ENC_HOPS, seed_leaf=None, tries=8, whole=False, close_frac=None):
    """-> (win sorted leaf ids, ok mask over win, in_win, whole_item flag). The leaves nearest (centre distance) to a
    seed leaf until >= target_points points; the whole item if it holds <= target_points (or whole=True).
    close_frac: opt-in blocker closure of the window (close_blockers; None = off)."""
    cnt = lv["count"]
    L = len(cnt)
    if whole or int(cnt.sum()) <= int(target_points):
        win = np.arange(L, dtype=np.int64)
        return win, np.ones(L, bool), np.ones(L, bool), True
    c = lv["center"]
    for t in range(int(tries)):
        j0 = int(seed_leaf) if (seed_leaf is not None and t == 0) else int(rng.integers(L))
        d2 = ((c - c[j0]) ** 2).sum(1)
        order = np.argsort(d2, kind="stable")
        k = min(L, int(np.searchsorted(np.cumsum(cnt[order]), int(target_points))) + 1)
        win = np.sort(order[:k])
        if close_frac is not None:
            win = close_blockers(lv, win, close_frac, enc_hops)
        in_win, ok, _ = exact_scored(lv, win, enc_hops)
        if ok.any():
            return win, ok, in_win, False
    raise RuntimeError(f"no window with an exact scored leaf in {tries} tries (target {target_points} points)")


def window_edges(lv, win, in_win):
    """The cache's kNN CSR restricted to the window: (src, dst) in window-local ids (sorted by (dst, src)), rel, logr."""
    src, dst = lv["src"], lv["dst"]
    keep = in_win[src] & in_win[dst]
    s, d = src[keep], dst[keep]
    gmap = np.full(len(in_win), -1, np.int64)
    gmap[win] = np.arange(len(win))
    c, h = lv["center"], lv["half"]
    rel = (c[s] - c[d]) / h[d][:, None]
    logr = np.log(h[s] / h[d])
    return gmap[s], gmap[d], _pad3(rel).astype(np.float32), logr.astype(np.float32)


def point_window(item, fi, n_max, phase, target_points, rng=None, enc_hops=ENC_HOPS, overlap=OVERLAP, knn=KNN,
                 whole=False, u_on_device=True, seed_leaf=None, meta=None, close_frac=None):
    """One window of `item` for field index fi at leaf size n_max / tiling phase (see the module docstring)."""
    lv = item.leaves(n_max, phase)
    win, ok, in_win, is_whole = window_leaves(lv, target_points, rng, enc_hops, seed_leaf=seed_leaf, whole=whole,
                                              close_frac=close_frac)
    scored = np.flatnonzero(ok)
    edges = window_edges(lv, win, in_win)
    pos, mask, idx = canonical(item.pts, lv["cells"], n_max, leaves=win)
    lc = lv["lc"]
    geo = leaves_geometry_cached(pos, mask, idx, lv["center"][win], lv["half"][win], np.asarray(lc.depth)[win],
                                 lv["count"][win], item.pts, overlap, knn, pairs=lv["ip"], leaf_ids=win,
                                 q_leaves=scored, edges=edges, u_on_device=u_on_device)
    m = dict(meta or {})
    m.update(item=item.i, member=item.member, time=item.time, tag=item.tag, fi=int(fi), n_max=int(n_max),
             phase=int(phase), whole=bool(is_whole), n_item_leaves=int(len(lv["count"])),
             leaf_ids=win)                                # item leaf id of each window leaf
    if getattr(item, "norm", None):                       # opt-in per-item constants: the window's own inverse
        m["norm"] = item.norm[item.ds.fields[int(fi)]]
    return finish(geo, idx, item.values[:, fi], item.dim3, m, extent=item.extent)


def whole_item_window(item, fi, n_max, phase=0, overlap=OVERLAP, knn=KNN, u_on_device=True, meta=None):
    """All leaves, all points scored (evaluation / exactness reference)."""
    return point_window(item, fi, n_max, phase, target_points=np.inf, whole=True, overlap=overlap, knn=knn,
                        u_on_device=u_on_device, meta=meta)
