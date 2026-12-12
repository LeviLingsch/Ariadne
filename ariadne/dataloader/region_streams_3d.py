"""Context-decoder training windows on 3D data (model/patch_context_decoder.py, scripts/train_context_decoder.py
--source shear | tg | nasa_crm). The 2D streams are in region_patches.py (RiemannRegionStream, ConeRegionStream);
every geometric primitive is reused unchanged from there and from region_patches_3d.py:
  grid_leaves_3d / patch_positions_3d     p^3 voxel leaves in the carve of scripts/eval_patch_gnn_ae.py
                                          (leaf b = (bi nJ + bj) nK + bk, slot (a p + b) p + c, positions =
                                          grid_cell_centers(p) = the voxel's PoU coordinate u in its own leaf)
  knn_edges, pou_pairs, context_needs, complete_leaves, leaves_geometry, with_values, collate   dimension-free

Sources
  shear     IEU_3D_CylindricalShearFlowLowRes (64^3, 10000 members x 5 times, u v w) -> 2^3 leaves, 32^3 per field.
  tg        IEU_3D_TaylorGreenN32T50 (32^3, 10000 members x 51 times, u v w) -> 2^3 leaves, 16^3 per field.
            Members, fields and stats come from the tokenizer's data config (configs/data_3d_ieu_shear.yaml: random
            split, seed 0 -- the eval's test members [3577, 8925, ...] are its first test members;
            data_3d_taylorgreen.yaml: contiguous, 9640 train / 180 val / 180 test). All times. Values are z-scored
            exactly as the tokenizers were trained and evaluated: (x - mean) / (std + 1e-6) in float32
            (real_patches.py, eval_patch_gnn_ae.py), so the whole-volume tokens equal eval_patch_gnn_ae's.
            Frame: voxel (i, j, k) sits at ((i, j, k) + 0.5) / G (unit cube, as GridAsPointsSource), so the leaf
            half-size is h = p / (2 G) (shear 1/64, TG 1/32). The decoder's only absolute-scale input is log h; the
            frame is recorded in the checkpoint (args.grid3d) and scripts/eval_context_decoder_3d.py uses it.
            Window = a crop of crop^3 leaves at leaf (p-voxel) alignment, random origin; scored = leaves at least
            `rim` leaves from every crop face that is NOT a domain face (leaves on a real domain face have all the
            context they will ever have). crop = nL (TG default 16) is the whole volume, every leaf scored, i.e.
            training on exactly the evaluation graph. Volumes are NOT periodic here (as in the tokenizer eval).
            Completeness (check_complete, run at construction for EVERY placement, raises otherwise): each scored
            leaf's 1-hop kNN neighbours and all PoU candidates of its voxels in the WHOLE volume lie in the crop.
            In 3D with k = 12 the interior graph is the 6 face + 12 edge neighbours (reach 1 leaf), but a leaf on
            a domain edge / corner ties at distance 2 (reach 2 along the free axes), so rim 1 fails and rim 2
            passes (tested in scripts/selftest_context_3d.py).
            ENCODER-SIDE CONTEXT (enc_hops = K > 0, Track B3 in 3D: patch_encoder_context.EncCtxTokenizer): a token
            then depends on the inputs of every leaf within K hops of the kNN graph, so a scored leaf is exact only if
            the tokens of its needs (own, 1-hop kNN neighbours, PoU candidates) are, i.e. if its DEPENDENCY BOX -- the
            bounding box, in leaf-lattice coordinates, of the K-hop balls of all its needs in the whole-volume graph
            (token_dependency_boxes) -- lies in the crop (the crop is a box, so box containment == every such leaf in
            the crop; a K-hop ball inside the crop also gives each of its (K-1)-hop leaves its whole-volume neighbour
            set there, see knn_edges). Interior reach = 1 + K leaves (K = 2: 3); next to a domain edge the tie at
            distance 2 widens it along the free axis (up to 6 at K = 2). Scored = the rim set MINUS the leaves whose
            box is not in the crop (the dropped set only depends on which crop faces are domain faces -- checked, the
            union over placements is used otherwise), so EVERY scored leaf gets exactly its whole-volume tokens;
            shear crop 20 / rim 3 drops ~0.06% of the rim set (domain-edge leaves), rim 6 would need no drop but
            scores 3x fewer leaves. As in the reference runs, the decoder mixer's hops 2..mix_layers are not covered.
            A control without encoder context passes the same enc_hops so it trains on the SAME windows.
            PoU at the voxel centres (the evaluated points) with 2^3 leaves: the own leaf has |u_d| = 0.5, a
            neighbour |u_d| = 1.5 or 2.5. overlap 0.5 puts the near neighbours exactly on their expanded boundary
            (|u| = 1.5 = 1 + overlap, weight 0), so only the own leaf contributes and only the mixer can act;
            overlap 1.0 (expanded half-size 2 voxels) makes every voxel a blend of the 2^3 leaves around its
            corner (interior 8 candidates, bump weights 0.68 own / 0.15 face / 0.03 edge / 0.007 corner neighbour).
  nasa_crm  NASA-CRM surface point clouds (3D, ~454k points, PressureCoefficient), octree leaves with the tokenizer's
            n_max / base_div (PatchTok_nasa_crm: RECOMMENDED 24 / 32). PointCloudRegionStream is ConeRegionStream on any
            pointcloud_patches source (its windows, per-window completeness filter and item pools are
            dimension-free): the W leaves nearest to a random seed leaf by centre, scored = within inner_frac of the
            window radius AND complete (every 1-hop neighbour and PoU candidate in the window). Train/val/test =
            NASACRMSource's split (train/ minus its last 10 files / those 10 / test/).
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
from omegaconf import OmegaConf
from torch.utils.data import IterableDataset

from ariadne.dataloader.pointcloud_patches import field_stats, make_source
from ariadne.dataloader.real_patches import split_members
from ariadne.dataloader.region_patches import (ConeRegionStream, _worker_rng, collate, complete_leaves,
                                                 context_needs, knn_edges, leaves_geometry, tokenizer_leaf_setting,
                                                 with_values)
from ariadne.dataloader.region_patches_3d import grid_leaves_3d, patch_positions_3d

_CFG_DIR = Path(__file__).resolve().parents[1] / "configs"     # the code snapshot's own configs when run from one
GRID3D_CONFIGS = {"shear": _CFG_DIR / "data_3d_ieu_shear.yaml", "tg": _CFG_DIR / "data_3d_taylorgreen.yaml"}
GRID3D_DEFAULT_CROP = {"shear": 16, "tg": 16}
PC3D_SOURCES = ("nasa_crm",)
SOURCES_3D = tuple(GRID3D_CONFIGS) + PC3D_SOURCES


# ──────────────────────────────────────────────────────────────────────────────
# 3D grids
# ──────────────────────────────────────────────────────────────────────────────
class Grid3DData:
    """A (member, time, D, H, W) dataset as its data config describes it: fields, member split, z-score stats."""

    def __init__(self, source, data_cfg=None):
        self.source = source
        self.cfg_path = str(data_cfg or GRID3D_CONFIGS[source])
        cfg = OmegaConf.load(self.cfg_path)
        self.path, self.fields = str(cfg.path), [str(f) for f in cfg.fields]
        # (mean, std + 1e-6) as python floats: (x - mean) / sd on float32 input is then bit-identical to
        # real_patches.py (tokenizer training) and eval_patch_gnn_ae.py::main.norm (the reference eval)
        self.stats = {f: (float(cfg.means[f]), float(cfg.stds[f]) + 1e-6) for f in self.fields}
        with h5py.File(self.path, "r") as h:
            shp = h[self.fields[0]].shape
        self.n_members, self.n_t, self.shape = int(shp[0]), int(shp[1]), tuple(int(s) for s in shp[2:])
        if len(self.shape) != 3 or len(set(self.shape)) != 1:
            raise ValueError(f"{self.path}: expected a cubic 3D grid, got {self.shape}")
        tr, va, te = split_members(cfg, self.n_members)
        self.members = {"train": np.asarray(tr, np.int64), "val": np.asarray(va, np.int64),
                        "test": np.asarray(te, np.int64)}
        self.G = self.shape[0]
        self.dx = 1.0 / self.G

    def norm(self, f, raw):
        mu, sd = self.stats[f]
        return ((raw - mu) / sd).astype(np.float32)

    def denorm(self, f, z):
        mu, sd = self.stats[f]
        return z * sd + mu

    def read(self, h, m, t, fields=None):
        """-> (F, D, H, W) float32 z-scored volumes of member m, time t."""
        return np.stack([self.norm(f, h[f][int(m), int(t)].astype(np.float32)) for f in (fields or self.fields)])


def grid3d_info(data: Grid3DData, p, crop, rim):
    return {"source": data.source, "data_config": data.cfg_path, "path": data.path, "fields": data.fields,
            "stats": {f: list(v) for f, v in data.stats.items()}, "shape": list(data.shape), "p": int(p),
            "dx": data.dx, "h": p * data.dx / 2, "crop": int(crop), "rim": int(rim)}


def token_dependency_boxes(coords, src, dst, ptr, need, hops):
    """Encoder-side context: for every leaf l, the bounding box (in integer lattice coordinates `coords` (L, D))
    of all leaves whose INPUTS feed a token that l's decoder needs, when every token sees `hops` hops of the
    directed kNN graph (messages src j -> dst i, as TokenMixer) before the per-patch quantizer:
        ball_0(x) = {x},  ball_k(x) = ball_{k-1}(x) U ball_{k-1}(j) for every edge j -> x,
        T(l)      = U_{x in {l} U needs(l)} ball_hops(x)          (needs: region_patches.context_needs CSR)
    Boxes propagate exactly (the hull of a union is the hull of the hulls), so no L x L matrix is formed.
    -> (lo, hi) (L, D) int64, inclusive; hops = 0 gives the hull of the needs themselves."""
    lo = np.asarray(coords, dtype=np.int64).copy()
    hi = lo.copy()
    for _ in range(int(hops)):
        nlo, nhi = lo.copy(), hi.copy()
        np.minimum.at(nlo, dst, lo[src])
        np.maximum.at(nhi, dst, hi[src])
        lo, hi = nlo, nhi
    rows = np.repeat(np.arange(len(lo)), np.diff(ptr))
    tlo, thi = lo.copy(), hi.copy()
    np.minimum.at(tlo, rows, lo[need])
    np.maximum.at(thi, rows, hi[need])
    return tlo, thi


class Grid3DRegionStream(IterableDataset):
    """Random (member, time, field) volumes, random crop^3-leaf windows (see the module docstring).
    enc_hops > 0: scored leaves are exact for that many encoder-context hops (dependency-box filter)."""

    def __init__(self, source="shear", split="train", batch=4, crop=16, rim=2, p=2, overlap=1.0, knn=12,
                 vols_per_read=8, batches_per_read=16, seed=0, data_cfg=None, times=None, check=True, workers=1,
                 enc_hops=0):
        super().__init__()
        self.data = Grid3DData(source, data_cfg)
        self.split, self.B, self.crop, self.rim, self.p = split, batch, int(crop), int(rim), int(p)
        self.overlap, self.knn, self.V, self.K, self.seed = float(overlap), int(knn), vols_per_read, batches_per_read, seed
        self.enc_hops = int(enc_hops or 0)
        self.members = self.data.members[split]
        self.times = np.arange(self.data.n_t) if times is None else np.asarray(times)
        G = self.data.G
        if G % self.p:
            raise ValueError(f"grid {G} not divisible into {p}^3 leaves")
        self.nL = G // self.p
        if not 1 <= self.crop <= self.nL:
            raise ValueError(f"crop {crop} leaves not in [1, {self.nL}]")
        self.gl = grid_leaves_3d(self.crop, self.crop, self.crop, self.p, self.data.dx)
        L = len(self.gl.centers)
        self.pos = np.broadcast_to(patch_positions_3d(self.p), (L, self.p ** 3, 3))
        self.mask = np.ones((L, self.p ** 3), dtype=bool)
        self._cfg = {}
        self.n_bad = None
        self._drop = {}                  # enc_hops > 0: edges -> local ids of rim-set leaves with an inexact token
        self.check_info = None
        if self.enc_hops > 0:            # always (also with check=False): the filter DEFINES the scored set
            self.encctx_filter(workers=workers)
        elif check:
            self.check_complete(workers=workers)

    @property
    def info(self):
        return grid3d_info(self.data, self.p, self.crop, self.rim)

    def edges(self, o):
        """o = crop origin in leaves (3,) -> (lo_i, hi_i, lo_j, hi_j, lo_k, hi_k): which crop faces are domain faces."""
        return tuple(bool(x) for oo in o for x in (oo == 0, oo + self.crop == self.nL))

    def rim_set(self, edges):
        c, r, gl = self.crop, self.rim, self.gl
        ok = np.ones(len(gl.centers), dtype=bool)
        for a, b in enumerate((gl.bi, gl.bj, gl.bk)):
            lo, hi = edges[2 * a], edges[2 * a + 1]
            ok &= ((b >= r) | lo) & ((b < c - r) | hi)
        return ok

    def scored(self, edges):
        ok = self.rim_set(edges)
        drop = self._drop.get(tuple(edges))
        if drop is not None and len(drop):
            ok[drop] = False
        return ok

    def placements(self):
        n_o = self.nL - self.crop + 1
        return np.stack(np.meshgrid(*[np.arange(n_o)] * 3, indexing="ij"), -1).reshape(-1, 3)

    def global_ids(self, o):
        gl, nL = self.gl, self.nL
        return ((o[0] + gl.bi) * nL + (o[1] + gl.bj)) * nL + (o[2] + gl.bk)

    def full_needs(self, workers=1):
        """CSR context needs (region_patches.context_needs) of the WHOLE nL^3-leaf volume."""
        full = grid_leaves_3d(self.nL, self.nL, self.nL, self.p, self.data.dx)
        own = np.empty(len(full.points), np.int64)
        own[full.carve.ravel()] = np.repeat(np.arange(len(full.centers)), self.p ** 3)
        return context_needs(full.points, own, full.centers, full.halves, full.levels, self.overlap, self.knn,
                             workers=workers)

    def check_complete(self, workers=1):
        """Raise unless, for EVERY crop placement, each scored leaf's 1-hop kNN neighbours and its voxels' PoU
        candidates in the whole volume lie inside the crop. Stores the count of failing (placement, leaf) pairs."""
        ptr, need = self.full_needs(workers)
        in_win = np.zeros(self.nL ** 3, dtype=bool)
        bad = 0
        for o in self.placements():
            glob = self.global_ids(o)
            in_win[:] = False
            in_win[glob] = True
            bad += int((~complete_leaves(glob[self.scored(self.edges(o))], in_win, ptr, need)).sum())
        self.n_bad = bad
        if bad:
            raise ValueError(f"crop {self.crop} / rim {self.rim} (overlap {self.overlap}, knn {self.knn}): {bad} scored "
                             "leaves (over all placements) lack context they have in the whole volume; increase --rim3d")

    def dependency_boxes(self, workers=1):
        """Whole-volume token_dependency_boxes for self.enc_hops -> (lo, hi) (nL^3, 3) in leaf coordinates."""
        full = grid_leaves_3d(self.nL, self.nL, self.nL, self.p, self.data.dx)
        ptr, need = self.full_needs(workers)
        src, dst, _, _ = knn_edges(full.centers, full.halves, self.knn)
        co = np.stack([full.bi, full.bj, full.bk], 1)
        lo, hi = token_dependency_boxes(co, src, dst, ptr, need, self.enc_hops)
        return co, lo, hi

    def encctx_filter(self, workers=1):
        """enc_hops > 0: for EVERY crop placement, the rim-set leaves whose dependency box leaves the crop (inexact
        token among their needs) are dropped from the scored set; stored per domain-face pattern (edges) -- the
        union over the placements sharing it, so the filter is exact for every placement (placement_independent
        records whether the union was ever needed). After filtering every scored leaf of every placement is
        re-checked (n_bad must be 0). Stats in self.check_info (also printed by the trainer)."""
        co, lo, hi = self.dependency_boxes(workers)
        nL, c = self.nL, self.crop
        lc = np.stack([self.gl.bi, self.gl.bj, self.gl.bk], 1)
        rel_lo, rel_hi = co - lo, hi - co
        mg = min(7, (nL - 1) // 2)                      # > the largest reach (6 at 2 hops) from every domain face
        inner = ((co >= mg) & (co < nL - mg)).all(1)
        per_edges, n_rim, n_pl, indep = {}, 0, 0, True
        sc_leaves = []
        for o in self.placements():
            e = self.edges(o)
            rim = self.rim_set(e)
            gid = self.global_ids(o)
            ok = (lo[gid] >= o).all(1) & (hi[gid] < o + c).all(1)
            d = np.flatnonzero(rim & ~ok)
            if e in per_edges and not np.array_equal(per_edges[e], d):
                indep = False
                per_edges[e] = np.union1d(per_edges[e], d)
            else:
                per_edges.setdefault(e, d)
            n_rim += int(rim.sum()); n_pl += 1
        self._drop = {e: np.asarray(d, np.int64) for e, d in per_edges.items()}
        bad = n_sc = 0
        for o in self.placements():
            sc = self.scored(self.edges(o))
            gid = self.global_ids(o)[sc]
            bad += int((~((lo[gid] >= o).all(1) & (hi[gid] < o + c).all(1))).sum())
            n_sc += int(sc.sum()); sc_leaves.append(int(sc.sum()))
        self.n_bad = bad
        n_drop = n_rim - n_sc
        self.check_info = dict(
            enc_hops=self.enc_hops, crop=c, rim=self.rim, overlap=self.overlap, knn=self.knn, placements=n_pl,
            leaves_per_window=len(lc), rim_scored=n_rim, dropped=n_drop, scored=n_sc, bad_after_filter=bad,
            dropped_frac=n_drop / max(n_rim, 1), placement_independent=bool(indep),
            scored_leaves_per_window_mean=n_sc / max(n_pl, 1), scored_leaves_per_window_min=int(min(sc_leaves)),
            scored_leaves_per_window_max=int(max(sc_leaves)),
            scored_points_per_window_mean=self.p ** 3 * n_sc / max(n_pl, 1),
            reach_interior=[int(rel_lo[inner].max()) if inner.any() else None,
                            int(rel_hi[inner].max()) if inner.any() else None],
            reach_max=[int(rel_lo.max()), int(rel_hi.max())])
        if bad:
            raise RuntimeError(f"encoder-context filter: {bad} scored leaves still inexact (bug)")
        return self.check_info

    def geometry(self, edges):
        """Cached: the window geometry only depends on which crop faces are domain faces."""
        if edges not in self._cfg:
            gl = self.gl
            self._cfg[edges] = leaves_geometry(self.pos, self.mask, gl.carve, gl.centers, gl.halves, gl.levels,
                                               gl.counts, gl.points, self.overlap, self.knn,
                                               q_leaves=np.flatnonzero(self.scored(edges)))
        return self._cfg[edges]

    def window(self, vol, o):
        """vol (D, H, W) z-scored field, o crop origin in leaves."""
        c, p = self.crop, self.p
        px = np.ascontiguousarray(vol[o[0] * p:(o[0] + c) * p, o[1] * p:(o[1] + c) * p, o[2] * p:(o[2] + c) * p]).ravel()
        return with_values(self.geometry(self.edges(o)), self.gl.carve, px)

    def __iter__(self):
        rng = _worker_rng(self.seed)
        n_o = self.nL - self.crop + 1
        F = len(self.data.fields)
        with h5py.File(self.data.path, "r") as h:
            while True:
                pool = np.stack([self.data.read(h, int(rng.choice(self.members)), int(rng.choice(self.times)))
                                 for _ in range(self.V)])
                for _ in range(self.K):
                    ws = []
                    for _ in range(self.B):
                        s, f = int(rng.integers(self.V)), int(rng.integers(F))
                        ws.append(self.window(pool[s, f], rng.integers(0, n_o, size=3)))
                    yield collate(ws)


# ──────────────────────────────────────────────────────────────────────────────
# 3D point clouds
# ──────────────────────────────────────────────────────────────────────────────
class PointCloudRegionStream(ConeRegionStream):
    """ConeRegionStream on any pointcloud_patches source (entry / window_leaves / window / __iter__ are inherited
    and dimension-free; only the source differs). Default: NASA-CRM, n_max 24 / base_div 32."""

    def __init__(self, source="nasa_crm", split="train", batch=16, window=256, inner_frac=0.7, n_max=24, base_div=32.0,
                 overlap=0.5, knn=12, pool_items=2, refresh_every=256, seed=0, jitter=None, stats=None, fields=None,
                 max_depth=12, source_kw=None):
        IterableDataset.__init__(self)
        self.split, self.B, self.W, self.inner_frac = split, batch, window, inner_frac
        self.n_max, self.base_div, self.max_depth = n_max, base_div, max_depth
        self.overlap, self.knn, self.seed = overlap, knn, seed
        self.pool_items, self.refresh_every = pool_items, refresh_every
        self.jitter = (split == "train") if jitter is None else bool(jitter)
        self.source = make_source(source, **(source_kw or {}))
        self.fields = list(fields or self.source.fields)
        self.stats = stats if stats is not None else field_stats(self.source, fields=self.fields)


# ──────────────────────────────────────────────────────────────────────────────
# scripts/train_context_decoder.py hooks
# ──────────────────────────────────────────────────────────────────────────────
def add_args_3d(ap):
    g = ap.add_argument_group("3D sources (shear, tg: 3D grids; nasa_crm: 3D surface clouds, which uses the --cone-* "
                              "window / pool args and --n-max / --base-div)")
    g.add_argument("--crop3d", type=int, default=None,
                   help="shear/tg: crop edge in leaves (default shear 16 of 32; tg 16 = the whole 16^3-leaf volume)")
    g.add_argument("--rim3d", type=int, default=2, help="shear/tg: unscored leaves at non-domain crop faces")
    g.add_argument("--vols-per-read", type=int, default=8, help="shear/tg: (member, time) volumes per worker read")
    g.add_argument("--batches-per-read", type=int, default=16, help="shear/tg: batches drawn from each read")
    g.add_argument("--window-enc-hops", type=int, default=None,
                   help="shear/tg: scored leaves exact for this many ENCODER-context hops (dependency-box filter, "
                        "Grid3DRegionStream enc_hops); default = --enc-ctx-layers. A control run without encoder context "
                        "passes the encctx run's value so both train on the SAME windows")
    g.add_argument("--selftest-3d", action="store_true",
                   help="with --selftest: also run the 3D-source self-tests (scripts/selftest_context_3d.py)")


def resolve_source_3d(args, tok_cfg):
    """Check the tokenizer matches the 3D source and fill in its data / leaf setting (recorded in args, hence in
    the checkpoint's config["args"]). 3D grids: the tokenizer must be the p = 2 one trained on this data config.
    nasa_crm: as the Cone path -- the leaves are the tokenizer's (n_max must match; base_div defaults to its)."""
    src = args.source
    if src in GRID3D_CONFIGS:
        data = Grid3DData(src)
        tp, tdc = tok_cfg.get("patch"), tok_cfg.get("data_config")
        if tp != 2 or tdc is None or Path(tdc).name != Path(data.cfg_path).name:
            raise SystemExit(f"tokenizer (patch {tp}, data {tdc}) is not a 2^3 tokenizer trained on {Path(data.cfg_path).name}")
        if args.crop3d is None:
            args.crop3d = min(GRID3D_DEFAULT_CROP[src], data.G // 2)
        args.grid3d = grid3d_info(data, 2, args.crop3d, args.rim3d)
        args.grid3d["window_enc_hops"] = window_enc_hops(args)
        print(f"[ctx-dec] {src}: {data.shape} grid, 2^3 leaves ({(data.G // 2) ** 3:,} per field), frame dx = 1/{data.G} "
              f"(h = {args.grid3d['h']:.6g}), crop {args.crop3d}^3 leaves, rim {args.rim3d}, fields {data.fields}, "
              f"{len(data.members['train'])} train / {len(data.members['val'])} val members, {data.n_t} times", flush=True)
        return
    tok_ds, tok_nmax, tok_bd = tokenizer_leaf_setting(tok_cfg)
    if tok_ds != src:
        raise SystemExit(f"tokenizer was trained on {tok_ds} leaves, not {src}")
    if args.n_max is not None and args.n_max != tok_nmax:
        raise SystemExit(f"--n-max {args.n_max} != the tokenizer's n_max {tok_nmax} (wrong leaves / bit rate)")
    args.n_max = tok_nmax
    if args.base_div is None:
        args.base_div = tok_bd
    elif args.base_div != tok_bd:
        print(f"[ctx-dec] WARNING: --base-div {args.base_div} != the tokenizer's {tok_bd}", flush=True)
    print(f"[ctx-dec] {src} leaves: n_max {args.n_max}, base_div {args.base_div} (tokenizer: n_max {tok_nmax}, "
          f"base_div {tok_bd}); windows {args.cone_window} leaves, inner {args.cone_inner}", flush=True)


def window_enc_hops(args):
    """Encoder-context hops the 3D-grid windows must be exact for: --window-enc-hops, else --enc-ctx-layers."""
    w = getattr(args, "window_enc_hops", None)
    return int(w) if w is not None else int(getattr(args, "enc_ctx_layers", 0) or 0)


def make_stream_3d(args, split, seed, batch, **kw):
    if args.source in GRID3D_CONFIGS:
        g = getattr(args, "grid3d", None) or {}
        return Grid3DRegionStream(source=args.source, split=split, batch=batch, crop=g.get("crop", args.crop3d),
                                  rim=args.rim3d, overlap=args.overlap, knn=args.knn, seed=seed,
                                  vols_per_read=args.vols_per_read, batches_per_read=args.batches_per_read,
                                  enc_hops=window_enc_hops(args), workers=4 if window_enc_hops(args) > 0 else 1)
    if window_enc_hops(args) > 0:
        raise SystemExit(f"encoder-side context windows are implemented for the 3D grids only, not {args.source}")
    pk = ({"pool_items": args.cone_pool, "refresh_every": args.cone_refresh} if split == "train"
          else {"pool_items": 4, "refresh_every": 10 ** 9})
    pk.update(kw)
    return PointCloudRegionStream(source=args.source, split=split, batch=batch, window=args.cone_window,
                                  inner_frac=args.cone_inner, n_max=args.n_max, base_div=args.base_div,
                                  overlap=args.overlap, knn=args.knn, seed=seed, **pk)
