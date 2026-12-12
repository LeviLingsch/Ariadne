"""Mixture sampling of the joint tokenizer (JOINT_TRAINER_DESIGN.md sections 4.2 and 5.2).

  1. types       each of the 5 data types gets exactly ONE micro-batch per optimizer step (weight 1/5)
  2. datasets    equal weight within a type unless the registry sets `sample_weight` (default 1; mixture.sample_weights)
                 (1/4 in grid2d, grid3d, mesh2d, surface3d; 1/3 in volume3d in the full run;
                 1 per type in the check run)
  3. components  uniform over the dataset's valid components: a dynamic component is an (item, field) pair with
                 valid = 1, item = (sample, time) as stored in the train shards; a static component is a (member,
                 static field) pair of a grid with static fields (awa2d_layer c, ewa3d_seismic lambda / mu / density).
                 A dataset's share is independent of its field count, and invalid pairs are never drawn.

Grids draw a component directly (memory-mapped reads of one field). Point datasets keep a pool of loaded items per
worker; items enter the pool with probability proportional to their number of valid fields and a window takes a
uniform pool item and a uniform valid field of it, so every (item, field) component has the same probability in
expectation. An item is replaced after R_d windows, a per-DATASET constant (the same for all its items, so the
component shares stay uniform): R_d = clamp(ceil(refresh_k * mean points per item / window target), refresh_min,
refresh_every), e.g. 8 for items that fit in one window (team7_cc, seq2d, awa2d_csin, ...: a whole-item window is fixed
by (item, field, n_max, phase), so a long reuse would repeat the same few windows), 15 for cone2d, 38 for nasa_crm.

Loss weighting (train_joint.py): the packer's window count N per micro-batch depends on window sizes, so the trainer
divides each micro-batch's SUMMED window losses by a per-type constant (the running mean of N over the previous
micro-batches), not by that batch's N: by Wald's identity every drawn window then has the same expected loss weight,
so each dataset's realised weight equals its sampling probability (a batch-local mean would give 1/N per window and
favour datasets / crop placements whose windows fill a micro-batch alone).

One TypeStream per type (an IterableDataset; each DataLoader worker yields ready, collated micro-batches): a
micro-batch draws windows until it holds >= min_scored scored points (capped at max_encoded encoded points), each
window from a dataset drawn with the within-type weights. Point types draw n_max ONCE per micro-batch from
nmax_probs ({16: .25, 32: .5, 64: .25}) and a tiling phase per window uniformly from the geometry's phases.
Only the split passed in (train for training) is ever opened.
"""
from __future__ import annotations

import os
import zlib
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from ariadne.dataloader.region_patches import to_device
from ariadne.joint.format import JointDataset, decode_fields
from ariadne.joint.pou_cache import PouCache, fill_pou_on_device
from ariadne.joint.transforms import FieldCodec
from ariadne.joint.windows import (CROP3D, ENC_HOPS, GRID_BLOCK, KNN, OVERLAP, RIM3D, Grid2DBuilder, PointItem,
                                     collate_windows, grid3d_builder, point_window)

TYPES = ("grid2d", "grid3d", "mesh2d", "surface3d", "volume3d")
POINT_TYPES = ("mesh2d", "surface3d", "volume3d")
DEFAULT_NMAX_PROBS = {16: 0.25, 32: 0.5, 64: 0.25}
DEFAULT_WORKERS = {"grid2d": 2, "grid3d": 2, "mesh2d": 3, "surface3d": 4, "volume3d": 3}


@dataclass
class StreamConfig:
    min_scored: int = 24000
    max_encoded: int = 160000
    win_points: int = 48000
    win_points_volume: int = 64000
    nmax_probs: dict = field(default_factory=lambda: dict(DEFAULT_NMAX_PROBS))
    pool_items: int = 3
    refresh_every: int = 256          # max windows per pool item (big items)
    refresh_min: int = 8              # min windows per pool item (items that fit in one window)
    refresh_k: float = 4.0            # windows per pool item per window-sized share of the item
    overlap: float = OVERLAP
    knn: int = KNN
    enc_hops: int = ENC_HOPS
    crop3d: int = CROP3D
    rim3d: int = RIM3D
    u_on_device: bool = True
    # opt-in (7 Nov 2026, renders/queryable_field; train_joint --grid-offset): probability that a TRAINING grid window
    # gets a random leaf-frame offset s ~ U[-0.5, 0.5)^d cells (windows.shift_geometry), drawn from a separate RNG so the
    # data order stays the control's; 0 = off (aligned leaves, Ariadne). Validation windows are always aligned.
    grid_offset: float = 0.0
    # opt-in (7 Nov 2026, renders/queryable_field; train_joint --grid-superres): probability that a TRAINING grid window
    # is a super-resolution window (windows.superres_window: encode the stride-2 subsample, score the fine points), from
    # the same separate RNG; the main RNG makes the control's draws (component, 3D crop origin). 0 = off.
    grid_superres: float = 0.0
    superres_queries: int = 32768


# ──────────────────────────────────────────────────────────────────────────────
# One dataset split
# ──────────────────────────────────────────────────────────────────────────────
class DatasetSource:
    """Component table + window building for ONE dataset split (train for the training streams)."""

    def __init__(self, name, root, split, typ, cfg: StreamConfig, codec: FieldCodec | None = None, strict=None,
                 build_geometry=True, exclude_members=None, window_closure=None):
        self.name, self.split, self.typ, self.cfg = name, split, typ, cfg
        self.exclude_members = sorted({int(m) for m in (exclude_members or [])})
        self.ds = JointDataset(name, root=root)
        man = self.ds.manifest
        if man.get("type") not in (None, typ):
            raise ValueError(f"{name}: manifest type {man.get('type')} != {typ}")
        if split not in man["splits"]:
            raise ValueError(f"{name}: no split {split!r} (has {list(man['splits'])})")
        self.kind, self.dim = self.ds.kind, int(self.ds.dim)
        # registry `window_closure` (opt-in, points only): blocker fraction of windows.close_blockers; None = off
        self.window_closure = None if window_closure is None else float(window_closure)
        if self.window_closure is not None and (self.kind != "points" or not 0.0 < self.window_closure <= 1.0):
            raise ValueError(f"{name}: window_closure {window_closure!r} needs a point dataset and 0 < frac <= 1")
        self.dim3 = 1.0 if self.dim == 3 else 0.0
        self.fields, self.static_fields = list(self.ds.fields), list(self.ds.static_fields or [])
        self.codec = codec if codec is not None else FieldCodec.from_dataset(self.ds)
        self._table()
        self.pou = PouCache(self.ds, overlap=cfg.overlap, strict=strict) if self.kind == "points" else None
        self.builder = None
        if build_geometry:
            self.build_geometry()

    def build_geometry(self):
        if self.kind != "grid" or self.builder is not None:
            return
        shape = self.ds.grid_shape
        if self.dim == 2:
            self.builder = Grid2DBuilder(shape, GRID_BLOCK[2], self.cfg.overlap, self.cfg.knn)
        else:
            self.builder = grid3d_builder(shape, GRID_BLOCK[3], self.cfg.crop3d, self.cfg.rim3d, self.cfg.overlap,
                                          self.cfg.knn, self.cfg.enc_hops, workers=4)

    # ── component table (from the shard indices only: valid / member / time / static arrays) ──────────────────
    def _table(self):
        shards = self.ds.manifest["splits"][self.split]["shards"]
        items, fields_, members, times = [], [], [], []
        st_shard, st_row, st_field, st_member = [], [], [], []
        n_valid, valid_rows, off = [], [], 0
        self.shard_paths = []
        for si, s in enumerate(shards):
            h = self.ds._file(s["path"])
            self.shard_paths.append(s["path"])
            v = np.asarray(h["valid"], bool).reshape(int(s["n_items"]), -1)
            r, f = np.nonzero(v)
            items.append(r + off); fields_.append(f)
            n_valid.append(v.sum(1))
            valid_rows.append(v)
            members.append(np.asarray(h["member"], np.int64)); times.append(np.asarray(h["time"], np.int64))
            if self.static_fields and "static_valid" in h:
                sv = np.asarray(h["static_valid"], bool).reshape(-1, len(self.static_fields))
                rr, ff = np.nonzero(sv)
                st_shard.append(np.full(len(rr), si)); st_row.append(rr); st_field.append(ff)
                st_member.append(np.asarray(h["static_member"], np.int64)[rr])
            off += int(s["n_items"])
        cat = lambda a, dt=np.int64: np.concatenate(a).astype(dt) if a else np.zeros(0, dt)   # noqa: E731
        self.comp_item, self.comp_field = cat(items), cat(fields_)
        self.item_member, self.item_time = cat(members), cat(times)
        self.item_nvalid = cat(n_valid)
        self.mean_points = None
        if self.kind == "points":
            npts = []
            for s in shards:
                vp = np.asarray(self.ds._file(s["path"])["val_ptr"], np.int64)
                npts.append(np.diff(vp))
            self.mean_points = float(np.concatenate(npts).mean()) if npts else None
        self.item_valid = (np.concatenate(valid_rows) if valid_rows else np.zeros((0, len(self.fields)), bool))
        self.st_shard, self.st_row, self.st_field, self.st_member = cat(st_shard), cat(st_row), cat(st_field), cat(st_member)
        # train_exclude (registry): items / static rows of these source members are never drawn (shards untouched):
        # their components leave the table and their pool weight is 0 (item indices stay the shard indices)
        self.excluded_items = np.zeros(0, np.int64)
        self.excluded_components = 0
        if self.exclude_members:
            ex = np.isin(self.item_member, np.asarray(self.exclude_members, np.int64))
            self.excluded_items = np.flatnonzero(ex).astype(np.int64)
            keep = ~ex[self.comp_item]
            self.excluded_components = int((~keep).sum())
            self.comp_item, self.comp_field = self.comp_item[keep], self.comp_field[keep]
            self.item_nvalid = np.where(ex, 0, self.item_nvalid)
            if len(self.st_row):
                ks = ~np.isin(self.st_member, np.asarray(self.exclude_members, np.int64))
                self.excluded_components += int((~ks).sum())
                self.st_shard, self.st_row = self.st_shard[ks], self.st_row[ks]
                self.st_field, self.st_member = self.st_field[ks], self.st_member[ks]
        self.n_dyn, self.n_static = len(self.comp_item), len(self.st_row)
        self.n_comp = self.n_dyn + self.n_static
        self.n_items = off
        if self.n_comp == 0:
            raise ValueError(f"{self.name} {self.split}: no valid component")
        w = self.item_nvalid.astype(np.float64)
        self.item_p = w / w.sum()
        self.item_cdf = np.cumsum(w)

    # ── draws (no data read) ──────────────────────────────────────────────────
    def draw_component(self, rng):
        """Uniform over all valid components -> ('dyn', item, field index) | ('static', table row, static field index)."""
        k = int(rng.integers(self.n_comp))
        if k < self.n_dyn:
            return ("dyn", int(self.comp_item[k]), int(self.comp_field[k]))
        k -= self.n_dyn
        return ("static", k, int(self.st_field[k]))

    def draw_pool_item(self, rng):
        """An item with probability proportional to its number of valid fields (O(log n): cumulative weights)."""
        return int(min(np.searchsorted(self.item_cdf, rng.random() * self.item_cdf[-1], side="right"), self.n_items - 1))

    def draw_field(self, rng, valid):
        f = np.flatnonzero(valid)
        return int(f[int(rng.integers(len(f)))])

    # ── grid reads ────────────────────────────────────────────────────────────
    def grid_field(self, comp):
        """-> (values in y space (*grid) float32, meta) for a grid component."""
        kind, a, fi = comp
        if kind == "dyn":
            h, j = self.ds.locate(self.split, a)
            raw = h["data"][j, fi]
            off = h["data_offset"][j, fi] if "data_offset" in h else None
            sc = h["data_scale"][j, fi] if "data_scale" in h else None
            x = decode_fields(raw[None], None if off is None else [off], None if sc is None else [sc])[0]
            fname = self.fields[fi]
            meta = dict(item=a, member=int(self.item_member[a]), time=int(self.item_time[a]), field=fname, fi=fi,
                        static=False)
        else:
            si, r = int(self.st_shard[a]), int(self.st_row[a])
            h = self.ds._file(self.shard_paths[si])
            raw = h["static"][r, fi]
            off = h["static_offset"][r, fi] if "static_offset" in h else None
            sc = h["static_scale"][r, fi] if "static_scale" in h else None
            x = decode_fields(raw[None], None if off is None else [off], None if sc is None else [sc])[0]
            fname = self.static_fields[fi]
            meta = dict(item=-1, member=int(self.st_member[a]), time=-1, field=fname, fi=fi, static=True)
        if hasattr(self.codec, "for_component"):     # opt-in per-item constants (joint/item_norm.py): they ride in
            if meta["static"]:                                          # the meta, for the window's inverse
                raise ValueError(f"{self.name}: per-item value transforms do not support static fields")
            cd = self.codec.for_component(fname, x, meta["member"])
            meta["norm"] = cd.params(fname)
            return cd.forward(fname, x), meta
        return self.codec.forward(fname, x), meta

    def superres_window(self, rng, orng):
        """Opt-in super-resolution window (windows.superres_window): the component and, for 3D crops, the crop origin
        are drawn from rng exactly as grid_window draws them (the origin is unused), parity and query subset from orng."""
        from ariadne.joint.windows import superres_window
        comp = self.draw_component(rng)
        y, meta = self.grid_field(comp)
        meta.update(ds=self.name, n_max=None, phase=0)
        b = self.builder
        if self.dim == 3 and not b.whole:
            rng.integers(0, b.nL - b.crop.crop + 1, size=3)          # the control's origin draw (unused)
        dx = b.dx if self.dim == 2 else 1.0 / b.G                   # the training spacing of this grid
        n = int(np.prod(y.shape))
        nq = int(getattr(self.cfg, "superres_queries", 32768))
        q = np.arange(n) if n <= nq else np.sort(orng.choice(n, size=nq, replace=False))
        return superres_window(y, b.p, dx, orng.integers(0, 2, size=self.dim), q, self.dim3, meta,
                               self.cfg.overlap, self.cfg.knn)

    def grid_window(self, rng, comp=None, origin=None, shift=None):
        """shift (dim,): opt-in leaf-frame offset in cells (windows.shift_geometry; None = aligned)."""
        comp = comp if comp is not None else self.draw_component(rng)
        y, meta = self.grid_field(comp)
        meta.update(ds=self.name, n_max=None, phase=0)
        sk = {} if shift is None else dict(shift=shift)
        if self.dim == 2:
            return self.builder.window(y, meta, **sk)
        return self.builder.window(y, meta, rng=rng, origin=origin, **sk)

    # ── point items ───────────────────────────────────────────────────────────
    def load_item(self, i):
        return PointItem(self.ds, self.split, i, self.codec, self.pou)

    def target_points(self):
        return self.cfg.win_points_volume if self.typ == "volume3d" else self.cfg.win_points

    @property
    def refresh_limit(self):
        """Windows per pool item before it is replaced (per-dataset constant, see the module docstring)."""
        if self.kind != "points":
            return None
        r = int(np.ceil(self.cfg.refresh_k * self.mean_points / self.target_points()))
        return int(min(max(r, self.cfg.refresh_min), self.cfg.refresh_every))

    def point_window_of(self, item, rng, n_max, phase=None, fi=None, seed_leaf=None, whole=False):
        fi = self.draw_field(rng, item.valid) if fi is None else int(fi)
        ph = int(rng.integers(item.n_phases)) if phase is None else int(phase)
        return point_window(item, fi, n_max, ph, self.target_points(), rng=rng, enc_hops=self.cfg.enc_hops,
                            overlap=self.cfg.overlap, knn=self.cfg.knn, u_on_device=self.cfg.u_on_device,
                            seed_leaf=seed_leaf, whole=whole,
                            meta=dict(ds=self.name, field=self.fields[fi], static=False),
                            close_frac=self.window_closure)


# ──────────────────────────────────────────────────────────────────────────────
# One stream per data type
# ──────────────────────────────────────────────────────────────────────────────
class TypeStream(IterableDataset):
    def __init__(self, typ, sources, cfg: StreamConfig, seed=0, resume_count=0, weights=None):
        super().__init__()
        if typ not in TYPES:
            raise ValueError(typ)
        self.typ, self.sources, self.cfg = typ, list(sources), cfg
        self.seed, self.resume_count = int(seed), int(resume_count)
        P = len(self.sources)
        self.weights = np.full(P, 1.0 / P) if weights is None else np.asarray(weights, np.float64) / np.sum(weights)
        self.points = typ in POINT_TYPES
        self._pools = None

    def rng_for_worker(self):
        wi = get_worker_info()
        wid = wi.id if wi is not None else 0
        return np.random.default_rng([self.seed, TYPES.index(self.typ), wid, self.resume_count, 1234])

    def draw_nmax(self, rng):
        ks = sorted(self.cfg.nmax_probs)
        p = np.array([self.cfg.nmax_probs[k] for k in ks], np.float64)
        return int(ks[int(rng.choice(len(ks), p=p / p.sum()))])

    def _pool(self, k, rng):
        src = self.sources[k]
        pool = self._pools.setdefault(k, [])
        while len(pool) < self.cfg.pool_items:
            pool.append([src.load_item(src.draw_pool_item(rng)), 0])
        return pool

    def window(self, k, rng, n_max=None):
        src = self.sources[k]
        if not self.points:
            p = float(getattr(self.cfg, "grid_offset", 0.0) or 0.0)
            psr = float(getattr(self.cfg, "grid_superres", 0.0) or 0.0)
            if p > 0.0 or psr > 0.0:       # opt-in offsets / super-resolution: own RNG, the main draws stay the control's
                if getattr(self, "_orng", None) is None:
                    wi = get_worker_info()
                    self._orng = np.random.default_rng([self.seed, TYPES.index(self.typ), wi.id if wi is not None
                                                        else 0, self.resume_count, 4321])
                if psr > 0.0 and self._orng.random() < psr:
                    return src.superres_window(rng, self._orng)
                if p > 0.0 and self._orng.random() < p:
                    return src.grid_window(rng, shift=self._orng.uniform(-0.5, 0.5, size=src.dim))
            return src.grid_window(rng)
        pool = self._pool(k, rng)
        j = int(rng.integers(len(pool)))
        e = pool[j]
        w = src.point_window_of(e[0], rng, n_max)
        e[1] += 1
        if e[1] >= src.refresh_limit:
            pool.pop(j)
        return w

    def micro_batch(self, rng, n_max=None, min_scored=None, max_encoded=None, dataset=None):
        if self._pools is None:
            self._pools = {}
        if self.points and n_max is None:
            n_max = self.draw_nmax(rng)
        min_scored = self.cfg.min_scored if min_scored is None else min_scored
        max_encoded = self.cfg.max_encoded if max_encoded is None else max_encoded
        ws, sc, enc, capped = [], 0, 0, False
        while True:
            k = int(rng.choice(len(self.sources), p=self.weights)) if dataset is None else int(dataset)
            w = self.window(k, rng, n_max)
            m = w["_meta"]
            if ws and enc + m["n_enc_points"] > max_encoded:
                capped = True                     # memory guard hit (logged; rare: 2 windows always reach min_scored)
                break
            m["dsi"] = k
            ws.append(w)
            sc += m["n_scored"]
            enc += m["n_enc_points"]
            if sc >= min_scored:
                break
        b = collate_windows(ws)
        b["typ"] = self.typ
        b["n_max"] = n_max
        b["capped"] = capped
        return b

    def __iter__(self):
        torch.set_num_threads(1)
        rng = self.rng_for_worker()
        self._pools = {}
        while True:
            yield self.micro_batch(rng)


class WindowNorm:
    """Per-type loss denominator of a micro-batch: the running mean number of windows per micro-batch of that type over
    the PREVIOUS micro-batches (the first micro-batch uses its own count). The trainer divides the micro-batch's summed
    window losses by it; being independent of the current batch's composition it makes every drawn window's expected
    loss weight equal (Wald's identity), unlike the batch-local window mean. state() / the constructor checkpoint it."""

    def __init__(self, state=None):
        self.s = {t: [float(v[0]), int(v[1])] for t, v in (state or {}).items()}

    def denom(self, typ, n_win):
        s, c = self.s.get(typ, (0.0, 0))
        return s / c if c > 0 else float(n_win)

    def update(self, typ, n_win):
        v = self.s.setdefault(typ, [0.0, 0])
        v[0] += float(n_win)
        v[1] += 1

    def mean(self, typ):
        s, c = self.s.get(typ, (0.0, 0))
        return s / c if c > 0 else None

    def state(self):
        return {t: list(v) for t, v in self.s.items()}


def _worker_init(_):
    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)


class TypeLoader:
    """DataLoader over a TypeStream; sample() -> device batch (PoU u / own filled on the device), with the time spent
    blocked accumulated in self.wait."""

    def __init__(self, stream, num_workers, device, prefetch_factor=4):
        self.stream, self.device = stream, torch.device(device)
        self.num_workers = int(num_workers)
        self._it = iter(DataLoader(stream, batch_size=None, num_workers=self.num_workers,
                                   pin_memory=self.device.type == "cuda", persistent_workers=self.num_workers > 0,
                                   prefetch_factor=prefetch_factor if self.num_workers > 0 else None,
                                   worker_init_fn=_worker_init if self.num_workers > 0 else None))
        self.wait = 0.0
        self.n = 0

    def sample(self):
        import time
        t0 = time.perf_counter()
        b = next(self._it)
        self.wait += time.perf_counter() - t0
        self.n += 1
        return prepare(b, self.device)


def prepare(b, device):
    """CPU batch -> device batch (non-tensor entries kept), PoU u / own computed on the device for point windows."""
    b = to_device(b, device)
    if "q_x" in b:
        fill_pou_on_device(b)
    return b


# ──────────────────────────────────────────────────────────────────────────────
# Building the sources
# ──────────────────────────────────────────────────────────────────────────────
def registry_train_exclude(registry, names):
    """{dataset: [source member ids]} of the registry's `train_exclude` entries for the datasets `names`."""
    out = {}
    for n in names:
        te = registry[n].get("train_exclude") or {}
        if te.get("members"):
            out[n] = sorted({int(m) for m in te["members"]})
    return out


def build_sources(names, registry, root, split, cfg: StreamConfig, codecs=None, strict=None, log=print,
                  build_geometry=True, exclude=None, spec=None):
    """{type: [DatasetSource]} for the registry datasets `names` (split opened: `split` only).
    exclude: {dataset: [member ids]} never drawn (applied to the TRAIN split only; see registry_train_exclude).
    spec: TransformSpec for datasets without a codec in `codecs` (None = the legacy rule)."""
    out = {t: [] for t in TYPES}
    for n in names:
        e = registry[n]
        if split == "train" and e["role"] != "train":
            raise ValueError(f"{n} is role {e['role']}: never in the training mixture")
        codec = (codecs or {}).get(n)
        if codec is None and spec is not None:
            codec = FieldCodec.from_dataset(JointDataset(n, root=root), spec=spec)
        excl = (exclude or {}).get(n) if split == "train" else None
        src = DatasetSource(n, root, split, e["type"], cfg, codec=codec, strict=strict,
                            build_geometry=build_geometry, exclude_members=excl,
                            window_closure=e.get("window_closure"))
        out[e["type"]].append(src)
        if log:
            log(f"[mixture] {split} {e['type']:9s} {n:18s} items {src.n_items:6d} components {src.n_comp:7d} "
                f"({src.n_dyn} dynamic + {src.n_static} static)"
                + (f"; pool refresh every {src.refresh_limit} windows ({src.mean_points:,.0f} points/item)"
                   if src.kind == "points" else "")
                + (f"; window closure: blockers of >= {src.window_closure:g} of the graph-exact leaves"
                   if src.window_closure is not None else "")
                + (f"; transformed: " + ", ".join(f"{f} [{src.codec.describe(f)}]" for f in src.codec.transformed())
                   if src.codec.transformed() else "")
                + (f"; train_exclude: {len(src.excluded_items)} items of {len(src.exclude_members)} listed members "
                   f"removed ({src.excluded_components} components)" if src.exclude_members else ""))
    return out


def exclude_table(sources_by_type):
    """Per dataset with a train_exclude: listed members, removed items / members / components (checkpoint config)."""
    out = {}
    for srcs in sources_by_type.values():
        for s in srcs:
            if s.exclude_members:
                out[s.name] = dict(members=list(s.exclude_members), split=s.split,
                                   items_removed=[int(i) for i in s.excluded_items],
                                   members_removed=sorted({int(s.item_member[i]) for i in s.excluded_items}),
                                   components_removed=int(s.excluded_components),
                                   components_left=int(s.n_comp), items_total=int(s.n_items))
    return out


def sample_weights(srcs, registry=None):
    """Within-type sampling weights of the sources: the registry's opt-in `sample_weight` (default 1.0 = equal
    weights, as before), normalised to sum to 1. E.g. two entries of one dataset family at 0.5 each count as one."""
    w = np.array([float((registry[s.name].get("sample_weight", 1.0) if registry is not None else 1.0)) for s in srcs],
                 np.float64)
    if not len(w) or (w <= 0).any():
        raise ValueError(f"sample_weight must be > 0: {dict(zip([s.name for s in srcs], w))}")
    return w / w.sum()


def mixture_table(sources_by_type, registry=None):
    """Target sampling probabilities per (type, dataset) per micro-batch draw (for the checkpoint config)."""
    tab = {}
    for t, srcs in sources_by_type.items():
        if srcs:
            tab[t] = {s.name: float(w) for s, w in zip(srcs, sample_weights(srcs, registry))}
    return tab


def refresh_table(sources_by_type):
    """Pool refresh (windows per loaded item) per point dataset (for the checkpoint config)."""
    return {s.name: dict(refresh_windows=s.refresh_limit, mean_points=s.mean_points)
            for srcs in sources_by_type.values() for s in srcs if s.kind == "points"}


def val_windows(src: DatasetSource, n, seed, n_max=32):
    """n fixed validation windows of one dataset (val split): grids n components (3D crops at seeded origins), points
    n windows at n_max / phase 0 from distinct items drawn with prob. proportional to their valid fields."""
    rng = np.random.default_rng([int(seed), zlib.crc32(src.name.encode())])
    ws = []
    if src.kind == "grid":
        for _ in range(n):
            w = src.grid_window(rng)
            ws.append(w)
    else:
        seen = []
        for _ in range(n):
            i = src.draw_pool_item(rng)
            tries = 0
            while i in seen and tries < 20 and len(seen) < src.n_items:
                i = src.draw_pool_item(rng)
                tries += 1
            seen.append(i)
            it = src.load_item(i)
            w = src.point_window_of(it, rng, n_max, phase=0)
            ws.append(w)
            it.drop_leaves()
    for w in ws:
        w["_meta"]["dsi"] = 0
    return ws
