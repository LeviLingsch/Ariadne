"""Training windows for fine-tuning Ariadne on GEOMETRY fields (the two routes of scripts/joint/geometry_codec.py).

Per surface item (train / val split of a converted joint dataset): the tangent-plane Surface model of geometry_codec.py,
then per route configuration the item-level carriers and coded fields, built with geometry_codec.py's own helpers so
the fine-tune sees exactly what the codec codes:
  A<n>  carriers = the 3x3x3 lattice in each of the dataset's own n_max=n leaves (cache phase 0); coded field
        sigma = s / ell^2 (s = squared distance / 2, ell = the PoU-weighted leaf length scale), normalised by its item
        mean / std as Coder.code does.
  B<b>  carriers = the points quantised to b bits per coordinate (unique cell centres) in Ariadne's n_max=32 leaves of
        them (the registry base_div; GeoStream b_nmax adds other leaf sizes); 3 coded fields = the closest-point
        offsets v (B) or the literal mean residual of the true points per cell (B-lit), each normalised by its item
        mean / std.
A window = the leaves nearest a random seed leaf, or the whole item when it has at most `max_leaves` leaves; scored
leaves = window leaves at least 3 kNN-graph hops from the window edge (2 encoder-context hops + the PoU candidates).
Queries (decoded points that carry a loss):
  A  carriers of scored leaves (sigma) and "geometry sites": lattice sites near the surface (route_a's keep rule
     sqrt(2 s) < keep_tau h on the exact s) and true points jittered by up to one spacing (where the second projection
     step evaluates), each with route_a's 7-point central-difference stencil (step fd h_own). Every stencil point has
     its sigma target, so the field loss covers them too.
  B  the coarse sites of scored leaves, all three fields (three windows sharing one geometry); route Bn (GeoStream
     p_normal): one window with the offset t along the decoder-side site normal n_c (geometry_codec.site_normals).
Geometric targets per site: X* = Y + v(Y) (the exact-field decode), its nearest true point p* and that point's normal
n* (the plane of the accuracy metric). The trainer forms the decoded X from the predictions (A: Y - grad s by the same
central differences, with s = sigma ell^2 and ell at the stencil points; B: C + V) and penalises |n* . (X - p*)| and
|X - X*|, in units of the route's own length (A: the own leaf's half-size h; B: half a cell). Precomputed per site:
  c0 = n* . (Y - p*) / len,  dY = (Y - X*) / len,  and the coefficients of the decoded displacement D = (X - Y) / len:
  A  D_k = -(sig(+k) kp_k - sig(-k) km_k), kp_k = ell(+k)^2 / (2 fd h len) (the same with -k), sig = mu + sd y,
  B  D_k = b_k + a_k y_k, a_k = sd_k / len, b_k = mu_k / len (Bn: D = (mu + sd y) n_c / len, the same form with
     a = sd n_c / len, b = mu n_c / len and the one prediction repeated).
Micro-batch dict = ariadne/joint/windows.collate_windows + g_kind ('A' / 'B') + g_* tensors (indices into the
micro-batch's flat query list).
"""
from __future__ import annotations

import importlib.util
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

from ariadne.dataloader.pointcloud_patches import canonical                         # noqa: E402
from ariadne.dataloader.region_patches import pou_pairs                             # noqa: E402
from ariadne.joint.format import JointDataset                                       # noqa: E402
from ariadne.joint.mixture import prepare                                           # noqa: E402
from ariadne.joint.patch_cache import build_patch_cache                             # noqa: E402
from ariadne.joint.registry import load_registry                                    # noqa: E402
from ariadne.joint.windows import KNN, OVERLAP, collate_windows, finish, window_edges   # noqa: E402
from ariadne.model.patch_context_decoder import pou_weight                         # noqa: E402


def load_module(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


GC = load_module("geometry_codec", HERE / "geometry_codec.py")
STENCIL = np.concatenate([np.zeros((1, 3)), np.eye(3), -np.eye(3)])        # route_a's 7 points: 0, +x, +y, +z, -x, -y, -z


def base_div_of(name, reg=None):
    reg = reg or load_registry()
    return (reg[name].get("patch") or {}).get("base_div", 8)


def ell_from_pairs(p_pt, p_leaf, p_u, p_own, half, n):
    """geometry_codec.length_scale on precomputed PoU pairs (half = the pairs' leaf half-sizes array)."""
    w = pou_weight(torch.from_numpy(np.asarray(p_u)), OVERLAP, torch.from_numpy(np.asarray(p_own))).double().numpy()
    num = np.bincount(p_pt, w * np.log(half[p_leaf]), minlength=n)
    den = np.bincount(p_pt, w, minlength=n)
    return np.exp(num / np.maximum(den, 1e-300))


# ── item-level route data ────────────────────────────────────────────────────────────────────────────────────────────
class GeoItem:
    """One surface item: true points, Surface model, and lazily per route configuration the carriers / fields."""

    def __init__(self, ds, split, i, base_div):
        g = ds.geometry(split, i)
        self.ds, self.split, self.i, self.base_div = ds, split, int(i), base_div
        self.P = np.asarray(g.points, np.float64)
        self.ext, self.lo = float(g.extent), self.P.min(0)
        self.surf = GC.Surface(self.P)
        self.sbar = self.surf.sbar
        self._a, self._b = {}, {}

    def route_a(self, n_max, k=3):
        if n_max in self._a:
            return self._a[n_max]
        lc = self.ds.cache(self.split, self.i, n_max, 0)
        center, half = np.asarray(lc.center, np.float64), np.asarray(lc.half, np.float64)
        depth, L = np.asarray(lc.depth), len(lc.center)
        U = GC.lattice_offsets(k)
        K = len(U)
        car = (center[:, None, :] + half[:, None, None] * U[None]).reshape(-1, 3)
        own = np.repeat(np.arange(L), K)
        s = self.surf.fields(car)[0]
        sig = s / GC.length_scale(car, own, center, half, depth) ** 2
        leaf_of = np.empty(len(self.P), np.int64)                              # leaf of every true point
        leaf_of[np.asarray(lc.perm, np.int64)] = np.repeat(np.arange(L), np.asarray(lc.count, np.int64))
        r = dict(center=center, half=half, depth=depth, src=np.asarray(lc.edge_src, np.int64), dst=lc.dst(), U=U, K=K,
                 car=car, s=s, sig=sig, mu=float(sig.mean()), sd=float(sig.std() + 1e-30), leaf_of=leaf_of, L=L)
        self._a[n_max] = r
        return r

    def route_b(self, bits, n_max=32):
        if (bits, n_max) in self._b:
            return self._b[(bits, n_max)]
        cell = self.ext / (1 << bits)
        q = np.clip(np.floor((self.P - self.lo) / cell).astype(np.int64), 0, (1 << bits) - 1)
        uq, inv = np.unique(q, axis=0, return_inverse=True)
        inv = inv.ravel()
        C = self.lo + (uq + 0.5) * cell
        Vl = np.zeros_like(C)                                                   # literal: mean residual per cell
        np.add.at(Vl, inv, self.P - C[inv])
        Vl /= np.bincount(inv, minlength=len(C))[:, None]
        Vc = self.surf.fields(C)[1]                                             # closest-point offsets
        lc = build_patch_cache(C, n_max_list=(n_max,), base_div=self.base_div, max_depth=12, knn=KNN,
                               key="coarse")[(n_max, 0)]
        cells = lc.to_cells()
        r = dict(C=C, cell=cell, lc=lc, cells=cells, center=np.asarray(lc.center, np.float64),
                 half=np.asarray(lc.half, np.float64), depth=np.asarray(lc.depth), src=np.asarray(lc.edge_src, np.int64),
                 dst=lc.dst(), count=np.asarray(lc.count, np.int64), L=len(lc.count), n_max=n_max)
        for tag, V in (("cp", Vc), ("lit", Vl)):
            Xs = C + V
            _, j = self.surf.tree.query(Xs, workers=1)
            r[tag] = dict(V=V, mu=V.mean(0), sd=V.std(0) + 1e-30, Xs=Xs, p=self.P[j], n=self.surf.N[j])
        self._b[(bits, n_max)] = r
        return r

    def route_bn(self, bits, n_max=32):
        """route_b + the decoder-side site normals and the one-field targets t = n_c . V of geometry_codec.route_bn."""
        r = self.route_b(bits, n_max)
        if "Nc" not in r:
            Nc = GC.site_normals(r["C"])
            r["Nc"] = Nc
            for tag in ("cp", "lit"):
                t = (Nc * r[tag]["V"]).sum(1)
                Xs = r["C"] + t[:, None] * Nc
                _, j = self.surf.tree.query(Xs, workers=1)
                r["n" + tag] = dict(t=t, mu=float(t.mean()), sd=float(t.std() + 1e-30), Xs=Xs, p=self.P[j],
                                    n=self.surf.N[j])
        return r


# ── windows ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def pick_window(center, src, dst, max_leaves, rng, hops=3, tries=8):
    """-> (win sorted leaf ids, in_win (L,) bool, scored (len(win),) bool). Whole item if L <= max_leaves."""
    L = len(center)
    if L <= max_leaves:
        return np.arange(L), np.ones(L, bool), np.ones(L, bool)
    for _ in range(tries):
        j0 = int(rng.integers(L))
        d2 = ((center - center[j0]) ** 2).sum(1)
        win = np.sort(np.argpartition(d2, max_leaves - 1)[:max_leaves])
        in_win = np.zeros(L, bool)
        in_win[win] = True
        bad = ~in_win
        for _ in range(int(hops)):
            bad = bad | (np.bincount(dst, weights=bad[src].astype(np.float64), minlength=L) > 0)
        sc = ~bad[win]
        if sc.sum() >= max(8, len(win) // 10):
            return win, in_win, sc
    raise RuntimeError("no window with enough scored leaves")


def _sub(rng, idx, n):
    idx = np.asarray(idx)
    return idx if len(idx) <= n else np.sort(rng.choice(idx, int(n), replace=False))


def _geo_window(leaf_pos, leaf_mask, idx, half_w, logn, edges, Q, own_q, cw, dw):
    """Leaf part + PoU pairs of the queries Q (window-local own leaves) -> geo dict for windows.finish."""
    e_src, e_dst, e_rel, e_logr = edges
    p_pt, p_leaf, p_u, p_own = pou_pairs(Q, cw, half_w, dw, OVERLAP, own=own_q, workers=1)
    geo = dict(leaf_pos=leaf_pos, leaf_mask=leaf_mask, leaf_logh=np.log(half_w).astype(np.float32),
               leaf_logn=logn.astype(np.float32), e_src=e_src, e_dst=e_dst, e_rel=e_rel, e_logr=e_logr,
               p_pt=p_pt, p_leaf=p_leaf, p_u=p_u, p_own=p_own, q_leaf=np.asarray(own_q, np.int64),
               q_slot=np.zeros(len(Q), np.int64), q_gidx=np.zeros(len(Q), np.int64), n_q=len(Q))
    return geo


def a_window(item, n_max, rng, max_leaves=3000, n_car=12000, n_lat=3000, n_jit=3000, fd=0.25, keep_tau=0.75,
             jitter=1.0, meta=None):
    """Route-A window -> (window dict, geometry-site dict)."""
    a = item.route_a(n_max)
    K, U = a["K"], a["U"]
    win, in_win, sc = pick_window(a["center"], a["src"], a["dst"], max_leaves, rng)
    Lw = len(win)
    edges = window_edges(dict(src=a["src"], dst=a["dst"], center=a["center"], half=a["half"]), win, in_win)
    cw, hw, dw = a["center"][win], a["half"][win], a["depth"][win]
    gcar = (win[:, None] * K + np.arange(K)[None]).ravel()                    # global carrier ids, window order
    vals = ((a["sig"][gcar] - a["mu"]) / a["sd"]).astype(np.float32)
    leaf_pos = np.ascontiguousarray(np.broadcast_to(U.astype(np.float32), (Lw, K, 3)))
    leaf_mask = np.ones((Lw, K), bool)
    idx = np.arange(Lw * K, dtype=np.int64).reshape(Lw, K)
    S = np.flatnonzero(sc)
    # carriers of scored leaves
    cq = _sub(rng, (S[:, None] * K + np.arange(K)[None]).ravel(), n_car)
    Yc, own_c, tc = a["car"][gcar[cq]], cq // K, vals[cq]
    # geometry sites: lattice sites near the surface + jittered true points (scored leaves only)
    s_c = a["s"][gcar]
    near = np.flatnonzero(np.sqrt(2.0 * np.maximum(s_c, 0.0)) < keep_tau * hw[np.arange(Lw * K) // K])
    near = near[sc[near // K]]
    ls = _sub(rng, near, n_lat)
    gmap = np.full(a["L"], -1, np.int64)
    gmap[win] = np.arange(Lw)
    pts = np.flatnonzero(sc[np.maximum(gmap[a["leaf_of"]], 0)] & (gmap[a["leaf_of"]] >= 0))
    js = _sub(rng, pts, n_jit)
    rad = jitter * item.sbar * rng.random((len(js), 1))
    Yj = item.P[js] + rad * rng.standard_normal((len(js), 3)) / np.sqrt(3.0)
    Y = np.concatenate([a["car"][gcar[ls]], Yj])
    own_s = np.concatenate([ls // K, gmap[a["leaf_of"][js]]])
    G = len(Y)
    h = hw[own_s]
    Ys = (Y[:, None, :] + fd * h[:, None, None] * STENCIL[None]).reshape(-1, 3)
    Q = np.concatenate([Yc, Ys])
    own_q = np.concatenate([own_c, np.repeat(own_s, 7)])
    geo = _geo_window(leaf_pos, leaf_mask, idx, hw, np.full(Lw, np.log(K)), edges, Q, own_q, cw, dw)
    ell2 = ell_from_pairs(geo["p_pt"], geo["p_leaf"], geo["p_u"], geo["p_own"], hw, len(Q)) ** 2
    s_st = item.surf.fields(Ys)[0]
    t_st = (s_st / ell2[len(Yc):] - a["mu"]) / a["sd"]
    m = dict(meta or {})
    m.update(route="A", n_max=int(n_max), item=item.i, whole=bool(Lw == a["L"]), n_sites=int(G), n_lat=int(len(ls)),
             n_jit=int(len(js)))
    w = finish(geo, idx, vals, 1.0, m, extent=item.ext)
    w["q_val"] = np.concatenate([tc, t_st]).astype(np.float32)
    # geometric targets
    v = item.surf.fields(Y)[1]
    Xs = Y + v
    _, j = item.surf.tree.query(Xs, workers=1)
    p, n = item.P[j], item.surf.N[j]
    e2 = ell2[len(Yc):].reshape(G, 7)
    den = 2.0 * fd * h * h                                                    # 2 fd h (central difference) x h (length)
    g = dict(gi=(len(Yc) + np.arange(G * 7)).reshape(G, 7), kp=e2[:, 1:4] / den[:, None], km=e2[:, 4:7] / den[:, None],
             mu=np.full(G, a["mu"]), sd=np.full(G, a["sd"]), c0=((Y - p) * n).sum(1) / h, n=n, dY=(Y - Xs) / h[:, None],
             lat=np.r_[np.ones(len(ls), bool), np.zeros(len(js), bool)])
    return w, g


def b_window(item, bits, literal, rng, n_max=32, max_leaves=2500, n_q=16000, meta=None, normal=False):
    """Route-B window: three field windows sharing one geometry -> ([3 window dicts], geometry-site dict); normal=True:
    route Bn, ONE window with the offset t along the decoder-side site normal (geometry_codec.route_bn).
    max_leaves is for n_max = 32 leaves; it scales as 32 / n_max (about the same number of sites)."""
    b = item.route_bn(bits, n_max) if normal else item.route_b(bits, n_max)
    max_leaves = max(64, int(max_leaves * 32 // n_max))
    t = b["lit" if literal else "cp"]
    win, in_win, sc = pick_window(b["center"], b["src"], b["dst"], max_leaves, rng)
    edges = window_edges(dict(src=b["src"], dst=b["dst"], center=b["center"], half=b["half"]), win, in_win)
    cw, hw, dw = b["center"][win], b["half"][win], b["depth"][win]
    pos, mask, idx = canonical(b["C"], b["cells"], b["n_max"], leaves=win)
    S = np.flatnonzero(sc)
    rows = np.repeat(S, mask[S].sum(1))
    sites = idx[S][mask[S]]
    keep = _sub(rng, np.arange(len(sites)), n_q)
    sites, own = sites[keep], rows[keep]
    geo = _geo_window(pos, mask, idx, hw, np.log(np.maximum(b["count"][win], 1.0)), edges, b["C"][sites], own, cw, dw)
    ln = 0.5 * b["cell"]
    C = b["C"][sites]
    G = len(sites)
    if normal:
        t = b["nlit" if literal else "ncp"]
        v = ((t["t"] - t["mu"]) / t["sd"]).astype(np.float32)
        m = dict(meta or {})
        m.update(route="Bn", bits=int(bits), n_max=int(n_max), literal=bool(literal), item=item.i,
                 whole=bool(len(win) == b["L"]))
        w = finish(geo, idx, v, 1.0, m, extent=item.ext)
        w["q_val"] = v[sites]
        Nc = b["Nc"][sites]
        g = dict(gi=np.repeat(np.arange(G)[:, None], 3, 1), a=Nc * (t["sd"] / ln), b=Nc * (t["mu"] / ln),
                 c0=((C - t["p"][sites]) * t["n"][sites]).sum(1) / ln, n=t["n"][sites], dY=(C - t["Xs"][sites]) / ln)
        return [w], g
    ws = []
    for k in range(3):
        vk = ((t["V"][:, k] - t["mu"][k]) / t["sd"][k]).astype(np.float32)
        m = dict(meta or {})
        m.update(route="B", bits=int(bits), n_max=int(n_max), literal=bool(literal), item=item.i, comp=k,
                 whole=bool(len(win) == b["L"]))
        w = finish(geo, idx, vk, 1.0, m, extent=item.ext)
        w["q_val"] = vk[sites]
        ws.append(w)
    g = dict(gi=np.arange(G)[:, None] + G * np.arange(3)[None], a=np.broadcast_to(t["sd"] / ln, (G, 3)).copy(),
             b=np.broadcast_to(t["mu"] / ln, (G, 3)).copy(), c0=((C - t["p"][sites]) * t["n"][sites]).sum(1) / ln,
             n=t["n"][sites], dY=(C - t["Xs"][sites]) / ln)
    return ws, g


def micro_batch(ws, g, kind):
    """Windows + geometry-site dict -> CPU micro-batch (collate_windows + g_* tensors)."""
    b = collate_windows(ws)
    b["g_kind"] = kind
    for k, v in g.items():
        a = np.asarray(v)
        b["g_" + k] = torch.from_numpy(np.ascontiguousarray(a.astype(np.int64 if a.dtype.kind in "iu" else
                                                                       (bool if a.dtype == bool else np.float32))))
    return b


# ── streams ──────────────────────────────────────────────────────────────────────────────────────────────────────────
class GeoStream(IterableDataset):
    """Endless micro-batches of one route ('A' or 'B') over the weighted datasets' items of `split`.

    Each worker keeps one loaded item and one route configuration per visit (n_max for A; bits + literal for B), draws
    windows from it (whole-item windows: 2 per visit with fresh query subsets; large items: `per_visit` windows), then
    loads the next item. Item / configuration draws are seeded per worker."""

    def __init__(self, route, datasets, root, split="train", seed=0, a_nmax=(16, 32, 64), b_bits=(7, 8, 9),
                 p_literal=0.3, per_visit=8, a_kw=None, b_kw=None, b_nmax=(32,), p_normal=0.0):
        super().__init__()
        self.route, self.root, self.split, self.seed = route, root, split, int(seed)
        self.names = [n for n, _ in datasets]
        w = np.array([float(x) for _, x in datasets])
        self.p = w / w.sum()
        self.a_nmax, self.b_bits, self.p_literal = tuple(a_nmax), tuple(b_bits), float(p_literal)
        self.b_nmax = tuple(int(x) for x in b_nmax)
        self.p_normal = float(p_normal)                 # share of route-B visits that code route Bn (one field)
        self.per_visit = int(per_visit)
        self.a_kw, self.b_kw = dict(a_kw or {}), dict(b_kw or {})
        self._ds = None

    def _open(self):
        if self._ds is None:
            reg = load_registry()
            self._ds = {n: JointDataset(n, root=self.root) for n in self.names}
            self._bd = {n: base_div_of(n, reg) for n in self.names}

    def visit(self, rng):
        """Load one item, yield its windows (generator)."""
        self._open()
        k = int(rng.choice(len(self.names), p=self.p))
        name = self.names[k]
        ds = self._ds[name]
        i = int(rng.integers(ds.n_items(self.split)))
        t0 = time.perf_counter()
        it = GeoItem(ds, self.split, i, self._bd[name])
        meta = dict(ds=name, field="geometry")
        if self.route == "A":
            nm = int(rng.choice(self.a_nmax))
            whole = it.route_a(nm)["L"] <= self.a_kw.get("max_leaves", 3000)
            for _ in range(2 if whole else self.per_visit):
                w, g = a_window(it, nm, rng, meta=dict(meta, load_s=time.perf_counter() - t0), **self.a_kw)
                yield micro_batch([w], g, "A")
        else:
            bits = int(rng.choice(self.b_bits))
            nb = int(rng.choice(self.b_nmax))
            lit = bool(rng.random() < self.p_literal)
            nrm = bool(rng.random() < self.p_normal)
            whole = it.route_b(bits, nb)["L"] <= max(64, int(self.b_kw.get("max_leaves", 2500) * 32 // nb))
            for _ in range(2 if whole else self.per_visit):
                ws, g = b_window(it, bits, lit, rng, n_max=nb, meta=dict(meta, load_s=time.perf_counter() - t0),
                                 normal=nrm, **self.b_kw)
                yield micro_batch(ws, g, "B")

    def __iter__(self):
        wi = get_worker_info()
        wid = wi.id if wi else 0
        rng = np.random.default_rng([self.seed, 1 if self.route == "A" else 2, wid])
        while True:
            yield from self.visit(rng)


def _worker_init(_):
    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)


class GeoLoader:
    """DataLoader over a GeoStream; sample() -> device micro-batch, blocked time accumulated in self.wait."""

    def __init__(self, stream, num_workers, device, prefetch_factor=4):
        self.device = torch.device(device)
        n = int(num_workers)
        self._it = iter(DataLoader(stream, batch_size=None, num_workers=n, pin_memory=self.device.type == "cuda",
                                   persistent_workers=n > 0, prefetch_factor=prefetch_factor if n > 0 else None,
                                   worker_init_fn=_worker_init if n > 0 else None))
        self.wait = 0.0

    def sample(self):
        t0 = time.perf_counter()
        b = next(self._it)
        self.wait += time.perf_counter() - t0
        return prepare(b, self.device)
