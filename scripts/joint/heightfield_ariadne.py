#!/usr/bin/env python
"""Per-patch HEIGHT-FIELD geometry coded by Ariadne (16 Oct 2026).

The representation is scripts/joint/heightfield_geometry.py's, unchanged (its functions are imported):
  patch    an octree leaf of the item's own n_max cache; leaves whose source-mesh normals spread more than 70 deg are
           split by orientation (heightfield_geometry.split_patches), each sub-patch with a 16-bit (u, v) domain box;
  frame    the patch's mean source-mesh normal, 8-bit octahedral code (side information); t1, t2 from the decoded normal;
  coords   u, v, w = (p - c) . (t1, t2, n) / h, c and h the leaf centre and half-size;
  decode   every patch's height field evaluated on a (u, v) grid of spacing ~ 1 median point spacing ([-1.8, 1.8]^2, or
           the domain box of a split patch), mapped to 3-D and clipped to the leaf box.
Only the height-field model changes: instead of a bilinear fit, w(u, v) is coded by Ariadne in 2-D mode, ONE 23-bit
token per patch (codebook unchanged: 8,192 morph codes x 1,024 amplitude levels).

Ariadne input per patch (one leaf, dim3 = 0):
  positions  (u, v, 0) / S of the patch's true points, S = S_BOX = 1.85 leaf half-sizes: every (u, v) the decoder
             evaluates (|u|, |v| <= 1.8 on unsplit patches, <= sqrt(3) + 0.1 in a domain box) lies in [-S, S]^2, so the
             2-D leaf is the square of half-size S h around the leaf centre;
  values     w, normalised by the item's mean / std of w (two floats of side information, not counted: < 0.002 b/pt);
  leaf graph (--graph 3d) the kNN graph (k = 12, windows.KNN, region_patches.knn_edges) of the patch centres = their
             leaf centres (the sub-patches of a split leaf share it), edge features in units of the 2-D leaf half-size
             S h; leaf_logh = log(S h / extent), leaf_logn = log(point count). --graph none: no edges (the encoder
             context and the decoder mixer run node-wise, every patch coded and decoded alone).
Decoding: each query is evaluated in its OWN patch only (one partition-of-unity pair, the own leaf: overlap 0), since
the context decoder's PoU blend assumes one shared frame and the patches' frames differ. With --graph 3d the decoder
still reads the neighbours' tokens through its mixer.
Bits per point: identical to the height-field rows (and so to the naive token's rate at the same n_max): leaf tree +
per patch (8-bit normal + one 23-bit token) + per split leaf 1 + per sub-patch 16.

Metrics (heightfield_geometry.run_config's, in median point spacings, source-mesh normals): height error at every true
point; accuracy of the dense decoded samples (point-to-plane to the nearest true point, samples within 3 spacings);
spurious fraction (samples farther than 3 spacings); completeness (true points -> nearest sample).

  python scripts/joint/heightfield_ariadne.py --runs superwing_507,drivaernet_76,nasa_crm_22 --tag zs \
      --out $SCRATCH/ariadne/heightfield_ariadne/zs [--ckpt ...] [--graph 3d,none] [--check]
--check also runs the naive 23-bit token and the exact 3x3 floor through this file's (vectorised) patch builder and
sampler and compares them with heightfield_geometry.py's rows in <ref>/main_<run>/<run>.json (they must agree).
Output: <out>/<run>.json (rows + the reference rows at the same rate), <out>/summary.md.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

from ariadne.dataloader.region_patches import knn_edges                             # noqa: E402
from ariadne.joint.format import JointDataset, default_root                         # noqa: E402
from ariadne.joint.model import build_from_checkpoint                               # noqa: E402
from ariadne.joint.registry import load_registry                                    # noqa: E402
from ariadne.joint.windows import KNN                                               # noqa: E402
from ariadne.model.mixed_precision import precision_mode                            # noqa: E402


def load_module(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


HG = load_module("heightfield_geometry", HERE / "heightfield_geometry.py")
GC = HG.GC
S_BOX = 1.85                  # 2-D patch box half-size in leaf half-sizes
FULL_BOX = 1.8                # (u, v) range sampled on unsplit patches (heightfield_geometry.run_config)
MAX_ANGLE = 70.0
QBITS = 8


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ── the representation (heightfield_geometry.run_config, vectorised over the unsplit leaves) ─────────────────────────
def orient(P, N):
    """heightfield_geometry.main's global sign convention for the source normals."""
    return N * np.sign(np.sum(((P - P.mean(0)) * N).sum(1)))


def build_patches(P, N, lc, max_angle=MAX_ANGLE, qbits=QBITS):
    """-> dict: per patch leaf / split / c / h / n (decoded normal) / t1 / t2 / box (lo_u, hi_u, lo_v, hi_v) / ptr, per
    point (patch order) ids / u / v / w, counts. Same patches, frames and coordinates as run_config."""
    center, half = np.asarray(lc.center, np.float64), np.asarray(lc.half, np.float64)
    perm, count = np.asarray(lc.perm, np.int64), np.asarray(lc.count, np.int64)
    if (count < 1).any():
        raise ValueError("empty leaf in the cache")
    L = len(count)
    start = np.concatenate([[0], np.cumsum(count)[:-1]])
    max_cos = np.cos(np.radians(max_angle))
    leaf = np.repeat(np.arange(L), count)
    Ns = N[perm]
    m = np.stack([np.bincount(leaf, Ns[:, k], minlength=L) for k in range(3)], 1) / count[:, None]
    mn = np.linalg.norm(m, axis=1)
    dots = (Ns * (m / np.maximum(mn, 1e-300)[:, None])[leaf]).sum(1)
    simple = ((mn > 1e-6) & (np.minimum.reduceat(dots, start) >= max_cos)) | (count < 4)
    groups, gleaf, gsplit = [], [], []
    n_split = 0
    for l in range(L):
        ids = perm[start[l]:start[l] + count[l]]
        gs = [ids] if simple[l] else HG.split_patches(ids, N, max_cos)
        sp = len(gs) > 1
        n_split += sp
        groups += gs
        gleaf += [l] * len(gs)
        gsplit += [sp] * len(gs)
    cnt = np.array([len(g) for g in groups], np.int64)
    Lp = len(groups)
    ptr = np.concatenate([[0], np.cumsum(cnt)])
    ids = np.concatenate(groups)
    pidx = np.repeat(np.arange(Lp), cnt)
    pl, split = np.asarray(gleaf, np.int64), np.asarray(gsplit, bool)
    mp = np.stack([np.bincount(pidx, N[ids, k], minlength=Lp) for k in range(3)], 1) / cnt[:, None]
    mp = mp / np.maximum(np.linalg.norm(mp, axis=1, keepdims=True), 1e-12)
    nq = HG.octa_quantize(mp, qbits)
    a = np.where((np.abs(nq[:, 0]) < 0.9)[:, None], np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    t1 = np.cross(nq, a)
    t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
    t2 = np.cross(nq, t1)
    c, h = center[pl], half[pl]
    D = (P[ids] - c[pidx]) / h[pidx, None]
    u, v, w = (D * t1[pidx]).sum(1), (D * t2[pidx]).sum(1), (D * nq[pidx]).sum(1)
    box = np.tile([-FULL_BOX, FULL_BOX, -FULL_BOX, FULL_BOX], (Lp, 1)).astype(np.float64)
    s = np.flatnonzero(split)
    if s.size:
        st = ptr[:-1]
        box[s, 0] = np.minimum.reduceat(u, st)[s] - 0.1
        box[s, 1] = np.maximum.reduceat(u, st)[s] + 0.1
        box[s, 2] = np.minimum.reduceat(v, st)[s] - 0.1
        box[s, 3] = np.maximum.reduceat(v, st)[s] + 0.1
    return dict(leaf=pl, split=split, c=c, h=h, n=nq, t1=t1, t2=t2, box=box, ptr=ptr, cnt=cnt, pidx=pidx, ids=ids,
                u=u, v=v, w=w, n_leaves=L, n_patches=Lp, n_split_leaves=int(n_split), n_sub=int(split.sum()),
                mu=float(w.mean()), sd=float(w.std() + 1e-12))


def bits(pt, lo, ext, base_div, qbits=QBITS):
    tree_bits, _, _ = GC.octree_bits_leaves(pt["c_leaf"], pt["h_leaf"], lo, ext, base_div)
    patch_bits = pt["n_patches"] * (qbits + HG.TOKEN_BITS)
    extra = pt["n_split_leaves"] + HG.DOMAIN_BITS * pt["n_sub"]
    return tree_bits, patch_bits, extra


def sample_uv(pt, sbar, step=1.0):
    """run_config's decode grid per patch, vectorised -> (patch id, u, v) of every sample."""
    box, h = pt["box"], pt["h"]
    nu = np.maximum(2, np.ceil((box[:, 1] - box[:, 0]) * h / (step * sbar)).astype(np.int64) + 1)
    nv = np.maximum(2, np.ceil((box[:, 3] - box[:, 2]) * h / (step * sbar)).astype(np.int64) + 1)
    n = nu * nv
    sp = np.repeat(np.arange(len(n)), n)
    k = np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n)
    i, j = k // nv[sp], k % nv[sp]
    su = box[sp, 0] + (box[sp, 1] - box[sp, 0]) * i / (nu[sp] - 1)
    sv = box[sp, 2] + (box[sp, 3] - box[sp, 2]) * j / (nv[sp] - 1)
    return sp, su, sv


def surface(pt, sp, su, sv, sw):
    """(u, v, w) samples -> 3-D points, clipped to their leaf boxes."""
    c, h = pt["c"][sp], pt["h"][sp]
    X = c + h[:, None] * (su[:, None] * pt["t1"][sp] + sv[:, None] * pt["t2"][sp] + sw[:, None] * pt["n"][sp])
    inside = (np.abs(X - c) <= 1.0001 * h[:, None]).all(1)
    return X[inside]


def metrics(P, N, sbar, herr, X, tP=None):
    tP = cKDTree(P) if tP is None else tP
    d1, j = tP.query(X, workers=-1)
    d2 = np.abs(((X - P[j]) * N[j]).sum(1))
    near = d1 <= 3 * sbar
    comp = cKDTree(X).query(P, workers=-1)[0]
    return dict(height_err=dict(mean=float(herr.mean() / sbar), p99=float(np.percentile(herr, 99) / sbar)),
                accuracy=dict(mean=float(d2[near].mean() / sbar), p99=float(np.percentile(d2[near], 99) / sbar)),
                spurious_frac=float(1 - near.mean()), completeness=float(comp.mean() / sbar), samples=int(len(X)))


def fit_model(pt, mname, sp, su, sv):
    """heightfield_geometry.Model per patch (exact / naive token reference) -> (w at the true points, w at samples)."""
    model = HG.Model(mname)
    Lp, ptr = pt["n_patches"], pt["ptr"]
    k = model.k
    coef = np.zeros((Lp, k * k if k else 6))
    for p in range(Lp):
        a, b = ptr[p], ptr[p + 1]
        coef[p] = model.fit(pt["u"][a:b], pt["v"][a:b], pt["w"][a:b])
    wp = (model.basis(pt["u"], pt["v"]) * coef[pt["pidx"]]).sum(1)
    ws = (model.basis(su, sv) * coef[sp]).sum(1)
    return wp, ws


# ── Ariadne on patches ───────────────────────────────────────────────────────────────────────────────────────────────
def patch_graph(pt, graph="3d"):
    """Item-level patch graph: (src, dst) of the kNN graph of the patch centres (2-D leaf half-sizes S h)."""
    if graph == "none":
        z = np.zeros(0, np.int64)
        return z, z
    src, dst, _, _ = knn_edges(pt["c"], S_BOX * pt["h"], KNN)
    return src, dst


def window(pt, ext, sel=None, edges=None):
    """numpy window of the patches `sel` (default all): encoder positions / values / masks, leaf scalars, edges.
    edges = (src, dst, rel, logr) in window-local ids (None: no edges)."""
    sel = np.arange(pt["n_patches"]) if sel is None else np.asarray(sel, np.int64)
    cnt = pt["cnt"][sel]
    Lw, n = len(sel), int(cnt.max())
    row = np.repeat(np.arange(Lw), cnt)
    slot = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    j = np.repeat(pt["ptr"][sel], cnt) + slot
    pos = np.zeros((Lw, n, 3), np.float32)
    pos[row, slot, 0] = pt["u"][j] / S_BOX
    pos[row, slot, 1] = pt["v"][j] / S_BOX
    val = np.zeros((Lw, n), np.float32)
    val[row, slot] = (pt["w"][j] - pt["mu"]) / pt["sd"]
    mask = np.zeros((Lw, n), bool)
    mask[row, slot] = True
    hS = S_BOX * pt["h"][sel]
    if edges is None:
        z = np.zeros(0, np.int64)
        edges = (z, z, np.zeros((0, 3), np.float32), np.zeros(0, np.float32))
    e_src, e_dst, e_rel, e_logr = edges
    return dict(leaf_pos=pos, leaf_val=val, leaf_mask=mask, leaf_dim3=np.zeros(Lw, np.float32),
                leaf_logh=np.log(hS / ext).astype(np.float32), leaf_logn=np.log(cnt.astype(np.float64)).astype(np.float32),
                e_src=np.asarray(e_src, np.int64), e_dst=np.asarray(e_dst, np.int64),
                e_rel=np.asarray(e_rel, np.float32), e_logr=np.asarray(e_logr, np.float32))


def whole_window(pt, ext, graph="3d"):
    edges = None
    if graph != "none":
        edges = knn_edges(pt["c"], S_BOX * pt["h"], KNN)
    return window(pt, ext, None, edges)


def to_torch(w, dev):
    return {k: torch.from_numpy(np.ascontiguousarray(v)).to(dev, non_blocking=True) for k, v in w.items()}


def leaf_context(model, tk, b):
    m0, s0 = model.stat_heads(tk["z"])
    c, m, s, _ = model.dec.leaf_context_dim(tk["z"], m0, s0, b["leaf_logh"], b["leaf_logn"], b["leaf_dim3"],
                                            b["e_src"], b["e_dst"], b["e_rel"], b["e_logr"])
    return c, m, s, m0, s0


def own_values(model, ctx, q_patch, qu, qv):
    """Decoded (normalised) w at (u, v) queries in their own patch: one PoU pair per query (overlap 0). Torch in, out."""
    c, m, s = ctx[:3]
    n = int(q_patch.shape[0])
    pu = torch.stack([qu / S_BOX, qv / S_BOX, torch.zeros_like(qu)], 1).float()
    ar = torch.arange(n, device=q_patch.device)
    return model.dec.point_values(c, m, s, ar, q_patch, pu, torch.ones(n, dtype=torch.bool, device=q_patch.device), n)


class HFCoder:
    """Ariadne (a checkpoint or an in-memory model) as a height-field patch codec."""

    def __init__(self, model, device, precision="bf16", chunk_q=1 << 19):
        self.model, self.dev, self.precision, self.chunk_q = model, torch.device(device), precision, int(chunk_q)

    @classmethod
    def from_ckpt(cls, path, device, **kw):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        c = cls(build_from_checkpoint(ck, torch.device(device)), device, **kw)
        c.step = int(ck.get("step", -1))
        return c

    @torch.no_grad()
    def code(self, pt, ext, queries, graph="3d"):
        """Encode every patch of `pt` (one window), decode w at each (patch ids, u, v) query set -> (list of physical w
        arrays, morph indices, amplitude indices)."""
        was = self.model.training
        self.model.eval()
        b = to_torch(whole_window(pt, ext, graph), self.dev)
        outs = []
        with precision_mode(self.precision, self.dev):
            tk = self.model.tokens(b, use_ctx=True)
            ctx = leaf_context(self.model, tk, b)
            for qp, qu, qv in queries:
                o = np.empty(len(qp))
                for i in range(0, len(qp), self.chunk_q):
                    t = lambda a: torch.from_numpy(np.ascontiguousarray(a[i:i + self.chunk_q])).to(self.dev)  # noqa
                    o[i:i + self.chunk_q] = own_values(self.model, ctx, t(qp), t(qu).double(), t(qv).double()
                                                       ).double().cpu().numpy()
                outs.append(pt["mu"] + pt["sd"] * o)
        self.model.train(was)
        return outs, tk["morph_idx"].cpu().numpy(), tk["amp_idx"].cpu().numpy()


def evaluate(coder, P, N, lc, ext, lo, base_div, sbar, graph="3d", tP=None, models=()):
    """One item at one leaf size -> rows (Ariadne + optional heightfield_geometry models through the same patches)."""
    t0 = time.time()
    pt = build_patches(P, N, lc)
    pt["c_leaf"], pt["h_leaf"] = np.asarray(lc.center, np.float64), np.asarray(lc.half, np.float64)
    tb, pb, eb = bits(pt, lo, ext, base_div)
    sp, su, sv = sample_uv(pt, sbar)
    base = dict(qbits=QBITS, domain="split", leaves=int(pt["n_leaves"]), patches=int(pt["n_patches"]),
                split_leaves=int(pt["n_split_leaves"]), sub_patches=int(pt["n_sub"]),
                bits_per_point=float((tb + pb + eb) / len(P)), tree_bits_per_point=float(tb / len(P)),
                patch_bits_per_point=float(pb / len(P)), extra_bits_per_point=float(eb / len(P)), w_mu=pt["mu"],
                w_sd=pt["sd"])
    rows = []
    tp = time.time() - t0
    for mname in models:
        t1 = time.time()
        wp, ws = fit_model(pt, mname, sp, su, sv)
        herr = np.zeros(len(P))
        herr[pt["ids"]] = np.abs(pt["w"] - wp) * pt["h"][pt["pidx"]]
        r = dict(base, model=mname, **metrics(P, N, sbar, herr, surface(pt, sp, su, sv, ws), tP))
        r["seconds"] = time.time() - t1
        rows.append(r)
    if coder is not None:
        t1 = time.time()
        (wp, ws), mi, ai = coder.code(pt, ext, [(pt["pidx"], pt["u"], pt["v"]), (sp, su, sv)], graph)
        herr = np.zeros(len(P))
        herr[pt["ids"]] = np.abs(pt["w"] - wp) * pt["h"][pt["pidx"]]
        cnt = np.bincount(mi.astype(np.int64))
        p = cnt[cnt > 0] / cnt.sum()
        r = dict(base, model="ariadne", graph=graph, **metrics(P, N, sbar, herr, surface(pt, sp, su, sv, ws), tP),
                 field_relL1=float(100 * np.abs(pt["w"] - wp).sum() / np.abs(pt["w"] - pt["mu"]).sum()),
                 morph_codes_used=int((cnt > 0).sum()), morph_entropy_bits=float(-(p * np.log2(p)).sum()),
                 amp_levels_used=int(len(np.unique(ai))))
        r["seconds"] = time.time() - t1
        rows.append(r)
    for r in rows:
        r["patch_build_s"] = tp
    return rows


def item_data(ds_name, item, root=None, split="test"):
    """Test item -> (P, N oriented source normals, ext, lo, sbar, base_div, JointDataset)."""
    d = JointDataset(ds_name, root=root)
    g = d.geometry(split, item)
    P = np.asarray(g.points, np.float64)
    N, src = GC.source_normals(ds_name, item, P, split=split)
    N = orient(P, N)
    reg = load_registry()
    base_div = (reg[ds_name].get("patch") or {}).get("base_div", 8)
    sbar = float(np.median(cKDTree(P).query(P, 2, workers=-1)[0][:, 1]))
    return P, N, float(g.extent), P.min(0), sbar, base_div, d


def at_rate(b, e, x):
    b, e = np.asarray(b, np.float64), np.asarray(e, np.float64)
    o = np.argsort(b)
    b, e = b[o], e[o]
    if len(b) < 2 or x < b[0] or x > b[-1]:
        return None
    return float(np.exp(np.interp(np.log(x), np.log(b), np.log(e))))


def references(ref, run, n_max, rate):
    """The floor-study rows at this leaf size (naive token, exact 3x3) and G-PCC at `rate` (strongest / raw)."""
    out = {}
    mj = ref / f"main_{run}" / f"{run}.json"
    if mj.exists():
        rows = [r for r in json.loads(mj.read_text())["rows"]
                if r.get("qbits") == 8 and r.get("domain") == "split" and r.get("n_max") == n_max]
        for key, m in (("naive", "bilinear2q"), ("floor", "bilinear3")):
            r = next((x for x in rows if x["model"] == m), None)
            if r:
                out[key] = dict(bits_per_point=r["bits_per_point"], height_err=r["height_err"]["mean"],
                                accuracy=r["accuracy"]["mean"], spurious_frac=r["spurious_frac"],
                                completeness=r["completeness"], samples=r["samples"])
    gj = ref / f"gpcc_{run}" / f"{run}.json"
    if gj.exists():
        gp = [r for r in json.loads(gj.read_text())["rows"] if r["model"] == "G-PCC + MLS"]
        gb = [r["bits_per_point"] for r in gp]
        out["gpcc_strongest_at_rate"] = at_rate(gb, [min(r["accuracy_raw"], r["accuracy"]) for r in gp], rate)
        out["gpcc_raw_at_rate"] = at_rate(gb, [r["accuracy_raw"] for r in gp], rate)
        out["gpcc_completeness_at_rate"] = at_rate(gb, [r["completeness_raw"] for r in gp], rate)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="superwing_507,drivaernet_76,nasa_crm_22")
    ap.add_argument("--nmax", default="32,64")
    ap.add_argument("--ckpt", default=GC.CKPT)
    ap.add_argument("--tag", required=True, help="row label, e.g. zs (zero-shot) or ft")
    ap.add_argument("--graph", default="3d,none", help="patch graph variants: 3d (kNN of the patch centres), none")
    ap.add_argument("--check", action="store_true", help="also run the naive token and the exact 3x3 floor through "
                                                          "this file's patch builder (must match heightfield_geometry)")
    ap.add_argument("--ref", default=None, help="floor-study dir (default $SCRATCH/ariadne/heightfield)")
    ap.add_argument("--joint-root", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ref = Path(a.ref or Path(os.environ.get("SCRATCH", "/path/to/scratch")) / "ariadne" / "heightfield")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    coder = HFCoder.from_ckpt(a.ckpt, a.device, precision=a.precision)
    log(f"checkpoint {a.ckpt} (step {coder.step}), device {a.device}, precision {a.precision}")
    graphs = [g for g in a.graph.split(",") if g]
    md = [f"# Height-field geometry through Ariadne: {a.tag} ({time.strftime('%d %b %Y')})\n",
          f"Checkpoint `{a.ckpt}` (step {coder.step}). One 23-bit token per patch, 8-bit normals, domain boxes for split "
          "patches; errors in median point spacings (source-mesh normals). Same bits per point as the naive token. "
          "G-PCC = strongest of raw octree and + MLS at the same rate (log-log interpolation).\n"]
    for run in a.runs.split(","):
        ds, item = run.rsplit("_", 1)
        item = int(item)
        P, N, ext, lo, sbar, base_div, d = item_data(ds, item, root=a.joint_root)
        tP = cKDTree(P)
        log(f"{run}: {len(P):,} points, sbar {sbar:.4g}, extent {ext:.4g}")
        rows = []
        for nm in [int(x) for x in a.nmax.split(",") if x]:
            lc = d.cache("test", item, nm, 0)
            models = ("bilinear2q", "bilinear3") if a.check else ()
            for gi, g in enumerate(graphs):
                rr = evaluate(coder, P, N, lc, ext, lo, base_div, sbar, g, tP, models if gi == 0 else ())
                for r in rr:
                    r.update(n_max=nm, tag=a.tag if r["model"] == "ariadne" else "check", ckpt=a.ckpt, step=coder.step)
                    r["ref"] = references(ref, run, nm, r["bits_per_point"])
                    rows.append(r)
                    rf = r["ref"]
                    nv = rf.get("naive", {})
                    msg = (f"  n{nm} {r['model']:10s} {r.get('graph', ''):4s}: {r['bits_per_point']:5.2f} b/pt "
                           f"({r['patches']:,} patches) | height err {r['height_err']['mean']:.3f} | accuracy "
                           f"{r['accuracy']['mean']:.3f} spurious {100 * r['spurious_frac']:.2f}% | completeness "
                           f"{r['completeness']:.3f} | naive acc {nv.get('accuracy', float('nan')):.3f} "
                           f"herr {nv.get('height_err', float('nan')):.3f} | floor acc "
                           f"{rf.get('floor', {}).get('accuracy', float('nan')):.3f} | G-PCC @ rate "
                           f"{rf.get('gpcc_strongest_at_rate') or float('nan'):.3f} ({r['seconds']:.0f} s)")
                    if r["model"] == "ariadne":
                        msg += (f" | codes {r['morph_codes_used']} ({r['morph_entropy_bits']:.2f} b), relL1 "
                                f"{r['field_relL1']:.1f}%")
                    else:
                        key = "naive" if r["model"] == "bilinear2q" else "floor"
                        x = rf.get(key)
                        if x:
                            msg += (f" | CHECK vs heightfield_geometry: acc {x['accuracy']:.4f}, herr "
                                    f"{x['height_err']:.4f}, bits {x['bits_per_point']:.4f}, samples {x['samples']}")
                    log(msg)
        js = dict(run=run, n_points=len(P), sbar=sbar, extent=ext, tag=a.tag, ckpt=a.ckpt, step=coder.step,
                  s_box=S_BOX, rows=rows)
        (out / f"{run}.json").write_text(json.dumps(js, indent=1))
        md.append(f"\n## {run} ({len(P):,} points)\n")
        md.append("| patches | model | graph | bits/pt | height err | accuracy | spurious | completeness | naive acc. | "
                  "floor acc. | strongest G-PCC @ rate | acc. / G-PCC | acc. / naive |")
        md.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        f3 = lambda v: "-" if v is None else f"{v:.3f}"            # noqa: E731
        for r in rows:
            rf, acc = r["ref"], r["accuracy"]["mean"]
            g, nv = rf.get("gpcc_strongest_at_rate"), rf.get("naive", {}).get("accuracy")
            md.append(f"| {r['n_max']} | {r['model']} | {r.get('graph', '-')} | {r['bits_per_point']:.2f} | "
                      f"{r['height_err']['mean']:.3f} | {acc:.3f} | {100 * r['spurious_frac']:.2f}% | "
                      f"{r['completeness']:.3f} | {f3(nv)} | {f3(rf.get('floor', {}).get('accuracy'))} | {f3(g)} | "
                      f"{'-' if g is None else f'{acc / g:.2f}'} | {'-' if nv is None else f'{acc / nv:.2f}'} |")
        (out / "summary.md").write_text("\n".join(md) + "\n")
    log(f"wrote {out / 'summary.md'}")


if __name__ == "__main__":
    main()
