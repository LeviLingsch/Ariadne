"""Evaluate QUANTIZED patch graph tokenizers (PatchGNNTokenizer, learned mode) on a 2D grid
and two point-cloud datasets, against the baselines that exist for each:

  riemann  CEU 2D RiemannCurved, 4x4 patches -> 32x32 tokens per field, the SAME token grid
           and 23.08-bit quantizer as the native 2D Phaedra tokenizer (AE_FSQ_4x4); scored on
           members 9820+ (test of the contiguous 9640-train split, held out from both).
  cone     CEU 2D Cone, adaptive unstructured mesh (deduplicated nodes), quadtree leaves.
           Baseline = interpolate onto 128^2 -> native 2D Phaedra -> interpolate back
           (1024 tokens per field whatever the mesh), plus the interpolation alone.
  crm      NASA-CRM 3D surface point clouds, octree leaves. No grid tokenizer exists, so
           the references are the same GNN with rounding bypassed (continuous) and a
           piecewise-constant leaf mean (what the amplitude channel alone can express).

Errors are relative L1 in physical units, mean|pred - true| / mean|true|, pooled per field
over all evaluated items. Budgets are reported as tokens and bits per point.
"""
import argparse
import json
import types
from contextlib import contextmanager
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import torch

from ariadne.dataloader.pointcloud_patches import RECOMMENDED, field_stats, make_source, reconstruct_item
from ariadne.model.patch_gnn_ae import PatchGNNTokenizer

import importlib.util as _I, sys as _sys
_sp = _I.spec_from_file_location("_p2d", Path(__file__).with_name("phaedra2d_baseline.py"))
p2d = _I.module_from_spec(_sp); _sys.modules["_p2d"] = p2d; _sp.loader.exec_module(p2d)

RIEMANN = "/path/to/raw_data/synthetic/CEU_2D_RiemannCurvedLowRes.nc"
RIEMANN_TEST0 = 9820          # first member in the test half of BOTH contiguous splits in use


def load_tok(path, dev):
    ck = torch.load(path, map_location=dev)
    m = PatchGNNTokenizer(**ck["config"]["tok_kw"]).to(dev)
    m.load_state_dict(ck["model"]); m.eval()
    return m


def _no_round(self, z):
    return self.bound(z) / (self._levels // 2)


@contextmanager
def continuous(model):
    """Bypass rounding in both FSQ quantizers (infinite codebook)."""
    saved = [(q, q.quantize) for q in (model.morph_q, model.amp_q)]
    for q, _ in saved:
        q.quantize = types.MethodType(_no_round, q)
    try:
        yield
    finally:
        for q, f in saved:
            q.quantize = f


class Usage:
    def __init__(self):
        self.m, self.a = [], []

    def bits(self):
        def H(idx):
            _, c = np.unique(np.concatenate(idx), return_counts=True); q = c / c.sum()
            return float(-(q * np.log2(q)).sum())
        return (H(self.m), H(self.a)) if self.m else (float("nan"), float("nan"))


def tok_fn(model, usage=None):
    @torch.no_grad()
    def fn(pos, val, mask):
        rec, enc, _ = model(pos, val, mask)
        if usage is not None:
            usage.m.append(enc["morph_idx"].cpu().numpy().ravel())
            usage.a.append(enc["amp_idx"].cpu().numpy().ravel())
        return rec
    return fn


def leafmean_fn(pos, val, mask):
    m = mask.float()
    mu = (val * m).sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp_min(1)
    return mu.expand_as(val)


class Pooled:
    """Per-(method, field) sums of |err| and |truth| for pooled rel-L1."""
    def __init__(self):
        self.e, self.t = {}, {}

    def add(self, meth, field, rec, truth):
        k = (meth, field)
        self.e[k] = self.e.get(k, 0.0) + float(np.abs(np.asarray(rec, np.float64) - truth).sum())
        self.t[k] = self.t.get(k, 0.0) + float(np.abs(np.asarray(truth, np.float64)).sum())

    def table(self, fields):
        meths = list(dict.fromkeys(m for m, _ in self.e))
        out = {}
        for m in meths:
            row = {f: 100 * self.e[(m, f)] / self.t[(m, f)] for f in fields if (m, f) in self.e}
            row["mean"] = float(np.mean(list(row.values())))
            out[m] = row
        return out


def print_table(title, tab, fields, extra=None):
    print(f"\n== {title}  (rel-L1 %, pooled)")
    print(f"{'method':38s}" + "".join(f"{f:>9s}" for f in fields) + f"{'mean':>9s}" + ("  " + extra[0] if extra else ""))
    for m, row in tab.items():
        s = f"{m:38s}" + "".join(f"{row.get(f, float('nan')):9.3f}" for f in fields) + f"{row['mean']:9.3f}"
        if extra and m in extra[1]:
            s += "  " + extra[1][m]
        print(s, flush=True)


# ---------------------------------------------------------------- RiemannCurved (2D grid)
def eval_riemann(model, handle, args, dev, out):
    fields = list(p2d.CRP_VARS)
    p = 4
    c = -1.0 + (2.0 * np.arange(p) + 1.0) / p
    a, b = np.meshgrid(c, c, indexing="ij")
    pos0 = torch.from_numpy(np.stack([a.ravel(), b.ravel(), np.zeros(p * p)], 1).astype(np.float32)).to(dev)
    members = np.linspace(RIEMANN_TEST0, 9999, args.n_riemann).round().astype(int)
    pool, usage, keep = Pooled(), Usage(), {}
    fn = tok_fn(model, usage)
    with h5py.File(RIEMANN, "r") as h:
        for f in fields:
            m_, s_ = p2d.CRP_STATS_TOKENIZE[f]
            for t in args.riemann_times:
                G = np.stack([h[f][mm, t] for mm in members]).astype(np.float32)       # (B,128,128)
                n = G.shape[1] // p
                # GNN: carve -> tokenize -> assemble (same carve as RealPatchSampler)
                Gz = (G - m_) / s_
                P = Gz.reshape(len(members), n, p, n, p).transpose(0, 1, 3, 2, 4).reshape(-1, p * p)
                v = torch.from_numpy(P).to(dev)
                R = []
                for s0 in range(0, len(v), 8192):
                    vb = v[s0:s0 + 8192]
                    R.append(fn(pos0.expand(len(vb), -1, -1), vb, torch.ones_like(vb, dtype=torch.bool)).float().cpu().numpy())
                R = np.concatenate(R).reshape(len(members), n, n, p, p).transpose(0, 1, 3, 2, 4).reshape(G.shape)
                gnn = R * s_ + m_
                # native 2D Phaedra, quantized and continuous
                Gn = p2d.normalise(G, (m_, s_))
                natq = p2d.denormalise(np.asarray(p2d.reconstruct2d(handle, Gn, quantized=True)), (m_, s_))
                natc = p2d.denormalise(np.asarray(p2d.reconstruct2d(handle, Gn, quantized=False)), (m_, s_))
                for meth, r in [("patch GNN tokenizer (quant)", gnn), ("native 2D Phaedra (quant)", natq),
                                ("native 2D Phaedra (continuous)", natc)]:
                    pool.add(meth, f, r, G)
                if t == args.riemann_times[-1]:
                    keep[f] = (G[0], gnn[0], natq[0])
    tab = pool.table(fields)
    hm, ha = usage.bits()
    print_table(f"RiemannCurved: {len(members)} test members x t={args.riemann_times}, 32x32 tokens/field, 23.08 bits/token",
                tab, fields)
    print(f"   GNN codebook usage: morph {hm:.2f}/13.08 bits, amp {ha:.2f}/10 bits")

    fig, ax = plt.subplots(len(fields), 5, figsize=(17, 3.4 * len(fields)))
    for i, f in enumerate(fields):
        g, rg, rn = keep[f]
        vmin, vmax = np.percentile(g, [0.5, 99.5])
        emax = float(np.percentile(np.abs(rn - g), 99.5))
        cols = [("truth", g, "RdBu_r", (vmin, vmax)),
                (f"native 2D Phaedra\n{100*np.abs(rn-g).mean()/np.abs(g).mean():.2f}%", rn, "RdBu_r", (vmin, vmax)),
                (f"patch GNN tokenizer\n{100*np.abs(rg-g).mean()/np.abs(g).mean():.2f}%", rg, "RdBu_r", (vmin, vmax)),
                ("|err| native", np.abs(rn - g), "magma", (0, emax)),
                ("|err| GNN", np.abs(rg - g), "magma", (0, emax))]
        for j, (tt, im, cm, cl) in enumerate(cols):
            ax[i, j].imshow(im.T, origin="lower", cmap=cm, vmin=cl[0], vmax=cl[1])
            ax[i, j].set_title(f"{f}: {tt}" if j == 0 else tt, fontsize=10)
            ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
    fig.suptitle(f"CEU RiemannCurved, member {members[0]} t={args.riemann_times[-1]}: both at 32x32 tokens x 23.08 bits per field "
                 "(error colour scale shared per row)", fontsize=12)
    fig.tight_layout(); fig.savefig(out / "tok_riemann.png", dpi=110); plt.close(fig)
    return dict(table=tab, usage_bits=dict(morph=hm, amp=ha), members=members.tolist(), times=list(args.riemann_times))


# ---------------------------------------------------------------- point clouds
def tiled_baseline(pts, v, handle, st, n_tiles):
    """Budget-matched grid baseline: split the bounding box into kx x ky windows (kx*ky ~
    n_tiles, cells as square as the aspect allows) and run interpolate -> 128^2 -> native
    2D Phaedra -> interpolate back independently in each. Returns (recon, tokens used)."""
    xy = np.asarray(pts, np.float64)[:, :2]
    lo, hi = xy.min(0), xy.max(0)
    ext = hi - lo
    kx = max(1, int(round(np.sqrt(n_tiles * ext[0] / ext[1]))))
    ky = max(1, int(round(n_tiles / kx)))
    ij = np.minimum(((xy - lo) / ext * [kx, ky]).astype(int), [kx - 1, ky - 1])
    key = ij[:, 0] * ky + ij[:, 1]
    out = np.empty(len(v), np.float64)
    used = 0
    for c in np.unique(key):
        sel = np.flatnonzero(key == c)
        if len(sel) < 16:                       # too few points for a triangulation
            out[sel] = v[sel].mean(); continue
        out[sel] = p2d.pointcloud_baseline(xy[sel], v[sel], handle, st, quantized=True)
        used += 1024
    return out, used


def eval_pc(name, model, handle, args, dev, out, n_items):
    src = make_source(name)
    rec = RECOMMENDED[name]
    fields = list(src.fields)
    stats = field_stats(src, fields=fields)
    N_test = src.n_items("test")
    items = np.linspace(0, N_test - 1, n_items).round().astype(int)
    pool, usage = Pooled(), Usage()
    fq = tok_fn(model, usage)
    fc = tok_fn(model)
    n_pts = n_tok = n_tile_tok = 0
    keep = None
    for k, i in enumerate(items):
        for f in fields:
            r = reconstruct_item(fq, src, "test", int(i), f, stats, rec["n_max"], rec["base_div"], device=dev)
            truth = r["truth"]
            pool.add("patch GNN tokenizer (quant)", f, r["recon"], truth)
            with continuous(model):
                rc = reconstruct_item(fc, src, "test", int(i), f, stats, rec["n_max"], rec["base_div"], device=dev)
            pool.add("patch GNN tokenizer (continuous)", f, rc["recon"], truth)
            rl = reconstruct_item(leafmean_fn, src, "test", int(i), f, stats, rec["n_max"], rec["base_div"], device=dev)
            pool.add("leaf mean only (exact)", f, rl["recon"], truth)
            if name == "cone":
                mu, sd = stats[f] if isinstance(stats[f], (tuple, list)) else (stats[f]["mean"], stats[f]["std"])
                rb, aux = p2d.pointcloud_baseline(r["points"], truth, handle, (mu, sd), quantized=True, return_aux=True)
                pool.add("interp 128^2 -> 2D Phaedra -> interp", f, rb, truth)
                pool.add("interp 128^2 -> interp (no tokenizer)", f, aux["interp_only"], truth)
                rt, used = tiled_baseline(r["points"], truth, handle, (mu, sd), r["n_tokens"] / 1024)
                pool.add("tiled interp -> 2D Phaedra (budget-matched)", f, rt, truth)
                if f == fields[0]:
                    n_tile_tok += used
            else:
                rb = rt = None
            if f == fields[0]:
                n_pts += len(truth); n_tok += r["n_tokens"]
            if k == len(items) - 1 and f == args.render_field.get(name, fields[0]):
                keep = (r["points"], truth, r["recon"], rt, r["n_tokens"])
    tab = pool.table(fields)
    bpp = 23.08 * n_tok / n_pts
    extra = {"patch GNN tokenizer (quant)": f"{n_tok/len(items):,.0f} tok/item, {bpp:.2f} bits/pt",
             "leaf mean only (exact)": "(unquantized reference)",
             "patch GNN tokenizer (continuous)": "(rounding bypassed)"}
    if name == "cone":
        extra["interp 128^2 -> 2D Phaedra -> interp"] = f"1,024 tok/item, {23.08*1024/(n_pts/len(items)):.3f} bits/pt"
        extra["tiled interp -> 2D Phaedra (budget-matched)"] = \
            f"{n_tile_tok/len(items):,.0f} tok/item, {23.08*n_tile_tok/n_pts:.2f} bits/pt"
    print_table(f"{name}: {len(items)} test items, {n_pts/len(items):,.0f} points/item, leaves n_max {rec['n_max']} "
                f"base_div {rec['base_div']}", tab, fields, extra=("budget", extra))
    hm, ha = usage.bits()
    print(f"   GNN codebook usage: morph {hm:.2f}/13.08 bits, amp {ha:.2f}/10 bits")
    return dict(table=tab, tokens_per_item=n_tok / len(items), points_per_item=n_pts / len(items), bits_per_point=bpp,
                usage_bits=dict(morph=hm, amp=ha), items=items.tolist()), keep


def render_cone(keep, field, out):
    pts, v, rg, rb, ntok = keep
    tri = mtri.Triangulation(pts[:, 0], pts[:, 1])
    wins = [("wake", (-4, 12, -5, 5)), ("near body", (-1.5, 3.0, -1.5, 1.5))]
    vmin, vmax = np.percentile(v, [0.5, 99.5])
    fig, ax = plt.subplots(len(wins), 5, figsize=(24, 4.4 * len(wins)))
    e = lambda r: 100 * np.abs(r - v).mean() / np.abs(v).mean()
    emax = float(np.percentile(np.abs(rb - v), 99.5))
    for i, (wn, w) in enumerate(wins):
        cols = [(f"truth ({field}), {len(pts):,} pts", v, "RdBu_r", (vmin, vmax)),
                (f"patch GNN tokenizer {e(rg):.2f}%\n{ntok:,} tokens", rg, "RdBu_r", (vmin, vmax)),
                (f"tiled grid -> 2D Phaedra {e(rb):.2f}%\n~{ntok:,} tokens (budget-matched)", rb, "RdBu_r", (vmin, vmax)),
                ("|err| GNN", np.abs(rg - v), "magma", (0, emax)),
                ("|err| grid baseline", np.abs(rb - v), "magma", (0, emax))]
        for j, (tt, arr, cm, cl) in enumerate(cols):
            ax[i, j].tripcolor(tri, arr, cmap=cm, vmin=cl[0], vmax=cl[1], shading="gouraud")
            ax[i, j].set_xlim(w[0], w[1]); ax[i, j].set_ylim(w[2], w[3]); ax[i, j].set_aspect("equal")
            ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            ax[i, j].set_title(f"[{wn}] {tt}" if j == 0 else tt, fontsize=10)
    fig.suptitle("CEU Cone (unstructured adaptive mesh), last evaluated test item -- error scale shared", fontsize=12)
    fig.tight_layout(); fig.savefig(out / "tok_cone.png", dpi=110); plt.close(fig)


def render_crm(keep, out):
    import pyvista as pv
    pv.OFF_SCREEN = True
    pv.global_theme.background = "white"; pv.global_theme.font.color = "black"
    pts, v, rg, _, ntok = keep
    e = 100 * np.abs(rg - v).mean() / np.abs(v).mean()
    cols = [(f"truth (Cp), {len(pts):,} pts", v, False), (f"patch GNN tokenizer {e:.2f}%\n{ntok:,} tokens", rg, False),
            ("|error|", np.abs(rg - v), True)]
    clim = tuple(float(x) for x in np.percentile(v, [1, 99]))
    views = ["iso", "top"]
    pl = pv.Plotter(off_screen=True, shape=(len(views), len(cols)), window_size=(560 * len(cols), 520 * len(views)), border=False)
    cloud = pv.PolyData(pts.astype(np.float32))
    for r_, view in enumerate(views):
        for c_, (title, arr, err) in enumerate(cols):
            pl.subplot(r_, c_)
            cc = cloud.copy(); cc["f"] = arr.astype(np.float32)
            pl.add_mesh(cc, scalars="f", cmap="magma" if err else "RdBu_r",
                        clim=(0, float(np.percentile(arr, 99))) if err else clim, point_size=2.0,
                        show_scalar_bar=(r_ == 0 and c_ in (0, 2)),
                        scalar_bar_args=dict(title="|err|" if err else "Cp", vertical=True, position_x=0.85))
            if r_ == 0:
                pl.add_text(title, position="upper_edge", font_size=10)
            (pl.view_isometric if view == "iso" else pl.view_xy)()
            pl.camera.zoom(1.3)
    pl.screenshot(str(out / "tok_crm.png")); pl.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--riemann-ckpt"); ap.add_argument("--cone-ckpt"); ap.add_argument("--crm-ckpt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-riemann", type=int, default=16)
    ap.add_argument("--riemann-times", type=int, nargs="+", default=[10, 20])
    ap.add_argument("--n-cone", type=int, default=8)
    ap.add_argument("--n-crm", type=int, default=8)
    args = ap.parse_args()
    args.render_field = {"cone": "rho"}
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    handle = p2d.load_phaedra2d(dev) if (args.riemann_ckpt or args.cone_ckpt) else None
    res = {}
    if args.riemann_ckpt:
        res["riemann"] = eval_riemann(load_tok(args.riemann_ckpt, dev), handle, args, dev, out)
    if args.cone_ckpt:
        res["cone"], keep = eval_pc("cone", load_tok(args.cone_ckpt, dev), handle, args, dev, out, args.n_cone)
        render_cone(keep, args.render_field["cone"], out)
    if args.crm_ckpt:
        res["crm"], keep = eval_pc("nasa_crm", load_tok(args.crm_ckpt, dev), None, args, dev, out, args.n_crm)
        render_crm(keep, out)
    (out / f"tok_pointclouds_{'_'.join(res)}.json").write_text(json.dumps(res, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
