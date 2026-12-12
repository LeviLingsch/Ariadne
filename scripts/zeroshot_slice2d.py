#!/usr/bin/env python
"""Zero-shot SLICE-WISE use of the 2D RiemannCurved patch tokenizers on 3D volumes.

Both 2D models were trained on z-scored 128^2 CEU RiemannCurved fields with 4x4-pixel leaves at
the canonical positions (c_i, c_j, 0) (region_patches.patch_positions), 23.08 bits per leaf:
  ctx2d  ContextTokenizer from train_context_decoder.py (e.g. CtxDec_riemann_p4_ftenc: fine-tuned
         encoder + token mixer + partition-of-unity decoder), patch_context_decoder.load_context_model.
  tok2d  the original patch-local PatchGNNTokenizer (e.g. PatchTok_riemann_p4),
         eval_tok_pointclouds.load_tok.
The models are 2D (z = 0 positions), so the geometrically valid zero-shot use on a volume is
slice-wise: cut the (z-scored) volume into 2D slices normal to `axis`, tokenize and decode every
slice as an independent 2D field, restack. 64^3 -> 64 slices x 16 x 16 = 16,384 tokens per field.
Slices never see each other, so structure across slices (and any striping) is not modelled.

Code paths (reused, not reimplemented):
  ctx2d  scripts/eval_context_decoder.py::eval_riemann for one field: grid_leaves / leaves_geometry
         on the WHOLE slice (every leaf scored), with_values, collate (B slices = B independent
         windows, no edges between them), model.tokens, model.decode; points scattered back by q_gidx.
  tok2d  scripts/eval_tok_pointclouds.py::eval_riemann: carve into 4x4 patches, tokenizer forward
         (encode -> FSQ -> patch-local decode) in chunks of 8192 patches, reassemble.
Frame: the context decoder's only absolute-scale input is the leaf log half-size (edge features
and PoU coordinates are ratios of the leaf size), so slices use the training pixel size
dx = 1/128 whatever their size: every leaf sees exactly its training geometry features.

CLI
  sanity   one RiemannCurved 128^2 field (member >= 9820, t = 20, rho) through the adapter, as a
           single-slice volume, vs the reference scripts' OWN eval_riemann code (captured).
  slices   2D slice figure (u, |omega|; a slice in the tokenized plane and one across it) from the
           npz written by render_quadlook_gnn.py --save-npz.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ariadne.dataloader.region_patches import (collate, grid_leaves, leaves_geometry,        # noqa: E402
                                                 patch_positions, to_device, with_values)
from ariadne.model.patch_context_decoder import load_context_model                          # noqa: E402

P = 4                     # leaf = P x P pixels (both Riemann tokenizers)
DX_TRAIN = 1.0 / 128      # pixel size of the frame the Riemann context decoder was trained in
MAX_LEAVES = 16384        # leaves per call (= eval_context_decoder's 16 members x 32^2)
AXES = {"x": 0, "y": 1, "z": 2, "0": 0, "1": 1, "2": 2}


def parse_axis(a) -> int:
    return AXES[str(a).lower()]


def to_slices(vol, axis):
    """(D, H, W) -> (S, h, w): slice k is vol.take(k, axis), its two remaining axes in order."""
    return np.ascontiguousarray(np.moveaxis(vol, axis, 0))


def from_slices(sl, axis):
    return np.ascontiguousarray(np.moveaxis(sl, 0, axis))


# ──────────────────────────────────────────────────────────────────────────────
# 2D cores: (B, H, W) z-scored fields -> (B, H, W) z-scored reconstructions
# ──────────────────────────────────────────────────────────────────────────────
class Ctx2D:
    """Context model (tokens: frozen / fine-tuned encoder; decode: mixer + PoU) on whole 2D fields."""

    def __init__(self, ckpt, dev, knn=None, pair_chunk=262144):
        ck = torch.load(ckpt, map_location=dev)
        self.model = load_context_model(ckpt, dev)
        self.knn = int(knn or ck["config"]["args"]["knn"])
        self.dev, self.pair_chunk, self._geo = dev, pair_chunk, {}
        self.bits = float(self.model.tok.bits_per_site)
        self.last_codes = None

    def geometry(self, H, W):
        """As eval_context_decoder.eval_riemann: the full field's leaves, graph and PoU pairs."""
        if (H, W) not in self._geo:
            if H % P or W % P:
                raise ValueError(f"slice {H}x{W} not divisible into {P}x{P} leaves")
            nI, nJ = H // P, W // P
            gl = grid_leaves(nI, nJ, P, DX_TRAIN)
            pos = np.broadcast_to(patch_positions(P), (nI * nJ, P * P, 3))
            geo = leaves_geometry(pos, np.ones((nI * nJ, P * P), bool), gl.carve, gl.centers, gl.halves,
                                  gl.levels, gl.counts, gl.points, self.model.dec.overlap, self.knn)
            self._geo[(H, W)] = (gl, geo)
        return self._geo[(H, W)]

    @torch.no_grad()
    def __call__(self, F):
        B, H, W = F.shape
        gl, geo = self.geometry(H, W)
        qg, L = geo["q_gidx"], len(gl.centers)
        out = np.empty((B, H * W), np.float32)
        codes = []
        step = max(1, MAX_LEAVES // L)
        for s in range(0, B, step):
            Fs = F[s:s + step]
            b = to_device(collate([with_values(geo, gl.carve, Fs[k].ravel()) for k in range(len(Fs))]), self.dev)
            z, mi, ai = self.model.tokens(b["leaf_pos"], b["leaf_val"], b["leaf_mask"])
            r = self.model.decode(z, b, chunk=self.pair_chunk).float().cpu().numpy()
            out[s:s + step][:, qg] = r.reshape(len(Fs), -1)
            codes.append((z.float().cpu(), mi.cpu(), ai.cpu()))
        self.last_codes = tuple(torch.cat(c) for c in zip(*codes))
        return out.reshape(B, H, W), B * L


class Tok2D:
    """Original patch-local tokenizer (encode -> quantize -> local decode), carve as eval_tok_pointclouds."""

    def __init__(self, ckpt, dev, chunk=8192):
        from scripts.eval_tok_pointclouds import load_tok
        self.tok, self.dev, self.chunk = load_tok(ckpt, dev), dev, chunk
        self.pos0 = torch.from_numpy(patch_positions(P)).to(dev)
        self.bits = float(self.tok.bits_per_site)

    @torch.no_grad()
    def __call__(self, F):
        B, H, W = F.shape
        nI, nJ = H // P, W // P
        if H % P or W % P:
            raise ValueError(f"slice {H}x{W} not divisible into {P}x{P} leaves")
        Pt = F.reshape(B, nI, P, nJ, P).transpose(0, 1, 3, 2, 4).reshape(-1, P * P)
        v = torch.from_numpy(np.ascontiguousarray(Pt, dtype=np.float32)).to(self.dev)
        R = []
        for s0 in range(0, len(v), self.chunk):
            vb = v[s0:s0 + self.chunk]
            rec, _, _ = self.tok(self.pos0.expand(len(vb), -1, -1), vb, torch.ones_like(vb, dtype=torch.bool))
            R.append(rec.float().cpu().numpy())
        R = np.concatenate(R).reshape(B, nI, nJ, P, P).transpose(0, 1, 3, 2, 4).reshape(B, H, W)
        return R, B * nI * nJ


def slice_column(kind, ckpt, axis, dev):
    """render_quadlook_gnn column: -> (fn, ntok, core). fn(vol_z (D,H,W) z-scored) -> recon (z-scored),
    slice-wise normal to `axis`; ntok(shape) -> tokens per field."""
    ax = parse_axis(axis)
    core = Ctx2D(ckpt, dev) if kind == "ctx2d" else Tok2D(ckpt, dev)

    def fn(vol):
        rec, _ = core(to_slices(np.asarray(vol, np.float32), ax))
        return from_slices(rec, ax)

    def ntok(shape):
        s = list(shape); S = s.pop(ax)
        return S * (s[0] // P) * (s[1] // P)
    return fn, ntok, core


def token_counter(model):
    """Tokens per sample of a conv tokenizer: spatial size of quant_conv's output (the FSQ input
    grid; FSQ overrides __call__, so it takes no hooks). Returns a dict updated on every forward."""
    c = {"n": None}

    def hook(_m, inp, out):
        c["n"] = int(np.prod(out.shape[2:]))
    model.quant_conv.register_forward_hook(hook)
    return c


# ──────────────────────────────────────────────────────────────────────────────
# Sanity check on RiemannCurved
# ──────────────────────────────────────────────────────────────────────────────
def sanity(args):
    import types
    import h5py
    import scripts.eval_context_decoder as ecd
    import scripts.eval_tok_pointclouds as etp
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ref_out = Path(args.ref_out); ref_out.mkdir(parents=True, exist_ok=True)
    f, t = "rho", args.t
    members = np.linspace(ecd.RIEMANN_TEST0, 9999, 16).round().astype(int)
    member = int(members[0])
    m_, s_ = ecd.p2d.CRP_STATS_TOKENIZE[f]
    with h5py.File(ecd.RIEMANN_PATH, "r") as h:
        G = h[f][member, t].astype(np.float32)
    Gz = (G - m_) / s_

    # adapter: the 128^2 field as a single-slice volume, through the full slice_column path,
    # once with the field in the (x, y) plane sliced along z and once in (y, z) sliced along x
    res = {}
    for axis, vol in (("z", Gz[:, :, None]), ("x", Gz[None])):
        for kind, ck in (("ctx2d", args.ctx_ckpt), ("tok2d", args.tok_ckpt)):
            fn, ntok, core = slice_column(kind, ck, axis, dev)
            r = fn(vol).reshape(G.shape) * s_ + m_
            res[(kind, axis)] = r
            if kind == "ctx2d" and axis == "z":
                z_ad = core.last_codes[0]
            print(f"[adapter] {kind} axis {axis}: {ntok(vol.shape)} tokens, rel-L1 "
                  f"{100 * np.abs(r - G).sum() / np.abs(G).sum():.4f}%", flush=True)

    # reference 1: eval_context_decoder.eval_riemann itself (16 test members x t, all four fields,
    # one collated batch), capturing its `keep` (member 9820 at the last time) instead of rendering
    cap = {}
    ecd.riemann_continuity = lambda *a, **k: None
    ecd.render_riemann = lambda keep, *a, **k: cap.update(keep)
    model = load_context_model(args.ctx_ckpt, dev)
    ck = torch.load(args.ctx_ckpt, map_location=dev)
    ns = types.SimpleNamespace(n_riemann=16, riemann_times=[t], knn=ck["config"]["args"]["knn"], pair_chunk=262144)
    rc = ecd.eval_riemann(model, None, ns, dev, ref_out)
    G_ref, imgs, z_ref = cap[f]
    ctx_ref = imgs[ecd.M_CTX]

    # reference 2: eval_tok_pointclouds.eval_riemann itself; the native-Phaedra calls are stubbed
    # (identity, its figure goes to ref_out) and the tokenizer's (B,128,128) output is captured
    got = {}
    add0 = etp.Pooled.add

    def add(self, meth, field, rec, truth):
        if meth == "patch GNN tokenizer (quant)":
            got[field] = np.array(rec)
        return add0(self, meth, field, rec, truth)
    etp.Pooled.add = add
    etp.p2d.reconstruct2d = lambda handle, Gn, quantized=True: Gn
    rt = etp.eval_riemann(etp.load_tok(args.tok_ckpt, dev), None,
                          types.SimpleNamespace(n_riemann=16, riemann_times=[t]), dev, ref_out)
    etp.Pooled.add = add0
    loc_ref = got[f][0]

    assert np.array_equal(G_ref, G), "reference truth differs from the adapter's input"
    rel = lambda r: 100 * np.abs(r.astype(np.float64) - G).sum() / np.abs(G.astype(np.float64)).sum()
    tok_eq = bool(torch.equal(z_ad, z_ref.float().cpu()))
    lines = [f"RiemannCurved member {member} t={t} {f}: adapter (single-slice volume) vs the reference scripts' code",
             f"  context tokens (9-dim quantized latents, 1024 leaves) bit-identical to eval_context_decoder: {tok_eq}"]
    ok = tok_eq
    for kind, ref, name, rr in (("ctx2d", ctx_ref, "eval_context_decoder (context)", rc),
                                ("tok2d", loc_ref, "eval_tok_pointclouds (local tokenizer)", rt)):
        for axis in ("z", "x"):
            d = np.abs(res[(kind, axis)] - ref)
            good = bool(d.max() <= args.atol)
            ok &= good
            lines.append(f"  {kind} axis {axis} vs {name}: max|diff| {d.max():.3e}  mean|diff| {d.mean():.3e} "
                         f"(field range {G.max() - G.min():.3f})  rel-L1 adapter {rel(res[(kind, axis)]):.4f}% "
                         f"ref {rel(ref):.4f}%  -> {'OK' if good else 'MISMATCH'}")
    tabc = rc["table"][ecd.M_CTX]; tabl = rt["table"]["patch GNN tokenizer (quant)"]
    lines.append(f"  reference tables at t={t} (16 test members): context {tabc['mean']:.3f}% "
                 f"(rho {tabc['rho']:.3f}), local tokenizer {tabl['mean']:.3f}% (rho {tabl['rho']:.3f})")
    lines.append(f"SANITY {'PASSED' if ok else 'FAILED'} (atol {args.atol:g} physical units)")
    txt = "\n".join(lines)
    print("\n" + txt, flush=True)
    if args.out:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        (Path(args.out) / "sanity_riemann.txt").write_text(txt + "\n")
    return ok


# ──────────────────────────────────────────────────────────────────────────────
# 2D slice figure
# ──────────────────────────────────────────────────────────────────────────────
def slice_figure(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scripts.render_recons_3d import derived_fields
    d = np.load(args.npz, allow_pickle=False)
    truth, recs = d["truth"], d["rec"]
    labels = [str(x) for x in d["labels"]]
    short = list(args.names) if args.names else labels
    assert len(short) == len(labels), "--names needs one name per reconstruction"
    member, t = int(d["member"]), int(d["t"])
    ntok = [int(x) for x in d["ntok"]]
    names = ["truth"] + short
    vols = [truth] + [recs[i] for i in range(len(recs))]
    om = [derived_fields(*v)[1] for v in vols]
    N = truth.shape[1]
    idx = {a: (N // 2 if args.index is None else args.index) for a in ("x", "y", "z")}
    planes = []
    for a in args.slice_axes:
        ax = parse_axis(a)
        rest = [n for n in "xyz" if n != "xyz"[ax]]
        planes.append(("xyz"[ax], ax, rest))
    quants = [("u", lambda k: vols[k][0], "RdBu_r"), ("|omega|", lambda k: om[k], "turbo")]
    nm = len(recs)
    nc = 1 + 2 * nm
    nr = len(quants) * len(planes)
    crop = {}
    if args.zoom:
        # per plane: a zoom x zoom window around the strongest truth |omega| (smoothed), snapped to 4 voxels so
        # both the 2^3 and the 4x4 leaf grids stay aligned with the window
        from scipy.ndimage import uniform_filter
        for name, ax, rest in planes:
            sm = uniform_filter(om[0].take(idx[name], axis=ax), args.zoom)
            ci, cj = np.unravel_index(np.argmax(sm), sm.shape)
            n0 = sm.shape
            a0 = int(np.clip((ci - args.zoom // 2) // 4 * 4, 0, n0[0] - args.zoom))
            b0 = int(np.clip((cj - args.zoom // 2) // 4 * 4, 0, n0[1] - args.zoom))
            crop[name] = (slice(a0, a0 + args.zoom), slice(b0, b0 + args.zoom))
    head_in = 1.4
    fig, axs = plt.subplots(nr, nc, figsize=(2.4 * nc, 2.5 * nr + head_in), squeeze=False, layout="constrained")
    for qi, (q, get, cmap) in enumerate(quants):
        # shared scales per quantity over all planes: values from the truth, errors pooled over methods
        cr = lambda a, name: a[crop[name]] if name in crop else a
        tv = np.concatenate([cr(get(0).take(idx[p[0]], axis=p[1]), p[0]).ravel() for p in planes])
        ev = np.concatenate([cr(np.abs(get(k) - get(0)).take(idx[p[0]], axis=p[1]), p[0]).ravel()
                             for k in range(1, nm + 1) for p in planes])
        vl = (-np.abs(tv).max(), np.abs(tv).max()) if cmap == "RdBu_r" else (0.0, float(np.percentile(tv, 99.5)))
        emax = float(np.percentile(ev, 99.5))
        for pi, (name, ax, rest) in enumerate(planes):
            r = qi * len(planes) + pi
            k0 = idx[name]
            T = cr(get(0).take(k0, axis=ax), name)
            where = "this slice" if name not in crop else "this window"
            panels = [("truth", T, cmap, vl)]
            for k in range(1, nm + 1):
                A = cr(get(k).take(k0, axis=ax), name)
                panels.append((f"{names[k]}\n{100 * np.abs(A - T).sum() / np.abs(T).sum():.1f}% ({where})",
                               A, cmap, vl))
            for k in range(1, nm + 1):
                A = cr(get(k).take(k0, axis=ax), name)
                panels.append((f"|err| {names[k]}", np.abs(A - T), "magma", (0.0, emax)))
            ext = None
            if name in crop:
                sa, sb = crop[name]
                ext = (sa.start, sa.stop, sb.start, sb.stop)
            for j, (tt, im, cm, cl) in enumerate(panels):
                a = axs[r, j]
                h = a.imshow(im.T, origin="lower", cmap=cm, vmin=cl[0], vmax=cl[1], interpolation="nearest", extent=ext)
                a.set_title(tt, fontsize=7.5)
                a.set_xticks([]); a.set_yticks([])
                if j == 0:
                    win = "" if ext is None else f"\n[{ext[0]}:{ext[1]}, {ext[2]}:{ext[3]}]"
                    a.set_ylabel(f"{q}, {name} = {k0}\n({rest[0]} right, {rest[1]} up){win}", fontsize=8.5)
                if j in (0, nc - 1):
                    fig.colorbar(h, ax=a, fraction=0.046, pad=0.03).ax.tick_params(labelsize=6)
    tok_ax = args.tok_axis
    rl = d["rel"] if "rel" in d else None
    sub = "\n".join(f"{short[i]}: {ntok[i]:,} tok/field" + (f", rel-L1 u/v/w {rl[i][0]:.1f}/{rl[i][1]:.1f}/{rl[i][2]:.1f}%"
                                                            if rl is not None else "") for i in range(nm))
    head = args.caption or (f"2D slices. The 2D Riemann models tokenize {tok_ax}-slices independently, so a slice "
                            f"normal to {tok_ax} is in the tokenized plane and the others cut across slices.")
    fig.suptitle(f"IEU 3D cylindrical shear, member {member} t={t}: {head}\nValue scale shared per quantity (truth), |err| scale shared per quantity "
                 f"(p99.5 over all methods and planes); % in titles = rel-L1 on that slice.\n{sub}", fontsize=8.5)
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.04, wspace=0.02, hspace=0.02)
    fig.savefig(args.out, dpi=args.dpi); plt.close(fig)
    print("wrote", args.out)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("sanity")
    a.add_argument("--ctx-ckpt", required=True); a.add_argument("--tok-ckpt", required=True)
    a.add_argument("--t", type=int, default=20)
    a.add_argument("--atol", type=float, default=1e-4)
    a.add_argument("--ref-out", required=True, help="scratch dir for the reference scripts' side outputs")
    a.add_argument("--out", default=None)
    b = sp.add_parser("slices")
    b.add_argument("--npz", required=True); b.add_argument("--out", required=True)
    b.add_argument("--slice-axes", nargs="+", default=["z", "x"])
    b.add_argument("--index", type=int, default=None, help="slice index (default: middle)")
    b.add_argument("--names", nargs="+", default=None, help="short panel names, one per reconstruction column")
    b.add_argument("--tok-axis", default="z", help="axis the 2D models sliced along (for the caption)")
    b.add_argument("--dpi", type=int, default=130)
    b.add_argument("--zoom", type=int, default=0, help="crop each plane to a zoom x zoom window (max truth |omega|)")
    b.add_argument("--caption", default=None, help="replace the first caption line (after 'member m t=t:')")
    args = ap.parse_args()
    if args.cmd == "sanity":
        sys.exit(0 if sanity(args) else 1)
    slice_figure(args)


if __name__ == "__main__":
    main()
