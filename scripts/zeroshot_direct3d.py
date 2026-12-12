#!/usr/bin/env python
"""Zero-shot DIRECT 3D use of the 2D RiemannCurved patch tokenizers on 3D volumes (NOT slice by slice).

The 2D models (CtxDec_riemann_p4_ftenc: fine-tuned encoder + token mixer + partition-of-unity
decoder; PatchTok_riemann_p4: the original patch-local tokenizer) were trained on z-scored
128^2 RiemannCurved fields cut into 4x4-pixel leaves, positions padded with z = 0. Every
geometric input is a 3-vector, so they run mechanically on genuine 3D leaves; here a 64^3
volume is cut into 2^3 voxel leaves (32^3 = 32,768 tokens per field x 23.08 bits, bit-matched
with the conv 2x tokenizer and the shear-trained patch GNN).

What is out of distribution in 3D (z was 0 for every training input):
  encoder   point positions (+-0.5, +-0.5, +-0.5): z != 0 and in-plane +-0.5 (training saw only
            +-0.25, +-0.75); 8 points per leaf (16 in training); point-pair edge offsets with z.
  mixer     edge offsets rel = (c_j - c_i)/h_i with z components; the interior 3D graph is the
            6 face + 12 edge neighbours (degree 18) instead of the 2D rings at 1, sqrt 2, 2
            (degree 12, offsets up to 4 h); node feature log(count) = log 8 (always log 16 in
            training). log h is matched by the frame (dx_for: h = 1/64 as in training).
  decoder   PoU / field coordinates u with u_z != 0. At 2^3 leaves and overlap 0.5 a voxel
            centre sits at |u| = 1.5 = (1 + overlap) in every neighbour, i.e. exactly on the
            expanded boundary, so the PoU blend is INACTIVE at voxel centres: the grid values
            are the own leaf's field f_j(u) conditioned on the mixer context (checked in sanity).

Subcommands
  geomcheck  (CPU) region_patches.knn_edges / pou_pairs on 3D centres vs brute force; carve vs
             eval_patch_gnn_ae.carve; u_own == grid_cell_centers.
  sanity     (a) 3D carve/assemble + shear GNN == eval_patch_gnn_ae.gnn_recon
             (b) context model, mixer off, overlap 0 == per-leaf decode of the same tokens
                 (+ mixer on; + the real overlap 0.5, where the PoU is inactive at voxel centres)
             (c) continuity across 3D leaf faces along lines in x, y and z
             (d) is scripts/zeroshot_slice2d.py sanity (run separately).
  eval       per-field rel-L1 table (sample member/time and the 8 shear test members x t {0,2,4}),
             component diagnostics (mixer off, log-count spoofed, block-mean oracle), a model-agnostic
             sub-leaf decomposition (leaf-mean vs within-leaf error, within-leaf gain / correlation,
             per-axis within-leaf gradient correlation) and per-axis gradient / seam errors.
  control    RiemannCurved control on the SAME 2D data: {2D, z-extruded 3D with 1 leaf layer, with 4
             layers} x {4, 2}-pixel leaves. 1 layer isolates the z-coordinates (graph and leaf values are
             the 2D ones); 4 layers add the 3D leaf graph (mixer) while the data stays 2D.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ariadne.dataloader.region_patches import (collate, grid_leaves, knn_edges, leaves_geometry,   # noqa: E402
                                                 patch_positions, pou_pairs, to_device, with_values)
from ariadne.dataloader.region_patches_3d import (H_TRAIN_RIEMANN, dx_for, grid_leaves_3d,         # noqa: E402
                                                    patch_positions_3d, volume_geometry)
from ariadne.dataloader.synthetic_fields import grid_cell_centers                                  # noqa: E402
from ariadne.model.patch_context_decoder import load_context_model                                 # noqa: E402
from ariadne.model.patch_gnn_ae import PatchGNNTokenizer                                           # noqa: E402

FIELDS = ("u", "v", "w")
AE = "/path/to/home/ariadne/AE"
CTX_CKPT = f"{AE}/CtxDec_riemann_p4_ftenc/ckpt.pt"
TOK_CKPT = f"{AE}/PatchTok_riemann_p4/ckpt.pt"
SHEAR_TOK = f"{AE}/PatchTok_shear_p2_learned/ckpt.pt"
CONV_CFG = "ariadne/configs/model_ae_phaedra_3d_2x_ieushear.yaml"
CONV_CKPT = f"{AE}/Phaedra_IEUShear_2x/checkpoints/ariadne_IEUShear_2x_79750"
DATA = "ariadne/configs/data_3d_ieu_shear.yaml"


def load_tok(path, dev):
    ck = torch.load(path, map_location=dev, weights_only=False)
    m = PatchGNNTokenizer(**ck["config"]["tok_kw"]).to(dev)
    m.load_state_dict(ck["model"]); m.eval()
    return m


# ──────────────────────────────────────────────────────────────────────────────
# Grid geometry, 2D or 3D
# ──────────────────────────────────────────────────────────────────────────────
def grid_geometry(shape, p, dx, overlap, knn, workers=4):
    """(H, W) -> 2D p x p leaves (region_patches.grid_leaves, positions (c_i, c_j, 0));
    (D, H, W) -> 3D p^3 leaves (region_patches_3d). -> (leaves, geometry dict)."""
    if len(shape) == 3:
        return volume_geometry(shape, p, dx, overlap, knn, workers=workers)
    H, W = shape
    if H % p or W % p:
        raise ValueError(f"field {shape} not divisible into {p}x{p} leaves")
    gl = grid_leaves(H // p, W // p, p, dx)
    L = len(gl.centers)
    pos = np.broadcast_to(patch_positions(p), (L, p * p, 3))
    geo = leaves_geometry(pos, np.ones((L, p * p), bool), gl.carve, gl.centers, gl.halves, gl.levels, gl.counts,
                          gl.points, overlap, knn, workers=workers)
    return gl, geo


class CtxGrid:
    """Context model (tokens from its fine-tuned encoder; mixer + PoU decode) on whole grid fields,
    p^dim leaves in the frame whose leaf half-size equals the training one (h = 1/64)."""

    def __init__(self, ckpt, dev, p, knn=None, overlap=None, pair_chunk=262144, max_leaves=32768, h=H_TRAIN_RIEMANN):
        ck = torch.load(ckpt, map_location=dev, weights_only=False)
        self.model = load_context_model(ckpt, dev)
        self.knn = int(knn or ck["config"]["args"]["knn"])
        self.overlap = float(self.model.dec.overlap if overlap is None else overlap)
        self.p, self.dx, self.dev = int(p), dx_for(p, h), dev
        self.pair_chunk, self.max_leaves, self._geo = pair_chunk, max_leaves, {}
        self.bits = float(self.model.tok.bits_per_site)
        self.last = None

    def geometry(self, shape):
        key = tuple(shape)
        if key not in self._geo:
            self._geo[key] = grid_geometry(key, self.p, self.dx, self.overlap, self.knn)
        return self._geo[key]

    def ntok(self, shape):
        return int(np.prod(shape)) // self.p ** len(shape)

    @torch.no_grad()
    def __call__(self, F, use_mixer=True, logn=None, keep=False):
        """F (B, *shape) z-scored -> (B, *shape) z-scored reconstruction. logn: override the node
        feature log(point count) (diagnostic); keep: store tokens / per-leaf stats in self.last."""
        F = np.asarray(F, np.float32)
        B, shape = F.shape[0], F.shape[1:]
        gl, geo = self.geometry(shape)
        L, qg = len(gl.centers), geo["q_gidx"]
        out = np.empty((B, int(np.prod(shape))), np.float32)
        step = max(1, self.max_leaves // L)
        dec, ov0 = self.model.dec, self.model.dec.overlap
        dec.overlap = self.overlap
        kept = []
        try:
            for s in range(0, B, step):
                Fs = F[s:s + step]
                b = to_device(collate([with_values(geo, gl.carve, Fs[k].ravel()) for k in range(len(Fs))]), self.dev)
                if logn is not None:
                    b["leaf_logn"] = torch.full_like(b["leaf_logn"], float(logn))
                z, mi, ai = self.model.tokens(b["leaf_pos"], b["leaf_val"], b["leaf_mask"])
                r = self.model.decode(z, b, use_mixer=use_mixer, chunk=self.pair_chunk).float().cpu().numpy()
                out[s:s + step][:, qg] = r.reshape(len(Fs), -1)
                if keep:
                    m0, s0 = self.model.tok.head_m(z)[:, 0], self.model.tok.head_s(z)[:, 0]
                    c, m, sg = dec.leaf_context(z, m0, s0, b["leaf_logh"], b["leaf_logn"], b["e_src"], b["e_dst"],
                                                b["e_rel"], b["e_logr"], use_mixer=use_mixer)
                    kept.append(dict(z=z, mi=mi, ai=ai, c=c, m=m, s=sg, b=b))
        finally:
            dec.overlap = ov0
        if keep:
            self.last = kept
        return out.reshape((B,) + tuple(shape))


class TokGrid:
    """Patch-local tokenizer (encode -> FSQ -> own-leaf decode) on whole grid fields, p^dim leaves,
    leaves carved by the grid_geometry carve (3D: region_patches_3d.grid_leaves_3d)."""

    def __init__(self, ckpt_or_model, dev, p, chunk=32768):
        self.tok = load_tok(ckpt_or_model, dev) if isinstance(ckpt_or_model, str) else ckpt_or_model
        self.p, self.dev, self.chunk = int(p), dev, chunk
        self.bits = float(self.tok.bits_per_site)
        self._c = {}
        self.last = None

    def leaves(self, shape):
        key = tuple(shape)
        if key not in self._c:
            p = self.p
            if len(key) == 3:
                gl = grid_leaves_3d(key[0] // p, key[1] // p, key[2] // p, p, 1.0)
                pos = patch_positions_3d(p)
            else:
                gl = grid_leaves(key[0] // p, key[1] // p, p, 1.0)
                pos = patch_positions(p)
            self._c[key] = (gl.carve, torch.from_numpy(pos).to(self.dev))
        return self._c[key]

    def ntok(self, shape):
        return int(np.prod(shape)) // self.p ** len(shape)

    @torch.no_grad()
    def __call__(self, F, keep=False):
        F = np.asarray(F, np.float32)
        B, shape = F.shape[0], F.shape[1:]
        carve, pos0 = self.leaves(shape)
        out = np.empty((B, int(np.prod(shape))), np.float32)
        kept = []
        chunk = min(self.chunk, max(1, (1 << 22) // carve.shape[1] ** 2))     # dense (B, n, n, d) encoder
        for k in range(B):
            v = torch.from_numpy(F[k].ravel()[carve]).to(self.dev)
            R, M, S, MT, ST = [], [], [], [], []
            for s0 in range(0, len(v), chunk):
                vb = v[s0:s0 + chunk]
                rec, enc, heads = self.tok(pos0.expand(len(vb), -1, -1), vb, torch.ones_like(vb, dtype=torch.bool))
                R.append(rec.float().cpu().numpy())
                if keep:
                    M.append(heads[0][:, 0]); S.append(heads[1][:, 0]); MT.append(enc["mean"][:, 0]); ST.append(enc["logstd"][:, 0])
            out[k][carve] = np.concatenate(R)
            if keep:
                kept.append(dict(m=torch.cat(M), s=torch.cat(S), m_true=torch.cat(MT), s_true=torch.cat(ST)))
        if keep:
            self.last = kept
        return out.reshape((B,) + tuple(shape))


# ──────────────────────────────────────────────────────────────────────────────
# render_quadlook_gnn column kinds
# ──────────────────────────────────────────────────────────────────────────────
def make_column(parts, dev):
    """Columns added for the zero-shot study (spec = parts joined by '::'):
      LABEL::tok::CKPT::PATCH                    PatchGNNTokenizer, quantized, patch-local
                                                 (eval_patch_gnn_ae.gnn_recon)
      LABEL::ctx3d::CKPT::PATCH[::nomix]         context model, DIRECT 3D p^3 leaves (CtxGrid)
      LABEL::slice2d::ctx2d|tok2d::CKPT::AXIS    2D model slice by slice (zeroshot_slice2d.slice_column)
    -> (fn, ntok): fn(vn (D,H,W) z-scored) -> z-scored reconstruction; ntok(shape) -> tokens per field."""
    kind = parts[1]
    if kind == "tok":
        from scripts.eval_patch_gnn_ae import gnn_recon
        tok, p = load_tok(parts[2], dev), int(parts[3])
        return (lambda vn: gnn_recon(tok, vn, p, dev)), (lambda shape: int(np.prod(shape)) // p ** 3)
    if kind == "ctx3d":
        cg = CtxGrid(parts[2], dev, int(parts[3]))
        mix = not (len(parts) > 4 and parts[4] == "nomix")
        return (lambda vn: cg(vn[None], use_mixer=mix)[0]), cg.ntok
    if kind == "slice2d":
        from scripts.zeroshot_slice2d import slice_column
        fn, ntok, _ = slice_column(parts[2], parts[3], parts[4], dev)
        return fn, ntok
    raise ValueError(f"unknown column kind {kind!r}")


# ──────────────────────────────────────────────────────────────────────────────
# geomcheck (CPU)
# ──────────────────────────────────────────────────────────────────────────────
def geomcheck(args):
    from scripts.eval_patch_gnn_ae import carve
    lines = []
    N, p = args.n, 2
    dx = dx_for(p)
    t0 = time.time()
    gl, geo = volume_geometry((N, N, N), p, dx, 0.5, 12, workers=4)
    L = len(gl.centers)
    lines.append(f"volume {N}^3, {p}^3 leaves: {L} leaves, h = {gl.halves[0]:.6f} (training h {H_TRAIN_RIEMANN:.6f}), "
                 f"geometry built in {time.time() - t0:.1f} s")
    # carve == eval_patch_gnn_ae.carve
    ref, grid = carve(np.arange(N ** 3).reshape(N, N, N), p)
    ok_carve = bool(np.array_equal(ref, gl.carve))
    ok_pos = bool(np.array_equal(geo["leaf_pos"][0], grid_cell_centers(p).numpy()))
    lines.append(f"carve == eval_patch_gnn_ae.carve: {ok_carve};  leaf_pos == grid_cell_centers({p}): {ok_pos}")
    # kNN: degree histogram + brute force on a random subset
    src, dst, rel, logr = geo["e_src"], geo["e_dst"], geo["e_rel"], geo["e_logr"]
    deg = np.bincount(dst, minlength=L)
    inner = (gl.bi > 0) & (gl.bi < gl.grid[0] - 1) & (gl.bj > 0) & (gl.bj < gl.grid[1] - 1) & (gl.bk > 0) & (gl.bk < gl.grid[2] - 1)
    hist = dict(zip(*[x.tolist() for x in np.unique(deg, return_counts=True)]))
    lines.append(f"kNN (k=12, ties): degree histogram {hist}; interior degree {sorted(set(deg[inner].tolist()))}")
    ri = rel[np.isin(dst, np.flatnonzero(inner)[:1])]
    lines.append(f"  interior neighbour offsets rel = (c_j - c_i)/h_i of one leaf: "
                 f"{sorted(set(tuple(int(round(x)) for x in r) for r in ri))}")
    rng = np.random.default_rng(0)
    sub = rng.choice(L, args.n_brute, replace=False)
    bad = 0
    for i in sub:
        d = np.linalg.norm(gl.centers - gl.centers[i], axis=1)
        d[i] = np.inf
        kth = np.sort(d)[11]
        want = set(np.flatnonzero(d <= kth * (1 + 1e-9)).tolist())
        got = set(src[dst == i].tolist())
        bad += want != got
    e_ok = np.abs(rel - (gl.centers[src] - gl.centers[dst]) / gl.halves[dst][:, None]).max()
    lines.append(f"  brute-force neighbour sets on {args.n_brute} random leaves: {args.n_brute - bad}/{args.n_brute} equal; "
                 f"max|rel - recomputed| {e_ok:.2e}; logr all 0: {bool(np.all(logr == 0))}")
    ok_knn = bad == 0 and e_ok < 1e-5 and set(deg[inner].tolist()) == {18}
    # PoU at voxel centres (the evaluated points)
    ppv = len(geo["p_pt"]) / geo["n_q"]
    u_own = geo["p_u"][geo["p_own"]]
    slot = geo["q_slot"][geo["p_pt"][geo["p_own"]]]
    ok_u = bool(np.array_equal(u_own, geo["leaf_pos"][0][slot]))
    lines.append(f"PoU at voxel centres, overlap 0.5: {ppv:.4f} candidate leaves per voxel (1 = only the own leaf: the "
                 f"neighbours sit at |u| = 1.5, exactly on their expanded boundary); u_own == encoder slot position: {ok_u}")
    # PoU at random off-grid points vs brute force
    q = rng.uniform(0, N * dx, size=(args.n_brute_pou, 3))
    own = ((np.floor(q[:, 0] / (p * dx)) * gl.grid[1] + np.floor(q[:, 1] / (p * dx))) * gl.grid[2]
           + np.floor(q[:, 2] / (p * dx))).astype(np.int64)
    qi, lj, u, po = pou_pairs(q, gl.centers, gl.halves, gl.levels, 0.5, own=own)
    bad_p = 0
    for a in range(len(q)):
        dd = np.abs(q[a] - gl.centers).max(1) / gl.halves
        want = set(np.flatnonzero(dd < 1.5).tolist()) | {int(own[a])}
        bad_p += want != set(lj[qi == a].tolist())
    u_err = np.abs(u - (q[qi] - gl.centers[lj]) / gl.halves[lj][:, None]).max()
    own_ok = bool(np.all(np.abs(u[po]) <= 1.0 + 1e-6))
    lines.append(f"PoU at {len(q)} random off-grid points, overlap 0.5: candidate sets == brute force for "
                 f"{len(q) - bad_p}/{len(q)}; {len(qi) / len(q):.2f} candidates/point (3D: up to 27); max|u - recomputed| "
                 f"{u_err:.2e}; own leaf has |u|<=1: {own_ok}")
    ok = ok_carve and ok_pos and ok_knn and ok_u and bad_p == 0 and u_err < 1e-5 and own_ok and abs(ppv - 1) < 1e-12
    lines.append(f"GEOMCHECK {'PASSED' if ok else 'FAILED'}")
    txt = "\n".join(lines)
    print(txt, flush=True)
    if args.out:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        (Path(args.out) / "geomcheck_3d.txt").write_text(txt + "\n")
    return ok


# ──────────────────────────────────────────────────────────────────────────────
# Data
# ──────────────────────────────────────────────────────────────────────────────
class Shear:
    def __init__(self, data=DATA):
        self.d = OmegaConf.load(data)
        self.path = str(self.d.path)

    def stat(self, f):
        return float(self.d.means[f]), float(self.d.stds[f]) + 1e-6      # = render_quadlook_gnn / eval_patch_gnn_ae

    def read(self, member, t):
        with h5py.File(self.path, "r", swmr=True) as h:
            return np.stack([h[f][member, t].astype(np.float32) for f in FIELDS])

    def norm(self, raw):
        return np.stack([((raw[i] - self.stat(f)[0]) / self.stat(f)[1]).astype(np.float32) for i, f in enumerate(FIELDS)])

    def denorm(self, rn):
        return np.stack([rn[i] * self.stat(f)[1] + self.stat(f)[0] for i, f in enumerate(FIELDS)]).astype(np.float32)

    def test_members(self, n):
        from ariadne.dataloader.dataloader import _split_members, _split_members_contiguous
        with h5py.File(self.path, "r", swmr=True) as h:
            n_mem = h[FIELDS[0]].shape[0]
        d = self.d
        if str(getattr(d, "split_mode", "random")).lower() == "contiguous":
            tr, _, te = _split_members_contiguous(n_mem, int(d.n_train_members))
        else:
            tr, _, te = _split_members(n_mem, float(d.val_frac), float(d.test_frac), int(getattr(d, "seed", 0)))
        return [int(m) for m in te[:n]], set(int(m) for m in tr)


# ──────────────────────────────────────────────────────────────────────────────
# sanity (a)-(c)
# ──────────────────────────────────────────────────────────────────────────────
def per_leaf_decode(dec, c, m, s, pos):
    """The context decoder's own-leaf term f_j(u) = m_j + exp(s_j) shape(c_j, u) evaluated per leaf on
    a (L, n, 3) batch of positions, written out as PatchDecoder's batched forward (independent of the
    flat (point, leaf) pair path used by ContextDecoder.point_values)."""
    import torch.nn.functional as Fn
    f = dec.field
    L = c.shape[0]
    h = f.inp(f.pe(pos)) + f.lat(c)[:, None, :]
    g = f.film(c).view(L, f.n_layers, 2, f.width)
    for i, lin in enumerate(f.layers):
        h = h + Fn.gelu(lin(h) * (1 + g[:, i, 0, None, :]) + g[:, i, 1, None, :])
    return m[:, None] + s.exp()[:, None] * f.out(h).squeeze(-1)


@torch.no_grad()
def sanity(args):
    from scripts.eval_patch_gnn_ae import assemble, gnn_recon
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    sh = Shear(args.data)
    raw = sh.read(args.member, args.t)
    vn = sh.norm(raw)
    p = 2
    lines, ok = [f"IEU shear member {args.member} t={args.t}, 64^3, 2^3 leaves (32,768 per field)"], True

    # (a) 3D carve/assemble + shear-trained GNN vs eval_patch_gnn_ae.gnn_recon
    tg = TokGrid(args.shear_tok, dev, p)
    for i, f in enumerate(FIELDS):
        mine = tg(vn[i][None])[0]
        ref = gnn_recon(tg.tok, vn[i], p, dev)
        d = np.abs(mine - ref).max()
        good = d <= 1e-5
        ok &= good
        lines.append(f"(a) {f}: TokGrid (region_patches_3d carve) vs eval_patch_gnn_ae.gnn_recon: max|diff| {d:.2e} (z units)"
                     f"  -> {'OK' if good else 'MISMATCH'}")

    # (b) context model: overlap 0, mixer off == per-leaf decode of the same tokens
    ctx0 = CtxGrid(args.ctx_ckpt, dev, p, overlap=0.0)
    ctxr = CtxGrid(args.ctx_ckpt, dev, p)                      # real overlap (0.5)
    dec = ctx0.model.dec
    pos = torch.from_numpy(patch_positions_3d(p)).to(dev)
    for i, f in enumerate(FIELDS[:1] if args.quick else FIELDS):
        for mix in (False, True):
            r0 = ctx0(vn[i][None], use_mixer=mix, keep=True)[0]
            k = ctx0.last[0]
            L = k["z"].shape[0]
            pl = per_leaf_decode(dec, k["c"], k["m"], k["s"], pos.expand(L, -1, -1)).float().cpu().numpy()
            ref = assemble(pl, (32, 32, 32), p)
            d = np.abs(r0 - ref).max()
            good = d <= 1e-4
            ok &= good
            lines.append(f"(b) {f}: context decode, overlap 0, mixer {'on ' if mix else 'off'} vs per-leaf own decode "
                         f"(same tokens, eval_patch_gnn_ae.assemble): max|diff| {d:.2e}  -> {'OK' if good else 'MISMATCH'}")
            if mix:
                rr = ctxr(vn[i][None], use_mixer=True)[0]
                d2 = np.abs(rr - ref).max()
                lines.append(f"    {f}: the REAL model (overlap {ctxr.overlap}) vs the same per-leaf decode: max|diff| {d2:.2e}"
                             f" (PoU inactive at voxel centres for 2^3 leaves)")
                tok_same = bool(torch.equal(k["mi"], ctxr.model.tokens(k["b"]["leaf_pos"], k["b"]["leaf_val"],
                                                                        k["b"]["leaf_mask"])[1]))
                lines.append(f"    tokens identical across the two decodes: {tok_same}")

    # (c) continuity across 3D leaf faces along lines in x, y, z
    f, i = "u", 0
    mu, sd = sh.stat(f)
    ctxr(vn[i][None], keep=True)
    k = ctxr.last[0]
    gl, geo = ctxr.geometry(vn[i].shape)
    dx = ctxr.dx
    base = np.array([30.4, 20.3, 33.7])                     # voxel units; lines at non-grid offsets
    fig, axs = plt.subplots(3, 1, figsize=(11, 9))
    for a, name in enumerate("xyz"):
        xs = np.linspace(23.0, 33.0, 2001)[:-1]
        xb = np.arange(24.0, 33.0, 2.0)
        eps = 1e-6
        tq = np.concatenate([xs, xb - eps, xb + eps])
        qv = np.repeat(base[None], len(tq), 0)
        qv[:, a] = tq
        q = qv * dx
        bidx = np.floor(qv / p).astype(np.int64)
        own = (bidx[:, 0] * gl.grid[1] + bidx[:, 1]) * gl.grid[2] + bidx[:, 2]
        pp, pl_, pu, po = pou_pairs(q, gl.centers, gl.halves, gl.levels, ctxr.overlap, own=own)
        bq = {kk: k["b"][kk] for kk in ("leaf_logh", "leaf_logn", "e_src", "e_dst", "e_rel", "e_logr")}
        bq.update(to_device({"p_pt": torch.from_numpy(pp), "p_leaf": torch.from_numpy(pl_),
                             "p_u": torch.from_numpy(pu), "p_own": torch.from_numpy(po)}, dev))
        bq["n_q"] = torch.tensor(len(tq))
        v = ctxr.model.decode(k["z"], bq).float().cpu().numpy() * sd + mu
        # own-leaf term only (what the voxel centres get): drop the other candidates
        sel = torch.from_numpy(po).to(dev)
        vo = ctxr.model.dec.point_values(k["c"], k["m"], k["s"], torch.from_numpy(pp).to(dev)[sel], torch.from_numpy(pl_).to(dev)[sel],
                              torch.from_numpy(pu).to(dev)[sel], sel[sel], len(tq)).float().cpu().numpy() * sd + mu
        n, nb = len(xs), len(xb)
        jc = np.abs(v[n + nb:] - v[n:n + nb])
        jo = np.abs(vo[n + nb:] - vo[n:n + nb])
        step = np.abs(np.diff(v[:n])).max()
        good = jc.max() <= 1e-4                          # physical units (u std 0.67)
        ok &= bool(good)
        lines.append(f"(c) {f} line along {name} through ({', '.join(f'{b:g}' for b in base)}) voxels "
                     f"[{xs[0]:g}, {xs[-1] + (xs[1] - xs[0]):g}): jumps at the leaf faces {xb.tolist()} (+/- {eps:g} vox): "
                     f"context max {jc.max():.2e}, own-leaf-only max {jo.max():.3f} (largest context step between samples "
                     f"0.005 vox apart {step:.4f}); {len(pp) / len(tq):.2f} candidates/point  -> {'OK' if good else 'JUMP'}")
        ax = axs[a]
        idx = [int(np.floor(b)) for b in base]
        vox = np.arange(23, 33)
        tv = []
        for x in vox:
            ii = list(idx); ii[a] = x
            tv.append(raw[i][tuple(ii)])
        ax.plot(vox + 0.5, tv, "ko", ms=5, label=f"truth at voxel centres (nearest voxel row)")
        ax.plot(xs, vo[:n], "-", color="tab:red", lw=1.2, label="own-leaf term only (= value at voxel centres)")
        ax.plot(xs, v[:n], "-", color="tab:blue", lw=1.6, label="context decoder, PoU (overlap 0.5)")
        for x in xb:
            ax.axvline(x, color="0.6", ls=":", lw=1)
        ax.set_ylabel(f"u along {name}")
        ax.set_title(f"line along {name} (other coords {', '.join(f'{b:g}' for j, b in enumerate(base) if j != a)} vox): "
                     f"jump at faces: PoU {jc.max():.1e}, own-leaf {jo.max():.3f}", fontsize=9)
        if a == 0:
            ax.legend(fontsize=7)
    axs[-1].set_xlabel("voxel coordinate; dotted = 2^3 leaf faces")
    fig.suptitle(f"Direct-3D context decoder (Riemann ctx+ft, zero-shot) on shear member {args.member} t={args.t}: continuity "
                 f"across leaf faces", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "continuity_3d.png", dpi=120); plt.close(fig)
    lines.append(f"SANITY (a)-(c) {'PASSED' if ok else 'FAILED'}")
    txt = "\n".join(lines)
    print("\n" + txt, flush=True)
    (out / "sanity_direct3d.txt").write_text(txt + "\n")
    return ok


# ──────────────────────────────────────────────────────────────────────────────
# eval
# ──────────────────────────────────────────────────────────────────────────────
def block_mean(vol, p):
    D, H, W = vol.shape
    b = vol.reshape(D // p, p, H // p, p, W // p, p).mean((1, 3, 5))
    return np.repeat(np.repeat(np.repeat(b, p, 0), p, 1), p, 2)


def axis_errors(rec, truth, blocks):
    """Per axis: gradient error G = mean|d_rec - d_true| / mean|d_true| over adjacent voxels, and the seam
    ratio J = mean|d_rec - d_true| across block faces / within blocks (blocks[a] = block length along a;
    1 = every difference crosses a block face -> J = nan)."""
    out = {}
    for a, name in enumerate("xyz"):
        dr, dt = np.diff(rec, axis=a), np.diff(truth, axis=a)
        e = np.abs(dr - dt)
        G = e.mean() / np.abs(dt).mean()
        pb = blocks[a]
        if pb > 1:
            cross = (np.arange(rec.shape[a] - 1) % pb) == pb - 1
            sl = [slice(None)] * 3; sw = [slice(None)] * 3
            sl[a] = cross; sw[a] = ~cross
            J = e[tuple(sl)].mean() / e[tuple(sw)].mean()
        else:
            J = float("nan")
        out[name] = (float(G), float(J))
    return out


def detail_stats(rec, truth, block, act_frac=0.05):
    """Model-agnostic decomposition of a reconstruction on an analysis block grid (block = voxels per
    block along each axis; the 2^3 leaves for the shear volume). Arrays (B, *dims) in z units.
      mean_err    sum|leafmean(rec) - leafmean(truth)| over voxels / sum|truth|, %   (error of the block means)
      detail_err  sum|(rec - leafmean(rec)) - (truth - leafmean(truth))| / sum|truth|, %  (sub-leaf error)
      gain        median over active blocks of std_in_block(rec) / std_in_block(truth)
      logg        mean |log(std ratio)| over active blocks
      corr        Pearson corr of the sub-leaf residuals rec - leafmean, truth - leafmean over active blocks
      corr_d, gain_d (per axis)  corr / rms ratio of the adjacent-voxel differences INSIDE a block along that
                  axis (nan where the axis has block length 1 or the truth has no variation along it)
      spur_d      rms(d_rec inside blocks along that axis) / rms(d_true inside blocks along the first axis)
    Active block: std_in_block(truth) > act_frac * std(truth)."""
    rec, truth = np.asarray(rec, np.float64), np.asarray(truth, np.float64)
    B, dims = rec.shape[0], rec.shape[1:]
    nd = len(dims)
    shp = [B]
    for n_, b_ in zip(dims, block):
        shp += [n_ // b_, b_]
    perm = [0] + [1 + 2 * i for i in range(nd)] + [2 + 2 * i for i in range(nd)]

    def blocks(x):
        return x.reshape(shp).transpose(perm).reshape(-1, int(np.prod(block)))
    R, T = blocks(rec), blocks(truth)
    mr, mt = R.mean(1, keepdims=True), T.mean(1, keepdims=True)
    sr, st = R.std(1), T.std(1)
    act = st > act_frac * truth.std()
    den = np.abs(truth).sum()
    rr, tt = (R - mr)[act].ravel(), (T - mt)[act].ravel()
    out = dict(mean_err=100 * np.abs(mr - mt).sum() * R.shape[1] / den,
               detail_err=100 * np.abs((R - mr) - (T - mt)).sum() / den,
               gain=float(np.median(sr[act] / st[act])), logg=float(np.abs(np.log(np.maximum(sr[act], 1e-12) / st[act])).mean()),
               corr=float(np.corrcoef(rr, tt)[0, 1]), frac_active=float(act.mean()))
    ref = None
    for a in range(nd):
        name = "xyz"[a]
        if block[a] < 2:
            out[f"corr_d{name}"] = out[f"gain_d{name}"] = out[f"spur_d{name}"] = float("nan")
            continue
        dr, dt = np.diff(rec, axis=1 + a), np.diff(truth, axis=1 + a)
        inside = (np.arange(dims[a] - 1) % block[a]) != block[a] - 1
        sl = [slice(None)] * (nd + 1); sl[1 + a] = inside
        dr, dt = dr[tuple(sl)].ravel(), dt[tuple(sl)].ravel()
        rt = np.sqrt((dt ** 2).mean())
        ref = rt if ref is None else ref
        out[f"spur_d{name}"] = float(np.sqrt((dr ** 2).mean()) / ref)
        if rt > 1e-12:
            out[f"corr_d{name}"] = float(np.corrcoef(dr, dt)[0, 1]); out[f"gain_d{name}"] = float(np.sqrt((dr ** 2).mean()) / rt)
        else:
            out[f"corr_d{name}"] = out[f"gain_d{name}"] = float("nan")
    return out


def mean_dicts(ds):
    return {k: float(np.nanmean([d[k] for d in ds])) for k in ds[0]}


@torch.no_grad()
def evaluate(args):
    from scripts.eval_patch_gnn_ae import conv_recon, gnn_recon, load_conv
    from scripts.zeroshot_slice2d import slice_column
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    sh = Shear(args.data)
    test_m, train_set = sh.test_members(args.n_test)
    p = 2
    print(f"[eval] sample member {args.member} ({'TRAIN' if args.member in train_set else 'test/val'} split) t={args.t}; "
          f"test members {test_m} x t {args.times}", flush=True)

    task, cm = load_conv(args.conv_cfg, args.conv_ckpt, dev)
    shear_tok = load_tok(args.shear_tok, dev)
    rtok = TokGrid(args.tok_ckpt, dev, p)
    ctx = CtxGrid(args.ctx_ckpt, dev, p)
    slc, _, _ = slice_column("ctx2d", args.ctx_ckpt, "z", dev)
    sll, _, _ = slice_column("tok2d", args.tok_ckpt, "z", dev)
    N3 = 64 ** 3
    # name -> (fn(vn (D,H,W)) -> recon z, tokens/field, block structure for seam metrics, group)
    M = {
        "conv 2x quant (in-domain)": (lambda v: conv_recon(task, cm, v, dev, continuous=False), N3 // 8, (2, 2, 2), "main"),
        "shear GNN 2^3 local (in-domain)": (lambda v: gnn_recon(shear_tok, v, p, dev), N3 // 8, (2, 2, 2), "main"),
        "Riemann local GNN, direct 3D 2^3": (lambda v: rtok(v[None])[0], N3 // 8, (2, 2, 2), "main"),
        "Riemann ctx+ft, direct 3D 2^3": (lambda v: ctx(v[None])[0], N3 // 8, (2, 2, 2), "main"),
        "Riemann ctx+ft, z-slices 4x4": (slc, N3 // 16, (4, 4, 1), "main"),
        "Riemann local GNN, z-slices 4x4": (sll, N3 // 16, (4, 4, 1), "diag"),
        "ctx direct 3D, mixer OFF": (lambda v: ctx(v[None], use_mixer=False)[0], N3 // 8, (2, 2, 2), "diag"),
        "ctx direct 3D, log count := log 16": (lambda v: ctx(v[None], logn=float(np.log(16.0)))[0], N3 // 8, (2, 2, 2), "diag"),
        "oracle: true 2^3 block means (unquantized)": (lambda v: block_mean(v, p), 0, (2, 2, 2), "diag"),
    }
    names = list(M)

    def run(raw, keep_sample=False):
        vn = sh.norm(raw)
        recs = {}
        for nm, (fn, _, _, _) in M.items():
            recs[nm] = sh.denorm(np.stack([fn(vn[i]) for i in range(3)]))
        extra = {}
        if keep_sample:
            # sub-leaf decomposition on the 2^3 leaf grid, z units, averaged over u, v, w
            extra["detail"] = {nm: mean_dicts([detail_stats(sh.norm(r)[i][None], vn[i][None], (2, 2, 2))
                                               for i in range(3)]) for nm, r in recs.items()}
        return recs, extra

    def rel(rec, raw):
        per = [100 * np.abs(rec[i] - raw[i]).sum() / np.abs(raw[i]).sum() for i in range(3)]
        return per + [float(np.mean(per)), 100 * np.abs(rec - raw).sum() / np.abs(raw).sum()]

    res = {"sample": {}, "test": {}}
    # sample
    raw = sh.read(args.member, args.t)
    recs, extra = run(raw, keep_sample=True)
    for nm, r in recs.items():
        blocks = M[nm][2] if nm in M else (2, 2, 2)
        res["sample"][nm] = dict(rel=rel(r, raw), ntok=(M[nm][1] if nm in M else 0),
                                 axis_u=axis_errors(r[0], raw[0], blocks))
    res["detail"] = extra["detail"]
    np.savez_compressed(out / f"recons_m{args.member}_t{args.t}.npz", truth=raw,
                        rec=np.stack([recs[nm] for nm in names]), labels=np.array(names))
    # test members
    acc = {nm: np.zeros((3, 2)) for nm in names}
    t0 = time.time()
    for mem in test_m:
        for t in args.times:
            raw = sh.read(mem, t)
            recs, _ = run(raw)
            for nm in names:
                for i in range(3):
                    acc[nm][i] += (np.abs(recs[nm][i] - raw[i]).sum(), np.abs(raw[i]).sum())
        print(f"  member {mem} done ({time.time() - t0:.0f} s)", flush=True)
    for nm in names:
        per = [100 * acc[nm][i, 0] / acc[nm][i, 1] for i in range(3)]
        res["test"][nm] = dict(rel=per + [float(np.mean(per)), 100 * acc[nm][:, 0].sum() / acc[nm][:, 1].sum()],
                               ntok=M[nm][1])

    # print
    w = 46
    hdr = f"{'method':{w}s}{'tok/field':>10s}{'u':>8s}{'v':>8s}{'w':>8s}{'mean':>8s}{'pooled':>8s}"
    lines = [f"rel-L1 % (physical units, sum|err|/sum|truth| per field; mean = average of u,v,w; pooled = over u,v,w "
             f"as eval_patch_gnn_ae)", "",
             f"== sample: member {args.member} t={args.t} ({'TRAIN' if args.member in train_set else 'held-out'} member)", hdr]
    for nm, r in res["sample"].items():
        a = r["rel"]
        lines.append(f"{nm:{w}s}{r['ntok']:>10,d}" + "".join(f"{x:8.2f}" for x in a))
    lines += ["", f"== {len(test_m)} shear test members x t {args.times} (pooled over members x times)", hdr]
    for nm, r in res["test"].items():
        a = r["rel"]
        lines.append(f"{nm:{w}s}{r['ntok']:>10,d}" + "".join(f"{x:8.2f}" for x in a))
    lines += ["", "== sub-leaf decomposition on the sample (2^3 leaf grid for every method; z units; mean over u, v, w)",
              "   mean%/detail% = error of the leaf means / of the within-leaf residual, as % of sum|truth| (z units);",
              "   gain = median within-leaf std ratio rec/truth; |log g| = mean |log| of it; corr = within-leaf residual",
              "   correlation; c_dx.. = corr of adjacent-voxel differences INSIDE leaves along x, y, z; g_dx.. their rms ratio",
              f"{'method':{w}s}{'mean%':>7s}{'detail%':>8s}{'gain':>6s}{'|log g|':>8s}{'corr':>6s}"
              + "".join(f"{'c_d' + a:>6s}" for a in "xyz") + "".join(f"{'g_d' + a:>6s}" for a in "xyz")]
    for nm, d in res["detail"].items():
        lines.append(f"{nm:{w}s}{d['mean_err']:7.2f}{d['detail_err']:8.2f}{d['gain']:6.2f}{d['logg']:8.2f}{d['corr']:6.2f}"
                     + "".join(f"{d['corr_d' + a]:6.2f}" for a in "xyz") + "".join(f"{d['gain_d' + a]:6.2f}" for a in "xyz"))
    lines += ["", "== u on the sample, per axis: gradient error G = mean|d_rec - d_true|/mean|d_true| (adjacent voxels) and "
              "seam ratio J = that error across block faces / within blocks (blocks 2^3; z-slices 4x4x1: J_z n/a)",
              f"{'method':{w}s}" + "".join(f"{'G_' + a:>8s}" for a in "xyz") + "".join(f"{'J_' + a:>8s}" for a in "xyz")]
    for nm, r in res["sample"].items():
        ax = r["axis_u"]
        lines.append(f"{nm:{w}s}" + "".join(f"{ax[a][0]:8.3f}" for a in "xyz") + "".join(f"{ax[a][1]:8.3f}" for a in "xyz"))
    txt = "\n".join(lines)
    print("\n" + txt, flush=True)
    (out / "table_direct3d.txt").write_text(txt + "\n")
    (out / "table_direct3d.json").write_text(json.dumps(res, indent=1, default=float))


# ──────────────────────────────────────────────────────────────────────────────
# control: RiemannCurved factorial {2D, z-extruded 3D} x {4, 2}-pixel leaves
# ──────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def control(args):
    """Same 2D Riemann data in every setting; see the table header written below."""
    import scripts.eval_context_decoder as ecd
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    fields = list(ecd.p2d.CRP_VARS)
    members = np.linspace(ecd.RIEMANN_TEST0, 9999, args.n_riemann).round().astype(int)
    t = args.t
    ctxs = {pp: CtxGrid(args.ctx_ckpt, dev, pp, max_leaves=16384) for pp in (4, 2)}
    toks = {pp: TokGrid(args.tok_ckpt, dev, pp) for pp in (4, 2)}
    # (name, leaf size p, extrusion depth: 0 = genuine 2D)
    cfgs = [("2D, 4x4 leaves (training setting)", 4, 0),
            ("3D z-extruded x4, 4^3 leaves, 1 layer", 4, 4),
            ("3D z-extruded x16, 4^3 leaves, 4 layers", 4, 16),
            ("2D, 2x2 leaves", 2, 0),
            ("3D z-extruded x2, 2^3 leaves, 1 layer", 2, 2),
            ("3D z-extruded x8, 2^3 leaves, 4 layers", 2, 8)]
    meths = ["ctx+ft", "ctx+ft mixer OFF", "ctx+ft log count := log 16", "local GNN"]
    acc = {(c[0], m, f): [0.0, 0.0] for c in cfgs for m in meths for f in fields}
    det = {(c[0], m): [] for c in cfgs for m in meths}
    t0 = time.time()
    with h5py.File(ecd.RIEMANN_PATH, "r") as h:
        for f in fields:
            m_, s_ = ecd.p2d.CRP_STATS_TOKENIZE[f]
            G = np.stack([h[f][mm, t] for mm in members]).astype(np.float32)
            Gz = (G - m_) / s_
            for name, pp, ext in cfgs:
                X = Gz if ext == 0 else np.repeat(Gz[..., None], ext, axis=-1)      # (B, 128, 128[, ext])
                Gt = G if ext == 0 else np.repeat(G[..., None], ext, axis=-1)
                c = ctxs[pp]
                outs = {"ctx+ft": c(X), "ctx+ft mixer OFF": c(X, use_mixer=False),
                        "ctx+ft log count := log 16": c(X, logn=float(np.log(16.0))), "local GNN": toks[pp](X)}
                for m, Rz in outs.items():
                    R = Rz * s_ + m_
                    acc[(name, m, f)][0] += np.abs(R.astype(np.float64) - Gt).sum()
                    acc[(name, m, f)][1] += np.abs(Gt.astype(np.float64)).sum()
                    det[(name, m)].append(detail_stats(Rz, X, (pp,) * (X.ndim - 1)))
            print(f"  {f} done ({time.time() - t0:.0f} s)", flush=True)
    w = 42
    lines = [f"RiemannCurved control: {len(members)} test members x t={t} x {fields}; rel-L1 % (physical) pooled per field, "
             "mean over fields.",
             "Same 2D data in every row. '3D z-extruded xD' = each 128^2 field repeated D times along a third axis (constant",
             "in z) and cut into p^3 leaves. With 1 leaf layer the leaf graph and every leaf's values/statistics are exactly",
             "the 2D ones, so ONLY the z-coordinates (encoder positions, decoder u_z) and the point count change. With 4 layers",
             "the leaf graph becomes 3D as in the shear volume (z-offset edges; 2^3: interior degree 18), data still 2D.",
             "tokens/field: 4x4 -> 1024, 4^3 x D -> 1024 D/4, 2x2 -> 4096, 2^3 x D -> 4096 D/2 (redundant copies when D > p).",
             "", f"{'setting':{w}s}" + "".join(f"{m:>28s}" for m in meths)]
    res = {}
    for name, pp, ext in cfgs:
        row = []
        for m in meths:
            per = {f: 100 * acc[(name, m, f)][0] / acc[(name, m, f)][1] for f in fields}
            per["mean"] = float(np.mean([per[f] for f in fields]))
            res.setdefault(name, {})[m] = dict(rel=per, detail=mean_dicts(det[(name, m)]))
            row.append(per["mean"])
        lines.append(f"{name:{w}s}" + "".join(f"{x:28.2f}" for x in row))
    lines += ["", "sub-leaf decomposition (own leaf grid, z units, mean over fields): detail% = within-leaf error as % of "
              "sum|truth|; corr = within-leaf residual correlation; gain = median within-leaf std ratio; spur_dz = rms of "
              "the reconstruction's within-leaf z-differences / rms of the truth's within-leaf x-differences (truth has "
              "NONE along z, so this is spurious z-structure)",
              f"{'setting':{w}s}{'method':>28s}{'detail%':>9s}{'corr':>7s}{'gain':>7s}{'spur_dz':>9s}"]
    for name, pp, ext in cfgs:
        for m in meths:
            d = res[name][m]["detail"]
            lines.append(f"{name:{w}s}{m:>28s}{d['detail_err']:9.2f}{d['corr']:7.3f}{d['gain']:7.2f}"
                         f"{d.get('spur_dz', float('nan')):9.3f}")
    txt = "\n".join(lines)
    print("\n" + txt, flush=True)
    (out / "control_riemann_extrusion.txt").write_text(txt + "\n")
    (out / "control_riemann_extrusion.json").write_text(json.dumps(res, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    g = sp.add_parser("geomcheck")
    g.add_argument("--n", type=int, default=64); g.add_argument("--n-brute", type=int, default=400)
    g.add_argument("--n-brute-pou", type=int, default=2000); g.add_argument("--out", default=None)
    for name in ("sanity", "eval", "control"):
        a = sp.add_parser(name)
        a.add_argument("--data", default=DATA)
        a.add_argument("--ctx-ckpt", default=CTX_CKPT); a.add_argument("--tok-ckpt", default=TOK_CKPT)
        a.add_argument("--shear-tok", default=SHEAR_TOK)
        a.add_argument("--conv-cfg", default=CONV_CFG); a.add_argument("--conv-ckpt", default=CONV_CKPT)
        a.add_argument("--member", type=int, default=3577)
        a.add_argument("--t", type=int, default=4 if name != "control" else 20)
        a.add_argument("--times", type=int, nargs="+", default=[0, 2, 4])
        a.add_argument("--n-test", type=int, default=8)
        a.add_argument("--n-riemann", type=int, default=16)
        a.add_argument("--quick", action="store_true")
        a.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.cmd == "geomcheck":
        sys.exit(0 if geomcheck(args) else 1)
    if args.cmd == "sanity":
        sys.exit(0 if sanity(args) else 1)
    if args.cmd == "eval":
        evaluate(args)
    else:
        control(args)


if __name__ == "__main__":
    main()
