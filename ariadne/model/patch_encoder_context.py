"""ENCODER-SIDE context for the patch tokenizer (Track B3, isolating runs on RiemannCurved).

Question: is the remaining gap between the fine-tuned context decoder (4.51 %) and native 2D
Phaedra (3.50 %, same 32x32 tokens x 23.08 bits) about ENCODER CONTEXT? In PatchGNNTokenizer
every token is computed from its own 4x4 patch alone, whereas a conv encoder sees its neighbours
when it decides what to keep. This module gives the encoder a receptive field over the patch graph
BEFORE the quantizers, while quantization stays strictly per patch:

    f_i  = the tokenizer encoder's per-patch features: [attention-pooled h, mean h, patch mean,
           patch log-std] (2 d + 2 dims; the input of PatchEncoder.head), from patch i's points only
    f'_i = f_i + EncoderContext(f, leaf graph)_i        sparse kNN message passing between patches
                                                        (TokenMixer, the context decoder's mixer
                                                        machinery), zero-initialised output
    z_i  = PatchEncoder.head(f'_i)  ->  morphology FSQ (8 ch) + amplitude FSQ (1 ch), per patch

so token i is a function of patch i AND its neighbours' inputs (n_layers hops of the kNN graph:
the L1 ball of radius 2 n_layers leaves on the square lattice), like a conv encoder's receptive field.
The token count (one per leaf), the FSQ levels and hence the bits (23.08 per token) are unchanged,
and the decoder still sees only the quantized latents (ContextTokenizer.decode is inherited as is).

Zero-init: the last layer of the context MLP is zero, so f' = f exactly at step 0 and the model
reproduces its initialisation (e.g. CtxDec_riemann_p4_ftenc) bit for bit (tested in
scripts/selftest_trackb.py); the zero layer gets gradient at step 1 (adapter-style).

Whole-field tokens: tokens depend on the whole leaf graph, so EncCtxTokenizer.tokens REQUIRES the
batch's graph (tokens(..., graph=batch)); evaluation already encodes each field in one batch with its
full leaf graph. Training windows must be large enough for the encoder hops: see
check_encctx_windows (crop 24 / rim 6 is exact for 2 encoder hops; crop 16 / rim 2 is not).
3D grids (shear, tg; train_context_decoder.py --source shear|tg --enc-ctx-layers K): the windows come from
region_streams_3d.Grid3DRegionStream(enc_hops=K), whose dependency-box filter keeps only scored leaves whose needed
tokens are exact (scripts/selftest_encctx_3d.py); scripts/eval_context_decoder_3d.py encodes whole volumes.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from ariadne.model.patch_context_decoder import (ENC_GRAD_PAIR_BUDGET, ENC_PAIR_BUDGET, LEGACY_CHUNK,
                                                 ContextDecoder, ContextTokenizer, TokenMixer)
from ariadne.model.mixed_precision import run_fp32
from ariadne.model.patch_gnn_ae import PatchGNNTokenizer


# ──────────────────────────────────────────────────────────────────────────────
# The tokenizer encoder, split before its head (patch_gnn_ae.py is read-only: mirrored here)
# ──────────────────────────────────────────────────────────────────────────────
def patch_features(enc, pos, feat, mask, ctx=None, gate=None, egate=None):
    """PatchEncoder.forward up to (not including) enc.head: -> (B, 2 d + ctx_dim). The ops are
    copied verbatim, so enc.head(patch_features(...)) == enc(...) bit for bit (selftest).
    gate (B, F_pe) / egate (B, F_epe): opt-in per-leaf band limits of the point / edge FourierPE (None = off)."""
    B, N, _ = pos.shape
    h = enc.embed(torch.cat([feat, enc.pe(pos) if gate is None else enc.pe(pos, gate[:, None, :])], dim=-1))
    rel = pos[:, None, :, :] - pos[:, :, None, :]
    dist = rel.norm(dim=-1, keepdim=True)
    e = torch.cat([enc.epe(rel) if egate is None else enc.epe(rel, egate[:, None, None, :]), dist], dim=-1)
    eye = torch.eye(N, dtype=torch.bool, device=pos.device)[None]
    adj = mask[:, :, None] & mask[:, None, :] & ~eye
    if enc.knn is not None and enc.knn < N - 1:
        dd = dist[..., 0].masked_fill(~adj, float("inf"))
        kth = dd.topk(enc.knn, dim=-1, largest=False).values[..., -1:]
        adj = adj & (dd <= kth)
    adj = adj.float()
    for layer in enc.layers:
        h = layer(h, e, adj)
    H, dh = enc.n_heads, h.shape[-1] // enc.n_heads
    k = enc.pool_k(h).view(B, N, H, dh)
    v = enc.pool_v(h).view(B, N, H, dh)
    s = (k * enc.pool_q).sum(-1) / math.sqrt(dh)
    a = s.masked_fill(~mask[..., None], float("-inf")).softmax(dim=1)
    pooled = (a[..., None] * v).sum(1).reshape(B, -1)
    mf = mask[..., None].float()
    mean = (h * mf).sum(1) / mf.sum(1).clamp_min(1.0)
    parts = [pooled, mean] + ([ctx] if enc.ctx_dim else [])
    return torch.cat(parts, dim=-1)


def tok_features(tok: PatchGNNTokenizer, pos, val, mask):
    """PatchGNNTokenizer.encode (learned mode) up to the encoder head: same stats, same normalised
    residual, same context -> per-patch features f (B, 2 d + 2)."""
    mean, std = tok._stats(val, mask)
    logstd = std.log()
    resid = (val - mean) / std * mask.float()
    return patch_features(tok.enc, pos, resid[..., None], mask, ctx=torch.cat([mean, logstd], dim=-1))


def quantize(tok: PatchGNNTokenizer, z):
    """The tokenizer's two FSQs on a pre-quantization code z (L, nm + 1), exactly as tok.encode:
    -> (latent (L, nm + 1) dequantized, morph_idx (L,), amp_idx (L,)). Per patch (row-wise). Under bf16 autocast the
    FSQs run in fp32 on z cast to fp32 (mixed_precision.run_fp32; identity in fp32); pass z from pre_quant, not from a
    bare tok.enc.head call, so the code itself is computed in fp32 too."""
    mq, midx = run_fp32(tok.morph_q, z[:, None, : tok.nm])
    aq, aidx = run_fp32(tok.amp_q, z[:, None, tok.nm:])
    latent = torch.cat([mq[:, 0] * tok.fsq_scale, aq[:, 0] * tok.amp_scale], dim=-1)
    return latent, midx[:, 0], aidx[:, 0]


def pre_quant(tok: PatchGNNTokenizer, f):
    """The encoder head on per-patch features f (L, 2 d + 2) -> pre-quantization code (L, nm + 1): tok.enc.head(f),
    in fp32 under bf16 autocast (as PatchEncoder.forward does it; identity in fp32)."""
    return run_fp32(tok.enc.head, f)


def feature_dim(tok: PatchGNNTokenizer) -> int:
    return tok.enc.head[0].in_features


# ──────────────────────────────────────────────────────────────────────────────
# The encoder-side context module
# ──────────────────────────────────────────────────────────────────────────────
class EncoderContext(nn.Module):
    """f' = f + TokenMixer([f, log h, log n], kNN leaf graph), last layer zero-initialised.
    Same edge features as the decoder's mixer (scale-invariant offsets, log size ratio).

    no_edges=True: the CAPACITY CONTROL ("0-hop arm"). The identical module (same parameters, zero init, lr),
    but every call gets an EMPTY edge list, so the message aggregate is 0 and f'_i depends on patch i alone:
    the per-node pathway embed -> [LN(h + upd([h, 0]))] x n_layers -> out is a per-patch residual MLP in front of the
    head. Separates 'more per-patch encoder capacity' from 'tokens see their neighbours'. Set from the config's
    enc_ctx_kw, so training, the 3D eval and the renders all rebuild it with messages off."""

    def __init__(self, feat_dim: int, d: int = 128, n_layers: int = 2, edge_freq: int = 4, rel_scale: float = 8.0,
                 no_edges: bool = False):
        super().__init__()
        self.feat_dim, self.n_layers, self.no_edges = feat_dim, n_layers, bool(no_edges)
        self.mixer = TokenMixer(feat_dim + 2, d=d, n_layers=n_layers, out_dim=feat_dim, edge_freq=edge_freq,
                                rel_scale=rel_scale)
        last = self.mixer.out[-1]
        nn.init.zeros_(last.weight); nn.init.zeros_(last.bias)

    def forward(self, f, logh, logn, src, dst, rel, logr):
        if self.no_edges:                        # capacity control: no messages between patches
            src, dst, rel, logr = src[:0], dst[:0], rel[:0], logr[:0]
        x = torch.cat([f, logh[:, None].to(f.dtype), logn[:, None].to(f.dtype)], dim=-1)
        return f + self.mixer(x, src, dst, rel, logr)


# ──────────────────────────────────────────────────────────────────────────────
# Context tokenizer with encoder-side context
# ──────────────────────────────────────────────────────────────────────────────
class EncCtxTokenizer(ContextTokenizer):
    """ContextTokenizer whose tokens see the neighbouring patches (EncoderContext before the
    quantizers). Decoding is inherited unchanged (quantized latents + geometry only).

    tokens(..., graph=b) needs the batch's leaf graph (leaf_logh, leaf_logn, e_src, e_dst, e_rel,
    e_logr: region_patches contract). The encoder context is always trainable in train mode; the
    patch encoder (incl. its head) only with finetune_encoder."""

    def __init__(self, tok: PatchGNNTokenizer, dec: ContextDecoder, enc_ctx: EncoderContext,
                 finetune_encoder: bool = False, pair_budget: int = ENC_PAIR_BUDGET,
                 grad_pair_budget: int = ENC_GRAD_PAIR_BUDGET):
        super().__init__(tok, dec, finetune_encoder=finetune_encoder, pair_budget=pair_budget,
                         grad_pair_budget=grad_pair_budget)
        if enc_ctx.feat_dim != feature_dim(tok):
            raise ValueError(f"EncoderContext feat_dim {enc_ctx.feat_dim} != tokenizer feature dim {feature_dim(tok)}")
        self.enc_ctx = enc_ctx

    def features(self, leaf_pos, leaf_val, leaf_mask, grad_enc: bool, pair_budget: int | None = None):
        """Per-patch features (L, 2 d + 2), leaf-local. Chunking decided EXACTLY as in
        ContextTokenizer.tokens, so the encoder runs on the same chunk shapes as the ContextTokenizer
        it extends (identical GPU arithmetic, also when fine-tuning): n <= 16 at the default no-grad
        budget (Riemann) -> the original padded LEGACY_CHUNK-leaf chunks, no checkpointing, with or
        without grad; larger leaves -> count-sorted, trimmed chunks under pair_budget (else the grad /
        no-grad budget), checkpointed when the encoder gets gradients."""
        L, n = leaf_mask.shape
        legacy = LEGACY_CHUNK * n * n <= (pair_budget or self.pair_budget)
        pair_budget = pair_budget or (self.grad_pair_budget if grad_enc else self.pair_budget)
        with (torch.enable_grad() if grad_enc else torch.no_grad()):
            if legacy or L == 0:
                return torch.cat([tok_features(self.tok, leaf_pos[i:i + LEGACY_CHUNK], leaf_val[i:i + LEGACY_CHUNK],
                                               leaf_mask[i:i + LEGACY_CHUNK])
                                  for i in range(0, max(L, 1), LEGACY_CHUNK)])
            cnt = leaf_mask.sum(1)
            if not bool((leaf_mask == (torch.arange(n, device=leaf_mask.device)[None] < cnt[:, None])).all()):
                raise ValueError("encoder context: leaves must have their valid slots first (region_patches layout)")
            cs, order = torch.sort(cnt, descending=True, stable=True)
            cs = cs.tolist()
            spans, i = [], 0
            while i < L:
                m = max(int(cs[i]), 1)
                j = min(L, i + max(1, pair_budget // (m * m)))
                spans.append((i, j, m)); i = j
            ck = grad_enc and len(spans) > 1
            outs = []
            for i, j, m in spans:
                sel = order[i:j]
                args = (self.tok, leaf_pos[sel, :m], leaf_val[sel, :m], leaf_mask[sel, :m])
                outs.append(checkpoint(tok_features, *args, use_reentrant=False) if ck else tok_features(*args))
            inv = torch.empty_like(order)
            inv[order] = torch.arange(L, device=order.device)
            return torch.cat(outs)[inv]

    def tokens(self, leaf_pos, leaf_val, leaf_mask, pair_budget: int | None = None, graph=None):
        if graph is None:
            raise ValueError("EncCtxTokenizer.tokens needs the leaf graph: tokens(pos, val, mask, graph=batch)")
        train = self.training and torch.is_grad_enabled()
        grad_enc = self.finetune_encoder and train
        f = self.features(leaf_pos, leaf_val, leaf_mask, grad_enc, pair_budget)
        with (torch.enable_grad() if train else torch.no_grad()):
            f = self.enc_ctx(f, graph["leaf_logh"], graph["leaf_logn"], graph["e_src"], graph["e_dst"],
                             graph["e_rel"], graph["e_logr"])
            return quantize(self.tok, pre_quant(self.tok, f))       # head + FSQs: fp32 under bf16 autocast


def build_encctx_model(ck, dev, tok=None):
    """Rebuild an EncCtxTokenizer from a train_context_decoder.py checkpoint with cfg["enc_ctx_kw"]."""
    cfg = ck["config"]
    if tok is None:
        tok = PatchGNNTokenizer(**cfg["tok_kw"]).to(dev)
        tok.load_state_dict(ck["tok"])
    dec = ContextDecoder(**cfg["dec_kw"]).to(dev)
    dec.load_state_dict(ck["model"])
    ectx = EncoderContext(**cfg["enc_ctx_kw"]).to(dev)
    ectx.load_state_dict(ck["enc_ctx"])
    m = EncCtxTokenizer(tok, dec, ectx, finetune_encoder=False).to(dev)
    m.eval()
    return m


# ──────────────────────────────────────────────────────────────────────────────
# Window completeness for the encoder hops (RiemannCurved crops)
# ──────────────────────────────────────────────────────────────────────────────
def check_encctx_windows(crop: int, rim: int, enc_hops: int, p: int = 4, G: int = 128, overlap: float = 0.5,
                         knn: int = 12):
    """For EVERY crop placement of RiemannRegionStream(crop, rim): is every scored leaf's decoder input
    that the reference runs guarantee (its own token, its 1-hop kNN neighbours' tokens and its points'
    PoU candidates' tokens, region_patches.context_needs) computed EXACTLY as in the whole field once the
    tokens see enc_hops hops of the leaf graph? A token of leaf m is exact iff the enc_hops-hop ball of m
    in the FULL-field graph lies in the window (then every leaf within enc_hops - 1 hops has its complete
    whole-field neighbour set, and knn_edges gives it the same set in the window).
    -> dict(bad=#scored leaves with a truncated token among their needs, scored=#scored leaves,
            first_hop_complete=bad == 0). The decoder mixer's hops 2..mix_layers are truncated at the crop
    edge in training in any case (as in the reference runs; exact at whole-field evaluation)."""
    from ariadne.dataloader.region_patches import context_needs, grid_leaves, knn_edges
    nL = G // p
    full = grid_leaves(nL, nL, p, 1.0 / G)
    Lf = nL * nL
    src, dst, _, _ = knn_edges(full.centers, full.halves, knn)
    A = np.eye(Lf, dtype=bool)
    A[dst, src] = True
    R = np.eye(Lf, dtype=bool)
    for _ in range(enc_hops):
        R = (R.astype(np.int32) @ A.astype(np.int32)) > 0           # R[m, x]: x within enc_hops hops of m
    own = np.repeat(np.arange(Lf), p * p)
    own_rows = np.empty(len(full.points), np.int64); own_rows[full.carve.ravel()] = own
    ptr, need = context_needs(full.points, own_rows, full.centers, full.halves, full.levels, overlap, knn)
    N = np.eye(Lf, dtype=bool)
    for l in range(Lf):
        N[l, need[ptr[l]:ptr[l + 1]]] = True
    T = (N.astype(np.int32) @ R.astype(np.int32)) > 0              # T[l, x]: leaf x feeds a token leaf l needs
    gl = grid_leaves(crop, crop, p, 1.0 / G)
    bad = scored = 0
    for oi in range(nL - crop + 1):
        for oj in range(nL - crop + 1):
            lo_i, hi_i, lo_j, hi_j = oi == 0, oi + crop == nL, oj == 0, oj + crop == nL
            ok = (((gl.bi >= rim) | lo_i) & ((gl.bi < crop - rim) | hi_i) & ((gl.bj >= rim) | lo_j)
                  & ((gl.bj < crop - rim) | hi_j))
            glob = (oi + gl.bi) * nL + (oj + gl.bj)
            in_win = np.zeros(Lf, dtype=bool); in_win[glob] = True
            sc = glob[ok]
            bad += int((T[sc] & ~in_win[None]).any(1).sum()); scored += len(sc)
    return dict(bad=bad, scored=scored, first_hop_complete=bad == 0)
