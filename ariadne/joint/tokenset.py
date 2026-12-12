"""Learned-token-set baseline for Ariadne (scripts/joint/BASELINE_DESIGN.md): a UPT-style tokenizer with Ariadne's own
quantizer, one token per Ariadne leaf.

Design credits (both MIT licensed; reimplemented here in plain torch, no code copied verbatim):
  * UPT, Alkin et al., NeurIPS 2024 (github.com/ml-jku/UPT, (c) 2024 JKU Linz): supernode pooling (CfdPool: point
    embedding, message MLP, mean at the supernode), pre-norm transformer blocks over the supernodes, the perceiver
    query decoder with an MLP of the query position's sincos embedding.
  * AROMA, Serrano et al., NeurIPS 2024 (github.com/LouisSerrano/aroma, (c) 2024 LouisSerrano): query-local
    cross-attention with a relative-position term.

  points of a context --> each point to its k_enc nearest supernodes: m = MLP([MLP(y, dim3), PE((x - s) / h_s)]), mean
                          at the supernode (one supernode per leaf: a random point of the leaf in training, the point
                          nearest the leaf centroid in evaluation)
  token in                Linear([pooled, PE_abs(s), log h, log n, dim3]) -> enc_depth pre-norm blocks (global
                          self-attention within the context; fused SDPA per context)
  head                    LN -> Linear(d, 9) in fp32 -> patch_encoder_context.quantize(): Ariadne's cosine VQ (8,192 x 8)
                          + amplitude FSQ (1,024 levels) = 23.00 bits per token, unchanged
  decoder                 Linear([z, PE_abs(s), log h, log n, dim3]) -> dec_depth blocks; query q = MLP(PE_abs(x_q), dim3)
                          -> cross_depth cross-attention blocks: 'local' (the k_dec nearest tokens, keys / values +
                          Linear(PE((x_q - s_j) / h_j))) or 'global' (UPT perceiver: every token of the context)
                          -> LN -> Linear(d, 1) = y (Ariadne's transformed z space; loss L1 as Ariadne)
  aux                     0.1 x (|head_m(z) - leaf mean| + |head_s(z) - leaf log-std|), as Ariadne

Precision (bf16 autocast): matmuls and attention in bf16; the residual streams (tokens, queries) in fp32 (bf16
updates promote into them), the pooling sums, the head + quantizer, the stat heads, the local softmax and the output
head in fp32 -- so the reconstruction is not limited by bf16's 8-bit mantissa (Ariadne's m + e^s * shape is fp32 too).

Coordinates: leaf centres / the item extent (grids: the unit square / cube), shifted to each context's centroid of
leaf centres; h = the leaf half-size relative to the extent (= exp(leaf_logh)). A context is a training window
(training, protocol G) or a core + halo window (protocol W, evaluation of items bigger than a training window).

Batch contract: Ariadne's windows (joint/windows.py, collate_windows + prepare) plus leaf_ctr (L, 3) f32 = leaf centres
/ item extent in any frame shared by the window's leaves (TokenSetSource / attach_leaf_ctr add it).
Interface for scripts/joint/eval_joint.py: model.tok (morph_q.codebook_size, amp_L), model.phase, model.reconstruct.
"""
from __future__ import annotations

import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ariadne.joint.mixture import DatasetSource
from ariadne.joint.vq import CosineVQ
from ariadne.model.mixed_precision import run_fp32
from ariadne.model.patch_encoder_context import quantize

try:
    from torch.nn.attention.varlen import varlen_attn
except ImportError:                     # older torch: per-context SDPA
    varlen_attn = None

TS_KW = dict(d=256, heads=8, enc_depth=8, dec_depth=8, cross_depth=2, d_pool=128, k_enc=4, k_dec=16, decoder="local",
             qk_norm=True, quant="vq",
             num_codes=8192, code_dim=8, amp_L=1024, fsq_scale=10.0, amp_scale=0.1, vq_decay=0.99, vq_beta=0.25,
             vq_dead=0.01, pe_rel=(6, -2.0, 3.0), pe_abs=(10, 0.0, 9.0), std_floor=1e-4,
             w_points=dict(grid2d=48000, grid3d=64000, mesh2d=48000, surface3d=48000, volume3d=64000))
LOG2 = math.log(2.0)


# ──────────────────────────────────────────────────────────────────────────────
# building blocks
# ──────────────────────────────────────────────────────────────────────────────
# Attention backend. Default: one fused SDPA call per context (contiguous (1, H, T, D)). varlen_attn (TS_VARLEN=1) packs
# the contexts into one call but is opt-in: on 12 Oct 2026 it raised "illegal memory access" in training (RTX 4090,
# torch 2.11) when given q / k / v as strided views of the qkv projection (debug runs 16887920 / 16887921 / 16887988:
# strided varlen crashed at steps ~101 and ~261, per-context SDPA and contiguous varlen both ran 400 steps at the same
# speed); when enabled, its inputs are made contiguous.
USE_VARLEN = os.environ.get("TS_VARLEN", "0") == "1"
LOCAL_ATTN = os.environ.get("TS_LOCAL_ATTN", "einsum")  # local cross-attention: "einsum" (default) | "elementwise" (no cuBLAS batched GEMM; ~10% slower)


def attn_packed(q, k, v, cu_q, cu_k, mq, mk):
    """Attention over packed contexts: q (Tq, H, D), k / v (Tk, H, D); context i = rows cu[i]:cu[i + 1]."""
    if USE_VARLEN and varlen_attn is not None and q.is_cuda and q.dtype in (torch.bfloat16, torch.float16):
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        return varlen_attn(q, k, v, cu_q, cu_k, int(mq), int(mk))
    out = []
    cq, ck = cu_q.tolist(), cu_k.tolist()
    for i in range(len(cq) - 1):
        if cq[i + 1] == cq[i]:
            continue
        # contiguous (1, H, T, D): non-contiguous inputs can push SDPA onto the O(T^2)-memory math kernel
        o = F.scaled_dot_product_attention(q[cq[i]:cq[i + 1]].transpose(0, 1).contiguous()[None],
                                           k[ck[i]:ck[i + 1]].transpose(0, 1).contiguous()[None],
                                           v[ck[i]:ck[i + 1]].transpose(0, 1).contiguous()[None])
        out.append(o[0].transpose(0, 1))
    return torch.cat(out) if out else q.new_zeros(q.shape)


class FourierPE(nn.Module):
    def __init__(self, n_freq, lo, hi, dim_in=3):
        super().__init__()
        self.register_buffer("f", (2.0 ** torch.linspace(float(lo), float(hi), int(n_freq))) * math.pi, persistent=False)
        self.out_dim = 2 * int(n_freq) * dim_in

    def forward(self, x):
        a = x.float()[..., None] * self.f
        return torch.cat([a.sin(), a.cos()], dim=-1).flatten(-2)


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))


def qk(qn, kn, q, k, dtype):
    """QK-normalisation (LayerNorm over each head's query / key vector; Dehghani et al. 2023, Wortsman et al. 2023):
    bounds the attention logits, the fix for attention-logit growth. None = off (runs before 13 Oct 2026)."""
    if qn is None:
        return q, k
    return qn(q).to(dtype), kn(k).to(dtype)


class Block(nn.Module):
    """Pre-norm transformer block; self-attention over each context's tokens."""

    def __init__(self, d, heads, ratio=4, qk_norm=False):
        super().__init__()
        self.h = heads
        self.n1, self.qkv, self.o = nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.n2, self.mlp = nn.LayerNorm(d), mlp(d, ratio * d, d)
        self.qn, self.kn = (nn.LayerNorm(d // heads), nn.LayerNorm(d // heads)) if qk_norm else (None, None)

    def forward(self, x, cu, m):
        T, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(T, 3, self.h, d // self.h).unbind(1)
        q, k = qk(self.qn, self.kn, q, k, v.dtype)
        x = x + self.o(attn_packed(q, k, v, cu, cu, m, m).reshape(T, d))
        return x + self.mlp(self.n2(x))


class GlobalCross(nn.Module):
    """UPT perceiver block: each query attends to every token of its context."""

    def __init__(self, d, heads, ratio=4, qk_norm=False):
        super().__init__()
        self.h = heads
        self.nq, self.nk = nn.LayerNorm(d), nn.LayerNorm(d)
        self.q, self.kv, self.o = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)
        self.n2, self.mlp = nn.LayerNorm(d), mlp(d, ratio * d, d)
        self.qn, self.kn = (nn.LayerNorm(d // heads), nn.LayerNorm(d // heads)) if qk_norm else (None, None)

    def forward(self, xq, xt, g):
        Q, d = xq.shape
        q = self.q(self.nq(xq)).view(Q, self.h, d // self.h)
        k, v = self.kv(self.nk(xt)).view(xt.shape[0], 2, self.h, d // self.h).unbind(1)
        q, k = qk(self.qn, self.kn, q, k, v.dtype)
        xq = xq + self.o(attn_packed(q, k, v, g["cu_q"], g["cu_t"], g["max_q"], g["max_t"]).reshape(Q, d))
        return xq + self.mlp(self.n2(xq))


class LocalCross(nn.Module):
    """AROMA-style local block: each query attends to its k nearest tokens; keys / values carry Linear(PE((x_q - s_j) /
    h_j)) (scale-invariant relative position). Softmax in fp32."""

    def __init__(self, d, heads, n_rel, ratio=4, qk_norm=False):
        super().__init__()
        self.h = heads
        self.nq, self.nk = nn.LayerNorm(d), nn.LayerNorm(d)
        self.q, self.kv, self.rel, self.o = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(n_rel, 2 * d), nn.Linear(d, d)
        self.n2, self.mlp = nn.LayerNorm(d), mlp(d, ratio * d, d)
        self.qn, self.kn = (nn.LayerNorm(d // heads), nn.LayerNorm(d // heads)) if qk_norm else (None, None)

    def forward(self, xq, xt, g):
        Q, d = xq.shape
        nbr, rpe = g["q_nbr"], g["rel_pe"]
        K, H, dh = nbr.shape[1], self.h, d // self.h
        q = self.q(self.nq(xq)).view(Q, H, dh)
        kv = self.kv(self.nk(xt))
        rk, rv = self.rel(rpe).chunk(2, dim=-1)
        k = (kv[:, :d][nbr] + rk).view(Q, K, H, dh)
        v = (kv[:, d:][nbr] + rv).view(Q, K, H, dh)
        q, k = qk(self.qn, self.kn, q, k, v.dtype)
        if LOCAL_ATTN == "einsum":       # batched GEMMs with Q x H batches (debug comparison)
            a = (torch.einsum("qhd,qkhd->qhk", q, k).float() * dh ** -0.5).softmax(-1).to(v.dtype)
            o = torch.einsum("qhk,qkhd->qhd", a, v)
        else:                            # elementwise products + reductions: no cuBLAS batched GEMM with ~1e5-1e6 batches
            a = ((q[:, None] * k).float().sum(-1) * dh ** -0.5).softmax(1)              # (Q, K, H) fp32
            o = (a[..., None] * v.float()).sum(1).to(v.dtype)                           # (Q, H, dh)
        xq = xq + self.o(o.reshape(Q, d))                                                 # bf16 update into the fp32 stream
        return xq + self.mlp(self.n2(xq))


class QuantHolder(nn.Module):
    """Exactly the attributes patch_encoder_context.quantize() reads, with Ariadne's codebooks: cosine VQ (joint/vq.py)
    for the morphology and the 1-D amplitude FSQ (fsq_quant.FSQ, the class PatchGNNTokenizer uses)."""

    def __init__(self, num_codes=8192, code_dim=8, amp_L=1024, fsq_scale=10.0, amp_scale=0.1, decay=0.99, beta=0.25,
                 dead=0.01):
        super().__init__()
        from ariadne.model.building_blocks.quantizers.fsq_quant import FSQ
        self.morph_q = CosineVQ(num_codes=num_codes, dim=code_dim, scale=fsq_scale, decay=decay, beta=beta, dead=dead)
        self.amp_q = FSQ(levels=[int(amp_L)], dim=1, scale=amp_scale)
        self.nm, self.fsq_scale, self.amp_scale, self.amp_L = int(code_dim), float(fsq_scale), float(amp_scale), int(amp_L)


def knn_packed(xq, s, cu_q, cu_t, k, chunk=8192):
    """Indices (Q, k) into the packed tokens of each query's k nearest tokens of the SAME context (brute force on the
    GPU, chunked). Contexts with fewer than k tokens repeat their nearest."""
    out = torch.empty(xq.shape[0], k, dtype=torch.long, device=xq.device)
    cq, ct = cu_q.tolist(), cu_t.tolist()
    for w in range(len(cq) - 1):
        S = s[ct[w]:ct[w + 1]].float()
        if cq[w + 1] == cq[w]:
            continue
        kk = min(k, S.shape[0])
        for a in range(cq[w], cq[w + 1], chunk):
            e = min(a + chunk, cq[w + 1])
            idx = torch.cdist(xq[a:e].float(), S).topk(kk, largest=False).indices + ct[w]
            if kk < k:
                idx = torch.cat([idx, idx[:, :1].expand(-1, k - kk)], 1)
            out[a:e] = idx
    return out


def _cu(counts):
    c = torch.zeros(len(counts) + 1, dtype=torch.int32, device=counts.device)
    c[1:] = torch.cumsum(counts, 0)
    return c


class Contexts:
    """Packed attention contexts over a batch's leaves / queries.
    leaf (T,) batch leaf index of each packed token (grouped by context), cu_t (C + 1,); q (Qc,) batch query index of
    each packed query (grouped by context), cu_q (C + 1,)."""

    def __init__(self, leaf, cu_t, q=None, cu_q=None):
        self.leaf, self.cu_t = leaf, cu_t
        self.q, self.cu_q = q, cu_q
        n = int(cu_t.shape[0] - 1)
        self.n = n
        self.tok_ctx = torch.repeat_interleave(torch.arange(n, device=leaf.device), (cu_t[1:] - cu_t[:-1]).long())
        self.max_t = int((cu_t[1:] - cu_t[:-1]).max()) if n else 0
        if q is not None:
            self.q_ctx = torch.repeat_interleave(torch.arange(n, device=leaf.device), (cu_q[1:] - cu_q[:-1]).long())
            self.max_q = int((cu_q[1:] - cu_q[:-1]).max()) if n else 0

    @classmethod
    def windows(cls, b):
        """One context per window of the batch (training, protocol G): all leaves, all queries (both window-sorted)."""
        nw = int(b["n_win"])
        L = int(b["leaf_win"].shape[0])
        dev = b["leaf_win"].device
        cu_t = _cu(torch.bincount(b["leaf_win"], minlength=nw))
        cu_q = _cu(torch.bincount(b["q_win"], minlength=nw))
        return cls(torch.arange(L, device=dev), cu_t, torch.arange(int(b["q_win"].shape[0]), device=dev), cu_q)


# ──────────────────────────────────────────────────────────────────────────────
# the model
# ──────────────────────────────────────────────────────────────────────────────
class TokenSetTokenizer(nn.Module):
    kind = "tokenset"

    def __init__(self, **kw):
        super().__init__()
        self.kw = dict(TS_KW, **kw)
        k = self.kw
        d, H = int(k["d"]), int(k["heads"])
        self.k_enc, self.k_dec, self.decoder = int(k["k_enc"]), int(k["k_dec"]), str(k["decoder"])
        if self.decoder not in ("local", "global"):
            raise ValueError("decoder must be 'local' or 'global'")
        self.rel_pe, self.abs_pe = FourierPE(*k["pe_rel"]), FourierPE(*k["pe_abs"])
        dp = int(k["d_pool"])
        self.val = mlp(2, dp, dp)                                    # [y, dim3]
        self.msg = nn.Sequential(nn.Linear(dp + self.rel_pe.out_dim, 2 * dp), nn.GELU(), nn.Linear(2 * dp, dp),
                                 nn.GELU(), nn.Linear(dp, dp))
        self.enc_in = nn.Linear(dp + self.abs_pe.out_dim + 3, d)
        qn = bool(k["qk_norm"])
        self.enc = nn.ModuleList([Block(d, H, qk_norm=qn) for _ in range(int(k["enc_depth"]))])
        self.enc_out = nn.LayerNorm(d)
        cd = int(k["code_dim"])
        self.head = nn.Linear(d, cd + 1)
        self.tok = QuantHolder(int(k["num_codes"]), cd, int(k["amp_L"]), float(k["fsq_scale"]), float(k["amp_scale"]),
                               float(k["vq_decay"]), float(k["vq_beta"]), float(k["vq_dead"]))
        self.head_m, self.head_s = mlp(cd + 1, 64, 1), mlp(cd + 1, 64, 1)
        self.dec_in = nn.Linear(cd + 1 + self.abs_pe.out_dim + 3, d)
        self.dec = nn.ModuleList([Block(d, H, qk_norm=qn) for _ in range(int(k["dec_depth"]))])
        self.query = nn.Sequential(nn.Linear(self.abs_pe.out_dim + 1, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.cross = nn.ModuleList([(LocalCross(d, H, self.rel_pe.out_dim, qk_norm=qn) if self.decoder == "local"
                                     else GlobalCross(d, H, qk_norm=qn))
                                    for _ in range(int(k["cross_depth"]))])
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        self.phase = "B"                     # eval_joint compatibility (no phases)
        self.eval_protocol = "G"             # 'G' whole item in one context | 'W' core + halo windows
        self.eval_types = {}                 # window meta 'ds' -> data type (protocol W window size)
        self.q_chunk = 1 << 16               # queries per local cross-attention pass without gradients

    # ── bookkeeping ─────────────────────────────────────────────────────────
    def config(self):
        kw = {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.kw.items()}
        # tok_kw: the quantizer in joint.model.bits_per_token's terms (eval_joint reads it): 23.00 bits per token
        cont = self.kw.get("quant", "vq") == "cont"
        return dict(kind=self.kind, ts_kw=kw, tok_kw=dict(vq=dict(num_codes=int(self.kw["num_codes"]),
                                                                 dim=int(self.kw["code_dim"])), amp_L=int(self.kw["amp_L"])),
                    bits_per_token=None if cont else math.log2(int(self.kw["num_codes"])) + math.log2(int(self.kw["amp_L"])),
                    quantization="continuous latents (trained without quantization)" if cont else
                    "cosine VQ 8,192 x 8 + amplitude FSQ 1,024 (Ariadne's)")

    @classmethod
    def from_config(cls, cfg):
        kw = dict(cfg["ts_kw"])
        kw.setdefault("qk_norm", False)          # checkpoints written before QK-norm existed (13 Oct 2026)
        kw.setdefault("quant", "vq")             # checkpoints written before the continuous variant (26 Oct 2026)
        for k in ("pe_rel", "pe_abs"):
            kw[k] = tuple(kw[k])
        return cls(**kw)

    # ── geometry ────────────────────────────────────────────────────────────
    def leaf_table(self, b, train):
        """Per batch leaf: centre c (L, 3), half-size h (L,), supernode position s (L, 3) (item frame / extent), the leaf's
        value mean / log-std (aux targets, Ariadne's _stats)."""
        pos, mask = b["leaf_pos"].float(), b["leaf_mask"]
        L, n = mask.shape
        cnt = mask.sum(1).clamp_min(1)
        c = b["leaf_ctr"].float()
        h = b["leaf_logh"].float().exp()
        if train:
            slot = (torch.rand(L, device=pos.device) * cnt).long().clamp(max=n - 1)
            slot = torch.minimum(slot, cnt - 1)
        else:
            mf = mask[..., None].float()
            cen = (pos * mf).sum(1) / cnt[:, None]
            d2 = ((pos - cen[:, None]) ** 2).sum(-1).masked_fill(~mask, float("inf"))
            slot = d2.argmin(1)
        ar = torch.arange(L, device=pos.device)
        s = c + h[:, None] * pos[ar, slot]
        v, mk = b["leaf_val"].float(), mask.float()
        mean = (v * mk).sum(1) / cnt
        var = (((v - mean[:, None]) ** 2) * mk).sum(1) / cnt
        logstd = 0.5 * torch.log(var + float(self.kw["std_floor"]) ** 2)
        geo = torch.stack([b["leaf_logh"].float(), b["leaf_logn"].float(), b["leaf_dim3"].float()], -1)
        return dict(c=c, h=h, s=s, mean=mean, logstd=logstd, geo=geo)

    def _centroids(self, lt, ctx):
        cs = torch.zeros(ctx.n, 3, device=lt["c"].device).index_add_(0, ctx.tok_ctx, lt["c"][ctx.leaf])
        cnt = torch.bincount(ctx.tok_ctx, minlength=ctx.n).clamp_min(1)[:, None]
        return cs / cnt

    # ── encoder ─────────────────────────────────────────────────────────────
    def encode(self, b, lt, ctx):
        """Tokens of the context leaves -> dict(z (T, 9) fp32, morph_idx, amp_idx (T,))."""
        dev = lt["c"].device
        cen = self._centroids(lt, ctx)
        s = lt["s"][ctx.leaf] - cen[ctx.tok_ctx]
        m = b["leaf_mask"][ctx.leaf]
        row, slot = m.nonzero(as_tuple=True)                     # points grouped by packed token -> by context
        leaf = ctx.leaf[row]
        pctx = ctx.tok_ctx[row]
        x = lt["c"][leaf] + lt["h"][leaf, None] * b["leaf_pos"][leaf, slot].float() - cen[pctx]
        y = b["leaf_val"][leaf, slot].float()
        cu_p = _cu(torch.bincount(pctx, minlength=ctx.n))
        with torch.no_grad():
            nn_t = knn_packed(x, s, cu_p, ctx.cu_t, self.k_enc)                     # (P, k) packed token index
        e_pt = torch.arange(x.shape[0], device=dev).repeat_interleave(self.k_enc)
        e_tk = nn_t.reshape(-1)
        hv = self.val(torch.stack([y, b["leaf_dim3"][leaf].float()], -1))
        rel = (x[e_pt] - s[e_tk]) / lt["h"][ctx.leaf][e_tk, None]
        msg = self.msg(torch.cat([hv[e_pt], self.rel_pe(rel).to(hv.dtype)], -1))
        T = int(ctx.leaf.shape[0])
        pooled = torch.zeros(T, msg.shape[1], device=dev, dtype=torch.float32).index_add_(0, e_tk, msg.float())
        pooled = pooled / torch.bincount(e_tk, minlength=T).clamp_min(1)[:, None]
        t = self.enc_in(torch.cat([pooled, self.abs_pe(s), lt["geo"][ctx.leaf]], -1)).float()   # fp32 residual stream
        for blk in self.enc:
            t = blk(t, ctx.cu_t, ctx.max_t)
        zpre = run_fp32(lambda u: self.head(self.enc_out(u)), t)
        if self.kw.get("quant", "vq") == "cont":
            z = run_fp32(self.continuous_latent, zpre)
            zero = torch.zeros(z.shape[0], dtype=torch.long, device=z.device)
            return dict(z=z, morph_idx=zero, amp_idx=zero)
        z, mi, ai = quantize(self.tok, zpre)
        return dict(z=z, morph_idx=mi, amp_idx=ai)

    def continuous_latent(self, zz):
        """quant='cont': the latent WITHOUT quantization, exactly eval_joint's --bypass-quant map for Ariadne: morphology =
        the l2-normalised pre-snap vector (the cosine VQ's input direction, on the code sphere), amplitude = the bounded,
        unrounded FSQ value; same 9 channels and scales as the quantized latent. No codebook, no commitment loss."""
        tok = self.tok
        zm, za = zz[:, : tok.nm], zz[:, tok.nm:]
        m = F.normalize(zm, dim=-1, eps=1e-6) / tok.morph_q.scale * tok.fsq_scale
        q = tok.amp_q
        a = q.bound(za * q.scale) / (q._levels // 2) / q.scale * tok.amp_scale
        return torch.cat([m, a], dim=-1)

    def stat_heads(self, z):
        return run_fp32(self.head_m, z)[:, 0], run_fp32(self.head_s, z)[:, 0]

    # ── decoder ─────────────────────────────────────────────────────────────
    def decode(self, b, lt, ctx, z):
        """Values (Qc,) fp32 at the context queries ctx.q from the context tokens' quantized latents z (T, 9)."""
        cen = self._centroids(lt, ctx)
        s = lt["s"][ctx.leaf] - cen[ctx.tok_ctx]
        t = self.dec_in(torch.cat([z, self.abs_pe(s), lt["geo"][ctx.leaf]], -1)).float()        # fp32 residual stream
        for blk in self.dec:
            t = blk(t, ctx.cu_t, ctx.max_t)
        ql, qs = b["q_leaf"][ctx.q], b["q_slot"][ctx.q]
        xq = lt["c"][ql] + lt["h"][ql, None] * b["leaf_pos"][ql, qs].float() - cen[ctx.q_ctx]
        dim3 = b["leaf_dim3"][ql].float()[:, None]
        if self.decoder == "global":
            g = dict(cu_q=ctx.cu_q, cu_t=ctx.cu_t, max_q=ctx.max_q, max_t=ctx.max_t)
            xq_e = self.query(torch.cat([self.abs_pe(xq), dim3], -1)).float()
            for blk in self.cross:
                xq_e = blk(xq_e, t, g)
            return run_fp32(self.out, xq_e)[:, 0]
        with torch.no_grad():
            nbr = knn_packed(xq, s, ctx.cu_q, ctx.cu_t, self.k_dec)
        hs = lt["h"][ctx.leaf]
        Q = int(xq.shape[0])
        step = Q if torch.is_grad_enabled() else int(self.q_chunk)       # queries are independent given the tokens
        outs = []
        for a in range(0, Q, max(1, step)):
            e = min(Q, a + step)
            nb = nbr[a:e]
            g = dict(q_nbr=nb, rel_pe=self.rel_pe((xq[a:e, None, :] - s[nb]) / hs[nb][..., None]))
            xq_e = self.query(torch.cat([self.abs_pe(xq[a:e]), dim3[a:e]], -1)).float()
            for blk in self.cross:
                xq_e = blk(xq_e, t, g)
            outs.append(run_fp32(self.out, xq_e)[:, 0])
        return torch.cat(outs) if outs else xq.new_zeros(0)

    # ── training / protocol G ───────────────────────────────────────────────
    def forward_windows(self, b, train=True):
        """One context per window: -> dict(out (Q,), z, morph_idx, amp_idx, m0, s0, mean, logstd) (per batch leaf)."""
        lt = self.leaf_table(b, train)
        ctx = Contexts.windows(b)
        tk = self.encode(b, lt, ctx)
        out = self.decode(b, lt, ctx, tk["z"])
        m0, s0 = self.stat_heads(tk["z"])
        return dict(out=out, z=tk["z"], morph_idx=tk["morph_idx"], amp_idx=tk["amp_idx"], m0=m0, s0=s0,
                    mean=lt["mean"], logstd=lt["logstd"])

    # ── evaluation ──────────────────────────────────────────────────────────
    @torch.no_grad()
    def reconstruct(self, b, chunk=None, phase=None):
        """eval_joint interface: -> (values at the batch queries (Q,), dict(morph_idx, amp_idx) per batch leaf).
        Protocol G: one context per window. Protocol W: windows with more points than the type's training window are
        split into cores, each encoded with a halo; the decoder of each core runs on the final tokens."""
        lt = self.leaf_table(b, train=False)
        if self.eval_protocol == "G":
            ctx = Contexts.windows(b)
            tk = self.encode(b, lt, ctx)
            return self.decode(b, lt, ctx, tk["z"]), dict(morph_idx=tk["morph_idx"], amp_idx=tk["amp_idx"], z=tk["z"])
        ctxs = protocol_w_contexts(b, lt, self.kw["w_points"], self.eval_types)
        L = int(b["leaf_win"].shape[0])
        Z = torch.zeros(L, int(self.kw["code_dim"]) + 1, device=lt["c"].device)
        mi = torch.zeros(L, dtype=torch.long, device=Z.device)
        ai = torch.zeros(L, dtype=torch.long, device=Z.device)
        enc_ctx, core_mask = ctxs["contexts"], ctxs["core"]
        tk = self.encode(b, lt, enc_ctx)
        keep = core_mask
        Z[enc_ctx.leaf[keep]] = tk["z"][keep].float()
        mi[enc_ctx.leaf[keep]] = tk["morph_idx"][keep].long()
        ai[enc_ctx.leaf[keep]] = tk["amp_idx"][keep].long()
        out = torch.zeros(int(b["q_win"].shape[0]), device=Z.device)
        y = self.decode(b, lt, enc_ctx, Z[enc_ctx.leaf])
        out[enc_ctx.q] = y
        return out, dict(morph_idx=mi, amp_idx=ai, z=Z, n_contexts=enc_ctx.n)


# ──────────────────────────────────────────────────────────────────────────────
# protocol W (evaluation): cores by recursive median bisection, halos by L-inf distance to the core box
# ──────────────────────────────────────────────────────────────────────────────
def bisect_cores(c, cnt, cap):
    """Leaf index lists (cores) with at most `cap` points each: recursive median split of leaf centres along the
    longest axis of the current set's box."""
    out, stack = [], [np.arange(len(c))]
    while stack:
        idx = stack.pop()
        if cnt[idx].sum() <= cap or len(idx) <= 1:
            out.append(idx)
            continue
        cc = c[idx]
        ax = int(np.argmax(cc.max(0) - cc.min(0)))
        order = idx[np.argsort(cc[:, ax], kind="stable")]
        cs = np.cumsum(cnt[order])
        k = int(np.clip(np.searchsorted(cs, cs[-1] / 2.0), 1, len(order) - 1))
        stack += [order[:k], order[k:]]
    return out


def core_windows(c, cnt, w_points):
    """-> [(core leaf ids, window leaf ids (core first))]: cores of <= w_points / 2 points, each window = the core plus
    the leaves nearest to the core's box (L-inf) until w_points points."""
    cores = bisect_cores(c, cnt, w_points / 2.0)
    res = []
    for core in cores:
        lo, hi = c[core].min(0), c[core].max(0)
        d = np.maximum(np.maximum(lo - c, c - hi), 0.0).max(1)
        d[core] = -1.0
        order = np.argsort(d, kind="stable")
        cs = np.cumsum(cnt[order])
        n = max(len(core), int(np.searchsorted(cs, w_points, side="right")))
        win = order[:n]
        res.append((core, np.concatenate([core, np.setdiff1d(win, core, assume_unique=False)])))
    return res


def protocol_w_contexts(b, lt, w_points, types_of):
    """Contexts for protocol W over every window of the batch: windows with <= the type's w_points points stay one
    context; bigger ones are split (core_windows). Returns dict(contexts, core (T,) bool: token kept)."""
    dev = lt["c"].device
    nw = int(b["n_win"])
    lw = b["leaf_win"].cpu().numpy()
    qw = b["q_win"].cpu().numpy()
    ql = b["q_leaf"].cpu().numpy()
    cnt = b["leaf_mask"].sum(1).cpu().numpy()
    c = lt["c"].cpu().numpy()
    leaves, cores, qs, nt, nq = [], [], [], [], []
    lstart = np.concatenate([[0], np.cumsum(np.bincount(lw, minlength=nw))])
    qstart = np.concatenate([[0], np.cumsum(np.bincount(qw, minlength=nw))])
    for w in range(nw):
        a, e = int(lstart[w]), int(lstart[w + 1])
        typ = types_of.get(b["meta"][w]["ds"]) if "meta" in b else None
        cap = float(w_points.get(typ, 48000)) if typ else 48000.0
        qa, qe = int(qstart[w]), int(qstart[w + 1])
        if cnt[a:e].sum() <= cap:
            leaves.append(np.arange(a, e)); cores.append(np.ones(e - a, bool))
            qs.append(np.arange(qa, qe)); nt.append(e - a); nq.append(qe - qa)
            continue
        cw = core_windows(c[a:e], cnt[a:e], cap)
        owner = np.empty(e - a, np.int64)
        for k, (core, _) in enumerate(cw):
            owner[core] = k
        qown = owner[ql[qa:qe] - a]
        qord = np.argsort(qown, kind="stable")
        qcnt = np.bincount(qown, minlength=len(cw))
        qoff = np.concatenate([[0], np.cumsum(qcnt)])
        for k, (core, win) in enumerate(cw):
            leaves.append(win + a)
            m = np.zeros(len(win), bool); m[:len(core)] = True
            cores.append(m)
            qs.append(qa + qord[qoff[k]:qoff[k + 1]])
            nt.append(len(win)); nq.append(int(qcnt[k]))
    t = lambda x: torch.as_tensor(np.concatenate(x), device=dev)          # noqa: E731
    ctx = Contexts(t(leaves).long(), _cu(torch.as_tensor(nt, device=dev)), t(qs).long(),
                   _cu(torch.as_tensor(nq, device=dev)))
    return dict(contexts=ctx, core=t(cores).bool())


# ──────────────────────────────────────────────────────────────────────────────
# windows with leaf centres (training sources; eval_joint hook)
# ──────────────────────────────────────────────────────────────────────────────
def _pad3(c):
    c = np.asarray(c, np.float64)
    if c.shape[1] < 3:
        c = np.concatenate([c, np.zeros((len(c), 3 - c.shape[1]))], 1)
    return c.astype(np.float32)


def grid_builder_centres(builder):
    """Leaf centres (L, 3) of a Grid2DBuilder / Grid3DBuilder window (unit square / cube frame; crops: crop frame)."""
    if hasattr(builder, "crop") and builder.crop is not None and not getattr(builder, "whole", True):
        return _pad3(builder.crop.gl.centers)
    return _pad3(builder.gl.centers)


def attach_point_ctr(w, extent):
    """Point window (u_on_device geometry: leaf_c in physical units) -> leaf_ctr = leaf_c / extent."""
    w["leaf_ctr"] = _pad3(np.asarray(w["leaf_c"], np.float64) / float(extent))
    return w


class TokenSetSource(DatasetSource):
    """DatasetSource whose windows carry leaf_ctr (the same windows, the same RNG draws as Ariadne's)."""

    def grid_window(self, rng, comp=None, origin=None):
        w = super().grid_window(rng, comp=comp, origin=origin)
        w["leaf_ctr"] = grid_builder_centres(self.builder)
        return w

    def point_window_of(self, item, rng, n_max, phase=None, fi=None, seed_leaf=None, whole=False):
        w = super().point_window_of(item, rng, n_max, phase=phase, fi=fi, seed_leaf=seed_leaf, whole=whole)
        return attach_point_ctr(w, item.extent)


def build_sources_ts(names, registry, root, split, cfg, codecs=None, strict=None, log=print, exclude=None, spec=None):
    """mixture.build_sources with TokenSetSource (same arguments, same tables)."""
    import ariadne.joint.mixture as MX
    orig = MX.DatasetSource
    MX.DatasetSource = TokenSetSource
    try:
        return MX.build_sources(names, registry, root, split, cfg, codecs=codecs, strict=strict, log=log,
                                exclude=exclude, spec=spec)
    finally:
        MX.DatasetSource = orig


def build_from_checkpoint(ck, device="cpu"):
    m = TokenSetTokenizer.from_config(ck["config"]["model"])
    m.load_state_dict(ck["model"])
    return m.to(device).eval()


def n_params(module) -> int:
    return int(sum(p.numel() for p in module.parameters()))
