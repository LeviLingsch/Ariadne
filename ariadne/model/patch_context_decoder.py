"""Context decoder for the patch GNN tokenizer: a "boundary pass" over the tokens.

Why
---
PatchGNNTokenizer decodes every leaf from its OWN quantized latent only, so neighbouring
leaves never see each other: the reconstruction jumps at every leaf edge (the 4x4 seams
in the RiemannCurved renders) and quantization error cannot be undone from context, which
a conv decoder does through its receptive field. This module keeps the encoder, the two
FSQ quantizers and therefore the tokens bit-identical (same 23.08 bits per leaf) and
replaces only the decoder with one that reads each point from its own AND its
neighbours' tokens.

Pipeline
--------
tokens:   z_j = quantized latent of leaf j (the frozen tokenizer's enc["latent"], 9 dims:
          8 morphology FSQ codes + 1 amplitude code, dequantized to [-1, 1]).
1. Token mixer (TokenMixer). A sparse message-passing GNN over the graph of leaves,
   edges = every leaf within the k-th nearest leaf-CENTRE distance, ties at that distance
   all included (region_patches.knn_edges), so the graph is a function of the geometry
   alone, never of KD-tree order, and a training window gives a complete leaf exactly its
   whole-item neighbours. k = 12 by default: on the interior of a square lattice exactly the
   rings at distance 1, sqrt 2 and 2; next to a domain edge / corner and on quadtrees the
   tie at the 12th distance adds neighbours (Riemann degree 12..17), which the mean
   aggregation absorbs. Edge lists are flat (index_add aggregation), so a whole Cone item
   with ~40k leaves runs in one pass.
   Node input: z_j, the frozen tokenizer's own mean / log-std heads evaluated on z_j
   (deterministic functions of the quantized code), log half-size and log point count.
   Edge input (message j -> i) is scale invariant: rel = (c_j - c_i) / h_i enters as
   FourierPE(rel / rel_scale) (rel_scale = 8 keeps typical neighbour offsets of 2-6 half
   sizes inside one period), sign(rel) * log1p(|rel|) (magnitude for very unequal leaf
   sizes) and log(h_j / h_i). Output: a context vector per leaf.
2. Partition-of-unity point decoder. For a point x, the candidate leaves are ALL leaves j
   whose box expanded by (1 + overlap) contains x (found exactly, per tree level, with an
   L-inf ball query -- see region_patches.pou_pairs; this is the "K nearest centres
   filtered by the expanded box" rule without the K cap, so no candidate is ever dropped
   and continuity is exact even next to large refinement jumps). The point's own leaf
   always qualifies. With u = (x - c_j) / h_j and bump(t) = (1 - t^2)^2 for |t| < 1,
   else 0,
        w_j(x) = prod_d bump(u_d / (1 + overlap)),
        value(x) = sum_j w_j f_j(u_j) / sum_j w_j,
        f_j(u)   = m_j + exp(s_j) * shape(c_j, u)          (field's z-scored space)
   where c_j = [z_j, mixer_j] and m_j, s_j, shape are heads / a FiLM neural field on c_j
   with the same parameterisation as the tokenizer's PatchDecoder. bump is C1 and vanishes
   on the expanded boundary, so every w_j, and hence the value, is continuous (C1 in x
   away from the own-leaf floor below) across leaf boundaries BY CONSTRUCTION, whatever
   the weights. The own leaf gets a floor of OWN_EPS so the normaliser never vanishes (it
   only matters at overlap = 0, where a point on its box face would otherwise get w = 0);
   it perturbs continuity by at most OWN_EPS / sum w ~ 1e-6.
3. Warm start. The field net and the m/s heads take c_j = [z_j, mixer_j]; the columns
   acting on z_j are copied from the trained local decoder and those acting on mixer_j are
   zero, so at step 0 the own-leaf term IS the local decoder, and with overlap = 0 the whole
   model reproduces the local decoder exactly (tested in scripts/train_context_decoder.py
   --selftest). The mixer starts receiving gradient after the first update of those zero
   columns (as in zero-initialised adapters).

What the decoder may see (the bit-accounting invariant)
-------------------------------------------------------
ContextTokenizer.forward passes ONLY enc["latent"] (quantized) to the decoder; the
unquantized patch mean / log-std (enc["mean"], enc["logstd"]) and the true values never
reach it. Its only other inputs are point positions and the leaf tree geometry (centres,
half sizes, point counts), which the local decoder also uses: it is queried at the same
point positions, expressed in the same leaf boxes, and the count is implied by them.

Precision (ariadne/model/mixed_precision.py)
----------------------------------------------
Runs as before in fp32. Under torch.autocast(bfloat16) (train / eval --precision bf16): the index_add_ reductions (mixer
message mean, degree count, PoU numerator / denominator) accumulate in fp32, the stat heads (tokenizer and decoder
head_m / head_s) read the quantized code in fp32 and f = m + exp(s) shape is formed in fp32; the mixer and the FiLM field
run in bf16. The tokens come from the tokenizer's fp32 quantizer island (encoder head + FSQs).
"""
from __future__ import annotations

import bisect
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ariadne.model.mixed_precision import acc_dtype, run_fp32
from ariadne.model.patch_gnn_ae import FourierPE, PatchGNNTokenizer

OWN_EPS = 1e-6
# Encoder chunk budgets in (point, point) PAIRS: the dense PatchEncoder materialises (B, n, n, 64) tensors,
# so a chunk of B leaves trimmed to n points costs B n^2 pairs (~256 B per pair per live tensor).
#   no grad:  2^22 = 16384 leaves x 16^2, the old fixed 16384-leaf chunk at n_max 16 (same peak memory).
#   grad (--finetune-encoder): autograd keeps ~3.5 kB per pair (measured), so 2^20 pairs ~ 3.7 GB per chunk.
ENC_PAIR_BUDGET = 1 << 22
ENC_GRAD_PAIR_BUDGET = 1 << 20
ENC_BAND = 0.9       # a chunk also ends where the (sorted) count drops below ENC_BAND x its largest: <= 23% padding
# ... but only once it holds >= ENC_MIN_PAIRS padded pairs: small training batches (512 leaves at n_max 128) otherwise
# split into ~25 tiny chunks and the encoder becomes launch-bound (RTX 4090, n_max 128, 512 leaves: 49 -> 22 ms no-grad,
# 216 -> 86 ms fine-tune fwd+bwd; unchanged at 4096+ leaves, where the band cut rarely comes before this minimum)
ENC_MIN_PAIRS = 1 << 17
LEGACY_CHUNK = 16384  # the original fixed leaf chunk, kept verbatim where it fits the budget (ContextTokenizer.tokens)


# ──────────────────────────────────────────────────────────────────────────────
# Partition-of-unity weights
# ──────────────────────────────────────────────────────────────────────────────
def bump(t):
    """(1 - t^2)^2 on |t| < 1, 0 outside: C1, zero value and slope at |t| = 1."""
    return (1.0 - t * t).clamp_min(0.0) ** 2


def pou_weight(u, overlap, own=None):
    """u (P, 3) local coords of the point in the candidate leaf's frame (2D: u_z = 0, so the
    third factor is 1). Returns (P,) unnormalised weights."""
    w = bump(u / (1.0 + overlap)).prod(-1)
    if own is not None:
        w = w + OWN_EPS * own.to(w.dtype)
    return w


# ──────────────────────────────────────────────────────────────────────────────
# Token mixer: sparse message passing over the leaf graph
# ──────────────────────────────────────────────────────────────────────────────
class SparseMPLayer(nn.Module):
    """m_ij = MLP(W_q h_i + W_k h_j + W_e e_ij);  h_i <- LN(h_i + MLP([h_i, mean_j m_ij])),
    the tokenizer's MessagePassingLayer on a flat edge list (src j -> dst i)."""

    def __init__(self, d: int, edge_dim: int):
        super().__init__()
        self.q, self.k, self.e = nn.Linear(d, d), nn.Linear(d, d, bias=False), nn.Linear(edge_dim, d, bias=False)
        self.msg = nn.Sequential(nn.GELU(), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.upd = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, d))
        self.norm = nn.LayerNorm(d)

    def forward(self, h, src, dst, e, inv_deg):
        m = self.msg(self.q(h)[dst] + self.k(h)[src] + self.e(e))
        # accumulate in >= fp32: under bf16 autocast h may be the fp32 LayerNorm output while m is bf16 (identical in fp32)
        dt = acc_dtype(h, m)
        agg = torch.zeros(h.shape, device=h.device, dtype=dt).index_add_(0, dst, m.to(dt)) * inv_deg[:, None]
        return self.norm(h + self.upd(torch.cat([h, agg], dim=-1)))


class TokenMixer(nn.Module):
    def __init__(self, node_dim: int, d: int = 128, n_layers: int = 4, out_dim: int = 32,
                 edge_freq: int = 4, rel_scale: float = 8.0):
        super().__init__()
        self.epe, self.rel_scale = FourierPE(edge_freq), float(rel_scale)
        edge_dim = self.epe.out_dim + 3 + 1
        self.embed = nn.Sequential(nn.Linear(node_dim, d), nn.GELU(), nn.Linear(d, d))
        self.layers = nn.ModuleList(SparseMPLayer(d, edge_dim) for _ in range(n_layers))
        self.out = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, out_dim))

    def edge_features(self, rel, logr):
        return torch.cat([self.epe(rel / self.rel_scale), torch.sign(rel) * torch.log1p(rel.abs()),
                          logr[:, None]], dim=-1)

    def forward(self, x, src, dst, rel, logr):
        L = x.shape[0]
        e = self.edge_features(rel, logr)
        dt = acc_dtype(x)                       # >= fp32 (== x.dtype in fp32)
        deg = torch.zeros(L, device=x.device, dtype=dt).index_add_(0, dst, torch.ones_like(dst, dtype=dt))
        inv = 1.0 / deg.clamp_min(1.0)
        h = self.embed(x)
        for layer in self.layers:
            h = layer(h, src, dst, e, inv)
        return self.out(h)


# ──────────────────────────────────────────────────────────────────────────────
# FiLM neural field evaluated on (point, leaf) pairs
# ──────────────────────────────────────────────────────────────────────────────
class PairFieldDecoder(nn.Module):
    """PatchDecoder's exact parameterisation, but evaluated on a flat list of
    (leaf, local coordinate) pairs: the per-leaf projections lat(c) and film(c) are
    computed once per leaf and gathered per pair, layer by layer."""

    def __init__(self, latent_dim: int, width: int = 128, n_layers: int = 4, pe_freq: int = 6):
        super().__init__()
        self.pe, self.n_layers, self.width = FourierPE(pe_freq), n_layers, width
        self.inp = nn.Linear(self.pe.out_dim, width)
        self.lat = nn.Linear(latent_dim, width)
        self.film = nn.Linear(latent_dim, 2 * width * n_layers)
        nn.init.zeros_(self.film.weight); nn.init.zeros_(self.film.bias)
        self.layers = nn.ModuleList(nn.Linear(width, width) for _ in range(n_layers))
        self.out = nn.Linear(width, 1)

    def forward(self, c, leaf, u, gate=None):               # c (L,C)  leaf (P,)  u (P,3)  gate (L,F) opt-in
        L = c.shape[0]
        lat = self.lat(c)
        g = self.film(c).view(L, self.n_layers, 2, self.width)
        h = self.inp(self.pe(u) if gate is None else self.pe(u, gate[leaf])) + lat[leaf]
        for i, lin in enumerate(self.layers):
            h = h + F.gelu(lin(h) * (1 + g[:, i, 0][leaf]) + g[:, i, 1][leaf])
        return self.out(h).squeeze(-1)


def _copy_cols(dst: nn.Linear, src: nn.Linear, n_cols: int):
    """dst.weight[:, :n] <- src.weight, dst.weight[:, n:] <- 0, bias copied."""
    with torch.no_grad():
        dst.weight.zero_()
        dst.weight[:, :n_cols].copy_(src.weight)
        if dst.bias is not None:
            dst.bias.copy_(src.bias)


class ContextDecoder(nn.Module):
    def __init__(self, z_dim: int = 9, ctx_dim: int = 32, mix_d: int = 128, mix_layers: int = 4,
                 dec_width: int = 128, dec_layers: int = 4, pe_freq: int = 6, overlap: float = 0.5,
                 edge_freq: int = 4, rel_scale: float = 8.0, patch_norm: bool = True, compose: str | None = None,
                 compose_tau: float = 0.01):
        super().__init__()
        self.z_dim, self.ctx_dim, self.overlap = z_dim, ctx_dim, float(overlap)
        self.patch_norm = bool(patch_norm)       # False: point value = shape network output (no m + exp(s) *)
        self.mixer = TokenMixer(z_dim + 4, d=mix_d, n_layers=mix_layers, out_dim=ctx_dim,
                                edge_freq=edge_freq, rel_scale=rel_scale) if mix_layers > 0 else None
        C = z_dim + ctx_dim
        self.field = PairFieldDecoder(C, width=dec_width, n_layers=dec_layers, pe_freq=pe_freq)
        self.head_m = nn.Sequential(nn.Linear(C, 64), nn.GELU(), nn.Linear(64, 1))
        self.head_s = nn.Sequential(nn.Linear(C, 64), nn.GELU(), nn.Linear(64, 1))
        self.compose, self.compose_tau = None, float(compose_tau)
        if compose:
            self.enable_compose(compose, compose_tau)

    @torch.no_grad()
    def enable_compose(self, mode: str, tau: float = 0.01):
        """Opt-in composed output (19 Oct 2026; sharp kinks / jumps from one token). The field net gets 3 output channels
        (a, p, q). Each is PoU-blended separately (a as m + exp(s) a, p and q as exp(s) p / q), then
          kink: value = A + sig(P / tau) P + sig(-Q / tau) Q   (~ A + max(0, P) + min(0, Q): continuous, a convex and a
                                                                concave kink, e.g. a thin plate's |y| - t/2 = max of 2 planes)
          gate: value = A + sig(Q / tau) P                     (a jump of size P on the zero level of Q)
        with tau in the z-scored units. Channel a takes the current single output row, p and q start at zero, so the
        decoder's output is unchanged when this is called on a trained model (warm start). Blending the channels before
        composing keeps each continuous across leaves while the kink / jump stays sharp."""
        if mode not in ("kink", "gate"):
            raise ValueError(f"compose {mode!r}: kink | gate")
        old = self.field.out
        new = nn.Linear(old.in_features, 3).to(device=old.weight.device, dtype=old.weight.dtype)
        nn.init.zeros_(new.weight)
        nn.init.zeros_(new.bias)
        new.weight[0].copy_(old.weight[0])
        new.bias[0].copy_(old.bias[0])
        self.field.out = new
        self.compose, self.compose_tau = mode, float(tau)

    def _compose_blend(self, m, s, shape, w, p_pt, p_leaf, n_pts, dt):
        """point_values' blend for the composed output (enable_compose) -> (n_pts,)."""
        sh = shape.to(dt)
        if self.patch_norm:
            e = s.to(dt).exp()[p_leaf]
            ch = torch.stack([m.to(dt)[p_leaf] + e * sh[:, 0], e * sh[:, 1], e * sh[:, 2]], dim=1)
        else:
            ch = sh
        w = w.to(dt)
        num = torch.zeros(n_pts, 3, device=ch.device, dtype=dt).index_add_(0, p_pt, w[:, None] * ch)
        den = torch.zeros(n_pts, device=ch.device, dtype=dt).index_add_(0, p_pt, w)
        a, p, q = (num / den.clamp_min(1e-12)[:, None]).unbind(1)
        t = self.compose_tau
        if self.compose == "kink":
            return a + torch.sigmoid(p / t) * p + torch.sigmoid(-q / t) * q
        return a + torch.sigmoid(q / t) * p

    @torch.no_grad()
    def warm_start(self, tok: PatchGNNTokenizer):
        """Copy the local decoder into the z-columns, zero the mixer columns."""
        n = self.z_dim
        d, f = tok.dec, self.field
        if (d.width, d.n_layers) != (f.width, f.n_layers) or d.pe.out_dim != f.pe.out_dim:
            raise ValueError("warm start needs dec_width / dec_layers / pe_freq equal to the tokenizer's")
        f.inp.load_state_dict(d.inp.state_dict())
        _copy_cols(f.lat, d.lat, n)
        _copy_cols(f.film, d.film, n)
        for a, b in zip(f.layers, d.layers):
            a.load_state_dict(b.state_dict())
        f.out.load_state_dict(d.out.state_dict())
        for mine, theirs in ((self.head_m, tok.head_m), (self.head_s, tok.head_s)):
            _copy_cols(mine[0], theirs[0], n)
            mine[2].load_state_dict(theirs[2].state_dict())

    def leaf_context(self, z, m0, s0, logh, logn, src, dst, rel, logr, use_mixer: bool = True):
        """-> c (L, z_dim + ctx_dim), m (L,), s (L,)."""
        if self.mixer is not None and use_mixer:
            x = torch.cat([z, m0[:, None], s0[:, None], logh[:, None], logn[:, None]], dim=-1)
            cm = self.mixer(x, src, dst, rel, logr)
        else:
            cm = z.new_zeros(z.shape[0], self.ctx_dim)
        c = torch.cat([z, cm], dim=-1)
        # stat heads in fp32 under bf16 autocast (mixed_precision.run_fp32; identity in fp32)
        return c, run_fp32(self.head_m, c)[:, 0], run_fp32(self.head_s, c)[:, 0].clamp(-12.0, 6.0)

    def point_values(self, c, m, s, p_pt, p_leaf, p_u, p_own, n_pts, chunk: int | None = None, gate=None):
        """PoU blend over (point, candidate leaf) pairs -> (n_pts,) in the z-scored space. gate (L, F): opt-in per-leaf
        band limit of the field's FourierPE (None = off)."""
        w = pou_weight(p_u, self.overlap, p_own)
        P = p_leaf.shape[0]
        fk = {} if gate is None else dict(gate=gate)
        if chunk is None or P <= chunk:
            shape = self.field(c, p_leaf, p_u, **fk)
        else:
            shape = torch.cat([self.field(c, p_leaf[i:i + chunk], p_u[i:i + chunk], **fk) for i in range(0, P, chunk)])
        # blend in >= fp32 (under bf16 autocast the field output is bf16 and w fp32; identical in fp32)
        dt = acc_dtype(m, s, shape, w)
        if self.compose:
            return self._compose_blend(m, s, shape, w, p_pt, p_leaf, n_pts, dt)
        f = (m.to(dt)[p_leaf] + s.to(dt).exp()[p_leaf] * shape.to(dt)) if self.patch_norm else shape.to(dt)
        w = w.to(dt)
        num = torch.zeros(n_pts, device=f.device, dtype=dt).index_add_(0, p_pt, w * f)
        den = torch.zeros(n_pts, device=f.device, dtype=dt).index_add_(0, p_pt, w)
        return num / den.clamp_min(1e-12)


# ──────────────────────────────────────────────────────────────────────────────
# Frozen tokenizer + context decoder
# ──────────────────────────────────────────────────────────────────────────────
def load_tokenizer(path, dev):
    """Same as scripts/eval_tok_pointclouds.py::load_tok."""
    ck = torch.load(path, map_location=dev)
    m = PatchGNNTokenizer(**ck["config"]["tok_kw"]).to(dev)
    m.load_state_dict(ck["model"]); m.eval()
    return m


def _valid_first(pos, val, mask):
    """-> (pos, val, mask, count) with every leaf's valid slots first (padding after). The
    region_patches / canonical() layout already is (slot < count valid), so this only checks;
    other layouts are gathered, keeping the valid points' order."""
    cnt = mask.sum(1)
    n = mask.shape[1]
    if bool((mask == (torch.arange(n, device=mask.device)[None] < cnt[:, None])).all()):
        return pos, val, mask, cnt
    perm = torch.sort((~mask).to(torch.int8), dim=1, stable=True).indices
    return (pos.gather(1, perm[..., None].expand_as(pos)), val.gather(1, perm), mask.gather(1, perm), cnt)


def _encode3(tok, pos, val, mask):
    enc = tok.encode(pos, val, mask)
    return enc["latent"], enc["morph_idx"], enc["amp_idx"]


def encode_leaves(tok: PatchGNNTokenizer, pos, val, mask, pair_budget: int = ENC_PAIR_BUDGET,
                  grad_checkpoint: bool = False, min_pairs: int = ENC_MIN_PAIRS):
    """tok.encode on a padded leaf batch, memory-bounded: -> (latent (L, C), morph_idx (L,), amp_idx (L,))
    in the input leaf order.

    The encoder is dense per leaf ((B, n, n, d) with n = the padded size) and exactly masked
    (adjacency from the mask, masked mean / attention pooling), so in exact arithmetic a leaf's code
    does not depend on its padding (fp64: raw outputs equal the padded encode to ~1e-15). In fp32 the
    trimmed rows change reduction lengths (e.g. the masked mean in tok._stats), so the raw output
    differs from the padded encode at rounding level -- most on constant leaves at the 1e-4 std
    floor, where a 1-ulp change of the mean is amplified by 1/std = 1e4 (up to ~1e-3 on GPU) -- and a
    few leaves per 1e4 can land in a neighbouring FSQ bin (0 on the CPU test batches; 2-3 of 4096 on a
    GPU n256 window batch). Training and evaluation both use this path, so the decoder always sees
    consistent tokens. Leaves are sorted by valid-point count (descending, stable) and cut into
    chunks of B leaves with B * m^2 <= pair_budget, m = the chunk's largest count (a single leaf if
    m^2 alone exceeds it), also ending where the count drops below ENC_BAND * m once the chunk holds
    min(min_pairs, pair_budget) padded pairs (fewer launches for small batches); each chunk is
    trimmed to its first m slots, encoded, and the results are scattered back. When everything
    fits in ONE chunk with nothing to trim (m = n), the original tensors are encoded in one call.

    grad_checkpoint (fine-tuning the encoder): with more than one chunk, each chunk runs under
    torch.utils.checkpoint (non-reentrant), so only one chunk's activations are alive at a time
    (recomputed in backward); the FSQ straight-through gradient passes as usual. A batch that
    fits in one chunk is encoded without checkpointing (its activations are within the budget)."""
    L, n = mask.shape
    if L == 0:
        return _encode3(tok, pos, val, mask)
    pos, val, mask, cnt = _valid_first(pos, val, mask)
    cs, order = torch.sort(cnt, descending=True, stable=True)
    cs = cs.tolist()
    m0 = max(int(cs[0]), 1)
    if L * m0 * m0 <= pair_budget and m0 == n:
        return _encode3(tok, pos, val, mask)
    neg, spans, i = [-c for c in cs], [], 0
    while i < L:
        m = max(int(cs[i]), 1)
        jmax = min(L, i + max(1, pair_budget // (m * m)))
        jmin = min(jmax, i + max(1, -(-min_pairs // (m * m))))                # >= min_pairs of padded work
        j = max(jmin, bisect.bisect_right(neg, -ENC_BAND * m, i + 1, jmax))   # then stop where counts < ENC_BAND m
        spans.append((i, j, m))
        i = j
    ckpt = grad_checkpoint and len(spans) > 1 and torch.is_grad_enabled()
    lats, mis, ais = [], [], []
    for i, j, m in spans:
        sel = order[i:j]
        args = (pos[sel, :m], val[sel, :m], mask[sel, :m])
        if ckpt:
            lat, mi, ai = checkpoint(_encode3, tok, *args, use_reentrant=False)
        else:
            lat, mi, ai = _encode3(tok, *args)
        lats.append(lat); mis.append(mi); ais.append(ai)
    inv = torch.empty_like(order)
    inv[order] = torch.arange(L, device=order.device)
    return torch.cat(lats)[inv], torch.cat(mis)[inv], torch.cat(ais)[inv]


class ContextTokenizer(nn.Module):
    """Batch keys (region_patches contract):
      leaf_pos (L,n,3) leaf_val (L,n) leaf_mask (L,n)        -> encoder (tokens)
      leaf_logh (L,) leaf_logn (L,)                           -> mixer node geometry
      e_src e_dst (E,) e_rel (E,3) e_logr (E,)                -> mixer edges
      p_pt p_leaf (P,) p_u (P,3) p_own (P,)                   -> PoU pairs
      q_val (Q,) q_leaf (Q,) q_slot (Q,)                      -> targets / local baseline
    The encoder sees leaf_val; the decoder sees only the quantized latent + geometry."""

    def __init__(self, tok: PatchGNNTokenizer, dec: ContextDecoder, finetune_encoder: bool = False,
                 pair_budget: int = ENC_PAIR_BUDGET, grad_pair_budget: int = ENC_GRAD_PAIR_BUDGET):
        super().__init__()
        if tok.mode != "learned":
            raise ValueError("context decoder is built for the learned-mode tokenizer")
        self.tok, self.dec, self.finetune_encoder = tok, dec, finetune_encoder
        self.pair_budget, self.grad_pair_budget = int(pair_budget), int(grad_pair_budget)
        for p in self.tok.parameters():
            p.requires_grad_(False)
        if finetune_encoder:
            for p in self.tok.enc.parameters():
                p.requires_grad_(True)

    def train(self, mode: bool = True):
        super().train(mode)
        self.tok.eval()                    # no dropout / norm statistics in the tokenizer anyway
        return self

    def tokens(self, leaf_pos, leaf_val, leaf_mask, pair_budget: int | None = None, graph=None):
        """-> (z quantized latent (L, 9), morph_idx (L,), amp_idx (L,)). Leaf-local: each
        token depends only on its own leaf's points, exactly as in the local tokenizer.
        graph (the batch dict) is ignored here; the encoder-context subclass
        (patch_encoder_context.EncCtxTokenizer, Track B3) needs it, so callers pass graph=b.
        Encoded by encode_leaves (count-sorted, trimmed chunks under a pair budget), except where
        the original padded 16384-leaf chunks fit the budget (n_max <= 16), which run unchanged. Gradients
        flow into the encoder only when fine-tuning, in train mode, and with grad enabled by the
        caller (a torch.no_grad() block, e.g. the training log's local reference, is respected);
        that path checkpoints each chunk under grad_pair_budget."""
        grad = self.finetune_encoder and self.training and torch.is_grad_enabled()
        budget = pair_budget or (self.grad_pair_budget if grad else self.pair_budget)
        n = leaf_mask.shape[1]
        with (torch.enable_grad() if grad else torch.no_grad()):
            if LEGACY_CHUNK * n * n <= (pair_budget or self.pair_budget):
                # n_max <= 16 at the default budget (Riemann 4x4 blocks, Cone n16): the original padded
                # 16384-leaf chunks already fit, so they are kept VERBATIM and the tokens stay bit-identical
                # to earlier runs / checkpoints (on GPU a GEMM's low bits depend on its shape: re-chunking a
                # Cone n16 item flipped 1 amp code in 39.5k leaves)
                zs, mi, ai = [], [], []
                for i in range(0, leaf_pos.shape[0], LEGACY_CHUNK):
                    enc = self.tok.encode(leaf_pos[i:i + LEGACY_CHUNK], leaf_val[i:i + LEGACY_CHUNK],
                                          leaf_mask[i:i + LEGACY_CHUNK])
                    zs.append(enc["latent"]); mi.append(enc["morph_idx"]); ai.append(enc["amp_idx"])
                return torch.cat(zs), torch.cat(mi), torch.cat(ai)
            return encode_leaves(self.tok, leaf_pos, leaf_val, leaf_mask, pair_budget=budget, grad_checkpoint=grad)

    def decode(self, z, b, use_mixer: bool = True, chunk: int | None = None):
        """Context decode of the query points from the quantized latents z only."""
        # the tokenizer's frozen stat heads, evaluated on the QUANTIZED code: node features (fp32 under bf16 autocast)
        m0, s0 = run_fp32(self.tok.head_m, z)[:, 0], run_fp32(self.tok.head_s, z)[:, 0]
        c, m, s = self.dec.leaf_context(z, m0, s0, b["leaf_logh"], b["leaf_logn"], b["e_src"], b["e_dst"],
                                        b["e_rel"], b["e_logr"], use_mixer=use_mixer)
        return self.dec.point_values(c, m, s, b["p_pt"], b["p_leaf"], b["p_u"], b["p_own"], int(b["n_q"]),
                                     chunk=chunk)

    @torch.no_grad()
    def local(self, z, b, chunk: int = 16384, point_budget: int = 1 << 22):
        """The tokenizer's own (patch-local) decoder at the query points. O(L n) (a point-wise
        field on every padded slot): chunks of at most `chunk` leaves and point_budget slots,
        i.e. <= 2^22 x dec_width floats (2 GB) per live tensor; n <= 256 keeps 16384 leaves."""
        chunk = max(1, min(chunk, point_budget // max(1, b["leaf_pos"].shape[1])))
        out = []
        for i in range(0, z.shape[0], chunk):
            out.append(self.tok.decode({"latent": z[i:i + chunk]}, b["leaf_pos"][i:i + chunk])[0])
        rec = torch.cat(out)
        return rec[b["q_leaf"], b["q_slot"]]

    def forward(self, b, use_mixer: bool = True, chunk: int | None = None):
        z, _, _ = self.tokens(b["leaf_pos"], b["leaf_val"], b["leaf_mask"], graph=b)
        return self.decode(z, b, use_mixer=use_mixer, chunk=chunk)


def build_context_model(ck, dev, tok=None):
    """Rebuild a ContextTokenizer from a train_context_decoder.py checkpoint dict."""
    cfg = ck["config"]
    if cfg.get("enc_ctx_kw"):                        # Track B3: encoder-side context (tokens need the graph)
        from ariadne.model.patch_encoder_context import build_encctx_model
        return build_encctx_model(ck, dev, tok)
    if tok is None:
        tok = PatchGNNTokenizer(**cfg["tok_kw"]).to(dev)
        tok.load_state_dict(ck["tok"])
    dec = ContextDecoder(**cfg["dec_kw"]).to(dev)
    dec.load_state_dict(ck["model"])
    m = ContextTokenizer(tok, dec, finetune_encoder=False).to(dev)
    m.eval()
    return m


def load_context_model(path, dev):
    return build_context_model(torch.load(path, map_location=dev), dev)
