"""The unified (joint) patch-graph tokenizer: ONE set of weights for 2D/3D grids, 2D meshes, 3D surfaces, 3D volumes.

Architecture = the validated recipe (JOINT_TRAINER_DESIGN.md section 2), built from the existing modules by import only:

  points of leaf i --> per-patch GNN encoder (PatchGNNTokenizer.enc, dense within the leaf)      -> f_i (2 d + 2)
  f, leaf graph    --> JointEncoderContext (TokenMixer on the kNN leaf graph, 2 hops, zero-init)  f'_i = f_i + D_i
  f'_i             --> encoder head --> morph FSQ [5,4,4,3,3,3,2,2] + amplitude FSQ 1024 = token z_i (23.08 bits)
  z, leaf graph    --> JointContextDecoder: TokenMixer on [z, m0, s0, log h, log n, dim3] + partition-of-unity field

One token per leaf per scalar field. The decoder reads only the quantized latents and the geometry.

Dimension flag (no dataset / type id): dim3 = 1 for ambient-3D data (3D grids, surfaces, volumes), 0 for 2D. It enters
  * the per-patch encoder's point embedding: feat = [normalised residual, dim3] (tok.enc.embed[0] gets one more input
    column; the module is otherwise PatchEncoder unchanged),
  * the encoder-context node input [f, log h, log n, dim3],
  * the decoder-mixer node input [z, m0, s0, log h, log n, dim3].
log h is the leaf half-size RELATIVE to the item's extent (longest bounding-box side; the grid domain is the unit
square / cube), so no input depends on a dataset's physical units.

Precision (bf16 autocast in training and eval; ariadne/model/mixed_precision.py): the encoder head and both FSQs
(pre_quant / quantize), the WHOLE encoder-context layer (run_fp32: autocast off, inputs cast to fp32; user decision
30 Sep 2026: in bf16 it changes 11-30 % of codes), the tokenizer and decoder stat heads, m + exp(s) shape and the PoU
blend run in fp32; every index_add_ accumulates in fp32. The per-patch GNN body, the decoder mixer and the FiLM field run
in bf16. TF32 must be off in the calling script so these islands are true fp32.

Two-phase schedule (section 2.4): phase A trains the patch-local tokenizer (tok.encode-equivalent + local PatchDecoder,
no encoder context, no context decoder); switch_to_phase_b() warm-starts the context decoder from the local decoder
(function-preserving: field and heads copy it, mixer columns zero) and the encoder context starts at f' = f (zero-init
output), so the model at the switch equals the phase-A tokenizer; the local decoder is frozen afterwards.
"""
from __future__ import annotations

import bisect
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ariadne.model.mixed_precision import acc_dtype, run_fp32
from ariadne.model.patch_context_decoder import (ENC_BAND, ENC_GRAD_PAIR_BUDGET, ENC_MIN_PAIRS, ENC_PAIR_BUDGET,
                                                 ContextDecoder, TokenMixer, pou_weight)
from ariadne.model.patch_encoder_context import EncoderContext, feature_dim, patch_features, pre_quant, quantize
from ariadne.model.patch_gnn_ae import PatchGNNTokenizer, nyquist_gate
from ariadne.joint.continuous import ContinuousFSQ, ContinuousSphere
from ariadne.joint.ibq import IndexBackpropQuantize
from ariadne.joint.vq import CosineVQ

TOK_KW = dict(mode="learned", fsq_L=[5, 4, 4, 3, 3, 3, 2, 2], fsq_scale=10.0, amp_L=1024, amp_scale=0.1, d=64,
              n_layers=3, dec_width=128, dec_layers=4, knn=None, pe_freq=6, std_floor=1e-4, aux_weight=0.1)
ENC_CTX_KW = dict(d=128, n_layers=2, edge_freq=4, rel_scale=8.0)
DEC_KW = dict(z_dim=9, ctx_dim=32, mix_d=128, mix_layers=4, dec_width=128, dec_layers=4, pe_freq=6, overlap=0.5,
              edge_freq=4, rel_scale=8.0)
S_CLAMP = (-12.0, 6.0)          # ContextDecoder.leaf_context's clamp of the decoder log-std
# Training memory guard for the context decoder's point field (3 Oct 2026: the 4x-wide Ariadne_v2 ran out of memory on
# rare surface micro-batches with many PoU pairs). When the field's saved activations for a micro-batch are estimated
# above FIELD_GRAD_BYTES, the field runs in checkpointed chunks of FIELD_GRAD_CHUNK pairs: identical values, only that
# micro-batch pays a recompute in backward.
FIELD_GRAD_BYTES = 6 * 2 ** 30
FIELD_GRAD_CHUNK = 1 << 16


def _pair_field(field, lat, g, leaf, u, gate=None):
    """PairFieldDecoder.forward on (leaf, u) pairs from its per-leaf projections lat = field.lat(c) and
    g = field.film(c).view(L, n_layers, 2, width): the same operations, split out so that pair chunks can be
    checkpointed while the per-leaf projections are computed once. gate (L, F): opt-in band limit (None = off)."""
    h = field.inp(field.pe(u) if gate is None else field.pe(u, gate[leaf])) + lat[leaf]
    for i, lin in enumerate(field.layers):
        h = h + F.gelu(lin(h) * (1 + g[:, i, 0][leaf]) + g[:, i, 1][leaf])
    return field.out(h).squeeze(-1)


def bits_per_token(tok_kw=None):
    kw = dict(TOK_KW, **(tok_kw or {}))
    learned = kw.get("vq") or kw.get("ibq")
    morph = int(learned["num_codes"]) if learned else math.prod(int(x) for x in kw["fsq_L"])
    return math.log2(morph) + math.log2(int(kw["amp_L"]))


class JointEncoderContext(EncoderContext):
    """EncoderContext with the dim3 flag as one more node column: f' = f + TokenMixer([f, log h, log n, dim3]),
    last layer zero-initialised (f' = f at init). no_edges=True (module) or forward(..., no_messages=True) gives the
    empty-edge path (the messages-removed diagnostic of the collapse monitor)."""

    def __init__(self, feat_dim: int, d: int = 128, n_layers: int = 2, edge_freq: int = 4, rel_scale: float = 8.0,
                 no_edges: bool = False):
        super().__init__(feat_dim, d=d, n_layers=n_layers, edge_freq=edge_freq, rel_scale=rel_scale, no_edges=no_edges)
        self.mixer = TokenMixer(feat_dim + 3, d=d, n_layers=n_layers, out_dim=feat_dim, edge_freq=edge_freq,
                                rel_scale=rel_scale)
        last = self.mixer.out[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def forward(self, f, logh, logn, dim3, src, dst, rel, logr, no_messages: bool = False):
        if self.no_edges or no_messages:
            src, dst, rel, logr = src[:0], dst[:0], rel[:0], logr[:0]
        x = torch.cat([f, logh[:, None].to(f.dtype), logn[:, None].to(f.dtype), dim3[:, None].to(f.dtype)], dim=-1)
        return f + self.mixer(x, src, dst, rel, logr)


class JointContextDecoder(ContextDecoder):
    """ContextDecoder whose mixer node input carries dim3: [z, m0, s0, log h, log n, dim3]. warm_start / point_values /
    the field and heads are inherited unchanged. no_edges=True (ablation, train_joint --dec-no-edges): the mixer gets
    an empty edge list, so its context vector depends on the leaf's own token only (same parameters; PoU blend kept)."""

    def __init__(self, z_dim: int = 9, ctx_dim: int = 32, mix_d: int = 128, mix_layers: int = 4, dec_width: int = 128,
                 dec_layers: int = 4, pe_freq: int = 6, overlap: float = 0.5, edge_freq: int = 4,
                 rel_scale: float = 8.0, patch_norm: bool = True, compose: str | None = None,
                 compose_tau: float = 0.01, no_edges: bool = False):
        super().__init__(z_dim=z_dim, ctx_dim=ctx_dim, mix_d=mix_d, mix_layers=mix_layers, dec_width=dec_width,
                         dec_layers=dec_layers, pe_freq=pe_freq, overlap=overlap, edge_freq=edge_freq,
                         rel_scale=rel_scale, patch_norm=patch_norm, compose=compose, compose_tau=compose_tau)
        if mix_layers > 0:
            self.mixer = TokenMixer(z_dim + 5, d=mix_d, n_layers=mix_layers, out_dim=ctx_dim, edge_freq=edge_freq,
                                    rel_scale=rel_scale)
        self.no_edges = bool(no_edges)

    def leaf_context_dim(self, z, m0, s0, logh, logn, dim3, src, dst, rel, logr, use_mixer: bool = True):
        """-> c (L, z_dim + ctx_dim), m (L,), s (L,) clamped, s_raw (L,) (for the clamp statistics)."""
        if self.mixer is not None and use_mixer:
            if self.no_edges:                    # ablation: no messages between leaves
                src, dst, rel, logr = src[:0], dst[:0], rel[:0], logr[:0]
            x = torch.cat([z, m0[:, None], s0[:, None], logh[:, None], logn[:, None], dim3[:, None]], dim=-1)
            cm = self.mixer(x, src, dst, rel, logr)
        else:
            cm = z.new_zeros(z.shape[0], self.ctx_dim)
        c = torch.cat([z, cm], dim=-1)
        m = run_fp32(self.head_m, c)[:, 0]
        s_raw = run_fp32(self.head_s, c)[:, 0]
        return c, m, s_raw.clamp(*S_CLAMP), s_raw

    def point_values(self, c, m, s, p_pt, p_leaf, p_u, p_own, n_pts, chunk: int | None = None, gate=None):
        """ContextDecoder.point_values, except that with gradients on and an estimated field activation size above
        FIELD_GRAD_BYTES (about 12 bytes per pair, channel and layer in bf16) the field runs in checkpointed chunks.
        gate (L, F): the opt-in per-leaf band limit of the field's FourierPE; required when the model was built with
        tok_kw pe_gate (self.pe_gate), None otherwise."""
        if getattr(self, "pe_gate", None) and gate is None:
            raise ValueError("this decoder was trained with a band-limited field (pe_gate): pass gate (JointTokenizer"
                             ".leaf_gate), e.g. through JointTokenizer.decode_ctx")
        f = self.field
        P = int(p_leaf.shape[0])
        if not torch.is_grad_enabled() or 12 * P * f.width * f.n_layers <= FIELD_GRAD_BYTES:
            fk = {} if gate is None else dict(gate=gate)
            return super().point_values(c, m, s, p_pt, p_leaf, p_u, p_own, n_pts, chunk=chunk, **fk)
        w = pou_weight(p_u, self.overlap, p_own)
        lat = f.lat(c)
        g = f.film(c).view(c.shape[0], f.n_layers, 2, f.width)
        k = FIELD_GRAD_CHUNK
        shape = torch.cat([checkpoint(_pair_field, f, lat, g, p_leaf[i:i + k], p_u[i:i + k], gate, use_reentrant=False)
                           for i in range(0, P, k)])
        dt = acc_dtype(m, s, shape, w)                   # the blend exactly as ContextDecoder.point_values
        if self.compose:                                 # opt-in composed output (ContextDecoder.enable_compose)
            return self._compose_blend(m, s, shape, w, p_pt, p_leaf, n_pts, dt)
        fv = (m.to(dt)[p_leaf] + s.to(dt).exp()[p_leaf] * shape.to(dt)) if self.patch_norm else shape.to(dt)
        w = w.to(dt)
        num = torch.zeros(n_pts, device=fv.device, dtype=dt).index_add_(0, p_pt, w * fv)
        den = torch.zeros(n_pts, device=fv.device, dtype=dt).index_add_(0, p_pt, w)
        return num / den.clamp_min(1e-12)


def _leaf_feats(tok, pos, val, mask, d3, pe_gate=None):
    """PatchGNNTokenizer.encode (learned mode) up to the encoder head, with the dim3 column in the point features:
    -> f (L, 2 d + 2), mean (L,), logstd (L,). Same stats / normalised residual / context as tok.encode.
    pe_gate='nyquist' (opt-in): the point and edge FourierPE band-limited per leaf by its point count (nyquist_gate)."""
    mean, std = tok._stats(val, mask)
    logstd = std.log()
    mk = mask.to(val.dtype)
    if getattr(tok, "patch_norm", True):
        resid = (val - mean) / std * mk
        ctx = torch.cat([mean, logstd], dim=-1)
    else:                             # ablation: raw values in, no patch statistics as context
        resid, ctx = val * mk, torch.zeros_like(torch.cat([mean, logstd], dim=-1))
    feat = torch.stack([resid, d3[:, None].to(val.dtype) * mk], dim=-1)
    if pe_gate:
        logn = mask.sum(1).clamp_min(1).float().log()
        gk = dict(gate=nyquist_gate(logn, d3, tok.enc.pe.freqs.numel()),
                  egate=nyquist_gate(logn, d3, tok.enc.epe.freqs.numel()))
        f = patch_features(tok.enc, pos, feat, mask, ctx=ctx, **gk)
    else:
        f = patch_features(tok.enc, pos, feat, mask, ctx=ctx)
    return f, mean[:, 0], logstd[:, 0]


class JointTokenizer(nn.Module):
    """Batch contract = region_patches.collate + leaf_dim3 (L,) f32, leaf_win (L,) i64, leaf_scored (L,) bool
    (ariadne/joint/windows.collate_windows); p_u / p_own filled (fill_pou_on_device for point windows)."""

    def __init__(self, tok_kw=None, enc_ctx_kw=None, dec_kw=None, pair_budget: int = ENC_PAIR_BUDGET,
                 grad_pair_budget: int = ENC_GRAD_PAIR_BUDGET):
        super().__init__()
        self.tok_kw = dict(TOK_KW, **(tok_kw or {}))
        self.enc_ctx_kw = dict(ENC_CTX_KW, **(enc_ctx_kw or {}))
        self.dec_kw = dict(DEC_KW, **(dec_kw or {}))
        if self.tok_kw["mode"] != "learned":
            raise ValueError("the joint tokenizer uses the learned-mode PatchGNNTokenizer")
        tk = dict(self.tok_kw)
        vq = tk.pop("vq", None)              # learned morph codebook (joint/vq.py) instead of the morph FSQ
        ibq = tk.pop("ibq", None)            # or an IBQ codebook (joint/ibq.py)
        cont = bool(tk.pop("continuous", False))   # ablation: no quantization (joint/continuous.py)
        # opt-in band limit of every in-leaf FourierPE (encoder points + edges, local + context decoder fields), 7 Nov
        # 2026 (renders/queryable_field): None = off (Ariadne), 'nyquist' = nyquist_gate per leaf
        self.pe_gate = tk.pop("pe_gate", None)
        if self.pe_gate not in (None, "nyquist"):
            raise ValueError(f"tok_kw pe_gate {self.pe_gate!r}: None | 'nyquist'")
        if vq and ibq:
            raise ValueError("tok_kw sets both vq and ibq")
        if cont and ibq:
            raise ValueError("continuous latents: cosine-VQ or FSQ morphology only")
        if vq or ibq:
            tk["fsq_L"] = [2] * int((vq or ibq)["dim"])   # placeholder: sets the morph width nm = dim; replaced below
        self.tok = PatchGNNTokenizer(**tk)
        if vq:
            self.tok.morph_q = CosineVQ(scale=self.tok.fsq_scale, **vq)
        if ibq:
            self.tok.morph_q = IndexBackpropQuantize(scale=self.tok.fsq_scale, **ibq)
        if cont:     # built after the quantizers they replace, so the random initialisation matches the quantized model
            self.tok.morph_q = (ContinuousSphere(dim=int(vq["dim"]), scale=self.tok.fsq_scale) if vq
                                else ContinuousFSQ(self.tok.morph_q))
            self.tok.amp_q = ContinuousFSQ(self.tok.amp_q)
        e0 = self.tok.enc.embed[0]
        self.tok.enc.embed[0] = nn.Linear(e0.in_features + 1, e0.out_features)       # [resid, dim3, PE(pos)]
        self.enc_ctx = JointEncoderContext(feature_dim(self.tok), **self.enc_ctx_kw)
        self.dec = JointContextDecoder(**self.dec_kw)
        self.dec.pe_gate = self.pe_gate          # point_values refuses to decode without the gate when it is set
        if self.dec_kw["z_dim"] != self.tok.nm + 1:
            raise ValueError("dec_kw z_dim must equal the token width (morph channels + 1)")
        self.pair_budget, self.grad_pair_budget = int(pair_budget), int(grad_pair_budget)
        self.phase = "A"

    # ── bookkeeping ─────────────────────────────────────────────────────────
    def config(self):
        return dict(tok_kw=self.tok_kw, enc_ctx_kw=self.enc_ctx_kw, dec_kw=self.dec_kw, dim_flag="dim3",
                    bits_per_token=bits_per_token(self.tok_kw), pair_budget=self.pair_budget,
                    grad_pair_budget=self.grad_pair_budget)

    @classmethod
    def from_config(cls, cfg):
        return cls(cfg["tok_kw"], cfg["enc_ctx_kw"], cfg["dec_kw"], cfg.get("pair_budget", ENC_PAIR_BUDGET),
                   cfg.get("grad_pair_budget", ENC_GRAD_PAIR_BUDGET))

    def param_groups(self):
        """{G1 tokenizer (encoder incl. embed + head, tokenizer stat heads, an IBQ codebook), G1d local decoder, G2 context decoder,
        G3 encoder context}: disjoint and complete."""
        enc = list(self.tok.enc.parameters()) + list(self.tok.head_m.parameters()) + list(self.tok.head_s.parameters())
        enc += list(self.tok.morph_q.parameters())      # an IBQ codebook (FSQ and the cosine-VQ codebook have none)
        groups = dict(tok=enc, tok_dec=list(self.tok.dec.parameters()), dec=list(self.dec.parameters()),
                      enc_ctx=list(self.enc_ctx.parameters()))
        ids = [id(p) for g in groups.values() for p in g]
        if len(ids) != len(set(ids)) or len(ids) != len(list(self.parameters())):
            raise RuntimeError("parameter groups are not a partition of the model's parameters")
        return groups

    def switch_to_phase_b(self):
        """Warm-start the context decoder from the local decoder (field + stat-head z-columns copied, mixer columns 0)
        and freeze the local decoder. The encoder context is untouched (zero-init output unless trained)."""
        self.dec.warm_start(self.tok)
        self.freeze_local_decoder()
        self.phase = "B"

    def freeze_local_decoder(self):
        for p in self.tok.dec.parameters():
            p.requires_grad_(False)

    # ── encoder ─────────────────────────────────────────────────────────────
    def features(self, pos, val, mask, d3, grad: bool, pair_budget: int | None = None):
        """Per-leaf features f (L, 2 d + 2), patch mean (L,), log-std (L,), leaf-local. Leaves are count-sorted and cut
        into chunks of B leaves with B m^2 <= budget (m = the chunk's largest count; also ending where counts drop
        below ENC_BAND m once ENC_MIN_PAIRS padded pairs are in), trimmed to m slots; with grad and > 1 chunk each chunk
        is checkpointed (only one chunk's activations alive). Leaves must have their valid slots first."""
        L, n = mask.shape
        budget = int(pair_budget or (self.grad_pair_budget if grad else self.pair_budget))
        with (torch.enable_grad() if grad else torch.no_grad()):
            if L == 0:
                return _leaf_feats(self.tok, pos, val, mask, d3, self.pe_gate)
            cnt = mask.sum(1)
            if not bool((mask == (torch.arange(n, device=mask.device)[None] < cnt[:, None])).all()):
                raise ValueError("leaves must have their valid slots first (region_patches / canonical layout)")
            cs, order = torch.sort(cnt, descending=True, stable=True)
            cs = cs.tolist()
            m0 = max(int(cs[0]), 1)
            if L * m0 * m0 <= budget and m0 == n:
                return _leaf_feats(self.tok, pos, val, mask, d3, self.pe_gate)
            neg, spans, i = [-c for c in cs], [], 0
            min_pairs = min(ENC_MIN_PAIRS, budget)
            while i < L:
                m = max(int(cs[i]), 1)
                jmax = min(L, i + max(1, budget // (m * m)))
                jmin = min(jmax, i + max(1, -(-min_pairs // (m * m))))
                j = max(jmin, bisect.bisect_right(neg, -ENC_BAND * m, i + 1, jmax))
                spans.append((i, j, m))
                i = j
            ck = grad and len(spans) > 1
            fs, ms, ls = [], [], []
            for i, j, m in spans:
                sel = order[i:j]
                args = (self.tok, pos[sel, :m], val[sel, :m], mask[sel, :m], d3[sel], self.pe_gate)
                f, mu, lsd = checkpoint(_leaf_feats, *args, use_reentrant=False) if ck else _leaf_feats(*args)
                fs.append(f); ms.append(mu); ls.append(lsd)
            inv = torch.empty_like(order)
            inv[order] = torch.arange(L, device=order.device)
            return torch.cat(fs)[inv], torch.cat(ms)[inv], torch.cat(ls)[inv]

    def context(self, f, b, no_messages: bool = False):
        """The encoder-context layer, ENTIRELY in fp32 (autocast off inside, inputs cast to fp32)."""
        return run_fp32(lambda *a: self.enc_ctx(*a, no_messages=no_messages), f, b["leaf_logh"], b["leaf_logn"],
                        b["leaf_dim3"], b["e_src"], b["e_dst"], b["e_rel"], b["e_logr"])

    def tokens(self, b, use_ctx: bool, grad: bool = False, no_messages: bool = False, pair_budget: int | None = None):
        """-> dict(z quantized latent (L, 9) fp32, morph_idx, amp_idx, f, fc (features after the encoder context),
        mean, logstd, zpre). grad: gradients into the encoder (and the encoder context when use_ctx)."""
        f, mean, logstd = self.features(b["leaf_pos"], b["leaf_val"], b["leaf_mask"], b["leaf_dim3"], grad,
                                        pair_budget)
        with (torch.enable_grad() if grad else torch.no_grad()):
            fc = self.context(f, b, no_messages=no_messages) if use_ctx else f
            zpre = pre_quant(self.tok, fc)                   # encoder head: fp32 island
            z, mi, ai = quantize(self.tok, zpre)             # both FSQs: fp32 island
        return dict(z=z, morph_idx=mi, amp_idx=ai, f=f, fc=fc, mean=mean, logstd=logstd, zpre=zpre)

    def stat_heads(self, z):
        """The tokenizer's stat heads on the quantized code (fp32): m0, s0 (L,) -- aux targets and mixer inputs."""
        return run_fp32(self.tok.head_m, z)[:, 0], run_fp32(self.tok.head_s, z)[:, 0]

    # ── decoders ────────────────────────────────────────────────────────────
    def leaf_gate(self, b, which="field"):
        """Opt-in per-leaf band limit (L, F) of a batch's leaves from its geometry (leaf_logn, leaf_dim3); None when
        the model has no pe_gate. which: 'field' (decoders' FourierPE)."""
        if not self.pe_gate:
            return None
        return nyquist_gate(b["leaf_logn"], b["leaf_dim3"], self.dec.field.pe.freqs.numel())

    def decode_local(self, z, leaf_pos, chunk: int | None = None, point_budget: int = 1 << 22, gate=None):
        """The tokenizer's patch-local decoder at every (leaf, slot): rec (L, n) (fp32), plus (m0, s0).
        gate (L, F): the opt-in band limit (leaf_gate(b)); required when the model has pe_gate."""
        if self.pe_gate and gate is None:
            raise ValueError("pe_gate model: decode_local needs gate=model.leaf_gate(b)")
        gk = (lambda a, e: {}) if gate is None else (lambda a, e: dict(gate=gate[a:e]))       # noqa: E731
        L, n = leaf_pos.shape[:2]
        if chunk is None and L * n <= point_budget:
            rec, (m, s) = self.tok.decode({"latent": z}, leaf_pos, **gk(0, L))
            return rec.float(), m[:, 0], s[:, 0]
        step = max(1, min(chunk or L, point_budget // max(1, n)))
        outs = [self.tok.decode({"latent": z[i:i + step]}, leaf_pos[i:i + step], **gk(i, i + step))
                for i in range(0, L, step)]
        rec = torch.cat([o[0] for o in outs]).float()
        return rec, torch.cat([o[1][0] for o in outs])[:, 0], torch.cat([o[1][1] for o in outs])[:, 0]

    def decode_ctx(self, z, b, m0=None, s0=None, use_mixer: bool = True, chunk: int | None = None):
        """Context decode of the query points from the quantized latents z + geometry only -> (values (Q,) fp32,
        s_raw (L,))."""
        if m0 is None:
            m0, s0 = self.stat_heads(z)
        c, m, s, s_raw = self.dec.leaf_context_dim(z, m0, s0, b["leaf_logh"], b["leaf_logn"], b["leaf_dim3"],
                                                   b["e_src"], b["e_dst"], b["e_rel"], b["e_logr"],
                                                   use_mixer=use_mixer)
        gk = {} if not self.pe_gate else dict(gate=self.leaf_gate(b))
        out = self.dec.point_values(c, m, s, b["p_pt"], b["p_leaf"], b["p_u"], b["p_own"], int(b["n_q"]), chunk=chunk,
                                    **gk)
        return out.float(), s_raw

    @torch.no_grad()
    def reconstruct(self, b, chunk: int | None = 1 << 18, phase: str | None = None):
        """Whole-batch inference (eval): tokens (with the encoder context in phase B) + decode at the query points.
        -> (values (Q,), tokens dict). Phase A (a phase-A checkpoint): the local decoder at the query slots."""
        ph = phase or self.phase
        tk = self.tokens(b, use_ctx=(ph == "B"), grad=False)
        if ph == "B":
            out, _ = self.decode_ctx(tk["z"], b, chunk=chunk)
        else:
            rec, _, _ = self.decode_local(tk["z"], b["leaf_pos"], gate=self.leaf_gate(b))
            out = rec[b["q_leaf"], b["q_slot"]]
        return out, tk


def build_from_checkpoint(ck, device="cpu"):
    """JointTokenizer from a train_joint.py checkpoint dict (phase restored, local decoder frozen in phase B)."""
    m = JointTokenizer.from_config(ck["config"]["model"])
    m.load_state_dict(ck["model"])
    m.phase = ck.get("phase", "B")
    if m.phase == "B":
        m.freeze_local_decoder()
    return m.to(device).eval()


def n_params(module) -> int:
    return int(sum(p.numel() for p in module.parameters()))
