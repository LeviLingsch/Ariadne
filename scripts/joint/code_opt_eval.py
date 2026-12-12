#!/usr/bin/env python
"""Ariadne's reconstruction error per dataset in four latent settings (26 Oct 2026):

  quant      the encoder's tokens (the standard evaluation, eval_joint.py)
  quant_opt  tokens optimised for the decoder: still one 23-bit token per leaf and field, re-chosen by the decoded error
  cont       the encoder's continuous embedding, no quantization (eval_joint.py --bypass-quant)
  cont_opt   continuous embeddings optimised for the decoder (gradient descent through the frozen decoder)

Every item is evaluated exactly as eval_joint.py evaluates it (Evaluator.eval_grid_item / eval_point_item: the whole
item, every field and point, the same windows, leaves, precision and metric). Only Evaluator.run, which turns windows
into predictions, is replaced: per batch of windows (one item's fields) the encoder runs once and four latents are
decoded. The item is evaluated four times (one Acc per setting); the first pass computes all four predictions, the
other three replay them, so all four columns come from the same windows.

Objective of both optimisations = the metric: per window (item, field) the relative L1 in physical units at every
evaluated point, sum |T^-1(y_pred) - x| / sum |x|, through the field's exact inverse transform (transforms.
inverse_torch_vec; x = T^-1 of the window's y truth). Windows (fields) are independent: each window has its own leaves.
  cont_opt : Adam on the leaves' continuous embeddings from the encoder's continuous embedding, --steps steps; the
             morphology stays on its code sphere and the amplitude within the level range (the decoder's input
             domain, where the encoder's continuous embedding also lies); step sizes --lr-m (sphere radii) and --lr-a
             (amplitude level spacings), cosine-decayed to 5 %; per window the best iterate is kept.
  quant_opt: per window the better of the encoder's tokens and the snapped continuous optimum (nearest code by cosine,
             nearest amplitude level), then a discrete coordinate descent: leaves in colour classes of the kNN leaf
             graph (neighbours never change together); per class every leaf tries the --topk codes nearest (cosine) to
             the continuous optimum's morphology x amplitude levels --amp-steps around the optimum's level, scored by
             the error over the points its PoU support covers, the best per leaf is taken; per window the class update
             is kept only if the window's error decreased. Monotone: per window quant_opt <= min(quant, snapped
             optimum). Valid tokens of the same codebooks: the same bits.

compute (GPU): --max-items evenly spaced test items per dataset (eval_joint --max-items' selection) ->
  <out>/<dataset>.jsonl, one line per item (resumable; per setting and field: abs error and abs truth sums, the item's
  objective before / after, optimisation histories, timings).
report: <out>/<dataset>.jsonl -> per setting pooled relative L1 per field (sum over items of abs error / sum of abs
  truth, as eval_joint), the mean over the dynamic fields and the pooled value; headline = pooled for 3D grids, mean
  otherwise (eval_joint). -> <out>/table.md, <out>/table.json.

  python scripts/joint/code_opt_eval.py compute --ckpt $AE/Ariadne_public_fields_geo/ckpt_final.pt \\
      --datasets riemann2d --max-items 32 --out <dir>
  python scripts/joint/code_opt_eval.py report --out <dir>

Opt-in (compute): --per-item records eval_joint.py --per-item's sums per item and field for each setting (row key
item_stats) and writes them as <out>/items/<setting>/<dataset>_items.npz (eval_joint's format, GAOT constants
included), so any per-sample metric of the published papers can be computed for all four settings; --time T keeps only
the test items at time index T before --max-items' even spacing; --shard k/n evaluates every n-th selected item from
the k-th (one --out per shard).

Opt-in speed-ups of the optimisation (6 Nov 2026, renders/codeopt_fast; the defaults are the original code paths):
  --fast-decode      the decoder re-run with its geometry-only terms computed once per batch (the field's input layer
                     on the PoU coordinates, the PoU weights, the token mixer's edge projections and degrees) and the
                     PoU pairs in leaf order, cut at leaf boundaries into chunks of --fast-chunk pairs. Same
                     operations, same values up to float summation order (checked in renders/codeopt_fast). Alone
                     (eager) it saves ~5 % of a decode without gradients; with gradients the model's own mixer and
                     field run. It is the path that --compile, --no-ctx-grad and --ctx-every need.
  --anneal-points N  stochastic annealing: each soft step decodes N random query points per window (field), with all
                     their PoU pairs (the token mixer still runs on every leaf), the window's error scaled by
                     points / N (unbiased). The hard-token checks (every --anneal-every steps and the last) stay exact.
  --sweep-local      the coordinate-descent sweep scores each candidate on the query points whose PoU support touches
                     the colour class (all pairs of those points), not the whole batch: the same per-leaf support
                     errors, the acceptance check is the whole window as before.
  --sweep-top F      the sweep tries new tokens only for the leaves whose support error is in the top fraction F of the
                     batch's leaves (re-ranked before each colour class).
  --sweep-classes K  the sweep's classes: 1 = every leaf in one class (neighbours change together; 12 candidate decodes
                     + 1 check per sweep instead of 13-14 x that), K > 1 = the kNN colours merged into K groups.
  --compile          (with --fast-decode) the decoder's token mixer and point field + PoU blend run through
                     torch.compile (dynamic shapes, compiled once per process: 15-50 s, paid by the first item). With
                     gradients the field runs per leaf chunk, checkpointed, on that chunk's slice of the per-leaf
                     context, so a chunk's backward touches only its own leaves' FiLM rows (the model's 65,536-pair
                     chunks each fill and accumulate full-size FiLM gradients). 3.0-3.4x faster annealing steps on the
                     CFD point sets at the same errors. Fused pointwise chains round to bf16 only when stored, so
                     values differ from eager by bf16 rounding (window errors within 0.03 %).
  --no-ctx-grad      (with --fast-decode) the soft annealing steps take no gradient through the decoder's token mixer:
                     its output is computed exactly but without gradients, the gradient flows through the leaf's own
                     latent in c = [z, mixer output] only. --ctx-every k also reuses that output for k steps.
  Tested in renders/codeopt_fast: --compile and --sweep-local help; --anneal-points, --no-ctx-grad and --ctx-every
  cost 15-25 % in error at equal time (a leaf's latent sees ~1 of its points per step; the mixer gradient matters);
  --sweep-top 0.25 saves ~5 s per item and costs 4-7 % against the full (local) sweep; --sweep-classes 1 (every token
  at once) keeps 0-23 % of the coloured sweep's gain, --sweep-classes 4 keeps 42-74 % at ~40 % of its time.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
MODES = ("quant", "quant_opt", "cont", "cont_opt")
TITLE = {"quant": "quantized, encoder tokens", "quant_opt": "quantized, optimised tokens",
         "cont": "continuous, encoder embedding", "cont_opt": "continuous, optimised embedding"}


def load_module(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# 12 Nov 2026 (user): one metric everywhere: the mean over the fields of each field's relative L1 (pooled over
# items and points). True restores the old 3D-grid headline (one sum over the fields), kept for reproduction.
POOL_3D = False
def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def select(n_all, max_items):
    """eval_joint.py --max-items: evenly spaced test items."""
    if max_items and max_items < n_all:
        return np.unique(np.linspace(0, n_all - 1, max_items).round().astype(int)).tolist()
    return list(range(n_all))


# ──────────────────────────────────────────────────────────────────────────────
# compute
# ──────────────────────────────────────────────────────────────────────────────
def sub_points(torch, b, sel):
    """Opt-in point subsets (--anneal-points, --sweep-local): the query points sel (sorted, unique; rows of the batch)
    with ALL their PoU pairs -> SimpleNamespace(sel, pidx = the pairs' rows in the batch, p_pt = their point in sel,
    n = len(sel)). A decode on it gives the same values at sel as the whole batch's decode."""
    Q = int(b["n_q"])
    dev = b["p_pt"].device
    keep = torch.zeros(Q, dtype=torch.bool, device=dev)
    keep[sel] = True
    pidx = torch.nonzero(keep[b["p_pt"]])[:, 0]
    remap = torch.full((Q,), -1, dtype=torch.long, device=dev)
    remap[sel] = torch.arange(len(sel), device=dev)
    return SimpleNamespace(sel=sel, pidx=pidx, p_pt=remap[b["p_pt"][pidx]], n=int(len(sel)))


def sub_batch(torch, b, s):
    """The batch restricted to the pairs of a sub_points subset (leaves and edges unchanged)."""
    bs = dict(b)
    bs["p_pt"] = s.p_pt
    for k in ("p_leaf", "p_u", "p_own"):
        bs[k] = b[k][s.pidx]
    bs["n_q"] = torch.tensor(s.n)
    return bs


def _fd_mixer(model, z, logh, logn, d3, src, dst, eproj, inv):
    """--fast-decode: the decoder's token-mixer output (L, ctx_dim) of the latents z. TokenMixer.forward on the node
    input [z, m0, s0, log h, log n, dim3] with the edge projections W_e e_ij and in-degrees of the batch cached; m0, s0
    = JointTokenizer.stat_heads (fp32 island, as run_fp32 under bf16 autocast; identity in fp32)."""
    import torch
    tok, mx = model.tok, model.dec.mixer
    with torch.autocast("cuda", enabled=False):
        zf = z.float()
        m0, s0 = tok.head_m(zf)[:, 0], tok.head_s(zf)[:, 0]
    x = torch.cat([z, m0[:, None], s0[:, None], logh[:, None], logn[:, None], d3[:, None]], dim=-1)
    h = mx.embed(x)
    for ly, ep in zip(mx.layers, eproj):
        m = ly.msg(ly.q(h)[dst] + ly.k(h)[src] + ep)
        dta = torch.promote_types(torch.promote_types(torch.float32, h.dtype), m.dtype)    # acc_dtype(h, m)
        agg = torch.zeros(h.shape, device=h.device, dtype=dta).index_add_(0, dst, m.to(dta)) * inv[:, None]
        h = ly.norm(h + ly.upd(torch.cat([h, agg], dim=-1)))
    return mx.out(h)


def _fd_shape(model, c, pl, hin):
    """--fast-decode: PairFieldDecoder.forward on the pairs (leaf pl, cached input layer hin = inp(PE(u)))."""
    import torch.nn.functional as F
    fld = model.dec.field
    lat = fld.lat(c)
    g = fld.film(c).view(c.shape[0], fld.n_layers, 2, fld.width)
    h = hin + lat[pl]
    for i, lin in enumerate(fld.layers):
        h = h + F.gelu(lin(h) * (1 + g[:, i, 0][pl]) + g[:, i, 1][pl])
    return fld.out(h).squeeze(-1)


def _fd_blend(model, c, shape, pl, pp, w, n):
    """--fast-decode: the stat heads on c (fp32 island) and ContextDecoder.point_values' PoU blend (fp32) -> (n,)."""
    import torch
    from ariadne.joint.model import S_CLAMP
    dec = model.dec
    with torch.autocast("cuda", enabled=False):
        cf = c.float()
        mm = dec.head_m(cf)[:, 0]
        ss = dec.head_s(cf)[:, 0].clamp(*S_CLAMP)
    fv = mm[pl] + ss.exp()[pl] * shape.float()
    num = torch.zeros(n, device=c.device, dtype=torch.float32).index_add_(0, pp, w * fv)
    den = torch.zeros(n, device=c.device, dtype=torch.float32).index_add_(0, pp, w)
    return num / den.clamp_min(1e-12)


def _fd_field(model, c, pl, pp, hin, w, n):
    return _fd_blend(model, c, _fd_shape(model, c, pl, hin), pl, pp, w, n)


_FD_COMPILED = {}


def _fd_fns(torch, compiled):
    """(mixer, field) functions: eager, or torch.compile'd once per process (--compile; dynamic shapes)."""
    if not compiled:
        return _fd_mixer, _fd_field
    if not _FD_COMPILED:
        import torch._dynamo
        torch._dynamo.config.cache_size_limit = max(64, torch._dynamo.config.cache_size_limit)
        for k, f in (("mixer", _fd_mixer), ("field", _fd_field), ("shape", _fd_shape), ("blend", _fd_blend)):
            _FD_COMPILED[k] = torch.compile(f, dynamic=True)
    return _FD_COMPILED["mixer"], _FD_COMPILED["field"]


def _fd_parts(torch, compiled):
    """(shape, blend) functions for the leaf-chunked decodes, eager or compiled."""
    if not compiled:
        return _fd_shape, _fd_blend
    _fd_fns(torch, True)
    return _FD_COMPILED["shape"], _FD_COMPILED["blend"]


class FastDecode:
    """Opt-in (--fast-decode): JointTokenizer.decode_ctx with the geometry-only terms of a batch computed once (the
    token mixer's edge features, each layer's edge projection W_e e_ij and the in-degrees; the point field's input layer
    inp(PE(u)) per PoU pair and the PoU weights), the rest JointContextDecoder.leaf_context_dim + point_values op for op
    (same dtypes under autocast, the same fp32 islands and fp32 reductions). compiled (--compile): the mixer and the
    field + blend through torch.compile (fused kernels; pointwise chains kept in fp32 between stores, so values differ
    from eager by bf16 rounding). Module level on purpose: a class defined in a closure sits in a reference cycle, so
    its cached tensors outlived the batch until the cyclic GC ran (out of memory on the next batch)."""

    def __init__(self, torch, model, b, mode, dev, compiled=False, chunk_pairs=1 << 19):
        from ariadne.model.mixed_precision import precision_mode
        from ariadne.model.patch_context_decoder import pou_weight
        dec = model.dec
        mx, fld = dec.mixer, dec.field
        if mx is None or dec.no_edges or dec.compose or not dec.patch_norm:
            raise ValueError("--fast-decode covers the standard context decoder only (mixer with edges, patch norm, "
                             "no composed output)")
        self.torch, self.model, self.b, self.mode, self.dev, self.compiled = torch, model, b, mode, dev, compiled
        self.precision_mode = precision_mode
        self.src, self.dst = b["e_src"], b["e_dst"]
        self.L, self.P = int(b["leaf_win"].shape[0]), int(b["p_leaf"].shape[0])
        with torch.no_grad(), precision_mode(mode, dev):
            e = mx.edge_features(b["e_rel"], b["e_logr"])
            self.eproj = [ly.e(e) for ly in mx.layers]
            deg = torch.zeros(self.L, device=dev, dtype=torch.float32).index_add_(
                0, self.dst, torch.ones_like(self.dst, dtype=torch.float32))
            self.inv = 1.0 / deg.clamp_min(1.0)
            self.pinp = fld.inp(fld.pe(b["p_u"]))
            self.w = pou_weight(b["p_u"], dec.overlap, b["p_own"]).float()
        self.static = (b["leaf_logh"], b["leaf_logn"], b["leaf_dim3"])
        self.p_leaf, self.p_pt, self.n = b["p_leaf"], b["p_pt"], int(b["n_q"])
        self.mixer_fn, self.field_fn = _fd_fns(torch, compiled)
        self.shape_fn, self.blend_fn = _fd_parts(torch, compiled)
        # the pairs in leaf order, cut at leaf boundaries into chunks of <= chunk_pairs pairs (one leaf at least): the
        # whole-batch decodes run the field per chunk on that chunk's slice of the per-leaf context c (with gradients
        # each chunk checkpointed: bounded memory, and the backward of a chunk touches only its leaves' rows -- the
        # model's 65,536-pair chunks each accumulate full-size FiLM gradients). The PoU blend does not depend on the
        # pair order (fp32 sums in another order).
        order = torch.argsort(self.p_leaf, stable=True)
        self.pl_s, self.pp_s, self.hin_s, self.w_s = self.p_leaf[order], self.p_pt[order], self.pinp[order], self.w[order]
        self.pinp = None                                  # only the sorted copy is kept (subsets map into it)
        self.inv_order = torch.empty_like(order)
        self.inv_order[order] = torch.arange(len(order), device=order.device)
        cum = np.concatenate([[0], np.cumsum(torch.bincount(self.p_leaf, minlength=self.L).cpu().numpy())])
        parts, l0 = [], 0
        while l0 < self.L:
            l1 = int(np.searchsorted(cum, cum[l0] + int(chunk_pairs), side="right")) - 1
            l1 = min(self.L, max(l1, l0 + 1))
            i0, i1 = int(cum[l0]), int(cum[l1])
            parts.append((l0, l1, i0, i1, self.pl_s[i0:i1] - l0))
            l0 = l1
        self.parts = parts

    def _heads(self, c):
        from ariadne.joint.model import S_CLAMP
        from ariadne.model.mixed_precision import run_fp32
        dec = self.model.dec
        return run_fp32(dec.head_m, c)[:, 0], run_fp32(dec.head_s, c)[:, 0].clamp(*S_CLAMP)

    def describe(self):
        """{name: (dtype, GiB)} of the cached tensors."""
        out = {f"eproj{i}": t for i, t in enumerate(self.eproj)}
        out.update(inv=self.inv, w=self.w, pl_s=self.pl_s, pp_s=self.pp_s, hin_s=self.hin_s, w_s=self.w_s,
                   inv_order=self.inv_order)
        return {k: (str(t.dtype), t.numel() * t.element_size() / 2 ** 30) for k, t in out.items()}

    def _mix(self, z):
        return self.mixer_fn(self.model, z, *self.static, self.src, self.dst, self.eproj, self.inv)

    def context(self, z):
        """The token-mixer output of z without gradients (--no-ctx-grad / --ctx-every)."""
        with self.torch.no_grad(), self.precision_mode(self.mode, self.dev):
            return self._mix(z.detach())

    def decode(self, z, sub=None, grad=False, chunk=None, cm=None):
        """-> (Q,) or (sub.n,) fp32. cm: a token-mixer output used instead of the mixer on z (no gradient through the
        mixer). Eager with gradients and no cm: the model's own leaf_context_dim. The whole batch: the field per leaf
        chunk (checkpointed with gradients); a point subset: as the model (checkpointed 65,536-pair chunks above
        model.py's memory guard, `chunk` pairs per call without gradients)."""
        torch = self.torch
        from torch.utils.checkpoint import checkpoint
        from ariadne.joint.model import FIELD_GRAD_BYTES, FIELD_GRAD_CHUNK
        fld = self.model.dec.field
        with (torch.enable_grad() if grad else torch.no_grad()), self.precision_mode(self.mode, self.dev):
            if cm is None and grad and not self.compiled:
                b = self.b
                m0, s0 = self.model.stat_heads(z)
                c, _, _, _ = self.model.dec.leaf_context_dim(z, m0, s0, *self.static, b["e_src"], b["e_dst"],
                                                             b["e_rel"], b["e_logr"])
            else:
                c = torch.cat([z, self._mix(z) if cm is None else cm], dim=-1)
            if sub is None and grad and not self.compiled:
                # eager with gradients: the model's own field (the leaf-chunked eager field next to the eager mixer's
                # 11 GB of saved activations ran out of memory on the pump; renders/codeopt_fast)
                return self.model.dec.point_values(c, *self._heads(c), self.p_pt, self.p_leaf, self.b["p_u"],
                                                   self.b["p_own"], self.n).float()
            if sub is None:                           # the whole batch: leaf chunks
                if self.compiled and not grad:
                    return self.field_fn(self.model, c, self.pl_s, self.pp_s, self.hin_s, self.w_s, self.n)
                ck = grad and len(self.parts) > 1
                shape = torch.cat([checkpoint(self.shape_fn, self.model, c[l0:l1], plk, self.hin_s[i0:i1],
                                              use_reentrant=False) if ck else
                                   self.shape_fn(self.model, c[l0:l1], plk, self.hin_s[i0:i1])
                                   for l0, l1, i0, i1, plk in self.parts])
                return self.blend_fn(self.model, c, shape, self.pl_s, self.pp_s, self.w_s, self.n)
            pos = self.inv_order[sub.pidx]             # a point subset (pairs in the batch's order)
            pl, pp, n = self.pl_s[pos], sub.p_pt, sub.n
            hin, w = self.hin_s[pos], self.w_s[pos]
            if self.compiled:
                return self.field_fn(self.model, c, pl, pp, hin, w, n)
            Pn = int(pl.shape[0])
            if grad and 12 * Pn * fld.width * fld.n_layers > FIELD_GRAD_BYTES:     # model.py's memory guard
                k = FIELD_GRAD_CHUNK
                shape = torch.cat([checkpoint(_fd_shape, self.model, c, pl[i:i + k], hin[i:i + k],
                                              use_reentrant=False) for i in range(0, Pn, k)])
            elif chunk and Pn > chunk:
                shape = torch.cat([_fd_shape(self.model, c, pl[i:i + chunk], hin[i:i + chunk])
                                   for i in range(0, Pn, chunk)])
            else:
                shape = _fd_shape(self.model, c, pl, hin)
            return _fd_blend(self.model, c, shape, pl, pp, w, n)


def fast_decoder(torch, model, b, mode, dev, compiled=False, chunk_pairs=1 << 19):
    return FastDecode(torch, model, b, mode, dev, compiled, chunk_pairs)


def build_evaluator(EJ, TS, torch, model, dev, a):
    import torch.nn.functional as F
    from ariadne.joint.mixture import prepare
    from ariadne.joint.transforms import inverse_torch_vec
    from ariadne.joint.windows import collate_windows
    from ariadne.model.mixed_precision import precision_mode, run_fp32

    def fsq_cont(q, z):                                # eval_joint.bypass_quantization, verbatim
        return q.bound(z * q.scale) / (q._levels // 2) / q.scale

    def continuous(tok, zpre):
        def f(zz):
            zm, za = zz[:, : tok.nm], zz[:, tok.nm:]
            mq = tok.morph_q
            m = (F.normalize(zm, dim=-1, eps=1e-6) / mq.scale if hasattr(mq, "embed") else fsq_cont(mq, zm))
            return torch.cat([m * tok.fsq_scale, fsq_cont(tok.amp_q, za) * tok.amp_scale], dim=-1)
        return run_fp32(f, zpre)

    class Objective:
        """Per point / window / leaf-support relative L1 (physical units) of a decoded batch."""

        def __init__(self, b, codec):
            nw = int(b["n_win"])
            P = torch.tensor([codec.params(m["field"]) for m in b["meta"]], dtype=torch.float64, device=dev)
            self.qw = b["q_win"].long()
            pp = P[self.qw]
            self.inv = (pp[:, 0], pp[:, 1], pp[:, 2], pp[:, 3], pp[:, 4])
            self.t = inverse_torch_vec(b["q_val"], *self.inv)
            den = torch.zeros(nw, dtype=torch.float64, device=dev).index_add_(0, self.qw, self.t.abs())
            n = torch.zeros(nw, dtype=torch.float64, device=dev).index_add_(0, self.qw, torch.ones_like(self.t))
            floor = 1e-6 * n * P[:, 3].abs()                       # an all-zero field: 1e-6 field scales per point
            self.den = torch.maximum(den, floor)
            self.w = 1.0 / self.den[self.qw]
            self.nw, self.L = nw, int(b["leaf_win"].shape[0])
            self.p_pt, self.p_leaf = b["p_pt"].long(), b["p_leaf"].long()
            self.leaf_win = b["leaf_win"].long().to(dev)

        def point(self, out):
            return (inverse_torch_vec(out, *self.inv) - self.t).abs() * self.w

        def window(self, out):
            return torch.zeros(self.nw, dtype=torch.float64, device=dev).index_add_(0, self.qw, self.point(out))

        def support(self, out):
            """Per leaf: the error over the points of its PoU support (all pairs (point, leaf))."""
            e = self.point(out)
            return torch.zeros(self.L, dtype=torch.float64, device=dev).index_add_(0, self.p_leaf, e[self.p_pt])

        # opt-in point subsets (sub_points): out = the decoded values at s.sel
        def point_sub(self, out, sel):
            inv = tuple(x[sel] for x in self.inv)
            return (inverse_torch_vec(out, *inv) - self.t[sel]).abs() * self.w[sel]

        def window_sub(self, out, sel, scale=None):
            """Per window: the error over the points sel, times scale (points / sampled points per window)."""
            Ew = torch.zeros(self.nw, dtype=torch.float64, device=dev).index_add_(0, self.qw[sel],
                                                                                   self.point_sub(out, sel))
            return Ew if scale is None else Ew * scale

        def support_sub(self, out, s):
            """support() from a decode of a sub_points subset: exact for every leaf whose support lies in s.sel."""
            e = self.point_sub(out, s.sel)
            return torch.zeros(self.L, dtype=torch.float64, device=dev).index_add_(0, self.p_leaf[s.pidx], e[s.p_pt])

    class CodeOptEvaluator(EJ.Evaluator):
        def __init__(self, *args_, **kw):
            super().__init__(*args_, **kw)
            ts = TS.TokenSearch(SimpleNamespace(model=self.model, dev=self.dev))
            # every amplitude level exactly, from the FSQ's own index -> code map (TokenSearch probes inputs in
            # [-12, 12], which reaches 853 of the 1,024 levels; the encoder uses the outer ones, e.g. on DrivAerNet)
            tok = self.model.tok
            with torch.no_grad():
                lat = tok.amp_q.indices_to_codes(torch.arange(int(tok.amp_L), device=self.dev)).float()
                lat = lat.reshape(int(tok.amp_L), -1)[:, 0] * float(tok.amp_scale)
            probe_diff = float((lat - ts.amp_lat).abs()[ts.amp_lat.isfinite()].max())
            ts.amp_lat = lat
            self.amp_check = probe_diff
            self.nm, self.code_dir, self.code_lat = ts.nm, ts.code_dir, ts.code_lat
            self.amp_lat, self.amp_L, self.snap = ts.amp_lat, ts.amp_L, ts.snap
            self.R = float(self.code_lat.norm(dim=1).mean())
            self.da = float((self.amp_lat[1:] - self.amp_lat[:-1]).abs().median())
            self.codec = None
            self.mode, self.cache, self.ptr = "compute", [], 0
            self.diag = []
            self.colour_cache = {}
            self._fd, self.n_batch = None, 0          # opt-in --fast-decode cache of the current batch; batch counter

        # ── replay ──────────────────────────────────────────────────────────
        def run(self, windows, collect_tokens=True, agree_key=None):
            sig = [int(w["n_q"]) for w in windows]
            if self.mode != "compute":
                rec = self.cache[self.ptr]
                self.ptr += 1
                if rec["sig"] != sig:
                    raise RuntimeError("replayed windows differ from the computed ones")
                return rec["preds"][self.mode], rec["toks"][self.mode]
            rec = self.compute(windows)
            rec["sig"] = sig
            self.cache.append(rec)
            return rec["preds"]["quant"], rec["toks"]["quant"]

        # ── the four latents of a list of windows ───────────────────────────
        def compute(self, windows):
            L0 = len(windows[0]["leaf_logh"])
            per = max(1, a.opt_max_leaves // max(L0, 1))
            preds = {m: [] for m in MODES}
            toks = {m: [] for m in MODES}
            for i in range(0, len(windows), per):
                b = prepare(collate_windows(windows[i:i + per]), self.dev)
                outs, tk, info = self.batch(b)
                qw, lw = b["q_win"], b["leaf_win"].to(self.dev)
                for m in MODES:
                    o64 = outs[m].double()
                    mi, ai = tk[m]
                    for w in range(int(b["n_win"])):
                        preds[m].append(o64[qw == w].cpu().numpy())
                        toks[m].append((mi[lw == w].cpu().numpy(), ai[lw == w].cpu().numpy()))
                self.diag.append(info)
            return dict(preds=preds, toks=toks)

        def decode(self, z, b, sub=None):
            if self._fd is not None and self._fd.b is b:                     # opt-in --fast-decode
                return self._fd.decode(z, sub=sub, chunk=self.chunk)
            bb = b if sub is None else sub_batch(torch, b, sub)
            with torch.no_grad(), precision_mode(self._mode(), self.dev):
                out, _ = self.model.decode_ctx(z, bb, chunk=self.chunk)       # as Evaluator.run / reconstruct
            return out.float()

        def decode_grad(self, z, b, sub=None, cm=None):
            """The decode of one optimisation step, with gradients (model.decode_ctx(z, b) by default; cm = a cached
            token-mixer output, --fast-decode only)."""
            if self._fd is not None and self._fd.b is b:
                return self._fd.decode(z, sub=sub, grad=True, cm=cm)
            bb = b if sub is None else sub_batch(torch, b, sub)
            with precision_mode(self._mode(), self.dev):
                out, _ = self.model.decode_ctx(z, bb)
            return out.float()

        def sampler(self, b, obj):
            """--anneal-points N: draw() -> (sub_points subset of N random query points per window, all of a window
            with <= N; the per-window scale points / drawn). None when no window has more than N points."""
            n = int(a.anneal_points)
            cnt = torch.bincount(obj.qw, minlength=obj.nw)
            if int(cnt.max()) <= n:
                return None
            off = torch.cumsum(cnt, 0) - cnt
            k = cnt.clamp(max=n)
            scale = cnt.double() / k.clamp_min(1).double()
            g = torch.Generator(device=self.dev)
            g.manual_seed(int(a.anneal_seed) * 1000003 + self.n_batch)
            cl, ol, kl = cnt.tolist(), off.tolist(), k.tolist()

            def draw():
                sel = torch.cat([o + torch.randperm(c, device=self.dev, generator=g)[:kk]
                                 for c, o, kk in zip(cl, ol, kl)])
                return sub_points(torch, b, sel.sort().values), scale
            return draw

        def batch(self, b):
            t0 = time.time()
            self.n_batch += 1
            self._fd = (FastDecode(torch, self.model, b, self._mode(), self.dev, compiled=a.compile,
                                   chunk_pairs=a.fast_chunk) if a.fast_decode else None)
            obj = Objective(b, self.codec)
            with torch.no_grad(), precision_mode(self._mode(), self.dev):
                tk = self.model.tokens(b, use_ctx=(self.model.phase == "B"))
            z_q, zpre = tk["z"].float(), tk["zpre"].float()
            mi_q, ai_q = tk["morph_idx"].long(), tk["amp_idx"].long()
            with torch.no_grad():
                z_c = continuous(self.model.tok, zpre).float()
                zs_q, _ = self.snap(z_q)
                snap_err = float((zs_q - z_q).abs().max())
            if snap_err > 1e-4:
                raise RuntimeError(f"the code space does not reproduce the encoder's tokens (max diff {snap_err:.2e})")
            out = {"quant": self.decode(z_q, b), "cont": self.decode(z_c, b)}
            E = {m: obj.window(out[m]) for m in out}
            t1 = time.time()
            z_co, hist = self.optimise(b, obj, z_c)
            out["cont_opt"] = self.decode(z_co, b)
            E["cont_opt"] = obj.window(out["cont_opt"])
            t2 = time.time()
            ahist = None
            if a.qopt == "anneal":                     # opt-in: soft-to-hard annealed quantization from the optimum
                z_s, mi_s, ai_s, z_dir, ahist = self.anneal(b, obj, z_co if a.anneal_from == "cont_opt" else z_c)
            else:                                      # the nearest tokens of the continuous optimum
                z_s, ai_s = self.snap(z_co)
                mi_s = (F.normalize(z_co[:, :self.nm], dim=-1) @ self.code_dir.T).argmax(1)
                z_dir = z_co
            out_s = self.decode(z_s, b)
            E_s = obj.window(out_s)
            use_s = (E_s < E["quant"])[obj.leaf_win]                    # per window: the better start
            z0 = torch.where(use_s[:, None], z_s, z_q)
            mi0, ai0 = torch.where(use_s, mi_s, mi_q), torch.where(use_s, ai_s, ai_q)
            z_qo, mi_qo, ai_qo, sinfo = self.search(b, obj, z0, mi0, ai0, z_dir,
                                                    ai0 if a.qopt == "anneal" else ai_s)
            out["quant_opt"] = self.decode(z_qo, b)
            E["quant_opt"] = obj.window(out["quant_opt"])
            self._fd = None
            t3 = time.time()
            toks = {"quant": (mi_q, ai_q), "quant_opt": (mi_qo, ai_qo), "cont": (mi_q, ai_q), "cont_opt": (mi_s, ai_s)}
            info = dict(fields=[m["field"] for m in b["meta"]], leaves=int(z_q.shape[0]), points=int(b["n_q"]),
                        E={m: [float(v) for v in E[m]] for m in MODES}, E_snap=[float(v) for v in E_s],
                        start_snap=[bool(v) for v in (E_s < E["quant"])], cont_hist=hist, anneal_hist=ahist,
                        search=sinfo,
                        seconds=dict(encode_decode=t1 - t0, cont_opt=t2 - t1, quant_opt=t3 - t2))
            return out, toks, info

        # ── continuous optimum ──────────────────────────────────────────────
        def optimise(self, b, obj, z0):
            steps = int(a.steps)
            if steps <= 0:
                return z0.clone(), []
            m = z0[:, :self.nm].clone().requires_grad_(True)
            am = z0[:, self.nm:].clone().requires_grad_(True)
            lo = min(float(self.amp_lat.min()), float(z0[:, self.nm].min()))
            hi = max(float(self.amp_lat.max()), float(z0[:, self.nm].max()))
            opt = torch.optim.Adam([{"params": [m], "lr": a.lr_m * self.R}, {"params": [am], "lr": a.lr_a * self.da}])
            base = [g["lr"] for g in opt.param_groups]
            best_E = torch.full((obj.nw,), float("inf"), dtype=torch.float64, device=self.dev)
            best_z = z0.clone()
            hist = []
            req = [p.requires_grad for p in self.model.parameters()]
            self.model.requires_grad_(False)
            try:
                for t in range(steps + 1):
                    zin = torch.cat([m, am], 1)
                    Ew = obj.window(self.decode_grad(zin, b))
                    with torch.no_grad():
                        better = Ew < best_E
                        best_E = torch.where(better, Ew.detach(), best_E)
                        bl = better[obj.leaf_win]
                        best_z = torch.where(bl[:, None], zin.detach(), best_z)
                    hist.append(float(Ew.detach().sum()))
                    if t == steps:
                        break
                    opt.zero_grad(set_to_none=True)
                    Ew.sum().backward()
                    fac = 0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * t / max(1, steps - 1)))
                    if a.warmup:                             # opt-in: linear warm-up (the first Adam steps overshoot)
                        fac *= min(1.0, (t + 1) / a.warmup)
                    for g, lr0 in zip(opt.param_groups, base):
                        g["lr"] = lr0 * fac
                    opt.step()
                    with torch.no_grad():
                        m.mul_(self.R / m.norm(dim=1, keepdim=True).clamp_min(1e-12))
                        am.clamp_(lo, hi)
            finally:
                for p_, r_ in zip(self.model.parameters(), req):
                    p_.requires_grad_(r_)
            return best_z, hist

        # ── soft-to-hard annealed quantization (opt-in, --qopt anneal) ─────
        def anneal(self, b, obj, z0):
            """From the continuous optimum: the morphology enters the decoder as a softmax mixture of its --anneal-k
            nearest codes (weights softmax(kappa cos), back on the code sphere), kappa raised geometrically from
            --kappa[0] to --kappa[1] over --anneal-steps Adam steps until the mixture is one code (soft-to-hard VQ,
            Agustsson et al. 2017; encode-time latent optimisation as Yang et al. 2020); the amplitude is rounded to its
            level with a straight-through gradient. Every --anneal-every steps and at the end the HARD tokens (the top
            code, the rounded level) are decoded; per window the best hard tokens are kept.
            -> (z (L, nm + 1), morph idx, amp idx, the final continuous embedding (search direction), history)."""
            S, K = int(a.anneal_steps), int(a.anneal_k)
            k0, k1 = (float(x) for x in a.kappa.split(","))
            m = z0[:, :self.nm].clone().requires_grad_(True)
            am = z0[:, self.nm:].clone().requires_grad_(True)
            lo = min(float(self.amp_lat.min()), float(z0[:, self.nm].min()))
            hi = max(float(self.amp_lat.max()), float(z0[:, self.nm].max()))
            opt = torch.optim.Adam([{"params": [m], "lr": a.anneal_lr_m * self.R},
                                    {"params": [am], "lr": a.anneal_lr_a * self.da}])
            best_E = torch.full((obj.nw,), float("inf"), dtype=torch.float64, device=self.dev)
            best = None
            hist = dict(soft=[], hard=[])
            draw = self.sampler(b, obj) if a.anneal_points > 0 else None      # opt-in stochastic soft steps
            ctx_k = int(a.ctx_every) if (a.no_ctx_grad or a.ctx_every > 1) else 0    # opt-in: no mixer gradient
            cm = None
            req = [p.requires_grad for p in self.model.parameters()]
            self.model.requires_grad_(False)
            try:
                for t in range(S + 1):
                    kappa = k0 * (k1 / k0) ** (min(t, S - 1) / max(1, S - 1))
                    mn = F.normalize(m, dim=-1)
                    with torch.no_grad():
                        idx = (mn.detach() @ self.code_dir.T).topk(K, dim=1).indices          # (L, K)
                        ai = (self.amp_lat[None, :] - am.detach()[:, 0][:, None]).abs().argmin(1)
                    cos = (mn[:, None, :] * self.code_dir[idx]).sum(-1)
                    p = torch.softmax(kappa * cos, dim=1)
                    ms = (p[..., None] * self.code_lat[idx]).sum(1)
                    ms = ms * (self.R / ms.norm(dim=1, keepdim=True).clamp_min(1e-12))
                    aq = self.amp_lat[ai][:, None]
                    zin = torch.cat([ms, am + (aq - am).detach()], 1)
                    if t % int(a.anneal_every) == 0 or t == S:          # the hard tokens of this iterate
                        with torch.no_grad():
                            zh = torch.cat([self.code_lat[idx[:, 0]], aq], 1)
                            Eh = obj.window(self.decode(zh, b))
                            better = Eh < best_E
                            best_E = torch.where(better, Eh, best_E)
                            bl = better[obj.leaf_win]
                            if best is None:
                                best = [zh.clone(), idx[:, 0].clone(), ai.clone(), m.detach().clone()]
                            else:
                                best = [torch.where(bl[:, None], zh, best[0]), torch.where(bl, idx[:, 0], best[1]),
                                        torch.where(bl, ai, best[2]), torch.where(bl[:, None], m.detach(), best[3])]
                            hist["hard"].append((t, float(Eh.sum())))
                    if t == S:
                        break
                    if ctx_k and (cm is None or t % ctx_k == 0):  # --no-ctx-grad / --ctx-every: mixer output, no grad
                        cm = self._fd.context(zin)
                    if draw is None:
                        Ew = obj.window(self.decode_grad(zin, b, cm=cm))
                    else:                                      # --anneal-points: unbiased estimate on a subset
                        s, scale = draw()
                        Ew = obj.window_sub(self.decode_grad(zin, b, s, cm), s.sel, scale)
                    hist["soft"].append(float(Ew.detach().sum()))
                    opt.zero_grad(set_to_none=True)
                    Ew.sum().backward()
                    opt.step()
                    with torch.no_grad():
                        m.mul_(self.R / m.norm(dim=1, keepdim=True).clamp_min(1e-12))
                        am.clamp_(lo, hi)
            finally:
                for p_, r_ in zip(self.model.parameters(), req):
                    p_.requires_grad_(r_)
            zd = torch.cat([best[3], best[0][:, self.nm:]], 1)
            return best[0], best[1], best[2], zd, hist

        # ── discrete coordinate descent ─────────────────────────────────────
        def colours(self, b):
            src, dst = b["e_src"].cpu().numpy(), b["e_dst"].cpu().numpy()
            L = int(b["leaf_win"].shape[0])
            key = (L, len(src), int(src[:4096].sum()), int(dst[-4096:].sum()), int(src.sum() % 1000003))
            if key not in self.colour_cache:
                if len(self.colour_cache) >= 8:
                    self.colour_cache.pop(next(iter(self.colour_cache)))
                self.colour_cache[key] = TS.greedy_colours(L, src, dst)
            return self.colour_cache[key]

        def search(self, b, obj, z, mi, ai, z_dir, ai_base):
            k, steps_, sweeps = int(a.topk), [int(s) for s in a.amp_steps.split(",")], int(a.sweeps)
            info = dict(colours=0, hist=[], accepted=0, reverted=0)
            if k <= 0 or sweeps <= 0:
                return z, mi, ai, info
            z, mi, ai = z.clone(), mi.clone(), ai.clone()
            K = int(a.sweep_classes)
            if K == 1:                  # opt-in control: every leaf in one class (all tokens change together)
                col = torch.zeros(obj.L, dtype=torch.long, device=self.dev)
            else:
                col = torch.as_tensor(self.colours(b), device=self.dev)
                if K > 1:               # opt-in: the colour classes merged into K groups (neighbours may share one)
                    info["graph_colours"] = int(col.max()) + 1
                    col = col % K
            n_col = int(col.max()) + 1
            info["colours"] = n_col
            cand = (F.normalize(z_dir[:, :self.nm], dim=-1) @ self.code_dir.T).topk(k, dim=1).indices      # (L, k)
            steps_t = torch.as_tensor(steps_, device=self.dev)
            out = self.decode(z, b)
            Ew, S = obj.window(out), obj.support(out)
            info["hist"].append(float(Ew.sum()))
            classes = [torch.nonzero(col == c)[:, 0] for c in range(n_col)]
            local, top = bool(a.sweep_local), float(a.sweep_top)       # opt-in (defaults: whole batch, every leaf)
            if local or top < 1.0:
                info.update(tried=0, cover=[])
            Q = int(b["n_q"])
            for _ in range(sweeps):
                for Lt in classes:
                    if top < 1.0:                      # --sweep-top: only the leaves with the largest support error
                        thr = S.topk(max(1, int(round(top * obj.L)))).values[-1]
                        Lt = Lt[S[Lt] >= thr]
                        if Lt.numel() == 0:
                            continue
                    sp = None
                    if local:                          # --sweep-local: the points whose PoU support touches Lt
                        inc = torch.zeros(obj.L, dtype=torch.bool, device=self.dev)
                        inc[Lt] = True
                        pt = torch.zeros(Q, dtype=torch.bool, device=self.dev)
                        pt[obj.p_pt[inc[obj.p_leaf]]] = True
                        sp = sub_points(torch, b, torch.nonzero(pt)[:, 0])
                        info["cover"].append(sp.n / Q)
                    if local or top < 1.0:
                        info["tried"] += int(Lt.numel())
                    best, bz = S[Lt].clone(), z[Lt].clone()
                    bmi, bai = mi[Lt].clone(), ai[Lt].clone()
                    for j in range(k):
                        cj = cand[Lt, j]
                        for s in steps_t:
                            aj = (ai_base[Lt] + s).clamp(0, self.amp_L - 1)
                            zc = z.clone()
                            zc[Lt, :self.nm] = self.code_lat[cj]
                            zc[Lt, self.nm] = self.amp_lat[aj]
                            if sp is None:
                                ll = obj.support(self.decode(zc, b))[Lt]
                            else:
                                ll = obj.support_sub(self.decode(zc, b, sp), sp)[Lt]
                            bet = ll < best
                            if bool(bet.any()):
                                best = torch.where(bet, ll, best)
                                bz = torch.where(bet[:, None], zc[Lt], bz)
                                bmi, bai = torch.where(bet, cj, bmi), torch.where(bet, aj, bai)
                    imp = best < S[Lt]
                    if not bool(imp.any()):
                        continue
                    zn, min_, ain = z.clone(), mi.clone(), ai.clone()
                    Li = Lt[imp]
                    zn[Li], min_[Li], ain[Li] = bz[imp], bmi[imp], bai[imp]
                    on = self.decode(zn, b)
                    En = obj.window(on)
                    keep_w = En <= Ew                                    # per window: keep only if not worse
                    kl = keep_w[obj.leaf_win]
                    kq = keep_w[obj.qw]
                    info["accepted"] += int(kl[Li].sum())
                    info["reverted"] += int((~kl[Li]).sum())
                    z = torch.where(kl[:, None], zn, z)
                    mi, ai = torch.where(kl, min_, mi), torch.where(kl, ain, ai)
                    out = torch.where(kq, on, out)
                    Ew = torch.where(keep_w, En, Ew)
                    S = obj.support(out)
                info["hist"].append(float(Ew.sum()))
            return z, mi, ai, info

    return CodeOptEvaluator, Objective


def compute(a):
    import torch
    from ariadne.joint.format import JointDataset, default_root
    from ariadne.joint.model import build_from_checkpoint
    from ariadne.joint.pou_cache import PouCache
    from ariadne.joint.registry import load_registry
    from ariadne.joint.transforms import FieldCodec
    from ariadne.joint.windows import OVERLAP
    EJ = load_module("eval_joint", HERE / "eval_joint.py")
    TS = load_module("token_search", HERE / "token_search.py")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = build_from_checkpoint(ck, dev)
    model.eval()
    precision = cfg.get("precision", {}).get("precision", "bf16") if dev.type == "cuda" else "fp32"
    Ev, _ = build_evaluator(EJ, TS, torch, model, dev, a)
    ev = Ev(model, dev, precision, n_max=a.n_max, chunk=a.chunk)
    if a.per_item and Path(a.gaot_constants).exists():        # as eval_joint.py --per-item
        ev.gaot = {k: v for k, v in json.loads(Path(a.gaot_constants).read_text()).items() if not k.startswith("_")}
    reg = load_registry()
    root = a.joint_root or str(default_root())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    settings = dict(steps=a.steps, lr_m=a.lr_m, lr_a=a.lr_a, topk=a.topk, amp_steps=a.amp_steps, sweeps=a.sweeps,
                    n_max=a.n_max, precision=precision, ckpt=str(Path(a.ckpt).resolve()), step=int(ck["step"]))
    if a.warmup:
        settings["warmup"] = a.warmup
    if a.fast_decode:                         # opt-in speed-ups (recorded only when on: old outputs keep resuming)
        settings["fast_decode"] = True
    if a.compile:
        if not a.fast_decode:
            raise SystemExit("--compile needs --fast-decode")
        settings["compile"] = True
    if a.anneal_points:
        settings.update(anneal_points=a.anneal_points, anneal_seed=a.anneal_seed)
    if a.sweep_local:
        settings["sweep_local"] = True
    if a.sweep_top < 1.0:
        settings["sweep_top"] = a.sweep_top
    if a.sweep_classes:
        settings["sweep_classes"] = a.sweep_classes
    if a.no_ctx_grad or a.ctx_every > 1:
        if not a.fast_decode:
            raise SystemExit("--no-ctx-grad / --ctx-every need --fast-decode")
        settings.update(no_ctx_grad=True, ctx_every=a.ctx_every)
    if a.qopt != "snap":
        settings.update(qopt=a.qopt, anneal_steps=a.anneal_steps, anneal_k=a.anneal_k, kappa=a.kappa,
                        anneal_lr_m=a.anneal_lr_m, anneal_lr_a=a.anneal_lr_a, anneal_every=a.anneal_every,
                        anneal_from=a.anneal_from)
    log(f"{a.ckpt} step {ck['step']}; settings {settings}")
    for name in reg.names(a.datasets):
        e = reg[name]
        ds = JointDataset(name, root=root)
        codec = (FieldCodec.from_record(cfg["transforms"][name]) if name in cfg.get("transforms", {})
                 else FieldCodec.from_dataset(ds))
        pou = PouCache(ds, overlap=OVERLAP, strict=True) if ds.kind == "points" else None
        n_all = ds.n_items("test")
        if a.time is not None:                # opt-in: only the test items at time index --time (e.g. RIGNO's t14)
            if a.items:
                raise SystemExit("--time selects among the test items; do not combine it with --items")
            cand = np.flatnonzero(ds.meta("test")[1] == a.time)
            items = [int(cand[k]) for k in select(len(cand), a.max_items)]
        else:
            items = [int(x) for x in a.items.split(",")] if a.items else select(n_all, a.max_items)
        if a.sample_mid:                      # opt-in: the one item of the subset nearest the middle of the test split
            items = [min(items, key=lambda x: (abs(x - n_all // 2), x))]
        if a.shard:                           # opt-in: every n-th item of the selection from the k-th (k/n)
            sk, sn = (int(x) for x in a.shard.split("/"))
            items = items[sk::sn]
        f = out / f"{name}.jsonl"
        done = set()
        if f.exists():
            for line in f.read_text().splitlines():
                r = json.loads(line)
                if r.get("settings") == settings and (not a.per_item or "item_stats" in r):
                    done.add(int(r["item"]))
        ev.codec = codec
        accs = {m: EJ.Acc(ds.fields, ds.static_fields or [], caps=ev.caps) for m in MODES}
        static = {m: set() for m in MODES}
        todo = [i for i in items if i not in done]
        log(f"{name} ({e['type']}, {e['role']}): {len(items)} of {n_all} test items, {len(done)} done")
        for i in todo:
            t0 = time.time()
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            ev.mode, ev.cache, ev.ptr, ev.diag = "compute", [], 0, []
            recs, stats = {}, {}
            keeps = {m: ([] if a.keep else None) for m in MODES}
            for m in MODES:
                if m != "quant":
                    ev.mode, ev.ptr = m, 0
                ev.items = []
                if ds.kind == "grid":
                    ev.eval_grid_item(ds, codec, "test", i, accs[m], static[m], e["type"], keep=keeps[m])
                else:
                    ev.eval_point_item(ds, codec, pou, "test", i, accs[m], keep=keeps[m], n_max=a.n_max)
                recs[m] = [dict(field=r[3], n=r[4], abs_err=r[5], abs_true=r[7], time=r[1], member=r[2])
                           for r in ev.items]
                stats[m] = [list(r) for r in ev.items]
            ev.items = None
            if a.keep:
                save_sample(out / "samples", ds, name, e["type"], i, keeps, recs)
            item_rel = {m: float(np.mean([100 * r["abs_err"] / max(r["abs_true"], 1e-300) for r in recs[m]]))
                        if recs[m] else None for m in MODES}
            peak = torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == "cuda" else 0.0
            row = dict(dataset=name, item=i, settings=settings, records=recs, item_mean_relL1=item_rel,
                       diag=ev.diag, seconds=time.time() - t0, peak_gb=peak)
            if a.per_item:                    # eval_joint.Evaluator._record tuples, in Evaluator.save_items' column order
                row["item_stats"] = stats
            with open(f, "a") as fh:
                fh.write(json.dumps(row) + "\n")
            log(f"  {name} item {i}: " + " | ".join(f"{m} {item_rel[m]:.3f}%" for m in MODES if item_rel[m] is not None)
                + f" ({time.time() - t0:.0f} s, peak {peak:.1f} GB)")
        if a.per_item and f.exists():         # every item of these settings in <out> -> eval_joint's npz, per setting
            rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
            rows = [r for r in rows if r.get("settings") == settings and "item_stats" in r]
            for m in MODES:
                (out / "items" / m).mkdir(parents=True, exist_ok=True)
                ev.items = [tuple(x) for r in rows for x in r["item_stats"][m]]
                ev.save_items(out / "items" / m / f"{name}_items.npz")
            ev.items = None
    log("done")


def save_sample(d, ds, name, typ, i, keeps, recs):
    """Opt-in (--keep): the item's truth and the four predictions per dynamic field, in physical units, with the
    rows they belong to (grid cells via the carve / point indices) -> <d>/<dataset>_<item>.npz."""
    d.mkdir(parents=True, exist_ok=True)
    q = [k for k in keeps["quant"] if not k["static"]]
    z = dict(type=typ, dataset=name, item=int(i), kind=ds.kind, fields=json.dumps([k["field"] for k in q]),
             grid_shape=np.asarray(ds.grid_shape or [0]), member=int(q[0]["member"]), time=int(q[0]["time"]))
    if ds.kind != "grid":
        z["points"] = np.asarray(ds.geometry("test", i).points, np.float32)
    for m in MODES:
        for k in keeps[m]:
            if k["static"]:
                continue
            f = k["field"]
            if m == "quant":
                z[f"{f}__true"] = np.asarray(k["true"], np.float32)
                z[f"{f}__gidx"] = np.asarray(k["gidx"], np.int64)
            z[f"{f}__{m}"] = np.asarray(k["pred"], np.float32)
    z["relL1"] = json.dumps({m: {r["field"]: 100 * r["abs_err"] / max(r["abs_true"], 1e-300) for r in recs[m]}
                             for m in MODES})
    np.savez_compressed(d / f"{name}_{i}.npz", **z)


# ──────────────────────────────────────────────────────────────────────────────
# report
# ──────────────────────────────────────────────────────────────────────────────
def summarise(rows, typ):
    """Pooled per field over the items (as eval_joint.Acc), mean over fields, pooled over fields."""
    out = {}
    for m in MODES:
        err, tot = {}, {}
        for r in rows:
            for x in r["records"][m]:
                err[x["field"]] = err.get(x["field"], 0.0) + x["abs_err"]
                tot[x["field"]] = tot.get(x["field"], 0.0) + x["abs_true"]
        per = {k: 100.0 * err[k] / tot[k] for k in err if tot[k] > 0}
        mean = float(np.mean(list(per.values()))) if per else None
        pooled = 100.0 * sum(err.values()) / max(sum(tot.values()), 1e-300) if per else None
        out[m] = dict(per_field=per, mean=mean, pooled=pooled, headline=pooled if (POOL_3D and typ == "grid3d") else mean)
    return out


def report(a):
    """One table per role (in-distribution / held out): the field datasets (relative L1, %) and the geometry datasets
    (type "geometry": acc in point spacings / missed surface), the four settings each."""
    from ariadne.joint.registry import load_registry
    reg = load_registry()
    out = Path(a.out)
    full_dir = Path(a.full_eval) if a.full_eval else None
    geo = geometry_summary([Path(d) for d in a.geometry.split(",")]) if a.geometry else {}
    res, lines = {}, []
    hdr = ["| dataset | type | items | metric | " + " | ".join(TITLE[m] for m in MODES)
           + " | optimised vs encoder, quantized | optimised vs encoder, continuous | quantized, full test set |",
           "|---|---|---|---|" + "---|" * (len(MODES) + 3)]

    def change(x, y):
        return f"{100 * (y / x - 1):+.1f}%" if x and y is not None else ""
    for role, head in (("train", "In-distribution (training datasets, test split)"),
                       ("heldout", "Held out (zero-shot, test split)")):
        md = []
        for name in reg.names("all"):
            e = reg[name]
            if e["role"] != role or not (out / f"{name}.jsonl").exists():
                continue
            rows = [json.loads(x) for x in (out / f"{name}.jsonl").read_text().splitlines() if x.strip()]
            if not rows:
                continue
            st = rows[-1]["settings"]
            rows = [r for r in rows if r["settings"] == st]
            s = summarise(rows, e["type"])
            full = None
            if full_dir and (full_dir / f"{name}.json").exists():
                fj = json.loads((full_dir / f"{name}.json").read_text())
                full = fj["pooled_relL1"] if (POOL_3D and e["type"] == "grid3d") else fj["mean_relL1"]
            res[name] = dict(type=e["type"], role=role, n_items=len(rows), summary=s, full_test_quant=full, settings=st)
            h = {m: s[m]["headline"] for m in MODES}
            md.append(f"| {name} | {e['type']} | {len(rows)} | rel. L1 (%) | " + " | ".join(f"{h[m]:.3f}" for m in MODES)
                      + f" | {change(h['quant'], h['quant_opt'])} | {change(h['cont'], h['cont_opt'])} | "
                      + (f"{full:.3f}" if full is not None else "") + " |")
        for name, g in geo.items():
            if g["role"] != role:
                continue
            sm = g["summary"]
            cell = {m: (f"{sm[m]['acc']:.4f} / {100 * sm[m]['missed']:.2f}%" if m in sm else "-") for m in MODES}
            acc = {m: sm[m]["acc"] if m in sm else None for m in MODES}
            res[f"{name}:geometry"] = dict(type="geometry", role=role, n_items=g["n_items"], summary=sm)
            md.append(f"| {name} | geometry | {g['n_items']} | acc (spacings) / missed | " + " | ".join(cell[m] for m in MODES)
                      + f" | {change(acc['quant'], acc['quant_opt'])} | {change(acc['cont'], acc['cont_opt'])} |  |")
        if md:
            lines += [f"### {head}", ""] + hdr + md + [""]
    lines += ["Fields: relative L1 in physical units, sum |pred - true| / sum |true| per field pooled over the items; "
              "the mean over the fields, pooled over the fields for 3D grids (as eval_joint.py). Geometry: acc = mean "
              "distance of the decoded surface samples to the true surface, in point spacings (samples within 3 "
              "spacings); missed = share of true surface points with no decoded sample within 1 spacing; changes are "
              "of acc. Same items in all four columns of a row."]
    if a.cost_tex:                                   # opt-in: the cost table for the report
        cost_tex(a, a.cost_tex)
    txt = "\n".join(lines)
    (out / "table.md").write_text(txt + "\n")
    (out / "table.json").write_text(json.dumps(res, indent=1))
    print(txt)


def gpu_name(line):
    """nvidia-smi / job-log GPU string -> a short name."""
    g = line.replace("NVIDIA", "").replace("GeForce", "").strip()
    for k, v in (("A100-PCIE-40GB", "A100 40GB"), ("A100 80GB", "A100 80GB"), ("A100-SXM4-80GB", "A100 80GB"),
                 ("RTX PRO 6000", "RTX Pro 6000"), ("RTX 4090", "RTX 4090"), ("RTX 3090", "RTX 3090")):
        if k in g:
            return v
    return g.split(",")[0].strip()


def cost_tex(a, out_tex):
    """Opt-in (report --cost-tex): LaTeX table of the cost per test item of the two optimisations, from the
    per-batch timings in <out>/<dataset>.jsonl (median over the items; all fields of an item) and, for geometry, the
    search time of token_search.py's rows (continuous + discrete in one call); the GPU from the job logs."""
    import re
    LS = load_module("latent_settings_figure", HERE / "latent_settings_figure.py")
    out = Path(a.out)
    gpu = {}
    for f in sorted(Path(a.logs).glob("co_*.out")) if a.logs else []:
        txt = f.read_text(errors="ignore")
        if " item " not in txt:
            continue
        g = gpu_name(txt.splitlines()[0])
        for ds in set(re.findall(r"^\S+\s+(\S+) item \d+:", txt, re.M)):
            gpu[ds] = g
    geo_gpu = set()
    for d in [Path(x) for x in a.geometry.split(",") if x]:
        for f in sorted((d.parent / "logs").glob("*.out")):
            m = re.search(r"\((NVIDIA [^)]*)\)", f.read_text(errors="ignore")[:800])
            if m:
                geo_gpu.add(gpu_name(m.group(1)))

    def sec(x):
        return f"{x:.2f}" if x < 1 else (f"{x:.1f}" if x < 10 else f"{x:,.0f}".replace(",", "{,}"))

    def name(n, held):
        return LS.NAMES.get(n, n) + ("$^{*}$" if held else "")
    rows = [r"\begin{table}[!htbp]", r"  \centering", r"  \footnotesize",
            r"  \caption{Cost of the two optimizations of \cref{app:latent-settings} per test item, in seconds on one "
            r"GPU: the median over the evaluated items, for all fields of an item together, static ones included (the wave "
            r"speed of the layered acoustic set). Continuous: 400 Adam steps. "
            r"Discrete: 200 annealing steps and one sweep of coordinate descent. For comparison, encoding and decoding "
            r"with the encoder's tokens. Geometry runs both optimizations in one call; its row gives their sum.}",
            r"  \label{tab:latent-settings-cost}",
            r"  \begin{tabular}{@{}llrrrr@{}}", r"    \toprule",
            r"    dataset & GPU & tokens / item & continuous & discrete & encode + decode \\", r"    \midrule"]
    head = {"grid2d": "2D grids", "grid3d": "3D grids", "mesh2d": "2D meshes and point clouds",
            "surface3d": "3D surfaces", "volume3d": "3D volume point clouds"}
    reg_role = {}
    from ariadne.joint.registry import load_registry
    reg = load_registry()
    num = lambda x: f"{x:,.0f}".replace(",", "{,}")  # noqa: E731
    flagged = False
    for typ in ("grid2d", "grid3d", "mesh2d", "surface3d", "volume3d"):
        rows.append(r"    \multicolumn{6}{@{}l}{\emph{" + head[typ] + r"}} \\")
        stats = {}
        for n in LS.ORDER[typ]:
            f = out / f"{n}.jsonl"
            if not f.exists():
                continue
            R = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
            st = R[-1]["settings"]
            R = [r for r in R if r["settings"] == st]
            med = lambda k: float(np.median([sum(b["seconds"][k] for b in r["diag"]) for r in R]))  # noqa: E731
            stats[n] = (float(np.median([sum(b["leaves"] for b in r["diag"]) for r in R])), med("cont_opt"),
                        med("quant_opt"), med("encode_decode"))
        per_tok = {n: v[1] / max(v[0], 1.0) for n, v in stats.items()}
        typical = float(np.median(list(per_tok.values()))) if per_tok else 0.0
        for n, (tok, co, qo, ed) in stats.items():
            mark = r"$^{\dagger}$" if typical and per_tok[n] > 3 * typical else ""   # far above its type's cost
            flagged = flagged or bool(mark)
            rows.append(f"    {name(n, reg[n]['role'] == 'heldout')}{mark} & {gpu.get(n, '?')} & {num(tok)}"
                        + f" & {sec(co)} & {sec(qo)} & {sec(ed)} \\\\")
    g = geometry_cost([Path(x) for x in a.geometry.split(",") if x])
    if g:
        rows.append(r"    \multicolumn{6}{@{}l}{\emph{Geometry} (continuous and discrete together)} \\")
        for n in LS.ORDER["geometry"]:
            if n not in g:
                continue
            tok, s_ = g[n]
            rows.append(f"    {name(n, n in LS.GEO_HELDOUT)} & {', '.join(sorted(geo_gpu)) or '?'} & {num(tok)}"
                        + r" & \multicolumn{2}{c}{" + sec(s_) + r"} & -- \\")
    note = r"$^{*}$held out." + (r" $^{\dagger}$more than three times the cost per token of its data type; the cause "
                                  r"is not investigated." if flagged else "")
    rows += [r"    \bottomrule", r"    \multicolumn{6}{@{}l}{\footnotesize " + note + r"} \\",
             r"  \end{tabular}", r"\end{table}"]
    Path(out_tex).write_text("\n".join(rows) + "\n")
    print("wrote", out_tex)


def geometry_cost(dirs):
    """{dataset: (median leaves, median search seconds)} of token_search.py eval outputs."""
    acc = {}
    for d in dirs:
        for f in sorted(d.glob("*.json")):
            js = json.loads(f.read_text())
            r = [x for x in js.get("rows", []) if x["label"].startswith("search") and x["n_max"] == 32]
            if r:
                acc.setdefault(js["dataset"], []).append((r[0]["leaves"], r[0]["search_s"]))
    return {k: (float(np.median([x[0] for x in v])), float(np.median([x[1] for x in v]))) for k, v in acc.items()}


GEO_ROLE = {"abc": "train", "thingi10k": "train", "gso": "train", "superwing": "train", "drivaernet": "train",
            "nasa_crm": "heldout"}


def geo_mode(label):
    """token_search.py eval row label -> setting."""
    if label == "encoder":
        return "quant"
    if label.startswith("search"):
        return "quant_opt"
    if label.startswith("encoder continuous"):
        return "cont"
    if label.startswith("continuous"):
        return "cont_opt"
    return None


def geometry_summary(dirs, n_max=32, acc_key="acc"):
    """token_search.py eval outputs (--cont-encoder, one gradient config) -> {dataset: dict(role, n_items, summary =
    {setting: dict(acc, missed, n)})}: per setting the mean over the items of acc and missed (levelset_mesh_eval.
    mesh_scores). acc_key (opt-in, 12 Nov 2026): "acc_all" = the mean distance over every decoded vertex."""
    rows = []
    for d in dirs:
        for f in sorted(d.glob("*.json")):
            js = json.loads(f.read_text())
            for r in js.get("rows", []):
                m = geo_mode(r["label"])
                if m and r["n_max"] == n_max and not r.get("valley"):
                    rows.append(dict(dataset=js["dataset"], item=js["item"], mode=m, acc=r[acc_key], missed=r["missed"]))
    res = {}
    for name, role in GEO_ROLE.items():
        sel = [r for r in rows if r["dataset"] == name]
        if not sel:
            continue
        summ = {}
        for m in MODES:
            sm = [r for r in sel if r["mode"] == m]
            if sm:
                summ[m] = dict(acc=float(np.nanmean([np.nan if r["acc"] is None else r["acc"] for r in sm])),
                               missed=float(np.mean([r["missed"] for r in sm])), n=len(sm))
        res[name] = dict(role=role, n_items=len({r["item"] for r in sel}), summary=summ)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["compute", "report"])
    ap.add_argument("--ckpt", default="/path/to/work/ariadne/AE/Ariadne_public_fields_geo/ckpt_final.pt")
    ap.add_argument("--datasets", default="all")
    ap.add_argument("--items", default="", help="explicit test item ids (comma list) instead of --max-items")
    ap.add_argument("--max-items", type=int, default=32, help="evenly spaced test items per dataset")
    ap.add_argument("--joint-root", default=os.environ.get("JOINT_LOCAL"))
    ap.add_argument("--n-max", type=int, default=32)
    ap.add_argument("--chunk", type=int, default=1 << 18)
    ap.add_argument("--opt-max-leaves", type=int, default=65536, help="leaves per optimised batch of windows")
    ap.add_argument("--steps", type=int, default=100, help="cont_opt: Adam steps")
    ap.add_argument("--lr-m", type=float, default=0.03, help="cont_opt: morphology step (code sphere radii)")
    ap.add_argument("--lr-a", type=float, default=2.0, help="cont_opt: amplitude step (level spacings)")
    ap.add_argument("--topk", type=int, default=4, help="quant_opt: codes per leaf")
    ap.add_argument("--amp-steps", default="-2,-1,0,1,2", help="quant_opt: amplitude levels around the optimum's")
    ap.add_argument("--sweeps", type=int, default=1, help="quant_opt: sweeps over the colour classes")
    ap.add_argument("--warmup", type=int, default=0, help="cont_opt: linear step-size warm-up steps (opt-in)")
    ap.add_argument("--qopt", choices=["snap", "anneal"], default="snap",
                    help="quant_opt start: the snapped continuous optimum, or soft-to-hard annealing from it (opt-in)")
    ap.add_argument("--anneal-steps", type=int, default=150)
    ap.add_argument("--anneal-k", type=int, default=16, help="anneal: nearest codes in the soft mixture")
    ap.add_argument("--kappa", default="50,5000", help="anneal: softmax sharpness (on the cosine), start,end")
    ap.add_argument("--anneal-lr-m", type=float, default=0.01, help="anneal: morphology step (code sphere radii)")
    ap.add_argument("--anneal-lr-a", type=float, default=1.0, help="anneal: amplitude step (level spacings)")
    ap.add_argument("--anneal-every", type=int, default=10, help="anneal: decode the hard tokens every n steps")
    ap.add_argument("--anneal-from", choices=["cont_opt", "cont"], default="cont_opt",
                    help="anneal: start from the continuous optimum or from the encoder's continuous embedding")
    ap.add_argument("--fast-decode", action="store_true",
                    help="opt-in: decoder with its geometry-only terms cached per batch (same values, faster)")
    ap.add_argument("--compile", action="store_true",
                    help="opt-in (--fast-decode): the decoder's token mixer and point field through torch.compile")
    ap.add_argument("--fast-chunk", type=int, default=1 << 19,
                    help="--fast-decode: PoU pairs per leaf chunk of the whole-batch decodes")
    ap.add_argument("--anneal-points", type=int, default=0,
                    help="opt-in: anneal soft steps on this many random query points per window (0 = all)")
    ap.add_argument("--anneal-seed", type=int, default=0, help="--anneal-points: random seed")
    ap.add_argument("--sweep-local", action="store_true",
                    help="opt-in: sweep candidates scored on the points whose PoU support touches the colour class")
    ap.add_argument("--sweep-top", type=float, default=1.0,
                    help="opt-in: sweep only the leaves in this top fraction of support error (1 = all)")
    ap.add_argument("--sweep-classes", type=int, default=0,
                    help="opt-in: the sweep's leaf classes: 0 = the kNN graph colouring (default), 1 = every leaf at "
                         "once, K > 1 = the colours merged into K groups (colour mod K)")
    ap.add_argument("--no-ctx-grad", action="store_true",
                    help="opt-in (--fast-decode): anneal soft steps without the gradient through the decoder's token "
                         "mixer (its output is exact, computed without gradients)")
    ap.add_argument("--ctx-every", type=int, default=1,
                    help="opt-in (--fast-decode): recompute the token-mixer output of the soft steps every k steps "
                         "(stale in between, no mixer gradient); 1 = every step")
    ap.add_argument("--full-eval", default="", help="report: eval_joint output dir of the full test sets (reference)")
    ap.add_argument("--sample-mid", action="store_true",
                    help="opt-in: only the item of the --max-items subset nearest the middle of the test split")
    ap.add_argument("--keep", action="store_true",
                    help="opt-in: save the truth and the four predictions per item to <out>/samples/ (renders)")
    ap.add_argument("--per-item", action="store_true",
                    help="opt-in: also record eval_joint.py --per-item's sums per item and field for each setting "
                         "(-> <out>/items/<setting>/<dataset>_items.npz)")
    ap.add_argument("--gaot-constants", default=str(HERE / "gaot_constants.json"),
                    help="GAOT z-score constants for --per-item (as eval_joint.py)")
    ap.add_argument("--time", type=int, default=None,
                    help="opt-in: only the test items at this time index (then --max-items evenly spaced; 0 = all)")
    ap.add_argument("--shard", default="", help="opt-in: k/n = every n-th selected item from the k-th")
    ap.add_argument("--geometry", default="", help="report: token_search.py eval output dirs (comma list)")
    ap.add_argument("--cost-tex", default="", help="report: also write the cost table (LaTeX) to this file")
    ap.add_argument("--logs", default="/path/to/scratch/ariadne/code_opt/logs",
                    help="report --cost-tex: the compute jobs' logs (GPU names)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    compute(a) if a.mode == "compute" else report(a)


if __name__ == "__main__":
    main()
