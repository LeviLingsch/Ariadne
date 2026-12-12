#!/usr/bin/env python
"""CPU self-tests for the Track B isolating runs (RiemannCurved), called at the end of
`python scripts/train_context_decoder.py --selftest ...` (or standalone: python scripts/selftest_trackb.py
[--init-tok CKPT] [--selftest-ctx CKPT]).

  [B1 size]   the B1 flags (--mix-d 256 --mix-layers 4 --ctx-dim 64 --dec-width 256 --dec-layers 6) build the
              intended modules through the training script's own path (context_trackb.build_training_model);
              parameter counts vs the standard decoder
  [B1 warm]   the expanded warm start (wider + deeper field) is function-preserving: mixer off / overlap 0 ==
              the local decoder; overlap 0.5 == the standard-size warm-started decoder; at the tokenizer's size it
              IS ContextDecoder.warm_start; gradients reach the new units / layers
  [B2]        a bigger-encoder tokenizer (d 128, 5 layers) runs through ContextTokenizer with --finetune-encoder
  [B3 split]  the encoder split before its head (patch_features / tok_features + head + quantize) == tok.encode
              bit for bit
  [B3 step0]  EncCtxTokenizer built from CtxDec_riemann_p4_ftenc (--init-ctx, 2 encoder hops, zero-init) ==
              that checkpoint's ContextTokenizer bit for bit: tokens and decoded values, on 2 whole test fields
              (eval batch) and on a crop-24 training window, eval and train mode; the continuation control
              (--init-ctx, no encoder context) too
  [B3 field]  with non-zero context weights a token depends on its patch AND its neighbours: perturbing one
              interior leaf moves the pre-quantization codes of leaves within 2 hops only (others bit-identical,
              the other field untouched); one token per leaf, on the FSQ grid, 23.08 bits
  [B3 grad]   the zero-init layer and the encoder get gradients at step 0; checkpoint round trip
              (build_context_model -> EncCtxTokenizer) reproduces the outputs
  [B3 rim]    check_encctx_windows: crop 24 / rim 6 is exact for 2 encoder hops (tokens of every scored leaf's
              1-hop neighbours and PoU candidates, all placements); crop 16 / rim 2 with 0 hops is exact (the
              reference guarantee); crop 16 / rim 2 with 2 hops is NOT (count reported = the truncation)
"""
from __future__ import annotations

import argparse
import io
import math
from collections import deque
from pathlib import Path

import h5py
import numpy as np
import torch

from ariadne.dataloader.region_patches import (RIEMANN_PATH, RIEMANN_STATS, RiemannRegionStream, collate,
                                                 fixed_batches, grid_leaves, leaves_geometry, patch_positions,
                                                 with_values)
from ariadne.model.context_decoder_scaling import n_params, warm_start_expanded
from ariadne.model.context_trackb import build_training_model
from ariadne.model.patch_context_decoder import (ENC_GRAD_PAIR_BUDGET, ENC_PAIR_BUDGET, ContextDecoder,
                                                 ContextTokenizer, build_context_model)
from ariadne.model.patch_encoder_context import (EncCtxTokenizer, check_encctx_windows, patch_features,
                                                 quantize, tok_features)
from ariadne.model.patch_gnn_ae import PatchGNNTokenizer

B1_FLAGS = dict(mix_d=256, mix_layers=4, ctx_dim=64, dec_width=256, dec_layers=6)


def _ns(**kw):
    base = dict(init_ctx=None, no_warm_start=False, finetune_encoder=False, enc_pairs=ENC_PAIR_BUDGET,
                enc_grad_pairs=ENC_GRAD_PAIR_BUDGET, enc_ctx_layers=0, enc_ctx_d=128, enc_ctx_lr=None, lr=5e-4,
                source="riemann", crop=16, rim=2, overlap=0.5, knn=12)
    base.update(kw)
    return argparse.Namespace(**base)


def _dec_kw(tok, overlap=0.5, **kw):
    d = dict(z_dim=tok.nm + 1, ctx_dim=32, mix_d=128, mix_layers=4, dec_width=tok.dec.width,
             dec_layers=tok.dec.n_layers, pe_freq=(tok.dec.pe.out_dim - 3) // 6, overlap=overlap)
    d.update(kw)
    return d


def _fresh_tok(tok_kw, state=None):
    t = PatchGNNTokenizer(**tok_kw)
    if state is not None:
        t.load_state_dict(state)
    return t.eval()


def whole_field_batch(members=(9820, 9999), t=20, field="rho", overlap=0.5, knn=12):
    """As eval_context_decoder.eval_riemann: whole 128^2 fields, 32x32 leaves, one window per field."""
    p, G0 = 4, 128
    nL = G0 // p
    gl = grid_leaves(nL, nL, p, 1.0 / G0)
    pos = np.broadcast_to(patch_positions(p), (nL * nL, p * p, 3))
    geo = leaves_geometry(pos, np.ones((nL * nL, p * p), bool), gl.carve, gl.centers, gl.halves, gl.levels,
                          gl.counts, gl.points, overlap, knn)
    m_, s_ = RIEMANN_STATS[field]
    with h5py.File(RIEMANN_PATH, "r") as h:
        G = np.stack([h[field][m, t] for m in members]).astype(np.float32)
    Gz = (G - m_) / s_
    return collate([with_values(geo, gl.carve, Gz[k].ravel()) for k in range(len(members))])


def window_batch(crop=24, rim=6, batch=2, seed=3):
    st = RiemannRegionStream(split="train", batch=batch, crop=crop, rim=rim, snaps_per_read=1, batches_per_read=1,
                             seed=seed)
    return fixed_batches(st, 1)[0]


def _hops(src, dst, L, l0):
    nb = [[] for _ in range(L)]
    for s_, d_ in zip(src.tolist(), dst.tolist()):
        nb[d_].append(s_)
    dist = np.full(L, -1); dist[l0] = 0
    q = deque([l0])
    while q:
        x = q.popleft()
        for y in nb[x]:
            if dist[y] < 0:
                dist[y] = dist[x] + 1; q.append(y)
    return dist


def selftest_b1(tok):
    ok = True
    std = ContextDecoder(**_dec_kw(tok))
    kw = _dec_kw(tok, **B1_FLAGS)
    dec, model, groups, extra = build_training_model(_ns(ctx_dim=64), tok, None, kw, torch.device("cpu"))
    mx = dec.mixer
    sizes_ok = (mx.embed[-1].out_features == 256 and len(mx.layers) == 4 and dec.ctx_dim == 64
                and mx.out[-1].out_features == 64 and dec.field.width == 256 and dec.field.n_layers == 6
                and dec.field.lat.in_features == tok.nm + 1 + 64 and type(model) is ContextTokenizer and not groups)
    print(f"[selftest B1 size] flags {B1_FLAGS}: decoder {n_params(dec):,} params (mixer {n_params(dec.mixer):,}, field "
          f"{n_params(dec.field):,}, heads {n_params(dec.head_m) + n_params(dec.head_s):,}) = "
          f"{n_params(dec) / n_params(std):.2f}x the standard {n_params(std):,} (mixer {n_params(std.mixer):,}, field "
          f"{n_params(std.field):,}); modules as intended: {sizes_ok}")
    ok &= sizes_ok and 3.5 < n_params(dec) / n_params(std) < 5.0
    # equal size: warm_start_expanded IS warm_start
    torch.manual_seed(0); a = ContextDecoder(**_dec_kw(tok)); torch.manual_seed(0); b_ = ContextDecoder(**_dec_kw(tok))
    a.warm_start(tok); warm_start_expanded(b_, tok)
    same = all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b_.state_dict().values()))
    print(f"[selftest B1 warm] at the tokenizer's field size warm_start_expanded == warm_start (state dicts): {same}")
    ok &= same
    # function preservation: overlap 0, mixer off / on == local decoder
    from train_context_decoder import _toy_grid_window
    _, b0, _ = _toy_grid_window(overlap=0.0)
    wide0 = ContextDecoder(**_dec_kw(tok, overlap=0.0, **B1_FLAGS)); warm_start_expanded(wide0, tok)
    m0 = ContextTokenizer(tok, wide0).eval()
    with torch.no_grad():
        z, _, _ = m0.tokens(b0["leaf_pos"], b0["leaf_val"], b0["leaf_mask"], graph=b0)
        loc = m0.local(z, b0)
        d0 = (m0.decode(z, b0, use_mixer=False) - loc).abs().max().item()
        d1 = (m0.decode(z, b0, use_mixer=True) - loc).abs().max().item()
    print(f"[selftest B1 warm] wide+deep field, overlap 0: mixer off == local {d0:.2e}, mixer on (zero cols) == local {d1:.2e}")
    ok &= d0 < 1e-5 and d1 < 1e-5
    # overlap 0.5: == the standard-size warm-started decoder (same PoU blend of the same own-leaf functions)
    _, b5, _ = _toy_grid_window(overlap=0.5)
    wide = ContextDecoder(**_dec_kw(tok, **B1_FLAGS)); warm_start_expanded(wide, tok)
    stdw = ContextDecoder(**_dec_kw(tok)); stdw.warm_start(tok)
    mw, ms = ContextTokenizer(tok, wide).eval(), ContextTokenizer(tok, stdw).eval()
    with torch.no_grad():
        z, _, _ = mw.tokens(b5["leaf_pos"], b5["leaf_val"], b5["leaf_mask"], graph=b5)
        dd = (mw.decode(z, b5) - ms.decode(z, b5)).abs().max().item()
    print(f"[selftest B1 warm] wide+deep field, overlap 0.5, mixer on: == standard warm-started decoder, max|diff| {dd:.2e}")
    ok &= dd < 1e-5
    # gradients reach the new units and the new layers
    mw.train()
    loss = (mw(b5) - b5["q_val"]).abs().mean()
    wide.zero_grad(); loss.backward()
    w = tok.dec.width
    g_out = wide.field.out.weight.grad[:, w:].abs().sum().item()
    g_blk = wide.field.layers[0].weight.grad[:w, w:].abs().sum().item()
    g_new = wide.field.layers[-1].weight.grad[:w].abs().sum().item()
    print(f"[selftest B1 warm] step-0 grads: out cols of new units {g_out:.2e}, old<-new blocks {g_blk:.2e}, "
          f"extra layer rows {g_new:.2e}")
    ok &= g_out > 0 and g_blk > 0 and g_new > 0
    return ok


def selftest_b2():
    torch.manual_seed(0)
    big = PatchGNNTokenizer(d=128, n_layers=5).eval()
    small = PatchGNNTokenizer().eval()
    dec = ContextDecoder(**_dec_kw(big)); dec.warm_start(big)
    m = ContextTokenizer(big, dec, finetune_encoder=True).train()
    b = window_batch(crop=8, rim=2, batch=2)
    loss = (m(b) - b["q_val"]).abs().mean()
    loss.backward()
    g = sum(p.grad.abs().sum().item() for p in big.enc.parameters() if p.grad is not None)
    ok = math.isfinite(loss.item()) and g > 0
    print(f"[selftest B2] bigger encoder (d 128, 5 layers): tokenizer {n_params(big):,} params (encoder "
          f"{n_params(big.enc):,}) vs standard {n_params(small):,} (encoder {n_params(small.enc):,}), "
          f"{big.bits_per_site:.2f} bits/token; context fwd/bwd with --finetune-encoder: loss {loss.item():.4f}, "
          f"|grad encoder| {g:.2e}: {ok}")
    for p in big.parameters():
        p.requires_grad_(False)
    return ok


def selftest_b3(args, tok):
    ok = True
    dev = torch.device("cpu")
    # [B3 split]
    b = window_batch(crop=8, rim=2, batch=2)
    with torch.no_grad():
        enc = tok.encode(b["leaf_pos"], b["leaf_val"], b["leaf_mask"])
        f = tok_features(tok, b["leaf_pos"], b["leaf_val"], b["leaf_mask"])
        lat, mi, ai = quantize(tok, tok.enc.head(f))
        mean, std = tok._stats(b["leaf_val"], b["leaf_mask"])
        resid = ((b["leaf_val"] - mean) / std * b["leaf_mask"].float())[..., None]
        ctxv = torch.cat([mean, std.log()], -1)
        eq_f = torch.equal(tok.enc.head(patch_features(tok.enc, b["leaf_pos"], resid, b["leaf_mask"], ctxv)),
                           tok.enc(b["leaf_pos"], resid, b["leaf_mask"], ctx=ctxv))
    same = eq_f and torch.equal(lat, enc["latent"]) and torch.equal(mi, enc["morph_idx"]) and torch.equal(ai, enc["amp_idx"])
    print(f"[selftest B3 split] head(patch_features) == PatchEncoder.forward: {eq_f}; quantize(head(tok_features)) == "
          f"tok.encode (latent, indices): {same}")
    ok &= same

    # [B3 rim]
    r24 = check_encctx_windows(24, 6, 2)
    r16_0 = check_encctx_windows(16, 2, 0)
    r16_2 = check_encctx_windows(16, 2, 2)
    print(f"[selftest B3 rim] crop 24 / rim 6, 2 encoder hops: {r24['bad']}/{r24['scored']} scored leaves with a truncated "
          f"needed token (all 81 placements); crop 16 / rim 2, 0 hops: {r16_0['bad']}/{r16_0['scored']}; crop 16 / rim 2, "
          f"2 hops: {r16_2['bad']}/{r16_2['scored']} (truncated)")
    ok &= r24["bad"] == 0 and r16_0["bad"] == 0 and r16_2["bad"] > 0

    ctx_path = getattr(args, "selftest_ctx", None)
    if not (ctx_path and Path(ctx_path).exists()):
        print(f"[selftest B3 step0] SKIPPED: no context checkpoint ({ctx_path})")
        return ok
    ck = torch.load(ctx_path, map_location=dev)
    tok_kw = ck["config"]["tok_kw"]
    dec_kw = ck["config"]["dec_kw"]
    base = build_context_model(ck, dev)                      # CtxDec_riemann_p4_ftenc as evaluated
    a3 = _ns(init_ctx=ctx_path, finetune_encoder=True, enc_ctx_layers=2, crop=24, rim=6)
    ac = _ns(init_ctx=ctx_path, finetune_encoder=True, enc_ctx_layers=0, crop=24, rim=6)
    _, m3, g3, x3 = build_training_model(a3, _fresh_tok(tok_kw), tok_kw, dec_kw, dev)
    _, mc, gc, _ = build_training_model(ac, _fresh_tok(tok_kw), tok_kw, dec_kw, dev)
    ok &= type(m3) is EncCtxTokenizer and type(mc) is ContextTokenizer and len(g3) == 1 and not gc
    print(f"[selftest B3 step0] {ctx_path} (step {ck.get('step')}): encoder context {x3['n_params_enc_ctx']:,} params, "
          f"tokenizer {x3['n_params_tokenizer']:,} (encoder {x3['n_params_encoder']:,}), decoder "
          f"{x3['n_params_mixer'] + x3['n_params_field']:,}+heads")
    wf = whole_field_batch()
    wb = window_batch(crop=24, rim=6, batch=2)
    for name, bb in (("2 whole test fields (eval batch)", wf), ("crop-24 training window", wb)):
        with torch.no_grad():
            m3.eval(); mc.eval()
            zb, mib, aib = base.tokens(bb["leaf_pos"], bb["leaf_val"], bb["leaf_mask"], graph=bb)
            z3, mi3, ai3 = m3.tokens(bb["leaf_pos"], bb["leaf_val"], bb["leaf_mask"], graph=bb)
            tok_same = torch.equal(zb, z3) and torch.equal(mib, mi3) and torch.equal(aib, ai3)
            ob, o3, oc = base(bb), m3(bb), mc(bb)
        m3.train(); mc.train()
        t3, tc = m3(bb), mc(bb)                                # training path (grad through the encoder)
        d3, dc = (o3 - ob).abs().max().item(), (oc - ob).abs().max().item()
        dt3, dtc = (t3.detach() - ob).abs().max().item(), (tc.detach() - ob).abs().max().item()
        print(f"[selftest B3 step0] {name}: L={len(bb['leaf_logh'])}, tokens identical {tok_same}; max|out - "
              f"CtxDec_ftenc| eval: B3 {d3:.1e}, control {dc:.1e}; train mode: B3 {dt3:.1e}, control {dtc:.1e}")
        ok &= tok_same and d3 == 0.0 and dc == 0.0 and dt3 == 0.0 and dtc == 0.0
    # [B3 chunks] the encoder runs on the SAME chunk shapes as ContextTokenizer.tokens (legacy padded 16384-leaf
    # chunks for n <= 16, also under grad), so B3 and the control do identical GPU arithmetic at step 0
    import ariadne.model.patch_encoder_context as pec
    shapes, orig = [], pec.tok_features
    pec.tok_features = lambda t, p_, v_, m_: (shapes.append(tuple(m_.shape)), orig(t, p_, v_, m_))[1]
    try:
        Lb = 4608
        g = torch.Generator().manual_seed(5)
        pos_ = torch.from_numpy(np.broadcast_to(patch_positions(4), (Lb, 16, 3)).copy())
        m3.train()
        m3.features(pos_, torch.randn(Lb, 16, generator=g), torch.ones(Lb, 16, dtype=torch.bool), True)
    finally:
        pec.tok_features = orig
    print(f"[selftest B3 chunks] fine-tuning features on {Lb} leaves x 16 points: encoder chunks {shapes} "
          f"(ContextTokenizer.tokens: one padded chunk of <= 16384 leaves)")
    ok &= shapes == [(Lb, 16)]
    # [B3 grad] step 0: the zero layer and the encoder receive gradient
    m3.train()
    loss = (m3(wb) - wb["q_val"]).abs().mean()
    m3.zero_grad(set_to_none=True); loss.backward()
    g_last = m3.enc_ctx.mixer.out[-1].weight.grad.abs().sum().item()
    g_enc = sum(p.grad.abs().sum().item() for p in m3.tok.enc.parameters() if p.grad is not None)
    g_fin = all(torch.isfinite(p.grad).all() for p in m3.parameters() if p.grad is not None)
    print(f"[selftest B3 grad] step 0: |grad zero-init layer| {g_last:.2e}, |grad encoder| {g_enc:.2e}, finite {g_fin}")
    ok &= g_last > 0 and g_enc > 0 and bool(g_fin)
    # [B3 field] non-zero context: receptive field = 2 hops, quantization per patch
    with torch.no_grad():
        torch.manual_seed(1)
        torch.nn.init.normal_(m3.enc_ctx.mixer.out[-1].weight, std=0.05)
        m3.eval()
        L = wf["leaf_mask"].shape[0]
        l0 = 16 * 32 + 16                                      # interior leaf of field 0

        def prequant(bb):
            f = m3.features(bb["leaf_pos"], bb["leaf_val"], bb["leaf_mask"], False, m3.pair_budget)
            return m3.tok.enc.head(m3.enc_ctx(f, bb["leaf_logh"], bb["leaf_logn"], bb["e_src"], bb["e_dst"],
                                              bb["e_rel"], bb["e_logr"]))
        zq0 = prequant(wf)
        wf2 = dict(wf); v2 = wf["leaf_val"].clone()
        v2[l0] = v2[l0] + torch.randn(v2.shape[1], generator=torch.Generator().manual_seed(4))
        wf2["leaf_val"] = v2
        zq1 = prequant(wf2)
        moved = ((zq1 - zq0).abs().max(1).values > 0).numpy()
        hop = _hops(wf["e_src"].numpy(), wf["e_dst"].numpy(), L, l0)
        far = (hop < 0) | (hop > 2)
        n1, n2 = int(moved[hop == 1].sum()), int(moved[hop == 2].sum())
        loc_ok = not moved[far].any() and moved[l0] and n1 == int((hop == 1).sum()) and n2 > 0
        z3, mi3, ai3 = m3.tokens(wf["leaf_pos"], wf["leaf_val"], wf["leaf_mask"], graph=wf)
        zl = z3.double()
        qm = zl[:, :8] * torch.tensor([2, 2, 2, 1, 1, 1, 1, 1], dtype=torch.float64)
        on_grid = bool(torch.allclose(qm, qm.round(), atol=1e-4) and torch.allclose(zl[:, 8] * 512, (zl[:, 8] * 512).round(), atol=1e-3))
        changed = int((mi3 != base.tokens(wf["leaf_pos"], wf["leaf_val"], wf["leaf_mask"])[1]).sum())
    print(f"[selftest B3 field] random context weights, one interior leaf's inputs perturbed: pre-quant codes moved for "
          f"the leaf itself {bool(moved[l0])}, {n1}/{int((hop == 1).sum())} 1-hop and {n2}/{int((hop == 2).sum())} 2-hop "
          f"leaves, {int(moved[far].sum())}/{int(far.sum())} leaves beyond 2 hops (incl. the other field): {loc_ok}")
    print(f"[selftest B3 field] tokens: {z3.shape[0]} for {L} leaves, on the FSQ grid {on_grid}, {m3.tok.bits_per_site:.2f} "
          f"bits/token; {changed} of {L} morphology codes differ from the patch-local tokens")
    ok &= loc_ok and z3.shape[0] == L and on_grid and abs(m3.tok.bits_per_site - 23.0768) < 1e-3 and changed > 0
    # [B3 grad] checkpoint round trip (as saved by train_context_decoder.py)
    cfg = dict(ck["config"], **{k: v for k, v in x3.items()})
    buf = io.BytesIO()
    torch.save({"model": m3.dec.state_dict(), "tok": m3.tok.state_dict(), "enc_ctx": m3.enc_ctx.state_dict(),
                "config": cfg, "step": 0}, buf)
    buf.seek(0)
    re = build_context_model(torch.load(buf, map_location=dev), dev)
    with torch.no_grad():
        dr = (re(wf) - m3(wf)).abs().max().item()
    print(f"[selftest B3 grad] checkpoint round trip: {type(re).__name__}, max|diff| {dr:.1e}")
    ok &= type(re) is EncCtxTokenizer and dr == 0.0
    try:
        re.tokens(wf["leaf_pos"], wf["leaf_val"], wf["leaf_mask"])
        ok = False
        print("[selftest B3 grad] tokens() without the graph did NOT raise")
    except ValueError:
        pass
    return ok


def selftest_trackb(args, tok):
    torch.manual_seed(0)
    ok = selftest_b1(tok)
    ok &= selftest_b2()
    ok &= selftest_b3(args, tok)
    print(f"[selftest trackB] {'passed' if ok else 'FAILED'}")
    return ok


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from ariadne.model.patch_context_decoder import load_tokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-tok")
    ap.add_argument("--selftest-ctx", default="/path/to/home/ariadne/AE/CtxDec_riemann_p4_ftenc/ckpt.pt")
    a = ap.parse_args()
    t = load_tokenizer(a.init_tok, torch.device("cpu")) if a.init_tok else PatchGNNTokenizer().eval()
    raise SystemExit(0 if selftest_trackb(a, t) else 1)
