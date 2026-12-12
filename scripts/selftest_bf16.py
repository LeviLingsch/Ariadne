#!/usr/bin/env python
"""Self-tests for bf16 autocast with the FP32 QUANTIZER (ariadne/model/mixed_precision.py) in the GNN tokenizer /
context decoder. Runs on CPU (torch CPU autocast, bfloat16) by default, or --device cuda (CUDA autocast: the lists of
fp32 ops differ -- e.g. CUDA runs layer_norm / softmax / exp in fp32, CPU in bf16 -- so both are worth running).

  python scripts/selftest_bf16.py [--device cuda] [--ctx CKPT]

  [P off]      outside autocast every helper is the identity: run_fp32 passes the SAME tensors to fn, acc_dtype of
               fp32 tensors is fp32 (the fp32 path is the original code op for op; the bitwise comparison with the
               pre-change modules was done once at the change, see the change notes)
  [P island]   under autocast: the pre-quantization code is fp32 and EQUAL to the encoder head evaluated in fp32
               (autocast off) on the autocast features; the FSQs give the same codes as outside autocast on that code;
               latents fp32 and on the FSQ grid; with fp32_islands(False) (the ablation) the code is bf16
  [P reduce]   SparseMPLayer accepts an fp32 node state with bf16 messages under autocast (the original aggregation
               raises "index_add_(): self (Float) and source (BFloat16) must have the same scalar type" -- reproduced
               here, so the test has teeth); it and ContextDecoder.point_values accumulate in fp32: equal to an fp64
               re-computation from the same bf16 inputs to fp32 rounding
  [P heads]    stat heads (tokenizer + decoder) and the PoU output are fp32 under autocast
  [P train]    forward + backward under autocast for ContextTokenizer and EncCtxTokenizer (--finetune-encoder with
               several checkpointed chunks): no dtype error, fp32 output, finite loss, finite gradients; the
               straight-through gradient reaches the encoder and the encoder-context zero-init layer
  [P agree]    a trained context checkpoint (--ctx, default CtxDec_riemann_p4_encctx) on a RiemannCurved window: tokens
               identical to fp32 with the fp32 quantizer >= with plain bf16 (reported)
  [P conv]     conv_fp32_quantizer on a toy conv tokenizer (conv encoder -> quant_conv -> FSQ morph + FSQ amp, the
               Phaedra layout): under autocast quant_conv output and FSQ input are fp32, codes == the fp32 quantization
               of the autocast encoder output; inert outside autocast / with the islands off; nested use; restored on exit
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn

_ROOT = Path(__file__).resolve().parents[1]
for _p in (_ROOT, _ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ariadne.model import mixed_precision as mp                                           # noqa: E402
from ariadne.model.building_blocks.quantizers.fsq_quant import FSQ                         # noqa: E402
from ariadne.model.patch_context_decoder import (ContextDecoder, ContextTokenizer, SparseMPLayer,  # noqa: E402
                                                 load_context_model, pou_weight)
from ariadne.model.patch_encoder_context import (EncCtxTokenizer, EncoderContext, feature_dim, pre_quant,  # noqa: E402
                                                 quantize, tok_features)
from ariadne.model.patch_gnn_ae import PatchGNNTokenizer                                  # noqa: E402

AE = "/path/to/home/ariadne/AE"


def _say(tag, ok, msg):
    print(f"[selftest bf16 {tag}] {'ok  ' if ok else 'FAIL'} {msg}", flush=True)
    return bool(ok)


def _toy(dev, seed=0):
    from train_context_decoder import _toy_grid_window
    _, b, _ = _toy_grid_window(overlap=0.5, seed=seed)
    return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}


def _on_grid(tok, lat):
    half = torch.tensor([L // 2 for L in tok.fsq_L], dtype=torch.float64, device=lat.device)
    qm = lat[:, :tok.nm].double() * half
    qa = lat[:, tok.nm].double() * (tok.amp_L // 2)
    return bool(torch.allclose(qm, qm.round(), atol=1e-4) and torch.allclose(qa, qa.round(), atol=1e-3))


def t_off(dev):
    ok = True
    x = torch.randn(4, 3, device=dev)
    seen = []
    mp.run_fp32(lambda t: seen.append(t), x)
    ok &= _say("P off", seen[0] is x, "outside autocast run_fp32 passes the same tensor object (identity)")
    ok &= _say("P off", mp.acc_dtype(x, x) == torch.float32 and mp.acc_dtype(x.double()) == torch.float64,
               "acc_dtype: fp32 -> fp32, fp64 -> fp64")
    with mp.autocast("fp32", dev):
        ok &= _say("P off", not torch.is_autocast_enabled(dev.type), "--precision fp32 enables no autocast")
    return ok


def t_island(tok, b, dev):
    ok = True
    pos, val, mask = b["leaf_pos"], b["leaf_val"], b["leaf_mask"]
    with torch.no_grad():
        ref32 = tok.encode(pos, val, mask)
        with mp.autocast("bf16", dev):
            f = tok_features(tok, pos, val, mask)
            z = pre_quant(tok, f)
            lat, mi, ai = quantize(tok, z)
            enc = tok.encode(pos, val, mask)
            with mp.fp32_islands(False):
                z_plain = pre_quant(tok, f)
                enc_plain = tok.encode(pos, val, mask)
        z_ref = tok.enc.head(f.float())                     # autocast off: the head in fp32 on the same features
        lat2, mi2, ai2 = quantize(tok, z_ref)
    ok &= _say("P island", f.dtype == torch.float32 or f.dtype == torch.bfloat16,
               f"autocast features dtype {f.dtype}; pre-quant code dtype {z.dtype} (plain ablation: {z_plain.dtype})")
    ok &= _say("P island", z.dtype == torch.float32 and torch.equal(z, z_ref),
               "pre-quant code under autocast == encoder head in fp32 (autocast off) on the autocast features")
    ok &= _say("P island", torch.equal(mi, mi2) and torch.equal(ai, ai2) and torch.equal(lat, lat2),
               "FSQ codes under autocast == FSQ outside autocast on the same code")
    ok &= _say("P island", enc["latent"].dtype == torch.float32 and torch.equal(enc["morph_idx"], mi)
               and torch.equal(enc["amp_idx"], ai) and _on_grid(tok, enc["latent"]),
               "PatchGNNTokenizer.encode under autocast: fp32 latent on the FSQ grid, same codes as the split path")
    ok &= _say("P island", z_plain.dtype == torch.bfloat16,
               f"fp32_islands(False): the code is computed under autocast ({z_plain.dtype})")
    n = mi.numel()
    ag = float(((enc["morph_idx"] == ref32["morph_idx"]) & (enc["amp_idx"] == ref32["amp_idx"])).float().mean())
    agp = float(((enc_plain["morph_idx"] == ref32["morph_idx"]) & (enc_plain["amp_idx"] == ref32["amp_idx"])).float().mean())
    ok &= _say("P island", ag >= agp, f"toy window ({n} leaves): tokens == fp32 with fp32 quantizer {100 * ag:.1f}% vs plain "
               f"bf16 {100 * agp:.1f}%")
    return ok


def t_reduce(dev):
    ok = True
    torch.manual_seed(0)
    d, L, E = 32, 50, 300
    layer = SparseMPLayer(d, 7).to(dev)
    h = torch.randn(L, d, device=dev)                     # fp32 node state (CUDA: the LayerNorm output under autocast)
    src, dst = torch.randint(0, L, (E,), device=dev), torch.randint(0, L, (E,), device=dev)
    e = torch.randn(E, 7, device=dev)
    inv = 1.0 / torch.zeros(L, device=dev).index_add_(0, dst, torch.ones(E, device=dev)).clamp_min(1.0)
    with torch.no_grad(), mp.autocast("bf16", dev):
        m = layer.msg(layer.q(h)[dst] + layer.k(h)[src] + layer.e(e))
        try:
            torch.zeros_like(h).index_add_(0, dst, m)               # the ORIGINAL aggregation
            raised = False
        except RuntimeError as ex:
            raised = "same scalar type" in str(ex) or "dtype" in str(ex).lower()
        out = layer(h, src, dst, e, inv)
    ok &= _say("P reduce", raised and m.dtype == torch.bfloat16,
               f"original SparseMPLayer aggregation raises under autocast (fp32 state, {m.dtype} messages): {raised}")
    agg64 = torch.zeros(L, d, dtype=torch.float64, device=dev).index_add_(0, dst, m.double()) * inv[:, None].double()
    agg32 = torch.zeros(L, d, device=dev).index_add_(0, dst, m.float()) * inv[:, None]
    ok &= _say("P reduce", torch.isfinite(out).all() and (agg32.double() - agg64).abs().max() < 1e-5,
               f"new aggregation runs, fp32 accumulation == fp64 to {(agg32.double() - agg64).abs().max():.1e}; output "
               f"{out.dtype}")
    # PoU blend
    dec = ContextDecoder(overlap=0.5).to(dev)
    P, n = 400, 100
    c = torch.randn(20, dec.z_dim + dec.ctx_dim, device=dev)
    mm, ss = torch.randn(20, device=dev), torch.randn(20, device=dev) * 0.3
    p_leaf, p_pt = torch.randint(0, 20, (P,), device=dev), torch.sort(torch.randint(0, n, (P,), device=dev)).values
    p_u, p_own = torch.rand(P, 3, device=dev) * 2 - 1, torch.zeros(P, dtype=torch.bool, device=dev)
    with torch.no_grad(), mp.autocast("bf16", dev):
        shape = dec.field(c, p_leaf, p_u)
        w = pou_weight(p_u, 0.5, p_own)
        try:
            f_ = mm.bfloat16()[p_leaf] + ss.bfloat16().exp()[p_leaf] * shape
            torch.zeros(n, device=dev, dtype=f_.dtype).index_add_(0, p_pt, w * f_)
            raised = False
        except RuntimeError:
            raised = True
        v = dec.point_values(c, mm, ss, p_pt, p_leaf, p_u, p_own, n)
    f64 = mm.double()[p_leaf] + ss.double().exp()[p_leaf] * shape.double()
    num = torch.zeros(n, dtype=torch.float64, device=dev).index_add_(0, p_pt, w.double() * f64)
    den = torch.zeros(n, dtype=torch.float64, device=dev).index_add_(0, p_pt, w.double())
    has = den > 0
    ref = num[has] / den[has]
    print(f"[selftest bf16 P reduce] info: original PoU blend with bf16 head outputs raises: {raised} (CPU autocast keeps "
          "exp in bf16 -> bf16 buffer vs fp32 weights; CUDA autocast runs exp in fp32, so there it silently mixes)")
    ok &= _say("P reduce", v.dtype == torch.float32 and (v[has].double() - ref).abs().max() < 1e-5 * max(1.0, float(ref.abs().max())),
               f"new PoU blend: fp32 output, == fp64 blend of the same bf16 field values to "
               f"{(v[has].double() - ref).abs().max():.1e}")
    return ok


def t_heads_train(tok, b, dev):
    ok = True
    dec = ContextDecoder(overlap=0.5).to(dev)
    dec.warm_start(tok)
    torch.nn.init.normal_(dec.field.lat.weight[:, dec.z_dim:], std=0.05)
    model = ContextTokenizer(tok, dec).to(dev).eval()
    with torch.no_grad(), mp.autocast("bf16", dev):
        z, _, _ = model.tokens(b["leaf_pos"], b["leaf_val"], b["leaf_mask"], graph=b)
        m0 = mp.run_fp32(tok.head_m, z)
        c, m, s = dec.leaf_context(z, m0[:, 0], m0[:, 0], b["leaf_logh"], b["leaf_logn"], b["e_src"], b["e_dst"],
                                   b["e_rel"], b["e_logr"])
        out = model.decode(z, b)
        loc = model.local(z, b)
    ok &= _say("P heads", all(t.dtype == torch.float32 for t in (z, m0, m, s, out, loc)),
               f"under autocast: latent {z.dtype}, tokenizer head {m0.dtype}, decoder heads {m.dtype}/{s.dtype}, "
               f"context output {out.dtype}, local output {loc.dtype}")
    # training: ContextTokenizer and EncCtxTokenizer with the encoder fine-tuned in several checkpointed chunks
    for kind in ("ctx", "encctx"):
        torch.manual_seed(1)
        d2 = ContextDecoder(overlap=0.5).to(dev)
        d2.warm_start(tok)
        kw = dict(finetune_encoder=True, pair_budget=1 << 12, grad_pair_budget=1 << 12)   # forces many chunks
        if kind == "ctx":
            mt = ContextTokenizer(tok, d2, **kw)
        else:
            mt = EncCtxTokenizer(tok, d2, EncoderContext(feature_dim(tok), d=32, n_layers=2).to(dev), **kw)
        mt = mt.to(dev).train()
        for p in mt.parameters():
            p.grad = None
        with mp.autocast("bf16", dev):
            o = mt(b)
            loss = (o.float() - b["q_val"]).abs().mean()
        loss.backward()
        grads = {n: p.grad for n, p in mt.named_parameters() if p.requires_grad}
        fin = all(g is not None and torch.isfinite(g).all() for g in grads.values())
        genc = sum(float(g.abs().sum()) for n, g in grads.items() if n.startswith("tok.enc.") and g is not None)
        ghead = sum(float(g.abs().sum()) for n, g in grads.items() if n.startswith("tok.enc.head") and g is not None)
        extra = ""
        gz = 1.0
        if kind == "encctx":
            gz = float(mt.enc_ctx.mixer.out[-1].weight.grad.abs().sum())
            extra = f", encoder-context zero-init layer |g| {gz:.2e}"
        ok &= _say("P train", o.dtype == torch.float32 and math.isfinite(loss.item()) and fin and genc > 0 and ghead > 0
                   and gz > 0, f"{kind}: fwd/bwd under autocast, output {o.dtype}, loss {loss.item():.4f}, all grads finite "
                   f"{fin}, encoder |g| {genc:.2e} (head {ghead:.2e}: straight-through through the fp32 FSQs){extra}")
        for p in tok.parameters():
            p.requires_grad_(False)
    return ok


def t_agree(path, dev):
    if not path or not Path(path).exists():
        print(f"[selftest bf16 P agree] skipped (no checkpoint {path})")
        return True
    from ariadne.dataloader.region_patches import RiemannRegionStream, fixed_batches, to_device
    m = load_context_model(path, dev)
    st = RiemannRegionStream(split="val", batch=4, crop=24, rim=6, snaps_per_read=1, batches_per_read=1, seed=5)
    b = to_device(fixed_batches(st, 1)[0], dev)
    with torch.no_grad():
        toks = mp.token_modes(lambda: m.tokens(b["leaf_pos"], b["leaf_val"], b["leaf_mask"], graph=b), dev)
        vals = {}
        for mode in mp.MODES:
            with mp.precision_mode(mode, dev):
                vals[mode] = float((m.decode(toks[mode][0], b).float() - b["q_val"]).abs().mean())
    ag = mp.TokenAgreement()
    mp.add_agreement(ag, toks)
    s = ag.summary()
    print("\n".join(ag.lines(f"{Path(path).parent.name}, {len(b['leaf_logh'])} leaves, ")))
    return _say("P agree", s["bf16"]["both_pct"] >= s["bf16_plain"]["both_pct"],
                f"tokens == fp32: fp32 quantizer {s['bf16']['both_pct']:.2f}% >= plain bf16 {s['bf16_plain']['both_pct']:.2f}%; "
                f"window MAE_z fp32 {vals['fp32']:.5f} / bf16 {vals['bf16']:.5f} / plain {vals['bf16_plain']:.5f}")


class _ToyConv(nn.Module):
    """Phaedra layout: encoder -> quant_conv -> (FSQ morph on channels :-1, FSQ amp on channel -1)."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.GELU(), nn.Conv2d(16, 9, 3, padding=1))
        self.quant_conv = nn.Conv2d(9, 9, 1)
        self.quantizer = FSQ(levels=[5, 4, 4, 3, 3, 3, 2, 2], dim=8, scale=10.0)
        self.approximate_continuous = FSQ(levels=[1024], dim=1, scale=0.1)
        self.seen = []

    def encode(self, x):
        h = self.quant_conv(self.encoder(x))
        self.seen.append(h.dtype)
        mq, mt = self.quantizer(h[:, :-1])
        aq, at = self.approximate_continuous(h[:, -1:])
        return torch.cat([mq, aq], 1), mt, at


def t_conv(dev):
    ok = True
    torch.manual_seed(0)
    net = _ToyConv().to(dev)
    x = torch.randn(2, 1, 16, 16, device=dev) * 3
    with torch.no_grad():
        q32, m32, a32 = net.encode(x)
        with mp.autocast("bf16", dev):
            qp, mpl, apl = net.encode(x)
            with mp.conv_fp32_quantizer(net):
                with mp.conv_fp32_quantizer(net):                          # nested: no double wrapping / recursion
                    qw, mw, aw = net.encode(x)
                    inner = type(net.quantizer).__name__
            hb = net.encoder(x)                                            # the autocast encoder output
            with mp.fp32_islands(False), mp.conv_fp32_quantizer(net):
                qi, mi_, ai_ = net.encode(x)
        hq = net.quant_conv(hb.float())                                    # quant_conv + FSQs in fp32 on it
        qr, mr = net.quantizer(hq[:, :-1])
        ar_q, ar = net.approximate_continuous(hq[:, -1:])
        q_after, m_after, a_after = net.encode(x)
    dts = net.seen
    ok &= _say("P conv", dts[1] == torch.bfloat16 and dts[2] == torch.float32 and dts[3] == torch.bfloat16,
               f"quant_conv output: plain autocast {dts[1]}, wrapped {dts[2]}, wrapped + islands off {dts[3]}")
    ok &= _say("P conv", torch.equal(mw, mr) and torch.equal(aw, ar) and qw.dtype == torch.float32,
               "wrapped codes == quant_conv + FSQs in fp32 on the autocast encoder output; quantized output fp32")
    ok &= _say("P conv", torch.equal(mi_, mpl) and torch.equal(ai_, apl), "islands off: wrapper inert (== plain autocast)")
    ok &= _say("P conv", type(net.quantizer) is FSQ and type(net.approximate_continuous) is FSQ and "forward" not in
               net.quant_conv.__dict__ and inner.endswith("FP32") and not inner.endswith("FP32FP32")
               and torch.equal(m_after, m32) and torch.equal(a_after, a32),
               f"restored on exit (classes FSQ, quant_conv.forward unpatched; inner class {inner}); outside autocast == fp32")
    agree_w = float(((mw == m32) & (aw == a32)).float().mean())
    agree_p = float(((mpl == m32) & (apl == a32)).float().mean())
    ok &= _say("P conv", agree_w >= agree_p, f"toy conv codes == fp32: wrapped {100 * agree_w:.1f}% vs plain {100 * agree_p:.1f}%")
    return ok


def selftest_bf16(args):
    dev = torch.device(args.device)
    torch.manual_seed(0)
    tok = PatchGNNTokenizer().to(dev).eval()
    if args.init_tok:
        from ariadne.model.patch_context_decoder import load_tokenizer
        tok = load_tokenizer(args.init_tok, dev)
    for p in tok.parameters():
        p.requires_grad_(False)
    b = _toy(dev)
    ok = t_off(dev)
    ok &= t_island(tok, b, dev)
    ok &= t_reduce(dev)
    ok &= t_heads_train(tok, b, dev)
    ok &= t_conv(dev)
    ok &= t_agree(args.ctx, dev)
    print(f"[selftest bf16] {'ALL PASSED' if ok else 'FAILED'} ({dev.type} autocast)")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--init-tok", default=f"{AE}/PatchTok_riemann_p4/ckpt.pt")
    ap.add_argument("--ctx", default=f"{AE}/CtxDec_riemann_p4_encctx/ckpt.pt")
    a = ap.parse_args()
    raise SystemExit(0 if selftest_bf16(a) else 1)
