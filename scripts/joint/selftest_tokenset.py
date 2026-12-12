#!/usr/bin/env python
"""Selftests of the learned-token-set baseline (BASELINE_DESIGN.md section 5.3, S0). CPU or GPU.

  T1 leaf_ctr: reconstructed point positions reproduce Ariadne's PoU offsets p_u = (x_q - c_j) / h_j on real validation
     windows of every data type (so the absolute geometry the baseline sees is Ariadne's)
  T2 Ariadne's validation windows are reproduced: TokenSetSource draws the same windows (same leaves / points / values)
     as mixture.DatasetSource for the same seed
  T3 the quantizer path is Ariadne's: with Ariadne's codebook copied in, quantize(model.tok, z) == quantize(Ariadne.tok, z)
  T4 forward + backward on a real micro-batch per type, both decoders; finite loss; commitment collected
  T5 protocol W on whole items (one dataset per point type + a 64^3 grid): every query decoded exactly once, every leaf
     token kept exactly once, token count = Ariadne's leaf count
  T6 (GPU) packed varlen attention == per-context SDPA
  T7 continuous mode (--quant cont): forward + backward per type with no commitment loss; the continuous latent is the
     quantized one before the snap (unit-norm morphology, amplitude within half a level)

  python scripts/joint/selftest_tokenset.py --joint-root $JOINT_LOCAL [--ariadne-ckpt ...] [--device cuda]
      [--datasets a,b,...] [--w-datasets a,b,...]   (defaults: the private-mixture datasets below)
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch

from ariadne.joint.mixture import StreamConfig, build_sources, prepare, val_windows
from ariadne.joint.registry import load_registry
from ariadne.joint import tokenset as TS
from ariadne.joint.windows import collate_windows, whole_item_window, PointItem, grid3d_builder
from ariadne.model.patch_encoder_context import quantize

DATASETS = ["riemann2d", "shear3d", "tg3d", "cone2d", "superwing", "team7_cc"]
FAIL = []


def check(name, ok, msg=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {msg}", flush=True)
    if not ok:
        FAIL.append(name)


def positions(b):
    c = b["leaf_ctr"].double()
    h = b["leaf_logh"].double().exp()
    ql, qs = b["q_leaf"], b["q_slot"]
    return c[ql] + h[ql, None] * b["leaf_pos"][ql, qs].double(), c, h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--joint-root", default=os.environ.get("JOINT_LOCAL"))
    ap.add_argument("--ariadne-ckpt", default="/path/to/work/ariadne/AE/Ariadne_v2q_F_vq8192/ckpt_final.pt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--skip-w", action="store_true")
    ap.add_argument("--tests", default="T1,T2,T3,T4,T5,T6")
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--w-datasets", default="cone2d,superwing,team7_cc,shear3d", help="T5: one per point type + a 3D grid")
    a = ap.parse_args()
    DS = a.datasets.split(",")
    dev = torch.device(a.device)
    torch.manual_seed(0)
    reg = load_registry()
    cfg = StreamConfig()
    t0 = time.time()
    src_ts = TS.build_sources_ts(DS, reg, a.joint_root, "val", cfg, strict=None, log=None)
    src_ar = build_sources(DS, reg, a.joint_root, "val", cfg, strict=None, log=None)
    print(f"sources in {time.time() - t0:.0f} s", flush=True)
    by = lambda S: {s.name: s for v in S.values() for s in v}                 # noqa: E731
    S1, S0 = by(src_ts), by(src_ar)

    # T1 + T2
    batches = {}
    for n in DS:
        w1 = val_windows(S1[n], 2, seed=12345, n_max=32)
        w0 = val_windows(S0[n], 2, seed=12345, n_max=32)
        same = all(np.array_equal(x["leaf_val"], y["leaf_val"]) and np.array_equal(x["leaf_pos"], y["leaf_pos"])
                   and np.array_equal(x["q_leaf"], y["q_leaf"]) for x, y in zip(w1, w0))
        check(f"T2 same windows {n}", same and all("leaf_ctr" in x for x in w1))
        b = prepare(collate_windows(w1), dev)
        xq, c, h = positions(b)
        u = (xq[b["p_pt"]] - c[b["p_leaf"]]) / h[b["p_leaf"], None]
        err = float((u - b["p_u"].double()).abs().max())
        check(f"T1 leaf_ctr {n}", err < 2e-3, f"max |u - p_u| {err:.2e} over {int(b['p_pt'].shape[0]):,} PoU pairs")
        batches[n] = b

    tests = set(a.tests.split(","))
    # T3
    if "T3" in tests and os.path.exists(a.ariadne_ckpt):
        from ariadne.joint.model import build_from_checkpoint
        ck = torch.load(a.ariadne_ckpt, map_location="cpu", weights_only=False)
        ar = build_from_checkpoint(ck, "cpu")
        m = TS.TokenSetTokenizer(d=32, heads=4, enc_depth=1, dec_depth=1)
        m.tok.morph_q.load_state_dict(ar.tok.morph_q.state_dict())
        m.eval()
        z = torch.randn(5000, 9) * 0.5
        z1, mi1, ai1 = quantize(m.tok, z)
        z0, mi0, ai0 = quantize(ar.tok, z)
        check("T3 quantizer identical to Ariadne's", torch.equal(z1, z0) and torch.equal(mi1, mi0) and torch.equal(ai1, ai0),
              f"(codes {m.tok.morph_q.num_codes}, amp {m.tok.amp_L}; bits {m.config()['bits_per_token']:.4f})")
        del ck, ar
    else:
        print(f"[SKIP] T3: {a.ariadne_ckpt} not readable here")

    # T4
    for dec in (("local", "global") if "T4" in tests else ()):
        m = TS.TokenSetTokenizer(d=64, heads=4, enc_depth=1, dec_depth=1, decoder=dec).to(dev)
        m.train()
        for n, b in batches.items():
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                r = m.forward_windows(b, train=True)
                loss = (r["out"] - b["q_val"]).abs().mean() + 0.1 * ((r["m0"] - r["mean"]).abs().mean())
            c = m.tok.morph_q.pop_commit()
            loss = loss + c
            loss.backward()
            g = sum(float(p.grad.abs().sum()) for p in m.parameters() if p.grad is not None)
            check(f"T4 {dec} {n}", bool(torch.isfinite(loss)) and g > 0 and r["out"].shape == b["q_val"].shape,
                  f"loss {float(loss):.4f}, |grad| {g:.3g}, tokens {int(b['leaf_mask'].shape[0])}")
            m.zero_grad(set_to_none=True)

    # T5 protocol W on whole items
    if not a.skip_w and "T5" in tests:
        m = TS.TokenSetTokenizer(d=32, heads=4, enc_depth=1, dec_depth=1).to(dev).eval()
        types_of = {n: reg[n]["type"] for n in reg.names("all")}
        m.eval_protocol, m.eval_types = "W", types_of
        for n in a.w_datasets.split(","):
            s = S1[n]
            if s.kind == "points":
                it = PointItem(s.ds, "val", 0, s.codec, s.pou)
                w = whole_item_window(it, 0, 32, meta=dict(ds=n, field=s.fields[0]))
                w = TS.attach_point_ctr(w, it.extent)
                L_ref = int(len(s.ds.cache("val", 0, 32, 0).count))
            else:
                bld = grid3d_builder(s.ds.grid_shape, 2, crop=s.ds.grid_shape[0], rim=0, enc_hops=0)
                y, meta = s.grid_field(("dyn", 0, 0))
                w = bld.window(y, dict(meta, ds=n))
                w["leaf_ctr"] = TS.grid_builder_centres(bld)
                L_ref = bld.n_leaves
            b = prepare(collate_windows([w]), dev)
            lt = m.leaf_table(b, train=False)
            cw = TS.protocol_w_contexts(b, lt, m.kw["w_points"], types_of)
            ctx, core = cw["contexts"], cw["core"]
            Q, L = int(b["q_win"].shape[0]), int(b["leaf_win"].shape[0])
            q_once = torch.equal(torch.sort(ctx.q).values, torch.arange(Q, device=dev))
            l_once = torch.equal(torch.sort(ctx.leaf[core]).values, torch.arange(L, device=dev))
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                out, tk = m.reconstruct(b)
            check(f"T5 protocol W {n}", q_once and l_once and L == L_ref and out.shape[0] == Q and bool(torch.isfinite(out).all()),
                  f"{ctx.n} contexts, {int(ctx.leaf.shape[0]):,} packed tokens for {L:,} leaves (Ariadne {L_ref:,}), "
                  f"{Q:,} queries, max context {ctx.max_t:,} tokens")

    # T6
    if "T6" in tests and dev.type == "cuda" and TS.varlen_attn is not None:
        TS.USE_VARLEN = True
        T, H, D = 3000, 8, 32
        cu = torch.tensor([0, 700, 2100, 3000], dtype=torch.int32, device=dev)
        q, k, v = (torch.randn(T, H, D, device=dev, dtype=torch.bfloat16) for _ in range(3))
        o1 = TS.attn_packed(q, k, v, cu, cu, 1400, 1400)
        TS_v, TS.varlen_attn = TS.varlen_attn, None
        o0 = TS.attn_packed(q, k, v, cu, cu, 1400, 1400)
        TS.varlen_attn = TS_v
        TS.USE_VARLEN = False
        err = float((o1.float() - o0.float()).abs().max())
        check("T6 varlen == per-context SDPA", err < 2e-2, f"max diff {err:.2e} (bf16)")
    # T7 continuous latents
    if "T7" in tests:
        m = TS.TokenSetTokenizer(d=64, heads=4, enc_depth=1, dec_depth=1, quant="cont").to(dev)
        m.train()
        for n, b in batches.items():
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                r = m.forward_windows(b, train=True)
                loss = (r["out"] - b["q_val"]).abs().mean() + 0.1 * ((r["m0"] - r["mean"]).abs().mean())
            c = m.tok.morph_q.pop_commit()
            loss.backward()
            g = sum(float(p.grad.abs().sum()) for p in m.parameters() if p.grad is not None)
            check(f"T7 cont {n}", bool(torch.isfinite(loss)) and g > 0 and c is None and r["out"].shape == b["q_val"].shape,
                  f"loss {float(loss):.4f}, |grad| {g:.3g}, commitment {c}")
            m.zero_grad(set_to_none=True)
        m.eval()
        tok = m.tok
        z = torch.randn(5000, 9, device=dev) * 0.5
        zc = m.continuous_latent(z)
        zq, _, _ = quantize(tok, z)
        nrm = (zc[:, : tok.nm] * tok.morph_q.scale / tok.fsq_scale).norm(dim=-1).float()
        step = float(tok.amp_scale / tok.amp_q.scale / (tok.amp_q._levels // 2))   # one amplitude level in latent units
        da = float((zc[:, tok.nm:] - zq[:, tok.nm:]).abs().max())
        check("T7 continuous latent = pre-snap quantized latent", float((nrm - 1).abs().max()) < 1e-4 and da <= 0.5 * step + 1e-6,
              f"max |norm - 1| {float((nrm - 1).abs().max()):.1e}, max amplitude gap {da:.2e} (half level {0.5 * step:.2e})")
    print(f"selftest: {len(FAIL)} failed {FAIL}" if FAIL else "selftest: all passed", flush=True)
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
