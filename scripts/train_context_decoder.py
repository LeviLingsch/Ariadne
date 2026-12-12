#!/usr/bin/env python
"""Train the CONTEXT DECODER (ariadne/model/patch_context_decoder.py) on top of a trained
PatchGNNTokenizer: the encoder and both quantizers are frozen (tokens bit-identical, same
23.08 bits per leaf), and a token mixer + partition-of-unity point decoder learn to decode
each point from its own and its neighbours' quantized tokens.

Batches are neighbourhoods of leaves (ariadne/dataloader/region_patches.py); the loss is
L1 in the field's z-scored space on the points of inner leaves. The field net and heads are
warm-started from the local decoder (zero columns for the mixer context), so step 0 is the
local decoder up to the PoU blending near leaf edges.

  python scripts/train_context_decoder.py --source riemann \
      --init-tok $AE/PatchTok_riemann_p4/ckpt.pt --steps 40000 --batch-windows 16 --out $AE/CtxDec_riemann_p4
  python scripts/train_context_decoder.py --selftest [--init-tok CKPT]     # CPU invariants

Cone leaves use the tokenizer's own training setting (its config's pc_nmax / pc_basediv, else
RECOMMENDED["cone"] = n_max 16 / base_div 80); --n-max must agree with it. The resolved values
are saved in the checkpoint and scripts/eval_context_decoder.py reads them from there.

--finetune-encoder also trains the tokenizer's encoder (STE through FSQ): the bit budget is
unchanged but the tokens are then no longer those of the original tokenizer.

--enc-ctx-layers K (Track B3, ariadne/model/context_trackb.py): encoder-side context, K hops of kNN message passing
between patches before the per-patch quantizers. RiemannCurved: --crop 24 --rim 6. 3D grids (--source shear | tg):
Grid3DRegionStream(enc_hops = --window-enc-hops, default K) drops the rim-set leaves whose needed tokens would be
truncated (dependency-box filter; the window check is printed and saved as config["window_check"]); a control without
encoder context passes --window-enc-hops K to train on the same windows. Self-tests: scripts/selftest_encctx_3d.py.
--enc-ctx-no-edges (with --enc-ctx-layers K): the capacity control, the same module with messages off (per-patch MLP).

Leaves reach the dense per-leaf encoder through ContextTokenizer.tokens / encode_leaves: sorted by
point count, trimmed to each chunk's largest leaf, chunked under --enc-pairs (no grad: validation,
the logged local reference) or --enc-grad-pairs (fine-tuning, each chunk checkpointed) point pairs,
so n_max 128 / 256 leaves fit. The codes equal those of the plain padded encode in exact arithmetic;
in fp32 on GPU a few leaves per 1e4 (mostly constant leaves at the std floor) can get a neighbouring
code (see encode_leaves). n_max <= 16 (Riemann, Cone n16) keeps the original padded 16384-leaf chunks.

--precision bf16 (the default for new runs; decided 29 Sep 2026): forward passes (training step, logged local reference,
validation) run under torch.autocast(bfloat16) with the FP32 QUANTIZER of ariadne/model/mixed_precision.py (encoder
head + both FSQs, the stat heads and the PoU blend in fp32; index_add_ accumulates in fp32); backward / optimizer as
usual (no loss scaling needed for bf16). --precision fp32 is the original setting (no autocast; TF32 matmuls on, as
before). The choice is saved in the checkpoint config (config["precision"]).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from ariadne.dataloader.pointcloud_patches import canonical
from ariadne.dataloader.region_patches import (ConeRegionStream, RegionSampler, RiemannRegionStream,
                                                 collate, fixed_batches, grid_leaves, knn_edges, leaves_geometry,
                                                 patch_positions, pou_pairs, to_device, tokenizer_leaf_setting,
                                                 with_values)
from ariadne.model.patch_context_decoder import (ENC_GRAD_PAIR_BUDGET, ENC_PAIR_BUDGET, ContextDecoder,
                                                 ContextTokenizer, encode_leaves, load_tokenizer)
from ariadne.model.patch_gnn_ae import PatchGNNTokenizer
from ariadne.model.context_trackb import build_training_model
from ariadne.model.mixed_precision import PRECISIONS, policy as mp_policy
from ariadne.model.mixed_precision import autocast as mp_autocast
# Track A: 3D sources (shear, tg: 3D grids; nasa_crm: 3D surface clouds) -- ariadne/dataloader/region_streams_3d.py
from ariadne.dataloader.region_streams_3d import SOURCES_3D, add_args_3d, make_stream_3d, resolve_source_3d


def make_stream(args, split, seed, batch, **kw):
    if args.source in SOURCES_3D:
        return make_stream_3d(args, split, seed, batch, **kw)
    if args.source == "riemann":
        return RiemannRegionStream(split=split, batch=batch, crop=args.crop, rim=args.rim, overlap=args.overlap,
                                   knn=args.knn, seed=seed, **kw)
    return ConeRegionStream(split=split, batch=batch, window=args.cone_window, inner_frac=args.cone_inner,
                            n_max=args.n_max, base_div=args.base_div, overlap=args.overlap, knn=args.knn,
                            seed=seed, **kw)


@torch.no_grad()
def evaluate(model, batches, dev, precision: str = "fp32"):
    """Mean |err| in z units on the scored points: context vs local decoder, same tokens."""
    was = model.training
    model.eval()
    ec = el = n = 0.0
    for b in batches:
        b = to_device(b, dev)
        with mp_autocast(precision, dev):
            z, _, _ = model.tokens(b["leaf_pos"], b["leaf_val"], b["leaf_mask"], graph=b)
            ctx, loc = model.decode(z, b).float(), model.local(z, b).float()
        ec += (ctx - b["q_val"]).abs().sum().item(); el += (loc - b["q_val"]).abs().sum().item()
        n += b["q_val"].numel()
    model.train(was)
    return ec / n, el / n


# ──────────────────────────────────────────────────────────────────────────────
# Self-test (CPU): invariants (a) inputs, (b) per-leaf reduction, (c) continuity
# ──────────────────────────────────────────────────────────────────────────────
def _toy_grid_window(nL=8, p=4, overlap=0.5, knn=12, seed=0):
    """A smooth random field on an (nL p)^2 pixel grid, whole window scored."""
    rng = np.random.default_rng(seed)
    n = nL * p
    x = (np.arange(n) + 0.5) / n
    X, Y = np.meshgrid(x, x, indexing="ij")
    vol = sum(rng.normal() * np.sin(2 * np.pi * (rng.integers(1, 4) * X + rng.integers(1, 4) * Y) + rng.random() * 6)
              for _ in range(4)).astype(np.float32)
    gl = grid_leaves(nL, nL, p, 1.0 / n)
    pos = np.broadcast_to(patch_positions(p), (nL * nL, p * p, 3))
    geo = leaves_geometry(pos, np.ones((nL * nL, p * p), bool), gl.carve, gl.centers, gl.halves, gl.levels,
                          gl.counts, gl.points, overlap, knn)
    return gl, collate([with_values(geo, gl.carve, vol.ravel())]), vol


def _nbsets(src, dst, ids):
    out = {}
    for s_, d_ in zip(src, dst):
        out.setdefault(int(ids[d_]), set()).add(int(ids[s_]))
    return out


def _pou_sets(p_pt, p_leaf, n_q, ids):
    ptr = np.searchsorted(p_pt, np.arange(n_q + 1))
    lj = ids[p_leaf]
    return [frozenset(lj[ptr[k]:ptr[k + 1]].tolist()) for k in range(n_q)]


def _selftest_cone_leaf(args):
    """Cone leaf setting for the self-test batches: the --init-tok tokenizer's own training setting
    (pc_nmax / pc_basediv, e.g. 128 / 10 for PatchTok_cone_n128), else RECOMMENDED (16 / 80)."""
    nm = bd = None
    if args.init_tok:
        _, nm, bd = tokenizer_leaf_setting(torch.load(args.init_tok, map_location="cpu")["config"])
    return {"n_max": nm or 16, "base_div": bd or 80.0}


def selftest_windows(args):
    """Training windows give every scored leaf the SAME kNN neighbour set and every scored
    point the SAME PoU candidates as whole-item evaluation; the kNN graph does not depend on
    the leaf order (ties included)."""
    ok = True
    full = grid_leaves(32, 32, 4, 1 / 128)
    s0, d0, _, _ = knn_edges(full.centers, full.halves, 12)
    perm = np.random.default_rng(1).permutation(1024)
    s1, d1, _, _ = knn_edges(full.centers[perm], full.halves[perm], 12)
    inv = _nbsets(s0, d0, np.arange(1024)) == _nbsets(s1, d1, perm)
    deg = np.bincount(d0, minlength=1024)
    print(f"[selftest w] kNN graph independent of leaf order: {inv} (Riemann degree {deg.min()}..{deg.max()}, ties included)")
    ok &= inv
    # Riemann: all crop placements (the stream's constructor already raises if incomplete)
    st = RiemannRegionStream(split="train", batch=1, crop=16, rim=2, overlap=0.5, knn=12)
    FN = _nbsets(s0, d0, np.arange(1024))
    own = np.empty(len(full.points), np.int64); own[full.carve.ravel()] = np.repeat(np.arange(1024), 16)
    qi, lj, _, _ = pou_pairs(full.points, full.centers, full.halves, full.levels, 0.5, own=own)
    FP = _pou_sets(qi, lj, len(full.points), np.arange(1024))
    bad_nb = bad_p = n_l = n_p = 0
    for oi in range(17):
        for oj in range(17):
            geo = st.geometry((oi == 0, oi + 16 == 32, oj == 0, oj + 16 == 32))
            gid = (oi + st.gl.bi) * 32 + (oj + st.gl.bj)
            WN = _nbsets(geo["e_src"], geo["e_dst"], gid)
            ql = np.unique(geo["q_leaf"])
            bad_nb += sum(WN[int(gid[l])] != FN[int(gid[l])] for l in ql); n_l += len(ql)
            ii, jj = np.divmod(geo["q_gidx"], 64)
            grow = (oi * 4 + ii) * 128 + (oj * 4 + jj)
            WP = _pou_sets(geo["p_pt"], geo["p_leaf"], int(geo["n_q"]), gid)
            bad_p += sum(WP[k] != FP[g] for k, g in enumerate(grow)); n_p += len(grow)
    print(f"[selftest w] Riemann, all 289 crops: kNN-set mismatches {bad_nb}/{n_l} scored leaves, "
          f"PoU-set mismatches {bad_p}/{n_p} scored points")
    ok &= bad_nb == 0 and bad_p == 0
    if args.selftest_cone:
        cl = _selftest_cone_leaf(args)
        cs = ConeRegionStream(split="train", batch=1, window=256, pool_items=1, **cl)
        rng = np.random.default_rng(0)
        e = cs.entry(rng, 5); c = e["cells"]; L = len(c)
        src, dst, _, _ = knn_edges(c.center, c.half, cs.knn)
        FN = _nbsets(src, dst, np.arange(L))
        own = np.empty(len(e["pts"]), np.int64); own[c.idx] = np.repeat(np.arange(L), c.count)
        qi, lj, _, _ = pou_pairs(e["pts"], c.center, c.half, c.depth, cs.overlap, own=own)
        FP = _pou_sets(qi, lj, len(e["pts"]), np.arange(L))
        bad_nb = bad_p = n_l = n_p = 0
        for _ in range(40):
            win, inner = cs.window_leaves(rng, e)
            pos, mask, idx = canonical(e["pts"], c, cs.n_max, leaves=win)
            geo = leaves_geometry(pos, mask, idx, c.center[win], c.half[win], c.depth[win], c.count[win], e["pts"],
                                  cs.overlap, cs.knn, q_leaves=inner)
            WN = _nbsets(geo["e_src"], geo["e_dst"], win)
            bad_nb += sum(WN[int(l)] != FN[int(l)] for l in win[inner]); n_l += len(inner)
            WP = _pou_sets(geo["p_pt"], geo["p_leaf"], int(geo["n_q"]), win)
            bad_p += sum(WP[k] != FP[g] for k, g in enumerate(geo["q_gidx"])); n_p += int(geo["n_q"])
        print(f"[selftest w] Cone (n_max {cs.n_max}, base_div {cs.base_div:g}) train item 5, 40 windows: kNN-set mismatches {bad_nb}/{n_l} scored leaves, "
              f"PoU-set mismatches {bad_p}/{n_p} scored points")
        ok &= bad_nb == 0 and bad_p == 0
    return ok


def _ragged_toy_batch(seed=0):
    """The toy grid window with every leaf truncated to a random count in 1..16 (valid slots first)."""
    _, b, _ = _toy_grid_window()
    g = torch.Generator().manual_seed(seed)
    L, n = b["leaf_mask"].shape
    cnt = torch.randint(1, n + 1, (L,), generator=g)
    m = torch.arange(n)[None] < cnt[:, None]
    return dict(leaf_pos=b["leaf_pos"] * m[..., None], leaf_val=b["leaf_val"] * m, leaf_mask=m)


def _scatter_slots(pos, val, mask, seed=0):
    """Same leaves, valid points moved to random slots (their order kept), padding in between."""
    L, n = mask.shape
    r = torch.rand(L, n, generator=torch.Generator().manual_seed(seed))
    m2 = r.argsort(1).argsort(1) < mask.sum(1, keepdim=True)
    (rs, ss), (rt, st) = mask.nonzero(as_tuple=True), m2.nonzero(as_tuple=True)
    p2, v2 = torch.zeros_like(pos), torch.zeros_like(val)
    p2[rt, st], v2[rt, st] = pos[rs, ss], val[rs, ss]
    return p2, v2, m2


def _padded_encode(tok, pos, val, mask, max_pairs=1 << 21):
    """The plain padded tok.encode (every leaf at the full width n, no trimming / sorting), in
    contiguous leaf chunks of <= max_pairs point pairs so n_max 128 / 256 batches fit in CPU memory
    (a single call for n_max <= 16)."""
    L, n = mask.shape
    step = max(1, max_pairs // (n * n))
    outs = [tok.encode(pos[i:i + step], val[i:i + step], mask[i:i + step]) for i in range(0, L, step)]
    return {k: torch.cat([o[k] for o in outs]) for k in ("latent", "morph_idx", "amp_idx")}


def selftest_encoder(tok, batches, grad_pairs=1 << 19):
    """encode_leaves / ContextTokenizer.tokens (count-sorted, trimmed, chunked under a pair budget)
    == the plain padded tok.encode (and ContextTokenizer.tokens at default settings, which for
    n_max <= 16 is the original chunk loop): identical morph / amp indices and latents, in any leaf order
    and for a non-contiguous (valid points not first) layout; with --finetune-encoder the
    checkpointed chunks give the same encoder gradients (FSQ straight-through) as one padded call.
    The Cone batch uses the tokenizer's leaf setting (n_max 128 / 256 for the PatchTok_cone_n* sweep), so
    the default-budget path there is the multi-chunk, trimmed one. The gradient check runs the padded
    reference with autograd (~3.5 kB per pair), so above grad_pairs point pairs it uses a leaf subset
    spread over the point counts (always including the largest leaf). CPU: exact index equality holds on
    these batches; on GPU (fp32) a few leaves per 1e4 may differ, see encode_leaves."""
    ok = True
    for name, b in batches:
        pos, val, mask = b["leaf_pos"], b["leaf_val"], b["leaf_mask"]
        L, n = mask.shape
        cnt = mask.sum(1)
        budget = max(n * n, int((cnt.double() ** 2).sum().item() / 7))      # forces several chunks
        perm = torch.randperm(L, generator=torch.Generator().manual_seed(1))
        with torch.no_grad():
            ref = _padded_encode(tok, pos, val, mask)
            cases = [("default budget", (pos, val, mask), None, {}),
                     (f"budget {budget}", (pos, val, mask), None, {"pair_budget": budget}),
                     (f"budget {budget}, band cuts from the 1st leaf (min_pairs 0)", (pos, val, mask), None,
                      {"pair_budget": budget, "min_pairs": 0}),
                     ("shuffled leaves", (pos[perm], val[perm], mask[perm]), perm, {"pair_budget": budget}),
                     ("scattered slots", _scatter_slots(pos, val, mask), None, {"pair_budget": budget})]
            zt, mt_, at_ = ContextTokenizer(tok, ContextDecoder()).eval().tokens(pos, val, mask)
            same = torch.equal(mt_, ref["morph_idx"]) and torch.equal(at_, ref["amp_idx"]) and torch.equal(zt, ref["latent"])
            print(f"[selftest e] {name}: L={L} n={n}, ContextTokenizer.tokens (default budgets): bit-identical {same}")
            ok &= same
            for case, (p_, v_, m_), pr, kw in cases:
                z, mi, ai = encode_leaves(tok, p_, v_, m_, **kw)
                rz, rm, ra = ((ref["latent"], ref["morph_idx"], ref["amp_idx"]) if pr is None else
                              (ref["latent"][pr], ref["morph_idx"][pr], ref["amp_idx"][pr]))
                same = torch.equal(mi, rm) and torch.equal(ai, ra)
                dz = (z - rz).abs().max().item()
                print(f"[selftest e] {name}: L={L} n={n}, {case}: indices identical {same}, max|dlatent| {dz:.1e}")
                ok &= same and dz < 1e-5
        # gradients through the chunked, checkpointed path (ContextTokenizer fine-tuning) vs one padded call
        sub = torch.arange(L)
        if L * n * n > grad_pairs:                  # n_max 128 / 256: a leaf subset spread over the counts
            k = max(4, grad_pairs // (n * n))
            srt = torch.sort(cnt, stable=True).indices
            sub = torch.unique(srt[torch.linspace(0, L - 1, k).round().long()])     # sorted = original order
        gp, gv, gm_ = pos[sub], val[sub], mask[sub]
        Lg = len(sub)
        gbudget = max(n * n, int((gm_.sum(1).double() ** 2).sum().item() / 7))
        dec = ContextDecoder()
        # small budgets also disable the verbatim 16384-leaf path of n_max <= 16, so the chunks are exercised
        mt = ContextTokenizer(tok, dec, finetune_encoder=True, pair_budget=gbudget, grad_pair_budget=gbudget).train()
        w = torch.randn(Lg, tok.nm + 1, generator=torch.Generator().manual_seed(2))
        params = list(tok.enc.parameters())
        g_ref = torch.autograd.grad((tok.encode(gp, gv, gm_)["latent"] * w).sum(), params)
        g_new = torch.autograd.grad((mt.tokens(gp, gv, gm_)[0] * w).sum(), params)
        gmax = max(g.abs().max().item() for g in g_ref)
        dg = max((a - c).abs().max().item() for a, c in zip(g_ref, g_new))
        close = all(torch.allclose(a, c, rtol=1e-4, atol=1e-6 * gmax) for a, c in zip(g_ref, g_new))
        print(f"[selftest e] {name}: encoder grads on {Lg}/{L} leaves (counts {int(gm_.sum(1).min())}.."
              f"{int(gm_.sum(1).max())}, budget {gbudget}), checkpointed chunks vs padded: max|dg| {dg:.1e} "
              f"(max|g| {gmax:.1e}) allclose {close}")
        ok &= close and gmax > 0
        for p in tok.parameters():
            p.requires_grad_(False)
    return ok


def selftest(args):
    torch.manual_seed(0)
    dev = torch.device("cpu")
    tok = load_tokenizer(args.init_tok, dev) if args.init_tok else PatchGNNTokenizer().eval()
    print(f"[selftest] tokenizer: {'trained ' + args.init_tok if args.init_tok else 'random init'}")
    ok = True

    # (b) mixer off + overlap 0 -> exactly the local decoder (warm start), and per-leaf in general
    gl, b, vol = _toy_grid_window(overlap=0.0)
    dec = ContextDecoder(overlap=0.0)
    dec.warm_start(tok)
    model = ContextTokenizer(tok, dec).eval()
    with torch.no_grad():
        z, mi, ai = model.tokens(b["leaf_pos"], b["leaf_val"], b["leaf_mask"])
        loc = model.local(z, b)
        rec_tok = tok(b["leaf_pos"], b["leaf_val"], b["leaf_mask"])[0][b["q_leaf"], b["q_slot"]]
        d_tok = (loc - rec_tok).abs().max().item()
        d0 = (model.decode(z, b, use_mixer=False) - loc).abs().max().item()
        d1 = (model.decode(z, b, use_mixer=True) - loc).abs().max().item()     # zero columns: mixer is inert
    n_pairs_own = int(b["p_own"].sum()); n_pairs = len(b["p_own"])
    print(f"[selftest b] overlap 0: {n_pairs} pairs for {b['n_q'].item()} points ({n_pairs_own} own)")
    print(f"[selftest b] local path == tokenizer forward: max|diff| {d_tok:.2e}")
    print(f"[selftest b] warm start, mixer off, overlap 0 == local decoder: max|diff| {d0:.2e}")
    print(f"[selftest b] warm start, mixer ON (zero cols), overlap 0 == local: max|diff| {d1:.2e}")
    ok &= d_tok < 1e-5 and d0 < 1e-5 and d1 < 1e-5 and n_pairs == n_pairs_own
    # per-leaf property with RANDOM (non-warm) weights: perturbing other leaves' tokens
    # must not move a point when the mixer is off and overlap = 0
    dec_r = ContextDecoder(overlap=0.0)                                  # default (random) init
    torch.nn.init.normal_(dec_r.field.film.weight, std=0.05)             # FiLM starts at identity otherwise
    mr = ContextTokenizer(tok, dec_r).eval()
    with torch.no_grad():
        base = mr.decode(z, b, use_mixer=False)
        z2 = z.clone(); z2[1:] = z2[1:].roll(1, 0)                       # change every leaf but leaf 0
        pert = mr.decode(z2, b, use_mixer=False)
        sel0 = b["q_leaf"] == 0
        dl = (pert[sel0] - base[sel0]).abs().max().item()
        dm = (mr.decode(z2, b, use_mixer=True)[sel0] - mr.decode(z, b, use_mixer=True)[sel0]).abs().max().item()
    print(f"[selftest b] random weights, mixer off, ov 0: leaf-0 points move by {dl:.2e} when other tokens change "
          f"(mixer on: {dm:.2e})")
    ok &= dl == 0.0 and dm > 0.0

    # (a) the decoder's inputs: the quantized code only (never the unquantized stats or truth)
    import inspect
    src = inspect.getsource(ContextTokenizer.decode)
    leaks = [k for k in ('"mean"', '"logstd"', "leaf_val", "q_val\"]") if k in src.split('"""')[-1]]
    print(f"[selftest a] ContextTokenizer.decode references to unquantized stats / values: {leaks or 'none'}")
    ok &= not leaks
    with torch.no_grad():
        enc = tok.encode(b["leaf_pos"], b["leaf_val"], b["leaf_mask"])
        lat = enc["latent"].double()
        qm = (lat[:, :8] * torch.tensor([2, 2, 2, 1, 1, 1, 1, 1], dtype=torch.float64))
        on_grid = torch.allclose(qm, qm.round(), atol=1e-4) and torch.allclose(lat[:, 8] * 512, (lat[:, 8] * 512).round(), atol=1e-3)
    print(f"[selftest a] latent is on the FSQ grid (dequantized codes): {on_grid}")
    ok &= bool(on_grid)

    # (c) continuity across a leaf boundary, random weights, overlap 0.5
    gl, b, vol = _toy_grid_window(overlap=0.5)
    dec_c = ContextDecoder(overlap=0.5)
    dec_c.warm_start(tok)
    for lin in (dec_c.field.lat, dec_c.field.film, dec_c.head_m[0], dec_c.head_s[0]):
        torch.nn.init.normal_(lin.weight[:, dec_c.z_dim:], std=0.05)
    mc = ContextTokenizer(tok, dec_c).eval()
    n = 32
    xb = 12.0 / n                          # boundary between leaf rows bi=2 and bi=3
    yq = 13.3 / n
    with torch.no_grad():
        z, _, _ = mc.tokens(b["leaf_pos"], b["leaf_val"], b["leaf_mask"])
        rows = []
        for dlt in (1e-2, 1e-4, 1e-6):
            q = np.array([[xb - dlt, yq], [xb + dlt, yq]])
            own = (np.floor(q[:, 0] * n / 4) * 8 + np.floor(q[:, 1] * n / 4)).astype(np.int64)
            pp, pl, pu, po = pou_pairs(q, gl.centers, gl.halves, gl.levels, 0.5, own=own)
            bq = dict(b, p_pt=torch.from_numpy(pp), p_leaf=torch.from_numpy(pl), p_u=torch.from_numpy(pu),
                      p_own=torch.from_numpy(po), n_q=torch.tensor(2))
            v = mc.decode(z, bq)
            # the local decoder on the same two points: own leaf only
            uo = torch.from_numpy(pu[po]).float()[:, None, :]
            lo = torch.stack([tok.decode({"latent": z[int(l)][None]}, uo[k:k + 1])[0][0, 0]
                              for k, l in enumerate(pl[po])])
            rows.append((dlt, abs(v[1] - v[0]).item(), abs(lo[1] - lo[0]).item()))
    for dlt, jc, jl in rows:
        print(f"[selftest c] |f(x_b+{dlt:.0e}) - f(x_b-{dlt:.0e})|: context {jc:.3e}   local {jl:.3e}")
    # continuous = the jump shrinks linearly with the gap (Lipschitz), the local one does not
    ok &= rows[2][1] < 0.05 * rows[1][1] and rows[2][1] < 0.01 * rows[2][2]

    # forward / backward on tiny real windows
    streams = [("riemann", RiemannRegionStream(split="train", batch=2, crop=8, rim=2, snaps_per_read=1, batches_per_read=1))]
    if args.selftest_cone:
        cl = _selftest_cone_leaf(args)
        streams.append((f"cone n{cl['n_max']}", ConeRegionStream(split="train", batch=2, window=64, pool_items=1, **cl)))
    enc_batches = [("toy ragged", _ragged_toy_batch())]
    for name, st in streams:
        bb = fixed_batches(st, 1)[0]
        enc_batches.append((name, bb))
        dec_t = ContextDecoder(overlap=0.5); dec_t.warm_start(tok)
        mt = ContextTokenizer(tok, dec_t).train()
        opt = torch.optim.AdamW(dec_t.parameters(), lr=1e-3)
        losses = []
        for it in range(3):
            out = mt(bb)
            loss = (out - bb["q_val"]).abs().mean()
            opt.zero_grad(); loss.backward()
            gm = sum(p.grad.abs().sum().item() for p in dec_t.mixer.parameters() if p.grad is not None)
            gf = all(torch.isfinite(p.grad).all() for p in dec_t.parameters() if p.grad is not None)
            opt.step(); losses.append(loss.item())
            print(f"[selftest fwd/bwd {name}] L={len(bb['leaf_logh'])} leaves, E={len(bb['e_src'])}, "
                  f"P={len(bb['p_pt'])} pairs, Q={bb['n_q'].item()} pts | it {it} loss {loss.item():.4f} "
                  f"|grad mixer| {gm:.3e} finite {gf}")
            ok &= bool(gf) and math.isfinite(loss.item())
        ok &= gm > 0
    ok &= selftest_encoder(tok, enc_batches)
    ok &= selftest_windows(args)
    from selftest_trackb import selftest_trackb     # scripts/selftest_trackb.py: B1 sizes / warm start, B3
    ok &= selftest_trackb(args, tok)
    print("[selftest] ALL PASSED" if ok else "[selftest] FAILED")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["riemann", "cone", *SOURCES_3D], default="riemann")
    ap.add_argument("--init-tok", help="trained PatchGNNTokenizer checkpoint (ckpt.pt)")
    ap.add_argument("--out")
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch-windows", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--enc-lr", type=float, default=1e-4, help="encoder lr with --finetune-encoder")
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    # decoder
    ap.add_argument("--overlap", type=float, default=0.5)
    ap.add_argument("--knn", type=int, default=12)
    ap.add_argument("--mix-layers", type=int, default=4)
    ap.add_argument("--mix-d", type=int, default=128)
    ap.add_argument("--ctx-dim", type=int, default=32)
    ap.add_argument("--no-warm-start", action="store_true")
    # Track B isolating runs (ariadne/model/context_trackb.py)
    ap.add_argument("--dec-width", type=int, default=None,
                    help="point-decoder field width (default: the tokenizer's; wider = function-preserving warm start)")
    ap.add_argument("--dec-layers", type=int, default=None, help="point-decoder field depth (default: the tokenizer's)")
    ap.add_argument("--enc-ctx-layers", type=int, default=0,
                    help="B3: hops of kNN message passing between patches BEFORE the quantizers (0 = off)")
    ap.add_argument("--enc-ctx-d", type=int, default=128, help="B3: encoder-context width")
    ap.add_argument("--enc-ctx-lr", type=float, default=None, help="B3: encoder-context lr (default --lr)")
    ap.add_argument("--enc-ctx-no-edges", action="store_true",
                    help="B3 capacity control: the same encoder-context module with NO messages between patches "
                         "(empty edge lists: a per-patch residual MLP before the head; saved as enc_ctx_kw.no_edges)")
    ap.add_argument("--init-ctx", default=None,
                    help="continue from a train_context_decoder.py checkpoint (its tokenizer + decoder); "
                         "--init-tok must name the same tokenizer architecture (provenance)")
    ap.add_argument("--finetune-encoder", action="store_true")
    ap.add_argument("--enc-pairs", type=int, default=ENC_PAIR_BUDGET,
                    help="encoder chunk budget in point pairs (sum over a chunk of max_count^2), no grad")
    ap.add_argument("--enc-grad-pairs", type=int, default=ENC_GRAD_PAIR_BUDGET,
                    help="the same with --finetune-encoder (chunks checkpointed; ~3.5 kB per pair)")
    # windows
    ap.add_argument("--crop", type=int, default=16, help="riemann: crop edge in leaves")
    ap.add_argument("--rim", type=int, default=2, help="riemann: unscored leaves at non-domain crop edges")
    ap.add_argument("--cone-window", type=int, default=256, help="cone: leaves per window")
    ap.add_argument("--cone-inner", type=float, default=0.7, help="cone: scored radius fraction")
    ap.add_argument("--n-max", type=int, default=None,
                    help="cone: leaf size; default = the tokenizer's (pc_nmax, else RECOMMENDED: 16)")
    ap.add_argument("--base-div", type=float, default=None,
                    help="cone: root tiling; default = the tokenizer's (pc_basediv, else RECOMMENDED: 80)")
    ap.add_argument("--cone-pool", type=int, default=2, help="cone: items per worker pool")
    ap.add_argument("--cone-refresh", type=int, default=256, help="cone: batches per worker between item swaps")
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--val-batches", type=int, default=16)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--precision", choices=PRECISIONS, default="bf16",
                    help="bf16 (default): autocast bfloat16 with the fp32 quantizer (ariadne/model/mixed_precision.py); "
                         "fp32: no autocast (the original setting)")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--selftest-cone", action="store_true")
    ap.add_argument("--selftest-ctx", default="/path/to/home/ariadne/AE/CtxDec_riemann_p4_ftenc/ckpt.pt",
                    help="context checkpoint for the B3 step-0 reproduction self-test (skipped if missing)")
    add_args_3d(ap)                                   # Track A: --crop3d --rim3d --vols-per-read ... --selftest-3d
    ap.add_argument("--selftest-encctx3d", action="store_true",
                    help="with --selftest: also run the 3D encoder-context self-tests (scripts/selftest_encctx_3d.py)")
    args = ap.parse_args()

    if args.selftest:
        ok = selftest(args)
        if getattr(args, "selftest_encctx3d", False):  # encoder-side context on 3D grids: scripts/selftest_encctx_3d.py
            import importlib.util as _iu
            _spe = _iu.spec_from_file_location("_ste3d", Path(__file__).with_name("selftest_encctx_3d.py"))
            _ste = _iu.module_from_spec(_spe); _spe.loader.exec_module(_ste)
            ok = _ste.selftest_encctx_3d(args) and ok
        if args.selftest_3d:                          # Track A: scripts/selftest_context_3d.py
            import importlib.util as _iu
            _sp3 = _iu.spec_from_file_location("_st3d", Path(__file__).with_name("selftest_context_3d.py"))
            _st3 = _iu.module_from_spec(_sp3); _sp3.loader.exec_module(_st3)
            ok = _st3.selftest_3d(args) and ok
        raise SystemExit(0 if ok else 1)
    if not (args.init_tok and args.out):
        raise SystemExit("--init-tok and --out are required")

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    dev = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    ck_tok = torch.load(args.init_tok, map_location=dev)
    tok_ds, tok_nmax, tok_bd = tokenizer_leaf_setting(ck_tok["config"])
    if args.source in SOURCES_3D:                     # Track A: checks the tokenizer, records args.grid3d / leaves
        resolve_source_3d(args, ck_tok["config"])
    if args.source == "cone":
        if tok_ds not in (None, "cone"):
            raise SystemExit(f"tokenizer {args.init_tok} was trained on {tok_ds} leaves, not cone")
        if tok_nmax is None:
            raise SystemExit(f"tokenizer {args.init_tok} records no point-cloud leaf setting; pass a cone tokenizer")
        if args.n_max is not None and args.n_max != tok_nmax:
            raise SystemExit(f"--n-max {args.n_max} != the tokenizer's n_max {tok_nmax} (wrong leaves / bit rate)")
        args.n_max = tok_nmax
        if args.base_div is None:
            args.base_div = tok_bd
        elif args.base_div != tok_bd:
            print(f"[ctx-dec] WARNING: --base-div {args.base_div} != the tokenizer's {tok_bd}; leaves differ unless "
                  "every coarse root cell is split anyway", flush=True)
        print(f"[ctx-dec] cone leaves: n_max {args.n_max}, base_div {args.base_div} (tokenizer: n_max {tok_nmax}, "
              f"base_div {tok_bd})", flush=True)
    tok = PatchGNNTokenizer(**ck_tok["config"]["tok_kw"]).to(dev)
    tok.load_state_dict(ck_tok["model"]); tok.eval()
    dec_kw = dict(z_dim=tok.nm + 1, ctx_dim=args.ctx_dim, mix_d=args.mix_d, mix_layers=args.mix_layers,
                  dec_width=args.dec_width or tok.dec.width, dec_layers=args.dec_layers or tok.dec.n_layers,
                  pe_freq=(tok.dec.pe.out_dim - 3) // 6, overlap=args.overlap)
    # Track B hook (ariadne/model/context_trackb.py): without --dec-width/--dec-layers/--enc-ctx-layers/--init-ctx
    # this is exactly ContextDecoder(**dec_kw) + warm_start(tok) + ContextTokenizer, as before
    dec, model, extra_groups, extra_cfg = build_training_model(args, tok, ck_tok["config"]["tok_kw"], dec_kw, dev)
    groups = [{"params": list(dec.parameters()), "lr": args.lr}]
    if args.finetune_encoder:
        groups.append({"params": list(tok.enc.parameters()), "lr": args.enc_lr})
    groups += extra_groups
    opt = torch.optim.AdamW(groups, weight_decay=args.weight_decay)

    def lr_at(s):
        if s < args.warmup:
            return (s + 1) / args.warmup
        return 0.5 * (1 + math.cos(math.pi * (s - args.warmup) / max(1, args.steps - args.warmup)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)

    n_dec = sum(p.numel() for p in dec.parameters())
    cfg = {"args": vars(args), "tok_kw": ck_tok["config"]["tok_kw"], "tok_step": ck_tok.get("step"),
           "tok_leaf": {"pc_dataset": tok_ds, "n_max": tok_nmax, "base_div": tok_bd},
           "dec_kw": dec_kw, "n_params_decoder": n_dec, "bits_per_leaf": tok.bits_per_site,
           "precision": mp_policy(args.precision), **extra_cfg}
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"[ctx-dec] {args.source}: decoder {n_dec:,} params (mixer "
          f"{sum(p.numel() for p in dec.mixer.parameters()) if dec.mixer else 0:,}), tokens frozen "
          f"({'encoder FINETUNED' if args.finetune_encoder else 'bit-identical'}), {tok.bits_per_site:.2f} bits/leaf, "
          f"overlap {args.overlap}, knn {args.knn}, device {dev}, precision {args.precision}"
          + (" (autocast bf16, fp32 quantizer)" if args.precision == "bf16" else ""), flush=True)

    t0 = time.time()
    val_stream = make_stream(args, "val", 12345, args.batch_windows,
                             **({"pool_items": 4, "refresh_every": 10 ** 9} if args.source == "cone" else {}))
    val_set = fixed_batches(val_stream, args.val_batches)
    print(f"[ctx-dec] val set: {args.val_batches} batches, {sum(int(b['n_q']) for b in val_set):,} scored points "
          f"({time.time()-t0:.0f} s)", flush=True)
    vc, vl = evaluate(model, val_set, dev, args.precision)
    print(f"[val step 0] MAE_z context {vc:.5f}  local {vl:.5f}  ratio {vc/vl:.4f}", flush=True)

    kw = {"pool_items": args.cone_pool, "refresh_every": args.cone_refresh} if args.source == "cone" else {}
    train_stream = make_stream(args, "train", args.seed, args.batch_windows, **kw)
    chk = getattr(train_stream, "check_info", None)           # 3D grids with encoder-context windows (enc_hops > 0)
    if chk is not None:
        cfg["window_check"] = chk
        (out / "config.json").write_text(json.dumps(cfg, indent=2))
        print(f"[ctx-dec] 3D windows exact for {chk['enc_hops']} encoder hops: crop {chk['crop']}^3 = "
              f"{chk['leaves_per_window']:,} leaves, rim {chk['rim']}; over all {chk['placements']:,} placements the rim "
              f"set has {chk['rim_scored']:,} leaves, {chk['dropped']:,} dropped ({100 * chk['dropped_frac']:.3f}%: "
              f"dependency box outside the crop), scored {chk['scored_leaves_per_window_mean']:.0f} leaves / "
              f"{chk['scored_points_per_window_mean']:.0f} points per window (min {chk['scored_leaves_per_window_min']}, "
              f"max {chk['scored_leaves_per_window_max']} leaves), ~{args.batch_windows * chk['scored_points_per_window_mean']:.0f} "
              f"scored points per step; inexact after the filter: {chk['bad_after_filter']}; dependency reach interior "
              f"{chk['reach_interior']} / max {chk['reach_max']} leaves; drop set placement-independent: "
              f"{chk['placement_independent']}", flush=True)
    sampler = RegionSampler(train_stream, num_workers=args.num_workers, device=dev)
    t0, t_data = time.time(), 0.0
    best = float("inf")
    for step in range(args.steps):
        td = time.time()
        b = sampler.sample()
        t_data += time.time() - td
        with mp_autocast(args.precision, dev):
            out_q = model(b)
            loss = (out_q.float() - b["q_val"]).abs().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0)
        opt.step(); sched.step()
        if step % args.log_every == 0 or step == args.steps - 1:
            with torch.no_grad(), mp_autocast(args.precision, dev):
                z, _, _ = model.tokens(b["leaf_pos"], b["leaf_val"], b["leaf_mask"], graph=b)
                ll = (model.local(z, b).float() - b["q_val"]).abs().mean().item()
            el = time.time() - t0
            print(f"[step {step:6d}] L1_z ctx {loss.item():.5f} local {ll:.5f} ratio {loss.item()/ll:.4f} | "
                  f"gn {gn.item():.2f} lr {sched.get_last_lr()[0]:.2e} | {(step+1)/max(el,1e-9):.1f} it/s "
                  f"(data {100*t_data/max(el,1e-9):.0f}%) | {int(b['n_q'])} pts {len(b['p_pt'])} pairs"
                  + (f" | peak {torch.cuda.max_memory_allocated(dev) / 2**30:.1f} GB" if dev.type == "cuda" else ""),
                  flush=True)
        if (step > 0 and step % args.val_every == 0) or step == args.steps - 1:
            vc, vl = evaluate(model, val_set, dev, args.precision)
            print(f"[val step {step}] MAE_z context {vc:.5f}  local {vl:.5f}  ratio {vc/vl:.4f}", flush=True)
            ck = {"model": dec.state_dict(), "tok": tok.state_dict(), "config": cfg, "step": step,
                  "val": {"mae_ctx": vc, "mae_local": vl}}
            if getattr(model, "enc_ctx", None) is not None:
                ck["enc_ctx"] = model.enc_ctx.state_dict()
            torch.save(ck, out / "ckpt.pt")
            if vc < best:
                best = vc
                torch.save(ck, out / "ckpt_best.pt")
    print(f"[ctx-dec] done in {(time.time()-t0)/60:.1f} min -> {out/'ckpt.pt'}", flush=True)


if __name__ == "__main__":
    main()
