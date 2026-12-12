#!/usr/bin/env python
"""CPU self-tests for ENCODER-SIDE context (patch_encoder_context.EncCtxTokenizer, Track B3) on the 3D grids
(shear 32^3 leaves, tg 16^3 leaves, 2^3 voxels each). Standalone:
    python scripts/selftest_encctx_3d.py [--shear-crop 20 --shear-rim 3]
or through  python scripts/train_context_decoder.py --selftest --selftest-encctx3d ...

  [E boxes]  region_streams_3d.token_dependency_boxes (box propagation) == brute force (sparse K-hop reachability
             T = (I + N) (I + A)^K on the whole lattice) for every leaf of both volumes; interior reach 1 + K.
  [E check]  Grid3DRegionStream(enc_hops=2): after the dependency-box filter, 0 scored leaves are inexact over ALL
             placements (shear crop/rim of the runs; TG crop 16 = the whole volume: trivially exact, nothing dropped);
             the dropped set only depends on the domain-face pattern; without the filter rim 3 would score truncated
             leaves (count), rim 6 needs no filter; with enc_hops 0 the reference (Track A) check still passes.
  [E exact]  REAL encoder-context computation, random non-zero context weights: window vs whole-volume pre-quantization
             codes on shear windows at interior / domain-face / domain-edge / corner placements: every token a scored
             leaf needs (own, 1-hop kNN, PoU candidates) is identical to the whole volume's; tokens of window leaves
             whose 2-hop ball leaves the crop DO differ (the test has teeth), and so do some needs of the leaves the
             filter drops. Decode with the PoU of the tokens (mixer off) is then exact on every scored voxel; the
             4-layer decoder mixer's deeper hops are cut at the crop edge (reported, as in the reference runs).
  [E step0]  EncCtxTokenizer built by the training script's path from the ft checkpoint (--init-ctx, 2 hops, zero-init)
             reproduces that checkpoint EXACTLY (tokens and outputs, eval and train mode) on a shear crop-20 training
             window and on the whole TG volume; so does the continuation control (no encoder context); the 3D eval's
             whole-volume encoder-context path (eval_context_decoder_3d.ctx_tokens) at zero init == the ft model's
             tok_carve tokens and decode, bit for bit.
  [E field]  random context weights on a whole TG volume: perturbing one interior leaf's inputs moves the pre-quant
             codes of exactly the leaves within 2 hops; one token per leaf, on the FSQ grid, 17.61 / 23.08 bits;
             quantization per patch (shuffled / single-row quantization gives the same codes).
  [E grad]   step 0: the zero-init layer and the encoder get gradient on a shear window; checkpoint round trip
             (build_context_model / load_context_model -> EncCtxTokenizer) reproduces the outputs; tokens() without
             the graph raises.
  [E nomsg]  the CAPACITY CONTROL (--enc-ctx-no-edges): built by the training path, the same module as the encctx arm
             (same params, lr, enc_ctx_kw + no_edges); step 0 == the ft checkpoint on a training window (eval / train
             mode); with random non-zero weights it changes the codes (the MLP is active) but perturbing one leaf moves
             that leaf's code ONLY, and window codes == whole-volume codes for EVERY window leaf (no truncated token
             anywhere in the crop); gradients reach the zero-init layer and the encoder; the eval path (ctx_tokens) ==
             the training path; checkpoint round trip keeps no_edges; --enc-ctx-no-edges without layers refuses.
"""
from __future__ import annotations

import argparse
import io
import sys
import time
from collections import deque
from pathlib import Path

import h5py
import numpy as np
import scipy.sparse as sp
import torch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ariadne.dataloader.region_patches import collate, knn_edges, with_values          # noqa: E402
from ariadne.dataloader.region_patches_3d import grid_leaves_3d, volume_geometry         # noqa: E402
from ariadne.dataloader.region_streams_3d import (Grid3DData, Grid3DRegionStream,      # noqa: E402
                                                    token_dependency_boxes)
from ariadne.model.context_trackb import build_training_model                           # noqa: E402
from ariadne.model.patch_context_decoder import (ENC_GRAD_PAIR_BUDGET, ENC_PAIR_BUDGET,  # noqa: E402
                                                 ContextDecoder, ContextTokenizer, build_context_model)
from ariadne.model.patch_encoder_context import EncCtxTokenizer, quantize               # noqa: E402
from ariadne.model.patch_gnn_ae import PatchGNNTokenizer                                # noqa: E402

AE = "/path/to/home/ariadne/AE"
FT = {"shear": f"{AE}/CtxDec_shear_p2_ov10_ftenc/ckpt.pt", "tg": f"{AE}/CtxDec_tg_p2_ov10_ftenc/ckpt.pt"}
VOL = {"shear": (3577, 4), "tg": (9820, 50)}
HOPS = 2


def _say(tag, msg):
    print(f"[selftest encctx3d {tag}] {msg}", flush=True)


def _ns(src, init_ctx, K, wh, crop, rim, no_edges=False):
    return argparse.Namespace(init_ctx=init_ctx, no_warm_start=False, finetune_encoder=True, enc_pairs=ENC_PAIR_BUDGET,
                              enc_grad_pairs=ENC_GRAD_PAIR_BUDGET, enc_ctx_layers=K, enc_ctx_d=128, enc_ctx_lr=None,
                              lr=5e-4, source=src, crop3d=crop, rim3d=rim, window_enc_hops=wh, overlap=1.0, knn=12,
                              enc_ctx_no_edges=no_edges)


def _volume(src):
    d = Grid3DData(src)
    m, t = VOL[src]
    with h5py.File(d.path, "r") as h:
        return d.read(h, m, t)[0]                                  # u, z-scored as in training / eval


def _batch(geo, gl, vol):
    return collate([with_values(geo, gl.carve, np.asarray(vol, np.float32).ravel())])


def _prequant(m, b):
    """EncCtxTokenizer's pre-quantization code on a batch (eval arithmetic)."""
    f = m.features(b["leaf_pos"], b["leaf_val"], b["leaf_mask"], False, m.pair_budget)
    return m.tok.enc.head(m.enc_ctx(f, b["leaf_logh"], b["leaf_logn"], b["e_src"], b["e_dst"], b["e_rel"], b["e_logr"]))


def _random_encctx(src, seed=1, std=0.05):
    """EncCtxTokenizer from the ft checkpoint with a random NON-zero last context layer (a trained-like context)."""
    ck = torch.load(FT[src], map_location="cpu")
    kw = ck["config"]["tok_kw"]
    crop, rim = (20, 3) if src == "shear" else (16, 2)
    _, m, _, _ = build_training_model(_ns(src, FT[src], HOPS, HOPS, crop, rim), PatchGNNTokenizer(**kw).eval(), kw,
                                      ck["config"]["dec_kw"], torch.device("cpu"))
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        last = m.enc_ctx.mixer.out[-1]
        last.weight.copy_(torch.randn(last.weight.shape, generator=g) * std)
        last.bias.copy_(torch.randn(last.bias.shape, generator=g) * std)
    return m.eval()


# ──────────────────────────────────────────────────────────────────────────────
# [E boxes]
# ──────────────────────────────────────────────────────────────────────────────
def t_boxes():
    ok = True
    for src, nL in (("tg", 16), ("shear", 32)):
        t0 = time.time()
        st = Grid3DRegionStream(src, crop=nL, rim=0, overlap=1.0, enc_hops=HOPS, workers=4)
        co, lo, hi = st.dependency_boxes(workers=4)
        full = grid_leaves_3d(nL, nL, nL, 2, st.data.dx)
        L = len(co)
        src_, dst_, _, _ = knn_edges(full.centers, full.halves, 12)
        ptr, need = st.full_needs(4)
        I = sp.identity(L, dtype=bool, format="csr")
        A = sp.csr_matrix((np.ones(len(src_), bool), (dst_, src_)), shape=(L, L)) + I
        R = I
        for _ in range(HOPS):
            R = (R @ A).astype(bool)
        N = sp.csr_matrix((np.ones(len(need), bool), (np.repeat(np.arange(L), np.diff(ptr)), need)), shape=(L, L)) + I
        T = (N @ R).tocsr()
        rows = np.repeat(np.arange(L), np.diff(T.indptr))
        blo = np.full((L, 3), 1 << 30); bhi = np.full((L, 3), -1)
        np.minimum.at(blo, rows, co[T.indices]); np.maximum.at(bhi, rows, co[T.indices])
        same = np.array_equal(blo, lo) and np.array_equal(bhi, hi)
        inner = ((co >= 7) & (co < nL - 7)).all(1)
        r_in = sorted(set((co - lo)[inner].ravel().tolist()) | set((hi - co)[inner].ravel().tolist()))
        deg = np.bincount(dst_, minlength=L)
        _say("boxes", f"{src} {nL}^3 leaves (kNN degree {deg.min()}..{deg.max()}, needs/leaf {np.diff(ptr).min()}.."
                      f"{np.diff(ptr).max()}, |T| {T.nnz / L:.0f}/leaf): box propagation == sparse {HOPS}-hop reachability "
                      f"for all {L:,} leaves: {same}; interior reach {r_in}, max reach {int(max((co - lo).max(), (hi - co).max()))} "
                      f"({time.time() - t0:.0f} s)")
        ok &= same and r_in == [1 + HOPS]
    return ok


# ──────────────────────────────────────────────────────────────────────────────
# [E check]
# ──────────────────────────────────────────────────────────────────────────────
def t_check(crop, rim):
    ok = True
    t0 = time.time()
    st = Grid3DRegionStream("shear", crop=crop, rim=rim, overlap=1.0, enc_hops=HOPS, workers=4)
    c = st.check_info
    _say("check", f"shear crop {crop} / rim {rim}, {HOPS} encoder hops: {c['placements']} placements, rim set {c['rim_scored']:,} "
                  f"leaves, dropped {c['dropped']:,} ({100 * c['dropped_frac']:.3f}%), inexact after the filter "
                  f"{c['bad_after_filter']}, drop set placement-independent {c['placement_independent']}; scored "
                  f"{c['scored_leaves_per_window_mean']:.0f} leaves = {c['scored_points_per_window_mean']:.0f} voxels per window "
                  f"of {c['leaves_per_window']:,} leaves (min {c['scored_leaves_per_window_min']}, max "
                  f"{c['scored_leaves_per_window_max']}); reach interior {c['reach_interior']} max {c['reach_max']} "
                  f"({time.time() - t0:.0f} s)")
    ok &= c["bad_after_filter"] == 0 and c["dropped"] > 0 and c["dropped_frac"] < 0.01 and c["placement_independent"]
    s6 = Grid3DRegionStream("shear", crop=crop, rim=6, overlap=1.0, enc_hops=HOPS, workers=4).check_info
    _say("check", f"shear crop {crop} / rim 6: dropped {s6['dropped']} (rim 6 alone is exact), scored "
                  f"{s6['scored_leaves_per_window_mean']:.0f} leaves per window (vs {c['scored_leaves_per_window_mean']:.0f} "
                  f"at rim {rim} with the filter)")
    ok &= s6["dropped"] == 0 and s6["bad_after_filter"] == 0
    s0 = Grid3DRegionStream("shear", crop=crop, rim=rim, overlap=1.0, enc_hops=0, workers=4)
    _say("check", f"shear crop {crop} / rim {rim}, 0 encoder hops (reference check_complete): bad {s0.n_bad}, no filter "
                  f"({len(s0._drop)} drop sets)")
    ok &= s0.n_bad == 0 and not s0._drop
    tg = Grid3DRegionStream("tg", crop=16, rim=2, overlap=1.0, enc_hops=HOPS, workers=4)
    t = tg.check_info
    _say("check", f"tg crop 16 (= the whole 16^3-leaf volume), {HOPS} hops: {t['placements']} placement, scored "
                  f"{t['scored']:,} of {t['leaves_per_window']:,} leaves, dropped {t['dropped']}, inexact {t['bad_after_filter']}")
    ok &= t["placements"] == 1 and t["scored"] == 4096 and t["dropped"] == 0 and t["bad_after_filter"] == 0
    return ok, st


# ──────────────────────────────────────────────────────────────────────────────
# [E exact]
# ──────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def t_exact(st, vol):
    ok = True
    m = _random_encctx("shear")
    nL, crop = st.nL, st.crop
    fgl, fgeo = volume_geometry(vol.shape, 2, st.data.dx, 1.0, 12, workers=4)
    fb = _batch(fgeo, fgl, vol)
    t0 = time.time()
    pre_f = _prequant(m, fb)
    z_f, _, _ = quantize(m.tok, pre_f)
    ptr, need = st.full_needs(4)
    co = np.stack([fgl.bi, fgl.bj, fgl.bk], 1)
    fsrc, fdst = fgeo["e_src"], fgeo["e_dst"]
    L = len(co)
    blo, bhi = token_dependency_boxes(co, fsrc, fdst, np.zeros(L + 1, np.int64), np.zeros(0, np.int64), HOPS)   # K-balls
    # decoders on the SAME tokens: PoU only (mixer off) and the full 4-layer mixer (random weights)
    torch.manual_seed(3)
    dec = ContextDecoder(**torch.load(FT["shear"], map_location="cpu")["config"]["dec_kw"])
    for lin in (dec.field.lat, dec.field.film, dec.head_m[0], dec.head_s[0]):
        torch.nn.init.normal_(lin.weight, std=0.05)
    md = ContextTokenizer(m.tok, dec).eval()
    rf0 = np.empty(vol.size, np.float32); rf0[fgeo["q_gidx"]] = md.decode(z_f, fb, use_mixer=False).numpy()
    rf4 = np.empty(vol.size, np.float32); rf4[fgeo["q_gidx"]] = md.decode(z_f, fb, use_mixer=True).numpy()
    n_o = nL - crop + 1
    pls = [(n_o // 2,) * 3, (0, n_o // 2, n_o // 2), (0, 0, n_o // 2), (0, 0, 0), (n_o - 1, 0, n_o - 1), (3, 7, n_o - 1),
           (1, n_o - 2, 2)]
    d_need = d_tele = d_dec0 = d_dec4 = 0.0
    n_need = n_far = n_far_moved = n_drop = n_drop_moved = n_q = 0
    for o in pls:
        o = np.asarray(o)
        e = st.edges(o)
        b = collate([st.window(vol, o)])
        pre_w = _prequant(m, b)
        z_w, _, _ = quantize(m.tok, pre_w)
        gid = st.global_ids(o)
        loc = np.full(L, -1); loc[gid] = np.arange(len(gid))
        ql = np.unique(b["q_leaf"].numpy())
        nd = np.unique(np.concatenate([gid[ql]] + [need[ptr[g]:ptr[g + 1]] for g in gid[ql]]))
        dn = (pre_w[loc[nd]] - pre_f[nd]).abs().max().item()
        d_need = max(d_need, dn); n_need += len(nd)
        # teeth 1: window leaves whose 2-hop ball leaves the crop get different codes
        far = ~((blo[gid] >= o).all(1) & (bhi[gid] < o + crop).all(1))
        moved = (pre_w - pre_f[gid]).abs().max(1).values.numpy() > 0      # exact tokens are bit-identical here
        n_far += int(far.sum()); n_far_moved += int((far & moved).sum())
        d_tele = max(d_tele, float((pre_w - pre_f[gid]).abs().max(1).values.numpy()[~far].max()))
        # teeth 2: the leaves the filter dropped here really have an inexact need
        drop = st._drop.get(e, np.zeros(0, np.int64))
        for l in drop:
            g = gid[l]
            nn_ = np.unique(np.concatenate([[g], need[ptr[g]:ptr[g + 1]]]))
            n_drop += 1
            n_drop_moved += int(((pre_w[loc[nn_]] - pre_f[nn_]).abs().max(1).values > 0).any())
        # decode of the scored voxels
        geo = st.geometry(e)
        wr = geo["q_gidx"]
        ii, jj, kk = np.unravel_index(wr, (crop * 2,) * 3)
        grow = np.ravel_multi_index((o[0] * 2 + ii, o[1] * 2 + jj, o[2] * 2 + kk), vol.shape)
        d_dec0 = max(d_dec0, float(np.abs(md.decode(z_w, b, use_mixer=False).numpy() - rf0[grow]).max()))
        d_dec4 = max(d_dec4, float(np.abs(md.decode(z_w, b, use_mixer=True).numpy() - rf4[grow]).max()))
        n_q += len(grow)
    _say("exact", f"shear crop {crop} / rim {st.rim}, random context weights, {len(pls)} placements (interior, face, edge, "
                  f"corner, mixed): needed tokens of the scored leaves ({n_need:,}) max|pre-quant window - whole| {d_need:.1e}; "
                  f"leaves with the 2-hop ball inside the crop max {d_tele:.1e}; leaves whose ball leaves the crop: "
                  f"{n_far_moved:,}/{n_far:,} differ (teeth); dropped leaves with an inexact need {n_drop_moved}/{n_drop} "
                  f"({time.time() - t0:.0f} s)")
    _say("exact", f"decode of the {n_q:,} scored voxels, window vs whole volume: PoU of the tokens (mixer off) max|diff| "
                  f"{d_dec0:.1e}; with the 4-layer decoder mixer {d_dec4:.1e} (its hops 2..4 are cut at the crop edge, as in "
                  f"the reference runs)")
    ok &= d_need < 1e-5 and d_tele < 1e-5 and n_far_moved > 0.5 * n_far and d_dec0 < 1e-5 and n_drop_moved > 0
    return ok


# ──────────────────────────────────────────────────────────────────────────────
# [E step0]
# ──────────────────────────────────────────────────────────────────────────────
def t_step0(vols, shear_crop, shear_rim):
    import scripts.eval_context_decoder_3d as E3
    ok = True
    dev = torch.device("cpu")
    for src in ("shear", "tg"):
        ck = torch.load(FT[src], map_location=dev)
        kw, dkw = ck["config"]["tok_kw"], ck["config"]["dec_kw"]
        base = build_context_model(ck, dev)
        crop, rim = (shear_crop, shear_rim) if src == "shear" else (16, 2)
        _, m3, g3, x3 = build_training_model(_ns(src, FT[src], HOPS, HOPS, crop, rim), PatchGNNTokenizer(**kw).eval(),
                                             kw, dkw, dev)
        _, mc, gc, _ = build_training_model(_ns(src, FT[src], 0, HOPS, crop, rim), PatchGNNTokenizer(**kw).eval(),
                                            kw, dkw, dev)
        ok &= type(m3) is EncCtxTokenizer and type(mc) is ContextTokenizer and len(g3) == 1 and not gc
        st = Grid3DRegionStream(src, split="train", batch=1, crop=crop, rim=rim, overlap=1.0, enc_hops=HOPS, workers=4,
                                vols_per_read=1, batches_per_read=1)
        o = np.array([1, 2, 3]) if src == "shear" else np.zeros(3, np.int64)
        wb = collate([st.window(vols[src], o)])
        with torch.no_grad():
            m3.eval(); mc.eval()
            zb, mib, aib = base.tokens(wb["leaf_pos"], wb["leaf_val"], wb["leaf_mask"], graph=wb)
            z3, mi3, ai3 = m3.tokens(wb["leaf_pos"], wb["leaf_val"], wb["leaf_mask"], graph=wb)
            same_tok = torch.equal(zb, z3) and torch.equal(mib, mi3) and torch.equal(aib, ai3)
            ob, o3, oc = base(wb), m3(wb), mc(wb)
        m3.train(); mc.train()
        t3, tc = m3(wb), mc(wb)
        d = [(o3 - ob).abs().max().item(), (oc - ob).abs().max().item(), (t3.detach() - ob).abs().max().item(),
             (tc.detach() - ob).abs().max().item()]
        _say("step0", f"{src} ({FT[src].split('/')[-2]}, encoder context {x3['n_params_enc_ctx']:,} params): crop {crop} "
                      f"training window ({len(wb['leaf_logh']):,} leaves, {int(wb['n_q']):,} scored voxels): tokens identical "
                      f"{same_tok}; max|out - ft| eval: encctx {d[0]:.1e}, control {d[1]:.1e}; train mode: encctx {d[2]:.1e}, "
                      f"control {d[3]:.1e}")
        ok &= same_tok and max(d) == 0.0
        # the 3D eval's whole-volume path at zero init == the ft model's reference path
        m3.eval()
        vn = vols[src]
        gl, geo = volume_geometry(vn.shape, 2, st.data.dx, 1.0, 12, workers=4)
        b = collate([with_values(geo, gl.carve, np.zeros(vn.size, np.float32))])
        with torch.no_grad():
            _, zf, mif, aif = E3.tok_carve(base.tok, vn, dev)
            ze, mie, aie = E3.ctx_tokens(m3, vn, dev, b)
            same_e = torch.equal(zf, ze) and torch.equal(mif, mie) and torch.equal(aif, aie)
            dd = (m3.decode(ze, b) - base.decode(zf, b)).abs().max().item()
        _say("step0", f"{src} whole volume ({len(zf):,} leaves): eval path ctx_tokens(encctx at zero init) == tok_carve(ft) "
                      f"{same_e}; decode max|diff| {dd:.1e}")
        ok &= same_e and dd == 0.0
    return ok


# ──────────────────────────────────────────────────────────────────────────────
# [E field] / [E grad]
# ──────────────────────────────────────────────────────────────────────────────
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


@torch.no_grad()
def t_field(vols):
    import scripts.eval_context_decoder_3d as E3
    ok = True
    for src in ("tg", "shear"):
        m = _random_encctx(src, seed=2)
        vn = vols[src]
        gl, geo = volume_geometry(vn.shape, 2, 1.0 / vn.shape[0], 1.0, 12, workers=4)
        b = _batch(geo, gl, vn)
        L = len(gl.centers)
        nL = vn.shape[0] // 2
        l0 = ((nL // 2) * nL + nL // 2) * nL + nL // 2
        z0 = _prequant(m, b)
        b2 = dict(b); v2 = b["leaf_val"].clone()
        v2[l0] = v2[l0] + torch.randn(v2.shape[1], generator=torch.Generator().manual_seed(4))
        b2["leaf_val"] = v2
        moved = ((_prequant(m, b2) - z0).abs().max(1).values > 0).numpy()
        hop = _hops(b["e_src"].numpy(), b["e_dst"].numpy(), L, l0)
        n1, n2 = int(moved[hop == 1].sum()), int(moved[hop == 2].sum())
        far = (hop < 0) | (hop > HOPS)
        loc_ok = bool(moved[l0]) and not moved[far].any() and n1 == int((hop == 1).sum()) and n2 > 0
        z, mi, ai = m.tokens(b["leaf_pos"], b["leaf_val"], b["leaf_mask"], graph=b)
        mult = torch.tensor([L_ // 2 for L_ in m.tok.fsq_L] + [m.tok.amp_L // 2], dtype=torch.float64)
        q = z.double() * mult                                           # as selftest_context_3d.t_reduce
        on_grid = bool(torch.allclose(q, q.round(), atol=1e-3))
        shuf, rows = E3.perpatch_quant_check(m.tok, z0)
        _say("field", f"{src} whole volume ({L:,} leaves), random context weights: perturbing leaf {l0}'s inputs moves the "
                      f"pre-quant codes of the leaf {bool(moved[l0])}, {n1}/{int((hop == 1).sum())} 1-hop and {n2}/"
                      f"{int((hop == 2).sum())} 2-hop leaves, {int(moved[far].sum())}/{int(far.sum())} beyond {HOPS} hops: "
                      f"{loc_ok}; {z.shape[0]:,} tokens for {L:,} leaves, {m.tok.bits_per_site:.2f} bits/token (levels "
                      f"{m.tok.fsq_L} x {m.tok.amp_L}), on the FSQ grid {on_grid}; per-patch quantization (shuffled / single "
                      f"rows): {shuf} / {rows}")
        ok &= loc_ok and z.shape[0] == L and on_grid and shuf and rows
    return ok


def t_grad(vols, shear_crop, shear_rim):
    dev = torch.device("cpu")
    ck = torch.load(FT["shear"], map_location=dev)
    kw = ck["config"]["tok_kw"]
    _, m3, _, x3 = build_training_model(_ns("shear", FT["shear"], HOPS, HOPS, shear_crop, shear_rim),
                                        PatchGNNTokenizer(**kw).eval(), kw, ck["config"]["dec_kw"], dev)
    st = Grid3DRegionStream("shear", split="train", batch=1, crop=shear_crop, rim=shear_rim, overlap=1.0, enc_hops=HOPS,
                            workers=4)
    wb = collate([st.window(vols["shear"], np.array([0, 5, 9]))])
    m3.train()
    loss = (m3(wb) - wb["q_val"]).abs().mean()
    m3.zero_grad(set_to_none=True); loss.backward()
    g_last = m3.enc_ctx.mixer.out[-1].weight.grad.abs().sum().item()
    g_enc = sum(p.grad.abs().sum().item() for p in m3.tok.enc.parameters() if p.grad is not None)
    g_fin = all(torch.isfinite(p.grad).all() for p in m3.parameters() if p.grad is not None)
    _say("grad", f"shear window: step-0 loss {loss.item():.4f}, |grad zero-init layer| {g_last:.2e}, |grad encoder| "
                 f"{g_enc:.2e}, finite {g_fin}")
    ok = g_last > 0 and g_enc > 0 and bool(g_fin)
    with torch.no_grad():
        torch.nn.init.normal_(m3.enc_ctx.mixer.out[-1].weight, std=0.05)
        m3.eval()
        cfg = dict(ck["config"], **x3)
        buf = io.BytesIO()
        torch.save({"model": m3.dec.state_dict(), "tok": m3.tok.state_dict(), "enc_ctx": m3.enc_ctx.state_dict(),
                    "config": cfg, "step": 0}, buf)
        buf.seek(0)
        re = build_context_model(torch.load(buf, map_location=dev), dev)
        dr = (re(wb) - m3(wb)).abs().max().item()
    try:
        re.tokens(wb["leaf_pos"], wb["leaf_val"], wb["leaf_mask"])
        raised = False
    except ValueError:
        raised = True
    _say("grad", f"checkpoint round trip: {type(re).__name__} (build_context_model, as load_context_model), max|diff| {dr:.1e}; "
                 f"tokens() without the graph raises: {raised}")
    for p in m3.parameters():
        p.requires_grad_(False)
    return ok and type(re) is EncCtxTokenizer and dr == 0.0 and raised


# ──────────────────────────────────────────────────────────────────────────────
# [E nomsg]  capacity control: the encoder-context module with messages off
# ──────────────────────────────────────────────────────────────────────────────
def t_nomsg(vols, shear_crop, shear_rim):
    import scripts.eval_context_decoder_3d as E3
    ok = True
    dev = torch.device("cpu")
    for src in ("shear", "tg"):
        ck = torch.load(FT[src], map_location=dev)
        kw, dkw = ck["config"]["tok_kw"], ck["config"]["dec_kw"]
        base = build_context_model(ck, dev)
        crop, rim = (shear_crop, shear_rim) if src == "shear" else (16, 2)
        _, m0, g0, x0 = build_training_model(_ns(src, FT[src], HOPS, HOPS, crop, rim, no_edges=True),
                                             PatchGNNTokenizer(**kw).eval(), kw, dkw, dev)
        _, m3, g3, x3 = build_training_model(_ns(src, FT[src], HOPS, HOPS, crop, rim), PatchGNNTokenizer(**kw).eval(),
                                             kw, dkw, dev)
        same_arch = (type(m0) is EncCtxTokenizer and m0.enc_ctx.no_edges and not m3.enc_ctx.no_edges
                     and x0["n_params_enc_ctx"] == x3["n_params_enc_ctx"] and len(g0) == len(g3) == 1
                     and g0[0]["lr"] == g3[0]["lr"] and x0["enc_ctx_kw"] == dict(x3["enc_ctx_kw"], no_edges=True)
                     and "no_edges" not in x3["enc_ctx_kw"])
        st = Grid3DRegionStream(src, split="train", batch=1, crop=crop, rim=rim, overlap=1.0, enc_hops=HOPS, workers=4,
                                vols_per_read=1, batches_per_read=1)
        o = np.array([1, 2, 3]) if src == "shear" else np.zeros(3, np.int64)
        wb = collate([st.window(vols[src], o)])
        with torch.no_grad():
            m0.eval()
            zb, mib, aib = base.tokens(wb["leaf_pos"], wb["leaf_val"], wb["leaf_mask"], graph=wb)
            z0, mi0, ai0 = m0.tokens(wb["leaf_pos"], wb["leaf_val"], wb["leaf_mask"], graph=wb)
            same_tok = torch.equal(zb, z0) and torch.equal(mib, mi0) and torch.equal(aib, ai0)
            ob, oe = base(wb), m0(wb)
        m0.train()
        out_t = m0(wb)                                           # train mode, with grad (the training arithmetic)
        loss = (out_t - wb["q_val"]).abs().mean()
        d_eval, d_train = (oe - ob).abs().max().item(), (out_t.detach() - ob).abs().max().item()
        m0.zero_grad(set_to_none=True); loss.backward()
        g_last = m0.enc_ctx.mixer.out[-1].weight.grad.abs().sum().item()
        g_enc = sum(p.grad.abs().sum().item() for p in m0.tok.enc.parameters() if p.grad is not None)
        m0.zero_grad(set_to_none=True)
        _say("nomsg", f"{src}: capacity control built by the training path: same module as encctx ({x0['n_params_enc_ctx']:,} "
                      f"params, lr {g0[0]['lr']:g}, enc_ctx_kw {x0['enc_ctx_kw']}): {same_arch}; step 0 on a crop {crop} window: "
                      f"tokens == ft {same_tok}, max|out - ft| eval {d_eval:.1e} train {d_train:.1e}; step-0 grad |zero-init layer| "
                      f"{g_last:.2e} |encoder| {g_enc:.2e}")
        ok &= same_arch and same_tok and d_eval == 0.0 and d_train == 0.0 and g_last > 0 and g_enc > 0
        # random non-zero weights: active per-patch MLP, strictly per patch
        m0.eval()
        g = torch.Generator().manual_seed(5)
        with torch.no_grad():
            last = m0.enc_ctx.mixer.out[-1]
            last.weight.copy_(torch.randn(last.weight.shape, generator=g) * 0.05)
            last.bias.copy_(torch.randn(last.bias.shape, generator=g) * 0.05)
            vn = vols[src]
            gl, geo = volume_geometry(vn.shape, 2, st.data.dx, 1.0, 12, workers=4)
            b = _batch(geo, gl, vn)
            L, nL = len(gl.centers), vn.shape[0] // 2
            f = m0.features(b["leaf_pos"], b["leaf_val"], b["leaf_mask"], False, m0.pair_budget)
            fp = m0.enc_ctx(f, b["leaf_logh"], b["leaf_logn"], b["e_src"], b["e_dst"], b["e_rel"], b["e_logr"])
            active = float((fp - f).abs().max())
            pre = m0.tok.enc.head(fp)
            _, mi_a, ai_a = quantize(m0.tok, pre)
            _, mi_f, ai_f = quantize(m0.tok, m0.tok.enc.head(f))
            n_code = int(((mi_a != mi_f) | (ai_a != ai_f)).sum())
            l0 = ((nL // 2) * nL + nL // 2) * nL + nL // 2
            b2 = dict(b); v2 = b["leaf_val"].clone()
            v2[l0] = v2[l0] + torch.randn(v2.shape[1], generator=torch.Generator().manual_seed(4))
            b2["leaf_val"] = v2
            moved = ((_prequant(m0, b2) - pre).abs().max(1).values > 0).numpy()
            per_patch = bool(moved[l0]) and int(moved.sum()) == 1
            # the eval's whole-volume path == the training path
            bz = collate([with_values(geo, gl.carve, np.zeros(vn.size, np.float32))])
            ze, mie, aie = E3.ctx_tokens(m0, vn, dev, bz)
            zt, mit, ait = m0.tokens(b["leaf_pos"], b["leaf_val"], b["leaf_mask"], graph=b)
            eval_same = int(((mie != mit) | (aie != ait)).sum())
            # every window leaf's code == the whole volume's (no truncated token anywhere in the crop)
            d_win, n_win, n_wl = 0.0, 0, 0
            n_o = nL - crop + 1
            for ow in ([(0, 0, 0), (n_o // 2,) * 3, (n_o - 1, 0, n_o // 2)] if src == "shear" else [(0, 0, 0)]):
                ow = np.asarray(ow)
                bw = collate([st.window(vn, ow)])
                pw = _prequant(m0, bw)
                gid = st.global_ids(ow)
                d_win = max(d_win, float((pw - pre[gid]).abs().max()))
                _, mw, aw = quantize(m0.tok, pw)
                n_win += int(((mw != mi_a[gid]) | (aw != ai_a[gid])).sum()); n_wl += len(gid)
        _say("nomsg", f"{src} whole volume ({L:,} leaves), random non-zero weights: max|f' - f| {active:.2e}, codes changed "
                      f"vs messages-free identity {n_code:,}/{L:,} (MLP active); perturbing leaf {l0} moves {int(moved.sum())} "
                      f"leaf code(s) (itself: {bool(moved[l0])}) -> per patch {per_patch}; eval path vs training path: "
                      f"{eval_same} codes differ; window vs whole volume over ALL {n_wl:,} window leaves: max|d pre-quant| "
                      f"{d_win:.1e}, {n_win} codes differ")
        ok &= active > 0 and n_code > 0 and per_patch and eval_same == 0 and d_win < 1e-5 and n_win == 0
        # checkpoint round trip keeps no_edges
        with torch.no_grad():
            cfg = dict(ck["config"], **x0)
            buf = io.BytesIO()
            torch.save({"model": m0.dec.state_dict(), "tok": m0.tok.state_dict(), "enc_ctx": m0.enc_ctx.state_dict(),
                        "config": cfg, "step": 0}, buf)
            buf.seek(0)
            re = build_context_model(torch.load(buf, map_location=dev), dev)
            dr = (re(wb) - m0(wb)).abs().max().item()
        _say("nomsg", f"{src} checkpoint round trip: {type(re).__name__}, no_edges {re.enc_ctx.no_edges}, max|diff| {dr:.1e}")
        ok &= type(re) is EncCtxTokenizer and re.enc_ctx.no_edges and dr == 0.0
        for p in m0.parameters():
            p.requires_grad_(False)
    try:
        build_training_model(_ns("tg", FT["tg"], 0, HOPS, 16, 2, no_edges=True), PatchGNNTokenizer(**kw).eval(), kw, dkw,
                             dev)
        refused = False
    except SystemExit:
        refused = True
    _say("nomsg", f"--enc-ctx-no-edges without --enc-ctx-layers refuses: {refused}")
    return ok and refused


def selftest_encctx_3d(args=None, shear_crop=None, shear_rim=None):
    shear_crop = shear_crop or getattr(args, "crop3d", None) or 20
    shear_rim = shear_rim or 3
    t00 = time.time()
    torch.manual_seed(0)
    res = {}
    res["boxes"] = t_boxes()
    ok_c, st = t_check(shear_crop, shear_rim)
    res["check"] = ok_c
    vols = {s: _volume(s) for s in ("shear", "tg")}
    res["exact"] = t_exact(st, vols["shear"])
    res["step0"] = t_step0(vols, shear_crop, shear_rim)
    res["field"] = t_field(vols)
    res["grad"] = t_grad(vols, shear_crop, shear_rim)
    res["nomsg"] = t_nomsg(vols, shear_crop, shear_rim)
    ok = all(bool(v) for v in res.values())
    print("[selftest encctx3d] " + ", ".join(f"{k}: {'ok' if v else 'FAIL'}" for k, v in res.items()), flush=True)
    print(f"[selftest encctx3d] {'ALL PASSED' if ok else 'FAILED'} ({time.time() - t00:.0f} s)", flush=True)
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--shear-crop", type=int, default=20)
    ap.add_argument("--shear-rim", type=int, default=3)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--only-nomsg", action="store_true", help="run only [E nomsg] (the capacity-control tests)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.only_nomsg:
        torch.manual_seed(0)
        r = t_nomsg({s: _volume(s) for s in ("shear", "tg")}, a.shear_crop, a.shear_rim)
        print(f"[selftest encctx3d] nomsg: {'ALL PASSED' if r else 'FAILED'}", flush=True)
        raise SystemExit(0 if r else 1)
    raise SystemExit(0 if selftest_encctx_3d(shear_crop=a.shear_crop, shear_rim=a.shear_rim) else 1)
