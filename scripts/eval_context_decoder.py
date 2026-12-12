#!/usr/bin/env python
"""Whole-item evaluation of the CONTEXT decoder (train_context_decoder.py) against the
tokenizer's own LOCAL decoder on the SAME tokens (bit-identical, 23.08 bits per leaf), and
against native 2D Phaedra on RiemannCurved.

Every leaf of an item is tokenized by the frozen encoder from its own points (ContextTokenizer.
tokens: leaves sorted by point count, trimmed and chunked under --enc-pairs point pairs, so n_max
128 / 256 items fit; the padded encode's codes in exact arithmetic, but in fp32 on GPU a few leaves
per 1e4 can get a neighbouring code, see encode_leaves; n_max <= 16 keeps the original padded chunks,
bit-identical to earlier runs); the token mixer then runs on the FULL leaf
graph of the item and the PoU decoder over all points (chunked). Metrics, as
scripts/eval_tok_pointclouds.py: relative L1 in physical units, POOLED per field (sum|err| /
sum|truth|) over all evaluated points, plus the field mean.

  riemann  16 test members (linspace(9820, 9999)) x t {10, 20} x {rho, u, v, p}, 32x32
           leaves of 4x4 pixels. The local-decoder row must reproduce eval_tok_pointclouds
           (7.118 %: rho 6.904, u 9.920, v 9.762, p 1.885).
  cone     the 8 standard test items (linspace(0, 639, 8)), leaves built with the n_max /
           base_div the context decoder was TRAINED with (read from its checkpoint; must match
           the tokenizer's own training setting in n_max -- e.g. PatchTok_cone 16 / 80, the
           PatchTok_cone_n{32..512} sweep N / 10). PatchTok_cone local decoder 0.992 %.

Seam metrics (per method, errors in physical units):
  seam ratio     mean|err| on points within one point spacing of a leaf boundary / mean|err|
                 on the other points (Riemann: the 12 edge pixels of each 4x4 block vs its
                 inner 2x2; Cone: L-inf distance to the own box face < nearest-neighbour
                 spacing).
  jump ratio     mean |d_rec - d_true| over adjacent-point differences d that CROSS a leaf
                 boundary / the same over differences inside a leaf (Riemann: neighbouring
                 pixels along both axes; Cone: every point with its nearest neighbour).
                 ~1 = no seam; the local decoder's seams make it >> 1.
  |d_rec|/|d_true| across boundaries: how much the reconstruction jumps at leaf edges
                 relative to the true field's increments there.
Also a continuity check of the trained decoder along a line crossing leaf boundaries
(riemann_continuity.png) and renders (riemann_zoom.png, cone_nearbody.png).

Precision (ariadne/model/mixed_precision.py; recorded in the JSON as "precision"):
  --precision bf16 (default)  autocast bfloat16 with the fp32 quantizer (encoder head + FSQs, stat heads, PoU blend in
                              fp32). The native 2D Phaedra row then runs under the same autocast with ITS quantization
                              (quant_conv + both FSQs) in fp32 too (runtime wrapper mixed_precision.conv_fp32_quantizer),
                              so the comparison is like for like; --conv-both adds the plain-bf16 native row.
  --precision fp32            the original setting (no autocast); reproduces the reference numbers above.
  --quant-bf16                ABLATION: bf16 with the fp32 islands OFF (plain autocast, the speed benchmark's bf16).
  --token-agreement           also encode every field at fp32, bf16 (fp32 quantizer) and plain bf16, and report the
                              share of tokens identical to fp32 (whatever the run's own precision).
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util as _I
import json
import sys
import time
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import torch
from scipy.spatial import cKDTree

from ariadne.dataloader.pointcloud_patches import build_cells, canonical, field_stats, make_source
from ariadne.dataloader.region_patches import (RIEMANN_PATH, collate, grid_leaves, leaves_geometry,
                                                 patch_positions, pou_pairs, to_device, tokenizer_leaf_setting,
                                                 with_values)
from ariadne.model.patch_context_decoder import ENC_PAIR_BUDGET, load_context_model
from ariadne.model.mixed_precision import (PRECISIONS, TokenAgreement, add_agreement, conv_fp32_quantizer,
                                             policy as mp_policy, precision_mode, run_mode, token_modes)

_sp = _I.spec_from_file_location("_p2d", Path(__file__).with_name("phaedra2d_baseline.py"))
p2d = _I.module_from_spec(_sp); sys.modules["_p2d"] = p2d; _sp.loader.exec_module(p2d)

RIEMANN_TEST0 = 9820
M_LOC, M_CTX, M_NAT = "local decoder (patch-only)", "context decoder (mixer + PoU)", "native 2D Phaedra (quant)"
M_NAT_PLAIN = "native 2D Phaedra (quant, plain bf16)"


def native2d(handle, G, st, wrap):
    """Native 2D Phaedra reconstruction (physical units) under the caller's precision_mode; wrap = its quantization
    (quant_conv + both FSQs) in fp32 (conv_fp32_quantizer: only acts under autocast with the islands on)."""
    with (conv_fp32_quantizer(handle.model) if wrap else contextlib.nullcontext()):
        return p2d.denormalise(np.asarray(p2d.reconstruct2d(handle, p2d.normalise(G, st), quantized=True)), st)


class Acc:
    """Named running sums."""
    def __init__(self):
        self.s = {}

    def add(self, key, num, den=1.0):
        a = self.s.setdefault(key, [0.0, 0.0])
        a[0] += float(num); a[1] += float(den)

    def get(self, key):
        a = self.s[key]
        return a[0] / max(a[1], 1e-300)


def table(acc, meths, fields, pre="relL1"):
    out = {}
    for m in meths:
        row = {f: 100 * acc.get((pre, m, f)) for f in fields if (pre, m, f) in acc.s}
        if row:
            row["mean"] = float(np.mean(list(row.values())))
            out[m] = row
    return out


def print_table(title, tab, fields):
    print(f"\n== {title}  (rel-L1 %, pooled)")
    print(f"{'method':34s}" + "".join(f"{f:>9s}" for f in fields) + f"{'mean':>9s}")
    for m, row in tab.items():
        print(f"{m:34s}" + "".join(f"{row.get(f, float('nan')):9.3f}" for f in fields) + f"{row['mean']:9.3f}", flush=True)


def seam_summary(acc, meths, fields):
    out = {}
    for m in meths:
        r = {}
        for f in fields:
            if ("e_edge", m, f) not in acc.s:
                continue
            r[f] = dict(seam_ratio=acc.get(("e_edge", m, f)) / acc.get(("e_in", m, f)),
                        jump_ratio=acc.get(("j_x", m, f)) / acc.get(("j_w", m, f)),
                        jump_rec_over_true=acc.get(("d_rec_x", m, f)) / acc.get(("d_true_x", m, f)))
        if r:
            r["mean"] = {k: float(np.mean([r[f][k] for f in fields if f in r])) for k in r[fields[0]]}
            out[m] = r
    return out


def print_seams(title, seam, fields):
    print(f"\n== {title}: seam metrics (field mean; ~1 = seamless)")
    print(f"{'method':34s}{'seam ratio':>12s}{'jump ratio':>12s}{'|d_rec|/|d_true| x-edge':>26s}")
    for m, r in seam.items():
        s = r["mean"]
        print(f"{m:34s}{s['seam_ratio']:12.3f}{s['jump_ratio']:12.3f}{s['jump_rec_over_true']:26.3f}", flush=True)


# ──────────────────────────────────────────────────────────────────────────────
# RiemannCurved
# ──────────────────────────────────────────────────────────────────────────────
def riemann_seams(acc, meth, f, rec, G, p=4):
    """rec, G (B, H, W) physical."""
    err = np.abs(rec - G)
    k = np.arange(G.shape[1]) % p
    edge1 = (k == 0) | (k == p - 1)
    edge = edge1[:, None] | edge1[None, :]
    acc.add(("e_edge", meth, f), err[:, edge].sum(), err[:, edge].size)
    acc.add(("e_in", meth, f), err[:, ~edge].sum(), err[:, ~edge].size)
    for ax in (1, 2):
        dr, dt = np.diff(rec, axis=ax), np.diff(G, axis=ax)
        cross = (np.arange(G.shape[ax] - 1) % p) == p - 1
        sl = (slice(None), cross, slice(None)) if ax == 1 else (slice(None), slice(None), cross)
        sw = (slice(None), ~cross, slice(None)) if ax == 1 else (slice(None), slice(None), ~cross)
        acc.add(("j_x", meth, f), np.abs(dr[sl] - dt[sl]).sum(), dr[sl].size)
        acc.add(("j_w", meth, f), np.abs(dr[sw] - dt[sw]).sum(), dr[sw].size)
        acc.add(("d_rec_x", meth, f), np.abs(dr[sl]).sum(), dr[sl].size)
        acc.add(("d_true_x", meth, f), np.abs(dt[sl]).sum(), dt[sl].size)


def eval_riemann(model, handle, args, dev, out):
    fields = list(p2d.CRP_VARS)
    p, G0 = 4, 128
    nL = G0 // p
    ov = model.dec.overlap
    knn = args.knn
    members = np.linspace(RIEMANN_TEST0, 9999, args.n_riemann).round().astype(int)
    gl = grid_leaves(nL, nL, p, 1.0 / G0)
    pos = np.broadcast_to(patch_positions(p), (nL * nL, p * p, 3))
    geo = leaves_geometry(pos, np.ones((nL * nL, p * p), bool), gl.carve, gl.centers, gl.halves, gl.levels,
                          gl.counts, gl.points, ov, knn)
    qg = geo["q_gidx"]
    print(f"[riemann] full-field graph: {nL*nL} leaves, {len(geo['e_src'])} edges, {len(geo['p_pt'])} PoU pairs "
          f"for {geo['n_q']} points ({len(geo['p_pt'])/geo['n_q']:.2f} candidates/point)", flush=True)
    acc, keep, tok_same = Acc(), {}, True
    agree = TokenAgreement()
    t0 = time.time()
    with h5py.File(RIEMANN_PATH, "r") as h:
        for f in fields:
            m_, s_ = p2d.CRP_STATS_TOKENIZE[f]
            for t in args.riemann_times:
                G = np.stack([h[f][mm, t] for mm in members]).astype(np.float32)
                Gz = (G - m_) / s_
                B = len(members)
                b = to_device(collate([with_values(geo, gl.carve, Gz[k].ravel()) for k in range(B)]), dev)
                with torch.no_grad():
                    z, mi, ai = model.tokens(b["leaf_pos"], b["leaf_val"], b["leaf_mask"], graph=b)   # graph: B3 whole-field tokens
                    if getattr(args, "token_agreement", False):   # external callers (zeroshot_slice2d) pass a bare namespace
                        add_agreement(agree, token_modes(lambda: model.tokens(b["leaf_pos"], b["leaf_val"], b["leaf_mask"],
                                                                              graph=b), dev))
                    # tokens of the original eval pipeline (eval_tok_pointclouds carve) must be identical
                    P = Gz.reshape(B, nL, p, nL, p).transpose(0, 1, 3, 2, 4).reshape(-1, p * p)
                    Pt = torch.from_numpy(P).to(dev)
                    enc0 = model.tok.encode(b["leaf_pos"], Pt, torch.ones_like(Pt, dtype=torch.bool))
                    tok_same &= bool(torch.equal(enc0["morph_idx"], mi) and torch.equal(enc0["amp_idx"], ai))
                    ctx = model.decode(z, b, chunk=args.pair_chunk).float().cpu().numpy()
                    loc = model.local(z, b).float().cpu().numpy()
                imgs = {}
                for meth, r in ((M_LOC, loc), (M_CTX, ctx)):
                    R = np.empty((B, G0 * G0), np.float32)
                    R[:, qg] = r.reshape(B, -1)
                    imgs[meth] = R.reshape(G.shape) * s_ + m_
                if handle is not None:
                    imgs[M_NAT] = native2d(handle, G, (m_, s_), wrap=run_mode(args) == "bf16")
                    if getattr(args, "conv_both", False) and run_mode(args) == "bf16":
                        with precision_mode("bf16_plain", dev):
                            imgs[M_NAT_PLAIN] = native2d(handle, G, (m_, s_), wrap=False)
                for meth, r in imgs.items():
                    acc.add(("relL1", meth, f), np.abs(r.astype(np.float64) - G).sum(), np.abs(G.astype(np.float64)).sum())
                    riemann_seams(acc, meth, f, r.astype(np.float64), G.astype(np.float64), p)
                if t == args.riemann_times[-1]:
                    keep[f] = (G[0], {k: v[0] for k, v in imgs.items()}, z[:nL * nL].clone())
    meths = [M_LOC, M_CTX] + ([M_NAT] if handle is not None else []) + ([M_NAT_PLAIN] if handle is not None and
                                                                         ("relL1", M_NAT_PLAIN, fields[0]) in acc.s else [])
    tab = table(acc, meths, fields)
    seam = seam_summary(acc, meths, fields)
    print_table(f"RiemannCurved: {len(members)} test members x t={args.riemann_times}, 32x32 tokens/field, "
                f"23.08 bits/token (all rows); precision {run_mode(args)}", tab, fields)
    print(f"   tokens bit-identical to the eval_tok_pointclouds carve: {tok_same}   ({time.time()-t0:.0f} s)")
    if agree.s:
        print("\n".join(agree.lines("context model tokens, ")), flush=True)
    print_seams("RiemannCurved", seam, fields)
    cont = riemann_continuity(model, keep, gl, geo, members[0], args, dev, out)
    render_riemann(keep, members[0], args.riemann_times[-1], out)
    return dict(table=tab, seams=seam, tokens_identical=tok_same, continuity=cont, members=members.tolist(),
                times=list(args.riemann_times), pairs_per_point=len(geo["p_pt"]) / geo["n_q"],
                token_agreement=agree.summary() or None)


def riemann_continuity(model, keep, gl, geo, member, args, dev, out, f="rho"):
    """Decode along a line x in [36, 52) px through the pixel centres of column y = 50.5 px
    (crosses the block boundaries at 40, 44, 48 px) and at x_b +/- 1e-7 px for the exact jump."""
    G, imgs, z = keep[f]
    m_, s_ = p2d.CRP_STATS_TOKENIZE[f]
    p, G0 = 4, G.shape[0]
    ov = model.dec.overlap
    y = 50.5
    xs = np.linspace(36.0, 52.0, 1601)[:-1]
    xb = np.array([40.0, 44.0, 48.0])
    eps = 1e-7
    xq = np.concatenate([xs, xb - eps, xb + eps])
    q = np.stack([xq, np.full_like(xq, y)], 1) / G0
    own = (np.floor(xq / p) * (G0 // p) + np.floor(y / p)).astype(np.int64)
    pp, pl, pu, po = pou_pairs(q, gl.centers, gl.halves, gl.levels, ov, own=own)
    bq = {k: v for k, v in geo.items() if k in ("leaf_logh", "leaf_logn", "e_src", "e_dst", "e_rel", "e_logr")}
    bq.update(p_pt=pp, p_leaf=pl, p_u=pu, p_own=po)
    bq = to_device({k: torch.from_numpy(np.asarray(v)) for k, v in bq.items()}, dev)
    bq["n_q"] = torch.tensor(len(xq))
    with torch.no_grad():
        ctx = model.decode(z, bq).float().cpu().numpy() * s_ + m_
        uo = torch.from_numpy(pu[po]).to(dev)[:, None, :]
        zl = z[torch.from_numpy(pl[po]).to(dev)]
        loc = model.tok.decode({"latent": zl}, uo)[0][:, 0].float().cpu().numpy() * s_ + m_
    n = len(xs)
    jc = np.abs(ctx[n + 3:] - ctx[n:n + 3])
    jl = np.abs(loc[n + 3:] - loc[n:n + 3])
    step = np.abs(np.diff(ctx[:n])).max()
    print(f"\n== continuity ({f}, member {member}, column y={y} px): jump at block boundaries x=40,44,48 px "
          f"(x_b +/- {eps:g} px)\n   local decoder {np.array2string(jl, precision=4)}   context decoder "
          f"{np.array2string(jc, precision=6)}   (largest context step between samples 0.01 px apart: {step:.4f})")
    fig, ax = plt.subplots(figsize=(10, 4))
    jj = int(np.floor(y))
    ax.plot(np.arange(36, 52) + 0.5, G[36:52, jj], "ko", ms=5, label=f"truth (pixel centres, column {jj})")
    ax.plot(xs, loc[:n], "-", color="tab:red", lw=1.3, label="local decoder (own leaf only)")
    ax.plot(xs, ctx[:n], "-", color="tab:blue", lw=1.6, label="context decoder (PoU)")
    for x in xb:
        ax.axvline(x, color="0.6", ls=":", lw=1)
    ax.set_xlabel("x (pixels); dotted = 4x4 leaf boundaries"); ax.set_ylabel(f"{f}")
    ax.set_title(f"RiemannCurved {f}, member {member}: decoders evaluated continuously along a line "
                 f"(jump at boundaries: local {jl.max():.3g}, context {jc.max():.2g})", fontsize=10)
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out / "riemann_continuity.png", dpi=120); plt.close(fig)
    return dict(field=f, member=int(member), y_px=y, jump_local=jl.tolist(), jump_context=jc.tolist(),
                max_step_context_0p01px=float(step))


def render_riemann(keep, member, t, out, zoom=48):
    fs = [f for f in ("rho", "u") if f in keep]
    have_nat = M_NAT in keep[fs[0]][1]
    cols_m = [M_LOC, M_CTX] + ([M_NAT] if have_nat else [])
    short = {M_LOC: "local", M_CTX: "context", M_NAT: "native 2D Phaedra"}
    nc = 1 + 2 * len(cols_m)
    fig, ax = plt.subplots(len(fs), nc, figsize=(2.9 * nc, 3.7 * len(fs)), squeeze=False)
    for i, f in enumerate(fs):
        G, imgs, _ = keep[f]
        e_loc = np.abs(imgs[M_LOC] - G)
        # zoom where the local decoder is worst (smoothed), snapped to the 4-px block grid
        from scipy.ndimage import uniform_filter
        sm = uniform_filter(e_loc, zoom // 2)
        ci, cj = np.unravel_index(np.argmax(sm), sm.shape)
        i0 = int(np.clip((ci - zoom // 2) // 4 * 4, 0, G.shape[0] - zoom))
        j0 = int(np.clip((cj - zoom // 2) // 4 * 4, 0, G.shape[1] - zoom))
        sl = (slice(i0, i0 + zoom), slice(j0, j0 + zoom))
        vmin, vmax = np.percentile(G[sl], [0.5, 99.5])
        emax = float(np.percentile(e_loc[sl], 99.5))
        rel = lambda r: 100 * np.abs(r - G).sum() / np.abs(G).sum()
        panels = [(f"{f} truth  [{i0}:{i0+zoom}, {j0}:{j0+zoom}]", G, "RdBu_r", (vmin, vmax))]
        panels += [(f"{short[m]} {rel(imgs[m]):.2f}%", imgs[m], "RdBu_r", (vmin, vmax)) for m in cols_m]
        panels += [(f"|err| {short[m]}", np.abs(imgs[m] - G), "magma", (0, emax)) for m in cols_m]
        for j, (tt, im, cm, cl) in enumerate(panels):
            a = ax[i, j]
            a.imshow(im[sl].T, origin="lower", cmap=cm, vmin=cl[0], vmax=cl[1], interpolation="nearest",
                     extent=(i0, i0 + zoom, j0, j0 + zoom))
            a.set_title(tt, fontsize=9); a.set_xticks([]); a.set_yticks([])
    fig.suptitle(f"CEU RiemannCurved member {member} t={t}, zoom (4-px blocks): local / context decode the SAME "
                 "32x32 tokens x 23.08 bits; native 2D Phaedra also 32x32 x 23.08 bits.\nValue and error colour scales "
                 "shared per row; titles give the full-field rel-L1", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "riemann_zoom.png", dpi=120); plt.close(fig)


# ──────────────────────────────────────────────────────────────────────────────
# Cone
# ──────────────────────────────────────────────────────────────────────────────
def eval_cone(model, args, dev, out):
    src = make_source("cone")
    fields = list(src.fields)
    stats = field_stats(src, fields=fields)
    items = np.linspace(0, src.n_items("test") - 1, args.n_cone).round().astype(int)
    ov = model.dec.overlap
    acc, keep = Acc(), None
    agree = TokenAgreement()
    n_pts = n_tok = 0
    same_leaves = True                               # leaves == the tokenizer's training leaves
    bits = float(model.tok.bits_per_site)
    t0 = time.time()
    for k, i in enumerate(items):
        pts, vals = src.load_all("test", int(i), fields)
        P = np.asarray(pts, np.float64)
        cells = build_cells(pts, args.n_max, args.base_div)
        if k < 2 and args.base_div != args.tok_base_div:
            ct = build_cells(pts, args.n_max, args.tok_base_div)
            same_leaves &= bool(np.array_equal(cells.idx, ct.idx) and np.array_equal(cells.count, ct.count))
        pos, mask, idx = canonical(pts, cells, args.n_max)
        geo = leaves_geometry(pos, mask, idx, cells.center, cells.half, cells.depth, cells.count, P, ov, args.knn,
                              workers=args.workers)
        qg = geo["q_gidx"]
        own = np.empty(len(P), np.int64); own[qg] = geo["q_leaf"]
        # seam geometry: L-inf distance to the own box face vs the nearest-neighbour spacing
        dnn, inn = cKDTree(P).query(P, k=2)
        dnn, inn = dnn[:, 1], inn[:, 1]
        dface = cells.half[own] - np.abs(P - cells.center[own]).max(1)
        near = dface < dnn
        cross = own[inn] != own
        n_pts += len(P); n_tok += len(cells)
        for f in fields:
            mu, sd = stats[f]
            v = vals[f]
            z = ((v.astype(np.float64) - mu) / sd).astype(np.float32)
            b = to_device(collate([with_values(geo, idx, z)]), dev)
            with torch.no_grad():
                zl, _, _ = model.tokens(b["leaf_pos"], b["leaf_val"], b["leaf_mask"], graph=b)
                if getattr(args, "token_agreement", False):   # external callers (zeroshot_slice2d) pass a bare namespace
                    add_agreement(agree, token_modes(lambda: model.tokens(b["leaf_pos"], b["leaf_val"], b["leaf_mask"],
                                                                          graph=b), dev))
                res = {M_CTX: model.decode(zl, b, chunk=args.pair_chunk), M_LOC: model.local(zl, b)}
            vt = v.astype(np.float64)
            for meth, r in res.items():
                rz = np.empty(len(P), np.float64); rz[qg] = r.float().cpu().numpy()
                rec = vt + sd * (rz - z.astype(np.float64))          # as reconstruct_item
                e = np.abs(rec - vt)
                acc.add(("relL1", meth, f), e.sum(), np.abs(vt).sum())
                acc.add(("e_edge", meth, f), e[near].sum(), near.sum())
                acc.add(("e_in", meth, f), e[~near].sum(), (~near).sum())
                dr, dt = rec[inn] - rec, vt[inn] - vt
                acc.add(("j_x", meth, f), np.abs(dr - dt)[cross].sum(), cross.sum())
                acc.add(("j_w", meth, f), np.abs(dr - dt)[~cross].sum(), (~cross).sum())
                acc.add(("d_rec_x", meth, f), np.abs(dr)[cross].sum(), cross.sum())
                acc.add(("d_true_x", meth, f), np.abs(dt)[cross].sum(), cross.sum())
                if k == len(items) - 1 and f == "rho":
                    keep = keep or {"pts": P, "truth": vt}
                    keep[meth] = rec
        print(f"[cone] item {i}: {len(P):,} points, {len(cells):,} leaves, {len(geo['p_pt'])/geo['n_q']:.2f} "
              f"PoU candidates/point, {100*near.mean():.0f}% boundary points ({time.time()-t0:.0f} s)", flush=True)
    meths = [M_LOC, M_CTX]
    tab = table(acc, meths, fields)
    seam = seam_summary(acc, meths, fields)
    print_table(f"Cone: {len(items)} test items, {n_pts/len(items):,.0f} points/item, n_max {args.n_max}, "
                f"base_div {args.base_div:g}, {n_tok/len(items):,.0f} tokens/item, {bits*n_tok/n_pts:.2f} bits/point "
                f"(both rows); precision {run_mode(args)}", tab, fields)
    if agree.s:
        print("\n".join(agree.lines("context model tokens, ")), flush=True)
    print(f"   leaves identical to the tokenizer's training leaves (n_max {args.n_max}, base_div "
          f"{args.tok_base_div:g}): {same_leaves}" + ("" if args.base_div != args.tok_base_div else " (same setting)"))
    if not same_leaves:
        print("   WARNING: context-decoder leaves differ from the tokenizer's training leaves", flush=True)
    print_seams("Cone", seam, fields)
    render_cone(keep, out, args.n_max, args.base_div)
    return dict(table=tab, seams=seam, items=items.tolist(), tokens_per_item=n_tok / len(items),
                points_per_item=n_pts / len(items), bits_per_point=bits * n_tok / n_pts, n_max=args.n_max,
                base_div=args.base_div, tok_base_div=args.tok_base_div, same_leaves_as_tokenizer=same_leaves,
                token_agreement=agree.summary() or None)


def render_cone(keep, out, n_max, base_div, w=(-1.5, 3.0, -1.5, 1.5)):
    P, v = keep["pts"], keep["truth"]
    m = (P[:, 0] > w[0] - 0.5) & (P[:, 0] < w[1] + 0.5) & (P[:, 1] > w[2] - 0.5) & (P[:, 1] < w[3] + 0.5)
    tri = mtri.Triangulation(P[m, 0], P[m, 1])
    vv = v[m]
    vmin, vmax = np.percentile(vv, [0.5, 99.5])
    rel = lambda r: 100 * np.abs(r - v).sum() / np.abs(v).sum()
    emax = float(np.percentile(np.abs(keep[M_LOC][m] - vv), 99.5))
    panels = [("truth (rho)", vv, "RdBu_r", (vmin, vmax)),
              (f"local {rel(keep[M_LOC]):.3f}%", keep[M_LOC][m], "RdBu_r", (vmin, vmax)),
              (f"context {rel(keep[M_CTX]):.3f}%", keep[M_CTX][m], "RdBu_r", (vmin, vmax)),
              ("|err| local", np.abs(keep[M_LOC][m] - vv), "magma", (0, emax)),
              ("|err| context", np.abs(keep[M_CTX][m] - vv), "magma", (0, emax))]
    fig, ax = plt.subplots(1, 5, figsize=(25, 4.6))
    for a, (tt, arr, cm, cl) in zip(ax, panels):
        a.tripcolor(tri, arr, cmap=cm, vmin=cl[0], vmax=cl[1], shading="gouraud")
        a.set_xlim(w[0], w[1]); a.set_ylim(w[2], w[3]); a.set_aspect("equal")
        a.set_xticks([]); a.set_yticks([]); a.set_title(tt, fontsize=11)
    fig.suptitle(f"CEU Cone near body, last evaluated test item, same tokens (n_max {n_max}, base_div {base_div:g}) -- "
                 "value and error scales shared (whole-item rel-L1 in titles)", fontsize=12)
    fig.tight_layout(); fig.savefig(out / "cone_nearbody.png", dpi=110); plt.close(fig)


def resolve_cone_leaves(args, cfg):
    """n_max / base_div = what the context decoder was trained with (its checkpoint); CLI
    values must agree. Its n_max must equal the tokenizer's training n_max (else the leaves,
    hence the tokens and the bit rate, are not the tokenizer's)."""
    ca = cfg["args"]
    for k in ("n_max", "base_div"):
        given, trained = getattr(args, k), ca.get(k)
        if trained is None:
            raise SystemExit(f"checkpoint records no {k}")
        if given is not None and given != trained:
            raise SystemExit(f"--{k.replace('_', '-')} {given} != {trained} used to train the context decoder")
        setattr(args, k, type(trained)(trained))
    tl = cfg.get("tok_leaf")
    if tl is None:                                   # checkpoints written before tok_leaf was recorded
        tcfg = Path(ca["init_tok"]).with_name("config.json")
        _, n, bd = tokenizer_leaf_setting(json.loads(tcfg.read_text())) if tcfg.exists() else (None, None, None)
        tl = {"n_max": n, "base_div": bd}
    if tl["n_max"] is None:
        raise SystemExit("cannot determine the tokenizer's training n_max")
    if tl["n_max"] != args.n_max:
        raise SystemExit(f"context decoder trained on n_max {args.n_max} leaves but the tokenizer on n_max {tl['n_max']}")
    args.tok_base_div = float(tl["base_div"])
    print(f"[cone] leaves n_max {args.n_max}, base_div {args.base_div:g} (tokenizer trained with n_max {tl['n_max']}, "
          f"base_div {tl['base_div']:g})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--riemann-ckpt"); ap.add_argument("--cone-ckpt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-riemann", type=int, default=16)
    ap.add_argument("--riemann-times", type=int, nargs="+", default=[10, 20])
    ap.add_argument("--n-cone", type=int, default=8)
    ap.add_argument("--n-max", type=int, default=None, help="cone: default = the checkpoint's (must match if given)")
    ap.add_argument("--base-div", type=float, default=None, help="cone: default = the checkpoint's (must match if given)")
    ap.add_argument("--knn", type=int, default=None, help="default: the checkpoint's")
    ap.add_argument("--pair-chunk", type=int, default=262144)
    ap.add_argument("--enc-pairs", type=int, default=ENC_PAIR_BUDGET,
                    help="encoder chunk budget in point pairs (count-sorted, trimmed leaves; see encode_leaves)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-native", action="store_true")
    ap.add_argument("--precision", choices=PRECISIONS, default="bf16",
                    help="bf16 (default): autocast bfloat16 with the fp32 quantizer; fp32: the original setting")
    ap.add_argument("--quant-bf16", action="store_true",
                    help="ABLATION with --precision bf16: fp32 islands off (plain autocast, the speed benchmark's bf16)")
    ap.add_argument("--token-agreement", action="store_true",
                    help="also tokenize every field at fp32 / bf16 (fp32 quantizer) / plain bf16: tokens identical to fp32")
    ap.add_argument("--conv-both", action="store_true",
                    help="at bf16: also the native 2D Phaedra row with its quantizer under plain autocast")
    args = ap.parse_args()
    if args.quant_bf16 and args.precision != "bf16":
        raise SystemExit("--quant-bf16 needs --precision bf16")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    mode = run_mode(args)
    prec = dict(mp_policy(args.precision), mode=mode, quant_bf16=bool(args.quant_bf16),
                native_2d=("fp32 (no autocast)" if mode == "fp32" else "bf16 autocast, quant_conv + FSQs in fp32 "
                           "(conv_fp32_quantizer)" if mode == "bf16" else "bf16 autocast, plain"))
    if mode == "bf16_plain":
        prec["islands"] = False
    print(f"[precision] {json.dumps(prec)}", flush=True)
    res = {}
    knn_arg = args.knn
    if args.riemann_ckpt:
        ck = torch.load(args.riemann_ckpt, map_location=dev)
        model = load_context_model(args.riemann_ckpt, dev)
        model.pair_budget = args.enc_pairs
        args.knn = knn_arg or ck["config"]["args"]["knn"]
        print(f"[riemann] context decoder {args.riemann_ckpt} (step {ck.get('step')}, overlap {model.dec.overlap}, "
              f"knn {args.knn})", flush=True)
        handle = None if args.no_native else p2d.load_phaedra2d(dev)
        with precision_mode(mode, dev):
            res["riemann"] = eval_riemann(model, handle, args, dev, out)
        res["riemann"]["ckpt"], res["riemann"]["step"] = args.riemann_ckpt, ck.get("step")
    if args.cone_ckpt:
        ck = torch.load(args.cone_ckpt, map_location=dev)
        model = load_context_model(args.cone_ckpt, dev)
        model.pair_budget = args.enc_pairs
        args.knn = knn_arg or ck["config"]["args"]["knn"]
        resolve_cone_leaves(args, ck["config"])
        print(f"[cone] context decoder {args.cone_ckpt} (step {ck.get('step')}, overlap {model.dec.overlap}, "
              f"knn {args.knn})", flush=True)
        with precision_mode(mode, dev):
            res["cone"] = eval_cone(model, args, dev, out)
        res["cone"]["ckpt"], res["cone"]["step"] = args.cone_ckpt, ck.get("step")
    name = f"context_decoder_{'_'.join(res)}.json"
    res["precision"] = prec
    (out / name).write_text(json.dumps(res, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
