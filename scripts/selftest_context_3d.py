#!/usr/bin/env python
"""CPU self-tests of the context decoder on the 3D sources (shear, tg: 3D grids with 2^3 leaves; nasa_crm: 3D
surface clouds with octree leaves). Run standalone or through
    python scripts/train_context_decoder.py --selftest --selftest-3d [--init-tok ...] --device cpu

  [3d blend]     PoU at the voxel centres: overlap 1.0 -> interior voxels have the 8 leaves around their corner as
                 candidates and a non-own weight share of ~45% (blend ACTIVE at grid points); overlap 0.5 -> exactly
                 1 candidate per voxel (the neighbours sit on their expanded boundary: blend inactive).
  [3d complete]  Grid3DRegionStream's all-placement check passes at rim 2 and FAILS at rim 1 (domain-edge / corner
                 leaves tie at distance 2); explicit, vectorised comparison over many crop placements: every scored
                 leaf's kNN set and every scored voxel's PoU candidate set equal the whole volume's. NASA-CRM: 40 random
                 windows of a train item, same comparison (as the Cone test).
  [3d window]    TG: decode of a crop window == decode of the whole volume on scored voxels whose 2-hop context is
                 complete, with a 1-layer mixer (exact up to fp); the 4-layer (deeper hops cut) difference is reported.
                 The TG default crop (16 = whole volume) gives the eval's graph exactly.
  [3d tokens]    whole-volume tokens (ContextTokenizer.tokens on region_patches_3d leaves) == eval_patch_gnn_ae's carve
                 + tok.encode, and the local decode == gnn_recon (TG volume; shear 32^3 sub-volume); then
                 train_context_decoder.selftest_encoder on 3D grid and CRM windows (chunking / order / layout / grads).
  [3d reduce]    overlap 0: mixer off, and mixer on at warm start (zero columns) == the local decoder; with random
                 weights a leaf's points do not move when OTHER tokens change (mixer off) and do move (mixer on);
                 the latent lies on the FSQ grid (generic in fsq_L / amp_L: TG is 5^5 x 64).
  [3d contin.]   random context weights: the jump across 3D leaf faces along x, y and z shrinks linearly with the gap
                 (overlap 1.0 and 0.5) while the local decoder's does not; CRM: across faces between octree leaves,
                 including leaves of different depth.
  [3d fwd/bwd]   3 optimiser steps on tiny real windows of each source: finite loss, mixer gradients.
"""
from __future__ import annotations

import argparse
import importlib.util as _I
import math
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ariadne.dataloader.pointcloud_patches import canonical                                         # noqa: E402
from ariadne.dataloader.region_patches import (collate, fixed_batches, knn_edges, leaves_geometry,  # noqa: E402
                                                 pou_pairs, with_values)
from ariadne.dataloader.region_patches_3d import grid_leaves_3d, patch_positions_3d, volume_geometry  # noqa: E402
from ariadne.dataloader.region_streams_3d import (Grid3DData, Grid3DRegionStream,                   # noqa: E402
                                                    PointCloudRegionStream)
from ariadne.model.patch_context_decoder import ContextDecoder, ContextTokenizer, load_tokenizer     # noqa: E402

AE = "/path/to/home/ariadne/AE"
TOKS = {"shear": f"{AE}/PatchTok_shear_p2_learned/ckpt.pt", "tg": f"{AE}/PatchTok_tg_p2_learned/ckpt.pt",
        "nasa_crm": f"{AE}/PatchTok_nasa_crm/ckpt.pt"}


def _train_module():
    sp = _I.spec_from_file_location("_tcd3", Path(__file__).with_name("train_context_decoder.py"))
    m = _I.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def dec_for(tok, overlap, **kw):
    """ContextDecoder with the train script's dec_kw for this tokenizer."""
    return ContextDecoder(z_dim=tok.nm + 1, dec_width=tok.dec.width, dec_layers=tok.dec.n_layers,
                          pe_freq=(tok.dec.pe.out_dim - 3) // 6, overlap=overlap, **kw)


def _say(tag, msg):
    print(f"[selftest 3d {tag}] {msg}", flush=True)


# ──────────────────────────────────────────────────────────────────────────────
# helpers
# ──────────────────────────────────────────────────────────────────────────────
def smooth_volume(n, seed=0, n_modes=5):
    rng = np.random.default_rng(seed)
    x = (np.arange(n) + 0.5) / n
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    return sum(rng.normal() * np.sin(2 * np.pi * (rng.integers(1, 3) * X + rng.integers(1, 3) * Y + rng.integers(1, 3) * Z)
                                     + rng.random() * 6) for _ in range(n_modes)).astype(np.float32)


def volume_batch(vol, p, overlap, knn=12):
    G = vol.shape[0]
    gl, geo = volume_geometry(vol.shape, p, 1.0 / G, overlap, knn)
    return gl, geo, collate([with_values(geo, gl.carve, vol.ravel())])


def _keys_knn(src, dst, ids, keep_dst, N):
    """Global (dst, src) keys of the edges whose dst is in keep_dst (global ids)."""
    gs, gd = ids[src], ids[dst]
    sel = np.isin(gd, keep_dst)
    return np.sort(gd[sel] * N + gs[sel])


def _keys_pou(p_pt, p_leaf, qrow, lid, keep_rows, N):
    """Global (voxel row, leaf) keys of the PoU pairs of the queries whose global row is in keep_rows."""
    r, l = qrow[p_pt], lid[p_leaf]
    sel = np.isin(r, keep_rows)
    return np.sort(r[sel] * N + l[sel])


# ──────────────────────────────────────────────────────────────────────────────
# [3d blend]
# ──────────────────────────────────────────────────────────────────────────────
def t_blend(nL=8):
    ok = True
    G = 2 * nL
    for ov in (1.0, 0.5):
        gl, geo = volume_geometry((G, G, G), 2, 1.0 / G, ov, 12)
        cnt = np.bincount(geo["p_pt"], minlength=geo["n_q"])
        u = torch.from_numpy(geo["p_u"])
        w = ((1.0 - (u / (1.0 + ov)) ** 2).clamp_min(0.0) ** 2).prod(-1).numpy()
        tot = np.bincount(geo["p_pt"], weights=w, minlength=geo["n_q"])
        own_w = np.bincount(geo["p_pt"], weights=w * geo["p_own"], minlength=geo["n_q"])
        share = 1.0 - own_w / tot
        ql = geo["q_leaf"]
        inner = ((gl.bi[ql] > 0) & (gl.bi[ql] < nL - 1) & (gl.bj[ql] > 0) & (gl.bj[ql] < nL - 1)
                 & (gl.bk[ql] > 0) & (gl.bk[ql] < nL - 1))
        hist = dict(zip(*[a.tolist() for a in np.unique(cnt, return_counts=True)]))
        _say("blend", f"overlap {ov}: candidates per voxel centre {hist} (mean {cnt.mean():.3f}); interior voxels "
                      f"{sorted(set(cnt[inner].tolist()))}; non-own weight share at interior voxels "
                      f"{share[inner].min():.3f}..{share[inner].max():.3f}")
        if ov == 1.0:
            ok &= set(cnt[inner].tolist()) == {8} and share[inner].min() > 0.3
        else:
            ok &= bool((cnt == 1).all()) and float(np.abs(share).max()) == 0.0
    return ok


# ──────────────────────────────────────────────────────────────────────────────
# [3d complete]
# ──────────────────────────────────────────────────────────────────────────────
def compare_grid_windows(st, placements):
    """Vectorised kNN-set / PoU-set comparison between windows at `placements` and the whole volume."""
    nL, p, c = st.nL, st.p, st.crop
    G = nL * p
    fgl, fgeo = volume_geometry((G,) * 3, p, st.data.dx, st.overlap, st.knn)
    Lf, Nv = len(fgl.centers), G ** 3
    f_src, f_dst = fgeo["e_src"], fgeo["e_dst"]
    f_row = fgeo["q_gidx"]                      # query index -> global voxel row
    bad_nb = bad_p = n_l = n_p = 0
    for o in placements:
        geo = st.geometry(st.edges(o))
        gid = st.global_ids(o)
        ql = np.unique(geo["q_leaf"])
        kw = _keys_knn(geo["e_src"], geo["e_dst"], gid, gid[ql], Lf)
        kf = _keys_knn(f_src, f_dst, np.arange(Lf), gid[ql], Lf)
        bad_nb += int(not np.array_equal(kw, kf)); n_l += len(ql)
        wr = geo["q_gidx"]
        ii, jj, kk = np.unravel_index(wr, (c * p,) * 3)
        grow = np.ravel_multi_index((o[0] * p + ii, o[1] * p + jj, o[2] * p + kk), (G,) * 3)
        kw = _keys_pou(geo["p_pt"], geo["p_leaf"], grow, gid, grow, Lf)
        kf = _keys_pou(fgeo["p_pt"], fgeo["p_leaf"], f_row, np.arange(Lf), grow, Lf)
        bad_p += int(not np.array_equal(kw, kf)); n_p += len(grow)
    return bad_nb, bad_p, n_l, n_p


def t_complete_grid():
    ok = True
    for src, crop, ov, n_pick in (("shear", 16, 1.0, (0, 1, 2, 8, 14, 15, 16)), ("shear", 16, 0.5, (0, 1, 9, 15, 16)),
                                  ("tg", 12, 1.0, (0, 1, 2, 3, 4)), ("tg", 16, 1.0, (0,))):
        t0 = time.time()
        st = Grid3DRegionStream(src, crop=crop, rim=2, overlap=ov, workers=2)
        pl = np.stack(np.meshgrid(*[np.asarray(n_pick)] * 3, indexing="ij"), -1).reshape(-1, 3)
        bnb, bp, nl, npnt = compare_grid_windows(st, pl)
        _say("complete", f"{src} crop {crop}^3 rim 2 overlap {ov}: all {len(st.placements())} placements complete "
                         f"(bad {st.n_bad}); explicit comparison on {len(pl)} placements ({nl:,} scored leaves, {npnt:,} "
                         f"scored voxels): windows with a kNN-set mismatch {bnb}, with a PoU-set mismatch {bp} "
                         f"({time.time() - t0:.0f} s)")
        ok &= st.n_bad == 0 and bnb == 0 and bp == 0
    for src, crop, ov in (("shear", 16, 1.0), ("tg", 12, 0.5)):
        try:
            Grid3DRegionStream(src, crop=crop, rim=1, overlap=ov, workers=2)
            _say("complete", f"{src} crop {crop} rim 1 overlap {ov}: NOT detected as incomplete (unexpected)")
            ok = False
        except ValueError as e:
            _say("complete", f"{src} crop {crop} rim 1 overlap {ov}: correctly rejected ({str(e).split(':')[1].strip()[:60]}...)")
    return ok


def t_complete_crm(tr, e, cs, n_win=40):
    c = e["cells"]; L = len(c)
    rng = np.random.default_rng(0)
    src, dst, _, _ = knn_edges(c.center, c.half, cs.knn)
    FN = tr._nbsets(src, dst, np.arange(L))
    own = np.empty(len(e["pts"]), np.int64); own[c.idx] = np.repeat(np.arange(L), c.count)
    qi, lj, _, _ = pou_pairs(e["pts"], c.center, c.half, c.depth, cs.overlap, own=own)
    FP = tr._pou_sets(qi, lj, len(e["pts"]), np.arange(L))
    bad_nb = bad_p = n_l = n_p = 0
    frac = []
    for _ in range(n_win):
        win, inner = cs.window_leaves(rng, e)
        pos, mask, idx = canonical(e["pts"], c, cs.n_max, leaves=win)
        geo = leaves_geometry(pos, mask, idx, c.center[win], c.half[win], c.depth[win], c.count[win], e["pts"],
                              cs.overlap, cs.knn, q_leaves=inner)
        WN = tr._nbsets(geo["e_src"], geo["e_dst"], win)
        bad_nb += sum(WN[int(l)] != FN[int(l)] for l in win[inner]); n_l += len(inner)
        WP = tr._pou_sets(geo["p_pt"], geo["p_leaf"], int(geo["n_q"]), win)
        bad_p += sum(WP[k] != FP[g] for k, g in enumerate(geo["q_gidx"])); n_p += int(geo["n_q"])
        frac.append(len(inner) / len(win))
    _say("complete", f"nasa_crm (n_max {cs.n_max}, base_div {cs.base_div:g}, window {cs.W}) train item {e['item']}: "
                     f"{L:,} leaves, {len(e['pts']):,} points; {n_win} windows, scored {100 * np.mean(frac):.0f}% of the "
                     f"window leaves: kNN-set mismatches {bad_nb}/{n_l} scored leaves, PoU-set mismatches {bad_p}/{n_p} points")
    return bad_nb == 0 and bad_p == 0


# ──────────────────────────────────────────────────────────────────────────────
# [3d window]: crop-window decode vs whole-volume decode (TG)
# ──────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def t_window_vs_whole(tok, vol):
    ok = True
    st = Grid3DRegionStream("tg", crop=12, rim=2, overlap=1.0, workers=2)
    G, p = vol.shape[0], 2
    fgl, fgeo, fb = volume_batch(vol, p, 1.0)
    Lf = len(fgl.centers)
    f_src, f_dst = fgeo["e_src"], fgeo["e_dst"]
    nbr = [set() for _ in range(Lf)]
    for s_, d_ in zip(f_src, f_dst):
        nbr[int(d_)].add(int(s_))
    for n_layers in (1, 4):
        torch.manual_seed(3)
        dec = dec_for(tok, 1.0, mix_layers=n_layers)
        for lin in (dec.field.lat, dec.field.film, dec.head_m[0], dec.head_s[0]):
            torch.nn.init.normal_(lin.weight, std=0.05)
        m = ContextTokenizer(tok, dec).eval()
        zf, _, _ = m.tokens(fb["leaf_pos"], fb["leaf_val"], fb["leaf_mask"])
        rf = np.empty(G ** 3, np.float32); rf[fgeo["q_gidx"]] = m.decode(zf, fb).numpy()
        worst_ex = worst_all = 0.0
        n_ex = n_all = 0
        for o in ((0, 0, 0), (2, 1, 4), (4, 4, 4), (1, 3, 0)):
            geo = st.geometry(st.edges(o))
            b = collate([st.window(vol, np.asarray(o))])
            z, _, _ = m.tokens(b["leaf_pos"], b["leaf_val"], b["leaf_mask"])
            r = m.decode(z, b).numpy()
            gid = st.global_ids(o)
            in_win = np.zeros(Lf, bool); in_win[gid] = True
            wr = geo["q_gidx"]
            ii, jj, kk = np.unravel_index(wr, (st.crop * p,) * 3)
            grow = np.ravel_multi_index((o[0] * p + ii, o[1] * p + jj, o[2] * p + kk), (G,) * 3)
            d = np.abs(r - rf[grow])
            # exact subset: every PoU candidate of the point has its whole-volume kNN neighbours in the window
            cand_ok = np.array([all(in_win[j] for j in nbr[int(gid[l])]) for l in range(len(gid))])
            pt_ok = np.ones(int(geo["n_q"]), bool)
            np.logical_and.at(pt_ok, geo["p_pt"], cand_ok[geo["p_leaf"]])
            worst_ex = max(worst_ex, float(d[pt_ok].max()) if pt_ok.any() else 0.0)
            worst_all = max(worst_all, float(d.max()))
            n_ex += int(pt_ok.sum()); n_all += len(d)
        _say("window", f"TG crop 12 rim 2 overlap 1.0, {n_layers}-layer mixer (random weights): window vs whole-volume "
                       f"decode, max|diff| on the {n_ex:,}/{n_all:,} scored voxels with complete 2-hop context "
                       f"{worst_ex:.2e}, on all scored voxels {worst_all:.2e} (z units)")
        if n_layers == 1:
            ok &= worst_ex < 1e-5 and n_ex > 0.5 * n_all
    # crop = the whole volume: the stream's window IS the eval geometry
    st16 = Grid3DRegionStream("tg", crop=16, rim=2, overlap=1.0, workers=2)
    w = st16.window(vol, np.zeros(3, np.int64))
    same = all(np.array_equal(np.asarray(w[k]), np.asarray(v)) for k, v in with_values(fgeo, fgl.carve, vol.ravel()).items())
    _say("window", f"TG crop 16 (default) window == the whole-volume eval geometry and values, array by array: {same}")
    return ok and same


# ──────────────────────────────────────────────────────────────────────────────
# [3d tokens]
# ──────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def t_tokens_whole(tok, vol, name):
    from scripts.eval_patch_gnn_ae import carve, gnn_recon
    from ariadne.dataloader.synthetic_fields import grid_cell_centers
    p = 2
    gl, geo, b = volume_batch(vol, p, 1.0)
    m = ContextTokenizer(tok, dec_for(tok, 1.0)).eval()
    z, mi, ai = m.tokens(b["leaf_pos"], b["leaf_val"], b["leaf_mask"])
    P, _ = carve(vol, p)
    v = torch.from_numpy(P)
    pos = grid_cell_centers(p).unsqueeze(0).expand(len(v), -1, -1)
    enc = tok.encode(pos, v, torch.ones_like(v, dtype=torch.bool))
    same = torch.equal(enc["morph_idx"], mi) and torch.equal(enc["amp_idx"], ai)
    loc = np.empty(vol.size, np.float32); loc[geo["q_gidx"]] = m.local(z, b).numpy()
    ref = gnn_recon(tok, vol, p, torch.device("cpu"))
    d = float(np.abs(loc.reshape(vol.shape) - ref).max())
    _say("tokens", f"{name} {vol.shape[0]}^3 volume ({len(v):,} leaves): ContextTokenizer.tokens == eval_patch_gnn_ae carve + "
                   f"tok.encode: {same}; local decode vs gnn_recon max|diff| {d:.1e}")
    return same and d < 1e-5


# ──────────────────────────────────────────────────────────────────────────────
# [3d reduce]
# ──────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def t_reduce(tok, b, name):
    ok = True
    dec = dec_for(tok, 0.0); dec.warm_start(tok)
    m = ContextTokenizer(tok, dec).eval()
    z, _, _ = m.tokens(b["leaf_pos"], b["leaf_val"], b["leaf_mask"])
    loc = m.local(z, b)
    rec_tok = tok(b["leaf_pos"], b["leaf_val"], b["leaf_mask"])[0][b["q_leaf"], b["q_slot"]]
    d_tok = (loc - rec_tok).abs().max().item()
    d0 = (m.decode(z, b, use_mixer=False) - loc).abs().max().item()
    d1 = (m.decode(z, b, use_mixer=True) - loc).abs().max().item()
    own_only = int(b["p_own"].sum()) == len(b["p_own"])
    _say("reduce", f"{name}: overlap 0 -> {len(b['p_own']):,} pairs for {int(b['n_q']):,} points (own only: {own_only}); "
                   f"local path == tokenizer forward {d_tok:.1e}; warm start mixer OFF == local {d0:.1e}; mixer ON (zero "
                   f"cols) == local {d1:.1e}")
    ok &= d_tok < 1e-5 and d0 < 1e-5 and d1 < 1e-5 and own_only
    torch.manual_seed(1)
    dr = dec_for(tok, 0.0)
    torch.nn.init.normal_(dr.field.film.weight, std=0.05)
    mr = ContextTokenizer(tok, dr).eval()
    l0 = int(b["q_leaf"][0])                                           # a scored leaf
    z2 = z.roll(1, 0); z2[l0] = z[l0]                                  # every OTHER leaf's token changes
    q0 = b["q_leaf"] == l0
    dl = (mr.decode(z2, b, use_mixer=False)[q0] - mr.decode(z, b, use_mixer=False)[q0]).abs().max().item()
    dm = (mr.decode(z2, b, use_mixer=True)[q0] - mr.decode(z, b, use_mixer=True)[q0]).abs().max().item()
    _say("reduce", f"{name}: random weights, overlap 0: leaf-{l0} points move by {dl:.1e} when the other tokens change "
                   f"(mixer on: {dm:.1e})")
    ok &= dl == 0.0 and dm > 0.0
    enc = tok.encode(b["leaf_pos"], b["leaf_val"], b["leaf_mask"])
    lat = enc["latent"].double()
    mult = torch.tensor([L // 2 for L in tok.fsq_L] + [tok.amp_L // 2], dtype=torch.float64)
    q = lat * mult
    on_grid = bool(torch.allclose(q, q.round(), atol=1e-3))
    _say("reduce", f"{name}: latent on the FSQ grid (fsq_L {tok.fsq_L}, amp_L {tok.amp_L}): {on_grid}")
    return ok and on_grid


# ──────────────────────────────────────────────────────────────────────────────
# [3d contin.]
# ──────────────────────────────────────────────────────────────────────────────
def _random_ctx(tok, ov, mix_layers=4, seed=0):
    torch.manual_seed(seed)
    dec = dec_for(tok, ov, mix_layers=mix_layers); dec.warm_start(tok)
    for lin in (dec.field.lat, dec.field.film, dec.head_m[0], dec.head_s[0]):
        torch.nn.init.normal_(lin.weight[:, dec.z_dim:], std=0.05)
    return ContextTokenizer(tok, dec).eval()


def _decode_at(m, z, b, q, centers, halves, levels, own):
    pp, pl, pu, po = pou_pairs(q, centers, halves, levels, m.dec.overlap, own=own)
    bq = dict(b, p_pt=torch.from_numpy(pp), p_leaf=torch.from_numpy(pl), p_u=torch.from_numpy(pu),
              p_own=torch.from_numpy(po), n_q=torch.tensor(len(q)))
    v = m.decode(z, bq)
    uo = torch.from_numpy(pu[po]).float()[:, None, :]
    lo = m.tok.decode({"latent": z[torch.from_numpy(pl[po])]}, uo)[0][:, 0]
    return v.numpy(), lo.numpy()


@torch.no_grad()
def t_continuity_grid(tok):
    ok = True
    nL, p = 8, 2
    G = nL * p
    vol = smooth_volume(G, seed=4)
    gl, geo, b = volume_batch(vol, p, 1.0)
    base = np.array([7.3, 6.6, 9.4])                              # voxel units, off the faces
    for ov in (1.0, 0.5):
        m = _random_ctx(tok, ov)
        z, _, _ = m.tokens(b["leaf_pos"], b["leaf_val"], b["leaf_mask"])
        rows = []
        for a in range(3):
            for dlt in (1e-2, 1e-4, 1e-6):
                qv = np.repeat(base[None], 2, 0); qv[:, a] = 8.0 + np.array([-dlt, dlt])       # face at voxel 8
                bi = np.floor(qv / p).astype(np.int64)
                own = (bi[:, 0] * nL + bi[:, 1]) * nL + bi[:, 2]
                v, lo = _decode_at(m, z, b, qv / G, gl.centers, gl.halves, gl.levels, own)
                rows.append((a, dlt, abs(v[1] - v[0]), abs(lo[1] - lo[0])))
        for a in range(3):
            r = [x for x in rows if x[0] == a]
            _say("contin.", f"grid overlap {ov}, face normal to {'xyz'[a]}: context jump at gaps 1e-2/1e-4/1e-6 vox "
                            f"{r[0][2]:.2e} / {r[1][2]:.2e} / {r[2][2]:.2e}; local {r[2][3]:.2e}")
            ok &= r[2][2] < 0.05 * r[1][2] + 1e-6 and r[2][2] < 0.01 * r[2][3]
    return ok


@torch.no_grad()
def t_continuity_crm(tok, e, cs, n_faces=200, seed=0):
    """Faces between octree leaves of the window: points just inside the own leaf / just inside the neighbour."""
    rng = np.random.default_rng(seed)
    c = e["cells"]
    win, inner = cs.window_leaves(rng, e)
    pos, mask, idx = canonical(e["pts"], c, cs.n_max, leaves=win)
    geo = leaves_geometry(pos, mask, idx, c.center[win], c.half[win], c.depth[win], c.count[win], e["pts"],
                          cs.overlap, cs.knn, q_leaves=inner)
    b = collate([with_values(geo, idx, e["z"][0])])
    cen, hal, lev = c.center[win], c.half[win], c.depth[win].astype(np.int64)
    m = _random_ctx(tok, cs.overlap)
    z, _, _ = m.tokens(b["leaf_pos"], b["leaf_val"], b["leaf_mask"])
    jc, jl, ndiff = {d: [] for d in (1e-3, 1e-7)}, [], 0
    tries = 0
    while len(jl) < n_faces and tries < 20 * n_faces:
        tries += 1
        j = int(rng.integers(len(win))); a = int(rng.integers(3)); sgn = rng.choice([-1.0, 1.0])
        x0 = cen[j] + rng.uniform(-0.8, 0.8, 3) * hal[j]
        x0[a] = cen[j][a] + sgn * hal[j]                                   # on the face of leaf j
        outside = x0.copy(); outside[a] += sgn * 1e-7 * hal[j]
        cont = np.flatnonzero((np.abs(outside - cen) <= hal[:, None]).all(1))
        cont = cont[cont != j]
        if cont.size == 0:
            continue
        k = int(cont[0])
        ndiff += int(lev[k] != lev[j])
        for dlt in (1e-3, 1e-7):
            q = np.stack([x0 - sgn * dlt * hal[j] * np.eye(3)[a], x0 + sgn * dlt * hal[j] * np.eye(3)[a]])
            v, lo = _decode_at(m, z, b, q, cen, hal, lev, np.array([j, k]))
            jc[dlt].append(abs(v[1] - v[0]))
            if dlt == 1e-7:
                jl.append(abs(lo[1] - lo[0]))
    jc = {d: np.asarray(x) for d, x in jc.items()}
    jl = np.asarray(jl)
    _say("contin.", f"nasa_crm window ({len(win)} leaves), {len(jl)} leaf faces ({ndiff} between leaves of different depth): "
                    f"context jump max at gap 1e-3 h {jc[1e-3].max():.2e}, at 1e-7 h {jc[1e-7].max():.2e}; local jump "
                    f"median {np.median(jl):.2e}, max {jl.max():.2e}")
    return len(jl) > 20 and jc[1e-7].max() < 0.01 * np.median(jl) and jc[1e-7].max() < 0.01 * jc[1e-3].max() + 1e-6


# ──────────────────────────────────────────────────────────────────────────────
# [3d fwd/bwd]
# ──────────────────────────────────────────────────────────────────────────────
def t_fwd_bwd(tok, bb, name, ov):
    ok = True
    dec = dec_for(tok, ov); dec.warm_start(tok)
    m = ContextTokenizer(tok, dec).train()
    opt = torch.optim.AdamW(dec.parameters(), lr=1e-3)
    gm = 0.0
    for it in range(3):
        out = m(bb)
        loss = (out - bb["q_val"]).abs().mean()
        opt.zero_grad(); loss.backward()
        gm = sum(p.grad.abs().sum().item() for p in dec.mixer.parameters() if p.grad is not None)
        gf = all(torch.isfinite(p.grad).all() for p in dec.parameters() if p.grad is not None)
        opt.step()
        _say("fwd/bwd", f"{name}: L={len(bb['leaf_logh'])} leaves, E={len(bb['e_src'])}, P={len(bb['p_pt'])} pairs, "
                        f"Q={int(bb['n_q'])} pts | it {it} loss {loss.item():.4f} |grad mixer| {gm:.3e} finite {gf}")
        ok &= bool(gf) and math.isfinite(loss.item())
    return ok and (gm > 0)


# ──────────────────────────────────────────────────────────────────────────────
def selftest_3d(args=None, skip=()):
    """skip: test groups to leave out in standalone runs ('complete', 'window', 'tokens', 'crm')."""
    if args is not None and not getattr(args, "selftest_3d", True):
        return True
    t00 = time.time()
    torch.manual_seed(0)
    tr = _train_module()
    toks = {k: load_tokenizer(v, torch.device("cpu")) for k, v in TOKS.items()}
    res = {}
    res["blend"] = t_blend()
    if "complete" not in skip:
        res["complete grid"] = t_complete_grid()

    # real volumes
    vols = {}
    for src, (m_, t_) in (("shear", (3577, 4)), ("tg", (9820, 50))):
        d = Grid3DData(src)
        with h5py.File(d.path, "r") as h:
            vols[src] = d.read(h, m_, t_)[0]                          # u, z-scored
    if "window" not in skip:
        res["window vs whole"] = t_window_vs_whole(toks["tg"], vols["tg"])
    if "tokens" not in skip:
        res["tokens tg"] = t_tokens_whole(toks["tg"], vols["tg"], "tg (member 9820 t 50, u)")
        res["tokens shear"] = t_tokens_whole(toks["shear"], np.ascontiguousarray(vols["shear"][16:48, 16:48, 16:48]),
                                             "shear (member 3577 t 4, u, centre 32^3)")

    # windows of every source
    sh = Grid3DRegionStream("shear", split="train", batch=2, crop=8, rim=2, overlap=1.0, vols_per_read=1,
                            batches_per_read=1, check=False)
    tg = Grid3DRegionStream("tg", split="train", batch=2, crop=8, rim=2, overlap=1.0, vols_per_read=1,
                            batches_per_read=1, check=False)
    cs = PointCloudRegionStream("nasa_crm", split="train", batch=2, window=128, pool_items=1)
    rng = np.random.default_rng(0)
    t0 = time.time()
    e = cs.entry(rng, 5)
    _say("data", f"nasa_crm train item 5: {len(e['pts']):,} points, {len(e['cells']):,} leaves, context needs built "
                 f"({time.time() - t0:.0f} s)")
    if "complete" not in skip:
        res["complete crm"] = t_complete_crm(tr, e, PointCloudRegionStream("nasa_crm", split="train", batch=1,
                                                                           window=256, pool_items=1))
    b_sh, b_tg = fixed_batches(sh, 1)[0], fixed_batches(tg, 1)[0]
    b_crm = collate([cs.window(rng, e, 0), cs.window(rng, e, 0)])
    if "tokens" not in skip:
        res["encoder"] = tr.selftest_encoder(toks["shear"], [("shear window", b_sh)]) \
            & tr.selftest_encoder(toks["tg"], [("tg window", b_tg)]) \
            & tr.selftest_encoder(toks["nasa_crm"], [("nasa_crm window", b_crm)])
    for name, key, bb in (("shear", "shear", b_sh), ("tg", "tg", b_tg), ("nasa_crm", "nasa_crm", b_crm)):
        # overlap-0 geometry of the same leaves for the reduction test
        if key == "nasa_crm":
            c = e["cells"]
            win, inner = cs.window_leaves(np.random.default_rng(1), e)
            pos, mask, idx = canonical(e["pts"], c, cs.n_max, leaves=win)
            g0 = leaves_geometry(pos, mask, idx, c.center[win], c.half[win], c.depth[win], c.count[win], e["pts"],
                                 0.0, cs.knn, q_leaves=inner)
            b0 = collate([with_values(g0, idx, e["z"][0])])
        else:
            st0 = Grid3DRegionStream(key, split="train", batch=1, crop=8, rim=2, overlap=0.0, check=False)
            b0 = collate([st0.window(vols[key], np.array([1, 2, 3]))])
        res[f"reduce {name}"] = t_reduce(toks[key], b0, name)
    res["continuity grid"] = t_continuity_grid(toks["shear"])
    res["continuity crm"] = t_continuity_crm(toks["nasa_crm"], e, cs)
    res["fwd/bwd"] = (t_fwd_bwd(toks["shear"], b_sh, "shear crop 8, overlap 1.0", 1.0)
                      & t_fwd_bwd(toks["tg"], b_tg, "tg crop 8, overlap 1.0", 1.0)
                      & t_fwd_bwd(toks["nasa_crm"], b_crm, "nasa_crm window 128, overlap 0.5", 0.5))
    for p_ in toks["shear"].parameters():
        p_.requires_grad_(False)
    ok = all(bool(v) for v in res.values())
    print("[selftest 3d] " + ", ".join(f"{k}: {'ok' if v else 'FAIL'}" for k, v in res.items()), flush=True)
    print(f"[selftest 3d] {'ALL PASSED' if ok else 'FAILED'} ({time.time() - t00:.0f} s)", flush=True)
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip", nargs="*", default=[], choices=["complete", "window", "tokens"],
                    help="leave out slow test groups (standalone iteration only)")
    a = ap.parse_args()
    torch.set_num_threads(2)
    raise SystemExit(0 if selftest_3d(skip=tuple(a.skip)) else 1)
