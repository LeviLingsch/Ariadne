#!/usr/bin/env python
"""CPU self-tests of the joint trainer (JOINT_TRAINER_DESIGN.md section 12). Run on a compute node (one job):

  python scripts/joint/selftest_joint.py --root $SCRATCH/ariadne/joint_cache --work $SCRATCH/.../selftest_work [--only T2,T5]

  T1 switch    at the phase switch the model equals the phase-A tokenizer: tokens bit-identical (zero-init encoder
               context), context decode == local decoder at overlap 0 (riemann2d) and on 2^3 grids at overlap 0.5 (tg3d).
  T2 windows   window exactness per data type with RANDOM weights and an ACTIVE encoder context (float64): for every
               scored leaf, the window's pre-quantisation code and token of each of its needs (own, 1-hop kNN
               neighbours, PoU candidates) equal the whole-item ones; its kNN in-edges and its points' PoU candidate
               sets / u equal the whole item's; non-vacuous: every window leaf the filter dropped has a need that is
               missing or whose code differs. riemann2d / tg3d (whole field / volume == the eval geometry), shear3d
               crop 20 / rim 3 at 7 placements, cone2d + nasa_crm n16/32/64, team7_cc phases 0-7, waverider n16/32/64.
  T3 transform x -> y -> x on real train values of all 13 transformed fields; untransformed fields == normalize.
  T4 mixture   100k draws: dataset / field / static shares within 1 % of the targets, pool draws uniform over
               (item, field) components with the per-dataset pool refresh, no invalid pair drawn (all 19 training
               datasets); REALISED LOSS WEIGHTS: the real TypeStream.micro_batch packer with stub windows sized like
               the measured items + the trainer's WindowNorm denominator give every dataset (and 3D crop placement
               class) its target loss weight within 0.01; teeth: the old batch-local window mean misses by > 0.03.
  T5 precision under (CPU) bf16 autocast: the whole encoder-context layer, the encoder head, the FSQs, the stat heads
               run in fp32; every index_add_ accumulates in fp32; the GNN body / decoder mixer run in bf16 (teeth).
  T6 metric    eval_joint's rel-L1 of an item == a direct numpy computation from the raw float32 test shard.
  T7 tokens    one token per leaf per field (grid2d 1,024, 64^3 32,768, 32^3 4,096, points = cache leaves) at
               log2(8640 * 1024) = 23.0768 bits, indices in range, latents on the FSQ grid.
  T8 no leak   training draws (all 19 datasets) and TypeStream micro-batches only hold train-split items whose members
               are in the manifest's train split and in neither val nor test; held-out datasets are refused.
  T9 report    eval_joint on a random-init checkpoint writes files that scripts/joint/results_report.py accepts
               (run on a scratch copy of the sources with unified.eval_dir -> the scratch eval dir).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import h5py
import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[2]                     # the code snapshot when run from one
LIVE_REPO = Path(os.environ.get("ARIADNE_LIVE", "."))   # results_report + its sources
sys.path.insert(0, str(REPO))

from ariadne.dataloader.region_patches import knn_edges                                   # noqa: E402
from ariadne.joint.format import JointDataset                                             # noqa: E402
from ariadne.joint.mixture import (POINT_TYPES, TYPES, DatasetSource, StreamConfig, TypeStream,  # noqa: E402
                                     WindowNorm, build_sources, prepare)
import ariadne.joint.mixture as mixture_mod                                              # noqa: E402
from ariadne.joint.model import JointTokenizer, bits_per_token                            # noqa: E402
from ariadne.joint.registry import load_registry                                          # noqa: E402
from ariadne.joint.transforms import FieldCodec                                           # noqa: E402
from ariadne.joint.windows import (Grid2DBuilder, PointItem, collate_windows, grid3d_builder,  # noqa: E402
                                     point_window)
from ariadne.model import mixed_precision as mp                                           # noqa: E402

RESULTS = {}


def say(tag, ok, msg):
    print(f"[selftest {tag}] {'ok  ' if ok else 'FAIL'} {msg}", flush=True)
    RESULTS.setdefault(tag, []).append(bool(ok))
    return bool(ok)


def small_model(dtype=torch.float64, overlap=0.5, active_ctx=True, seed=0):
    torch.manual_seed(seed)
    m = JointTokenizer(tok_kw=dict(d=16, dec_width=32), enc_ctx_kw=dict(d=32),
                       dec_kw=dict(mix_d=32, dec_width=32, overlap=overlap))
    if active_ctx:
        with torch.no_grad():
            torch.nn.init.normal_(m.enc_ctx.mixer.out[-1].weight, std=0.3)
            torch.nn.init.normal_(m.enc_ctx.mixer.out[-1].bias, std=0.1)
    m.phase = "B"
    return m.to(dtype).eval()


def batch_of(ws, dtype=torch.float64):
    b = prepare(collate_windows(ws), "cpu")
    for k, v in list(b.items()):
        if torch.is_tensor(v) and v.is_floating_point():
            b[k] = v.to(dtype)
    return b


@torch.no_grad()
def toks(model, b, pair_budget=1 << 18):
    return model.tokens(b, use_ctx=True, grad=False, pair_budget=pair_budget)


# ──────────────────────────────────────────────────────────────────────────────
# T1
# ──────────────────────────────────────────────────────────────────────────────
def t1_switch(root):
    ok = True
    reg = load_registry()
    rng = np.random.default_rng(1)
    for name, ov in (("riemann2d", 0.0), ("tg3d", 0.5)):
        src = DatasetSource(name, root, "train", reg[name]["type"], StreamConfig(overlap=ov), strict=True)
        w = src.grid_window(rng)
        torch.manual_seed(3)
        m = JointTokenizer(dec_kw=dict(overlap=ov)).eval()                 # phase A, real widths, fp32
        b = batch_of([w], torch.float32)
        with torch.no_grad():
            tA = m.tokens(b, use_ctx=False)
            rec, _, _ = m.decode_local(tA["z"], b["leaf_pos"])
            loc = rec[b["q_leaf"], b["q_slot"]]
            m.switch_to_phase_b()
            tB = m.tokens(b, use_ctx=True)
            ctx, _ = m.decode_ctx(tB["z"], b)
        same = torch.equal(tA["morph_idx"], tB["morph_idx"]) and torch.equal(tA["amp_idx"], tB["amp_idx"]) \
            and torch.equal(tA["z"], tB["z"])
        d = float((ctx - loc).abs().max())
        own_only = bool(b["p_own"].all())
        ok &= say("T1", same, f"{name}: tokens after the switch bit-identical to phase A ({len(tA['z'])} leaves)")
        ok &= say("T1", d < 1e-5 and own_only, f"{name} (overlap {ov}, PoU own-only {own_only}): context decode == local "
                  f"decoder at the switch, max|diff| {d:.2e}")
        frozen = all(not p.requires_grad for p in m.tok.dec.parameters())
        ok &= say("T1", frozen, f"{name}: local decoder frozen in phase B")
    return ok


# ──────────────────────────────────────────────────────────────────────────────
# T2 window exactness
# ──────────────────────────────────────────────────────────────────────────────
def _csr_sets(src, dst, n):
    order = np.lexsort((src, dst))
    s, d = src[order], dst[order]
    ptr = np.searchsorted(d, np.arange(n + 1))
    return ptr, s


def compare_window(tag, m, zw, zf, needs_of_scored, dropped_needs, win_ids, knn_w, knn_f, pou_w, pou_f, dec_diff=None):
    """zw (Lw, 9) window zpre, zf (Lf, 9) whole-item zpre; needs_of_scored: list of (local leaf, need ITEM ids);
    win_ids (Lw,) item id per window leaf; knn_* / pou_* mismatch counters precomputed by the caller."""
    gmap = np.full(len(zf["zpre"]), -1, np.int64)
    gmap[win_ids] = np.arange(len(win_ids))
    bad_tok = bad_code = n_need = 0
    zwn, zfn = zw["zpre"].numpy(), zf["zpre"].numpy()
    mw, aw = zw["morph_idx"].numpy(), zw["amp_idx"].numpy()
    mf, af = zf["morph_idx"].numpy(), zf["amp_idx"].numpy()
    for _, need in needs_of_scored:
        loc = gmap[need]
        if (loc < 0).any():
            bad_code += int((loc < 0).sum()); n_need += len(need)
            continue
        dz = np.abs(zwn[loc] - zfn[need]).max(1)
        bad_code += int((dz > 1e-10).sum())
        bad_tok += int(((mw[loc] != mf[need]) | (aw[loc] != af[need])).sum())
        n_need += len(need)
    conf = 0
    for need in dropped_needs:
        loc = gmap[need]
        if (loc < 0).any():
            conf += 1
            continue
        if np.abs(zwn[loc] - zfn[need]).max() > 1e-9:
            conf += 1
    nd = len(dropped_needs)
    ok = say("T2", bad_code == 0 and bad_tok == 0 and n_need > 0,
             f"{tag}: {len(needs_of_scored)} scored leaves, {n_need} needs: inexact codes {bad_code}, differing tokens "
             f"{bad_tok}; kNN-set mismatches {knn_w}/{knn_f}; PoU mismatches {pou_w}/{pou_f}"
             + ("" if dec_diff is None else f"; scored-point decode max|window - whole| {dec_diff:.2e} (mixer hops 2-4 "
                                             "truncated, expected small)"))
    ok &= say("T2", knn_w == 0 and pou_w == 0, f"{tag}: decoder inputs of scored leaves / points identical")
    if nd:
        ok &= say("T2", conf >= 0.999 * nd, f"{tag}: non-vacuous: {conf}/{nd} dropped window leaves have a missing or "
                  "inexact need")
    return ok


def point_case(tag, m, src, item, fi, n_max, phase, n_windows, rng, target=None):
    ok = True
    lv = item.leaves(n_max, phase)
    wf = point_window(item, fi, n_max, phase, np.inf, whole=True, meta=dict(ds=src.name, field="f"))
    bf = batch_of([wf])
    zf = toks(m, bf)
    with torch.no_grad():
        of, _ = m.decode_ctx(zf["z"], bf)
    pos_f = np.full(item.n_points, -1, np.int64)
    qgf = np.asarray(wf["_meta"]["leaf_ids"])            # whole: arange
    # whole-item q order: leaf-major over all leaves; map point row -> position
    geo_q = bf["q_leaf"].numpy(), bf["q_slot"].numpy()
    # rebuild the q_gidx of the whole window from canonical idx: leaf slots -> point rows
    from ariadne.dataloader.pointcloud_patches import canonical
    _, _, idx_f = canonical(item.pts, lv["cells"], n_max, leaves=np.arange(len(lv["count"])))
    q_gidx_f = idx_f[geo_q[0], geo_q[1]]
    pos_f[q_gidx_f] = np.arange(len(q_gidx_f))
    ip = lv["ip"]
    need_ptr, need = lv["need_ptr"], lv["need"]
    esrc, edst = lv["src"], lv["dst"]
    eptr = np.searchsorted(edst, np.arange(len(lv["count"]) + 1))
    for k in range(n_windows):
        w = point_window(item, fi, n_max, phase, target or src.target_points(), rng=rng, meta=dict(ds=src.name, field="f"))
        win = np.asarray(w["_meta"]["leaf_ids"])
        bw = batch_of([w])
        zw = toks(m, bw)
        with torch.no_grad():
            ow, _ = m.decode_ctx(zw["z"], bw)
        scored = np.flatnonzero(w["leaf_scored"])
        needs_s = [(l, need[need_ptr[win[l]]:need_ptr[win[l] + 1]]) for l in scored]
        in_win = np.zeros(len(lv["count"]), bool); in_win[win] = True
        dropped = np.flatnonzero(~w["leaf_scored"])
        dneeds = [need[need_ptr[win[l]]:need_ptr[win[l] + 1]] for l in dropped]
        # kNN in-edge sets of scored leaves
        es, ed = bw["e_src"].numpy(), bw["e_dst"].numpy()
        wp, ws_ = _csr_sets(es, ed, len(win))
        knn_bad = 0
        for l in scored:
            a = set(win[ws_[wp[l]:wp[l + 1]]].tolist())
            g = set(esrc[eptr[win[l]]:eptr[win[l] + 1]].tolist())
            knn_bad += int(a != g)
        # PoU candidate sets / u of scored points
        pp, pl = bw["p_pt"].numpy(), bw["p_leaf"].numpy()
        pu = bw["p_u"].numpy()
        qleaf, qslot = bw["q_leaf"].numpy(), bw["q_slot"].numpy()
        _, _, idx_w = canonical(item.pts, lv["cells"], n_max, leaves=win)
        q_gidx_w = idx_w[qleaf, qslot]
        pptr = np.searchsorted(pp, np.arange(len(q_gidx_w) + 1))
        pou_bad = 0
        sel_pts = np.linspace(0, len(q_gidx_w) - 1, min(4000, len(q_gidx_w))).astype(int)
        for qi in sel_pts:
            gi = q_gidx_w[qi]
            a = win[pl[pptr[qi]:pptr[qi + 1]]]
            g = ip.leaf[ip.ptr[gi]:ip.ptr[gi + 1]]
            if not np.array_equal(np.sort(a), np.sort(g)):
                pou_bad += 1
                continue
            c, h = lv["center"][a], lv["half"][a]
            u = (item.pts[gi][None] - c) / h[:, None]
            pou_bad += int(np.abs(pu[pptr[qi]:pptr[qi + 1], :u.shape[1]] - u).max() > 1e-6)
        dd = float((ow.numpy() - of.numpy()[pos_f[q_gidx_w]]).__abs__().max())
        ok &= compare_window(f"{tag} window {k} ({len(win)} leaves, {len(scored)} scored, whole={w['_meta']['whole']})",
                             m, zw, zf, needs_s, dneeds, win, knn_bad, len(scored), pou_bad, len(sel_pts), dec_diff=dd)
    return ok


def t2_windows(root, quick=False):
    ok = True
    reg = load_registry()
    rng = np.random.default_rng(7)
    m = small_model()
    cfg = StreamConfig()
    # grid2d / tg3d: the training window IS the evaluation geometry
    for name in ("riemann2d", "tg3d"):
        src = DatasetSource(name, root, "train", reg[name]["type"], cfg, strict=True)
        w = src.grid_window(rng)
        ev = Grid2DBuilder(src.ds.grid_shape) if src.dim == 2 else grid3d_builder(src.ds.grid_shape, 2, crop=10 ** 6,
                                                                                   rim=0, enc_hops=0)
        geo_e = ev.geo
        same = all(np.array_equal(np.asarray(w[k]), np.asarray(geo_e[k])) for k in
                   ("leaf_pos", "e_src", "e_dst", "e_rel", "p_pt", "p_leaf", "p_u", "q_leaf", "q_slot"))
        ok &= say("T2", same and bool(w["leaf_scored"].all()),
                  f"{name}: training window == whole-item evaluation geometry ({len(w['leaf_logh'])} leaves, all scored)")
    # shear3d crops
    src = DatasetSource("shear3d", root, "train", "grid3d", cfg, strict=True)
    bld = src.builder
    cr = bld.crop
    ci = cr.check_info
    say("T2", ci["bad_after_filter"] == 0, f"shear3d crop {ci['crop']}/rim {ci['rim']}: filter over {ci['placements']} "
        f"placements, dropped {ci['dropped']} ({100 * ci['dropped_frac']:.3f}%), inexact after filter 0")
    comp = src.draw_component(rng)
    vol, meta = src.grid_field(comp)
    full = grid3d_builder(src.ds.grid_shape, 2, crop=10 ** 6, rim=0, enc_hops=0)
    wf = full.window(vol, dict(ds="shear3d", field="f"))
    bf = batch_of([wf])
    zf = toks(m, bf)
    with torch.no_grad():
        of, _ = m.decode_ctx(zf["z"], bf)
    ptr, need = cr.full_needs(workers=4)
    fs, fd, _, _ = knn_edges(full.gl.centers, full.gl.halves, 12)
    fptr = np.searchsorted(fd, np.arange(len(full.gl.centers) + 1))
    nL, c, p, G = cr.nL, cr.crop, cr.p, full.G
    fq = full.gl.carve[wf["q_leaf"], wf["q_slot"]]
    pos_f = np.empty(G ** 3, np.int64); pos_f[fq] = np.arange(len(fq))
    pts_f = full.gl.points
    placements = [(6, 6, 6), (0, 6, 6), (nL - c, 6, 6), (0, 0, 6), (0, nL - c, 6), (0, 0, 0), (nL - c,) * 3]
    for o in placements:
        o = np.asarray(o)
        w = bld.window(vol, dict(ds="shear3d", field="f"), origin=o)
        gid = cr.global_ids(o)
        bw = batch_of([w])
        zw = toks(m, bw)
        with torch.no_grad():
            ow, _ = m.decode_ctx(zw["z"], bw)
        scored = np.flatnonzero(w["leaf_scored"])
        needs_s = [(l, need[ptr[gid[l]]:ptr[gid[l] + 1]]) for l in scored]
        rim = cr.rim_set(cr.edges(o))
        dropped = np.flatnonzero(rim & ~w["leaf_scored"])
        dneeds = [need[ptr[gid[l]]:ptr[gid[l] + 1]] for l in dropped]
        es, ed = bw["e_src"].numpy(), bw["e_dst"].numpy()
        wp, ws_ = _csr_sets(es, ed, len(gid))
        knn_bad = sum(int(set(gid[ws_[wp[l]:wp[l + 1]]].tolist()) != set(fs[fptr[gid[l]]:fptr[gid[l] + 1]].tolist()))
                      for l in scored)
        # scored voxels: crop voxel row -> global voxel row; PoU sets
        qv = cr.gl.carve[bw["q_leaf"].numpy(), bw["q_slot"].numpy()]
        ci_, cj, ck_ = np.unravel_index(qv, (c * p,) * 3)
        gvox = ((o[0] * p + ci_) * G + (o[1] * p + cj)) * G + (o[2] * p + ck_)
        pp, pl = bw["p_pt"].numpy(), bw["p_leaf"].numpy()
        pptr = np.searchsorted(pp, np.arange(len(qv) + 1))
        fpp, fpl = bf["p_pt"].numpy(), bf["p_leaf"].numpy()
        fpptr = np.searchsorted(fpp, np.arange(len(fq) + 1))
        pou_bad = 0
        for qi in range(0, len(qv), 7):
            a = set(gid[pl[pptr[qi]:pptr[qi + 1]]].tolist())
            j = pos_f[gvox[qi]]
            g = set(fpl[fpptr[j]:fpptr[j + 1]].tolist())
            pou_bad += int(a != g)
        dd = float(np.abs(ow.numpy() - of.numpy()[pos_f[gvox]]).max())
        ok &= compare_window(f"shear3d crop at origin {o.tolist()}", m, zw, zf, needs_s, dneeds, gid, knn_bad, len(scored),
                             pou_bad, (len(qv) + 6) // 7, dec_diff=dd)
    # point types
    cases = [("cone2d", (16, 32, 64), 2), ("nasa_crm", (16, 32, 64), 1), ("waverider", (16, 32, 64), 1)]
    if quick:
        cases = [("cone2d", (32,), 1)]
    for name, nms, nw in cases:
        srcp = DatasetSource(name, root, "train", reg[name]["type"], cfg, strict=True)
        i = srcp.draw_pool_item(rng)
        item = srcp.load_item(i)
        fi = srcp.draw_field(rng, item.valid)
        for nm in nms:
            t0 = time.time()
            ok &= point_case(f"{name} item {i} n{nm}", m, srcp, item, fi, nm, 0, nw, rng)
            item.drop_leaves()
            print(f"   ({name} n{nm}: {time.time() - t0:.0f} s)", flush=True)
    # team7_cc: whole items, shared geometry, all 8 phases
    srcp = DatasetSource("team7_cc", root, "train", "volume3d", cfg, strict=True)
    item = srcp.load_item(srcp.draw_pool_item(rng))
    fi = srcp.draw_field(rng, item.valid)
    ph_ok = item.n_phases == 8
    for ph in (range(item.n_phases) if not quick else [0, 7]):
        for nm in (16, 32, 64):
            w = point_window(item, fi, nm, ph, srcp.target_points(), rng=rng, meta=dict(ds="team7_cc", field="f"))
            ph_ok &= bool(w["_meta"]["whole"]) and bool(w["leaf_scored"].all())
        ok &= point_case(f"team7_cc phase {ph} n32", m, srcp, item, fi, 32, ph, 1, rng)
    ok &= say("T2", ph_ok, f"team7_cc: {item.n_phases} tiling phases, every (phase, n_max) window is the whole item with "
              "every leaf scored")
    return ok


# ──────────────────────────────────────────────────────────────────────────────
# T3 transforms
# ──────────────────────────────────────────────────────────────────────────────
def t3_transforms(root):
    ok = True
    expect = {"ewa3d_seismic": ["velocity_E", "velocity_N", "velocity_Z"], "seq2d_squarecloud": ["s_xx", "s_xy", "s_yy"],
              "shift_crash": ["effective_plastic_strain"], "team7_cc": [f"B_{a}_{c}" for a in ("real", "imag") for c in "xyz"],
              "drivaernet": ["pressure", "wss_y"]}
    reg = load_registry()
    n_tf = 0
    for name in reg.names("all"):
        ds = JointDataset(name, root=root)
        cd = FieldCodec.from_dataset(ds)
        tf = sorted(cd.transformed())
        n_tf += len(tf)
        if tf != sorted(expect.get(name, [])):
            ok &= say("T3", False, f"{name}: transformed {tf} != design {sorted(expect.get(name, []))}")
    n_exp = sum(len(v) for v in expect.values())       # 15: the design lists 15 fields (its "13" is a miscount)
    ok &= say("T3", n_tf == n_exp, f"rule |z|max(stats split) > 100 selects {n_tf} fields = the design's list ({n_exp}; "
              "its text says 13, the list has 15), none held-out")
    for name, fields in expect.items():
        ds = JointDataset(name, root=root)
        cd = FieldCodec.from_dataset(ds)
        worst64 = worst32 = 0.0
        n = ds.n_items("train")
        for i in np.linspace(0, n - 1, 3).round().astype(int):
            it = ds.item("train", int(i))
            x = it["values"]
            xs = x if ds.kind == "points" else np.moveaxis(x.reshape(x.shape[0], -1), 0, 1)
            for fi, f in enumerate(ds.fields):
                xv = np.asarray(xs[:, fi], np.float64)
                sc = cd.records[f]["scale"]
                if f in fields:
                    y64 = cd.z_to_y(f, (xv - cd.records[f]["center"]) / sc)
                    back64 = cd.records[f]["center"] + sc * cd.y_to_z(f, y64)
                    back32 = cd.inverse(f, cd.forward(f, xv))
                    den = np.maximum(np.abs(xv), sc)
                    worst64 = max(worst64, float((np.abs(back64 - xv) / den).max()))
                    worst32 = max(worst32, float((np.abs(back32 - xv) / den).max()))
                else:
                    same = np.array_equal(cd.forward(f, xv), ds.normalize(xv[:, None], fields=[f])[:, 0])
                    if not same:
                        ok &= say("T3", False, f"{name} {f}: untransformed y != JointDataset.normalize")
        ok &= say("T3", worst64 < 1e-12 and worst32 < 1e-6,
                  f"{name} {fields}: round trip x -> y -> x max rel err {worst64:.1e} (float64 y), {worst32:.1e} "
                  "(float32 y as the model sees it); untransformed fields bit-identical to normalize")
    return ok


# ──────────────────────────────────────────────────────────────────────────────
# T4 mixture frequencies, T8 no leak
# ──────────────────────────────────────────────────────────────────────────────
def t4_t8_mixture(root, n_draw=100000):
    ok = True
    reg = load_registry()
    names = reg.names("role:train")
    cfg = StreamConfig()
    srcs = build_sources(names, reg, root, "train", cfg, strict=True, log=None, build_geometry=False)
    rng = np.random.default_rng(11)
    for t, ss in srcs.items():
        P = len(ss)
        st = TypeStream(t, ss, cfg)
        k = rng.choice(P, size=n_draw, p=st.weights)
        fr = np.bincount(k, minlength=P) / n_draw
        ok &= say("T4", np.abs(fr - 1.0 / P).max() < 0.01, f"{t}: dataset shares {np.round(fr, 4).tolist()} (target 1/{P})")
    leak = 0
    for t, ss in srcs.items():
        for s in ss:
            man = s.ds.manifest["splits"]
            tr = set(man["train"]["members"])
            other = set(man.get("val", {}).get("members", [])) | set(man.get("test", {}).get("members", []))
            if not all(p.startswith("train/") for p in s.shard_paths):
                ok &= say("T8", False, f"{s.name}: a non-train shard in the training source")
            F = len(s.fields)
            if s.kind == "grid":
                cnt = np.zeros(F + len(s.static_fields))
                bad_inv = 0
                mem = []
                for _ in range(n_draw):
                    kind, a, fi = s.draw_component(rng)
                    if kind == "dyn":
                        cnt[fi] += 1
                        bad_inv += int(not s.item_valid[a, fi])
                        mem.append(int(s.item_member[a]))
                    else:
                        cnt[F + fi] += 1
                        mem.append(int(s.st_member[a]))
                exp = np.concatenate([np.bincount(s.comp_field, minlength=F), np.bincount(s.st_field, minlength=len(s.static_fields))]) / s.n_comp
                fr = cnt / n_draw
                labels = s.fields + [f"{f} (static)" for f in s.static_fields]
                ok &= say("T4", np.abs(fr - exp).max() < 0.01 and bad_inv == 0,
                          f"{s.name}: component shares " + ", ".join(f"{l} {x:.4f}/{e:.4f}" for l, x, e in zip(labels, fr, exp))
                          + f" (drawn/target), invalid drawn {bad_inv}")
            else:
                # the pool process of TypeStream.window (no item loading)
                pool, cntf, cnti, mem, bad_inv = [], np.zeros(F), np.zeros(s.n_items), [], 0
                for _ in range(n_draw):
                    while len(pool) < cfg.pool_items:
                        pool.append([s.draw_pool_item(rng), 0])
                    j = int(rng.integers(len(pool)))
                    e = pool[j]
                    fi = s.draw_field(rng, s.item_valid[e[0]])
                    bad_inv += int(not s.item_valid[e[0], fi])
                    cntf[fi] += 1; cnti[e[0]] += 1; mem.append(int(s.item_member[e[0]]))
                    e[1] += 1
                    if e[1] >= s.refresh_limit:
                        pool.pop(j)
                exp = np.bincount(s.comp_field, minlength=F) / s.n_comp
                fr = cntf / n_draw
                # items: expected share n_valid / sum (checked on the pool-entry draws, which are iid)
                draws = np.bincount([s.draw_pool_item(rng) for _ in range(n_draw)], minlength=s.n_items) / n_draw
                ie = s.item_p
                big = np.argsort(-ie)[:min(20, s.n_items)]
                ok &= say("T4", np.abs(fr - exp).max() < 0.01 and bad_inv == 0 and np.abs(draws - ie).max() < 0.01,
                          f"{s.name} (pool refresh {s.refresh_limit}, {s.mean_points:,.0f} pts/item): field shares " + ", ".join(f"{f} {x:.4f}/{e_:.4f}" for f, x, e_ in zip(s.fields, fr, exp))
                          + f"; pool-entry draws vs n_valid-proportional target max|diff| {np.abs(draws - ie).max():.4f} "
                          f"over {s.n_items} items; invalid drawn {bad_inv}")
            mm = np.asarray(mem)
            nl = int((~np.isin(mm, list(tr))).sum() + np.isin(mm, list(other)).sum())
            leak += nl
            ok &= say("T8", nl == 0, f"{s.name}: {len(mm)} drawn components: all members in the train split, none in "
                      f"val/test ({len(tr)} train / {len(other)} val+test members)")
    # held-out refused
    try:
        build_sources(["alc2d_sin"], reg, root, "train", cfg, log=None, build_geometry=False)
        ok &= say("T8", False, "held-out alc2d_sin accepted into a training source")
    except ValueError as ex:
        ok &= say("T8", True, f"held-out dataset refused for training ({ex})")
    return ok


def t4_weights(n_mb=60000, seed=3):
    """Realised per-dataset loss weight of the REAL packer (TypeStream.micro_batch) under the trainer's WindowNorm
    denominator, with stub windows (no data) whose scored / encoded point counts follow the measured train items."""
    ok = True
    saved = mixture_mod.collate_windows
    mixture_mod.collate_windows = lambda ws: {"meta": [w["_meta"] for w in ws], "n_win": len(ws)}

    class Stub:
        def __init__(self, name, sampler):
            self.name, self.sampler = name, sampler

    class StubStream(TypeStream):
        def window(self, k, rng, n_max=None):
            sc, enc, cls = self.sources[k].sampler(rng)
            return {"_meta": dict(ds=self.sources[k].name, cls=cls, n_scored=int(sc), n_enc_points=int(enc))}

    # 64^3 crop 20 / rim 3: interior placements (11/13)^3 = 60.6% score 14^3 leaves = 21,952 points (< 24k: always
    # paired); boundary placements score more (up to 4,874 leaves)
    def crop(rng):
        if rng.random() < (11 / 13) ** 3:
            return 21952, 64000, "interior"
        return 8 * int(rng.integers(3100, 4875)), 64000, "boundary"
    const = lambda sc, enc: (lambda rng: (sc, enc, "-"))                                   # noqa: E731
    cases = {
        "mesh2d": [Stub("cone2d", const(40000, 48000)), Stub("naca2412", const(43453, 43453)),
                   Stub("seq2d_squarecloud", const(20619, 20619)), Stub("awa2d_csin", const(16431, 16431))],
        "volume3d": [Stub("team7_cc", const(13650, 13650)), Stub("team13_cc", const(23462, 23462)),
                     Stub("waverider", const(53000, 64000))],
        "grid3d": [Stub("shear3d", crop), Stub("curvedriemann3d", crop), Stub("ewa3d_seismic", crop),
                   Stub("tg3d", const(32768, 32768))],
        "grid3d_check": [Stub("shear3d", crop)],
    }
    try:
        for t, srcs in cases.items():
            st = StubStream("grid3d" if t.startswith("grid3d") else t, srcs, StreamConfig())
            st.points = False
            st._pools = {}
            rng = np.random.default_rng(seed)
            P = len(srcs)
            wn = WindowNorm()
            w_new, w_old, draws = {}, {}, {}
            for _ in range(n_mb):
                b = st.micro_batch(rng)
                n = b["n_win"]
                den = wn.denom(t, n)
                wn.update(t, n)
                for m in b["meta"]:
                    for key in (m["ds"], (m["ds"], m["cls"])):
                        w_new[key] = w_new.get(key, 0.0) + 1.0 / den
                        w_old[key] = w_old.get(key, 0.0) + 1.0 / n
                        draws[key] = draws.get(key, 0) + 1
            nd = sum(draws[s_.name] for s_ in srcs)
            dev_new = max(abs(w_new[s_.name] / n_mb - 1.0 / P) for s_ in srcs)
            dev_old = max(abs(w_old[s_.name] / n_mb - 1.0 / P) for s_ in srcs)
            msg = ", ".join(f"{s_.name} {w_new[s_.name] / n_mb:.3f} (batch-mean {w_old[s_.name] / n_mb:.3f})" for s_ in srcs)
            if P > 1:
                ok &= say("T4", dev_new < 0.01, f"{t}: realised loss weight with WindowNorm (target {1 / P:.3f}): {msg}; "
                          f"mean windows / micro-batch {wn.mean(t):.3f}")
                if t in ("mesh2d", "volume3d"):
                    ok &= say("T4", dev_old > 0.03, f"{t}: teeth: the batch-local window mean misses the target by "
                              f"{dev_old:.3f} (> 0.03)")
            # crop placement classes: realised weight share == draw share
            cls = sorted({k[1] for k in draws if isinstance(k, tuple) and k[1] != "-"})
            if cls:
                tot_w = sum(v for k, v in w_new.items() if isinstance(k, tuple) and k[1] != "-")
                tot_o = sum(v for k, v in w_old.items() if isinstance(k, tuple) and k[1] != "-")
                tot_d = sum(v for k, v in draws.items() if isinstance(k, tuple) and k[1] != "-")
                rows = []
                dmax = dold = 0.0
                for c in cls:
                    wc = sum(v for k, v in w_new.items() if isinstance(k, tuple) and k[1] == c) / tot_w
                    wo = sum(v for k, v in w_old.items() if isinstance(k, tuple) and k[1] == c) / tot_o
                    dc = sum(v for k, v in draws.items() if isinstance(k, tuple) and k[1] == c) / tot_d
                    dmax, dold = max(dmax, abs(wc - dc)), max(dold, abs(wo - dc))
                    rows.append(f"{c} {wc:.3f} (batch-mean {wo:.3f}) vs draw share {dc:.3f}")
                ok &= say("T4", dmax < 0.01, f"{t}: 3D crop placement weight shares with WindowNorm: " + ", ".join(rows))
                if t == "grid3d_check":
                    ok &= say("T4", dold > 0.03, f"{t}: teeth: batch-local mean placement bias {dold:.3f} (> 0.03)")
            del nd
    finally:
        mixture_mod.collate_windows = saved
    return ok


def t8_streams(root, n_mb=3):
    """Real micro-batches of the check-run streams: every window's item is a train item (member check)."""
    ok = True
    reg = load_registry()
    names = ["riemann2d", "shear3d", "cone2d", "nasa_crm", "team7_cc"]
    cfg = StreamConfig()
    srcs = build_sources(names, reg, root, "train", cfg, strict=True, log=None)
    rng = np.random.default_rng(5)
    for t, ss in srcs.items():
        if not ss:
            continue
        st = TypeStream(t, ss, cfg)
        st._pools = {}
        for _ in range(n_mb):
            b = st.micro_batch(rng)
            for mta in b["meta"]:
                s = ss[mta["dsi"]]
                man = s.ds.manifest["splits"]
                okm = mta["member"] in set(man["train"]["members"]) and mta["member"] not in set(man["val"]["members"]) \
                    and mta["member"] not in set(man["test"]["members"])
                ok &= okm
        say("T8", ok, f"{t}: {n_mb} real micro-batches, every window from a train member "
            f"(scored {int(b['n_q']):,}, windows {b['n_win']}, n_max {b.get('n_max')})")
    return ok


# ──────────────────────────────────────────────────────────────────────────────
# T5 precision islands
# ──────────────────────────────────────────────────────────────────────────────
def t5_precision(root):
    ok = True
    reg = load_registry()
    rng = np.random.default_rng(2)
    cfg = StreamConfig()
    wg = DatasetSource("riemann2d", root, "train", "grid2d", cfg, strict=True).grid_window(rng)
    sp = DatasetSource("team7_cc", root, "train", "volume3d", cfg, strict=True)
    it = sp.load_item(sp.draw_pool_item(rng))
    wp = sp.point_window_of(it, rng, 16)
    torch.manual_seed(0)
    m = JointTokenizer()
    m.switch_to_phase_b()
    with torch.no_grad():
        torch.nn.init.normal_(m.enc_ctx.mixer.out[-1].weight, std=0.1)
    m.train()
    for name, w in (("riemann2d", wg), ("team7_cc", wp)):
        b = prepare(collate_windows([w]), "cpu")
        rec = {}

        def hook(tag):
            def f(mod, inp, out):
                o = out[0] if isinstance(out, tuple) else out
                rec.setdefault(tag, set()).add(str(o.dtype).replace("torch.", ""))
            return f
        hs = []
        for n_, mod in m.enc_ctx.named_modules():
            if isinstance(mod, torch.nn.Linear):
                hs.append(mod.register_forward_hook(hook("enc_ctx.Linear")))
        for tag, mod in (("tok.enc.head", m.tok.enc.head),     # (FSQ overrides __call__: no hooks; latent dtype below)
                         ("tok.head_m", m.tok.head_m), ("tok.head_s", m.tok.head_s), ("dec.head_m", m.dec.head_m),
                         ("dec.head_s", m.dec.head_s), ("enc_ctx", m.enc_ctx)):
            hs.append(mod.register_forward_hook(hook(tag)))
        for n_, mod in m.dec.mixer.named_modules():
            if isinstance(mod, torch.nn.Linear):
                hs.append(mod.register_forward_hook(hook("dec.mixer.Linear")))
        for n_, mod in m.tok.enc.layers.named_modules():
            if isinstance(mod, torch.nn.Linear):
                hs.append(mod.register_forward_hook(hook("gnn_body.Linear")))
        acc = []
        orig = torch.Tensor.index_add_

        def rec_index_add(self, dim, index, source, *a, **k):
            acc.append((str(self.dtype), str(source.dtype)))
            return orig(self, dim, index, source, *a, **k)
        torch.Tensor.index_add_ = rec_index_add
        try:
            with torch.autocast("cpu", dtype=torch.bfloat16):
                tk = m.tokens(b, use_ctx=True, grad=True)
                out, _ = m.decode_ctx(tk["z"], b)
                loss = (out - b["q_val"]).abs().mean()
            loss.backward()
        finally:
            torch.Tensor.index_add_ = orig
            for h in hs:
                h.remove()
        fp32_tags = ["enc_ctx.Linear", "enc_ctx", "tok.enc.head", "tok.head_m", "tok.head_s", "dec.head_m", "dec.head_s"]
        good = all(rec.get(t) == {"float32"} for t in fp32_tags) and tk["z"].dtype == torch.float32
        rec["FSQ latent (morph + amp)"] = {str(tk["z"].dtype).replace("torch.", "")}
        fp32_tags.append("FSQ latent (morph + amp)")
        ok &= say("T5", good, f"{name}: fp32 under bf16 autocast: " + ", ".join(f"{t} {sorted(rec.get(t, []))}" for t in fp32_tags))
        teeth = rec.get("dec.mixer.Linear") == {"bfloat16"} and rec.get("gnn_body.Linear") == {"bfloat16"}
        ok &= say("T5", teeth, f"{name}: bf16 where intended (test has teeth): decoder mixer {sorted(rec.get('dec.mixer.Linear', []))}, "
                  f"GNN body {sorted(rec.get('gnn_body.Linear', []))}")
        red = {a for a, _ in acc}
        ok &= say("T5", red == {"torch.float32"} and len(acc) > 0,
                  f"{name}: {len(acc)} index_add_ calls, accumulator dtypes {sorted(red)} (sources {sorted({s for _, s in acc})})")
        with torch.no_grad():
            zref = m.tok.enc.head(tk["fc"].float())                   # outside autocast, fp32
        ok &= say("T5", tk["zpre"].dtype == torch.float32 and torch.equal(zref, tk["zpre"]) and tk["fc"].dtype == torch.float32,
                  f"{name}: pre-quantisation code fp32 and equal to the fp32 head on the fp32 encoder-context output")
        # ablation: islands off -> the encoder-context layer would run in bf16
        rec.clear()
        hs = [mod.register_forward_hook(hook("enc_ctx.Linear")) for mod in m.enc_ctx.modules() if isinstance(mod, torch.nn.Linear)]
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16), mp.fp32_islands(False):
            m.tokens(b, use_ctx=True)
        for h in hs:
            h.remove()
        ok &= say("T5", "bfloat16" in rec.get("enc_ctx.Linear", set()),
                  f"{name}: with fp32_islands(False) the encoder-context Linear layers give {sorted(rec.get('enc_ctx.Linear', []))}")
        m.zero_grad(set_to_none=True)
    return ok


# ──────────────────────────────────────────────────────────────────────────────
# T6 metric path, T7 tokens / bits
# ──────────────────────────────────────────────────────────────────────────────
def t6_t7(root, work):
    ok = True
    sys.path.insert(0, str(REPO / "scripts" / "joint"))
    import eval_joint as EJ
    reg = load_registry()
    torch.manual_seed(1)
    m = JointTokenizer()
    m.switch_to_phase_b()
    with torch.no_grad():
        torch.nn.init.normal_(m.enc_ctx.mixer.out[-1].weight, std=0.05)
    m.eval()
    ev = EJ.Evaluator(m, "cpu", "bf16", n_max=32)
    expect_tok = {"riemann2d": 1024, "shear3d": 32768, "tg3d": 4096}
    for name in ("riemann2d", "tg3d", "cone2d", "team7_cc"):
        ds = JointDataset(name, root=root)
        typ = reg[name]["type"]
        codec = FieldCodec.from_dataset(ds)
        pou = EJ.PouCache(ds, strict=True) if ds.kind == "points" else None
        i = 3
        keep = []
        acc = EJ.evaluate_set(ev, ds, codec, pou, typ, "test", [i], keep=keep)
        summ = acc.summary(typ)
        # direct numpy from the raw float32 test shard (h5py, not JointDataset)
        h, j = ds.locate("test", i)
        errs, tots = {}, {}
        with h5py.File(h.path, "r") as f:
            valid = f["valid"][j].astype(bool)
            for rec in keep:
                fi = ds.fields.index(rec["field"])
                if ds.kind == "grid":
                    raw = f["data"][j, fi].astype(np.float64).ravel()
                else:
                    a, b_ = f["val_ptr"][j], f["val_ptr"][j + 1]
                    raw = f["values"][a:b_, fi].astype(np.float64)
                xt = raw[rec["gidx"]]
                full_cover = np.array_equal(np.sort(rec["gidx"]), np.arange(len(raw)))
                errs[rec["field"]] = np.abs(rec["pred"] - xt).sum() / np.abs(xt).sum() * 100
                ok &= full_cover
        d = max(abs(errs[f] - summ["per_field_relL1"][f]) for f in errs)
        ok &= say("T6", d < 1e-9 * max(errs.values()) + 1e-12 and len(errs) == int(valid.sum()),
                  f"{name} test item {i}: eval_joint rel-L1 per field == numpy from the raw f32 shard (max|diff| {d:.1e}; "
                  f"{', '.join(f'{k} {v:.2f}%' for k, v in errs.items())}; every point decoded once)")
        # T7: one token per leaf per field
        L = acc.tokens[0]
        if ds.kind == "grid":
            exp = expect_tok[name]
        else:
            exp = ds.cache("test", i, 32, 0).n_leaves
        cu = summ["codebook_usage"]
        tot_tokens = int(sum(acc.morph))
        ok &= say("T7", L == exp and tot_tokens == L * int(valid.sum()) and cu["morph_codes_used"] <= 8640
                  and cu["amp_codes_used"] <= 1024,
                  f"{name}: {L} tokens per field (expected {exp}), {tot_tokens} tokens for {int(valid.sum())} valid fields")
    bpt = bits_per_token()
    ok &= say("T7", abs(bpt - 23.0768) < 1e-4 and abs(math.log2(8640 * 1024) - bpt) < 1e-12,
              f"bits per token {bpt:.4f} = log2(5*4*4*3*3*3*2*2 * 1024)")
    # FSQ grid / index ranges on a real window
    rng = np.random.default_rng(0)
    w = DatasetSource("riemann2d", root, "train", "grid2d", StreamConfig(), strict=True).grid_window(rng)
    b = prepare(collate_windows([w]), "cpu")
    with torch.no_grad():
        tk = m.tokens(b, use_ctx=True)
    lat = tk["z"].double()
    qm = lat[:, :8] * torch.tensor([2, 2, 2, 1, 1, 1, 1, 1], dtype=torch.float64)     # codes k / (L // 2)
    on_grid = torch.allclose(qm, qm.round(), atol=1e-4) and torch.allclose(lat[:, 8] * 512, (lat[:, 8] * 512).round(), atol=1e-3)
    ok &= say("T7", on_grid and int(tk["morph_idx"].max()) < 8640 and int(tk["amp_idx"].max()) < 1024 and tk["z"].shape[1] == 9,
              f"latent (L, 9) on the FSQ grid, morph index < 8640, amp index < 1024 ({tk['z'].shape[0]} leaves = one per leaf)")
    return ok


# ──────────────────────────────────────────────────────────────────────────────
# T9 eval files accepted by results_report.py
# ──────────────────────────────────────────────────────────────────────────────
def t9_report(root, work):
    ok = True
    work = Path(work)
    ev_dir = work / "t9_eval"
    rep_dir = work / "t9_report"
    for d in (ev_dir, rep_dir):
        d.mkdir(parents=True, exist_ok=True)
        for f in d.glob("*.json"):
            f.unlink()
    torch.manual_seed(0)
    m = JointTokenizer()
    m.switch_to_phase_b()
    reg = load_registry()
    names = ["riemann2d", "team7_cc"]
    codecs = {n: FieldCodec.from_dataset(JointDataset(n, root=root)) for n in names}
    ck = dict(model=m.state_dict(), step=0, phase="B",
              config=dict(model=m.config(), args=dict(out=str(work / "Joint_selftest")), datasets=names,
                          transforms={n: c.record() for n, c in codecs.items()},
                          precision=dict(precision="bf16")))
    ckp = work / "t9_ckpt.pt"
    torch.save(ck, ckp)
    env = dict(os.environ, PYTHONPATH=f"{REPO}:{os.environ.get('PYTHONPATH', '')}", JOINT_POU_STRICT="1")
    for args in (["--datasets", "riemann2d", "--prior-only"], ["--datasets", "team7_cc", "--max-items", "2"]):
        r = subprocess.run([sys.executable, str(REPO / "scripts/joint/eval_joint.py"), "--ckpt", str(ckp), "--out", str(ev_dir),
                            "--joint-root", str(root), "--device", "cpu"] + args, env=env, capture_output=True, text=True)
        print(r.stdout[-3000:], r.stderr[-3000:], flush=True)
        ok &= say("T9", r.returncode == 0, f"eval_joint {' '.join(args)}: exit {r.returncode}")
    # refuse renders/joint_eval without --allow-final
    r = subprocess.run([sys.executable, str(REPO / "scripts/joint/eval_joint.py"), "--ckpt", str(ckp), "--out",
                        str(LIVE_REPO / "renders/joint_eval"), "--joint-root", str(root), "--device", "cpu", "--datasets",
                        "riemann2d"], env=env, capture_output=True, text=True)
    ok &= say("T9", r.returncode != 0 and "allow-final" in (r.stdout + r.stderr),
              "eval_joint refuses renders/joint_eval without --allow-final")
    src = yaml.safe_load((LIVE_REPO / "scripts/joint/results_sources.yaml").read_text())
    src["unified"]["eval_dir"] = str(ev_dir)
    sp = work / "t9_sources.yaml"
    sp.write_text(yaml.safe_dump(src, sort_keys=False))
    r = subprocess.run([sys.executable, str(LIVE_REPO / "scripts/joint/results_report.py"), "--sources", str(sp), "--out",
                        str(rep_dir), "--no-figures"], env=env, capture_output=True, text=True, cwd=str(LIVE_REPO))
    print(r.stdout[-2000:], r.stderr[-2000:], flush=True)
    ok &= say("T9", r.returncode == 0, f"results_report.py on the scratch copy: exit {r.returncode}")
    res = json.loads((rep_dir / "results.json").read_text())
    u = res["unified"]
    errs = [e for e in u["errors"] if any(n in e for n in names)]
    st = {n: u["datasets"][n]["status"] for n in names}
    vals = {n: u["datasets"][n]["value"] for n in names}
    ok &= say("T9", not errs and all(s == "ok" for s in st.values()) and all(v is not None for v in vals.values())
              and u["status"] == "partial",
              f"report accepts the files: unified status {u['status']}, rows {st}, values {vals}, errors for them {errs}")
    rj = json.loads((ev_dir / "riemann2d.json").read_text())
    ok &= say("T9", "prior_eval_set" in rj and rj["prior_eval_set"]["eval_set"]["n_items"] == 32,
              f"riemann2d.json has prior_eval_set on {rj.get('prior_eval_set', {}).get('eval_set', {}).get('n_items')} items "
              "(16 members x t 10, 20)")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("JOINT_ROOT", "/path/to/scratch/ariadne/joint_cache"))
    ap.add_argument("--work", required=True)
    ap.add_argument("--only", default="T1,T2,T3,T4,T5,T6,T7,T8,T9")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    os.environ.setdefault("JOINT_POU_STRICT", "1")
    Path(args.work).mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))))
    only = set(args.only.split(","))
    tests = [(("T1",), lambda: t1_switch(args.root)), (("T3",), lambda: t3_transforms(args.root)),
             (("T5",), lambda: t5_precision(args.root)), (("T6", "T7"), lambda: t6_t7(args.root, args.work)),
             (("T4", "T8"), lambda: t4_t8_mixture(args.root)), (("T4",), lambda: t4_weights()),
             (("T8",), lambda: t8_streams(args.root)),
             (("T9",), lambda: t9_report(args.root, args.work)), (("T2",), lambda: t2_windows(args.root, args.quick))]
    for tags, fn in tests:
        if not only & set(tags):
            continue
        tag = "+".join(tags)
        t0 = time.time()
        try:
            fn()
        except Exception:                                                      # noqa: BLE001
            traceback.print_exc()
            say(tag, False, "raised")
        print(f"[selftest] {tag} took {time.time() - t0:.0f} s", flush=True)
    summ = {k: f"{sum(v)}/{len(v)}" for k, v in sorted(RESULTS.items())}
    allok = all(all(v) for v in RESULTS.values())
    print("[selftest] SUMMARY " + json.dumps(summ) + (" ALL PASSED" if allok else " FAILED"), flush=True)
    raise SystemExit(0 if allok else 1)


if __name__ == "__main__":
    main()
