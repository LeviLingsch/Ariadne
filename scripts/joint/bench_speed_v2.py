#!/usr/bin/env python
"""Speed benchmark v2: patch-graph (GNN) tokenizers vs conv Phaedra tokenizers, corrected. ONE process = one job on
one node for every row that is compared across models.

Reuses scripts/joint/bench_tokenizer_speed.py (v1: runners, timing, batch sweep, stage split, profiler, compile) as a
module WITHOUT editing it, and changes what v1 got wrong:

  1. Conv attention. AttnBlock3D (3D conv) and AttnBlock (2D native Phaedra) now call .contiguous() on q/k/v in the
     model code itself (fixed 30 Sep 2026), so the fused SDPA kernels run. "fixed" rows = the current code, i.e. what is
     deployed now. "old" rows reproduce the pre-fix code (non-contiguous q/k/v -> SDPA math fallback) by swapping in
     the old forward below for the duration of each call -- reference only. The old forwards are verbatim copies of
     the pre-fix files kept in scripts/joint/prefix_attn/ (they differ from the current code ONLY by .contiguous()).
     check_sdpa(): under sdpa_kernel([FLASH, EFFICIENT]) the fixed code must run and the old code must fail; the
     profiler shows which aten::_scaled_dot_product_* op each version dispatches to.
  2. Conv encode = token production only: encoder -> quant_conv -> the two FSQs (conv_tokens). PhaedraAE3D.encode
     also computes the commitment MSE and (entropy_weight > 0: tg16) the LFQ entropy regulariser, which does
     device->host syncs; neither is needed for tokens. check_tokens(): tokens bit-identical to model.encode().
  3. GNN precision. The model code now runs bf16 autocast with an FP32 QUANTIZER (ariadne/model/mixed_precision.py:
     encoder head + FSQs, stat heads, fp32-accumulating index_add_). v1's runtime index_add_ patches are NOT installed:
     "bf16" for the GNN = the joint-run configuration.
  4. Meshes: per-item CPU geometry is timed on ALL benchmarked items (v1: first 3), the conv grid route on the SAME
     Cone items; cached PoU pairs (ariadne/joint/pou_cache.py sidecars) are timed for the Cone n16 and NASA-CRM
     items when their sidecars match the specialists' leaves.
  5. Training step: forward + backward (+ optimizer step) of the conv tokenizers at their training batch size under
     bf16 autocast (accelerate mixed_precision="bf16", as train/train_loop.py), old vs fixed attention.

  python scripts/joint/bench_speed_v2.py --out renders/speed_benchmark/v2 --tag v2
  (smoke: --max-b 1 --n-mesh 1 --reps 3 --cases riemann shear cone16 conegrid --compile-cases riemann)
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import importlib.util as _I
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
PHAEDRA2D_ROOT = Path("/path/to/home/Phaedra")
if str(PHAEDRA2D_ROOT) not in sys.path:
    sys.path.insert(0, str(PHAEDRA2D_ROOT))

_sp = _I.spec_from_file_location("bench_tokenizer_speed", Path(__file__).with_name("bench_tokenizer_speed.py"))
B = _I.module_from_spec(_sp)
sys.modules["bench_tokenizer_speed"] = B
_sp.loader.exec_module(B)

from Phaedra.model.building_blocks.blocks import encoder_decoder as ed2        # noqa: E402  (2D native Phaedra)
from ariadne.model.building_blocks.blocks import encoder_decoder_3d as ed3   # noqa: E402

AE, CFG, NCPU, sync = B.AE, B.CFG, B.NCPU, B.sync
JOINT_ROOT = Path(os.environ.get("SCRATCH", "/path/to/scratch")) / "ariadne" / "joint_cache"


# ──────────────────────────────────────────────────────────────────────────────
# attention: current (fixed) forward vs the pre-fix forward
# ──────────────────────────────────────────────────────────────────────────────
FIXED3D, FIXED2D = ed3.AttnBlock3D.forward, ed2.AttnBlock.forward


def _old_attn3d_forward(self, x):
    """AttnBlock3D.forward before 30 Sep 2026 (scripts/joint/prefix_attn/encoder_decoder_3d_prefix.py)."""
    h_ = self.norm(x)
    q = self.q(h_)
    k = self.k(h_)
    v = self.v(h_)
    b, c, d, hh, w = q.shape
    n = d * hh * w
    q = q.reshape(b, c, n).permute(0, 2, 1).unsqueeze(1)  # (b, 1, n, c)
    k = k.reshape(b, c, n).permute(0, 2, 1).unsqueeze(1)
    v = v.reshape(b, c, n).permute(0, 2, 1).unsqueeze(1)
    h_ = F.scaled_dot_product_attention(q, k, v)  # (b, 1, n, c)
    h_ = h_.squeeze(1).permute(0, 2, 1).reshape(b, c, d, hh, w)
    h_ = self.proj_out(h_)
    return x + h_


def _old_attn2d_forward(self, x):
    """AttnBlock.forward (2D native Phaedra) before 30 Sep 2026 (git HEAD of Phaedra)."""
    h_ = x
    h_ = self.norm(h_)
    q = self.q(h_)
    k = self.k(h_)
    v = self.v(h_)
    b, c, h, w = q.shape
    q = q.reshape(b, c, h * w).permute(0, 2, 1).unsqueeze(1)
    k = k.reshape(b, c, h * w).permute(0, 2, 1).unsqueeze(1)
    v = v.reshape(b, c, h * w).permute(0, 2, 1).unsqueeze(1)
    h_ = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    h_ = h_.squeeze(1).permute(0, 2, 1).reshape(b, c, h, w)
    h_ = self.proj_out(h_)
    return x + h_


@contextlib.contextmanager
def old_attention():
    ed3.AttnBlock3D.forward, ed2.AttnBlock.forward = _old_attn3d_forward, _old_attn2d_forward
    try:
        yield
    finally:
        ed3.AttnBlock3D.forward, ed2.AttnBlock.forward = FIXED3D, FIXED2D


def attn_ctx(mode):
    return old_attention() if mode == "old" else contextlib.nullcontext()


def code_check():
    """The current code has .contiguous() on q/k/v, the reference copies of the pre-fix files do not (text check)."""
    import inspect
    out = {}
    for name, fn, ref in (("3d", FIXED3D, ROOT / "scripts/joint/prefix_attn/encoder_decoder_3d_prefix.py"),
                          ("2d", FIXED2D, ROOT / "scripts/joint/prefix_attn/encoder_decoder_2d_prefix.py")):
        src = inspect.getsource(fn)
        out[name] = dict(current_has_contiguous=src.count(".contiguous().unsqueeze(1)") == 3,
                         prefix_file_has_contiguous=".contiguous()" in ref.read_text() if ref.exists() else None,
                         current_module=inspect.getsourcefile(fn))
    return out


# ──────────────────────────────────────────────────────────────────────────────
# conv runners: tokens only (no commitment / entropy loss), fixed or old attention
# ──────────────────────────────────────────────────────────────────────────────
def conv_tokens(model, x):
    """encoder -> quant_conv -> the two FSQs: (dequantized latent, morph idx, amp idx), exactly model.encode()'s
    quant / tokens without its training-only loss terms."""
    if hasattr(model, "_pad_input"):
        x = model._pad_input(x)
    h = model.quant_conv(model.encoder(x))
    lq, mt = model.quantizer(h[:, :-1])
    hq, at = model.approximate_continuous(h[:, -1:])
    return torch.cat((lq, hq), dim=1), mt, at


class ConvRunnerV2(B.ConvRunner):
    def __init__(self, *a, attn="fixed", **k):
        super().__init__(*a, **k)
        self.attn = attn
        if attn == "old":
            self.label += " [old attn]"

    def encode(self, inp):
        if self.attn == "old":
            with old_attention():
                return conv_tokens(self.model, inp["x"])
        return conv_tokens(self.model, inp["x"])

    def encode_full(self, inp):
        """the model's own encode (with the loss terms), for the token identity check."""
        with attn_ctx(self.attn):
            quant, _, toks, _ = self.model.encode(inp["x"])
        return quant, toks[0], toks[1]

    def decode(self, lat, inp):
        if self.attn == "old":
            with old_attention():
                return self.model.decode(lat).reshape(-1)
        return self.model.decode(lat).reshape(-1)


def conv_pair(label, case, model, pool, ntok, enc_mods, dec_mods, keep, note):
    fx = ConvRunnerV2(label, case, model, pool, ntok, enc_mods, dec_mods, keep=keep, note=note, attn="fixed")
    old = ConvRunnerV2(label, case, model, pool, ntok, enc_mods, dec_mods, keep=None, note=note + "; pre-fix attention",
                       attn="old")
    return [fx, old]


CONV3D = {"shear": ("conv 2x (Phaedra_IEUShear_2x)", CFG / "model_ae_phaedra_3d_2x_ieushear.yaml",
                    f"{AE}/Phaedra_IEUShear_2x/checkpoints/ariadne_IEUShear_2x_79750"),
          "tg": ("conv tg16 (Phaedra_TG_16cubed)", CFG / "model_ae_phaedra_3d_tg_16cubed.yaml",
                 f"{AE}/Phaedra_TG_16cubed/checkpoints/ariadne_TG_16cubed_79750")}
GNN3D_EXTRA = {"shear": ["CtxDec_shear_p2_ov05"]}


def build_case_v2(case, args, geo_timing):
    """-> runners: conv fixed, conv old (grid cases), then the v1 GNN runners (+ extra GNN checkpoints)."""
    dev = torch.device("cuda")
    args.no_conv = True
    R = []
    if case == "riemann":
        pool = B.riemann_pool(args.n_riemann)
        h = B.p2d.load_phaedra2d(dev)
        m = h.model
        R += conv_pair("native 2D Phaedra (conv)", case, m, pool, 32 * 32,
                       [m.encoder, m.quant_conv, m.quantizer, m.approximate_continuous], [m.post_quant_conv, m.decoder],
                       None, "AE_FSQ_4x4, EMA")
    elif case in ("shear", "tg"):
        from scripts.eval_patch_gnn_ae import load_conv
        data, pool = B.grid3d_pool(case, args.n_grid3d)
        label, cfgp, ckp = CONV3D[case]
        task, cm = load_conv(str(cfgp), ckp, dev)
        keep = contextlib.ExitStack()
        keep.enter_context(task.ema.average_parameters())
        R += conv_pair(label, case, cm, pool, (data.G // 2) ** 3, [cm.encoder, cm.quant_conv],
                       [cm.post_quant_conv, cm.decoder], keep, "EMA")
    R += B.build_case(case, args, geo_timing)
    if case in GNN3D_EXTRA and not args.no_extra:
        data, pool = B.grid3d_pool(case, args.n_grid3d)
        for name in GNN3D_EXTRA[case]:
            path = B.ckpt_path(name)
            cfg, _ = B.ctx_info(path)
            kind = "encctx" if cfg.get("enc_ctx_kw") else "ctx"
            ov, knn = float(cfg["args"]["overlap"]), int(cfg["args"]["knn"])
            gt = {}
            gl, geo = B.volume_geo(data.shape, 2, data.dx, ov, knn, timing=gt)
            geo_timing[f"{case} ({data.G}^3, 2^3 leaves, overlap {ov}, knn {knn}) [{name}]"] = gt
            R.append(B.GNNRunner(name, case, B.load_context_model(path, dev), kind, B.grid_gnn_pool(pool, geo, gl.carve),
                                 args.pair_chunk, note=f"overlap {ov}; extra: {kind}"))
    return R


# per-item geometry on EVERY benchmarked mesh item (v1 timed only the first 3)
_orig_mesh_pool = B.mesh_pool


def _mesh_pool_all(*a, **k):
    k["n_timed"] = 10 ** 6
    return _orig_mesh_pool(*a, **k)


B.mesh_pool = _mesh_pool_all


# ──────────────────────────────────────────────────────────────────────────────
# checks on the conv runners
# ──────────────────────────────────────────────────────────────────────────────
def _sdpa_ops(fn):
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        fn()
        sync()
    ops = {}
    for e in prof.key_averages():
        if "scaled_dot_product" in e.key or "attention" in e.key.lower() or "fmha" in e.key.lower():
            ops[e.key] = int(e.count)
    return ops


def check_sdpa(fixed, old):
    """Fixed code runs with the fused kernels only; old code cannot (and dispatches to the math op)."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    inp = fixed.prepare(1)
    res = dict(runner=fixed.label, case=fixed.case)
    for prec in ("fp32", "bf16"):
        d = {}
        with B.prec_ctx(prec):
            lat = fixed.encode(inp)[0]
            for r in (fixed, old):
                try:
                    with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
                        r.encode(inp); r.decode(lat, inp); sync()
                    d[f"{r.attn}_fused_only"] = "ok"
                except Exception as e:                      # noqa: BLE001
                    d[f"{r.attn}_fused_only"] = f"FAILS: {type(e).__name__}: {str(e).splitlines()[0][:200]}"
                try:
                    d[f"{r.attn}_ops"] = _sdpa_ops(lambda: (r.encode(inp), r.decode(lat, inp)))
                except Exception as e:                      # noqa: BLE001
                    d[f"{r.attn}_ops"] = repr(e)[:300]
        res[prec] = d
        print(f"[sdpa] {fixed.label} {prec}: fixed {d['fixed_fused_only']} | old {d['old_fused_only']}\n"
              f"        fixed ops {d['fixed_ops']}\n        old ops {d['old_ops']}", flush=True)
    del inp
    gc.collect(); torch.cuda.empty_cache()
    return res


def check_equiv(fixed, old, Bs=(1,)):
    """old vs fixed attention: same tokens? decode difference? (numerical equivalence of the fix)."""
    out = []
    for Bn in Bs:
        inp = fixed.prepare(Bn)
        for prec in ("fp32", "tf32", "bf16"):
            try:
                with B.prec_ctx(prec):
                    z1, m1, a1 = fixed.encode(inp); d1 = fixed.decode(z1, inp).float()
                    z0, m0, a0 = old.encode(inp); d0 = old.decode(z0, inp).float()
                    d0x = old.decode(z1, inp).float()          # same latent, old decoder attention
                    d1b = fixed.decode(z1, inp).float()        # fixed run-to-run
                rec = dict(runner=fixed.label, B=Bn, prec=prec,
                           tok_agree_both=float(((m0 == m1) & (a0 == a1)).float().mean()),
                           tok_agree_morph=float((m0 == m1).float().mean()),
                           tok_agree_amp=float((a0 == a1).float().mean()),
                           latent_max_abs=float((z0.float() - z1.float()).abs().max()),
                           dec_same_latent_max_abs=float((d0x - d1).abs().max()),
                           dec_same_latent_rel_l1=float((d0x - d1).abs().sum() / d1.abs().sum()),
                           dec_fixed_run2run_max_abs=float((d1b - d1).abs().max()),
                           relL1_fixed=B.rel_err(d1, inp), relL1_old=B.rel_err(d0, inp))
            except torch.cuda.OutOfMemoryError:
                rec = dict(runner=fixed.label, B=Bn, prec=prec, error="OOM")
            out.append(rec)
            print(f"[equiv] {rec}", flush=True)
            gc.collect(); torch.cuda.empty_cache()
        del inp
    return out


def check_tokens(r, Bs=(1, 4)):
    """tokens-only path vs the model's own encode (with its loss terms): identical tokens? time of each."""
    out = []
    for Bn in Bs:
        inp = r.prepare(Bn)
        for prec in ("fp32", "tf32", "bf16"):
            try:
                with B.prec_ctx(prec):
                    z0, m0, a0 = r.encode_full(inp)
                    z1, m1, a1 = r.encode(inp)
                    t_full = B.time_fn(lambda: r.encode_full(inp), reps=r_reps)[0]
                    t_tok = B.time_fn(lambda: r.encode(inp), reps=r_reps)[0]
                rec = dict(runner=r.label, B=Bn, prec=prec, tokens_identical=bool(torch.equal(m0, m1) and torch.equal(a0, a1)),
                           latent_identical=bool(torch.equal(z0, z1)), enc_full_s=t_full, enc_tokens_s=t_tok,
                           loss_overhead_pct=100 * (t_full / t_tok - 1))
            except torch.cuda.OutOfMemoryError:
                rec = dict(runner=r.label, B=Bn, prec=prec, error="OOM")
            out.append(rec)
            print(f"[tokens] {rec}", flush=True)
            gc.collect(); torch.cuda.empty_cache()
        del inp
    return out


r_reps = 10


# ──────────────────────────────────────────────────────────────────────────────
# Cone: conv grid route on the same items as the GNN geometry
# ──────────────────────────────────────────────────────────────────────────────
def conegrid_v2(args):
    from ariadne.dataloader.pointcloud_patches import field_stats, make_source
    p2d = B.p2d
    dev = torch.device("cuda")
    m = p2d.load_phaedra2d(dev).model
    src = make_source("cone")
    fields = list(src.fields)
    stats = field_stats(src, fields=fields)
    items = np.linspace(0, src.n_items("test") - 1, 8).round().astype(int)[:args.n_mesh_items["cone16"]]
    rows = []
    for i in items:
        pts, vals = src.load_all("test", int(i), fields)
        P = np.asarray(pts, np.float64)
        V = np.stack([vals[f].astype(np.float64) for f in fields], 1)
        t0 = time.perf_counter(); xs, ys, G, nfill = p2d._scatter_to_grid(P, V); t_in = time.perf_counter() - t0
        mean = np.array([stats[f][0] for f in fields]); std = np.array([stats[f][1] for f in fields])
        Gn = np.moveaxis((G - mean) / (std + p2d.NORM_EPS), -1, 0).astype(np.float32)
        x = torch.from_numpy(Gn[:, None]).to(dev)
        row = dict(item=int(i), n_points=len(P), n_fields=len(fields), interp_in_s_all_fields=t_in)
        for prec in args.precs:
            with B.prec_ctx(prec):
                q = conv_tokens(m, x)[0]
                row[f"gpu_encode_s_{prec}_B{len(fields)}"] = B.time_fn(lambda: conv_tokens(m, x), reps=args.reps)[0]
                row[f"gpu_decode_s_{prec}_B{len(fields)}"] = B.time_fn(lambda: m.decode(q), reps=args.reps)[0]
                R = m.decode(q)[:, 0].float().cpu().numpy()
            if prec == "fp32":
                Rp = np.moveaxis(R.astype(np.float64), 0, -1) * std + mean
                t0 = time.perf_counter(); back = p2d._grid_to_points(xs, ys, Rp, P); t_out = time.perf_counter() - t0
                row["interp_out_s_all_fields"] = t_out
                row["relL1_pct_fields"] = {f: float(100 * np.abs(back[:, c] - V[:, c]).sum() / np.abs(V[:, c]).sum())
                                           for c, f in enumerate(fields)}
        rows.append(row)
        print(f"   [conegrid] item {i}: {len(P):,} pts  interp-in {t_in:.3f} s  interp-out {row['interp_out_s_all_fields']:.3f} s",
              flush=True)
    del m
    gc.collect(); torch.cuda.empty_cache()
    return dict(items=rows, fields=fields, tokens_per_field=1024,
                note="griddata linear (Delaunay on the merged points, 1 thread) + nearest fill -> 128^2 -> 2D Phaedra "
                     "(B = 4 fields, fixed attention, tokens only) -> RegularGridInterpolator back; interpolation times "
                     "are for all 4 fields together")


# ──────────────────────────────────────────────────────────────────────────────
# cached PoU pairs (joint-cache sidecars) for the mesh specialists
# ──────────────────────────────────────────────────────────────────────────────
POU_CASES = {"cone16": ("cone", "cone2d"), "nasa": ("nasa_crm", "nasa_crm")}


def _med(fn, n=3):
    ts = []
    for _ in range(n):
        t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def pou_cached(runner, args):
    """Per item: live geometry (v1 path) vs the joint cache (patch cache + PoU sidecar) -> identical geometry? CPU
    cost that remains; GPU decode on the cached geometry vs the live one."""
    from ariadne.dataloader.pointcloud_patches import make_source
    from ariadne.dataloader.region_patches import collate, to_device, with_values
    from ariadne.joint.format import JointDataset
    from ariadne.joint.pou_cache import PouCache, fill_pou_on_device, item_leaves_geometry
    src_name, jname = POU_CASES[runner.case]
    path = B.ckpt_path(runner.label)
    a = B.ctx_info(path)[0]["args"]
    n_max, ov, knn, bd = int(a["n_max"]), float(a["overlap"]), int(a["knn"]), float(a["base_div"])
    ds = JointDataset(jname, root=JOINT_ROOT)
    pou = PouCache(ds, overlap=ov, strict=False)
    src = make_source(src_name)
    res = dict(runner=runner.label, case=runner.case, dataset=jname, n_max=n_max, overlap=ov, knn=knn, base_div=bd,
               joint_patch=ds.manifest.get("patch"), items=[])
    if hasattr(src, "_items"):
        mem, tim = ds.meta("test")
    items = list(dict.fromkeys(q["item"] for q in runner.pool))
    for i in items:
        row = dict(item=int(i))
        try:
            if hasattr(src, "_items"):
                s, k = (int(v) for v in src._items["test"][i])
                js = np.nonzero((mem == s) & (tim == k))[0]
                j = int(js[0]) if len(js) else -1
                row.update(source_sample=s, source_step=k)
            else:
                j = int(i)
            row["joint_index"] = j
            ents = [q for q in runner.pool if q["item"] == i]
            P = ents[0]["pts"]
            live = ents[0]["geo"]
            t0 = time.perf_counter(); pj = np.asarray(ds.geometry("test", j).points, np.float64)
            row["points_read_cold_s"] = time.perf_counter() - t0
            row["n_points"], row["n_points_joint"] = len(P), len(pj)
            row["points_max_abs_diff"] = float(np.abs(pj - P).max()) if pj.shape == P.shape else None
            row["pou_status"] = pou.status("test", j, n_max)
            t0 = time.perf_counter()
            geo, idx, lc, pts = item_leaves_geometry(ds, "test", j, n_max, overlap=ov, knn=knn, pou=pou)
            row["cached_geometry_cold_s"] = time.perf_counter() - t0
            row["cached_geometry_warm_s"] = _med(lambda: item_leaves_geometry(ds, "test", j, n_max, overlap=ov, knn=knn,
                                                                              pou=pou))
            # the steps of the cached path (warm)
            row["step_points_read_s"] = _med(lambda: np.asarray(ds.geometry("test", j).points, np.float64))
            row["step_patch_cache_s"] = _med(lambda: ds.cache("test", j, n_max, 0))
            row["step_canonical_s"] = _med(lambda: lc.canonical(pts))
            row["step_pou_pairs_from_sidecar_s"] = _med(lambda: pou.pairs("test", j, n_max, 0, lc=lc, points=pts))
            row["cached_u_on_device_cpu_s"] = _med(lambda: item_leaves_geometry(ds, "test", j, n_max, overlap=ov, knn=knn,
                                                                                pou=pou, u_on_device=True))
            # same leaves (patch cache), live pair search, 8 threads: what the sidecar replaces
            row["cache_leaves_live_pairs_nthr_s"] = _med(lambda: item_leaves_geometry(ds, "test", j, n_max, overlap=ov,
                                                                                      knn=knn, pou=None, workers=NCPU), 1)
            same = {}
            for kk in ("leaf_pos", "leaf_mask", "e_src", "e_dst", "e_rel", "p_pt", "p_leaf", "p_u", "p_own", "q_gidx"):
                x0, x1 = np.asarray(live[kk]), np.asarray(geo[kk])
                same[kk] = bool(x0.shape == x1.shape and np.array_equal(x0, x1))
            x0 = np.asarray(ents[0]["idx"])
            same["idx"] = bool(x0.shape == idx.shape and np.array_equal(x0, idx))
            row["identical_to_live"] = same
            row["n_leaves"], row["n_pou_pairs"] = int(len(geo["leaf_logh"])), int(len(geo["p_pt"]))
            # GPU: encode + decode on the cached vs the live geometry, all fields of the item (B = n_fields)
            saved = runner.pool
            outs = {}
            try:
                for gname, gg, ii in (("live", live, ents[0]["idx"]), ("cached", geo, idx)):
                    runner.pool = [dict(q, geo=gg, idx=ii) for q in ents]
                    inp = runner.prepare(len(ents))
                    for prec in ("fp32", "bf16"):
                        with B.prec_ctx(prec):
                            lat = runner.encode(inp)[0]
                            outs[(gname, prec)] = runner.decode(lat, inp).float()
                            row[f"gpu_decode_{gname}_{prec}_B{len(ents)}_s"] = B.time_fn(
                                lambda: runner.decode(lat, inp), reps=args.reps)[0]
                    del inp
                    gc.collect(); torch.cuda.empty_cache()
            finally:
                runner.pool = saved
            row["decode_cached_vs_live_max_abs_fp32"] = float((outs[("cached", "fp32")] - outs[("live", "fp32")]).abs().max())
            del outs
            # u / own on the GPU (fill_pou_on_device) instead of pair_u on the CPU
            g_dev = item_leaves_geometry(ds, "test", j, n_max, overlap=ov, knn=knn, pou=pou, u_on_device=True)[0]
            bb = collate([with_values(g_dev, idx, q["z"]) for q in ents])
            nq = int(bb["n_q"])
            bb = to_device(bb, "cuda"); bb["n_q"] = nq
            row[f"gpu_fill_pou_on_device_B{len(ents)}_s"] = B.time_fn(lambda: fill_pou_on_device(dict(bb), drop=False),
                                                                      reps=args.reps)[0]
            del bb
            gc.collect(); torch.cuda.empty_cache()
        except Exception as e:                              # noqa: BLE001
            row["error"] = repr(e)[:1500]
            traceback.print_exc()
        res["items"].append(row)
        print(f"   [pou-cache] {runner.label} item {i}: {json.dumps(row, default=float)[:900]}", flush=True)
    res["pou_summary"] = pou.summary()
    return res


# ──────────────────────────────────────────────────────────────────────────────
# conv TRAINING step, old vs fixed attention
# ──────────────────────────────────────────────────────────────────────────────
TRAIN_SPECS = [  # name, kind, config, per-GPU batch (config), input pool case
    ("native 2D Phaedra AE_FSQ_4x4", "2d", None, 8, "riemann"),
    ("conv 2x shear (model_ae_phaedra_3d_2x_ieushear)", "3d", "model_ae_phaedra_3d_2x_ieushear.yaml", 1, "shear"),
    ("conv 16^3 shear (model_ae_phaedra_3d_16cubed_A)", "3d", "model_ae_phaedra_3d_16cubed_A.yaml", 2, "shear"),
    ("conv tg16 (model_ae_phaedra_3d_tg_16cubed)", "3d", "model_ae_phaedra_3d_tg_16cubed.yaml", 8, "tg"),
]


def train_bench(args):
    from omegaconf import OmegaConf
    out = []
    pools = {}
    for name, kind, cfgname, Bn, pcase in TRAIN_SPECS:
        if args.train_only and not any(s in name for s in args.train_only):
            continue
        try:
            if pcase not in pools:
                pools[pcase] = B.riemann_pool(4) if pcase == "riemann" else B.grid3d_pool(pcase, 2)[1]
            pool = pools[pcase]
            torch.manual_seed(0)
            if kind == "2d":
                from Phaedra.systems import PhaedraAEFSQSystem
                cfg = OmegaConf.load(B.p2d.PHAEDRA_CONFIG)
                task = PhaedraAEFSQSystem(cfg)
            else:
                from ariadne.systems import SYSTEM_REGISTRY
                cfg = OmegaConf.load(CFG / cfgname)
                task = SYSTEM_REGISTRY[cfg.get("system_class", "FSQAE3DSystem")](cfg)
            task = task.cuda().train()
            opt = task.configure_optimizers()[0][0]
            s = [pool[i % len(pool)] for i in range(Bn)]
            x = torch.from_numpy(np.stack([((q["raw"] - q["mu"]) / q["sd"]).astype(np.float32) for q in s])[:, None]).cuda()
            batch = {"field_variables_in": x}
            torch.backends.cuda.matmul.allow_tf32 = False      # torch defaults, as the training runs
            torch.backends.cudnn.allow_tf32 = True
            nparam = int(sum(p.numel() for p in task.parameters()))
            init_state = {k: v.detach().clone() for k, v in task.state_dict().items()}
            # both attention modes on the SAME initial weights (loss must agree to bf16 rounding), fresh optimizer each
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                loss0 = {m: float(task.forward_train(batch, 0)) for m in ("fixed",)}
                with old_attention():
                    loss0["old"] = float(task.forward_train(batch, 0))
            for mode in ("fixed", "old"):
                task.load_state_dict(init_state)
                opt = task.configure_optimizers()[0][0]
                rec = dict(model=name, kind=kind, config=cfgname or str(B.p2d.PHAEDRA_CONFIG), B=Bn, attn=mode,
                           input=list(x.shape), params=nparam, prec="bf16 autocast (accelerate mixed_precision=bf16)",
                           loss_init_fixed=loss0["fixed"], loss_init_old=loss0["old"])

                def fwd_bwd(step=False):
                    with attn_ctx(mode):
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            loss = task.forward_train(batch, 0)
                        loss.backward()
                        if step:
                            opt.step()
                        opt.zero_grad(set_to_none=True)
                    return loss

                def fwd_only():
                    with attn_ctx(mode), torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                        return task.forward_train(batch, 0)
                try:
                    rec["loss_first"] = loss0[mode]
                    t = B.time_fn(fwd_bwd, warmup=2, reps=args.train_reps)
                    rec.update(fwd_bwd_s=t[0], fwd_bwd_p10=t[1], fwd_bwd_p90=t[2], n=t[3])
                    rec["fwd_bwd_mem_work_mib"], rec["fwd_bwd_mem_peak_mib"] = B.peak_mem(fwd_bwd)
                    rec["fwd_bwd_step_s"] = B.time_fn(lambda: fwd_bwd(True), warmup=1, reps=args.train_reps)[0]
                    rec["fwd_only_nograd_s"] = B.time_fn(fwd_only, warmup=1, reps=args.train_reps)[0]
                    rec["samples_per_s"] = Bn / rec["fwd_bwd_step_s"]
                except torch.cuda.OutOfMemoryError as e:
                    rec["error"] = "OOM"
                    rec["oom_msg"] = str(e).splitlines()[0][:300]
                    opt.zero_grad(set_to_none=True)
                except Exception as e:                      # noqa: BLE001
                    rec["error"] = repr(e)[:1000]
                    traceback.print_exc()
                    opt.zero_grad(set_to_none=True)
                out.append(rec)
                print(f"[train] {json.dumps(rec, default=float)}", flush=True)
                gc.collect(); torch.cuda.empty_cache()
            del task, opt, x, batch
        except Exception as e:                              # noqa: BLE001
            out.append(dict(model=name, error=repr(e)[:1000]))
            traceback.print_exc()
        gc.collect(); torch.cuda.empty_cache()
    return out


# ──────────────────────────────────────────────────────────────────────────────
def main():
    global r_reps
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", default=["riemann", "tg", "shear", "cone16", "cone128", "nasa", "conegrid"])
    ap.add_argument("--compile-cases", nargs="*", default=["riemann", "tg", "shear", "cone16"])
    ap.add_argument("--out", default=str(ROOT / "renders" / "speed_benchmark" / "v2"))
    ap.add_argument("--tag", default="v2")
    ap.add_argument("--precs", nargs="+", default=["fp32", "tf32", "bf16"])
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--train-reps", type=int, default=10)
    ap.add_argument("--max-call-s", type=float, default=6.0)
    ap.add_argument("--pair-chunk", type=int, default=262144)
    ap.add_argument("--n-riemann", type=int, default=16)
    ap.add_argument("--n-grid3d", type=int, default=4)
    ap.add_argument("--n-mesh", type=int, default=None)
    ap.add_argument("--max-b", type=int, default=None)
    ap.add_argument("--no-parts", action="store_true")
    ap.add_argument("--no-profile", action="store_true")
    ap.add_argument("--no-train", action="store_true")
    ap.add_argument("--no-extra", action="store_true")
    ap.add_argument("--no-pou", action="store_true")
    ap.add_argument("--train-only", nargs="*", default=None, help="substrings of TRAIN_SPECS names")
    ap.add_argument("--compile-modes", nargs="+", default=["default", "reduce-overhead"])
    ap.add_argument("--b1-only", action="store_true", help="node-spread run: B=1 rows only, no extras")
    args = ap.parse_args()
    args.gnn_override, args.geometry, args.no_conv, args.compile_only = {}, True, True, False
    args.n_mesh_items = {"cone16": 4, "cone128": 4, "nasa": 8}
    if args.n_mesh:
        args.n_mesh_items = {k: args.n_mesh for k in args.n_mesh_items}
    r_reps = args.reps
    if args.b1_only:
        args.max_b = 1
    if args.max_b:
        for k in B.BLISTS:
            B.BLISTS[k] = [b for b in B.BLISTS[k] if b <= args.max_b]
        for k in B.COMPILE_B:
            B.COMPILE_B[k] = [b for b in B.COMPILE_B[k] if b <= args.max_b]
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    # NOTE: B.install_patches() is deliberately NOT called (the model code accumulates in fp32 itself now)
    env = dict(torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
               host=os.uname().nodename, cpus=NCPU, cudnn=torch.backends.cudnn.version(),
               job=os.environ.get("SLURM_JOB_ID"), node=os.environ.get("SLURMD_NODENAME"),
               start=time.strftime("%Y-%m-%d %H:%M:%S"))
    try:
        import subprocess
        env["nvidia_smi"] = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,clocks.max.sm,"
                                            "power.limit", "--format=csv,noheader"], capture_output=True, text=True,
                                           timeout=30).stdout.strip()
    except Exception:                                       # noqa: BLE001
        pass
    print(f"[env] {env}", flush=True)
    res = dict(env=env, args={k: v for k, v in vars(args).items()}, code_check=code_check(), records=[], parts=[],
               profile={}, geometry={}, params={}, compile=[], sdpa=[], equiv=[], tokens=[], conegrid=None, pou=[],
               train=[], timeline=[])
    print(f"[code] {res['code_check']}", flush=True)
    raw = out / f"raw_{args.tag}.json"

    def save():
        raw.write_text(json.dumps(res, indent=1, default=float))

    def mark(what):
        res["timeline"].append((time.strftime("%H:%M:%S"), what))
        print(f"\n######## {time.strftime('%H:%M:%S')} {what}", flush=True)
        save()

    prof_fh = open(out / f"profile_{args.tag}.txt", "w") if not args.no_profile else None
    # ── phase A: eager sweeps, all cases ──
    for case in args.cases:
        if case == "conegrid":
            mark("conegrid")
            try:
                res["conegrid"] = conegrid_v2(args)
            except Exception as e:                          # noqa: BLE001
                res["conegrid"] = dict(error=repr(e)[:1500]); traceback.print_exc()
            save()
            continue
        mark(f"case {case}")
        try:
            runners = build_case_v2(case, args, res["geometry"])
        except Exception as e:                              # noqa: BLE001
            res.setdefault("errors", []).append(dict(case=case, error=repr(e)[:1500])); traceback.print_exc()
            continue
        for r in runners:
            res["params"][r.label] = dict(r.params, tokens_per_sample=r.tokens_per_sample,
                                          points_per_sample=r.points_per_sample, family=r.family, kind=r.kind,
                                          case=r.case, note=r.note)
        convs = [r for r in runners if r.family == "conv"]
        if len(convs) == 2 and not args.b1_only:
            fx, old = convs
            for fn, key, a_ in ((check_sdpa, "sdpa", (fx, old)), (check_equiv, "equiv", (fx, old)),
                                (check_tokens, "tokens", (fx,))):
                try:
                    v = fn(*a_)
                    res[key] += v if isinstance(v, list) else [v]
                except Exception as e:                      # noqa: BLE001
                    res[key].append(dict(runner=fx.label, error=repr(e)[:1500])); traceback.print_exc()
                gc.collect(); torch.cuda.empty_cache()
            save()
        for r in runners:
            print(f"\n== {r.label}  params enc {r.params['enc']:,} dec {r.params['dec']:,}  tokens/sample "
                  f"{r.tokens_per_sample:,.0f}  points/sample {r.points_per_sample:,.0f}", flush=True)
            recs = B.sweep(r, B.BLISTS[case], args.precs, args)
            res["records"] += recs
            save()
            if r.family == "gnn" and not args.no_parts and not args.b1_only:
                for prec in ("fp32", "bf16"):
                    for Bn in sorted({1, B.best_batch(recs, r.label, prec, "dec") or 1}):
                        try:
                            res["parts"].append(B.measure_parts(r, Bn, prec, args))
                        except Exception as e:              # noqa: BLE001
                            res["parts"].append(dict(runner=r.label, prec=prec, B=Bn, error=repr(e)[:1000]))
                            traceback.print_exc()
                        gc.collect(); torch.cuda.empty_cache()
                save()
            if prof_fh is not None and not args.b1_only:
                for Bn in sorted({1, B.best_batch(recs, r.label, "bf16", "dec") or 1}):
                    try:
                        res["profile"][f"{r.label}|B={Bn}|bf16"] = B.run_profile(r, Bn, "bf16", args, prof_fh)
                    except Exception as e:                  # noqa: BLE001
                        res["profile"][f"{r.label}|B={Bn}|bf16"] = dict(error=repr(e)[:1000])
                    gc.collect(); torch.cuda.empty_cache()
                save()
            if r.family == "gnn" and case in POU_CASES and not args.no_pou and not args.b1_only:
                mark(f"pou cache {case}")
                try:
                    res["pou"].append(pou_cached(r, args))
                except Exception as e:                      # noqa: BLE001
                    res["pou"].append(dict(runner=r.label, error=repr(e)[:1500])); traceback.print_exc()
                save()
        for r in runners:
            r.close()
        del runners, convs
        gc.collect(); torch.cuda.empty_cache()
    if prof_fh is not None:
        prof_fh.close()
    # ── phase B: conv training step, old vs fixed attention ──
    if not args.no_train and not args.b1_only:
        mark("training step")
        res["train"] = train_bench(args)
        save()
    # ── phase C: torch.compile (bf16), conv (fixed) and GNN ──
    if not args.b1_only:
        for case in args.compile_cases:
            if case not in B.COMPILE_B:
                continue
            mark(f"compile {case}")
            try:
                runners = [r for r in build_case_v2(case, args, {}) if getattr(r, "attn", "fixed") == "fixed"]
                for r in runners:
                    if r.label.startswith("CtxDec_shear_p2_ov05"):
                        continue
                    res["compile"] += B.compile_bench(r, B.COMPILE_B[case], args)
                    save()
                for r in runners:
                    r.close()
                del runners
            except Exception as e:                          # noqa: BLE001
                res.setdefault("errors", []).append(dict(case=f"compile {case}", error=repr(e)[:1500]))
                traceback.print_exc()
            gc.collect(); torch.cuda.empty_cache()
    mark("done")
    print("wrote", raw, flush=True)


if __name__ == "__main__":
    main()
