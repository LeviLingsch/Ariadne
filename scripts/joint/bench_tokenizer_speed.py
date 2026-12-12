#!/usr/bin/env python
"""Encode / decode SPEED of the patch-graph (GNN) tokenizers vs the conv Phaedra tokenizers.

What is timed (GPU wall time with torch.cuda.synchronize() around every call, warm-up, median of >= 10
repeats, inference_mode):
  encode  z-scored field resident on the GPU -> quantized tokens (dequantized latent + FSQ indices) on the GPU.
          GNN: gather of the point values into the padded leaf layout, dense per-leaf GNN encoder, (encoder-
          context hops on the leaf graph), head, both FSQs.   conv: Encoder + quant_conv + both FSQs.
  decode  dequantized token latents on the GPU -> field at EVERY point on the GPU, in field order.
          GNN context decoder: tokenizer stat heads, token mixer on the kNN leaf graph, FiLM field on every
          (point, candidate leaf) PoU pair (chunks of --pair-chunk pairs, the eval default), PoU blend, scatter.
          Patch-local: the tokenizer's own decoder at every leaf slot.   conv: post_quant_conv + Decoder.
  FSQ index -> latent lookup (indices_to_codes, a few elementwise ops) is excluded for both families.
Geometry (leaves, kNN leaf graph, PoU pairs) is CPU work OUTSIDE the GPU timings, timed separately
(--geometry): fixed per resolution for grids (cacheable), per item for meshes.

Precisions: fp32 = torch defaults (matmul TF32 OFF, cuDNN conv TF32 ON -- what the GNN evals and the native
2D Phaedra evals ran with), tf32 = TF32 matmuls as well (what the GNN training ran with), bf16 =
torch.autocast(bfloat16) (what conv_recon / tokenize_dataset use for the 3D conv tokenizers).
The GNN's two index_add_ reductions (SparseMPLayer aggregation, PoU blend) are monkey-patched to accumulate
in fp32 (casting the bf16 messages up): the original code raised a dtype mismatch under autocast. In fp32 the
patched functions are the original ones op for op (checked bitwise at start-up, --selfcheck).
Since 29 Sep 2026 the model code itself accumulates in fp32 and runs the quantizer (encoder head + FSQs) and the stat
heads in fp32 under autocast (ariadne/model/mixed_precision.py), so this script's "bf16" now measures bf16 WITH the
fp32 quantizer (the patches are then equivalent to the model code). scripts/joint/bench_bf16_fp32q.py re-times fp32 /
bf16 / plain bf16 (the islands off, i.e. this benchmark's original bf16) side by side.

  python scripts/joint/bench_tokenizer_speed.py --cases riemann tg shear --out renders/speed_benchmark --tag grids
  python scripts/joint/bench_tokenizer_speed.py --cases cone16 cone128 nasa conegrid --geometry --tag meshes
  python scripts/joint/bench_tokenizer_speed.py --cases riemann tg shear --compile-only --tag compile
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

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ariadne.dataloader.region_patches import (RIEMANN_PATH, collate, grid_leaves, knn_edges,  # noqa: E402
                                                 leaves_geometry, patch_positions, pou_pairs, to_device, with_values)
from ariadne.dataloader.region_patches_3d import grid_leaves_3d, patch_positions_3d  # noqa: E402
from ariadne.model import patch_context_decoder as pcd                                # noqa: E402
from ariadne.model.patch_context_decoder import load_context_model, load_tokenizer, pou_weight  # noqa: E402
from ariadne.model.patch_encoder_context import EncCtxTokenizer, pre_quant, quantize  # noqa: E402

AE = "/path/to/home/ariadne/AE"
CFG = ROOT / "ariadne" / "configs"
LEGACY = pcd.LEGACY_CHUNK
NCPU = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))

_sp = _I.spec_from_file_location("_p2d", ROOT / "scripts" / "phaedra2d_baseline.py")
p2d = _I.module_from_spec(_sp); sys.modules["_p2d"] = p2d; _sp.loader.exec_module(p2d)


# ──────────────────────────────────────────────────────────────────────────────
# bf16-safe reductions (identical in fp32)
# ──────────────────────────────────────────────────────────────────────────────
_ORIG_MP = pcd.SparseMPLayer.forward
_ORIG_PV = pcd.ContextDecoder.point_values


def _mp_forward_f32acc(self, h, src, dst, e, inv_deg):
    m = self.msg(self.q(h)[dst] + self.k(h)[src] + self.e(e))
    agg = torch.zeros(h.shape, device=h.device, dtype=torch.float32).index_add_(0, dst, m.float()) * inv_deg[:, None]
    return self.norm(h + self.upd(torch.cat([h, agg], dim=-1)))


def _point_values_f32acc(self, c, m, s, p_pt, p_leaf, p_u, p_own, n_pts, chunk=None):
    w = pou_weight(p_u, self.overlap, p_own)
    P = p_leaf.shape[0]
    if chunk is None or P <= chunk:
        shape = self.field(c, p_leaf, p_u)
    else:
        shape = torch.cat([self.field(c, p_leaf[i:i + chunk], p_u[i:i + chunk]) for i in range(0, P, chunk)])
    f = m.float()[p_leaf] + s.float().exp()[p_leaf] * shape.float()
    num = torch.zeros(n_pts, device=f.device, dtype=torch.float32).index_add_(0, p_pt, w * f)
    den = torch.zeros(n_pts, device=f.device, dtype=torch.float32).index_add_(0, p_pt, w)
    return num / den.clamp_min(1e-12)


def install_patches():
    pcd.SparseMPLayer.forward = _mp_forward_f32acc
    pcd.ContextDecoder.point_values = _point_values_f32acc


def uninstall_patches():
    pcd.SparseMPLayer.forward = _ORIG_MP
    pcd.ContextDecoder.point_values = _ORIG_PV


# ──────────────────────────────────────────────────────────────────────────────
# timing helpers
# ──────────────────────────────────────────────────────────────────────────────
def sync():
    torch.cuda.synchronize()


def time_fn(fn, warmup=3, reps=10, min_total=0.5, max_reps=60):
    """-> (median s, p10, p90, n). Every call is bracketed by synchronize()."""
    for _ in range(warmup):
        fn()
    sync()
    ts = []
    while len(ts) < reps or (sum(ts) < min_total and len(ts) < max_reps):
        t0 = time.perf_counter()
        fn()
        sync()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts)), float(np.percentile(ts, 10)), float(np.percentile(ts, 90)), len(ts)


def peak_mem(fn):
    """-> (working MiB = peak - allocated before the call, total peak MiB)."""
    sync(); gc.collect(); torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = fn()
    sync()
    pk = torch.cuda.max_memory_allocated()
    del out
    return (pk - base) / 2 ** 20, pk / 2 ** 20


def prec_ctx(prec):
    torch.backends.cuda.matmul.allow_tf32 = prec == "tf32"
    torch.backends.cudnn.allow_tf32 = True               # torch default (convs use TF32 unless disabled)
    st = contextlib.ExitStack()
    st.enter_context(torch.inference_mode())
    if prec == "bf16":
        st.enter_context(torch.autocast("cuda", dtype=torch.bfloat16))
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        st.enter_context(sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.MATH]))
    except ImportError:
        pass
    return st


def n_params(*mods):
    return int(sum(p.numel() for m in mods if m is not None for p in m.parameters()))


def flops_of(fn):
    try:
        from torch.utils.flop_counter import FlopCounterMode
        with FlopCounterMode(display=False) as fc:
            fn()
        return float(fc.get_total_flops())
    except Exception as e:                                # noqa: BLE001
        print(f"   [flops] failed: {e}", flush=True)
        return None


def profile_fn(fn, n=3, rows=18):
    """-> (table text, kernels per call, summed kernel time per call in ms)."""
    from torch.profiler import ProfilerActivity, profile
    fn(); sync()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(n):
            fn()
        sync()
    ka = prof.key_averages()
    txt = None
    for key in ("self_cuda_time_total", "self_device_time_total"):
        try:
            txt = ka.table(sort_by=key, row_limit=rows)
            break
        except Exception:                                 # noqa: BLE001
            continue
    nk, kt = 0, 0.0
    try:
        from torch.autograd import DeviceType
        for e in prof.events():
            if e.device_type == DeviceType.CUDA:
                nk += 1
                kt += float(e.time_range.elapsed_us())
    except Exception:                                     # noqa: BLE001
        pass
    return txt, nk / n, kt / n / 1e3


# ──────────────────────────────────────────────────────────────────────────────
# runners: prepare(B) -> inp (GPU), encode(inp) -> (latent, morph_idx, amp_idx), decode(lat, inp) -> field (flat)
# every inp carries truth / mu / sd per point (flat, field order) for the error check
# ──────────────────────────────────────────────────────────────────────────────
def _stats_arrays(samples, key_n):
    mu = np.concatenate([np.full(key_n(s), s["mu"], np.float32) for s in samples])
    sd = np.concatenate([np.full(key_n(s), s["sd"], np.float32) for s in samples])
    return mu, sd


class ConvRunner:
    family = "conv"

    def __init__(self, label, case, model, pool, tokens_per_sample, enc_mods, dec_mods, keep=None, note=""):
        self.label, self.case, self.model, self.pool = label, case, model, pool
        self.tokens_per_sample = int(tokens_per_sample)
        self.points_per_sample = int(np.prod(pool[0]["raw"].shape))
        self.params = dict(enc=n_params(*enc_mods), dec=n_params(*dec_mods))
        self.params["total"] = self.params["enc"] + self.params["dec"]
        self._keep, self.note, self.kind = keep, note, "conv"

    def prepare(self, B):
        s = [self.pool[i % len(self.pool)] for i in range(B)]
        x = np.stack([((q["raw"] - q["mu"]) / q["sd"]).astype(np.float32) for q in s])[:, None]
        mu, sd = _stats_arrays(s, lambda q: q["raw"].size)
        return dict(x=torch.from_numpy(x).cuda(), truth=torch.from_numpy(x.reshape(-1)).cuda(),
                    mu=torch.from_numpy(mu).cuda(), sd=torch.from_numpy(sd).cuda(), B=B,
                    tokens=B * self.tokens_per_sample, points=B * self.points_per_sample)

    def encode(self, inp):
        quant, _, toks, _ = self.model.encode(inp["x"])
        return quant, toks[0], toks[1]

    def decode(self, lat, inp):
        return self.model.decode(lat).reshape(-1)

    def close(self):
        if self._keep is not None:
            self._keep.close()


class GNNRunner:
    """kind: local (PatchGNNTokenizer, own decoder) | ctx (ContextTokenizer) | encctx (EncCtxTokenizer).
    variant flags: no_encctx (encode without the encoder-context hops), no_mixer (context decode without the
    token mixer), local_dec (the tokenizer's patch-local decoder instead of the context decoder)."""
    family = "gnn"

    def __init__(self, label, case, model, kind, pool, pair_chunk, note=""):
        self.label, self.case, self.model, self.kind, self.pool = label, case, model, kind, pool
        self.pair_chunk, self.note = int(pair_chunk), note
        self.tok = model if kind == "local" else model.tok
        self.no_encctx = self.no_mixer = self.local_dec = False
        tk = self.tok
        if kind == "local":
            self.params = dict(enc=n_params(tk.enc), dec=n_params(tk.dec, tk.head_m, tk.head_s))
        else:
            self.params = dict(enc=n_params(tk.enc, getattr(model, "enc_ctx", None)),
                               dec=n_params(model.dec, tk.head_m, tk.head_s))
        self.params["total"] = self.params["enc"] + self.params["dec"]
        self.tokens_per_sample = float(np.mean([len(s["geo"]["leaf_logh"]) for s in pool]))
        self.points_per_sample = float(np.mean([len(s["z"]) for s in pool]))

    def prepare(self, B):
        s = [self.pool[i % len(self.pool)] for i in range(B)]
        b = collate([with_values(q["geo"], q["idx"], q["z"]) for q in s])
        offs = np.cumsum([0] + [len(q["z"]) for q in s])
        vals = np.concatenate([q["z"] for q in s]).astype(np.float32)
        gidx = np.concatenate([np.where(q["idx"] >= 0, q["idx"] + o, -1) for q, o in zip(s, offs)])
        qg = np.concatenate([q["geo"]["q_gidx"] + o for q, o in zip(s, offs)])
        mu, sd = _stats_arrays(s, lambda q: len(q["z"]))
        n_q = int(b["n_q"])
        b = to_device(b, "cuda")
        b["n_q"] = n_q
        allv = bool((gidx >= 0).all())
        inp = dict(b=b, vals=torch.from_numpy(vals).cuda(), gidx=torch.from_numpy(gidx.clip(0)).cuda(),
                   all_valid=allv, qg=torch.from_numpy(qg).cuda(), N=int(offs[-1]),
                   truth=torch.from_numpy(vals).cuda(), mu=torch.from_numpy(mu).cuda(),
                   sd=torch.from_numpy(sd).cuda(), B=B, tokens=int(len(b["leaf_logh"])), points=int(offs[-1]))
        return inp

    # ----- encode
    def gather(self, inp):
        b = inp["b"]
        lv = inp["vals"][inp["gidx"]]
        return lv if inp["all_valid"] else torch.where(b["leaf_mask"], lv, torch.zeros((), device=lv.device))

    def _local_encode(self, pos, lv, mask):
        zs, mi, ai = [], [], []
        for i in range(0, pos.shape[0], LEGACY):
            e = self.tok.encode(pos[i:i + LEGACY], lv[i:i + LEGACY], mask[i:i + LEGACY])
            zs.append(e["latent"]); mi.append(e["morph_idx"]); ai.append(e["amp_idx"])
        return torch.cat(zs), torch.cat(mi), torch.cat(ai)

    def features(self, pos, lv, mask):
        return EncCtxTokenizer.features(self.model, pos, lv, mask, False)

    def encode(self, inp):
        b = inp["b"]
        lv = self.gather(inp)
        if self.kind == "local":
            return self._local_encode(b["leaf_pos"], lv, b["leaf_mask"])
        if self.kind == "encctx" and self.no_encctx:
            f = self.features(b["leaf_pos"], lv, b["leaf_mask"])
            return quantize(self.tok, pre_quant(self.tok, f))
        return self.model.tokens(b["leaf_pos"], lv, b["leaf_mask"], graph=b)

    # ----- decode
    def _local_decode(self, z, inp):
        b = inp["b"]
        pos, mask = b["leaf_pos"], b["leaf_mask"]
        chunk = max(1, min(LEGACY, (1 << 22) // pos.shape[1]))
        rec = torch.cat([self.tok.decode({"latent": z[i:i + chunk]}, pos[i:i + chunk])[0]
                         for i in range(0, z.shape[0], chunk)])
        out = torch.empty(inp["N"], device=rec.device, dtype=rec.dtype)
        if inp["all_valid"]:
            out[inp["gidx"].reshape(-1)] = rec.reshape(-1)
        else:
            out[inp["gidx"][mask]] = rec[mask]
        return out

    def decode(self, z, inp):
        if self.kind == "local" or self.local_dec:
            return self._local_decode(z, inp)
        r = self.model.decode(z, inp["b"], use_mixer=not self.no_mixer, chunk=self.pair_chunk)
        out = torch.empty(inp["N"], device=r.device, dtype=r.dtype)
        out[inp["qg"]] = r
        return out

    # ----- stage breakdown
    def enc_stages(self, inp):
        b = inp["b"]
        pos, mask = b["leaf_pos"], b["leaf_mask"]
        lv = self.gather(inp)
        st = [("gather values -> leaves", lambda: self.gather(inp))]
        tk = self.tok
        if self.kind == "local":
            st.append(("per-leaf GNN encoder + head + FSQ", lambda: self._local_encode(pos, lv, mask)))
            return st
        f = self.features(pos, lv, mask)
        st.append(("per-leaf GNN encoder", lambda: self.features(pos, lv, mask)))
        if self.kind == "encctx":
            fe = self.model.enc_ctx(f, b["leaf_logh"], b["leaf_logn"], b["e_src"], b["e_dst"], b["e_rel"], b["e_logr"])
            st.append(("encoder-context hops", lambda: self.model.enc_ctx(f, b["leaf_logh"], b["leaf_logn"], b["e_src"],
                                                                        b["e_dst"], b["e_rel"], b["e_logr"])))
        else:
            fe = f
        st.append(("head + FSQ", lambda: quantize(tk, pre_quant(tk, fe))))
        return st

    def dec_stages(self, z, inp):
        if self.kind == "local":
            return [("patch-local decoder (all slots) + scatter", lambda: self._local_decode(z, inp))]
        b, dec, tk, ch = inp["b"], self.model.dec, self.tok, self.pair_chunk

        def mixer():
            m0, s0 = tk.head_m(z)[:, 0], tk.head_s(z)[:, 0]
            return dec.leaf_context(z, m0, s0, b["leaf_logh"], b["leaf_logn"], b["e_src"], b["e_dst"], b["e_rel"],
                                    b["e_logr"], use_mixer=True)
        c, m, s = mixer()

        def field():
            P = b["p_leaf"].shape[0]
            return torch.cat([dec.field(c, b["p_leaf"][i:i + ch], b["p_u"][i:i + ch]) for i in range(0, P, ch)])
        shape = field()

        def blend():
            w = pou_weight(b["p_u"], dec.overlap, b["p_own"])
            f = m.float()[b["p_leaf"]] + s.float().exp()[b["p_leaf"]] * shape.float()
            n = b["n_q"]
            num = torch.zeros(n, device=f.device).index_add_(0, b["p_pt"], w * f)
            den = torch.zeros(n, device=f.device).index_add_(0, b["p_pt"], w)
            out = torch.empty(inp["N"], device=f.device)
            out[inp["qg"]] = num / den.clamp_min(1e-12)
            return out
        return [("stat heads + token mixer", mixer), ("FiLM field on PoU pairs", field), ("PoU blend + scatter", blend)]

    def close(self):
        pass


# ──────────────────────────────────────────────────────────────────────────────
# data pools and runner construction per case
# ──────────────────────────────────────────────────────────────────────────────
def ckpt_path(name):
    d = Path(AE) / name
    return str(d / "ckpt_best.pt") if (d / "ckpt_best.pt").exists() else str(d / "ckpt.pt")


def ctx_info(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return ck["config"], ck.get("step")


def riemann_pool(n_members=16, t=20):
    import h5py
    members = np.linspace(9820, 9999, n_members).round().astype(int)
    pool = []
    with h5py.File(RIEMANN_PATH, "r") as h:
        for mm in members:
            for f in p2d.CRP_VARS:
                m_, s_ = p2d.CRP_STATS_TOKENIZE[f]
                pool.append(dict(raw=np.asarray(h[f][int(mm), t], np.float32), mu=m_, sd=s_, name=f"{f}[{mm},{t}]"))
    return pool


def grid3d_pool(src, n_members):
    import h5py
    from ariadne.dataloader.region_streams_3d import Grid3DData
    data = Grid3DData(src)
    times = {"shear": [0, 2, 4], "tg": [0, 20, 30, 40, 50]}[src]
    pool = []
    with h5py.File(data.path, "r") as h:
        for mm in data.members["test"][:n_members]:
            for t in times:
                for f in data.fields:
                    mu, sd = data.stats[f]
                    pool.append(dict(raw=np.asarray(h[f][int(mm), t], np.float32), mu=mu, sd=sd, name=f"{f}[{mm},{t}]"))
    return data, pool


def grid_gnn_pool(pool, geo, carve):
    out = []
    for q in pool:
        z = ((q["raw"] - q["mu"]) / q["sd"]).astype(np.float32).ravel()
        out.append(dict(geo=geo, idx=carve, z=z, mu=q["mu"], sd=q["sd"]))
    return out


def riemann_geometry(ov, knn, timing=None):
    p, G0 = 4, 128
    nL = G0 // p
    t0 = time.perf_counter()
    gl = grid_leaves(nL, nL, p, 1.0 / G0)
    pos = np.broadcast_to(patch_positions(p), (nL * nL, p * p, 3))
    t1 = time.perf_counter()
    geo = leaves_geometry(pos, np.ones((nL * nL, p * p), bool), gl.carve, gl.centers, gl.halves, gl.levels,
                          gl.counts, gl.points, ov, knn, workers=NCPU)
    t2 = time.perf_counter()
    if timing is not None:
        timing.update(grid_timing(gl, geo, ov, knn, t1 - t0, t2 - t1))
    return gl, geo


def volume_geo(shape, p, dx, ov, knn, timing=None):
    D, H, W = shape
    t0 = time.perf_counter()
    gl = grid_leaves_3d(D // p, H // p, W // p, p, dx)
    L = len(gl.centers)
    pos = np.broadcast_to(patch_positions_3d(p), (L, p ** 3, 3))
    t1 = time.perf_counter()
    geo = leaves_geometry(pos, np.ones((L, p ** 3), bool), gl.carve, gl.centers, gl.halves, gl.levels, gl.counts,
                          gl.points, ov, knn, workers=NCPU)
    t2 = time.perf_counter()
    if timing is not None:
        timing.update(grid_timing(gl, geo, ov, knn, t1 - t0, t2 - t1))
    return gl, geo


def grid_timing(gl, geo, ov, knn, t_leaves, t_geo):
    """CPU cost of a whole-field grid geometry (built ONCE per resolution): leaves, kNN graph, PoU pairs."""
    t0 = time.perf_counter(); knn_edges(gl.centers, gl.halves, knn); t_knn = time.perf_counter() - t0
    q = np.asarray(gl.points)[geo["q_gidx"]]
    t0 = time.perf_counter(); pou_pairs(q, gl.centers, gl.halves, gl.levels, ov, own=geo["q_leaf"], workers=1)
    t_pou1 = time.perf_counter() - t0
    t0 = time.perf_counter(); pou_pairs(q, gl.centers, gl.halves, gl.levels, ov, own=geo["q_leaf"], workers=NCPU)
    t_poun = time.perf_counter() - t0
    z = np.zeros(len(gl.points), np.float32)
    t0 = time.perf_counter(); bb = collate([with_values(geo, gl.carve, z)]); t_col = time.perf_counter() - t0
    t0 = time.perf_counter(); to_device(bb, "cuda"); sync(); t_h2d = time.perf_counter() - t0
    return dict(leaves_s=t_leaves, knn_edges_s=t_knn, pou_pairs_1thr_s=t_pou1, pou_pairs_nthr_s=t_poun, threads=NCPU,
                leaves_geometry_total_s=t_geo, collate_s=t_col, h2d_s=t_h2d, n_leaves=len(gl.centers),
                n_edges=len(geo["e_src"]), n_pou_pairs=len(geo["p_pt"]), n_points=int(geo["n_q"]),
                pairs_per_point=len(geo["p_pt"]) / int(geo["n_q"]))


def mesh_pool(src_name, n_max, base_div, ov, knn, n_items, timing=None, n_timed=3):
    """ConeSource / NASACRMSource test items (the evals' linspace(0, n_test - 1, 8) picks), every field of an item
    one sample (item-major), with per-item geometry. timing: per-item CPU costs of the first n_timed items."""
    from ariadne.dataloader.pointcloud_patches import build_cells, canonical, field_stats, make_source
    src = make_source(src_name)
    fields = list(src.fields)
    stats = field_stats(src, fields=fields)
    items = np.linspace(0, src.n_items("test") - 1, 8).round().astype(int)[:n_items]
    pool, rows = [], []
    for k, i in enumerate(items):
        t0 = time.perf_counter()
        pts, vals = src.load_all("test", int(i), fields)
        t_io = time.perf_counter() - t0
        P = np.asarray(pts, np.float64)
        t0 = time.perf_counter(); cells = build_cells(pts, n_max, base_div); t_cells = time.perf_counter() - t0
        t0 = time.perf_counter(); pos, mask, idx = canonical(pts, cells, n_max); t_can = time.perf_counter() - t0
        t0 = time.perf_counter()
        geo = leaves_geometry(pos, mask, idx, cells.center, cells.half, cells.depth, cells.count, P, ov, knn,
                              workers=NCPU)
        t_geo = time.perf_counter() - t0
        zs = {}
        for f in fields:
            mu, sd = stats[f]
            zs[f] = ((vals[f].astype(np.float64) - mu) / sd).astype(np.float32)
            pool.append(dict(geo=geo, idx=idx, z=zs[f], mu=mu, sd=sd, item=int(i), field=f, pts=P))
        if timing is not None and k < n_timed:
            t0 = time.perf_counter(); knn_edges(cells.center, cells.half, knn); t_knn = time.perf_counter() - t0
            q = P[geo["q_gidx"]]
            t0 = time.perf_counter()
            pou_pairs(q, cells.center, cells.half, cells.depth, ov, own=geo["q_leaf"], workers=1)
            t_pou1 = time.perf_counter() - t0
            t0 = time.perf_counter()
            pou_pairs(q, cells.center, cells.half, cells.depth, ov, own=geo["q_leaf"], workers=NCPU)
            t_poun = time.perf_counter() - t0
            t0 = time.perf_counter(); bb = collate([with_values(geo, idx, zs[f]) for f in fields])
            t_col = time.perf_counter() - t0
            t0 = time.perf_counter(); to_device(bb, "cuda"); sync(); t_h2d = time.perf_counter() - t0
            dd = None
            if src_name == "cone":                              # the source's duplicate-node merge (cached per step)
                from ariadne.dataloader.pointcloud_patches import _dedup
                st = src.global_step("test", int(i))
                import h5py
                with h5py.File(src.path, "r") as h:
                    n, po = int(src.n_points[st]), int(src.point_offsets[st])
                    raw = h["VTKHDF"]["Points"][po:po + n, :2].astype(np.float32)
                t0 = time.perf_counter(); _dedup(raw, src.dedup_tol); dd = time.perf_counter() - t0
            rows.append(dict(item=int(i), n_points=len(P), n_leaves=len(cells), n_edges=len(geo["e_src"]),
                             n_pou_pairs=len(geo["p_pt"]), pairs_per_point=len(geo["p_pt"]) / max(1, int(geo["n_q"])),
                             io_s=t_io, dedup_s=dd, build_cells_s=t_cells, canonical_s=t_can, knn_edges_s=t_knn,
                             pou_pairs_1thr_s=t_pou1, pou_pairs_nthr_s=t_poun, leaves_geometry_total_s=t_geo,
                             collate_all_fields_s=t_col, h2d_all_fields_s=t_h2d, n_fields=len(fields), threads=NCPU))
    if timing is not None:
        timing["items"] = rows
        timing["mean"] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]
                          if isinstance(rows[0][k], (int, float)) and rows[0][k] is not None}
    return pool, fields, stats


def build_case(case, args, geo_timing):
    """-> list of runners for the case."""
    dev = torch.device("cuda")
    R = []
    if case == "riemann":
        pool = riemann_pool(args.n_riemann)
        if not args.no_conv:
            h = p2d.load_phaedra2d(dev)
            m = h.model
            R.append(ConvRunner("native 2D Phaedra (conv)", case, m, pool, 32 * 32,
                                [m.encoder, m.quant_conv, m.quantizer, m.approximate_continuous],
                                [m.post_quant_conv, m.decoder], note="AE_FSQ_4x4, EMA"))
        gt = {}
        gl, geo = riemann_geometry(0.5, 12, timing=gt)
        geo_timing["riemann (128^2, 4x4 leaves, overlap 0.5, knn 12)"] = gt
        gp = grid_gnn_pool(pool, geo, gl.carve)
        tok = load_tokenizer(f"{AE}/PatchTok_riemann_p4/ckpt.pt", dev)
        R.append(GNNRunner("PatchTok_riemann_p4 (patch-local)", case, tok, "local", gp, args.pair_chunk))
        for name, kind in (("CtxDec_riemann_p4_ftenc", "ctx"), ("CtxDec_riemann_p4_encctx", "encctx")):
            path = ckpt_path(name)
            cfg, _ = ctx_info(path)
            assert float(cfg["args"]["overlap"]) == 0.5 and int(cfg["args"]["knn"]) == 12
            R.append(GNNRunner(name, case, load_context_model(path, dev), kind, gp, args.pair_chunk))
    elif case in ("shear", "tg"):
        data, pool = grid3d_pool(case, args.n_grid3d)
        if not args.no_conv:
            from scripts.eval_patch_gnn_ae import load_conv
            cfgp, ckp = {"shear": (CFG / "model_ae_phaedra_3d_2x_ieushear.yaml",
                                   f"{AE}/Phaedra_IEUShear_2x/checkpoints/ariadne_IEUShear_2x_79750"),
                         "tg": (CFG / "model_ae_phaedra_3d_tg_16cubed.yaml",
                                f"{AE}/Phaedra_TG_16cubed/checkpoints/ariadne_TG_16cubed_79750")}[case]
            task, cm = load_conv(str(cfgp), ckp, dev)
            keep = contextlib.ExitStack(); keep.enter_context(task.ema.average_parameters())
            ntok = (data.G // 2) ** 3
            R.append(ConvRunner({"shear": "conv 2x (Phaedra_IEUShear_2x)", "tg": "conv tg16 (Phaedra_TG_16cubed)"}[case],
                                case, cm, pool, ntok, [cm.encoder, cm.quant_conv], [cm.post_quant_conv, cm.decoder],
                                keep=keep, note="EMA"))
        name = args.gnn_override.get(case) or {"shear": "CtxDec_shear_p2_encctx_lr1e4", "tg": "CtxDec_tg_p2_encctx"}[case]
        path = ckpt_path(name)
        cfg, _ = ctx_info(path)
        kind3d = "encctx" if cfg.get("enc_ctx_kw") else "ctx"
        ov, knn = float(cfg["args"]["overlap"]), int(cfg["args"]["knn"])
        gt = {}
        gl, geo = volume_geo(data.shape, 2, data.dx, ov, knn, timing=gt)
        geo_timing[f"{case} ({data.G}^3, 2^3 leaves, overlap {ov}, knn {knn})"] = gt
        gp = grid_gnn_pool(pool, geo, gl.carve)
        R.append(GNNRunner(name, case, load_context_model(path, dev), kind3d, gp, args.pair_chunk,
                           note=f"overlap {ov}"))
    elif case in ("cone16", "cone128", "nasa"):
        name = {"cone16": "CtxDec_cone", "cone128": "CtxDec_cone_n128", "nasa": "CtxDec_nasa_crm_ftenc"}[case]
        path = ckpt_path(name)
        cfg, _ = ctx_info(path)
        a = cfg["args"]
        ov, knn, n_max, bd = float(a["overlap"]), int(a["knn"]), int(a["n_max"]), float(a["base_div"])
        src = "nasa_crm" if case == "nasa" else "cone"
        gt = {}
        pool, fields, _ = mesh_pool(src, n_max, bd, ov, knn, args.n_mesh_items[case], timing=gt)
        geo_timing[f"{case} ({src}, n_max {n_max}, base_div {bd:g}, overlap {ov}, knn {knn}; per ITEM, "
                   f"{len(fields)} field(s))"] = gt
        R.append(GNNRunner(name, case, load_context_model(path, dev), "ctx", pool, args.pair_chunk,
                           note=f"n_max {n_max}, base_div {bd:g}, {len(fields)} field(s)/item"))
    else:
        raise ValueError(case)
    return R


# ──────────────────────────────────────────────────────────────────────────────
# measurement
# ──────────────────────────────────────────────────────────────────────────────
def rel_err(rec, inp):
    r = rec.float()
    num = ((r - inp["truth"]).abs() * inp["sd"]).sum()
    den = (inp["truth"] * inp["sd"] + inp["mu"]).abs().sum()
    return float(100 * num / den)


def measure(runner, B, prec, args, ref_idx=None, do_flops=False):
    """Full encode + decode timing at batch B and precision prec. -> record dict (+ indices for agreement)."""
    inp = runner.prepare(B)
    rec = dict(runner=runner.label, family=runner.family, case=runner.case, kind=runner.kind, prec=prec, B=B,
               tokens=inp["tokens"], points=inp["points"])
    with prec_ctx(prec):
        lat, mi, ai = runner.encode(inp)
        t = time_fn(lambda: runner.encode(inp), reps=args.reps)
        rec.update(enc_s=t[0], enc_p10=t[1], enc_p90=t[2], enc_n=t[3])
        rec["enc_mem_work_mib"], rec["enc_mem_peak_mib"] = peak_mem(lambda: runner.encode(inp))
        out = runner.decode(lat, inp)
        t = time_fn(lambda: runner.decode(lat, inp), reps=args.reps)
        rec.update(dec_s=t[0], dec_p10=t[1], dec_p90=t[2], dec_n=t[3])
        rec["dec_mem_work_mib"], rec["dec_mem_peak_mib"] = peak_mem(lambda: runner.decode(lat, inp))
        rec["relL1_pct"] = rel_err(out, inp)
        if do_flops:
            rec["enc_gflop"] = (flops_of(lambda: runner.encode(inp)) or float("nan")) / 1e9
            rec["dec_gflop"] = (flops_of(lambda: runner.decode(lat, inp)) or float("nan")) / 1e9
    mi, ai = mi.reshape(-1).cpu(), ai.reshape(-1).cpu()
    if ref_idx is not None:
        m0, a0 = ref_idx
        rec["tok_agree_both"] = float(((mi == m0) & (ai == a0)).float().mean())
        rec["tok_agree_morph"] = float((mi == m0).float().mean())
        rec["tok_agree_amp"] = float((ai == a0).float().mean())
        rec["amp_abs_dlevel_mean"] = float((ai.long() - a0.long()).abs().float().mean())
    for d in ("enc", "dec"):
        s = rec[f"{d}_s"]
        rec[f"{d}_samples_per_s"] = B / s
        rec[f"{d}_tokens_per_s"] = inp["tokens"] / s
        rec[f"{d}_points_per_s"] = inp["points"] / s
        rec[f"{d}_ms_per_sample"] = 1e3 * s / B
    del inp, lat, out
    return rec, (mi, ai)


def measure_parts(runner, B, prec, args):
    """Stage breakdown + ablation variants at batch B."""
    inp = runner.prepare(B)
    res = dict(runner=runner.label, case=runner.case, prec=prec, B=B, enc_stages={}, dec_stages={}, variants={})
    with prec_ctx(prec):
        for name, fn in runner.enc_stages(inp):
            res["enc_stages"][name] = time_fn(fn, reps=args.reps)[0]
        lat = runner.encode(inp)[0]
        for name, fn in runner.dec_stages(lat, inp):
            res["dec_stages"][name] = time_fn(fn, reps=args.reps)[0]
        if runner.kind == "encctx":
            runner.no_encctx = True
            try:
                res["variants"]["encode without encoder-context hops"] = time_fn(lambda: runner.encode(inp),
                                                                                 reps=args.reps)[0]
            finally:
                runner.no_encctx = False
        if runner.kind != "local":
            runner.no_mixer = True
            try:
                res["variants"]["decode without token mixer (PoU only)"] = time_fn(lambda: runner.decode(lat, inp),
                                                                                   reps=args.reps)[0]
            finally:
                runner.no_mixer = False
            runner.local_dec = True
            try:
                res["variants"]["decode with the patch-local decoder"] = time_fn(lambda: runner.decode(lat, inp),
                                                                                 reps=args.reps)[0]
            finally:
                runner.local_dec = False
        if runner.kind == "ctx" and not inp["all_valid"] and inp["b"]["leaf_mask"].shape[1] <= 16:
            # meshes at n_max <= 16 keep the padded 16384-leaf legacy chunks (bit-identical tokens to earlier runs);
            # the count-sorted, trimmed chunks of encode_leaves (used for n_max > 16) skip most of the padding
            b = inp["b"]
            lv = runner.gather(inp)
            res["variants"]["encode via encode_leaves (count-sorted, trimmed chunks)"] = time_fn(
                lambda: pcd.encode_leaves(runner.tok, b["leaf_pos"], lv, b["leaf_mask"]), reps=args.reps)[0]
            z2, m2, a2 = pcd.encode_leaves(runner.tok, b["leaf_pos"], lv, b["leaf_mask"])
            _, m1, a1 = runner.encode(inp)
            res["variants_token_agreement"] = float(((m1 == m2) & (a1 == a2)).float().mean())
        res["variants"]["encode (full)"] = time_fn(lambda: runner.encode(inp), reps=args.reps)[0]
        res["variants"]["decode (full)"] = time_fn(lambda: runner.decode(lat, inp), reps=args.reps)[0]
    del inp, lat
    return res


def run_profile(runner, B, prec, args, fh):
    inp = runner.prepare(B)
    out = {}
    with prec_ctx(prec):
        lat = runner.encode(inp)[0]
        for d, fn in (("encode", lambda: runner.encode(inp)), ("decode", lambda: runner.decode(lat, inp))):
            try:
                txt, nk, kt = profile_fn(fn)
                wall = time_fn(fn, reps=args.reps)[0] * 1e3
                out[d] = dict(kernels_per_call=nk, kernel_ms_per_call=kt, wall_ms=wall,
                              gpu_busy_frac=(kt / wall if wall > 0 else None))
                fh.write(f"\n\n===== {runner.label} | {d} | B={B} | {prec} | {nk:.0f} kernels/call, "
                         f"summed kernel time {kt:.2f} ms vs wall {wall:.2f} ms\n{txt}\n")
                fh.flush()
            except Exception as e:                        # noqa: BLE001
                out[d] = dict(error=repr(e))
    del inp, lat
    return out


def sweep(runner, blist, precs, args):
    recs, best = [], {}
    ref = {}
    for prec in precs:
        stop = False
        for B in blist:
            if stop:
                break
            err = None
            try:
                r, idx = measure(runner, B, prec, args, ref_idx=ref.get(B) if prec != "fp32" else None,
                                 do_flops=(B == 1 and prec == "fp32"))
            except torch.cuda.OutOfMemoryError:
                err = "OOM"
            except Exception as e:                        # noqa: BLE001
                err = repr(e)[:1000]
                traceback.print_exc()
            if err is not None:
                print(f"   {runner.label} B={B} {prec}: {err}", flush=True)
                recs.append(dict(runner=runner.label, family=runner.family, case=runner.case, prec=prec, B=B,
                                 oom=err == "OOM", error=err))
                gc.collect(); torch.cuda.empty_cache()
                break
            if prec == "fp32":
                ref[B] = idx
            recs.append(r)
            ag = f" agree {100 * r['tok_agree_both']:.2f}%" if "tok_agree_both" in r else ""
            print(f"   {runner.label:40s} {prec:5s} B={B:4d}  enc {1e3 * r['enc_s']:9.2f} ms ({r['enc_samples_per_s']:9.1f}/s, "
                  f"{r['enc_mem_work_mib']:8.0f} MiB)  dec {1e3 * r['dec_s']:9.2f} ms ({r['dec_samples_per_s']:9.1f}/s, "
                  f"{r['dec_mem_work_mib']:8.0f} MiB)  relL1 {r['relL1_pct']:.3f}%{ag}", flush=True)
            if max(r["enc_s"], r["dec_s"]) > args.max_call_s:
                stop = True
            gc.collect(); torch.cuda.empty_cache()
    return recs


def best_batch(recs, runner, prec, d):
    ok = [r for r in recs if r["runner"] == runner and r["prec"] == prec and not r.get("oom")]
    return max(ok, key=lambda r: r[f"{d}_samples_per_s"])["B"] if ok else None


# ──────────────────────────────────────────────────────────────────────────────
# the conv grid route on the Cone: interpolate to 128^2 -> 2D Phaedra -> interpolate back
# ──────────────────────────────────────────────────────────────────────────────
def conegrid(args):
    from ariadne.dataloader.pointcloud_patches import field_stats, make_source
    dev = torch.device("cuda")
    h = p2d.load_phaedra2d(dev)
    m = h.model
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
            with prec_ctx(prec):
                q = m.encode(x)[0]
                row[f"gpu_encode_s_{prec}_B{len(fields)}"] = time_fn(lambda: m.encode(x), reps=args.reps)[0]
                row[f"gpu_decode_s_{prec}_B{len(fields)}"] = time_fn(lambda: m.decode(q), reps=args.reps)[0]
                R = m.decode(q)[:, 0].float().cpu().numpy()
            if prec == "fp32":
                Rp = np.moveaxis(R.astype(np.float64), 0, -1) * std + mean
                t0 = time.perf_counter(); back = p2d._grid_to_points(xs, ys, Rp, P); t_out = time.perf_counter() - t0
                row["interp_out_s_all_fields"] = t_out
                row["relL1_pct_fields"] = {f: float(100 * np.abs(back[:, c] - V[:, c]).sum() / np.abs(V[:, c]).sum())
                                           for c, f in enumerate(fields)}
        rows.append(row)
        print(f"   [conegrid] item {i}: {len(P):,} pts  interp-in {t_in:.2f} s  interp-out {row['interp_out_s_all_fields']:.2f} s "
              f"(all {len(fields)} fields)  gpu enc/dec fp32 {1e3 * row[f'gpu_encode_s_fp32_B{len(fields)}']:.1f}/"
              f"{1e3 * row[f'gpu_decode_s_fp32_B{len(fields)}']:.1f} ms  relL1 {row['relL1_pct_fields']}", flush=True)
    mean_row = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if isinstance(rows[0][k], (int, float))}
    return dict(items=rows, mean=mean_row, fields=fields, tokens_per_field=1024,
                note="griddata linear (Delaunay on merged points) + nearest fill -> 128^2 -> 2D Phaedra (B = 4 fields) "
                     "-> RegularGridInterpolator back; interpolation times are for all 4 fields together")


# ──────────────────────────────────────────────────────────────────────────────
# torch.compile
# ──────────────────────────────────────────────────────────────────────────────
def compile_bench(runner, Bs, args):
    import torch._dynamo as dyn
    dyn.config.cache_size_limit = 256
    out = []
    for B in Bs:
        for mode in args.compile_modes:
            if mode == "reduce-overhead" and B != 1:
                continue
            inp = runner.prepare(B)
            rec = dict(runner=runner.label, family=runner.family, case=runner.case, B=B, prec="bf16", mode=mode)
            try:
                dyn.reset()
                with prec_ctx("bf16"):
                    enc_c = torch.compile(runner.encode, mode=None if mode == "default" else mode, dynamic=False)
                    dec_c = torch.compile(runner.decode, mode=None if mode == "default" else mode, dynamic=False)
                    # CUDA graphs (reduce-overhead) reuse their output buffers: mark each step, clone what is kept
                    mark = getattr(torch.compiler, "cudagraph_mark_step_begin", lambda: None)

                    def run_enc():
                        mark(); return enc_c(inp)
                    t0 = time.perf_counter(); lat = run_enc()[0].clone(); sync(); rec["enc_compile_s"] = time.perf_counter() - t0

                    def run_dec():
                        mark(); return dec_c(lat, inp)
                    t0 = time.perf_counter(); run_dec(); sync(); rec["dec_compile_s"] = time.perf_counter() - t0
                    rec["enc_s"] = time_fn(run_enc, reps=args.reps)[0]
                    rec["dec_s"] = time_fn(run_dec, reps=args.reps)[0]
                    rec["enc_eager_s"] = time_fn(lambda: runner.encode(inp), reps=args.reps)[0]
                    rec["dec_eager_s"] = time_fn(lambda: runner.decode(lat, inp), reps=args.reps)[0]
                    rec["relL1_pct"] = rel_err(run_dec().clone(), inp)
                print(f"   [compile {mode}] {runner.label:40s} B={B:4d}  enc {1e3 * rec['enc_s']:.2f} ms (eager "
                      f"{1e3 * rec['enc_eager_s']:.2f})  dec {1e3 * rec['dec_s']:.2f} ms (eager {1e3 * rec['dec_eager_s']:.2f})  "
                      f"compile {rec['enc_compile_s']:.0f}+{rec['dec_compile_s']:.0f} s", flush=True)
            except Exception as e:                        # noqa: BLE001
                rec["error"] = repr(e)[:2000]
                print(f"   [compile {mode}] {runner.label} B={B}: FAILED {repr(e)[:400]}", flush=True)
                traceback.print_exc()
            out.append(rec)
            del inp
            gc.collect(); torch.cuda.empty_cache()
    return out


# ──────────────────────────────────────────────────────────────────────────────
def selfcheck(runners):
    """Patched reductions vs the original code in fp32, on the first context runner at B=1. CUDA index_add_ uses
    atomics (summation order not deterministic), so the original is also run twice: the patched-vs-original
    difference must be at the original-vs-original (run-to-run) level, and the tokens identical."""
    for r in runners:
        if r.family != "gnn" or r.kind == "local":
            continue
        inp = r.prepare(1)
        with prec_ctx("fp32"):
            uninstall_patches()
            try:
                z0, m0, a0 = r.encode(inp); d0 = r.decode(z0, inp)
                d0b = r.decode(z0, inp)
            finally:
                install_patches()
            z1, m1, a1 = r.encode(inp); d1 = r.decode(z1, inp)
        same_tok = bool(torch.equal(m0, m1) and torch.equal(a0, a1))
        run2run = float((d0 - d0b).abs().max())
        patched = float((d0 - d1).abs().max())
        ok = same_tok and patched <= max(4 * run2run, 1e-6)
        print(f"[selfcheck] {r.label}: tokens identical {same_tok}; decode max|patched - original| {patched:.3g}, "
              f"original run-to-run {run2run:.3g} -> {'OK' if ok else 'MISMATCH'}", flush=True)
        return dict(ok=ok, tokens_identical=same_tok, max_abs_patched_vs_original=patched, max_abs_run_to_run=run2run,
                    runner=r.label)
    return None


BLISTS = {"riemann": [1, 4, 16, 64, 256], "tg": [1, 4, 16, 64], "shear": [1, 2, 4, 8, 16],
          "cone16": [1, 4, 8, 16], "cone128": [1, 4, 8, 16], "nasa": [1, 2, 4, 8]}
COMPILE_B = {"riemann": [1, 64], "tg": [1, 16], "shear": [1, 4], "cone16": [1, 4]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", required=True,
                    choices=["riemann", "tg", "shear", "cone16", "cone128", "nasa", "conegrid"])
    ap.add_argument("--out", default=str(ROOT / "renders" / "speed_benchmark"))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--precs", nargs="+", default=["fp32", "tf32", "bf16"])
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--max-call-s", type=float, default=6.0, help="stop growing B once a call takes longer")
    ap.add_argument("--pair-chunk", type=int, default=262144, help="PoU pair chunk (the evals' default)")
    ap.add_argument("--n-riemann", type=int, default=16)
    ap.add_argument("--n-grid3d", type=int, default=4)
    ap.add_argument("--geometry", action="store_true", help="(always recorded for the cases run; flag kept for clarity)")
    ap.add_argument("--no-conv", action="store_true")
    ap.add_argument("--no-parts", action="store_true")
    ap.add_argument("--no-profile", action="store_true")
    ap.add_argument("--compile-only", action="store_true")
    ap.add_argument("--compile-modes", nargs="+", default=["default", "reduce-overhead"])
    ap.add_argument("--max-b", type=int, default=None, help="cap the batch sweep (smoke tests)")
    ap.add_argument("--gnn-override", nargs="*", default=[], help="CASE=AE_DIR_NAME: another context checkpoint "
                    "for the shear / tg case (e.g. shear=CtxDec_shear_p2_ov05)")
    ap.add_argument("--n-mesh", type=int, default=None, help="override the number of mesh items (smoke tests)")
    args = ap.parse_args()
    args.gnn_override = dict(x.split("=", 1) for x in args.gnn_override)
    args.n_mesh_items = {"cone16": 4, "cone128": 4, "nasa": 8}
    if args.n_mesh:
        args.n_mesh_items = {k: args.n_mesh for k in args.n_mesh_items}
    if args.max_b:
        for k in BLISTS:
            BLISTS[k] = [b for b in BLISTS[k] if b <= args.max_b]
        for k in COMPILE_B:
            COMPILE_B[k] = [b for b in COMPILE_B[k] if b <= args.max_b]
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    install_patches()
    env = dict(torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
               host=os.uname().nodename, cpus=NCPU, cudnn=torch.backends.cudnn.version(),
               job=os.environ.get("SLURM_JOB_ID"), node=os.environ.get("SLURMD_NODENAME"))
    print(f"[env] {env}", flush=True)
    res = dict(env=env, args={k: v for k, v in vars(args).items()}, records=[], parts=[], profile={}, geometry={},
               params={}, compile=[], selfcheck=None, conegrid=None)
    raw = out / f"raw_{args.tag}.json"

    def save():
        raw.write_text(json.dumps(res, indent=1, default=float))
    prof_fh = open(out / f"profile_{args.tag}.txt", "w") if not (args.no_profile or args.compile_only) else None
    for case in args.cases:
        if case == "conegrid":
            if not args.compile_only:
                print("\n#### conegrid (interpolate -> 2D Phaedra -> interpolate back, Cone)", flush=True)
                res["conegrid"] = conegrid(args)
                save()
            continue
        print(f"\n#### {case}", flush=True)
        t0 = time.time()
        runners = build_case(case, args, res["geometry"])
        print(f"   built {len(runners)} runners in {time.time() - t0:.0f} s; geometry {json.dumps(res['geometry'], default=float)[:600]}",
              flush=True)
        for r in runners:
            res["params"][r.label] = dict(r.params, tokens_per_sample=r.tokens_per_sample,
                                          points_per_sample=r.points_per_sample, family=r.family, kind=r.kind,
                                          case=r.case, note=r.note)
        if res["selfcheck"] is None and not args.compile_only:
            res["selfcheck"] = selfcheck(runners)
        for r in runners:
            if args.compile_only:
                if case in COMPILE_B:
                    res["compile"] += compile_bench(r, COMPILE_B[case], args)
                    save()
                continue
            print(f"\n== {r.label}  params enc {r.params['enc']:,} dec {r.params['dec']:,}  tokens/sample "
                  f"{r.tokens_per_sample:,.0f}  points/sample {r.points_per_sample:,.0f}", flush=True)
            recs = sweep(r, BLISTS[case], args.precs, args)
            res["records"] += recs
            save()
            if r.family == "gnn" and not args.no_parts:
                for prec in ("fp32", "bf16"):
                    for B in sorted({1, best_batch(recs, r.label, prec, "dec") or 1}):
                        err = None
                        try:
                            res["parts"].append(measure_parts(r, B, prec, args))
                        except torch.cuda.OutOfMemoryError:
                            err = "OOM"
                        except Exception as e:            # noqa: BLE001
                            err = repr(e)[:1000]
                            traceback.print_exc()
                        if err is not None:
                            res["parts"].append(dict(runner=r.label, prec=prec, B=B, oom=err == "OOM", error=err))
                        gc.collect(); torch.cuda.empty_cache()
                save()
            if prof_fh is not None:
                for B in sorted({1, best_batch(recs, r.label, "bf16", "dec") or 1}):
                    try:
                        res["profile"][f"{r.label}|B={B}|bf16"] = run_profile(r, B, "bf16", args, prof_fh)
                    except Exception as e:                # noqa: BLE001
                        res["profile"][f"{r.label}|B={B}|bf16"] = dict(error=repr(e)[:1000])
                    gc.collect(); torch.cuda.empty_cache()
                save()
        for r in runners:
            r.close()
        del runners
        gc.collect(); torch.cuda.empty_cache()
    if prof_fh is not None:
        prof_fh.close()
    save()
    print("wrote", raw, flush=True)


if __name__ == "__main__":
    main()
