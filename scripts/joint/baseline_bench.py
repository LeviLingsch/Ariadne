#!/usr/bin/env python
"""Throughput / memory benchmark for the learned-token-set baseline (BASELINE_DESIGN.md section 4). Prototype only:
the model below is the design's architecture with synthetic inputs, not the training code.

Model (UPT-style encoder, Alkin et al. NeurIPS 2024; AROMA-style local query decoder, Serrano et al. NeurIPS 2024):
  points  --> supernode pooling (each point -> its k_enc nearest supernodes; message MLP on [value, dim3, PE(rel/h)],
              mean at the supernode)                                                   one supernode per Ariadne leaf
  tokens  --> encoder transformer (global self-attention within the window, packed varlen flash attention)
          --> head (fp32) --> Ariadne's quantize(): cosine VQ 8,192 x 8 + amplitude FSQ 1,024 = 23 bits per token
  z       --> decoder transformer (global within the window) --> query cross-attention:
              'local'  : each query attends to its k_dec nearest tokens, keys/values biased by PE((x_q - s_j) / h_j)
              'global' : UPT's perceiver, each query attends to every token of its window (absolute PE queries)

Synthetic micro-batches replay the shapes logged by Ariadne's final run (leaves, encoded points, scored points and
windows per type per micro-batch; train_16245879.out), so the per-step cost is measured on the real size mix.

  python scripts/joint/baseline_bench.py --log $SCRATCH/ariadne/joint_runs/Ariadne_v2q_F_vq8192/train_16245879.out \
      --out $SCRATCH/ariadne/baseline/bench.json [--decoders local,global] [--samples 40]
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F

from ariadne.joint.vq import CosineVQ
from ariadne.model.building_blocks.quantizers.fsq_quant import FSQ
from ariadne.model.mixed_precision import run_fp32
from ariadne.model.patch_encoder_context import quantize

try:
    from torch.nn.attention.varlen import varlen_attn
except ImportError:                         # older torch: per-window SDPA
    varlen_attn = None
USE_VARLEN = True


def attn_packed(q, k, v, cu_q, cu_k, mq, mk):
    """Attention of packed sequences: q (Tq, H, D), k / v (Tk, H, D); window i = rows cu[i]:cu[i+1]."""
    if USE_VARLEN and varlen_attn is not None and q.is_cuda and q.dtype in (torch.bfloat16, torch.float16):
        return varlen_attn(q, k, v, cu_q, cu_k, mq, mk)
    out = []
    cq, ck = cu_q.tolist(), cu_k.tolist()
    for i in range(len(cq) - 1):
        o = F.scaled_dot_product_attention(q[cq[i]:cq[i + 1]].transpose(0, 1)[None], k[ck[i]:ck[i + 1]].transpose(0, 1)[None],
                                           v[ck[i]:ck[i + 1]].transpose(0, 1)[None])
        out.append(o[0].transpose(0, 1))
    return torch.cat(out)


class FourierPE(nn.Module):
    def __init__(self, n_freq, lo, hi, dim_in=3):
        super().__init__()
        self.register_buffer("f", (2.0 ** torch.linspace(lo, hi, n_freq)) * math.pi, persistent=False)
        self.out_dim = 2 * n_freq * dim_in

    def forward(self, x):
        a = x.float()[..., None] * self.f
        return torch.cat([a.sin(), a.cos()], dim=-1).flatten(-2)


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))


class Block(nn.Module):
    """Pre-norm transformer block, self-attention over each window's tokens (packed)."""

    def __init__(self, d, heads, ratio=4):
        super().__init__()
        self.h = heads
        self.n1, self.qkv, self.o = nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.n2, self.mlp = nn.LayerNorm(d), mlp(d, ratio * d, d)

    def forward(self, x, cu, m):
        T, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(T, 3, self.h, d // self.h).unbind(1)
        x = x + self.o(attn_packed(q, k, v, cu, cu, m, m).reshape(T, d))
        return x + self.mlp(self.n2(x))


class GlobalCross(nn.Module):
    """UPT perceiver block: queries attend to every token of their window."""

    def __init__(self, d, heads, ratio=4):
        super().__init__()
        self.h = heads
        self.nq, self.nk = nn.LayerNorm(d), nn.LayerNorm(d)
        self.q, self.kv, self.o = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)
        self.n2, self.mlp = nn.LayerNorm(d), mlp(d, ratio * d, d)

    def forward(self, xq, xt, ctx):
        Q, d = xq.shape
        q = self.q(self.nq(xq)).view(Q, self.h, d // self.h)
        k, v = self.kv(self.nk(xt)).view(xt.shape[0], 2, self.h, d // self.h).unbind(1)
        xq = xq + self.o(attn_packed(q, k, v, ctx["cu_q"], ctx["cu_t"], ctx["max_q"], ctx["max_t"]).reshape(Q, d))
        return xq + self.mlp(self.n2(xq))


class LocalCross(nn.Module):
    """AROMA-style local block: each query attends to its k nearest tokens; keys / values get a relative-position
    term PE((x_q - s_j) / h_j) (scale-invariant)."""

    def __init__(self, d, heads, n_rel, ratio=4):
        super().__init__()
        self.h = heads
        self.nq, self.nk = nn.LayerNorm(d), nn.LayerNorm(d)
        self.q, self.kv, self.rel, self.o = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(n_rel, 2 * d), nn.Linear(d, d)
        self.n2, self.mlp = nn.LayerNorm(d), mlp(d, ratio * d, d)

    def forward(self, xq, xt, ctx):
        Q, d = xq.shape
        nbr, rpe = ctx["nbr"], ctx["rel_pe"]
        K, H, dh = nbr.shape[1], self.h, d // self.h
        q = self.q(self.nq(xq)).view(Q, H, dh)
        kv = self.kv(self.nk(xt))
        rk, rv = self.rel(rpe).chunk(2, dim=-1)
        k = (kv[:, :d][nbr] + rk).view(Q, K, H, dh)
        v = (kv[:, d:][nbr] + rv).view(Q, K, H, dh)
        a = (torch.einsum("qhd,qkhd->qhk", q, k) * dh ** -0.5).float().softmax(-1).to(v.dtype)
        xq = xq + self.o(torch.einsum("qhk,qkhd->qhd", a, v).reshape(Q, d))
        return xq + self.mlp(self.n2(xq))


class QuantHolder(nn.Module):
    """The attributes Ariadne's patch_encoder_context.quantize() reads (morph_q, amp_q, nm, fsq_scale, amp_scale), with
    Ariadne's codebooks: cosine VQ 8,192 x 8 (joint/vq.py) + 1-D amplitude FSQ at 1,024 levels."""

    def __init__(self, num_codes=8192, code_dim=8, amp_L=1024, fsq_scale=10.0, amp_scale=0.1):
        super().__init__()
        self.morph_q = CosineVQ(num_codes=num_codes, dim=code_dim, scale=fsq_scale)
        self.amp_q = FSQ(levels=[int(amp_L)], dim=1, scale=amp_scale)
        self.nm, self.fsq_scale, self.amp_scale, self.amp_L = int(code_dim), float(fsq_scale), float(amp_scale), int(amp_L)


class TokenSetBaseline(nn.Module):
    def __init__(self, d=256, heads=8, enc_depth=7, dec_depth=7, cross_depth=2, d_pool=128, decoder="local",
                 code_dim=8, num_codes=8192, amp_L=1024):
        super().__init__()
        self.decoder = decoder
        self.rel_pe = FourierPE(6, -2, 3)                      # (x - s) / h, |.| ~ 0..3
        self.abs_pe = FourierPE(10, 0, 9)                      # window-relative position / item extent
        self.val = mlp(2, d_pool, d_pool)                      # [y, dim3]
        self.msg = nn.Sequential(nn.Linear(d_pool + self.rel_pe.out_dim, 2 * d_pool), nn.GELU(),
                                 nn.Linear(2 * d_pool, d_pool), nn.GELU(), nn.Linear(d_pool, d_pool))
        self.enc_in = nn.Linear(d_pool + self.abs_pe.out_dim + 3, d)        # + [log h, log n, dim3]
        self.enc = nn.ModuleList([Block(d, heads) for _ in range(enc_depth)])
        self.enc_out = nn.LayerNorm(d)
        self.head = nn.Linear(d, code_dim + 1)
        self.tok = QuantHolder(num_codes, code_dim, amp_L)
        self.head_m, self.head_s = mlp(code_dim + 1, 64, 1), mlp(code_dim + 1, 64, 1)   # aux (local mean / log-std)
        self.dec_in = nn.Linear(code_dim + 1 + self.abs_pe.out_dim + 3, d)
        self.dec = nn.ModuleList([Block(d, heads) for _ in range(dec_depth)])
        self.query = nn.Sequential(nn.Linear(self.abs_pe.out_dim + 1, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.cross = nn.ModuleList([(LocalCross(d, heads, self.rel_pe.out_dim) if decoder == "local" else GlobalCross(d, heads))
                                    for _ in range(cross_depth)])
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))

    def encode(self, b):
        x = self.val(torch.stack([b["y"], b["pt_dim3"]], -1))
        rel = (b["x"][b["e_pt"]] - b["s"][b["e_sn"]]) / b["h"][b["e_sn"], None]
        m = self.msg(torch.cat([x[b["e_pt"]], self.rel_pe(rel).to(x.dtype)], -1))
        L = b["s"].shape[0]
        pooled = torch.zeros(L, m.shape[1], device=m.device, dtype=torch.float32).index_add_(0, b["e_sn"], m.float())
        pooled = pooled / torch.bincount(b["e_sn"], minlength=L).clamp_min(1)[:, None]
        geo = torch.stack([b["h"].log(), b["logn"], b["sn_dim3"]], -1)
        t = self.enc_in(torch.cat([pooled, self.abs_pe(b["s"]), geo], -1))
        for blk in self.enc:
            t = blk(t, b["cu_t"], b["max_t"])
        zpre = run_fp32(self.head, self.enc_out(t))
        z, mi, ai = quantize(self.tok, zpre)
        return z, mi, ai

    def decode(self, z, b):
        geo = torch.stack([b["h"].log(), b["logn"], b["sn_dim3"]], -1)
        t = self.dec_in(torch.cat([z, self.abs_pe(b["s"]), geo], -1))
        for blk in self.dec:
            t = blk(t, b["cu_t"], b["max_t"])
        xq = self.query(torch.cat([self.abs_pe(b["xq"]), b["q_dim3"][:, None]], -1))
        ctx = dict(cu_q=b["cu_q"], cu_t=b["cu_t"], max_q=b["max_q"], max_t=b["max_t"])
        if self.decoder == "local":
            ctx["nbr"] = b["q_nbr"]
            rel = (b["xq"][:, None, :] - b["s"][b["q_nbr"]]) / b["h"][b["q_nbr"]][..., None]
            ctx["rel_pe"] = self.rel_pe(rel).to(xq.dtype)
        for blk in self.cross:
            xq = blk(xq, t, ctx)
        return self.out(xq)[:, 0].float()


# ──────────────────────────────────────────────────────────────────────────────
# synthetic batches with the logged shapes
# ──────────────────────────────────────────────────────────────────────────────
def knn_in_windows(xq, s, cu_q, cu_t, k, chunk=8192):
    """Indices (Q, k) of each query's k nearest tokens within its window (brute force, chunked)."""
    out = torch.empty(xq.shape[0], k, dtype=torch.long, device=xq.device)
    cq, ct = cu_q.tolist(), cu_t.tolist()
    for w in range(len(cq) - 1):
        S = s[ct[w]:ct[w + 1]]
        kk = min(k, S.shape[0])
        for a in range(cq[w], cq[w + 1], chunk):
            e = min(a + chunk, cq[w + 1])
            idx = torch.cdist(xq[a:e], S).topk(kk, largest=False).indices + ct[w]
            if kk < k:
                idx = torch.cat([idx, idx[:, :1].expand(-1, k - kk)], 1)
            out[a:e] = idx
    return out


def synth_batch(windows, dim3, dev, k_enc=4, k_dec=16):
    """windows: [(L tokens, N encoded points, Q scored points)] -> batch dict on dev (+ kNN time)."""
    xs, ss, ys, hs = [], [], [], []
    cu_t, cu_p, cu_q, qsel = [0], [0], [0], []
    D = 3 if dim3 else 2
    for L, N, Q in windows:
        x = torch.rand(N, 3, device=dev) - 0.5
        if not dim3:
            x[:, 2] = 0
        s = x[torch.randperm(N, device=dev)[:L]].clone()
        xs.append(x); ss.append(s); ys.append(torch.randn(N, device=dev))
        hs.append(torch.full((L,), 0.5 * (1.0 / L) ** (1.0 / D), device=dev))
        qsel.append(torch.arange(Q, device=dev) + cu_p[-1])
        cu_t.append(cu_t[-1] + L); cu_p.append(cu_p[-1] + N); cu_q.append(cu_q[-1] + Q)
    b = dict(x=torch.cat(xs), s=torch.cat(ss), y=torch.cat(ys), h=torch.cat(hs))
    i32 = lambda a: torch.tensor(a, dtype=torch.int32, device=dev)      # noqa: E731
    b["cu_t"], b["cu_q"], cu_p_t = i32(cu_t), i32(cu_q), i32(cu_p)
    b["max_t"] = max(w[0] for w in windows); b["max_q"] = max(w[2] for w in windows)
    T, P = cu_t[-1], cu_p[-1]
    b["logn"] = torch.full((T,), math.log(max(1.0, P / T)), device=dev)
    b["sn_dim3"] = torch.full((T,), float(dim3), device=dev)
    b["pt_dim3"] = torch.full((P,), float(dim3), device=dev)
    q = torch.cat(qsel)
    b["xq"], b["q_dim3"], b["q_val"] = b["x"][q], b["pt_dim3"][q], b["y"][q]
    torch.cuda.synchronize(dev); t0 = time.time()
    nn_pt = knn_in_windows(b["x"], b["s"], cu_p_t, b["cu_t"], k_enc)
    b["e_pt"] = torch.arange(P, device=dev).repeat_interleave(k_enc)
    b["e_sn"] = nn_pt.reshape(-1)
    b["q_nbr"] = knn_in_windows(b["xq"], b["s"], b["cu_q"], b["cu_t"], k_dec)
    torch.cuda.synchronize(dev)
    return b, time.time() - t0


def parse_log(path):
    pat = re.compile(r"\[step\s+(\d+) B\] (\w+)\s+loss .*?\| (\d+) win n_max (\w+) \| scored ([\d,]+) enc ([\d,]+) pts / ([\d,]+) leaves")
    recs = defaultdict(list)
    for line in open(path):
        m = pat.search(line)
        if m:
            _, t, nw, _, sc, enc, lv = m.groups()
            recs[t].append((int(nw), int(sc.replace(",", "")), int(enc.replace(",", "")), int(lv.replace(",", ""))))
    return recs


def windows_of(rec):
    nw, sc, enc, lv = rec
    return [(max(1, lv // nw), max(1, enc // nw), max(1, sc // nw))] * nw


def n_params(m):
    return int(sum(p.numel() for p in m.parameters()))


def main():
    global USE_VARLEN
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--decoders", default="local,global")
    ap.add_argument("--samples", type=int, default=40, help="logged micro-batch shapes per type")
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--enc-depth", type=int, default=7)
    ap.add_argument("--dec-depth", type=int, default=7)
    ap.add_argument("--cross-depth", type=int, default=2)
    ap.add_argument("--no-varlen", action="store_true")
    ap.add_argument("--budget-min", type=float, default=24.0, help="stop timing new configurations after this")
    a = ap.parse_args()
    USE_VARLEN = not a.no_varlen
    T_START = time.time()
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(0); random.seed(0)
    res = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, varlen=bool(USE_VARLEN and varlen_attn),
               config=vars(a), train={}, eval={})
    print(json.dumps({k: res[k] for k in ("gpu", "torch", "varlen")}), flush=True)
    recs = parse_log(a.log)
    types = ["grid2d", "grid3d", "mesh2d", "surface3d", "volume3d"]
    dim3 = dict(grid2d=0, grid3d=1, mesh2d=0, surface3d=1, volume3d=1)
    sample = {t: random.Random(1).sample(recs[t], min(a.samples, len(recs[t]))) for t in types}
    for dec in a.decoders.split(","):
        model = TokenSetBaseline(d=a.d, enc_depth=a.enc_depth, dec_depth=a.dec_depth, cross_depth=a.cross_depth,
                                 decoder=dec).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
        R = res["train"][dec] = dict(params=n_params(model), per_type={})
        print(f"[bench] decoder {dec}: {n_params(model):,} params", flush=True)
        model.train()
        for t in types:
            times, knn_t, peaks = [], [], []
            for j, rec in enumerate(sample[t]):
                if time.time() - T_START > a.budget_min * 60:
                    break
                b, tk = synth_batch(windows_of(rec), dim3[t], dev)
                torch.cuda.reset_peak_memory_stats(dev)
                reps = 2 if j < 2 else 1                  # the first shapes also warm up kernels
                for r in range(reps):
                    torch.cuda.synchronize(dev); t0 = time.time()
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        z, mi, ai = model.encode(b)
                        out = model.decode(z, b)
                    loss = (out - b["q_val"]).abs().mean()
                    c = model.tok.morph_q.pop_commit()
                    if c is not None:
                        loss = loss + c
                    loss.backward()
                    torch.cuda.synchronize(dev)
                    dt = time.time() - t0
                if j >= 1:
                    times.append(dt); knn_t.append(tk)
                peaks.append(torch.cuda.max_memory_allocated(dev) / 2 ** 30)
                opt.zero_grad(set_to_none=True)
                del b, z, out, loss
            st = dict(n=len(times), ms_mean=1e3 * sum(times) / max(1, len(times)), ms_max=1e3 * max(times or [0]),
                      knn_ms_mean=1e3 * sum(knn_t) / max(1, len(knn_t)), peak_gb_max=max(peaks or [0]),
                      leaves_mean=sum(r[3] for r in sample[t]) / len(sample[t]))
            R["per_type"][t] = st
            print(f"[bench] {dec:6s} {t:10s} fwd+bwd {st['ms_mean']:7.1f} ms (max {st['ms_max']:.1f}) | knn {st['knn_ms_mean']:.1f} ms "
                  f"| peak {st['peak_gb_max']:.2f} GB | {st['n']} shapes, mean {st['leaves_mean']:.0f} tokens", flush=True)
        # optimizer step
        for p in model.parameters():
            p.grad = torch.zeros_like(p)
        torch.cuda.synchronize(dev); t0 = time.time()
        for _ in range(10):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        torch.cuda.synchronize(dev)
        R["opt_ms"] = 1e3 * (time.time() - t0) / 10
        step = sum(R["per_type"][t]["ms_mean"] for t in types) + R["opt_ms"]
        R["step_ms_model"] = step
        R["steps_per_s_model"] = 1e3 / step
        print(f"[bench] {dec}: model step {step:.0f} ms -> {1e3 / step:.2f} it/s (excl. data / logging / kNN on GPU "
              f"{sum(R['per_type'][t]['knn_ms_mean'] for t in types):.0f} ms)", flush=True)

        # whole-item inference (eval): one field
        model.eval()
        items = dict(nasa_crm=([(38523, 454404, 454404)], 1), grid64=([(32768, 262144, 262144)], 1),
                     cone2d=([(16866, 196931, 196931)], 0), waverider=([(28312, 262144, 262144)], 1),
                     grid128_2d=([(1024, 16384, 16384)] * 16, 0), tg32=([(4096, 32768, 32768)] * 4, 1),
                     crm_windowed=([(4000, 48000, 48000)] * 10, 1), grid64_windowed=([(8000, 64000, 32768)] * 8, 1))
        E = res["eval"][dec] = {}
        for name, (ws, d3) in items.items():
            if time.time() - T_START > (a.budget_min + 3) * 60:
                break
            try:
                b, tk = synth_batch(ws, d3, dev)
                torch.cuda.reset_peak_memory_stats(dev)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    for r in range(2):
                        torch.cuda.synchronize(dev); t0 = time.time()
                        z, mi, ai = model.encode(b)
                        out = model.decode(z, b)
                        torch.cuda.synchronize(dev)
                        dt = time.time() - t0
                E[name] = dict(ms=1e3 * dt, knn_ms=1e3 * tk, peak_gb=torch.cuda.max_memory_allocated(dev) / 2 ** 30,
                               windows=len(ws), tokens=sum(w[0] for w in ws), points=sum(w[1] for w in ws))
                print(f"[bench] eval {dec:6s} {name:16s} {E[name]['ms']:8.1f} ms (+knn {E[name]['knn_ms']:.0f} ms) "
                      f"peak {E[name]['peak_gb']:.2f} GB", flush=True)
                del b, z, out
            except torch.cuda.OutOfMemoryError as e:
                E[name] = dict(error="OOM")
                print(f"[bench] eval {dec} {name}: OOM", flush=True)
                torch.cuda.empty_cache()
        del model, opt
        torch.cuda.empty_cache()
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"[bench] wrote {a.out} after {time.time() - T_START:.0f} s", flush=True)


if __name__ == "__main__":
    main()
