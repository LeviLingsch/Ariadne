#!/usr/bin/env python
"""Evaluate data-free patch GNN autoencoders on REAL grid data.

A volume is carved into explicit p^3 patches (2^3 on 64^3 -> a 32^3 latent), each patch
is presented to the GNN at the SAME canonical cell-centre positions the synthetic
generator uses for grid configurations, encoded to one latent vector, decoded back at
those positions, and the volume reassembled.

Every method below spends the same C numbers per patch, and all are scored on the same
members, timesteps and fields with the same pooled aggregation, so the columns compare
directly:
  gnn:<arm>    the data-free patch autoencoder (never saw real data)
  pca-C        top-C principal components of real TRAIN-member patches: the optimal
               LINEAR patch-local code, and it is allowed to see the data
  dct-C        C lowest-order DCT-II coefficients per patch: data-free and linear
  conv:<name>  an existing ariadne conv tokenizer, continuous path (quantizer
               bypassed) and quantized; unlike the patch methods it sees context across
               patch boundaries through its receptive field
Comparing gnn vs pca separates "data-free" from "data-trained"; gnn vs dct separates
nonlinear from linear at no data; patch methods vs conv measures what cross-patch
context is worth. At p=2 with C>=8, dct/pca are exactly lossless (8 values, >=8
coefficients), so that regime tests the GNN's handling of positions, not its prior.
"""
from __future__ import annotations

import argparse
import types
from pathlib import Path

import h5py
import numpy as np
import torch
from omegaconf import OmegaConf

from ariadne.dataloader.dataloader import _split_members, _split_members_contiguous
from ariadne.dataloader.synthetic_fields import grid_cell_centers
from ariadne.model.patch_gnn_ae import PatchGNNAE, PatchGNNTokenizer


def carve(vol, p):
    D, H, W = vol.shape
    v = vol.reshape(D // p, p, H // p, p, W // p, p).transpose(0, 2, 4, 1, 3, 5)
    return v.reshape(-1, p ** 3), (D // p, H // p, W // p)


def assemble(patches, grid, p):
    nD, nH, nW = grid
    v = patches.reshape(nD, nH, nW, p, p, p).transpose(0, 3, 1, 4, 2, 5)
    return v.reshape(nD * p, nH * p, nW * p)


def dct_basis3(p):
    n = np.arange(p)
    M = np.cos(np.pi * (2 * n[None, :] + 1) * n[:, None] / (2 * p)) * np.sqrt(2.0 / p)
    M[0] /= np.sqrt(2.0)
    B = np.einsum("ai,bj,ck->abcijk", M, M, M).reshape(p ** 3, p ** 3)
    order = np.argsort([a + b + c for a in range(p) for b in range(p) for c in range(p)], kind="stable")
    return B[order]


def top_band_coherence(ref, rec):
    n = ref.shape[-1]
    k = np.fft.fftfreq(n) * n
    KZ, KY, KX = np.meshgrid(k, k, k, indexing="ij")
    kb = np.sqrt(KX ** 2 + KY ** 2 + KZ ** 2)
    m = (kb >= n / 4) & (kb < n / 2)
    a, b = np.fft.fftn(ref)[m], np.fft.fftn(rec)[m]
    return float(np.abs((a * np.conj(b)).sum()) / (np.sqrt((np.abs(a) ** 2).sum()) * np.sqrt((np.abs(b) ** 2).sum()) + 1e-30))


@torch.no_grad()
def gnn_recon(model, vol_n, p, dev):
    patches, grid = carve(vol_n, p)
    pos0 = grid_cell_centers(p, device=dev)
    chunk = max(1, int(2e8 // (p ** 6 * 64)))
    out = np.empty_like(patches)
    for s in range(0, patches.shape[0], chunk):
        v = torch.from_numpy(patches[s:s + chunk]).to(dev)
        pos = pos0.unsqueeze(0).expand(v.shape[0], -1, -1)
        mask = torch.ones_like(v, dtype=torch.bool)
        if isinstance(model, PatchGNNTokenizer):
            rec, enc, _ = model(pos, v, mask)
            out[s:s + chunk] = rec.float().cpu().numpy()
            if hasattr(model, "_usage"):
                model._usage["morph"].append(enc["morph_idx"].cpu().numpy())
                model._usage["amp"].append(enc["amp_idx"].cpu().numpy())
                if "std_idx" in enc:          # stats mode transmits a quantized std too
                    model._usage.setdefault("std", []).append(enc["std_idx"].cpu().numpy())
        else:
            lat = model.encode(pos, v, mask)
            out[s:s + chunk] = model.decode(lat, pos).float().cpu().numpy()
    return assemble(out, grid, p)


def _entropy_bits(idx):
    _, c = np.unique(np.concatenate(idx).ravel(), return_counts=True)
    q = c / c.sum()
    return float(-(q * np.log2(q)).sum()), len(c)


def linear_recon(vol_n, p, basis, mean=None):
    patches, grid = carve(vol_n, p)
    x = patches if mean is None else patches - mean
    rec = (x @ basis.T) @ basis
    if mean is not None:
        rec = rec + mean
    return assemble(rec.astype(np.float32), grid, p)


def load_conv(cfg_path, ckpt, dev):
    from accelerate import Accelerator
    from ariadne.systems import SYSTEM_REGISTRY
    import importlib.util as I, sys
    sp = I.spec_from_file_location("_tok", Path(__file__).with_name("tokenize_dataset.py"))
    _t = I.module_from_spec(sp); sys.modules["_tok"] = _t; sp.loader.exec_module(_t)
    cfg = OmegaConf.load(cfg_path); acc = Accelerator()
    task = SYSTEM_REGISTRY[cfg.get("system_class", "FSQAE3DSystem")](cfg)
    task.prepare_model(acc); _t.load_checkpoint(task, Path(ckpt), acc); task.eval()
    return task, acc.unwrap_model(task.model)


def _no_round(self, z):
    return self.bound(z) / (self._levels // 2)


@torch.no_grad()
def conv_recon(task, model, vol_n, dev, continuous):
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        ctx = sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.MATH])
    except ImportError:
        import contextlib; ctx = contextlib.nullcontext()
    qm, qa = model.quantizer.quantize, model.approximate_continuous.quantize
    if continuous:
        model.quantizer.quantize = types.MethodType(_no_round, model.quantizer)
        model.approximate_continuous.quantize = types.MethodType(_no_round, model.approximate_continuous)
    try:
        x = torch.from_numpy(vol_n)[None, None].to(dev)
        with task.ema.average_parameters(), torch.autocast("cuda", torch.bfloat16, enabled=dev.type == "cuda"), ctx:
            r = model(x)[0]
        return r[0, 0].float().cpu().numpy()
    finally:
        model.quantizer.quantize, model.approximate_continuous.quantize = qm, qa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--patch", type=int, required=True)
    ap.add_argument("--gnn", nargs="*", default=[], help="NAME=CKPT_PATH")
    ap.add_argument("--conv", nargs="*", default=[], help="NAME=CONFIG=CKPT")
    ap.add_argument("--baseline-C", type=int, nargs="*", default=[6, 9])
    ap.add_argument("--fields", nargs="+", default=["u", "v", "w"])
    ap.add_argument("--times", type=int, nargs="+", required=True)
    ap.add_argument("--n-test", type=int, default=4)
    ap.add_argument("--n-train-pca", type=int, default=6)
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p = args.patch

    d = OmegaConf.load(args.data)
    with h5py.File(str(d.path), "r", swmr=True) as h:
        n_mem, n_t, G = h[args.fields[0]].shape[0], h[args.fields[0]].shape[1], h[args.fields[0]].shape[-1]
    if str(getattr(d, "split_mode", "random")).lower() == "contiguous":
        train_m, _, test_m = _split_members_contiguous(n_mem, int(d.n_train_members))
    else:
        train_m, _, test_m = _split_members(n_mem, float(d.val_frac), float(d.test_frac), int(getattr(d, "seed", 0)))
    test_m = [int(m) for m in test_m[:args.n_test]]
    train_pick = [int(m) for m in train_m[:: max(1, len(train_m) // args.n_train_pca)][:args.n_train_pca]]
    print(f"[eval] {Path(str(d.path)).name}  grid {G}^3  patch {p}^3 -> latent {G//p}^3  "
          f"test members {test_m}  fields {args.fields}  times {args.times}")

    def norm(f, arr):
        return ((arr - float(d.means[f])) / (float(d.stds[f]) + 1e-6)).astype(np.float32)

    # PCA fit on real TRAIN patches (per field pooled)
    with h5py.File(str(d.path), "r", swmr=True) as h:
        X = np.concatenate([carve(norm(f, h[f][m, t].astype(np.float32)), p)[0]
                            for m in train_pick for t in range(n_t) for f in args.fields], axis=0)
    rng = np.random.default_rng(0)
    if X.shape[0] > 400_000:
        X = X[rng.choice(X.shape[0], 400_000, replace=False)]
    mu = X.mean(0, keepdims=True)
    _, _, Vt = np.linalg.svd(X - mu, full_matrices=False)
    dctB = dct_basis3(p)

    methods = {}
    for spec in args.gnn:
        name, path = spec.split("=", 1)
        ck = torch.load(path, map_location=dev)
        c = ck["config"]
        if c.get("model_class") == "PatchGNNTokenizer":
            m = PatchGNNTokenizer(**c["tok_kw"]).to(dev)
            m._usage = {"morph": [], "amp": []}
            print(f"[tok] {name}: {c['tok_kw']['mode']} tokenizer, {m.bits_per_site:.2f} bits/site")
        else:
            m = PatchGNNAE(latent_dim=c["latent_dim"], norm_mode=c["norm_mode"], d=c["d"], n_layers=c["layers"],
                           dec_width=c["dec_width"], dec_layers=c["dec_layers"], knn=c.get("knn")).to(dev)
        m.load_state_dict(ck["model"]); m.eval()
        methods[f"gnn:{name}"] = ("gnn", m)
    for C in args.baseline_C:
        methods[f"pca-{C}"] = ("pca", Vt[:C])
        methods[f"dct-{C}"] = ("dct", dctB[:C])
    for spec in args.conv:
        name, cp, ck = spec.split("=", 2)
        task, cm = load_conv(cp, ck, dev)
        methods[f"conv:{name}(cont)"] = ("conv_c", (task, cm))
        methods[f"conv:{name}(quant)"] = ("conv_q", (task, cm))

    num = {k: {t: 0.0 for t in args.times} for k in methods}
    den = {t: 0.0 for t in args.times}
    coh = {k: {t: [] for t in args.times} for k in methods}
    with h5py.File(str(d.path), "r", swmr=True) as h:
        for mem in test_m:
            for t in args.times:
                for f in args.fields:
                    raw = h[f][mem, t].astype(np.float32)
                    vn = norm(f, raw)
                    mean_f, std_f = float(d.means[f]), float(d.stds[f]) + 1e-6
                    den[t] += np.abs(raw).sum()
                    for k, (kind, obj) in methods.items():
                        if kind == "gnn":
                            rn = gnn_recon(obj, vn, p, dev)
                        elif kind == "pca":
                            rn = linear_recon(vn, p, obj, mu)
                        elif kind == "dct":
                            rn = linear_recon(vn, p, obj)
                        else:
                            rn = conv_recon(*obj, vn, dev, continuous=(kind == "conv_c"))
                        rec = rn * std_f + mean_f
                        num[k][t] += np.abs(rec - raw).sum()
                        coh[k][t].append(top_band_coherence(raw.astype(np.float64), rec.astype(np.float64)))

    names = list(methods)
    w = max(12, max(len(n) for n in names) + 1)
    print("\nrel-L1 %  (pooled over members x fields)")
    print(f"{'t':>4} " + "".join(f"{n:>{w}}" for n in names))
    for t in args.times:
        print(f"{t:4d} " + "".join(f"{100*num[k][t]/den[t]:>{w}.2f}" for k in names))
    tot = {k: 100 * sum(num[k].values()) / sum(den.values()) for k in names}
    print(f"{'all':>4} " + "".join(f"{tot[k]:>{w}.2f}" for k in names))
    for k, (kind, obj) in methods.items():
        if kind == "gnn" and isinstance(obj, PatchGNNTokenizer) and obj._usage["morph"]:
            hm, um = _entropy_bits(obj._usage["morph"]); ha, ua = _entropy_bits(obj._usage["amp"])
            hs = _entropy_bits(obj._usage["std"])[0] if obj._usage.get("std") else 0.0
            import math as _m
            print(f"[usage] {k}: morph {hm:.2f}/{_m.log2(_m.prod(obj.fsq_L)):.2f} bits ({um} codes used), "
                  f"amp {ha:.2f}/{_m.log2(obj.amp_L):.2f} bits ({ua} used) -> "
                  + (f"std {hs:.2f}/{_m.log2(obj.std_L):.2f} bits -> " if obj._usage.get("std") else "")
                  + f"effective {hm + ha + hs:.2f} of {obj.bits_per_site:.2f} bits/site")
    print(f"\ntop-band (k >= N/4) coherence, mean")
    print(f"{'t':>4} " + "".join(f"{n:>{w}}" for n in names))
    for t in args.times:
        print(f"{t:4d} " + "".join(f"{np.mean(coh[k][t]):>{w}.3f}" for k in names))


if __name__ == "__main__":
    main()
