#!/usr/bin/env python
"""Measure everything needed to configure a band-weighted spectral loss arm.

Emits, for a given dataset + trained baseline:
  1. corpus-average dyadic band energy shares -> the per-band weights (inverse share)
  2. the baseline's per-band energy ratio and coherence -> does the failure mode exist?
  3. the spectral-term / L1-term ratio on the baseline -> the overall weight

The band count depends on the grid (4 shells at 32^3, 5 at 64^3), so these must be
re-measured per dataset; reusing another corpus's weight vector will not even load
(BandWeightedSpectralLoss raises on a length mismatch).
"""
from __future__ import annotations
import argparse
from pathlib import Path
import h5py, numpy as np, torch
from accelerate import Accelerator
from omegaconf import OmegaConf
from ariadne.systems import SYSTEM_REGISTRY
from ariadne.utils.band_losses import BandWeightedSpectralLoss, dyadic_masks_3d
from ariadne.dataloader.dataloader import _split_members, _split_members_contiguous
import importlib.util as I, sys
sp = I.spec_from_file_location("_tok", Path(__file__).with_name("tokenize_dataset.py"))
_t = I.module_from_spec(sp); sys.modules["_tok"] = _t; sp.loader.exec_module(_t)
try:
    from torch.nn.attention import SDPBackend, sdpa_kernel
    _s = lambda: sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.MATH])
except ImportError:
    import contextlib; _s = contextlib.nullcontext


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--n-members", type=int, default=24)
    ap.add_argument("--field", default="u")
    args = ap.parse_args()

    d = OmegaConf.load(args.data)
    fields = list(d.fields)
    with h5py.File(str(d.path), "r", swmr=True) as h:
        n_mem, n_t = h[fields[0]].shape[0], h[fields[0]].shape[1]
        G = h[fields[0]].shape[-1]
    if str(getattr(d, "split_mode", "random")).lower() == "contiguous":
        train_m, _, test_m = _split_members_contiguous(n_mem, int(d.n_train_members))
    else:
        train_m, _, test_m = _split_members(n_mem, float(d.val_frac), float(d.test_frac),
                                            int(getattr(d, "seed", 0)))
    print(f"[cal] {Path(str(d.path)).name}: grid {G}^3, {n_mem} members, {n_t} times")

    dev = torch.device("cpu")
    masks = [m.numpy() for m in dyadic_masks_3d(G, dev)]
    lo = 1.0; labels = []
    while lo < G / 2:
        hi = min(lo * 2, G / 2); labels.append(f"k{int(lo)}-{int(hi)}"); lo = hi
    labels = labels[:len(masks)]
    print(f"[cal] {len(masks)} dyadic bands: {labels}")

    # 1. corpus band shares (train members, all timesteps)
    acc = np.zeros(len(masks)); n = 0
    mem = list(train_m[:: max(1, len(train_m) // args.n_members)])[:args.n_members]
    with h5py.File(str(d.path), "r", swmr=True) as h:
        for mi in mem:
            for t in range(n_t):
                mu, sdv = float(d.means[args.field]), float(d.stds[args.field])
                x = (h[args.field][mi, t].astype(np.float32) - mu) / sdv
                E = np.abs(np.fft.fftn(x))**2
                sh = np.array([(E * m).sum() for m in masks]); sh /= sh.sum()
                acc += sh; n += 1
    share = acc / n
    print(f"\n[cal] corpus band shares over {n} volumes:")
    for lb, s in zip(labels, share):
        print(f"        {lb:8s} {100*s:7.3f}%")
    inv = 1.0 / np.maximum(share, 1e-9)
    w = inv / inv.mean()
    w_cap = np.minimum(inv / inv.min(), 8.0); w_cap = w_cap / w_cap.mean()
    print(f"[cal] inverse-share weights (uncapped): {[round(float(v),3) for v in w]}")
    print(f"[cal] inverse-share weights (cap 8x)  : {[round(float(v),3) for v in w_cap]}   <-- use this")

    # 2 + 3. baseline per-band profile and loss-term ratio
    cfg = OmegaConf.load(args.config); a = Accelerator()
    task = SYSTEM_REGISTRY[cfg.get("system_class", "FSQAE3DSystem")](cfg)
    task.prepare_model(a); _t.load_checkpoint(task, Path(args.checkpoint), a); task.eval()
    model = a.unwrap_model(task.model)
    L1 = torch.nn.L1Loss(); S = BandWeightedSpectralLoss(weights=[float(v) for v in w_cap])
    kb = np.rint(np.sqrt(sum(np.meshgrid(*[np.fft.fftfreq(G)*G]*3, indexing="ij")[i]**2 for i in range(3)))).astype(int)

    print(f"\n[cal] baseline per-band profile + loss ratio (test members, field {args.field}):")
    print(f"{'t':>4} {'relL1%':>8} {'L1':>9} {'spectral':>10} {'L1/spec':>9}   " +
          "  ".join(f"{lb:>13}" for lb in labels))
    with h5py.File(str(d.path), "r", swmr=True) as h, torch.no_grad(), task.ema.average_parameters():
        for t in range(n_t):
            mu, sdv = float(d.means[args.field]), float(d.stds[args.field])
            raw = h[args.field][int(test_m[0]), t].astype(np.float32)
            x = torch.from_numpy((raw - mu) / (sdv + 1e-6))[None, None].to(a.device)
            with torch.autocast("cuda", torch.bfloat16, enabled=a.device.type == "cuda"), _s():
                rec_n = model(x)[0]
            rec_n = rec_n.float()
            l1 = L1(rec_n, x).item(); sp_ = S(rec_n, x).item()
            rec = rec_n[0, 0].cpu().numpy() * sdv + mu
            rl1 = 100 * np.abs(rec - raw).sum() / np.abs(raw).sum()
            Fr, Fc = np.fft.fftn(raw), np.fft.fftn(rec)
            cells = []
            b_lo = 1.0
            for lb in labels:
                b_hi = min(b_lo * 2, G / 2)
                m = (kb >= b_lo) & (kb < b_hi)
                p, q = Fr[m], Fc[m]
                ratio = (np.abs(q)**2).sum() / max((np.abs(p)**2).sum(), 1e-30)
                coh = np.abs((p*np.conj(q)).sum()) / (np.sqrt((np.abs(p)**2).sum())*np.sqrt((np.abs(q)**2).sum())+1e-30)
                cells.append(f"{ratio:5.2f}/{coh:5.3f}"); b_lo = b_hi
            print(f"{t:4d} {rl1:7.2f}% {l1:9.5f} {sp_:10.6f} {l1/max(sp_,1e-12):9.1f}   " +
                  "  ".join(f"{c:>13}" for c in cells))


if __name__ == "__main__":
    main()
