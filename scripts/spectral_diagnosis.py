#!/usr/bin/env python
"""Is the late-time reconstruction BLURRED or PHASE-SHIFTED?

Two failure modes produce large rel-L1 on a turbulent field and imply opposite fixes:
  * blurring  -> reconstruction is missing energy at high wavenumber. The decoder
                 cannot synthesise fine scales. Fix = architecture / loss.
  * phase err  -> spectrum matches but structures sit in the wrong places. rel-L1 is
                 then a misleading metric and the representation may be fine for a
                 downstream task scored on statistics.
This reports the radial energy spectrum ratio E_rec(k)/E_ref(k) per dyadic band,
alongside rel-L1, so the two are distinguishable.
"""
from __future__ import annotations
import argparse, types
from pathlib import Path
import h5py, numpy as np, torch
from accelerate import Accelerator
from omegaconf import OmegaConf
from ariadne.systems import SYSTEM_REGISTRY

import importlib.util as _ilu, sys as _sys
_spec = _ilu.spec_from_file_location("_tok", Path(__file__).with_name("tokenize_dataset.py"))
_tok = _ilu.module_from_spec(_spec); _sys.modules["_tok"] = _tok; _spec.loader.exec_module(_tok)

try:
    from torch.nn.attention import SDPBackend, sdpa_kernel
    _sdpa = lambda: sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.MATH])
except ImportError:
    import contextlib; _sdpa = contextlib.nullcontext


def radial_spectrum(f):
    """Spherically-averaged energy spectrum E(k) of a 3D real field."""
    N = f.shape[0]
    F = np.fft.fftn(f)
    E = (np.abs(F) ** 2) / N**6
    kx = np.fft.fftfreq(N) * N
    KX, KY, KZ = np.meshgrid(kx, kx, kx, indexing="ij")
    kmag = np.sqrt(KX**2 + KY**2 + KZ**2)
    kbin = np.rint(kmag).astype(int)
    nk = N // 2
    out = np.zeros(nk)
    for k in range(nk):
        m = kbin == k
        if m.any():
            out[k] = E[m].sum()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="ariadne/configs/model_ae_phaedra_3d_tg_16cubed.yaml")
    ap.add_argument("--checkpoint", default="/path/to/home/ariadne/AE/"
                                            "Phaedra_TG_16cubed/checkpoints/ariadne_TG_16cubed_79750")
    ap.add_argument("--data", default="ariadne/configs/data_3d_taylorgreen.yaml")
    ap.add_argument("--member", type=int, default=9820)
    ap.add_argument("--times", type=int, nargs="+", default=[0, 30, 50])
    args = ap.parse_args()

    data_cfg = OmegaConf.load(args.data); cfg = OmegaConf.load(args.config)
    acc = Accelerator(); device = acc.device
    task = SYSTEM_REGISTRY[cfg.get("system_class", "FSQAE3DSystem")](cfg)
    task.prepare_model(acc); _tok.load_checkpoint(task, Path(args.checkpoint), acc); task.eval()
    model = acc.unwrap_model(task.model)

    with h5py.File(str(data_cfg.path), "r", swmr=True) as h, \
         torch.no_grad(), task.ema.average_parameters():
        for t in args.times:
            f = "u"
            mean = float(data_cfg.means[f]); std = float(data_cfg.stds[f])
            raw = h[f][args.member, t].astype(np.float32)
            x = torch.from_numpy((raw - mean) / (std + 1e-6))[None, None].to(device)
            with torch.autocast("cuda", torch.bfloat16, enabled=device.type == "cuda"), _sdpa():
                rec = model(x)[0]
            rec = rec[0, 0].float().cpu().numpy() * std + mean

            rl1 = 100 * np.abs(rec - raw).sum() / np.abs(raw).sum()
            Er, Ec = radial_spectrum(raw), radial_spectrum(rec)
            print(f"\n=== t={t}  rel-L1={rl1:.2f}%  "
                  f"total energy ratio={Ec.sum()/Er.sum():.4f} ===")
            print(f"{'k band':>10} {'E_ref':>12} {'E_rec':>12} {'ratio':>8}  {'cum%ref':>8}")
            # Per-band spectral COHERENCE separates the two failure modes:
            #   coherence ~1 with ratio <1  -> energy missing (blurring)
            #   coherence <1 with ratio ~1  -> energy present but misplaced (phase error)
            N = raw.shape[0]
            Fr, Fc = np.fft.fftn(raw), np.fft.fftn(rec)
            kx = np.fft.fftfreq(N) * N
            KX, KY, KZ = np.meshgrid(kx, kx, kx, indexing="ij")
            kbin = np.rint(np.sqrt(KX**2 + KY**2 + KZ**2)).astype(int)
            print(f"{'k band':>10} {'E_ref':>12} {'ratio':>8} {'coher':>8} {'%ref':>7}")
            edges = [(2,4),(4,6),(6,8),(8,11),(11,16)]
            for lo, hi in edges:
                er, ec = Er[lo:hi].sum(), Ec[lo:hi].sum()
                m = (kbin >= lo) & (kbin < hi)
                a, b = Fr[m], Fc[m]
                coh = np.abs((a * np.conj(b)).sum()) / (np.sqrt((np.abs(a)**2).sum()) *
                                                        np.sqrt((np.abs(b)**2).sum()) + 1e-30)
                print(f"{lo:4d}-{hi:<5d} {er:12.4e} {ec/er if er>0 else 0:8.3f} {coh:8.3f}"
                      f" {100*er/Er.sum():6.2f}%")
            corr = np.corrcoef(raw.ravel(), rec.ravel())[0, 1]
            print(f"  overall Pearson r = {corr:.4f}")


if __name__ == "__main__":
    main()
