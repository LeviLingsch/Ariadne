#!/usr/bin/env python
"""Per-band energy ratio and coherence for several tokenizers side by side."""
from __future__ import annotations
import argparse
from pathlib import Path
import h5py, numpy as np, torch
from accelerate import Accelerator
from omegaconf import OmegaConf
from ariadne.systems import SYSTEM_REGISTRY
import importlib.util as I, sys
sp = I.spec_from_file_location("_tok", Path(__file__).with_name("tokenize_dataset.py"))
_t = I.module_from_spec(sp); sys.modules["_tok"] = _t; sp.loader.exec_module(_t)
try:
    from torch.nn.attention import SDPBackend, sdpa_kernel
    _s = lambda: sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.MATH])
except ImportError:
    import contextlib; _s = contextlib.nullcontext

def bands_for_grid(n: int):
    """Dyadic shells up to Nyquist. Must follow the grid: a 64^3 field has five
    shells (1-2 ... 16-32) where a 32^3 field has four, and a hardcoded 32^3 band
    list silently reports nothing above k=16 on 64^3 data."""
    out, lo = [], 1.0
    while lo < n / 2:
        hi = min(lo * 2, n / 2)
        out.append((lo, hi)); lo = hi
    return out


BANDS = bands_for_grid(32)   # replaced per-dataset in main()

def load(cfg_p, ck):
    cfg = OmegaConf.load(cfg_p); acc = Accelerator()
    task = SYSTEM_REGISTRY[cfg.get("system_class", "FSQAE3DSystem")](cfg)
    task.prepare_model(acc); _t.load_checkpoint(task, Path(ck), acc); task.eval()
    return task, acc.unwrap_model(task.model), acc.device

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="ariadne/configs/data_3d_taylorgreen.yaml")
    ap.add_argument("--member", type=int, default=9820)
    ap.add_argument("--times", type=int, nargs="+", default=[0, 20, 30, 40, 50])
    ap.add_argument("--models", nargs="+", required=True, help="NAME=CONFIG=CKPT")
    args = ap.parse_args()
    dcfg = OmegaConf.load(args.data)
    models = []
    for spec in args.models:
        name, cp, ck = spec.split("=", 2)
        models.append((name, *load(cp, ck)))
        print(f"[load] {name}")

    global BANDS
    with h5py.File(str(dcfg.path), "r", swmr=True) as _h:
        N = int(_h[list(dcfg.fields)[0]].shape[-1])
    BANDS = bands_for_grid(N)
    print(f"[bands] grid {N}^3 -> {[f'k{int(a)}-{int(b)}' for a, b in BANDS]}")
    k = np.fft.fftfreq(N) * N
    KZ, KY, KX = np.meshgrid(k, k, k, indexing="ij")
    kbin = np.rint(np.sqrt(KX**2 + KY**2 + KZ**2)).astype(int)

    with h5py.File(str(dcfg.path), "r", swmr=True) as h:
        for t in args.times:
            m, sd = float(dcfg.means["u"]), float(dcfg.stds["u"])
            raw = h["u"][args.member, t].astype(np.float32)
            Fr = np.fft.fftn(raw)
            Eref = {b: (np.abs(Fr)[(kbin >= b[0]) & (kbin < b[1])]**2).sum() for b in BANDS}
            tot = sum(Eref.values())
            print(f"\n=== t={t} ===   band share of energy: " +
                  " ".join(f"k{lo}-{hi}={100*Eref[(lo,hi)]/tot:.0f}%" for lo, hi in BANDS))
            print(f"{'model':>12} {'relL1':>8} " +
                  " ".join(f"{f'k{int(lo)}-{int(hi)}':>13}" for lo, hi in BANDS))
            print(f"{'':>12} {'':>8} " + " ".join(f"{'ratio/coher':>13}" for _ in BANDS))
            for name, task, model, dev in models:
                x = torch.from_numpy((raw - m) / (sd + 1e-6))[None, None].to(dev)
                with torch.no_grad(), task.ema.average_parameters(), \
                     torch.autocast("cuda", torch.bfloat16, enabled=dev.type == "cuda"), _s():
                    rec = model(x)[0]
                rec = rec[0, 0].float().cpu().numpy() * sd + m
                rl1 = 100 * np.abs(rec - raw).sum() / np.abs(raw).sum()
                Fc = np.fft.fftn(rec)
                cells = []
                for lo, hi in BANDS:
                    msk = (kbin >= lo) & (kbin < hi)
                    a, b = Fr[msk], Fc[msk]
                    ratio = (np.abs(b)**2).sum() / max((np.abs(a)**2).sum(), 1e-30)
                    coh = np.abs((a * np.conj(b)).sum()) / (
                        np.sqrt((np.abs(a)**2).sum()) * np.sqrt((np.abs(b)**2).sum()) + 1e-30)
                    cells.append(f"{ratio:5.2f}/{coh:5.3f}")
                print(f"{name:>12} {rl1:7.2f}% " + " ".join(f"{c:>13}" for c in cells))

if __name__ == "__main__":
    main()
