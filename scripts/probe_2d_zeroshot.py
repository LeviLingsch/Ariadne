#!/usr/bin/env python
"""Apply a 3D Phaedra tokenizer to 2D fields, zero-shot.

Two ways to present a 2D field to a Conv3d model:

  SQUEEZE   (B,1,1,H,W)  -- depth of 1.
      Broken by construction. total_factor is 2 or 4, so depth 1 is not divisible:
      the stride-2 encoder conv leaves depth at 1 while the decoder's depth-to-space
      multiplies it back up, so input and output depths disagree and nothing crops
      them back (the model's pads are fixed at 0). Worse, with a kernel of 3 in
      depth, two thirds of every depth kernel multiplies zero padding, so the
      effective operator is an arbitrary depth-slice of the trained 3D kernel with
      the wrong gain. Included here to demonstrate rather than to use.

  EXTRUDE   (B,1,F,H,W) with F = total_factor, the 2D field replicated along z.
      Divides exactly, so the bottleneck depth is 1 and the token grid is exactly
      1 x H/f x W/f -- the 2D grid you would want, no wasted tokens. Every depth
      kernel sees real values. A z-invariant field is a legitimate 3D field (all
      its energy at k_z = 0), just an unusual one.

The model itself is size-agnostic: _pad_input short-circuits to a no-op whenever the
configured input size already divides total_factor (32/2 and 64/4 both do), and the
attention blocks are chosen at construction time from a scalar, then run on whatever
n = d*h*w they are given. So H and W are free.
"""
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


def bands_2d(ref, rec):
    """Dyadic-shell coherence for a 2D field."""
    n = ref.shape[-1]
    Fr, Fc = np.fft.fftn(ref), np.fft.fftn(rec)
    k = np.fft.fftfreq(n) * n
    KY, KX = np.meshgrid(k, k, indexing="ij")
    kb = np.rint(np.sqrt(KX**2 + KY**2)).astype(int)
    out, labs, lo = [], [], 1.0
    while lo < n / 2:
        hi = min(lo * 2, n / 2)
        m = (kb >= lo) & (kb < hi)
        a, b = Fr[m], Fc[m]
        out.append(np.abs((a*np.conj(b)).sum()) /
                   (np.sqrt((np.abs(a)**2).sum())*np.sqrt((np.abs(b)**2).sum()) + 1e-30))
        labs.append(f"k{int(lo)}-{int(hi)}"); lo = hi
    return labs, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="NAME=CONFIG=CKPT")
    ap.add_argument("--data", required=True)
    ap.add_argument("--fields", nargs="+", default=["rho"])
    ap.add_argument("--member", type=int, default=9999)
    ap.add_argument("--times", type=int, nargs="+", default=[0, 10, 20])
    args = ap.parse_args()

    with h5py.File(args.data, "r", swmr=True) as h:
        shp = h[args.fields[0]].shape
    print(f"[2d] {Path(args.data).name} {shp}  member {args.member}, times {args.times}")

    for spec in args.models:
        name, cp, ck = spec.split("=", 2)
        cfg = OmegaConf.load(cp); acc = Accelerator()
        task = SYSTEM_REGISTRY[cfg.get("system_class", "FSQAE3DSystem")](cfg)
        task.prepare_model(acc); _t.load_checkpoint(task, Path(ck), acc); task.eval()
        model = acc.unwrap_model(task.model)
        F = int(model.total_factor)
        print(f"\n{'='*94}\n{name}   total_factor={F}  (trained on {cfg.tokenizer_hyperparameters.vae_hyperparameters.input_d}^3)\n{'='*94}")

        with h5py.File(args.data, "r", swmr=True) as h, torch.no_grad(), task.ema.average_parameters():
            for fld in args.fields:
                for t in args.times:
                    raw = h[fld][args.member, t].astype(np.float32)
                    mu, sd = float(raw.mean()), float(raw.std())
                    xn = (raw - mu) / (sd + 1e-8)
                    H, W = xn.shape

                    for mode in ("squeeze", "extrude"):
                        D = 1 if mode == "squeeze" else F
                        x = torch.from_numpy(xn)[None, None, None].repeat(1, 1, D, 1, 1).to(acc.device)
                        try:
                            with torch.autocast("cuda", torch.bfloat16, enabled=acc.device.type=="cuda"), _s():
                                out = model(x)
                            rec5 = out[0].float()
                            tok = out[3] if len(out) > 3 else None
                            if rec5.shape[-3:] != x.shape[-3:]:
                                print(f"  {fld} t={t:<3} {mode:8s}  SHAPE MISMATCH in {tuple(x.shape[-3:])} -> out {tuple(rec5.shape[-3:])}")
                                continue
                            # z-consistency: how uniform is the reconstruction along the extruded axis?
                            zspread = float(rec5[0,0].std(dim=0).mean() / (rec5[0,0].std() + 1e-12))
                            rec = rec5[0, 0, D // 2].cpu().numpy() * sd + mu
                            rl = 100 * np.abs(rec - raw).sum() / np.abs(raw).sum()
                            labs, coh = bands_2d(raw.astype(np.float64), rec.astype(np.float64))
                            ntok = None
                            if tok is not None:
                                ntok = int(np.prod(list(tok[0].shape[1:])))
                            print(f"  {fld} t={t:<3} {mode:8s}  relL1={rl:7.2f}%  tokens={ntok}  z-spread={zspread:.3f}  "
                                  + " ".join(f"{l}={c:.3f}" for l, c in zip(labs, coh)))
                        except Exception as e:
                            print(f"  {fld} t={t:<3} {mode:8s}  FAILED: {type(e).__name__}: {str(e)[:110]}")


if __name__ == "__main__":
    main()
