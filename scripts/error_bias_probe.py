#!/usr/bin/env python
"""DECISIVE TEST: is the tokenizer's reconstruction error RANDOM or SYSTEMATIC?

This settles the error-accumulation arithmetic behind delta-tokenization.
Reconstructing a rollout as  u(t+1) = u(t) + decode(delta_tokens)  accumulates
the per-step decode error. How it accumulates depends entirely on its structure:

  * RANDOM (independent across t)  -> ||sum_t e_t|| ~ sqrt(N) * ||e||
        break-even vs coding the field directly:  N* = (sigma_u/sigma_d)^2
  * SYSTEMATIC (a deterministic function of the input) -> ||sum_t e_t|| ~ N * ||e||
        break-even collapses to the SQUARE ROOT of that:  N* = sigma_u/sigma_d

Three independent read-outs, cheap, no training:

  [1] PER-BAND COMPLEX GAIN  a_b = Re<F_rec, F_ref> / <F_ref, F_ref>
      a_b < 1 means the tokenizer deterministically ATTENUATES band b (a fixed
      low-pass). That is bias by construction: the deficit (1 - a_b) * x_b
      repeats identically every step.
  [2] ERROR AUTOCORRELATION  R(tau) = <e_t, e_{t+tau}> / (||e_t|| ||e_{t+tau}||)
      R(1) ~ 0 -> random. R(1) ~ O(1) -> systematic.
  [3] ACCUMULATION EXPONENT  fit ||sum_{t<=N} e_t|| ~ N^p over N.
      p ~ 0.5 -> random walk. p ~ 1.0 -> coherent drift.
      Reported globally AND per band, because [1] predicts the bias is
      concentrated at high k -- exactly where the delta's energy lives.

Usage (shear, 25 consecutive timesteps -- the long trajectory is what makes the
exponent fit meaningful):
  python scripts/error_bias_probe.py \
     --data ariadne/configs/data_3d_ieu_shear_manytimes.yaml \
     --config ariadne/configs/model_ae_phaedra_3d_16cubed_A.yaml \
     --checkpoint .../ariadne_16cubed_A_9750 \
     --members 56 57 58 59 --bands 1 2 4 8 16 32
"""
from __future__ import annotations
import argparse
from pathlib import Path
import h5py, numpy as np, torch
from accelerate import Accelerator
from omegaconf import OmegaConf
from ariadne.systems import SYSTEM_REGISTRY

import importlib.util as I, sys
_sp = I.spec_from_file_location("_tok", Path(__file__).with_name("tokenize_dataset.py"))
_t = I.module_from_spec(_sp); sys.modules["_tok"] = _t; _sp.loader.exec_module(_t)
try:
    from torch.nn.attention import SDPBackend, sdpa_kernel
    _s = lambda: sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.FLASH_ATTENTION,
                              SDPBackend.MATH])
except ImportError:
    import contextlib; _s = contextlib.nullcontext


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--members", type=int, nargs="+", required=True)
    ap.add_argument("--field", default="u")
    ap.add_argument("--bands", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    ap.add_argument("--tmax", type=int, default=None)
    args = ap.parse_args()

    dcfg = OmegaConf.load(args.data); cfg = OmegaConf.load(args.config)
    mean = float(dcfg.means[args.field]); std = float(dcfg.stds[args.field])

    acc = Accelerator(); device = acc.device
    task = SYSTEM_REGISTRY[cfg.get("system_class", "FSQAE3DSystem")](cfg)
    task.prepare_model(acc); _t.load_checkpoint(task, Path(args.checkpoint), acc); task.eval()
    model = acc.unwrap_model(task.model)

    edges = [(args.bands[i], args.bands[i + 1]) for i in range(len(args.bands) - 1)]

    with h5py.File(str(dcfg.path), "r", swmr=True) as h:
        d = h[args.field]
        T = d.shape[1] if args.tmax is None else min(args.tmax, d.shape[1])
        N = d.shape[-1]
        kx = np.fft.fftfreq(N) * N
        KX, KY, KZ = np.meshgrid(kx, kx, kx, indexing="ij")
        kbin = np.rint(np.sqrt(KX ** 2 + KY ** 2 + KZ ** 2)).astype(int)
        masks = [(kbin >= lo) & (kbin < hi) for lo, hi in edges]

        # errs[m][t] = reconstruction error field (physical units)
        errs, refs = [], []
        with torch.no_grad(), task.ema.average_parameters():
            for m in args.members:
                em, rm = [], []
                for t in range(T):
                    raw = d[m, t].astype(np.float32)
                    x = torch.from_numpy((raw - mean) / (std + 1e-6))[None, None].to(device)
                    with torch.autocast("cuda", torch.bfloat16,
                                        enabled=device.type == "cuda"), _s():
                        rec = model(x)[0]
                    rec = rec[0, 0].float().cpu().numpy() * std + mean
                    em.append(rec - raw); rm.append(raw)
                errs.append(em); refs.append(rm)
                print(f"[done] member {m}")

    # ---------- [1] per-band complex gain --------------------------------
    print(f"\n{'='*76}\n[1] PER-BAND GAIN  a_b = Re<F_rec,F_ref>/<F_ref,F_ref>"
          f"   (a_b<1 => deterministic attenuation)\n{'='*76}")
    hdr = "  ".join(f"k{lo}-{hi}".rjust(8) for lo, hi in edges)
    print(f"{'t':>4}  {hdr}")
    for t in range(0, T, max(1, T // 8)):
        row = []
        for bi in range(len(edges)):
            num = den = 0.0
            for mi in range(len(args.members)):
                Fr = np.fft.fftn(refs[mi][t])[masks[bi]]
                Fe = np.fft.fftn(errs[mi][t])[masks[bi]]
                num += float(np.real((Fr + Fe) * np.conj(Fr)).sum())
                den += float((np.abs(Fr) ** 2).sum())
            row.append(num / (den + 1e-30))
        print(f"{t:>4}  " + "  ".join(f"{v:8.4f}" for v in row))

    # ---------- [2] error autocorrelation --------------------------------
    print(f"\n{'='*76}\n[2] ERROR AUTOCORRELATION  R(tau)"
          f"   (~0 => random, O(1) => systematic)\n{'='*76}")
    for tau in range(1, min(6, T)):
        vals = []
        for mi in range(len(args.members)):
            for t in range(T - tau):
                a = errs[mi][t].ravel(); b = errs[mi][t + tau].ravel()
                vals.append(float((a * b).sum() /
                                  (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30)))
        print(f"   R({tau}) = {np.mean(vals):+.4f}   (sd over pairs {np.std(vals):.4f})")

    # ---------- [3] accumulation exponent --------------------------------
    print(f"\n{'='*76}\n[3] ACCUMULATION  ||sum_{{t<=N}} e_t||  vs  N"
          f"   (slope 0.5 => random walk, 1.0 => coherent drift)\n{'='*76}")

    def exponent(get):
        """get(mi, t) -> vector; returns fitted log-log slope of ||cumsum|| vs N."""
        curves = []
        for mi in range(len(args.members)):
            s = np.zeros_like(get(mi, 0)); c = []
            for t in range(T):
                s = s + get(mi, t); c.append(np.linalg.norm(s))
            curves.append(c)
        c = np.mean(np.array(curves), axis=0)
        n = np.arange(1, T + 1)
        k = slice(1, T)                      # drop N=1
        p = np.polyfit(np.log(n[k]), np.log(c[k] + 1e-30), 1)[0]
        return p, c

    p, c = exponent(lambda mi, t: errs[mi][t].ravel())
    print(f"   GLOBAL   slope p = {p:.3f}")
    print("     N:      " + "  ".join(f"{n:7d}" for n in
                                      range(1, T + 1, max(1, T // 6))))
    print("     ||S||:  " + "  ".join(f"{c[n-1]:7.4f}" for n in
                                      range(1, T + 1, max(1, T // 6))))
    for bi, (lo, hi) in enumerate(edges):
        m = masks[bi]
        pb, _ = exponent(lambda mi, t, m=m: np.concatenate(
            [np.fft.fftn(errs[mi][t])[m].real, np.fft.fftn(errs[mi][t])[m].imag]))
        print(f"   k{lo}-{hi:<3d}  slope p = {pb:.3f}")


if __name__ == "__main__":
    main()
