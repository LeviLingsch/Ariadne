#!/usr/bin/env python
"""OPERATOR / CONSTRAINT PROBE -- does 'tokenize the delta' buy anything a
better-used FIELD code does not already give for free?

Everything here is measured with the EXISTING field-trained checkpoints. No
training. Four questions:

  [1] DIVERGENCE.  These are incompressible-Euler datasets: the stored field is
      transverse to <1e-3 of its energy (verified separately). The tokenizer,
      however, codes u, v and w as three INDEPENDENT single-channel samples, so
      its error has no reason to be transverse. If the error is isotropic in
      component space, ~1/3 of its energy lies in the longitudinal (compressive)
      subspace and a Leray projection of the assembled vector deletes it for
      free -- no retraining, no extra tokens. Reported: longitudinal share of
      the error, and rel-L2 before/after projection.

  [2] OPERATOR COMMUTATION.  The Euler tendency N(u) = -P[(u.grad)u] is a
      deterministic functional of u: H(N(u) | u) = 0. A delta stream is
      therefore redundant AT INFINITE PRECISION; it can only ever encode what
      the field code LOST. This measures how much that is: rel-L2 of N(u_hat)
      against N(u), and of N(P u_hat).

  [3] THE FREE DELTA.  Tokenize u(t) and u(t+1) separately with the field code
      and DIFFERENCE the decodes. The error of that delta is ||e1 - e0||, which
      the measured error autocorrelation R(1)>0 makes SMALLER than sqrt(2)||e||.
      This is the baseline any dedicated delta stream has to beat, and it costs
      zero extra tokens.

  [4] THE PAID DELTA.  For contrast, push the (self-normalised) increment
      through the same field tokenizer -- the out-of-distribution number from
      the earlier delta probe, recomputed on identical cases so the comparison
      in [3] is head to head.

Usage:
  python scripts/operator_probe.py \
    --data ariadne/configs/data_3d_ieu_shear_manytimes.yaml \
    --config ariadne/configs/model_ae_phaedra_3d_16cubed_A.yaml \
    --checkpoint .../ariadne_16cubed_A_9750 \
    --members 56 57 --times 0 6 12 18 23
"""
from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import torch
from accelerate import Accelerator
from omegaconf import OmegaConf

from ariadne.systems import SYSTEM_REGISTRY

import importlib.util as I
import sys

_sp = I.spec_from_file_location("_tok", Path(__file__).with_name("tokenize_dataset.py"))
_t = I.module_from_spec(_sp)
sys.modules["_tok"] = _t
_sp.loader.exec_module(_t)

try:
    from torch.nn.attention import SDPBackend, sdpa_kernel
    _s = lambda: sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION,
                              SDPBackend.FLASH_ATTENTION, SDPBackend.MATH])
except ImportError:
    import contextlib
    _s = contextlib.nullcontext


# ── spectral helpers (component i <-> array axis i; the near-zero divergence
#    reported by [1] is what validates that convention) ────────────────────────
def _kgrid(n: int, L: float = 1.0):
    k = np.fft.fftfreq(n, d=L / n) * 2 * np.pi
    return np.meshgrid(k, k, k, indexing="ij")   # (Kx, Ky, Kz) along axes 0,1,2


def _fft(U):
    return np.fft.fftn(U, axes=(-3, -2, -1))


def _ifft(S):
    return np.real(np.fft.ifftn(S, axes=(-3, -2, -1)))


def leray(U, K):
    """Project the (3,N,N,N) real vector field onto div-free modes."""
    S = _fft(U)
    k2 = sum(k ** 2 for k in K)
    k2 = np.where(k2 == 0, 1.0, k2)
    kdotU = sum(K[i] * S[i] for i in range(3))
    Sl = np.stack([K[i] * kdotU / k2 for i in range(3)])
    Sl[:, 0, 0, 0] = 0
    return _ifft(S - Sl), _ifft(Sl)


def tendency(U, K):
    """Incompressible-Euler tendency  N(u) = -P[(u.grad)u]."""
    S = _fft(U)
    adv = np.zeros_like(U)
    for i in range(3):
        g = [_ifft(1j * K[a] * S[i]) for a in range(3)]
        adv[i] = sum(U[a] * g[a] for a in range(3))
    tr, _ = leray(-adv, K)
    return tr


def rel_l2(a, b):
    return 100.0 * np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30)


def band_masks(n, edges):
    kk = np.sqrt(sum(g ** 2 for g in np.meshgrid(*[np.fft.fftfreq(n) * n] * 3,
                                                 indexing="ij")))
    return [((kk >= lo) & (kk < hi), f"k{lo}-{hi}")
            for lo, hi in zip(edges[:-1], edges[1:])]


def band_gain(rec, ref, masks):
    """a_b = Re<F_rec, F_ref> / <F_ref, F_ref>, summed over components."""
    Fr, Fc = _fft(ref), _fft(rec)
    out = []
    for m, _ in masks:
        num = float(np.real(Fc[:, m] * np.conj(Fr[:, m])).sum())
        den = float((np.abs(Fr[:, m]) ** 2).sum())
        out.append(num / (den + 1e-30))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--members", type=int, nargs="+", required=True)
    ap.add_argument("--times", type=int, nargs="+", required=True)
    ap.add_argument("--bands", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    args = ap.parse_args()

    dcfg = OmegaConf.load(args.data)
    cfg = OmegaConf.load(args.config)
    comps = ["u", "v", "w"]
    mean = np.array([float(dcfg.means[c]) for c in comps])
    std = np.array([float(dcfg.stds[c]) for c in comps])

    acc = Accelerator()
    device = acc.device
    task = SYSTEM_REGISTRY[cfg.get("system_class", "FSQAE3DSystem")](cfg)
    task.prepare_model(acc)
    _t.load_checkpoint(task, Path(args.checkpoint), acc)
    task.eval()
    model = acc.unwrap_model(task.model)

    def roundtrip(vol, m, s):
        """(N,N,N) physical -> tokenizer -> physical, using stats (m, s)."""
        x = torch.from_numpy(((vol - m) / (s + 1e-6)).astype(np.float32))[None, None]
        x = x.to(device)
        with torch.autocast("cuda", torch.bfloat16, enabled=device.type == "cuda"), _s():
            rec = model(x)[0]
        return rec[0, 0].float().cpu().numpy() * s + m

    with h5py.File(str(dcfg.path), "r", swmr=True) as h:
        n = h["u"].shape[-1]
        K = _kgrid(n)
        edges = [b for b in args.bands if b <= n // 2]
        masks = band_masks(n, edges)
        hdr = "  ".join(lbl.rjust(8) for _, lbl in masks)

        rows = []
        with torch.no_grad(), task.ema.average_parameters():
            for mem in args.members:
                for t in args.times:
                    U0 = np.stack([h[c][mem, t].astype(np.float64) for c in comps])
                    U1 = np.stack([h[c][mem, t + 1].astype(np.float64) for c in comps])
                    R0 = np.stack([roundtrip(U0[i], mean[i], std[i]) for i in range(3)])
                    R1 = np.stack([roundtrip(U1[i], mean[i], std[i]) for i in range(3)])
                    P0, _ = leray(R0, K)
                    P1, _ = leray(R1, K)

                    e = R0 - U0
                    _, e_long = leray(e, K)
                    f_long = (np.linalg.norm(e_long) / (np.linalg.norm(e) + 1e-30)) ** 2

                    # [2] operator commutation
                    N_true = tendency(U0, K)
                    N_rec = tendency(R0, K)
                    N_prj = tendency(P0, K)

                    # [3] free delta = difference of two independently coded fields
                    d_true = U1 - U0
                    d_free = R1 - R0
                    d_freeP = P1 - P0

                    # [4] paid delta = increment pushed through the field code,
                    #     self-normalised (this is the out-of-distribution case)
                    ds = d_true.std()
                    d_paid = np.stack([roundtrip(d_true[i], 0.0, ds) for i in range(3)])

                    rows.append(dict(
                        mem=mem, t=t,
                        fld=rel_l2(R0, U0), fldP=rel_l2(P0, U0), flong=100 * f_long,
                        tend=rel_l2(N_rec, N_true), tendP=rel_l2(N_prj, N_true),
                        dfree=rel_l2(d_free, d_true), dfreeP=rel_l2(d_freeP, d_true),
                        dpaid=rel_l2(d_paid, d_true),
                        sig=d_true.std() / U0.std(),
                        gain_f=band_gain(R0, U0, masks),
                        gain_d=band_gain(d_free, d_true, masks),
                        gain_t=band_gain(N_rec, N_true, masks),
                    ))
                    print(f"[done] member {mem} t={t}", flush=True)

    print(f"\n{'='*100}")
    print("[1]+[3]+[4]  rel-L2 (%) of the VECTOR field / of the increment")
    print(f"{'='*100}")
    print(f"{'mem':>5} {'t':>4} | {'field':>7} {'fieldP':>7} {'err_long%':>9} | "
          f"{'tend':>7} {'tendP':>7} | {'d_free':>7} {'d_freeP':>7} {'d_paid':>7} | "
          f"{'sd/su':>6}")
    for r in rows:
        print(f"{r['mem']:>5} {r['t']:>4} | {r['fld']:7.2f} {r['fldP']:7.2f} "
              f"{r['flong']:9.2f} | {r['tend']:7.2f} {r['tendP']:7.2f} | "
              f"{r['dfree']:7.2f} {r['dfreeP']:7.2f} {r['dpaid']:7.2f} | {r['sig']:6.3f}")

    print(f"\n{'='*100}\nPER-BAND GAIN a_b  (1.0 = no attenuation)\n{'='*100}")
    print(f"{'mem':>5} {'t':>4} {'quantity':>10}  {hdr}")
    for r in rows:
        for key, lbl in (("gain_f", "field"), ("gain_d", "d_free"), ("gain_t", "tendency")):
            print(f"{r['mem']:>5} {r['t']:>4} {lbl:>10}  "
                  + "  ".join(f"{v:8.4f}" for v in r[key]))


if __name__ == "__main__":
    main()
