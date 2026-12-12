#!/usr/bin/env python
"""SGS CLOSURE PROBE -- the one place where a 'delta / operator' token stream is
provably NOT redundant.

For the full-resolution field, the tendency is a deterministic functional of the
state, so tokenizing it adds no information. That argument breaks under
COARSE-GRAINING. With a filter (.)~ the filtered Euler equation reads

    d u~ /dt = -P[(u~.grad)u~]  -  P[div tau],      tau_ij = (u_i u_j)~ - u~_i u~_j

and the closure term div tau is NOT a function of u~. Whatever information a
delta stream could carry beyond the field stream lives exactly there.

This measures how big that term is, using the PAIRED shear datasets
(ManyTimesHighRes 128^3 and ManyTimesLowRes 64^3, same trajectories).

Reported per timestep:
  * energy of the 128^3 field above the 64^3 Nyquist (what the coarse grid loses)
  * ||P div tau|| / ||P[(u~.grad)u~]||  -- the closure fraction, globally and per
    dyadic band of the coarse grid
  * rel-L2 between the STORED 64^3 field and the spectrally filtered 128^3 field
    (tells us whether the low-res file is a filtered or a subsampled view --
    a subsampled one is aliased and the closure term is then not the whole story)

Usage:
  python scripts/sgs_closure_probe.py --members 0 1 --times 0 6 12 18 23
"""
from __future__ import annotations

import argparse

import h5py
import numpy as np

HI = "/path/to/raw_data/synthetic/IEU_3D_CylindricalShearFlowManyTimesHighRes.nc"
LO = "/path/to/raw_data/synthetic/IEU_3D_CylindricalShearFlowManyTimesLowRes.nc"


def kgrid(n, L=1.0):
    k = np.fft.fftfreq(n, d=L / n) * 2 * np.pi
    return np.meshgrid(k, k, k, indexing="ij")


def fft(u):
    return np.fft.fftn(u, axes=(-3, -2, -1))


def ifft(S):
    return np.real(np.fft.ifftn(S, axes=(-3, -2, -1)))


def coarsen(u_hi, n_lo):
    """Sharp spectral cutoff + restriction to the n_lo grid (a Galerkin filter).

    Keeps modes |k_i| < n_lo/2 in every direction; scales by (n_lo/n_hi)^3 so the
    inverse transform on the small grid reproduces the filtered field.
    """
    n_hi = u_hi.shape[-1]
    S = fft(u_hi)
    h = n_lo // 2
    idx = np.r_[0:h, n_hi - h:n_hi]
    S = S[..., idx, :, :][..., :, idx, :][..., :, :, idx]
    return ifft(S) * (n_lo / n_hi) ** 3


def leray(U, K):
    S = fft(U)
    k2 = sum(k ** 2 for k in K)
    k2 = np.where(k2 == 0, 1.0, k2)
    kdotU = sum(K[i] * S[i] for i in range(3))
    Sl = np.stack([K[i] * kdotU / k2 for i in range(3)])
    Sl[:, 0, 0, 0] = 0
    return ifft(S - Sl)


def adv(U, K):
    """(u.grad)u"""
    S = fft(U)
    out = np.zeros_like(U)
    for i in range(3):
        g = [ifft(1j * K[a] * S[i]) for a in range(3)]
        out[i] = sum(U[a] * g[a] for a in range(3))
    return out


def div_tensor(T, K):
    """(div tau)_i = d_j tau_ij  for T[i][j]."""
    out = np.zeros(T.shape[1:], dtype=float)
    out = np.stack([sum(ifft(1j * K[j] * fft(T[i, j])) for j in range(3))
                    for i in range(3)])
    return out


def bands(n):
    kk = np.sqrt(sum(g ** 2 for g in np.meshgrid(*[np.fft.fftfreq(n) * n] * 3,
                                                 indexing="ij")))
    out, lo = [], 1.0
    while lo < n / 2:
        hi = min(2 * lo, n / 2)
        m = (kk >= lo) & (kk < hi)
        if m.sum():
            out.append((m, f"k{int(lo)}-{int(hi)}"))
        lo = hi
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", type=int, nargs="+", default=[0])
    ap.add_argument("--times", type=int, nargs="+", default=[0, 6, 12, 18, 23])
    ap.add_argument("--nlo", type=int, nargs="+", default=None,
                    help="filter widths to test (default: the stored low-res grid)")
    args = ap.parse_args()

    comps = ["u", "v", "w"]
    with h5py.File(HI, "r", swmr=True) as fh, h5py.File(LO, "r", swmr=True) as fl:
        n_hi = fh["u"].shape[-1]
        n_lo_store = fl["u"].shape[-1]
        widths = args.nlo or [n_lo_store]
        print(f"hi={n_hi}^3  stored lo={n_lo_store}^3  widths={widths}")
        print(f"\n{'mem':>4} {'t':>4} | {'E>Nyq_lo %':>11} {'lo-vs-filt %':>13} | "
              f"{'||Pdiv tau|| / ||P adv~|| %':>28} | per-band closure %")
        for n_lo in widths:
          Klo = kgrid(n_lo); B = bands(n_lo)
          print(f"\n### filter width {n_lo}^3 ###")
          for mem in args.members:
            for t in args.times:
                  Uh = np.stack([fh[c][mem, t].astype(np.float64) for c in comps])
                  Ul_stored = (np.stack([fl[c][mem, t].astype(np.float64) for c in comps])
                               if n_lo == n_lo_store else None)

                  Sh = fft(Uh)
                  kk = np.sqrt(sum(g ** 2 for g in np.meshgrid(
                      *[np.fft.fftfreq(n_hi) * n_hi] * 3, indexing="ij")))
                  E = np.abs(Sh) ** 2
                  frac_hi = 100 * E[:, kk >= n_lo / 2].sum() / E.sum()

                  Ub = np.stack([coarsen(Uh[i], n_lo) for i in range(3)])
                  rel_store = (100 * np.linalg.norm(Ub - Ul_stored) / np.linalg.norm(Ul_stored)
                               if Ul_stored is not None else float("nan"))

                  # tau_ij = filter(u_i u_j) - ub_i ub_j
                  tau = np.zeros((3, 3) + Ub.shape[1:])
                  for i in range(3):
                      for j in range(i, 3):
                          f = coarsen(Uh[i] * Uh[j], n_lo) - Ub[i] * Ub[j]
                          tau[i, j] = f
                          tau[j, i] = f

                  res = leray(-adv(Ub, Klo), Klo)          # resolved tendency
                  sgs = leray(-div_tensor(tau, Klo), Klo)  # closure tendency

                  r = 100 * np.linalg.norm(sgs) / (np.linalg.norm(res) + 1e-30)
                  Sr, Ss = fft(res), fft(sgs)
                  pb = [100 * np.sqrt((np.abs(Ss[:, m]) ** 2).sum() /
                                      max((np.abs(Sr[:, m]) ** 2).sum(), 1e-30))
                        for m, _ in B]
                  lbl = " ".join(l.rjust(8) for _, l in B)
                  if mem == args.members[0] and t == args.times[0]:
                      print(" " * 62 + "| " + lbl)
                  print(f"{mem:>4} {t:>4} | {frac_hi:11.4f} {rel_store:13.3f} | "
                        f"{r:28.2f} | " + " ".join(f"{v:8.2f}" for v in pb))


if __name__ == "__main__":
    main()
