#!/usr/bin/env python
"""Latent-size sizing oracle: how small can the token grid be, WITHOUT training?

Two reference codecs are evaluated on raw fields, at exactly the degrees of
freedom a latent grid of side M would have if it were a plain scalar resampling:

  * Fourier truncation to the M^d lowest modes  (LINEAR / band-limiting)
  * Haar top-K with K = M^d coefficients        (NONLINEAR / local, shock-friendly)

Why this matters
----------------
Measuring "fraction of spectral energy above the latent Nyquist" is NOT a floor
on what a learned tokenizer can retain: the latent carries C channels per site,
not one scalar, so its DOF are C * M^d. Calibrated against five trained Phaedra
tokenizers, the measured relation is

    tokenizer relL1  ~=  0.35 (range 0.26-0.43) x Fourier-truncation relL1

so this script predicts a tokenizer's reconstruction error for a candidate
latent grid in minutes of CPU instead of 6-8 h of GPU.

Also note: the energy-above-k metric is NOT invariant to removing the field
mean. For CEU_2D_RiemannCurvedLowRes rho at t=20 it reads 2.76% on the raw
field and 19.03% after demeaning. Zero-mean velocity fields are unaffected.
Comparing demeaned compressible scalars against raw velocities inflates the 2D
numbers by ~7x and reverses the dataset ranking.

Usage
-----
  python scripts/sizing_oracle.py --data <file.nc> --fields rho u v E \
      --members 9980 9988 --times 0 10 20 --grids 32 16 [--haar]
"""
from __future__ import annotations
import argparse
import numpy as np
import h5py


def fourier_trunc(f: np.ndarray, M: int) -> np.ndarray:
    N, d = f.shape[-1], f.ndim
    if M >= N:
        return f.copy()
    keep = np.zeros(N, bool); h = M // 2; keep[:h] = True; keep[-h:] = True
    mask = np.ones([N] * d, bool)
    for ax in range(d):
        sh = [1] * d; sh[ax] = N
        mask &= keep.reshape(sh)
    return np.real(np.fft.ifftn(np.fft.fftn(f) * mask))


def haar_fwd(f: np.ndarray, levels: int) -> np.ndarray:
    d = f.ndim; out = f.astype(np.float64).copy(); n = f.shape[-1]
    for _ in range(levels):
        idx = tuple(slice(0, n) for _ in range(d)); cur = out[idx]
        for ax in range(d):
            lo = (np.take(cur, np.arange(0, n, 2), axis=ax) + np.take(cur, np.arange(1, n, 2), axis=ax)) / np.sqrt(2)
            hi = (np.take(cur, np.arange(0, n, 2), axis=ax) - np.take(cur, np.arange(1, n, 2), axis=ax)) / np.sqrt(2)
            cur = np.concatenate([lo, hi], axis=ax)
        out[idx] = cur; n //= 2
    return out


def haar_inv(c: np.ndarray, levels: int, N: int) -> np.ndarray:
    d = c.ndim; out = c.copy()
    for i in range(levels):
        n = N >> (levels - 1 - i)
        idx = tuple(slice(0, n) for _ in range(d)); cur = out[idx]
        for ax in range(d):
            half = n // 2
            lo = np.take(cur, np.arange(0, half), axis=ax); hi = np.take(cur, np.arange(half, n), axis=ax)
            e = (lo + hi) / np.sqrt(2); o = (lo - hi) / np.sqrt(2)
            sh = list(cur.shape); sh[ax] = n; new = np.empty(sh)
            s1 = [slice(None)] * d; s1[ax] = slice(0, n, 2)
            s2 = [slice(None)] * d; s2[ax] = slice(1, n, 2)
            new[tuple(s1)] = e; new[tuple(s2)] = o; cur = new
        out[idx] = cur
    return out


def top_k(c: np.ndarray, K: int) -> np.ndarray:
    flat = np.abs(c).ravel()
    if K >= flat.size:
        return c.copy()
    return np.where(np.abs(c) >= np.partition(flat, -K)[-K], c, 0.0)


def rel(a, b):
    return (100 * np.abs(a - b).sum() / np.abs(a).sum(),
            100 * np.linalg.norm(a - b) / np.linalg.norm(a))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--fields", nargs="+", required=True)
    ap.add_argument("--members", nargs=2, type=int, default=[9980, 9988])
    ap.add_argument("--times", nargs="+", type=int, required=True)
    ap.add_argument("--grids", nargs="+", type=int, required=True, help="candidate latent edge lengths M")
    ap.add_argument("--haar", action="store_true", help="also run the nonlinear Haar top-K oracle")
    ap.add_argument("--ratio", type=float, default=0.35, help="calibrated tokenizer/truncation relL1 ratio")
    args = ap.parse_args()

    acc = {M: ([], [], []) for M in args.grids}
    with h5py.File(args.data, "r", swmr=True) as h:
        N = h[args.fields[0]].shape[-1]
        d = h[args.fields[0]].ndim - 2
        levels = int(np.log2(N))
        for m in range(*args.members):
            for t in args.times:
                for fl in args.fields:
                    f = h[fl][m, t].astype(np.float64)
                    if np.abs(f).sum() < 1e-9:     # constant/zero field -> undefined rel error
                        continue
                    c = haar_fwd(f, levels) if args.haar else None
                    for M in args.grids:
                        l1, l2 = rel(f, fourier_trunc(f, M))
                        acc[M][0].append(l1); acc[M][1].append(l2)
                        if args.haar:
                            acc[M][2].append(rel(f, haar_inv(top_k(c, M ** d), levels, N))[0])

    print(f"\n{args.data}   N={N}^{d}   n={len(acc[args.grids[0]][0])} fields")
    for M in args.grids:
        a = np.array(acc[M][0]); b = np.array(acc[M][1])
        se = a.std(ddof=1) / np.sqrt(a.size)
        line = (f"  latent {M}^{d} ({(N/M)**d:6.1f}x fewer sites): "
                f"Fourier relL1={a.mean():6.2f} +/- {se:.2f}%  relL2={b.mean():6.2f}%"
                f"   -> PREDICTED tokenizer relL1 ~= {args.ratio * a.mean():5.2f}%")
        if args.haar:
            line += f"   | Haar top-K relL1={np.mean(acc[M][2]):6.2f}%"
        print(line)


if __name__ == "__main__":
    main()
