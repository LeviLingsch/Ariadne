"""Multi-scale reconstruction losses.

Motivation (measured on Taylor-Green, member 9820, t=50): a plain L1 objective
weights each spatial scale by its share of the field's ENERGY. At late times 40%
of the energy sits in k=2-4 and only 17% in k=11-16, even though k=11-16 holds
10570 of the 15496 Fourier coefficients. The optimiser therefore buys large-scale
accuracy with small-scale accuracy, and the trained tokenizer ends up Pareto-
dominated: at a fixed latent budget an equal-per-band allocation reaches 0.994
coherence in EVERY band at 29.0% rel-L1, while the L1-trained model reaches 0.866
in the top band at 33.2%.

NORMALISATION -- read before changing.
An earlier version of this file scored each band by its own RELATIVE error,
    ||dF||^2_band / ||F_ref||^2_band,
which is degenerate on this data. Taylor-Green at t=0 is essentially a single
Fourier mode, so the high bands carry ~1e-17 of the energy and the ratio
explodes (observed: training_loss 3.7e10). Flooring the denominator with
delta * E_total fixed the explosion but created a WORSE failure: an empty band
then amplifies any emitted energy by 1/delta while emitting nothing costs
exactly zero, so output suppression becomes the cheap optimum. Both arms trained
that way collapsed -- the spectral arm to energy ratio 0.00 in every band
(rel-L1 100%), the CDD arm to 0.67/0.23/0.06/0.03/0.03.

Both losses here therefore normalise by the TOTAL field magnitude and carry
FIXED per-band weights. Predicting zero then yields sum_b w_b * (share of band b),
i.e. the MAXIMUM of the loss, so suppression is the worst strategy rather than
the best, and no denominator can approach zero.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

_SPATIAL = (-3, -2, -1)


# ──────────────────────────────────────────────────────────────────────────────
# Fourier dyadic bands
# ──────────────────────────────────────────────────────────────────────────────
def dyadic_masks_3d(n: int, device, dtype=torch.float32, min_k: float = 1.0):
    """Masks for dyadic shells [1,2), [2,4), [4,8), ... up to Nyquist.

    Empty shells are dropped: at n=32 the [0.5,1) shell contains no lattice
    point, and keeping it contributed a zero numerator while still counting in
    the weight normaliser, silently rescaling the whole loss.
    """
    k = torch.fft.fftfreq(n, device=device) * n
    kz, ky, kx = torch.meshgrid(k, k, k, indexing="ij")
    kmag = torch.sqrt(kx**2 + ky**2 + kz**2)
    masks, lo = [], float(min_k)
    while lo < n / 2:
        hi = min(lo * 2, n / 2)
        m = ((kmag >= lo) & (kmag < hi)).to(dtype)
        if m.sum() > 0:
            masks.append(m)
        lo = hi
    return masks


class BandWeightedSpectralLoss(nn.Module):
    """sum_b  w_b * ||F_rec - F_ref||^2_band / ||F_ref||^2_total.

    Normalising by the TOTAL energy (not the band's own) keeps every term
    bounded and makes zero-output the worst case rather than the best. The
    rebalancing across scales comes entirely from the fixed `weights`, which is
    a tunable knob rather than a per-sample amplifier that can diverge.

    `weights` is ordered coarse -> fine. If omitted, every band gets 1.0, which
    reproduces a plain (total-energy-normalised) spectral L2.
    """

    def __init__(self, weights=None, min_k: float = 1.0, eps: float = 1e-12):
        super().__init__()
        self.weights = list(weights) if weights is not None else None
        self.min_k = min_k
        self.eps = eps
        self._cache: dict = {}

    def _masks(self, n, device, dtype):
        key = (n, device, dtype)
        if key not in self._cache:
            self._cache[key] = dyadic_masks_3d(n, device, dtype, self.min_k)
        return self._cache[key]

    def forward(self, rec: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        # torch.fft has no bf16 kernels and autocast is active in training.
        rec32, ref32 = rec.float(), ref.float()
        masks = self._masks(ref32.shape[-1], ref32.device, ref32.dtype)
        Fr = torch.fft.fftn(ref32, dim=_SPATIAL)
        Fc = torch.fft.fftn(rec32, dim=_SPATIAL)
        num_all = (Fc - Fr).abs().pow(2)
        e_tot = Fr.abs().pow(2).sum(dim=_SPATIAL) + self.eps

        w = self.weights or [1.0] * len(masks)
        if len(w) != len(masks):
            raise ValueError(f"{len(w)} weights for {len(masks)} bands "
                             f"(grid {ref32.shape[-1]}^3)")
        total, wsum = ref32.new_zeros(()), 0.0
        for wi, m in zip(w, masks):
            if wi == 0:
                continue
            total = total + wi * ((num_all * m).sum(dim=_SPATIAL) / e_tot).mean()
            wsum += wi
        return total / max(wsum, 1e-12)


# ──────────────────────────────────────────────────────────────────────────────
# Constrained Diffusion Decomposition (Li 2022, arXiv:2201.05484), signed, 3D
# ──────────────────────────────────────────────────────────────────────────────
def _gauss_kernel1d(sigma: float, device, dtype):
    radius = max(1, int(math.ceil(3.0 * sigma)))
    x = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    k = torch.exp(-(x**2) / (2 * sigma * sigma))
    return k / k.sum()


def _blur3d(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur with CIRCULAR padding (these domains are periodic)."""
    c = x.shape[1]
    k = _gauss_kernel1d(sigma, x.device, x.dtype)
    r = (k.numel() - 1) // 2
    for dim in range(2, 5):
        shape = [1, 1, 1, 1, 1]
        shape[dim] = k.numel()
        w = k.view(shape).expand(c, 1, *shape[2:])
        pad = [0, 0, 0, 0, 0, 0]          # F.pad order: (W_l,W_r,H_l,H_r,D_l,D_r)
        pad[(4 - dim) * 2] = r
        pad[(4 - dim) * 2 + 1] = r
        x = F.conv3d(F.pad(x, pad, mode="circular"), w, groups=c)
    return x


def cdd_decompose_3d(x: torch.Tensor, scales=(2, 4, 8), e_rel: float = 0.5,
                     t_start: float = 0.5):
    """Signed Constrained Diffusion Decomposition.

    Returns (bands, residual) with sum(bands) + residual == x to float precision
    BY CONSTRUCTION: each iteration adds to the band exactly what it subtracts
    from the running field, so the sum telescopes. Verified to 5e-7 for every
    e_rel tried, which is what lets us use far fewer iterations than the
    reference implementation and stay exactly invertible.

    The constraint `d * cur > 0` keeps only the part of each smoothing increment
    that moves a voxel TOWARD zero -- the discrete form of
        dI/dt = sgn(I) H(-sgn(I) lap I) lap I.
    It is a.e. differentiable (a multiplicative 0/1 mask, like ReLU).
    """
    bands = []
    cur = x
    t_beg = float(t_start)
    for s in scales:
        t_end = 0.5 * float(s) ** 2
        if t_end <= t_beg:
            bands.append(torch.zeros_like(x))
            continue
        n_iter = max(1, int(round((t_end - t_beg) / max(t_beg * e_rel, 1e-6))))
        dt = (t_end - t_beg) / n_iter
        sigma = math.sqrt(2.0 * dt)
        band = torch.zeros_like(cur)
        for _ in range(n_iter):
            d = cur - _blur3d(cur, sigma)
            d = d * ((d * cur) > 0).to(d.dtype)          # the constraint
            band = band + d
            cur = cur - d
        bands.append(band)
        t_beg = t_end
    return bands, cur


class CDDBandLoss(nn.Module):
    """sum_b w_b * ||band_rec - band_ref||_1 / ||ref||_1.

    Same normalisation discipline as the spectral loss: the denominator is the
    total field magnitude, so no band can divide by ~0 and zero-output is the
    worst case. `weights` is ordered fine -> coarse, matching `scales`, with the
    residual last when `include_residual`.
    """

    def __init__(self, scales=(2, 4, 8), e_rel: float = 0.5, weights=None,
                 include_residual: bool = True, eps: float = 1e-12):
        super().__init__()
        self.scales = tuple(scales)
        self.e_rel = e_rel
        self.weights = list(weights) if weights is not None else None
        self.include_residual = include_residual
        self.eps = eps

    def forward(self, rec: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        rec32, ref32 = rec.float(), ref.float()
        b_rec, r_rec = cdd_decompose_3d(rec32, self.scales, self.e_rel)
        b_ref, r_ref = cdd_decompose_3d(ref32, self.scales, self.e_rel)
        if self.include_residual:
            b_rec, b_ref = b_rec + [r_rec], b_ref + [r_ref]

        a_tot = ref32.abs().sum(dim=_SPATIAL) + self.eps
        w = self.weights or [1.0] * len(b_ref)
        if len(w) != len(b_ref):
            raise ValueError(f"{len(w)} weights for {len(b_ref)} CDD components")
        total, wsum = ref32.new_zeros(()), 0.0
        for wi, br, bf in zip(w, b_rec, b_ref):
            if wi == 0:
                continue
            total = total + wi * ((br - bf).abs().sum(dim=_SPATIAL) / a_tot).mean()
            wsum += wi
        return total / max(wsum, 1e-12)
