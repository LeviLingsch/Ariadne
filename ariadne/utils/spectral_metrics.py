"""
Spectral / multiscale diagnostics for 3D scalar fields.

Implements the band-pass relative L2 used in Armegioiu et al.
(arxiv 2602.06689 / 2602.18794) and the standard CFD reconstruction battery
(radial energy spectrum, log-spectral distance, voxel-PDF W1, value-statistics
error) used in GenCFD (arxiv 2409.18359).

All routines assume:
  * inputs are real 3D fields with shape (..., D, H, W);
  * the leading dims are batch / channel-like (broadcast-safe);
  * grids are isotropic on a periodic-style domain (we just use the integer
    wavenumber index — units don't matter as long as they're consistent).
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import torch


# ─── Wavenumber grid + band masks ─────────────────────────────────────────────
def build_radial_wavenumbers(
    shape: tuple[int, int, int],
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """|k| on the FFT grid (integer modes), shape (D, H, W)."""
    D, H, W = shape
    kz = torch.fft.fftfreq(D, d=1.0, device=device) * D
    ky = torch.fft.fftfreq(H, d=1.0, device=device) * H
    kx = torch.fft.fftfreq(W, d=1.0, device=device) * W
    KZ, KY, KX = torch.meshgrid(kz, ky, kx, indexing="ij")
    return torch.sqrt(KX * KX + KY * KY + KZ * KZ)


def dyadic_band_edges(N: int) -> list[tuple[float, float]]:
    """[(2^j, 2^{j+1}) ...] up to Nyquist. Always includes [N/2, ∞) for tail."""
    edges = []
    k = 1.0
    nyq = N / 2.0
    while k < nyq:
        edges.append((k, min(2.0 * k, nyq)))
        k *= 2
    return edges


def equal_log_band_edges(N: int, n_bands: int = 3) -> list[tuple[float, float]]:
    """`n_bands` log-spaced bands covering [1, N/2]."""
    nyq = N / 2.0
    bounds = np.geomspace(1.0, nyq, n_bands + 1)
    return [(float(bounds[i]), float(bounds[i + 1])) for i in range(n_bands)]


# ─── Per-band relative L2 ─────────────────────────────────────────────────────
def band_pass_relative_l2(
    u_pred: torch.Tensor,
    u_true: torch.Tensor,
    band_edges: Iterable[tuple[float, float]],
    k_mag: torch.Tensor | None = None,
    eps: float = 1e-12,
) -> dict[str, float]:
    """
    For each (k_lo, k_hi), compute relative L2 between band-passed fields:
        E_j = || FFT^{-1}( û_pred * 1_{B_j} ) - FFT^{-1}( û_true * 1_{B_j} ) ||_2
            / || FFT^{-1}( û_true * 1_{B_j} ) ||_2

    By Parseval, this equals the relative L2 of the *spectral* residual on the
    masked shell — we compute it in spectral space (no inverse FFT needed) for
    cheapness:
        || (û_pred - û_true) * 1_{B_j} ||_F  /  || û_true * 1_{B_j} ||_F .

    Args
    ----
    u_pred, u_true: real tensors of shape (..., D, H, W); leading dims are
        reduced over.
    band_edges:  iterable of (k_lo, k_hi); units = integer wavenumbers.
    k_mag:       precomputed |k| grid (optional, will be built on demand).
    """
    assert u_pred.shape == u_true.shape, f"shape mismatch {u_pred.shape} vs {u_true.shape}"
    D, H, W = u_pred.shape[-3:]
    if k_mag is None:
        k_mag = build_radial_wavenumbers((D, H, W), device=u_pred.device)
    assert k_mag.shape == (D, H, W)

    Up = torch.fft.fftn(u_pred, dim=(-3, -2, -1))
    Ut = torch.fft.fftn(u_true, dim=(-3, -2, -1))
    diff_sq = (Up - Ut).abs() ** 2  # real
    true_sq = Ut.abs() ** 2          # real

    real_dtype = diff_sq.dtype
    out: dict[str, float] = {}
    for (lo, hi) in band_edges:
        mask = ((k_mag >= lo) & (k_mag < hi)).to(real_dtype)
        num = torch.sqrt((diff_sq * mask).sum())
        den = torch.sqrt((true_sq * mask).sum()) + eps
        out[f"band_{lo:.2f}_{hi:.2f}"] = float((num / den).item()) * 100  # percent
    return out


# ─── Radial energy spectrum E(k) ──────────────────────────────────────────────
def radial_energy_spectrum(
    u: torch.Tensor,
    k_mag: torch.Tensor | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Bin |û|^2 / 2 into integer shells.
    Averages over any leading dims (so pass a single volume or a batch).

    Returns
    -------
    k_centers: (n_bins,) integer wavenumbers (0..floor(N/2))
    E:         (n_bins,) energy per shell, averaged over leading dims.
    """
    D, H, W = u.shape[-3:]
    if k_mag is None:
        k_mag = build_radial_wavenumbers((D, H, W), device=u.device)
    U = torch.fft.fftn(u, dim=(-3, -2, -1))
    psd = 0.5 * (U.abs() ** 2)  # half * power → energy

    # Average over leading dims (batch, channel) → shape (D, H, W)
    while psd.ndim > 3:
        psd = psd.mean(dim=0)

    k_int = k_mag.round().to(torch.long).flatten().cpu().numpy()
    weights = psd.flatten().cpu().numpy()
    n_bins = int(min(D, H, W) // 2) + 1
    bins = np.bincount(k_int, weights=weights, minlength=n_bins)[:n_bins]
    counts = np.bincount(k_int, minlength=n_bins)[:n_bins]
    # avoid div-by-zero on empty bins (kept for plotting)
    counts = np.maximum(counts, 1)
    E = bins / counts
    return np.arange(n_bins), E


def log_spectral_distance(
    E_pred: np.ndarray,
    E_true: np.ndarray,
    eps: float = 1e-12,
    k_min: int = 1,
) -> float:
    """RMS of log10 ratios over wavenumbers k >= k_min (skip k=0 DC bin)."""
    lp = np.log10(np.maximum(E_pred[k_min:], eps))
    lt = np.log10(np.maximum(E_true[k_min:], eps))
    return float(np.sqrt(np.mean((lp - lt) ** 2)))


# ─── Voxel PDF (1-Wasserstein) ────────────────────────────────────────────────
def wasserstein1_voxel(
    u_pred: torch.Tensor,
    u_true: torch.Tensor,
    n_samples: int | None = 200_000,
) -> float:
    """
    Empirical 1-Wasserstein between voxel-value distributions, computed via the
    closed-form for 1D Wasserstein: W1 = mean(|sort(p) - sort(q)|).
    Subsamples to `n_samples` voxels per side for speed.
    """
    a = u_pred.detach().reshape(-1)
    b = u_true.detach().reshape(-1)
    if n_samples is not None and a.numel() > n_samples:
        idx = torch.randperm(a.numel(), device=a.device)[:n_samples]
        a = a[idx]
        b = b[idx]
    a_sorted, _ = torch.sort(a)
    b_sorted, _ = torch.sort(b)
    return float((a_sorted - b_sorted).abs().mean().item())


# ─── Simple value-statistics errors ──────────────────────────────────────────
def stat_errors(u_pred: torch.Tensor, u_true: torch.Tensor) -> dict[str, float]:
    """Relative errors on mean, std, total energy (sum u^2)."""
    eps = 1e-12

    mt = u_true.mean()
    mp = u_pred.mean()
    st = u_true.std()
    sp = u_pred.std()
    et = (u_true ** 2).sum()
    ep = (u_pred ** 2).sum()

    return {
        "mean_abs_err":      float((mp - mt).abs().item()),
        "std_rel_err_pct":   float((sp - st).abs() / (st.abs() + eps) * 100),
        "energy_rel_err_pct": float((ep - et).abs() / (et.abs() + eps) * 100),
    }
