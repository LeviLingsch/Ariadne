"""Reconstruction metrics for the joint tokenizer's evaluation (eval_joint.py, ariadne_figures.py); added 5 Oct 2026 for
the technical report.

Per field, pooled over the items of an evaluation set, in physical units:
  rel-L1 (%)  = 100 * sum|x_hat - x| / sum|x|
  rel-L2 (%)  = 100 * sqrt( sum (x_hat - x)^2 / sum x^2 )
  LSD         = log-spectral distance, grid datasets only: the RMS over integer wavenumbers k >= 1 of
                log10( E_hat(k) / E(k) ), where E(k) is the shell-averaged energy spectrum 0.5 |FFT(x)|^2 (shells
                round(|k|), k in integer modes, n_bins = min(shape) // 2 + 1) averaged over the set's items.
                This is ariadne/utils/spectral_metrics.py (radial_energy_spectrum + log_spectral_distance, as used by
                scripts/eval_tokenizer.py), written in numpy for 2D and 3D grids.
"Mean" = the average of the per-field values over a dataset's dynamic fields; "pooled" = the same sums over all dynamic
fields together (L1, L2). Static fields are reported per field but left out of mean and pooled.
"""
from __future__ import annotations

import numpy as np

_SHELLS = {}


def _shells(shape):
    key = tuple(int(n) for n in shape)
    if key not in _SHELLS:
        ks = np.meshgrid(*[np.fft.fftfreq(n) * n for n in key], indexing="ij")
        kmag = np.sqrt(sum(k * k for k in ks))
        kint = np.rint(kmag).astype(np.int64).ravel()          # round half to even, like torch.round
        nb = int(min(key) // 2) + 1
        cnt = np.maximum(np.bincount(kint, minlength=nb)[:nb], 1)
        _SHELLS[key] = (kint, nb, cnt)
    return _SHELLS[key]


def radial_energy_spectrum(x):
    """Shell-averaged energy spectrum of one 2D or 3D field -> (n_bins,) for k = 0 .. min(shape) // 2."""
    x = np.asarray(x, np.float64)
    kint, nb, cnt = _shells(x.shape)
    psd = 0.5 * np.abs(np.fft.fftn(x)) ** 2
    return np.bincount(kint, weights=psd.ravel(), minlength=nb)[:nb] / cnt


def log_spectral_distance(e_pred, e_true, eps=1e-12, k_min=1):
    """RMS of log10 ratios over wavenumbers k >= k_min (skips the k = 0 bin); = spectral_metrics.log_spectral_distance."""
    lp = np.log10(np.maximum(np.asarray(e_pred, np.float64)[k_min:], eps))
    lt = np.log10(np.maximum(np.asarray(e_true, np.float64)[k_min:], eps))
    return float(np.sqrt(np.mean((lp - lt) ** 2)))


class SetMetrics:
    """Per-field sums over the items of one evaluation set: |e|, |x| (rel-L1), e^2, x^2 (rel-L2) and, for grids, the
    summed energy spectra of prediction and truth (LSD)."""

    def __init__(self):
        self.s = {}

    def add(self, field, pred, true, grid=None):
        """pred / true: the scored values (any shape, same order). grid: optional (pred_grid, true_grid), the full 2D or
        3D fields of a grid item, for the spectra."""
        p = np.asarray(pred, np.float64)
        t = np.asarray(true, np.float64)
        d = self.s.setdefault(field, dict(l1e=0.0, l1t=0.0, l2e=0.0, l2t=0.0, ep=None, et=None, n=0))
        e = p - t
        d["l1e"] += float(np.abs(e).sum())
        d["l1t"] += float(np.abs(t).sum())
        d["l2e"] += float((e * e).sum())
        d["l2t"] += float((t * t).sum())
        if grid is not None:
            ep, et = radial_energy_spectrum(grid[0]), radial_energy_spectrum(grid[1])
            d["ep"] = ep if d["ep"] is None else d["ep"] + ep
            d["et"] = et if d["et"] is None else d["et"] + et
            d["n"] += 1

    def summary(self, fields, static_fields=()):
        """-> dict of per_field_relL1 / per_field_relL2 / per_field_lsd and mean_* / pooled_* over the dynamic fields."""
        per1, per2, lsd = {}, {}, {}
        for f, d in self.s.items():
            if d["l1t"] > 0:
                per1[f] = 100.0 * d["l1e"] / d["l1t"]
            if d["l2t"] > 0:
                per2[f] = 100.0 * float(np.sqrt(d["l2e"] / d["l2t"]))
            if d["n"] > 0:
                lsd[f] = log_spectral_distance(d["ep"] / d["n"], d["et"] / d["n"])
        dyn = [f for f in fields if f not in set(static_fields) and f in per1]
        out = dict(per_field_relL1=per1, per_field_relL2=per2, per_field_lsd=lsd or None,
                   mean_relL1=float(np.mean([per1[f] for f in dyn])) if dyn else None,
                   mean_relL2=float(np.mean([per2[f] for f in dyn if f in per2])) if dyn else None,
                   mean_lsd=(float(np.mean([lsd[f] for f in dyn if f in lsd])) if any(f in lsd for f in dyn) else None))
        if dyn:
            out["pooled_relL1"] = 100.0 * sum(self.s[f]["l1e"] for f in dyn) / max(sum(self.s[f]["l1t"] for f in dyn), 1e-300)
            out["pooled_relL2"] = 100.0 * float(np.sqrt(sum(self.s[f]["l2e"] for f in dyn)
                                                        / max(sum(self.s[f]["l2t"] for f in dyn), 1e-300)))
        else:
            out["pooled_relL1"] = out["pooled_relL2"] = None
        return out


DEFINITIONS = ("rel-L1 % = 100 sum|e| / sum|x|; rel-L2 % = 100 sqrt(sum e^2 / sum x^2); both pooled over the set's items "
               "per field, physical units. LSD (grids only) = RMS over k >= 1 of log10(E_pred(k) / E_true(k)), E = shell-"
               "averaged 0.5 |FFT|^2 averaged over the set's items (ariadne/utils/spectral_metrics.py). mean = average "
               "over dynamic fields; pooled = sums over dynamic fields.")
