"""Continuous-latent ablation of the joint tokenizer (train_joint.py --no-quant, 26 Oct 2026): Ariadne trained WITHOUT
quantization, the continuous baseline of the public-data ablations.

Drop-in replacements for the two quantizers, called by patch_encoder_context.quantize exactly like them
(``q(z (L, 1, d)) -> (out (L, 1, d), idx (L, 1))``; quantize() multiplies ``out`` by the scale). The decoder reads the
values the quantizers would have rounded, i.e. the latent that eval_joint.py --bypass-quant decodes:
  * morphology: the cosine VQ's input direction, l2-normalised (no snap to a code, no codebook, no commitment loss);
    with an FSQ morphology, the bounded, unrounded FSQ value;
  * amplitude: the bounded, unrounded FSQ value.
Gradients pass exactly (no straight-through estimator). The indices are for logging only: 0 for the normalised
morphology (there is no codebook), otherwise FSQ's index of the rounded value. Neither module has state-dict entries.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ContinuousSphere(nn.Module):
    """The cosine VQ (joint/vq.py) without the snap: out = normalise(z) / scale."""

    def __init__(self, dim: int = 8, scale: float = 10.0):
        super().__init__()
        self.dim, self.scale = int(dim), float(scale)
        self.codebook_size = 1               # no codebook (code-usage statistics in validation / evaluation)

    def forward(self, z):
        shp = z.shape
        zn = F.normalize(z.reshape(-1, self.dim).float(), dim=-1, eps=1e-6)
        idx = torch.zeros(zn.shape[0], dtype=torch.long, device=z.device)
        return (zn / self.scale).reshape(shp).to(z.dtype), idx.reshape(shp[:-1])

    def extra_repr(self):
        return f"dim={self.dim}, scale={self.scale} (continuous: no codebook)"


class ContinuousFSQ(nn.Module):
    """An FSQ without the rounding: out = bound(z scale) / (L // 2) / scale, the value FSQ.quantize rounds."""

    def __init__(self, fsq):
        super().__init__()
        self.fsq = fsq
        self.codebook_size = fsq.codebook_size
        self.scale = fsq.scale

    def forward(self, z):
        q = self.fsq
        out = q.bound(z * q.scale) / (q._levels // 2) / q.scale
        with torch.no_grad():
            _, idx = q(z)
        return out, idx
