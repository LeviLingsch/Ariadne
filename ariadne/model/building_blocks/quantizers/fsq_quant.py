# Source: https://github.com/duchenzhuang/FSQ-pytorch/blob/main/quantizers/fsq.py
"""
Finite Scalar Quantization: VQ-VAE Made Simple — https://arxiv.org/abs/2309.15505
Code adapted from the Jax version in Appendix A.1.

This quantizer is dimension-agnostic: it operates on the channel axis of any
N-d feature map. The standardization step uses `b d ... -> b ... d`, so a 5D
tensor (B, D, T, H, W) is handled just like a 4D one (B, D, H, W).
"""

from typing import List, Optional

import torch
import torch.nn as nn
from torch.nn import Module
from torch import Tensor, int32

from einops import rearrange, pack, unpack


def exists(v):
    return v is not None


def default(*args):
    for arg in args:
        if exists(arg):
            return arg
    return None


def pack_one(t, pattern):
    return pack([t], pattern)


def unpack_one(t, ps, pattern):
    return unpack(t, ps, pattern)[0]


def round_ste(z: Tensor) -> Tensor:
    """Round with straight-through gradients."""
    zhat = z.round()
    return z + (zhat - z).detach()


class FSQ(Module):
    def __init__(
        self,
        levels: List[int],
        dim: Optional[int] = None,
        num_codebooks: int = 1,
        keep_num_codebooks_dim: Optional[bool] = None,
        scale: Optional[float] = None,
    ):
        super().__init__()
        _levels = torch.tensor(levels, dtype=int32)
        self.register_buffer("_levels", _levels, persistent=False)

        _basis = torch.cumprod(torch.tensor([1] + levels[:-1]), dim=0, dtype=int32)
        self.register_buffer("_basis", _basis, persistent=False)

        self.scale = scale

        codebook_dim = len(levels)
        self.codebook_dim = codebook_dim

        effective_codebook_dim = codebook_dim * num_codebooks
        self.num_codebooks = num_codebooks
        self.effective_codebook_dim = effective_codebook_dim

        keep_num_codebooks_dim = default(keep_num_codebooks_dim, num_codebooks > 1)
        assert not (num_codebooks > 1 and not keep_num_codebooks_dim)
        self.keep_num_codebooks_dim = keep_num_codebooks_dim

        self.embedding_dim = default(dim, len(_levels) * num_codebooks)

        has_projections = self.embedding_dim != effective_codebook_dim
        self.project_in = nn.Linear(self.embedding_dim, effective_codebook_dim) if has_projections else nn.Identity()
        self.project_out = nn.Linear(effective_codebook_dim, self.embedding_dim) if has_projections else nn.Identity()
        self.has_projections = has_projections

        self.codebook_size = self._levels.prod().item()

        implicit_codebook = self.indices_to_codes(torch.arange(self.codebook_size), project_out=False)
        self.register_buffer("implicit_codebook", implicit_codebook, persistent=False)

    def bound(self, z: Tensor, eps: float = 1e-3) -> Tensor:
        half_l = (self._levels - 1) * (1 - eps) / 2
        offset = torch.where(self._levels % 2 == 0, 0.5, 0.0)
        shift = (offset / half_l).tan()
        return (z + shift).tanh() * half_l - offset

    def quantize(self, z: Tensor) -> Tensor:
        quantized = round_ste(self.bound(z))
        half_width = self._levels // 2
        return quantized / half_width

    def _scale_and_shift(self, zhat_normalized: Tensor) -> Tensor:
        half_width = self._levels // 2
        return (zhat_normalized * half_width) + half_width

    def _scale_and_shift_inverse(self, zhat: Tensor) -> Tensor:
        half_width = self._levels // 2
        return (zhat - half_width) / half_width

    def codes_to_indices(self, zhat: Tensor) -> Tensor:
        assert zhat.shape[-1] == self.codebook_dim
        zhat = self._scale_and_shift(zhat)
        return (zhat * self._basis).sum(dim=-1).to(int32)

    def indices_to_codes(self, indices: Tensor, project_out: bool = True) -> Tensor:
        # is_volume = indices have spatial dimensions
        is_grid = indices.ndim >= (3 + int(self.keep_num_codebooks_dim))

        indices = rearrange(indices, "... -> ... 1")
        codes_non_centered = (indices // self._basis) % self._levels
        codes = self._scale_and_shift_inverse(codes_non_centered)

        if self.keep_num_codebooks_dim:
            codes = rearrange(codes, "... c d -> ... (c d)")

        if project_out:
            codes = self.project_out(codes)

        if is_grid:
            codes = rearrange(codes, "b ... d -> b d ...")

        codes /= self.scale

        return codes

    def __call__(self, z: Tensor):
        # is_grid = at least 4D (B, D, *spatial)
        is_grid = z.ndim >= 4

        if is_grid:
            z = rearrange(z, "b d ... -> b ... d")
            z, ps = pack_one(z, "b * d")

        assert z.shape[-1] == self.embedding_dim, (
            f"expected dimension {self.embedding_dim} but found {z.shape[-1]}"
        )

        z = z * self.scale
        z = self.project_in(z)
        z = rearrange(z, "b n (c d) -> b n c d", c=self.num_codebooks)

        codes = self.quantize(z)
        indices = self.codes_to_indices(codes)

        codes = rearrange(codes, "b n c d -> b n (c d)")
        out = self.project_out(codes)

        if is_grid:
            out = unpack_one(out, ps, "b * d")
            out = rearrange(out, "b ... d -> b d ...")
            indices = unpack_one(indices, ps, "b * c")

        if not self.keep_num_codebooks_dim:
            indices = rearrange(indices, "... 1 -> ...")

        out = out / self.scale
        return out, indices

    # ──────────────────────────────────────────────────────────────────
    # Entropy regularization (LFQ / MagViT-v2 style, adapted to FSQ)
    # ──────────────────────────────────────────────────────────────────
    def _bounded(self, z: Tensor) -> Tensor:
        """Replicate __call__'s pre-quantization pipeline: pack -> scale ->
        project_in -> bound. Returns (B, N, codebook_dim) still differentiable."""
        if z.ndim >= 4:                                  # (B, D, *spatial)
            z = rearrange(z, "b d ... -> b ... d")
            z, _ = pack_one(z, "b * d")
        z = z * self.scale
        z = self.project_in(z)
        z = rearrange(z, "b n (c d) -> b n c d", c=self.num_codebooks)
        return self.bound(z)                             # (B, N, C, d)

    def entropy_loss(self, z: Tensor, temperature: float = 1.0, eps: float = 1e-8):
        """LFQ-style entropy penalty: minimize per-site assignment entropy
        (confident codes) while maximizing the batch-marginal entropy (uniform
        codebook usage).

            loss = mean_i H(p_i)  -  H(mean_i p_i)

        FSQ factorizes — each of the `codebook_dim` dimensions is rounded
        independently to its own L_j levels — so the joint soft assignment is a
        product of per-dimension distributions and the joint entropy is the SUM
        of per-dimension entropies. That makes this O(sum L_j) instead of
        O(prod L_j): 5+5+5+5+5 = 25 terms rather than 3125.

        Caveat: under factorization the batch-marginal term is an UPPER bound on
        the true joint marginal entropy (H(joint) <= sum H(marginals)), so we
        maximize a bound. It still directly pushes every dimension toward
        uniform level usage, which is exactly the failure mode here (low-level
        dims collapsing).

        `z` is the SAME tensor `__call__` receives (pre-scale); scaling and
        bounding are applied internally so the levels line up with quantize().
        """
        zb = self._bounded(z)                            # (B, N, C, d)
        sample_H = zb.new_zeros(())
        codebook_H = zb.new_zeros(())

        for d in range(self.codebook_dim):
            L = int(self._levels[d])
            # round_ste(bound(z)) lands on integers k in [-(L//2), L-1-(L//2)]:
            # odd L -> symmetric about 0; even L -> bound() shifts by -0.5 first.
            levels = torch.arange(L, device=zb.device, dtype=zb.dtype) - (L // 2)
            dist2 = (zb[..., d].unsqueeze(-1) - levels) ** 2      # (B, N, C, L)
            p = torch.softmax(-dist2 / temperature, dim=-1)

            # per-site entropy -> want LOW (confident assignment)
            sample_H = sample_H + (-(p * (p + eps).log()).sum(-1)).mean()
            # batch-marginal entropy -> want HIGH (uniform usage)
            p_bar = p.reshape(-1, L).mean(0)
            codebook_H = codebook_H + (-(p_bar * (p_bar + eps).log()).sum())

        return sample_H - codebook_H, sample_H.detach(), codebook_H.detach()

    @torch.no_grad()
    def codebook_stats(self, indices: Tensor):
        """True codebook diagnostics. `utilization` is unique/codebook_size —
        NOT unique/n_positions, which saturates trivially and is what
        compute_token_usage reports. `efficiency` (entropy / log2(codebook))
        is the meaningful one: coverage can sit near 100% while most of the
        probability mass lives on a handful of codes.
        """
        flat = indices.detach().reshape(-1).long()
        counts = torch.bincount(flat, minlength=self.codebook_size).float()
        probs = counts / counts.sum().clamp(min=1)
        nz = probs[probs > 0]
        H = -(nz * nz.log2()).sum()
        Hmax = torch.log2(torch.tensor(float(self.codebook_size), device=H.device))
        return {
            "utilization_pct": (counts > 0).float().sum().item() / self.codebook_size * 100.0,
            "entropy_bits": H.item(),
            "perplexity": (2.0 ** H).item(),
            "efficiency_pct": (H / Hmax).item() * 100.0,
        }

    def get_codebook_entry(self, indices: Tensor):
        return self.indices_to_codes(indices)
