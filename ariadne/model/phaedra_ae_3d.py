"""
3D Phaedra autoencoder: morphology (high-dim FSQ) + amplitude (1-D scalar FSQ).

Mirrors `Phaedra/model/phaedra_ae_fsq.py` from the 2D codebase. The encoder
emits `codebook_embed_dim` channels (e.g. 9). They are split as

    morphology = encodings[:, :-1]   # `codebook_embed_dim - 1` channels (e.g. 8)
    amplitude  = encodings[:, -1:]   # 1 channel

* Morphology is quantized with the multi-level FSQ
  (default levels `[5,4,4,3,3,3,2,2]` → codebook size 8640) — captures local
  *direction* / shape of the latent.
* Amplitude is quantized with a 1-D FSQ using a single high-resolution
  axis (default 1024 levels) — captures local *magnitude*, intentionally close
  to continuous.

Effective per-voxel vocabulary = morphology_codebook × amplitude_levels
  (e.g. 8640 × 1024 ≈ 8.85 M codes per voxel) without paying the parameter cost
  of a 8.85 M-entry codebook.

The padding / 3D-encoder plumbing is identical to `FSQ_AE_3D` so the 2x / 3x /
4x downsampling configs translate directly.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from ariadne.model.building_blocks.quantizers.fsq_quant import FSQ
from ariadne.model.building_blocks.blocks.encoder_decoder_3d import Encoder3D, Decoder3D


def _required_pad(orig: int, total_factor: int) -> tuple[int, int]:
    """Symmetric pad (low, high) needed to make `orig` a multiple of `total_factor`."""
    target = int(math.ceil(orig / total_factor)) * total_factor
    diff = target - orig
    low = diff // 2
    high = diff - low
    return low, high


class Phaedra_AE_3D(nn.Module):
    """
    Encoder → quant_conv → split → (FSQ morphology, FSQ amplitude) →
    concat → post_quant_conv → Decoder.
    """

    def __init__(self, config):
        super().__init__()
        vae_cfg = config.vae_hyperparameters
        fsq_cfg = config.fsq_hyperparameters
        ct_cfg = config.ct_hyperparameters
        conv_cfg = config.conv_hyperparameters

        self.input_d = int(vae_cfg.input_d)
        self.input_h = int(vae_cfg.input_h)
        self.input_w = int(vae_cfg.input_w)

        ch_mult = list(vae_cfg.encoder_channel_mult)
        down_factors = list(vae_cfg.down_factors)
        assert len(down_factors) == len(ch_mult) - 1
        self.total_factor = 1
        for df in down_factors:
            self.total_factor *= int(df)

        # Padding so each spatial dim is divisible by total_factor
        self.pad_d = _required_pad(self.input_d, self.total_factor)
        self.pad_h = _required_pad(self.input_h, self.total_factor)
        self.pad_w = _required_pad(self.input_w, self.total_factor)
        padded_d = self.input_d + sum(self.pad_d)
        padded_h = self.input_h + sum(self.pad_h)
        padded_w = self.input_w + sum(self.pad_w)
        assert padded_d == padded_h == padded_w

        # Latent layout: codebook_embed_dim total channels at the bottleneck.
        # First (codebook_embed_dim - 1) → morphology, last 1 → amplitude.
        self.codebook_embed_dim = int(fsq_cfg.codebook_embed_dim)
        self.morphology_dim = self.codebook_embed_dim - 1
        assert self.morphology_dim == len(list(fsq_cfg.fsq_L)), (
            "fsq_L must have length (codebook_embed_dim - 1); morphology dim mismatch "
            f"({self.morphology_dim} vs {len(list(fsq_cfg.fsq_L))})"
        )

        self.encoder = Encoder3D(
            ch=vae_cfg.latent_channels,
            ch_mult=ch_mult,
            down_factors=down_factors,
            num_res_blocks=vae_cfg.num_res_blocks,
            attn_resolutions=list(vae_cfg.attn_resolutions),
            dropout=vae_cfg.dropout,
            in_channels=vae_cfg.input_channels,
            resolution=padded_d,
            z_channels=self.codebook_embed_dim,
            double_z=vae_cfg.double_z,
        )
        self.decoder = Decoder3D(
            ch=vae_cfg.latent_channels,
            out_ch=vae_cfg.input_channels,
            ch_mult=ch_mult,
            up_factors=down_factors,
            num_res_blocks=vae_cfg.num_res_blocks,
            attn_resolutions=list(vae_cfg.attn_resolutions),
            dropout=vae_cfg.dropout,
            in_channels=vae_cfg.input_channels,
            resolution=padded_d,
            z_channels=self.codebook_embed_dim,
            # MagViT-v2 decoder options (both default off -> unchanged behaviour)
            upsample_mode=getattr(vae_cfg, "upsample_mode", "nearest"),
            adaptive_norm=getattr(vae_cfg, "adaptive_norm", False),
        )

        # Morphology quantizer: high-dim FSQ
        self.quantizer = FSQ(
            levels=list(fsq_cfg.fsq_L),
            dim=self.morphology_dim,
            scale=fsq_cfg.fsq_scale,
        )
        # Amplitude quantizer: 1-D FSQ with many levels (≈ continuous)
        self.approximate_continuous = FSQ(
            levels=[int(ct_cfg.continuous_L)],
            dim=1,
            scale=ct_cfg.continuous_scale,
        )

        # Entropy regularizer (LFQ / MagViT-v2). weight 0.0 -> disabled, so
        # every existing config keeps its exact previous loss.
        self.entropy_weight = float(getattr(fsq_cfg, "entropy_weight", 0.0))
        self.entropy_temperature = float(getattr(fsq_cfg, "entropy_temperature", 1.0))

        kq = conv_cfg.quant_conv_ks
        self.quant_conv = nn.Conv3d(
            self.codebook_embed_dim, self.codebook_embed_dim,
            kernel_size=kq, stride=1, padding=kq // 2,
        )
        self.post_quant_conv = nn.Conv3d(
            self.codebook_embed_dim, self.codebook_embed_dim,
            kernel_size=kq, stride=1, padding=kq // 2,
        )

    # ── Padding helpers (identical to FSQ_AE_3D) ───────────────────────────
    def _pad_input(self, x: torch.Tensor) -> torch.Tensor:
        if (sum(self.pad_d) + sum(self.pad_h) + sum(self.pad_w)) == 0:
            return x
        pad = (
            self.pad_w[0], self.pad_w[1],
            self.pad_h[0], self.pad_h[1],
            self.pad_d[0], self.pad_d[1],
        )
        return F.pad(x, pad, mode="reflect")

    def _crop_output(self, x: torch.Tensor) -> torch.Tensor:
        d_lo, d_hi = self.pad_d
        h_lo, h_hi = self.pad_h
        w_lo, w_hi = self.pad_w
        D = x.shape[-3] - d_lo - d_hi
        H = x.shape[-2] - h_lo - h_hi
        W = x.shape[-1] - w_lo - w_hi
        return x[..., d_lo:d_lo + D, h_lo:h_lo + H, w_lo:w_lo + W]

    # ── Forward ────────────────────────────────────────────────────────────
    def encode(self, x: torch.Tensor):
        x = self._pad_input(x)
        h = self.encoder(x)
        h = self.quant_conv(h)

        morphology = h[:, :-1]   # (B, morphology_dim, D', H', W')
        amplitude = h[:, -1:]    # (B, 1, D', H', W')

        low_quant, morph_tokens = self.quantizer(morphology)
        high_quant, amp_tokens = self.approximate_continuous(amplitude)

        # Commitment loss on morphology only (parity with 2D Phaedra)
        beta = 0.25
        low_emb_loss = beta * F.mse_loss(morphology, low_quant.detach())
        emb_loss = low_emb_loss  # high path is STE-only, no extra loss

        # Entropy penalty on BOTH streams. Applied to the pre-quantization
        # tensors so gradients reach the encoder; the quantizer rescales and
        # bounds internally so the soft levels match quantize() exactly.
        if self.entropy_weight > 0.0:
            e_morph, self._H_morph_s, self._H_morph_c = self.quantizer.entropy_loss(
                morphology, self.entropy_temperature)
            e_amp, self._H_amp_s, self._H_amp_c = self.approximate_continuous.entropy_loss(
                amplitude, self.entropy_temperature)
            emb_loss = emb_loss + self.entropy_weight * (e_morph + e_amp)

        quant = torch.cat((low_quant, high_quant), dim=1)
        tokens = [morph_tokens, amp_tokens]
        return quant, emb_loss, tokens, 0.0

    def decode(self, quant: torch.Tensor) -> torch.Tensor:
        quant = self.post_quant_conv(quant)
        dec = self.decoder(quant)
        return self._crop_output(dec)

    def forward(self, x: torch.Tensor, mode: str = "default"):
        if mode == "encode":
            return self.encode(x)
        if mode == "decode":
            return self.decode(x)
        quant, emb_loss, tokens, usage = self.encode(x)
        dec = self.decode(quant)
        return dec, emb_loss, quant, tokens, usage
