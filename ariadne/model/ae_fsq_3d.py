"""
3D FSQ autoencoder (ariadne port of `Phaedra/model/ae_fsq.py`).

The encoder/decoder are 3D CNNs. Spatial dims that are not divisible by the
total downsampling factor are pre-padded with reflection so the bottleneck has
clean integer sizes; the same padding is removed on the decoder side. This is
what makes a 3x3x3 downsample work on a 64**3 input (pad to 66**3 → bottleneck
22**3 → decoder 66**3 → crop to 64**3).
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


class FSQ_AE_3D(nn.Module):
    """
    Encoder → quant_conv → FSQ → post_quant_conv → Decoder.

    The only quantization loss returned is `loss_codebook + 0.25 * loss_commitment`,
    matching the 2D Phaedra reference even though FSQ is gradient-pass-through
    (these losses are effectively very small but kept for parity).
    """

    def __init__(self, config):
        super().__init__()
        vae_cfg = config.vae_hyperparameters
        fsq_cfg = config.fsq_hyperparameters
        conv_cfg = config.conv_hyperparameters

        self.input_d = int(vae_cfg.input_d)
        self.input_h = int(vae_cfg.input_h)
        self.input_w = int(vae_cfg.input_w)

        ch_mult = list(vae_cfg.encoder_channel_mult)
        down_factors = list(vae_cfg.down_factors)
        assert len(down_factors) == len(ch_mult) - 1, (
            "down_factors must have length len(encoder_channel_mult) - 1; got "
            f"down_factors={down_factors}, encoder_channel_mult={ch_mult}"
        )
        self.total_factor = 1
        for df in down_factors:
            self.total_factor *= int(df)

        # Pre-compute symmetric pad to make each spatial dim divisible by the total factor
        self.pad_d = _required_pad(self.input_d, self.total_factor)
        self.pad_h = _required_pad(self.input_h, self.total_factor)
        self.pad_w = _required_pad(self.input_w, self.total_factor)
        padded_d = self.input_d + sum(self.pad_d)
        padded_h = self.input_h + sum(self.pad_h)
        padded_w = self.input_w + sum(self.pad_w)
        assert padded_d == padded_h == padded_w, (
            "Encoder3D currently assumes isotropic padded resolution; got "
            f"({padded_d}, {padded_h}, {padded_w})"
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
            z_channels=fsq_cfg.codebook_embed_dim,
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
            z_channels=fsq_cfg.codebook_embed_dim,
        )

        levels = list(fsq_cfg.levels)
        self.quantizer = FSQ(levels=levels, dim=fsq_cfg.codebook_embed_dim, scale=fsq_cfg.fsq_scale)

        kq = conv_cfg.quant_conv_ks
        self.quant_conv = nn.Conv3d(
            fsq_cfg.codebook_embed_dim,
            fsq_cfg.codebook_embed_dim,
            kernel_size=kq,
            stride=1,
            padding=kq // 2,
        )
        self.post_quant_conv = nn.Conv3d(
            fsq_cfg.codebook_embed_dim,
            fsq_cfg.codebook_embed_dim,
            kernel_size=kq,
            stride=1,
            padding=kq // 2,
        )

    # ────────────────────────────────────────────────────────────────────
    # Padding helpers
    # ────────────────────────────────────────────────────────────────────
    def _pad_input(self, x: torch.Tensor) -> torch.Tensor:
        """Reflect-pad so each spatial dim is divisible by `total_factor`."""
        if (sum(self.pad_d) + sum(self.pad_h) + sum(self.pad_w)) == 0:
            return x
        # F.pad order for 5D tensor is (W_low, W_high, H_low, H_high, D_low, D_high)
        pad = (
            self.pad_w[0], self.pad_w[1],
            self.pad_h[0], self.pad_h[1],
            self.pad_d[0], self.pad_d[1],
        )
        return F.pad(x, pad, mode="reflect")

    def _crop_output(self, x: torch.Tensor) -> torch.Tensor:
        """Inverse of `_pad_input`."""
        d_lo, d_hi = self.pad_d
        h_lo, h_hi = self.pad_h
        w_lo, w_hi = self.pad_w
        D = x.shape[-3] - d_lo - d_hi
        H = x.shape[-2] - h_lo - h_hi
        W = x.shape[-1] - w_lo - w_hi
        return x[..., d_lo:d_lo + D, h_lo:h_lo + H, w_lo:w_lo + W]

    # ────────────────────────────────────────────────────────────────────
    # Forward
    # ────────────────────────────────────────────────────────────────────
    def encode(self, x: torch.Tensor):
        x = self._pad_input(x)
        h = self.encoder(x)
        h = self.quant_conv(h)
        quant, tokens = self.quantizer(h)

        # parity-only quantization-style losses (FSQ is STE, so they're tiny)
        loss_codebook = F.mse_loss(quant, h.detach())
        loss_commitment = F.mse_loss(h, quant.detach())
        emb_loss = loss_codebook + 0.25 * loss_commitment
        return quant, emb_loss, tokens, 0.0

    def decode(self, quant: torch.Tensor) -> torch.Tensor:
        quant = self.post_quant_conv(quant)
        dec = self.decoder(quant)
        dec = self._crop_output(dec)
        return dec

    def forward(self, x: torch.Tensor, mode: str = "default"):
        if mode == "encode":
            return self.encode(x)
        if mode == "decode":
            return self.decode(x)
        quant, emb_loss, tokens, usage = self.encode(x)
        dec = self.decode(quant)
        return dec, emb_loss, quant, tokens, usage
