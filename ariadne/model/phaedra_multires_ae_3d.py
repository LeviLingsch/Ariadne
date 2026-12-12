"""
Multi-resolution Phaedra autoencoder.

Extends `Phaedra_AE_3D` with a *coarse* branch that produces an additional set
of 8^3 tokens alongside the existing 32^3 tokens (for the 2x model). The coarse
branch is an autoencoder **on the amplitude latent**, not on the field:

    fine encoder ─▶ 32^3 x 9 latent ─▶ split: morphology(8) + amplitude(1)
                                                          │
                                     high-res amplitude (32^3 x 1)
                                                          │  coarse_encoder (↓4x)
                                                          ▼
                                          8^3 x 9  ─▶ split: 8 morph + 1 amp
                                                          │  FSQ (shared vocab)
                                                          ▼
                                   coarse tokens  [coarse_morph(8^3), coarse_amp(8^3)]
                                                          │  coarse_decoder (↑4x)
                                                          ▼
                                   amplitude_hat (32^3 x 1)  ← reconstructs the amplitude

So the 8^3 tokens are a low-resolution re-encoding of the high-resolution
amplitude channel, expressed in the *same* morph+amp FSQ vocabulary as the fine
level. Training minimizes L1 between `amplitude_hat` and the (frozen) amplitude
latent — the coarse tokens learn to summarize the amplitude, enabling a
low-res → high-res token experiment downstream.

The fine tokenizer (encoder, quantizers, decoder) is reused verbatim: this
class subclasses `Phaedra_AE_3D` so a fine checkpoint loads straight into the
base submodules (strict=False leaves the coarse branch freshly initialized).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ariadne.model.phaedra_ae_3d import Phaedra_AE_3D
from ariadne.model.building_blocks.blocks.encoder_decoder_3d import Encoder3D, Decoder3D


class Phaedra_MultiRes_AE_3D(Phaedra_AE_3D):
    def __init__(self, config):
        super().__init__(config)
        coarse_cfg = config.coarse_hyperparameters

        # The coarse branch operates on the fine bottleneck grid (input / total_factor).
        # For the 2x model: 64 -> 32, so the coarse branch downsamples 32 -> 8.
        padded_d = self.input_d + sum(self.pad_d)
        self.fine_bottleneck = padded_d // self.total_factor

        coarse_ch_mult = list(coarse_cfg.coarse_channel_mult)
        coarse_down_factors = list(coarse_cfg.coarse_down_factors)
        assert len(coarse_down_factors) == len(coarse_ch_mult) - 1, (
            "coarse_down_factors must have length len(coarse_channel_mult) - 1"
        )
        self.coarse_total_factor = 1
        for df in coarse_down_factors:
            self.coarse_total_factor *= int(df)
        assert self.fine_bottleneck % self.coarse_total_factor == 0, (
            f"fine bottleneck {self.fine_bottleneck} not divisible by coarse factor "
            f"{self.coarse_total_factor}"
        )
        self.coarse_bottleneck = self.fine_bottleneck // self.coarse_total_factor

        # Coarse encoder: amplitude (1 ch, fine_bottleneck^3) -> coarse_bottleneck^3 x 9
        self.coarse_encoder = Encoder3D(
            ch=coarse_cfg.coarse_latent_channels,
            ch_mult=coarse_ch_mult,
            down_factors=coarse_down_factors,
            num_res_blocks=coarse_cfg.coarse_num_res_blocks,
            attn_resolutions=list(coarse_cfg.coarse_attn_resolutions),
            dropout=coarse_cfg.coarse_dropout,
            in_channels=1,
            resolution=self.fine_bottleneck,
            z_channels=self.codebook_embed_dim,
            double_z=False,
        )
        # Coarse decoder: coarse_bottleneck^3 x 9 -> fine_bottleneck^3 x 1 (amplitude)
        self.coarse_decoder = Decoder3D(
            ch=coarse_cfg.coarse_latent_channels,
            out_ch=1,
            ch_mult=coarse_ch_mult,
            up_factors=coarse_down_factors,
            num_res_blocks=coarse_cfg.coarse_num_res_blocks,
            attn_resolutions=list(coarse_cfg.coarse_attn_resolutions),
            dropout=coarse_cfg.coarse_dropout,
            in_channels=1,
            resolution=self.fine_bottleneck,
            z_channels=self.codebook_embed_dim,
        )

        kq = int(coarse_cfg.coarse_quant_conv_ks)
        self.coarse_quant_conv = nn.Conv3d(
            self.codebook_embed_dim, self.codebook_embed_dim,
            kernel_size=kq, stride=1, padding=kq // 2,
        )
        self.coarse_post_quant_conv = nn.Conv3d(
            self.codebook_embed_dim, self.codebook_embed_dim,
            kernel_size=kq, stride=1, padding=kq // 2,
        )

    # ── Fine path (grad-free when the base is frozen) ───────────────────────
    def _fine_encode(self, x: torch.Tensor):
        """Return (amplitude latent 32^3x1, fine_quant, [morph_tokens, amp_tokens])."""
        x = self._pad_input(x)
        h = self.encoder(x)
        h = self.quant_conv(h)
        morphology = h[:, :-1]
        amplitude = h[:, -1:]
        low_quant, morph_tokens = self.quantizer(morphology)
        high_quant, amp_tokens = self.approximate_continuous(amplitude)
        fine_quant = torch.cat((low_quant, high_quant), dim=1)
        return amplitude, fine_quant, [morph_tokens, amp_tokens]

    # ── Coarse path (trainable) ─────────────────────────────────────────────
    def _coarse_encode(self, amplitude: torch.Tensor):
        """amplitude (B,1,F,F,F) -> (coarse_quant, coarse_emb_loss, [c_morph_tok, c_amp_tok])."""
        h = self.coarse_encoder(amplitude)
        h = self.coarse_quant_conv(h)
        c_morph = h[:, :-1]
        c_amp = h[:, -1:]
        c_low_quant, c_morph_tokens = self.quantizer(c_morph)
        c_high_quant, c_amp_tokens = self.approximate_continuous(c_amp)
        beta = 0.25
        coarse_emb_loss = beta * nn.functional.mse_loss(c_morph, c_low_quant.detach())
        coarse_quant = torch.cat((c_low_quant, c_high_quant), dim=1)
        return coarse_quant, coarse_emb_loss, [c_morph_tokens, c_amp_tokens]

    def _coarse_decode(self, coarse_quant: torch.Tensor) -> torch.Tensor:
        """coarse_quant (B,9,C,C,C) -> amplitude_hat (B,1,F,F,F). No field crop."""
        q = self.coarse_post_quant_conv(coarse_quant)
        return self.coarse_decoder(q)

    # ── Forward ─────────────────────────────────────────────────────────────
    def forward(self, x: torch.Tensor, mode: str = "default"):
        if mode == "decode":
            # Fine field decode (unchanged base behaviour)
            return self.decode(x)

        if mode == "encode":
            # Full multi-res encode for tokenization / evaluation. The base is
            # not trained here, so run it without grad.
            with torch.no_grad():
                amplitude, fine_quant, fine_tokens = self._fine_encode(x)
            coarse_quant, coarse_emb_loss, coarse_tokens = self._coarse_encode(amplitude)
            amplitude_hat = self._coarse_decode(coarse_quant)
            return {
                "amplitude": amplitude,
                "amplitude_hat": amplitude_hat,
                "fine_quant": fine_quant,
                "fine_tokens": fine_tokens,          # [morph 32^3, amp 32^3]
                "coarse_tokens": coarse_tokens,      # [morph 8^3,  amp 8^3]
                "coarse_emb_loss": coarse_emb_loss,
            }

        # default = multi-res training forward: the base (fine) tokenizer is
        # frozen, so its encode runs grad-free and the amplitude latent is the
        # coarse branch's input AND its reconstruction target.
        with torch.no_grad():
            amplitude, _, fine_tokens = self._fine_encode(x)
        amp_target = amplitude.detach()
        coarse_quant, coarse_emb_loss, coarse_tokens = self._coarse_encode(amp_target)
        amplitude_hat = self._coarse_decode(coarse_quant)
        return amplitude_hat, coarse_emb_loss, amp_target, coarse_tokens, fine_tokens
