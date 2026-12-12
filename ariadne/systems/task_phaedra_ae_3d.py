"""
Training system for the 3D Phaedra autoencoder (morphology + amplitude).

Same training recipe as `FSQAE3DSystem` (pure L1 reconstruction, AdEMAMix +
cosine, EMA), with two adjustments tailored to the dual-token output:

  * `produce_tokens` / `predict_from_tokens` round-trip a *pair* of token
    grids `[morph_tokens, amp_tokens]`.
  * Token-usage diagnostics average across both quantizer streams so the
    headline `usage` number is meaningful.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch_ema import ExponentialMovingAverage

from ariadne.core import BaseTaskModel, Batch
from ariadne.core.edemamix import AdEMAMix
from ariadne.model.phaedra_ae_3d import Phaedra_AE_3D
from ariadne.utils.band_losses import BandWeightedSpectralLoss, CDDBandLoss
from ariadne.utils.normalization import denormalize_tensor
from ariadne.utils.token_usage import compute_token_usage



def _resolve_t_max(hp) -> int:
    """cosine_t_max from config; "auto"/None/0 -> placeholder (fit() overrides)."""
    t = getattr(hp, "cosine_t_max", None)
    if t in (None, "auto", 0):
        return int(getattr(hp, "epochs", 1))
    return int(t)

class PhaedraAE3DSystem(BaseTaskModel):
    """High-level wrapper used by the train loop for the Phaedra (split) AE."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.model = Phaedra_AE_3D(cfg.tokenizer_hyperparameters)
        self.l1 = nn.L1Loss()
        self.ema = None

        # Optional multi-scale terms. Plain L1 weights each spatial scale by its
        # share of the field's energy, so on a turbulent field the large scales
        # dominate the gradient and the small scales are traded away. These terms
        # score each band by its OWN relative error, equalising the bands.
        hp = cfg.training_hyperparameters
        self.spectral_weight = float(getattr(hp, "spectral_weight", 0.0) or 0.0)
        self.cdd_weight = float(getattr(hp, "cdd_weight", 0.0) or 0.0)
        self.spectral_loss = self.cdd_loss = None
        if self.spectral_weight > 0:
            self.spectral_loss = BandWeightedSpectralLoss(
                weights=list(getattr(hp, "spectral_band_weights", []) or []) or None)
        if self.cdd_weight > 0:
            self.cdd_loss = CDDBandLoss(
                scales=tuple(getattr(hp, "cdd_scales", (2, 4, 8))),
                e_rel=float(getattr(hp, "cdd_e_rel", 0.5)),
                weights=list(getattr(hp, "cdd_band_weights", []) or []) or None)

    # ── Optimizer ────────────────────────────────────────────────────────
    def configure_optimizers(self):
        hp = self.cfg.training_hyperparameters
        opt = AdEMAMix(
            self.model.parameters(),
            lr=hp.lr,
            betas=(hp.beta1, hp.beta2, hp.beta3),
            alpha=hp.alpha,
            beta3_warmup=hp.beta3_warmup,
            alpha_warmup=hp.alpha_warmup,
            weight_decay=hp.weight_decay,
        )
        scheduler = CosineAnnealingLR(
            opt,
            # "auto"/null -> placeholder; fit() overwrites T_max with the
            # true optimizer-step count once the dataloader length is known.
            T_max=max(1, _resolve_t_max(hp)),
            eta_min=float(getattr(hp, "cosine_eta_min", 0.0)),
        )
        return [opt], [scheduler]

    def prepare_model(self, accelerator):
        self.model = accelerator.prepare(self.model)
        self.ema = ExponentialMovingAverage(
            self.model.parameters(),
            decay=self.cfg.training_hyperparameters.ema,
        )
        return self

    # ── Token I/O ───────────────────────────────────────────────────────
    def produce_tokens(self, batch: Batch):
        """Returns [morph_tokens, amp_tokens] for the input batch."""
        x = batch["field_variables_in"]
        _, _, tokens, _ = self.model(x, mode="encode")
        return tokens

    def predict_from_tokens(self, tokens):
        """
        Reconstruct an input given the (morphology, amplitude) token pair.
        Both halves are looked up in their FSQ codebooks, concatenated along
        the channel axis, and decoded.
        """
        morph_tokens, amp_tokens = tokens

        # Both quantizers return continuous codes in channel-first layout
        # via `get_codebook_entry` (see fsq_quant.indices_to_codes).
        morph = self.model.quantizer.get_codebook_entry(morph_tokens)
        amp = self.model.approximate_continuous.get_codebook_entry(amp_tokens)

        full = torch.cat((morph, amp), dim=1)
        return self.model(full, mode="decode")

    # ── Training ────────────────────────────────────────────────────────
    def forward_train(self, batch: Batch, optimizer_idx: int = 0):
        x = batch["field_variables_in"]
        recon, emb_loss, *_ = self.model(x)
        loss_recon = self.l1(recon, x)
        if self.spectral_loss is not None:
            loss_recon = loss_recon + self.spectral_weight * self.spectral_loss(recon, x)
        if self.cdd_loss is not None:
            loss_recon = loss_recon + self.cdd_weight * self.cdd_loss(recon, x)
        # `emb_loss` is the (tiny) morphology commitment term; including it
        # matches the 2D Phaedra recipe.
        loss = loss_recon + emb_loss
        if self.spectral_loss is not None:
            self._last_spectral = (v := self.spectral_loss(recon, x)).detach()
            loss = loss + self.spectral_weight * v
        if self.cdd_loss is not None:
            self._last_cdd = (v := self.cdd_loss(recon, x)).detach()
            loss = loss + self.cdd_weight * v
        return loss

    # ── Validation ──────────────────────────────────────────────────────
    def forward_val(self, batch: Batch):
        with self.ema.average_parameters():
            return self._shared_eval(batch)

    def _shared_eval(self, batch: Batch):
        x = batch["field_variables_in"]
        recon, _, _, tokens, _ = self.model(x)

        # Average usage across morphology + amplitude streams
        morph_usage, _, _ = compute_token_usage(tokens[0])
        amp_usage, _, _ = compute_token_usage(tokens[1])
        usage_pct = 0.5 * (morph_usage + amp_usage)

        mean = batch["field_variables_in_mean"]
        std = batch["field_variables_in_std"]
        recon = denormalize_tensor(recon, mean, std)

        true_values = batch["field_variables_out"]
        l1_loss = self.l1(recon, true_values)
        return recon, l1_loss.item(), usage_pct

    # ── Hooks (unused but required by ABC) ──────────────────────────────
    def compute_loss(self, preds, batch, global_step, optimizer_idx):
        x = batch["field_variables_in"]
        recon = preds[0] if isinstance(preds, tuple) else preds
        return self.l1(recon, x)

    def compute_metrics(self, preds, batch):
        recon = preds[0] if isinstance(preds, tuple) else preds
        true = batch["field_variables_out"]
        return {"l1_loss": self.l1(recon, true).item()}
