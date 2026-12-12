"""
Training system for the ariadne FSQ autoencoder.

Mirrors `Phaedra/systems/task_ae_fsq.py` with two intentional changes:

1. The model is `FSQ_AE_3D` (3D CNNs).
2. The training loss is **pure L1** on the reconstructions, as requested.
   (The 2D reference adds an MSE term; the user's brief is "L1 reconstruction
   error" so we drop it here.)
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch_ema import ExponentialMovingAverage

from ariadne.core import BaseTaskModel, Batch
from ariadne.core.edemamix import AdEMAMix
from ariadne.model.ae_fsq_3d import FSQ_AE_3D
from ariadne.utils.normalization import denormalize_tensor
from ariadne.utils.token_usage import compute_token_usage



def _resolve_t_max(hp) -> int:
    """cosine_t_max from config; "auto"/None/0 -> placeholder (fit() overrides)."""
    t = getattr(hp, "cosine_t_max", None)
    if t in (None, "auto", 0):
        return int(getattr(hp, "epochs", 1))
    return int(t)

class FSQAE3DSystem(BaseTaskModel):
    """High-level wrapper used by the train loop."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.model = FSQ_AE_3D(cfg.tokenizer_hyperparameters)
        self.l1 = nn.L1Loss()
        self.ema = None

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
        x = batch["field_variables_in"]
        _, _, tokens, _ = self.model(x, mode="encode")
        return tokens

    def predict_from_tokens(self, tokens):
        embeddings = self.model.quantizer.get_codebook_entry(tokens)
        return self.model(embeddings, mode="decode")

    # ── Training ────────────────────────────────────────────────────────
    def forward_train(self, batch: Batch, optimizer_idx: int = 0):
        x = batch["field_variables_in"]
        recon, _, *_ = self.model(x)
        loss_recon = self.l1(recon, x)
        return loss_recon

    # ── Validation ──────────────────────────────────────────────────────
    def forward_val(self, batch: Batch):
        with self.ema.average_parameters():
            return self._shared_eval(batch)

    def _shared_eval(self, batch: Batch):
        x = batch["field_variables_in"]
        recon, _, _, tokens, _ = self.model(x)

        usage_pct, _, _ = compute_token_usage(tokens)

        # Denormalize the reconstruction into physical units so that the loss
        # below — and any downstream plotting — operates on the same scale as
        # `field_variables_out`.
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
