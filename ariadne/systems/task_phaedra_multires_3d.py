"""
Training system for the multi-resolution Phaedra tokenizer.

Freezes the fine (32^3) tokenizer and trains ONLY the coarse (8^3) branch,
which autoencodes the amplitude latent. The reconstruction target is the
amplitude latent itself, so validation lives in *latent* space (not field
space) — the `latent_recon = True` flag tells the training loop to skip the
field-centric physical metrics and plot amplitude slices instead.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch_ema import ExponentialMovingAverage

from ariadne.core import BaseTaskModel, Batch
from ariadne.core.edemamix import AdEMAMix
from ariadne.model.phaedra_multires_ae_3d import Phaedra_MultiRes_AE_3D
from ariadne.utils.token_usage import compute_token_usage



def _resolve_t_max(hp) -> int:
    """cosine_t_max from config; "auto"/None/0 -> placeholder (fit() overrides)."""
    t = getattr(hp, "cosine_t_max", None)
    if t in (None, "auto", 0):
        return int(getattr(hp, "epochs", 1))
    return int(t)

class PhaedraMultiRes3DSystem(BaseTaskModel):
    """Trains the coarse branch of a multi-resolution Phaedra tokenizer."""

    # Tells the training loop that `recon`/target live in amplitude-latent
    # space, so it should not compute field-space physical metrics.
    latent_recon = True

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.model = Phaedra_MultiRes_AE_3D(cfg.tokenizer_hyperparameters)
        self.l1 = nn.L1Loss()
        self.ema = None

        # Freeze everything except the coarse branch.
        self._freeze_base()

    def _freeze_base(self):
        n_train, n_frozen = 0, 0
        for name, p in self.model.named_parameters():
            trainable = name.startswith("coarse_")
            p.requires_grad_(trainable)
            if trainable:
                n_train += p.numel()
            else:
                n_frozen += p.numel()
        self._n_trainable = n_train
        self._n_frozen = n_frozen

    # ── Optimizer (coarse params only) ──────────────────────────────────
    def configure_optimizers(self):
        hp = self.cfg.training_hyperparameters
        params = [p for p in self.model.parameters() if p.requires_grad]
        opt = AdEMAMix(
            params,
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
        # EMA over the trainable (coarse) parameters only.
        ema_params = [p for p in self.model.parameters() if p.requires_grad]
        self.ema = ExponentialMovingAverage(
            ema_params, decay=self.cfg.training_hyperparameters.ema
        )
        return self

    # ── Token I/O ───────────────────────────────────────────────────────
    def produce_tokens(self, batch: Batch):
        """Return {'fine': [...], 'coarse': [...]} token grids."""
        x = batch["field_variables_in"]
        out = self.model(x, mode="encode")
        return {"fine": out["fine_tokens"], "coarse": out["coarse_tokens"]}

    def predict_from_tokens(self, tokens):
        raise NotImplementedError(
            "Multi-res coarse tokens decode to the amplitude latent, not the field; "
            "use the model's coarse decoder directly."
        )

    # ── Training ────────────────────────────────────────────────────────
    def forward_train(self, batch: Batch, optimizer_idx: int = 0):
        x = batch["field_variables_in"]
        amp_hat, coarse_emb_loss, amp_target, *_ = self.model(x)
        return self.l1(amp_hat, amp_target) + coarse_emb_loss

    # ── Validation (amplitude-latent space) ─────────────────────────────
    def forward_val(self, batch: Batch):
        with self.ema.average_parameters():
            return self._shared_eval(batch)

    def _shared_eval(self, batch: Batch):
        x = batch["field_variables_in"]
        amp_hat, _, amp_target, coarse_tokens, _ = self.model(x)

        usage_pct, _, _ = compute_token_usage(coarse_tokens)
        l1_amp = self.l1(amp_hat, amp_target)

        # Cache for latent-space plotting in the training loop.
        self._last_target = amp_target
        return amp_hat, l1_amp.item(), usage_pct

    # ── Hooks (unused but required by ABC) ──────────────────────────────
    def compute_loss(self, preds, batch, global_step, optimizer_idx):
        amp_hat, _, amp_target, *_ = preds if isinstance(preds, tuple) else (preds,)
        return self.l1(amp_hat, amp_target)

    def compute_metrics(self, preds, batch):
        return {}
