"""ariadne training loop (adapted from `Phaedra/train/train_loop.py`).

Notable differences from the 2D loop:
* Uses orthogonal-slice volume plotting instead of `save_contourf_comparison`.
* Strips legacy ImageNet hacks.
* Validation logs L1 + relative L1/L2 (extended to 3D via `gradient_magnitude_3d`).
"""
from __future__ import annotations

import math
import time

import torch
from torch.utils.data import DataLoader
from accelerate import Accelerator

from ariadne.core import BaseTaskModel
from ariadne.utils.logger import create_logger, log_metric
from ariadne.utils.checkpointing import save_checkpoint, load_checkpoint, load_finetune_weights
from ariadne.utils.normalization import denormalize_tensor
from ariadne.utils.plot_validation_3d import save_orthogonal_slices
from ariadne.utils.error_metrics import (
    rel_l1_error_tensor,
    rel_l2_error_tensor,
    top_percent_abs_rel_l1_error,
    tail_conditional_rel_l1_error,
    tail_conditional_rel_l2_error,
    gradient_top_percent_abs_rel_l1_error_3d,
)


# ──────────────────────────────────────────────────────────────────────────────
# Validation
# ──────────────────────────────────────────────────────────────────────────────
def validate(task: BaseTaskModel, val_loader: DataLoader, global_step: int, max_batches: int = 10):
    """Run validation over up to `max_batches` and return diagnostics + the last
    batch's GT, reconstruction (both in *physical* units), and field names.
    """
    task.eval()
    l1_accum = 0.0
    usage_accum = 0.0
    metric_sums = {
        "physical_rel_l1_pct": 0.0,
        "physical_rel_l2_pct": 0.0,
        "physical_top1_abs_rel_l1_pct": 0.0,
        "physical_grad_top1_abs_rel_l1_pct": 0.0,
        "physical_tail95_rel_l1_pct": 0.0,
        "physical_tail95_rel_l2_pct": 0.0,
    }
    # Latent-recon systems (e.g. the multi-res coarse branch) reconstruct a
    # latent, not the field — the physical field metrics don't apply and the
    # plotting target is the latent the system caches on `_last_target`.
    latent_recon = getattr(task, "latent_recon", False)

    v_step = 0
    with torch.no_grad():
        for v_step, v_batch in enumerate(val_loader):
            # `recon` is returned in physical units by _shared_eval.
            recon, l1_loss, usage_pct = task(v_batch, mode="val", global_step=global_step)
            l1_accum += l1_loss
            usage_accum += usage_pct

            if not latent_recon:
                target_phys = v_batch["field_variables_out"]  # already physical

                metric_sums["physical_rel_l1_pct"] += rel_l1_error_tensor(recon, target_phys).item()
                metric_sums["physical_rel_l2_pct"] += rel_l2_error_tensor(recon, target_phys).item()
                metric_sums["physical_top1_abs_rel_l1_pct"] += top_percent_abs_rel_l1_error(
                    recon, target_phys, top_percent=1.0
                ).item()
                metric_sums["physical_grad_top1_abs_rel_l1_pct"] += gradient_top_percent_abs_rel_l1_error_3d(
                    recon, target_phys, top_percent=1.0
                ).item()
                metric_sums["physical_tail95_rel_l1_pct"] += tail_conditional_rel_l1_error(
                    recon, target_phys, tail_quantile=0.95
                ).item()
                metric_sums["physical_tail95_rel_l2_pct"] += tail_conditional_rel_l2_error(
                    recon, target_phys, tail_quantile=0.95
                ).item()

            if v_step + 1 >= max_batches:
                break

    n = v_step + 1
    avg_usage = usage_accum / n
    avg_metrics = {k: v / n for k, v in metric_sums.items()}

    if latent_recon:
        # GT for plotting is the cached latent target; no field names.
        gt = getattr(task, "_last_target", recon)
        return l1_accum / n, gt, recon, avg_usage, {}, None

    field_names = v_batch.get("field_name", None)
    return (
        l1_accum / n,
        v_batch["field_variables_out"],   # physical GT (last batch)
        recon,                            # physical recon (last batch)
        avg_usage,
        avg_metrics,
        field_names,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Main fit loop
# ──────────────────────────────────────────────────────────────────────────────
def fit(
    task: BaseTaskModel,
    model_config,
    train_loader: DataLoader,
    val_loader: DataLoader | None,
):
    train_config = model_config.training_hyperparameters
    epochs = train_config.epochs
    log_every = train_config.log_every
    val_every = train_config.val_every
    logging_dir = train_config.logging_dir
    checkpoint_dir = train_config.checkpoint_dir
    enable_wandb = train_config.enable_wandb
    experiment_name = train_config.experiment_name
    checkpoint = train_config.load_from_checkpoint

    accelerator = Accelerator(
        mixed_precision="bf16" if train_config.fp16 else "no",
        gradient_accumulation_steps=train_config.grad_accum_steps,
    )

    optimizers, schedulers = task.configure_optimizers()
    objs = accelerator.prepare(*optimizers, train_loader,
                               *(val_loader,) if val_loader is not None else ())

    task.prepare_model(accelerator)

    n_opt = len(optimizers)
    optimizers = list(objs[0:n_opt])
    train_loader = objs[n_opt]
    if val_loader is not None:
        val_loader = objs[n_opt + 1]

    logger = create_logger(
        accelerator,
        logging_dir=logging_dir,
        enable_wandb=enable_wandb,
        wandb_init_kwargs=dict(
            project="ariadne",
            name=f"Exp-{experiment_name}",
            entity=getattr(train_config, "wandb_entity", None),
        ),
    )

    finetune_from = getattr(train_config, "finetune_from", None)
    finetune_strict = bool(getattr(train_config, "finetune_strict", True))

    global_step = 0
    if checkpoint is not None:
        checkpoint_name = f"{experiment_name}_{checkpoint}"
        load_checkpoint(accelerator, checkpoint_dir, checkpoint_name, task.ema)
        global_step = int(checkpoint)
        logger.info(f"🚀 Resuming from checkpoint {checkpoint}")
    elif finetune_from is not None:
        # Seed weights (+EMA) from a checkpoint of another experiment; the
        # optimizer, scheduler, and step counter all start fresh. strict=False
        # loads a subset (e.g. only the frozen fine tokenizer of a multi-res model).
        load_finetune_weights(accelerator, task.model, task.ema, finetune_from, strict=finetune_strict)
        logger.info(f"🔧 Fine-tuning from {finetune_from} (strict={finetune_strict}) — optimizer and step counter start fresh")
    else:
        logger.info("🚀 Training starts!")

    logger.info(model_config)
    logger.info(f"Model parameters: {sum(p.numel() for p in task.parameters()):,}")

    # ── LR schedule horizon ──────────────────────────────────────────────
    # CosineAnnealingLR is PERIODIC: if T_max undershoots the run the LR
    # climbs back up, so it must match the true number of optimizer steps,
    # not merely be "large". len(train_loader) is per-process (accelerate
    # sharded it), which is also the per-process scheduler step count.
    steps_per_epoch = len(train_loader)
    _accum = max(1, int(train_config.grad_accum_steps))
    total_opt_steps = max(1, math.ceil(steps_per_epoch / _accum) * epochs)
    _t_max_cfg = getattr(train_config, "cosine_t_max", None)
    if _t_max_cfg in (None, "auto", 0):
        for scheduler in schedulers:
            if hasattr(scheduler, "T_max"):
                scheduler.T_max = total_opt_steps
        logger.info(f"cosine_t_max = {total_opt_steps} (auto: {steps_per_epoch} batches/epoch "
                    f"x {epochs} epochs / accum {_accum})")
    else:
        if int(_t_max_cfg) != total_opt_steps:
            logger.info(f"WARNING cosine_t_max={int(_t_max_cfg)} but the run performs "
                        f"{total_opt_steps} optimizer steps - the LR will not anneal as intended.")
        logger.info(f"cosine_t_max = {int(_t_max_cfg)} (from config)")

    for epoch in range(epochs):
        task.train()
        running_loss = 0.0
        start_time = time.time()
        for step, batch in enumerate(train_loader):
            for optimizer_idx, optimizer in enumerate(optimizers):
                with accelerator.accumulate(task):
                    loss = task(batch, mode="train", global_step=global_step, optimizer_idx=optimizer_idx)
                    if isinstance(loss, tuple):
                        loss, losses = loss
                    else:
                        losses = {"loss": loss}

                    if torch.isnan(loss).any() or torch.isinf(loss).any():
                        raise RuntimeError(f"[Rank {accelerator.process_index}] loss is NaN/inf: {loss}")

                    accelerator.backward(loss)
                    # Clip on sync boundaries only, through accelerate (which
                    # unscales first). The previous raw torch call ran on every
                    # micro-batch, clipping partially-accumulated gradients.
                    if accelerator.sync_gradients:
                        accelerator.clip_grad_norm_(task.parameters(), max_norm=5.0)
                    optimizer.step()
                    optimizer.zero_grad()
                    # EMA tracks REAL parameter updates. Updating every
                    # micro-batch made the effective horizon grad_accum_steps
                    # times shorter than the configured decay implies.
                    if accelerator.sync_gradients:
                        task.ema.update()
                    running_loss += loss.item()

            # LR schedule advances once per REAL optimizer update. Sits outside
            # the optimizer_idx loop so a multi-optimizer setup still advances
            # the schedule exactly once; sync_gradients stays valid after the
            # accumulate() context exits.
            if accelerator.sync_gradients:
                for scheduler in schedulers:
                    scheduler.step()

            # ── Validation ──
            if val_loader is not None and global_step % val_every == 0:
                task.eval()
                val_loss, x_val, recon_val, avg_usage, avg_metrics, field_names = validate(
                    task, val_loader, global_step=global_step
                )
                val_loss_t = torch.tensor(val_loss, device=accelerator.device)
                val_loss_red = accelerator.reduce(val_loss_t, reduction="mean")
                usage_t = torch.tensor(avg_usage, device=accelerator.device)
                usage_red = accelerator.reduce(usage_t, reduction="mean")
                reduced_metrics = {}
                for name, value in avg_metrics.items():
                    t = torch.tensor(value, device=accelerator.device)
                    reduced_metrics[name] = accelerator.reduce(t, reduction="mean")

                if accelerator.is_main_process:
                    current_lr = optimizers[0].param_groups[0]["lr"]
                    log_metric(logger, "learning_rate", current_lr, epoch, global_step, log_wandb=enable_wandb)
                    accelerator.print(
                        f"Step {global_step} | LR {current_lr:.2e} | Val L1 {val_loss_red:.5f} | Usage {usage_red:.2f}%"
                    )
                    log_metric(logger, "val_l1", float(val_loss_red), epoch, global_step, log_wandb=enable_wandb)
                    log_metric(logger, "val_usage_pct", float(usage_red), epoch, global_step, log_wandb=enable_wandb)
                    for name, val in reduced_metrics.items():
                        log_metric(logger, name, float(val), epoch, global_step, log_wandb=enable_wandb)

                    # Both `x_val` and `recon_val` are in *physical* units thanks
                    # to the denormalization inside `FSQAE3DSystem._shared_eval`.
                    save_orthogonal_slices(
                        x_val.to(torch.float32),
                        recon_val.to(torch.float32),
                        f"{checkpoint_dir}/{experiment_name}_{global_step}/validation_slices.png",
                        field_names=list(field_names) if field_names is not None else None,
                    )
                task.train()

            # ── Training-side logs + checkpoint ──
            if accelerator.is_main_process and global_step % log_every == 0 and step > 0:
                elapsed = time.time() - start_time
                sps = log_every / max(elapsed, 1e-6)
                accelerator.print(f"steps/sec={sps:.2f}")
                log_metric(logger, "steps_per_second", sps, epoch, global_step, log_wandb=enable_wandb)
                value = running_loss / step if step != 0 else 0.0
                log_metric(logger, "training_loss", value, epoch, global_step, log_wandb=enable_wandb)
                for k, v in losses.items():
                    log_metric(logger, k, float(v), epoch, global_step, log_wandb=enable_wandb)
                save_checkpoint(
                    accelerator,
                    global_step,
                    checkpoint_dir=checkpoint_dir,
                    name=f"{experiment_name}_{global_step}",
                    ema=task.ema,
                )
                start_time = time.time()

            global_step += 1

