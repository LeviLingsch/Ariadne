"""
Regenerate the validation slice PNG for a saved checkpoint using the *fixed*
plotting pipeline (GT and reconstruction both in physical units, shared
colorbars, field-name labels).

Use this to verify the colorbar fix on the currently-running jobs without
having to restart them.

Usage:
    python scripts/replot_validation.py \
        --config ariadne/configs/model_ae_fsq_3d_2x.yaml \
        --data   ariadne/configs/data_3d_curved_riemann.yaml \
        --checkpoint /path/to/home/ariadne/AE/FSQ_2x/checkpoints/FSQ3D_2x_20000 \
        --out fixed_slices.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
from accelerate import Accelerator
from omegaconf import OmegaConf
from torch_ema import ExponentialMovingAverage

from ariadne.dataloader import create_dataloader
from ariadne.systems import SYSTEM_REGISTRY
from ariadne.utils.normalization import denormalize_tensor
from ariadne.utils.plot_validation_3d import save_orthogonal_slices


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--checkpoint", required=True,
                   help="Path to checkpoint dir (e.g. .../checkpoints/FSQ3D_2x_20000)")
    p.add_argument("--out", default="fixed_validation_slices.png")
    p.add_argument("--use_ema", action="store_true", default=True)
    args = p.parse_args()

    cfg = OmegaConf.load(args.config)
    data_cfg = OmegaConf.load(args.data)

    accelerator = Accelerator()
    sys_name = cfg.get("system_class", "FSQAE3DSystem")
    SystemClass = SYSTEM_REGISTRY[sys_name]
    print(f"[replot] using system {sys_name}")
    task = SystemClass(cfg)
    task.prepare_model(accelerator)

    # Load checkpoint
    ckpt_dir = Path(args.checkpoint)
    accelerator.load_state(str(ckpt_dir))
    ema_path = ckpt_dir / "ema.pt"
    if ema_path.exists():
        task.ema.load_state_dict(torch.load(ema_path, map_location=accelerator.device))
        print(f"Loaded EMA from {ema_path}")
    else:
        print("Warning: no EMA file found; using bare weights")

    _, val_loader, _ = create_dataloader(data_cfg, cfg.system_config)
    val_loader = accelerator.prepare(val_loader)

    task.eval()
    batch = next(iter(val_loader))

    ctx = task.ema.average_parameters() if args.use_ema else torch.no_grad()
    with torch.no_grad(), ctx:
        x_norm = batch["field_variables_in"]
        recon_norm, *_ = task.model(x_norm)
        recon_phys = denormalize_tensor(
            recon_norm,
            batch["field_variables_in_mean"],
            batch["field_variables_in_std"],
        )

    gt_phys = batch["field_variables_out"]
    field_names = batch.get("field_name", None)

    print(f"GT  range: [{gt_phys.min():.4f}, {gt_phys.max():.4f}]")
    print(f"Rec range: [{recon_phys.min():.4f}, {recon_phys.max():.4f}]")

    save_orthogonal_slices(
        gt_phys.to(torch.float32),
        recon_phys.to(torch.float32),
        args.out,
        field_names=list(field_names) if field_names is not None else None,
    )
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
