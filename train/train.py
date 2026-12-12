"""
Entry point for ariadne experiments.

Usage:
    python train/train.py --config ariadne/configs/model_ae_fsq_3d_2x.yaml \
                          --data   ariadne/configs/data_3d_curved_riemann.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from omegaconf import OmegaConf

# Make `ariadne` importable when called from the repo root
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ariadne.dataloader import create_dataloader      # noqa: E402
from ariadne.systems import SYSTEM_REGISTRY            # noqa: E402

from train_loop import fit                                # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Model config YAML")
    parser.add_argument("--data", required=True, help="Data config YAML")
    parser.add_argument(
        "--system",
        default=None,
        choices=list(SYSTEM_REGISTRY.keys()),
        help="Override the training system. Default: take `system_class` from the YAML "
             "(falls back to FSQAE3DSystem).",
    )
    args = parser.parse_args()

    model_config = OmegaConf.load(args.config)
    data_config = OmegaConf.load(args.data)
    system_config = model_config.system_config

    # Resolve which system to use: CLI > YAML > default.
    sys_name = args.system or model_config.get("system_class", "FSQAE3DSystem")
    if sys_name not in SYSTEM_REGISTRY:
        raise ValueError(
            f"Unknown system_class '{sys_name}'. Known: {list(SYSTEM_REGISTRY.keys())}"
        )
    SystemClass = SYSTEM_REGISTRY[sys_name]
    print(f"[ariadne] using system {sys_name}")

    task = SystemClass(model_config)
    print(f"[ariadne] {sum(p.numel() for p in task.parameters()):,} parameters")

    train_loader, val_loader, _test_loaders = create_dataloader(data_config, system_config)
    fit(task, model_config, train_loader=train_loader, val_loader=val_loader)


if __name__ == "__main__":
    main()
