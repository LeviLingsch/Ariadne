"""
Render one oblique 3D plot per trained model, comparing GT to reconstruction
on a specific (field, member, time) sample.

Works for both quantizer variants — pass `--variant fsq` (default) or
`--variant phaedra`. The script picks up the matching configs / checkpoint
directories without further changes.

Defaults: mx field, member 0 from the test split, time=20 (last timestep).

Usage
-----
source setup_env.sh
python scripts/plot_oblique_3d.py --variant fsq      --field mx --time 20
python scripts/plot_oblique_3d.py --variant phaedra  --field rho --step 20000
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from accelerate import Accelerator
from omegaconf import OmegaConf

from ariadne.dataloader.dataloader import CEU3DPerFieldDataset, _split_members
from ariadne.systems import SYSTEM_REGISTRY
from ariadne.utils.normalization import denormalize_tensor
from ariadne.utils.plot_volume_3d import plot_volume_oblique


SCRATCH = Path("/path/to/home/ariadne/AE")
CFG_DIR = ROOT / "ariadne" / "configs"
DATA_CFG_PATH = CFG_DIR / "data_3d_curved_riemann.yaml"


# ─── Variant spec ────────────────────────────────────────────────────────────
# Maps `--variant` to:
#   * config file name template ({factor} substituted)
#   * scratch sub-directory name template
#   * experiment-name prefix template (used in checkpoint dir names)
VARIANTS = {
    "fsq": {
        "config_tmpl": "model_ae_fsq_3d_{factor}.yaml",
        "family_dir_tmpl": "FSQ_{factor}",
        "exp_prefix_tmpl": "FSQ3D_{factor}",
    },
    "phaedra": {
        "config_tmpl": "model_ae_phaedra_3d_{factor}.yaml",
        "family_dir_tmpl": "Phaedra_{factor}",
        "exp_prefix_tmpl": "ariadne_{factor}",
    },
}


def variant_paths(variant: str, factor: str, step: int | None = None):
    """Return (config_path, ckpt_dir_root, exp_prefix)."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant '{variant}'. Valid: {list(VARIANTS)}.")
    v = VARIANTS[variant]
    cfg_path = CFG_DIR / v["config_tmpl"].format(factor=factor)
    ck_root = SCRATCH / v["family_dir_tmpl"].format(factor=factor) / "checkpoints"
    exp_prefix = v["exp_prefix_tmpl"].format(factor=factor)
    return cfg_path, ck_root, exp_prefix


def latest_step(variant: str, factor: str) -> int:
    _, ck_root, exp_prefix = variant_paths(variant, factor)
    steps = []
    for p in ck_root.iterdir():
        if p.is_dir() and p.name.startswith(exp_prefix + "_"):
            try:
                steps.append(int(p.name.rsplit("_", 1)[-1]))
            except ValueError:
                pass
    if not steps:
        raise FileNotFoundError(
            f"No '{exp_prefix}_*' checkpoints found in {ck_root}"
        )
    return max(steps)


def pick_test_member(data_cfg) -> int:
    """Return the first test member id (deterministic split)."""
    import h5py
    with h5py.File(str(data_cfg.path), "r", swmr=True) as f:
        n_members = int(f[list(data_cfg.fields)[0]].shape[0])
    val_frac = float(getattr(data_cfg, "val_frac", 0.05))
    test_frac = float(getattr(data_cfg, "test_frac", 0.05))
    seed = int(getattr(data_cfg, "seed", 0))
    _, _, test_m = _split_members(n_members, val_frac, test_frac, seed)
    return int(test_m[0])


def load_model(variant: str, factor: str, step: int, accelerator: Accelerator):
    """Build the matching model fresh, then load weights from the checkpoint."""
    cfg_path, ck_root, exp_prefix = variant_paths(variant, factor)
    cfg = OmegaConf.load(cfg_path)

    sys_name = cfg.get("system_class", "FSQAE3DSystem")
    SystemClass = SYSTEM_REGISTRY[sys_name]
    task = SystemClass(cfg)
    task.prepare_model(accelerator)

    ckpt = ck_root / f"{exp_prefix}_{step}"
    weights_path = ckpt / "pytorch_model.bin"
    if not weights_path.exists():
        # Fall back to accelerator.load_state for older checkpoint layouts
        accelerator.load_state(str(ckpt))
    else:
        state = torch.load(weights_path, map_location=accelerator.device)
        cleaned = {k.removeprefix("module."): v for k, v in state.items()}
        accelerator.unwrap_model(task.model).load_state_dict(cleaned)

    ema_path = ckpt / "ema.pt"
    if ema_path.exists():
        task.ema.load_state_dict(torch.load(ema_path, map_location=accelerator.device))
        print(f"[oblique-{variant}-{factor}] loaded EMA from {ema_path}")
    else:
        print(f"[oblique-{variant}-{factor}] no EMA file; using bare weights")
    return task, exp_prefix


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", default="fsq", choices=list(VARIANTS),
                   help="Which quantizer family to evaluate (default: fsq).")
    p.add_argument("--factors", nargs="+", default=["2x", "3x", "4x"])
    p.add_argument("--step", type=int, default=None,
                   help="Checkpoint step (default: latest per factor).")
    p.add_argument("--field", default="mx", choices=["rho", "mx", "my", "mz", "E"])
    p.add_argument("--time", type=int, default=20, help="Time index (default: last = 20).")
    p.add_argument("--member", type=int, default=None,
                   help="Member index (default: first test-split member).")
    p.add_argument("--out_dir", default=None,
                   help="Output directory (default: eval_out/oblique_<variant>).")
    p.add_argument("--cmap", default="turbo")
    p.add_argument("--elev", type=float, default=25.0)
    p.add_argument("--azim", type=float, default=55.0)
    args = p.parse_args()

    out_dir = Path(args.out_dir or f"eval_out/oblique_{args.variant}")
    out_dir.mkdir(parents=True, exist_ok=True)

    data_cfg = OmegaConf.load(DATA_CFG_PATH)
    member = args.member if args.member is not None else pick_test_member(data_cfg)
    print(f"[oblique] variant={args.variant}, member={member}, time={args.time}, field={args.field}")

    # Build a one-sample dataset with the requested (member, time, field)
    ds = CEU3DPerFieldDataset(
        path=str(data_cfg.path),
        member_indices=[member],
        time_indices=[args.time],
        fields=[args.field],
        means={args.field: float(dict(data_cfg.means)[args.field])},
        stds={args.field: float(dict(data_cfg.stds)[args.field])},
    )
    sample = ds[0]
    x_norm = sample["field_variables_in"].unsqueeze(0)        # (1, 1, D, H, W)
    gt_phys = sample["field_variables_out"]                    # (1, D, H, W)
    mean = sample["field_variables_in_mean"].unsqueeze(0)
    std = sample["field_variables_in_std"].unsqueeze(0)

    accelerator = Accelerator()
    device = accelerator.device

    x_in = x_norm.to(device)
    m = mean.to(device)
    s = std.to(device)
    gt_vol = gt_phys.squeeze(0)  # (D, H, W)

    for factor in args.factors:
        step = args.step if args.step is not None else latest_step(args.variant, factor)
        task, exp_prefix = load_model(args.variant, factor, step, accelerator)
        task.eval()
        with torch.no_grad(), task.ema.average_parameters():
            recon_norm, *_ = task.model(x_in)
        recon_phys = denormalize_tensor(recon_norm, m, s)
        rec_vol = recon_phys.squeeze(0).squeeze(0).cpu()  # (D, H, W)

        save_path = out_dir / f"{exp_prefix}_step{step}_{args.field}_t{args.time}.png"
        plot_volume_oblique(
            gt_vol,
            rec_vol,
            str(save_path),
            field_name=f"{args.field}  (member {member}, t = {args.time})",
            title_suffix=f"{exp_prefix}  step {step}",
            cmap=args.cmap,
            elev=args.elev,
            azim=args.azim,
        )
        print(f"[oblique] wrote {save_path}")

        # Free the just-evaluated model so the next factor can load
        del task
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
