"""
Round-trip stability experiment: repeatedly tokenize→detokenize a single field
and track how far the reconstruction drifts from the original.

    x_0 = ground-truth field (normalized)
    x_k = detokenize(tokenize(x_{k-1}))          for k = 1 .. N

Because Phaedra's decode consumes the dequantized FSQ codes, `model(x)[0]` IS a
full tokenize→detokenize round trip (field → integer tokens → field). At each
iteration we record the relative L2 error of x_k against the original x_0.

Outputs (default field = v):
  * iterative_slices_<field>.png  — mid-depth slices of the reconstruction at
    selected iterations (diverging colormap centred at 0; shared color scale).
  * iterative_relL2_<field>.png   — relative L2 error vs iteration count.
  * iterative_errors_<field>.json — the raw numbers.

Usage
-----
source setup_env.sh
python scripts/iterative_tokenization.py \
    --config ariadne/configs/model_ae_phaedra_3d_2x_ieushear.yaml \
    --checkpoint /path/to/home/ariadne/AE/Phaedra_IEUShear_2x/checkpoints/ariadne_IEUShear_2x_79750 \
    --data ariadne/configs/data_3d_ieu_shear.yaml \
    --field v --iterations 10 --out_dir eval_out/iterative_ieushear
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from accelerate import Accelerator
from omegaconf import OmegaConf

from ariadne.dataloader.dataloader import CEU3DPerFieldDataset, _split_members
from ariadne.systems import SYSTEM_REGISTRY
from ariadne.utils.normalization import denormalize_tensor
from ariadne.utils.error_metrics import rel_l2_error_tensor

# Recessive, ink-on-light styling; single-series line so no legend box.
INK = "#1b1b1f"
MUTED = "#6b7280"
SERIES = "#2563eb"   # one accessible blue for the single error series


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--field", default="v")
    p.add_argument("--iterations", type=int, default=10)
    p.add_argument("--member", type=int, default=None, help="Default: first test-split member.")
    p.add_argument("--time", type=int, default=2)
    p.add_argument("--out_dir", default="eval_out/iterative_ieushear")
    p.add_argument("--no_ema", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = OmegaConf.load(args.config)
    data_cfg = OmegaConf.load(args.data)
    field = args.field
    mean_v = float(dict(data_cfg.means)[field])
    std_v = float(dict(data_cfg.stds)[field])

    # ── Model ────────────────────────────────────────────────────────────────
    accelerator = Accelerator()
    device = accelerator.device
    task = SYSTEM_REGISTRY[cfg.system_class](cfg)
    task.prepare_model(accelerator)
    ckpt = Path(args.checkpoint)
    state = torch.load(ckpt / "pytorch_model.bin", map_location=device)
    accelerator.unwrap_model(task.model).load_state_dict(
        {k.removeprefix("module."): v for k, v in state.items()}, strict=True)
    has_ema = (ckpt / "ema.pt").exists()
    if has_ema:
        task.ema.load_state_dict(torch.load(ckpt / "ema.pt", map_location=device))
    use_ema = has_ema and not args.no_ema
    model = accelerator.unwrap_model(task.model)
    model.eval()

    # ── One sample (member, time, field) ─────────────────────────────────────
    import h5py
    with h5py.File(str(data_cfg.path), "r", swmr=True) as f:
        n_members = int(f[field].shape[0])
    _, _, test_m = _split_members(
        n_members, float(getattr(data_cfg, "val_frac", 0.05)),
        float(getattr(data_cfg, "test_frac", 0.05)), int(getattr(data_cfg, "seed", 0)))
    member = args.member if args.member is not None else int(test_m[0])

    ds = CEU3DPerFieldDataset(
        path=str(data_cfg.path), member_indices=[member], time_indices=[args.time],
        fields=[field], means={field: mean_v}, stds={field: std_v})
    sample = ds[0]
    x0 = sample["field_variables_in"].unsqueeze(0).to(device)      # (1,1,64,64,64) normalized
    gt_phys = sample["field_variables_out"].unsqueeze(0).to(device)
    mean = sample["field_variables_in_mean"].unsqueeze(0).to(device)
    std = sample["field_variables_in_std"].unsqueeze(0).to(device)
    print(f"[iter] field={field} member={member} time={args.time}, "
          f"using {'EMA' if use_ema else 'raw'} weights")

    # ── Iterative round trip ─────────────────────────────────────────────────
    recons_phys = [gt_phys]         # iteration 0 = original field
    errors = [0.0]
    ema_ctx = task.ema.average_parameters() if use_ema else torch.no_grad()
    x = x0
    with torch.no_grad(), ema_ctx:
        for k in range(1, args.iterations + 1):
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                enabled=device.type == "cuda"):
                x = model(x)[0]                      # tokenize -> detokenize (normalized)
            xp = denormalize_tensor(x.float(), mean, std)
            recons_phys.append(xp)
            errors.append(rel_l2_error_tensor(xp, gt_phys.float()).item())
            print(f"[iter] k={k:2d}  relL2 vs original = {errors[-1]:.4f}%", flush=True)

    # ── Save numbers ─────────────────────────────────────────────────────────
    with open(out_dir / f"iterative_errors_{field}.json", "w") as f:
        json.dump({"field": field, "member": member, "time": args.time,
                   "iterations": args.iterations,
                   "rel_l2_pct_vs_original": errors}, f, indent=2)

    # ── Figure 1: reconstruction slices over iterations ──────────────────────
    recon_np = [r[0, 0].float().cpu().numpy() for r in recons_phys]
    mid = recon_np[0].shape[0] // 2
    vmax = float(np.abs(recon_np[0][mid]).max())          # symmetric, from GT slice
    # choose up to 7 iterations to display (always include 0, 1, last)
    n_it = len(recon_np) - 1
    picks = sorted(set([0, 1, 2, 3, max(1, n_it // 2), n_it - 1, n_it]))
    picks = [q for q in picks if q <= n_it]

    fig, axes = plt.subplots(1, len(picks), figsize=(2.5 * len(picks) + 1.2, 3.0), squeeze=False)
    for ax, q in zip(axes[0], picks):
        im = ax.imshow(recon_np[q][mid], cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.set_xticks([]); ax.set_yticks([])
        title = "original" if q == 0 else f"iter {q}"
        ax.set_title(title, fontsize=11, color=INK)
    cbar = fig.colorbar(im, ax=axes[0].tolist(), fraction=0.02, pad=0.02)
    cbar.set_label(f"{field}", color=INK)
    fig.suptitle(f"Iterative tokenize→detokenize of the {field} field "
                 f"(mid-depth slice, member {member}, t={args.time})",
                 fontsize=12, color=INK)
    fig.savefig(out_dir / f"iterative_slices_{field}.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # ── Figure 2: relative L2 error vs iteration (single series → no legend) ──
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ks = list(range(len(errors)))
    ax.plot(ks, errors, color=SERIES, linewidth=2.0, marker="o", markersize=6,
            markerfacecolor=SERIES, markeredgecolor="white", markeredgewidth=1.0, zorder=3)
    # direct-label the final value (selective, not every point)
    ax.annotate(f"{errors[-1]:.1f}%", (ks[-1], errors[-1]),
                textcoords="offset points", xytext=(6, 2), color=INK, fontsize=10)
    ax.set_xlabel("tokenize→detokenize iterations", color=INK)
    ax.set_ylabel("relative L2 error vs original (%)", color=INK)
    ax.set_title(f"Round-trip drift of the {field} field", color=INK, fontsize=12)
    ax.set_xticks(ks)
    ax.set_ylim(bottom=0)
    ax.grid(True, axis="y", color="#e5e7eb", linewidth=0.8, zorder=0)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(MUTED)
    ax.tick_params(colors=MUTED)
    fig.tight_layout()
    fig.savefig(out_dir / f"iterative_relL2_{field}.png", dpi=130)
    plt.close(fig)

    print(f"\n[iter] rel L2 vs original by iteration: "
          f"{['%.2f' % e for e in errors]}")
    print(f"[iter] wrote figures + json to {out_dir}")


if __name__ == "__main__":
    main()
