"""
Run eval_tokenizer.py for the 2x / 3x / 4x experiments and produce a
comparison figure across factors.

After each run finishes (one per factor), the script reads each `metrics.json`
and overlays the per-band relative L2 (and prints a compact table) so the
three downsampling factors can be compared at a glance.

Usage
-----
source setup_env.sh
python scripts/compare_checkpoints.py \
    --step 20000 \
    --out_root eval_out
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
CFG_DIR = ROOT / "ariadne" / "configs"
DATA_CFG = CFG_DIR / "data_3d_curved_riemann.yaml"
SCRATCH = Path("/path/to/home/ariadne/AE")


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


def latest_checkpoint(variant: str, factor: str) -> Path:
    """Pick the highest-numbered checkpoint dir for the given factor."""
    v = VARIANTS[variant]
    ck_root = SCRATCH / v["family_dir_tmpl"].format(factor=factor) / "checkpoints"
    exp_prefix = v["exp_prefix_tmpl"].format(factor=factor)
    if not ck_root.exists():
        raise FileNotFoundError(f"{ck_root} not found")
    candidates = []
    for p in ck_root.iterdir():
        if not (p.is_dir() and p.name.startswith(exp_prefix + "_")):
            continue
        try:
            step = int(p.name.rsplit("_", 1)[-1])
        except ValueError:
            continue
        candidates.append((step, p))
    if not candidates:
        raise FileNotFoundError(f"No '{exp_prefix}_*' checkpoints in {ck_root}")
    candidates.sort()
    return candidates[-1][1]


def specific_checkpoint(variant: str, factor: str, step: int) -> Path:
    v = VARIANTS[variant]
    ck_root = SCRATCH / v["family_dir_tmpl"].format(factor=factor) / "checkpoints"
    exp_prefix = v["exp_prefix_tmpl"].format(factor=factor)
    return ck_root / f"{exp_prefix}_{step}"


def run_eval(variant: str, factor: str, ckpt_path: Path, out_dir: Path,
             max_samples: int | None):
    cfg = CFG_DIR / VARIANTS[variant]["config_tmpl"].format(factor=factor)
    cmd = [
        sys.executable, str(ROOT / "scripts" / "eval_tokenizer.py"),
        "--config", str(cfg),
        "--data", str(DATA_CFG),
        "--checkpoint", str(ckpt_path),
        "--out_dir", str(out_dir),
        "--bands", "dyadic",
    ]
    if max_samples is not None:
        cmd += ["--max_samples", str(max_samples)]
    print("$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", default="fsq", choices=list(VARIANTS),
                   help="Which quantizer family to compare (default: fsq).")
    p.add_argument("--step", type=int, default=None,
                   help="Force a specific checkpoint step (default: latest).")
    p.add_argument("--out_root", default=None,
                   help="Output root dir (default: eval_out/<variant>).")
    p.add_argument("--max_samples", type=int, default=None)
    p.add_argument("--skip_eval", action="store_true",
                   help="Reuse existing metrics.json files; only redraw the compare figure.")
    args = p.parse_args()

    out_root = Path(args.out_root or f"eval_out/{args.variant}")
    out_root.mkdir(parents=True, exist_ok=True)

    factors = ["2x", "3x", "4x"]
    per_factor = {}
    family_dir_tmpl = VARIANTS[args.variant]["family_dir_tmpl"]
    for f in factors:
        ckpt = (specific_checkpoint(args.variant, f, args.step)
                if args.step is not None
                else latest_checkpoint(args.variant, f))
        out_dir = out_root / f"{family_dir_tmpl.format(factor=f)}_{ckpt.name.split('_')[-1]}"
        if not args.skip_eval:
            run_eval(args.variant, f, ckpt, out_dir, args.max_samples)
        with open(out_dir / "metrics.json") as fp:
            per_factor[f] = json.load(fp)

    # ── Comparison figure: per-band rel L2 by factor, one subplot per field ──
    fields = sorted(per_factor[factors[0]]["per_field"].keys())
    # Collect band keys (assume same set across factors)
    band_keys = [k for k in per_factor[factors[0]]["per_field"][fields[0]]
                 if k.startswith("band_")]
    n_fields = len(fields)
    cols = min(n_fields, 5)
    rows = (n_fields + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.0 * cols, 3.5 * rows), squeeze=False)
    width = 0.25
    colors = {"2x": "#1f77b4", "3x": "#2ca02c", "4x": "#d62728"}
    for i, fname in enumerate(fields):
        ax = axes[i // cols][i % cols]
        x = np.arange(len(band_keys))
        for j, f in enumerate(factors):
            vals = [per_factor[f]["per_field"][fname][k] for k in band_keys]
            ax.bar(x + (j - 1) * width, vals, width=width, label=f, color=colors.get(f))
        ax.set_xticks(x)
        ax.set_xticklabels(
            [k.replace("band_", "") for k in band_keys],
            rotation=30, ha="right", fontsize=7,
        )
        ax.set_title(fname)
        ax.set_ylabel("rel L2 (%) within band")
        ax.grid(True, axis="y", alpha=0.3)
        if i == 0:
            ax.legend()
    for j in range(n_fields, rows * cols):
        axes[j // cols][j % cols].axis("off")

    plt.tight_layout()
    out_path = out_root / f"compare_bandpass_{args.variant}.png"
    plt.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"Wrote {out_path}")

    # Also: log-spectral distance & overall L1 / L2 / W1 table
    headline = ["rel_l1_pct", "rel_l2_pct", "log_spectral_distance", "w1_voxel"]
    print()
    print(f"{'field':<6s}  {'factor':<6s}  " + "  ".join(f"{h:>22s}" for h in headline))
    for fname in fields:
        for f in factors:
            row = per_factor[f]["per_field"][fname]
            cells = [f"{row.get(h, float('nan')):22.4f}" for h in headline]
            print(f"{fname:<6s}  {f:<6s}  " + "  ".join(cells))
        print()


if __name__ == "__main__":
    main()
