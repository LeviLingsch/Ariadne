"""
End-to-end evaluation of a trained ariadne tokenizer.

For each test sample (single field × member × time) we compute:

  * standard relative L1 / L2 in physical units,
  * per-band relative L2 in Fourier space (dyadic shells [2^j, 2^{j+1})),
  * radial energy spectrum E(k) for GT and reconstruction,
  * log-spectral distance,
  * 1-Wasserstein of voxel-value distribution,
  * mean / std / total-energy errors.

Results are aggregated per field, written to JSON, and accompanied by
per-field figures (E(k) overlay + band-wise error bar chart + voxel PDFs).

Usage
-----
source setup_env.sh
python scripts/eval_tokenizer.py \
    --config ariadne/configs/model_ae_fsq_3d_2x.yaml \
    --data   ariadne/configs/data_3d_curved_riemann.yaml \
    --checkpoint /path/to/home/ariadne/AE/FSQ_2x/checkpoints/FSQ3D_2x_20000 \
    --out_dir   eval_out/FSQ_2x_20000

Optional flags:
    --max_samples N         Cap how many test samples to evaluate
    --no_ema                Don't use EMA weights
    --bands {dyadic,equal_log,coarse}
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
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

from ariadne.dataloader import create_dataloader
from ariadne.systems import SYSTEM_REGISTRY
from ariadne.utils.normalization import denormalize_tensor
from ariadne.utils.spectral_metrics import (
    build_radial_wavenumbers,
    dyadic_band_edges,
    equal_log_band_edges,
    band_pass_relative_l2,
    radial_energy_spectrum,
    log_spectral_distance,
    wasserstein1_voxel,
    stat_errors,
)
from ariadne.utils.error_metrics import (
    rel_l1_error_tensor,
    rel_l2_error_tensor,
)


# ─── Helpers ──────────────────────────────────────────────────────────────────
def pick_bands(name: str, N: int):
    if name == "dyadic":
        return dyadic_band_edges(N)
    if name == "equal_log":
        return equal_log_band_edges(N, n_bands=3)
    if name == "coarse":
        # low/mid/high in integer wavenumbers
        nyq = N / 2
        return [(1, nyq / 4), (nyq / 4, nyq / 2), (nyq / 2, nyq)]
    raise ValueError(f"unknown bands preset: {name}")


def aggregate(acc: dict, new: dict, weight: int = 1):
    for k, v in new.items():
        acc[k] = (acc.get(k, 0.0) + v * weight)


def finalize(acc: dict, total: int) -> dict:
    return {k: v / max(total, 1) for k, v in acc.items()}


# ─── Eval driver ──────────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--max_samples", type=int, default=None,
                   help="Cap on total test samples evaluated (default: all).")
    p.add_argument("--no_ema", action="store_true")
    p.add_argument("--bands", default="dyadic",
                   choices=["dyadic", "equal_log", "coarse"])
    args = p.parse_args()

    cfg = OmegaConf.load(args.config)
    data_cfg = OmegaConf.load(args.data)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Build model + load checkpoint ────────────────────────────────────────
    accelerator = Accelerator()
    sys_name = cfg.get("system_class", "FSQAE3DSystem")
    if sys_name not in SYSTEM_REGISTRY:
        raise ValueError(
            f"Unknown system_class '{sys_name}'. Known: {list(SYSTEM_REGISTRY)}"
        )
    SystemClass = SYSTEM_REGISTRY[sys_name]
    accelerator.print(f"[eval] using system {sys_name}")
    task = SystemClass(cfg)
    task.prepare_model(accelerator)

    ckpt_dir = Path(args.checkpoint)
    accelerator.load_state(str(ckpt_dir))
    ema_path = ckpt_dir / "ema.pt"
    use_ema = (not args.no_ema) and ema_path.exists()
    if use_ema:
        task.ema.load_state_dict(torch.load(ema_path, map_location=accelerator.device))
        accelerator.print(f"[eval] using EMA weights from {ema_path}")
    elif not ema_path.exists():
        accelerator.print("[eval] no EMA file; falling back to bare weights")

    # ── Build test loader ────────────────────────────────────────────────────
    _, _, test_loaders = create_dataloader(data_cfg, cfg.system_config)
    test_loader = test_loaders[0]
    test_loader = accelerator.prepare(test_loader)

    # Build wavenumber grid + bands once
    N = int(cfg.tokenizer_hyperparameters.vae_hyperparameters.input_d)
    k_mag = build_radial_wavenumbers((N, N, N), device=accelerator.device)
    band_edges = pick_bands(args.bands, N)
    accelerator.print(f"[eval] grid={N}^3, bands ({args.bands}): {band_edges}")

    # ── Run inference ────────────────────────────────────────────────────────
    task.eval()
    counts: dict[str, int] = defaultdict(int)
    scalar_acc: dict[str, dict[str, float]] = defaultdict(dict)
    spectrum_acc: dict[str, dict[str, np.ndarray | int]] = defaultdict(dict)

    n_total = 0
    t0 = time.time()
    ctx = task.ema.average_parameters() if use_ema else torch.no_grad()
    with torch.no_grad(), ctx:
        for step, batch in enumerate(test_loader):
            x_norm = batch["field_variables_in"]
            recon_norm, *_ = task.model(x_norm)
            recon = denormalize_tensor(
                recon_norm,
                batch["field_variables_in_mean"],
                batch["field_variables_in_std"],
            )
            true = batch["field_variables_out"]

            # field_name comes through as a list (collated from per-sample strings)
            field_names = batch.get("field_name", None)
            if field_names is None:
                field_names = ["unknown"] * recon.shape[0]

            B = recon.shape[0]
            for b in range(B):
                fname = str(field_names[b])
                r = recon[b]
                t = true[b]
                # shape: (C=1, D, H, W)
                rel_l1 = rel_l1_error_tensor(r.unsqueeze(0), t.unsqueeze(0)).item()
                rel_l2 = rel_l2_error_tensor(r.unsqueeze(0), t.unsqueeze(0)).item()
                bp = band_pass_relative_l2(r, t, band_edges, k_mag=k_mag)
                stats = stat_errors(r, t)
                w1 = wasserstein1_voxel(r, t)

                scalars = {
                    "rel_l1_pct": rel_l1,
                    "rel_l2_pct": rel_l2,
                    "w1_voxel": w1,
                    **stats,
                    **bp,
                }
                # accumulate
                for k, v in scalars.items():
                    scalar_acc[fname][k] = scalar_acc[fname].get(k, 0.0) + v
                # energy spectra (accumulate sum + count, average at end)
                ks, E_t = radial_energy_spectrum(t, k_mag=k_mag)
                _, E_p = radial_energy_spectrum(r, k_mag=k_mag)
                if "E_true_sum" not in spectrum_acc[fname]:
                    spectrum_acc[fname]["k"] = ks
                    spectrum_acc[fname]["E_true_sum"] = np.zeros_like(E_t)
                    spectrum_acc[fname]["E_pred_sum"] = np.zeros_like(E_p)
                spectrum_acc[fname]["E_true_sum"] += E_t
                spectrum_acc[fname]["E_pred_sum"] += E_p
                counts[fname] += 1

                # cache last sample for the PDF / slice figure
                spectrum_acc[fname]["last_true"] = t.detach().float().cpu().numpy()
                spectrum_acc[fname]["last_pred"] = r.detach().float().cpu().numpy()

            n_total += B
            if args.max_samples is not None and n_total >= args.max_samples:
                break

    elapsed = time.time() - t0
    accelerator.print(f"[eval] processed {n_total} samples in {elapsed:.1f}s")

    # ── Reduce / save ────────────────────────────────────────────────────────
    summary = {"args": vars(args), "samples_per_field": dict(counts), "bands": band_edges}
    per_field = {}
    for fname, acc in scalar_acc.items():
        n = counts[fname]
        avg = {k: v / max(n, 1) for k, v in acc.items()}
        E_true_avg = spectrum_acc[fname]["E_true_sum"] / max(n, 1)
        E_pred_avg = spectrum_acc[fname]["E_pred_sum"] / max(n, 1)
        avg["log_spectral_distance"] = log_spectral_distance(E_pred_avg, E_true_avg)
        per_field[fname] = avg
    summary["per_field"] = per_field

    # JSON dump (numpy scalars → python)
    def _jsonable(obj):
        if isinstance(obj, dict):
            return {k: _jsonable(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_jsonable(v) for v in obj]
        if isinstance(obj, (np.floating, np.integer)):
            return obj.item()
        return obj

    with open(out_dir / "metrics.json", "w") as f:
        json.dump(_jsonable(summary), f, indent=2)
    accelerator.print(f"[eval] wrote {out_dir / 'metrics.json'}")

    # ── Per-field figures ────────────────────────────────────────────────────
    for fname in sorted(spectrum_acc.keys()):
        ks = spectrum_acc[fname]["k"]
        n = counts[fname]
        E_true = spectrum_acc[fname]["E_true_sum"] / max(n, 1)
        E_pred = spectrum_acc[fname]["E_pred_sum"] / max(n, 1)
        last_true = spectrum_acc[fname]["last_true"].ravel()
        last_pred = spectrum_acc[fname]["last_pred"].ravel()
        scalars = per_field[fname]

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

        # (1) E(k) overlay
        ax = axes[0]
        mask = ks >= 1
        ax.loglog(ks[mask], E_true[mask], label="GT", linewidth=2)
        ax.loglog(ks[mask], E_pred[mask], label="Rec", linewidth=2, linestyle="--")
        ax.set_xlabel("wavenumber k")
        ax.set_ylabel("E(k)")
        ax.set_title(f"{fname}: radial energy spectrum")
        ax.legend()
        ax.grid(True, which="both", alpha=0.3)
        ax.text(
            0.02, 0.02,
            f"LSD = {scalars['log_spectral_distance']:.3f}\n"
            f"rel L1 = {scalars['rel_l1_pct']:.2f}%\n"
            f"rel L2 = {scalars['rel_l2_pct']:.2f}%",
            transform=ax.transAxes, fontsize=9, verticalalignment="bottom",
            bbox=dict(facecolor="white", alpha=0.7, edgecolor="none"),
        )

        # (2) Per-band relative L2
        ax = axes[1]
        band_keys = [k for k in scalars if k.startswith("band_")]
        band_centers = [
            (float(k.split("_")[1]) + float(k.split("_")[2])) / 2 for k in band_keys
        ]
        band_vals = [scalars[k] for k in band_keys]
        ax.bar(range(len(band_keys)), band_vals,
               tick_label=[k.replace("band_", "") for k in band_keys])
        ax.set_xticklabels(
            [k.replace("band_", "") for k in band_keys],
            rotation=30, ha="right", fontsize=8,
        )
        ax.set_ylabel("rel L2 (%) within band")
        ax.set_title(f"{fname}: band-pass relative L2")
        ax.grid(True, axis="y", alpha=0.3)

        # (3) Voxel-value PDF
        ax = axes[2]
        bins = np.linspace(
            float(min(last_true.min(), last_pred.min())),
            float(max(last_true.max(), last_pred.max())),
            80,
        )
        ax.hist(last_true, bins=bins, alpha=0.5, density=True, label="GT")
        ax.hist(last_pred, bins=bins, alpha=0.5, density=True, label="Rec")
        ax.set_xlabel("value")
        ax.set_ylabel("density")
        ax.set_title(f"{fname}: voxel-value PDF (last sample)\nW1 = {scalars['w1_voxel']:.4f}")
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        fpath = out_dir / f"diagnostics_{fname}.png"
        plt.savefig(fpath, dpi=110)
        plt.close(fig)
        accelerator.print(f"[eval] wrote {fpath}")

    # ── Print a compact summary table ────────────────────────────────────────
    accelerator.print("\n=== Per-field summary ===")
    header_fields = ["rel_l1_pct", "rel_l2_pct", "log_spectral_distance", "w1_voxel"]
    band_keys_all = sorted(
        k for k in next(iter(per_field.values())) if k.startswith("band_")
    )
    cols = header_fields + band_keys_all
    accelerator.print(
        "field      " + "  ".join(f"{c:>22s}" for c in cols)
    )
    for fname in sorted(per_field.keys()):
        row = per_field[fname]
        cells = []
        for c in cols:
            v = row.get(c, float("nan"))
            cells.append(f"{v:22.4f}" if isinstance(v, (int, float)) else f"{v!s:>22s}")
        accelerator.print(f"{fname:<10s} " + "  ".join(cells))


if __name__ == "__main__":
    main()
