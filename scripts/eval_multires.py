"""
Evaluate the multi-resolution Phaedra tokenizer: how much reconstruction
fidelity is lost when the high-resolution amplitude (32^3) is replaced by the
coarse 8^3 low-res approximation, keeping morphology at full resolution.

Two reconstructions per sample (both decoded through the frozen fine decoder):

    Recon_full     = decode( fine_morph_quant  ⊕  fine_amp_quant )      # baseline
    Recon_lowamp   = decode( fine_morph_quant  ⊕  amplitude_hat  )      # coarse amp

where `amplitude_hat` is the coarse branch's reconstruction of the amplitude
(8^3 morph+amp tokens → decode → 32^3 amplitude). Field reconstruction error
(relative L1/L2, and per-band relative L2) is reported for both against the
physical ground-truth field, per variable.

Also reported: **per-token accuracy of the amplitude token field** — how well
the 32^3 amplitude tokens are recovered from the low-res coarse representation
(re-quantize `amplitude_hat` → amp token indices, compare to the true fine amp
tokens): exact match, within ±1 / ±2 levels, and mean |Δindex|.

Two input modes:
  --from_fields   (default) run the model's fine encoder on the raw fields.
                  Exact and self-consistent; runs the expensive 64^3 encoder.
  --from_tokens F read fine + coarse token grids from a multi-res token file F
                  (written by tokenize_multires_dataset.py) and skip the encoder
                  entirely — much faster. GT fields are still read for the error.

Usage
-----
source setup_env.sh
python scripts/eval_multires.py \
    --config ariadne/configs/model_ae_phaedra_multires_3d_2x_ieushear.yaml \
    --checkpoint /path/to/home/ariadne/AE/Phaedra_MultiRes_2x_IEUShear/checkpoints/ariadne_MultiRes_2x_IEUShear_39750 \
    --data ariadne/configs/data_3d_ieu_shear.yaml \
    --out_dir eval_out/multires_ieushear --max_samples 1500
"""
from __future__ import annotations

import argparse
import json
import sys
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
from torch.utils.data import DataLoader

from ariadne.dataloader.dataloader import CEU3DPerFieldDataset, DEFAULT_FIELDS, _split_members
from ariadne.systems import SYSTEM_REGISTRY
from ariadne.utils.normalization import denormalize_tensor
from ariadne.utils.error_metrics import rel_l1_error_tensor, rel_l2_error_tensor
from ariadne.utils.spectral_metrics import (
    build_radial_wavenumbers, dyadic_band_edges, band_pass_relative_l2,
)


def load_ckpt(task, ckpt_dir: Path, accelerator):
    state = torch.load(ckpt_dir / "pytorch_model.bin", map_location=accelerator.device)
    cleaned = {k.removeprefix("module."): v for k, v in state.items()}
    accelerator.unwrap_model(task.model).load_state_dict(cleaned, strict=True)
    ema_path = ckpt_dir / "ema.pt"
    if ema_path.exists():
        task.ema.load_state_dict(torch.load(ema_path, map_location=accelerator.device))
        return True
    return False


@torch.no_grad()
def eval_batch(model, fine_quant, amplitude_hat, true_amp_tok, gt_phys, mean, std,
               k_mag, bands):
    """Compute field-recon + amp-token metrics for one batch. Returns a dict."""
    morph_quant = fine_quant[:, :-1]
    amp_quant = fine_quant[:, -1:]

    recon_full = model.decode(fine_quant)                                  # normalized
    recon_lowamp = model.decode(torch.cat((morph_quant, amplitude_hat), 1))

    full_phys = denormalize_tensor(recon_full.float(), mean, std)
    low_phys = denormalize_tensor(recon_lowamp.float(), mean, std)
    gt = gt_phys.float()

    # Re-quantize the coarse amplitude reconstruction to amp token indices.
    _, pred_amp_tok = model.approximate_continuous(amplitude_hat)          # (B, 32,32,32)

    out = {}
    B = gt.shape[0]
    for b in range(B):
        f, l, g = full_phys[b:b+1], low_phys[b:b+1], gt[b:b+1]
        m = {
            "full_rel_l1": rel_l1_error_tensor(f, g).item(),
            "full_rel_l2": rel_l2_error_tensor(f, g).item(),
            "lowamp_rel_l1": rel_l1_error_tensor(l, g).item(),
            "lowamp_rel_l2": rel_l2_error_tensor(l, g).item(),
        }
        # per-band relative L2 (field), full vs low-amp
        bp_full = band_pass_relative_l2(f[0], g[0], bands, k_mag=k_mag)
        bp_low = band_pass_relative_l2(l[0], g[0], bands, k_mag=k_mag)
        for k in bp_full:
            m[f"full_{k}"] = bp_full[k]
            m[f"lowamp_{k}"] = bp_low[k]
        # amplitude token accuracy (32^3 grid)
        pt = pred_amp_tok[b].long()
        tt = true_amp_tok[b].long()
        diff = (pt - tt).abs().float()
        m["amp_tok_exact_pct"] = (pt == tt).float().mean().item() * 100
        m["amp_tok_within1_pct"] = (diff <= 1).float().mean().item() * 100
        m["amp_tok_within2_pct"] = (diff <= 2).float().mean().item() * 100
        m["amp_tok_mean_abs_idx_err"] = diff.mean().item()
        out[b] = m
    return out, full_phys, low_phys, pred_amp_tok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--from_tokens", default=None,
                   help="Path to a multi-res token .nc file (skips the fine encoder).")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--max_samples", type=int, default=1500)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--no_ema", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = OmegaConf.load(args.config)
    data_cfg = OmegaConf.load(args.data)
    fields = list(getattr(data_cfg, "fields", list(DEFAULT_FIELDS)))
    means = {str(k): float(v) for k, v in dict(data_cfg.means).items()}
    stds = {str(k): float(v) for k, v in dict(data_cfg.stds).items()}

    accelerator = Accelerator()
    device = accelerator.device
    task = SYSTEM_REGISTRY[cfg.system_class](cfg)
    task.prepare_model(accelerator)
    has_ema = load_ckpt(task, Path(args.checkpoint), accelerator)
    use_ema = has_ema and not args.no_ema
    model = accelerator.unwrap_model(task.model)
    model.eval()

    fine_grid = int(model.fine_bottleneck)
    k_mag = build_radial_wavenumbers((64, 64, 64), device=device)
    bands = dyadic_band_edges(64)

    # Dataset over the requested split (physical GT + normalized input).
    with __import__("h5py").File(str(data_cfg.path), "r", swmr=True) as f:
        n_members_total = int(f[fields[0]].shape[0])
        n_times = int(f[fields[0]].shape[1])
    tr, va, te = _split_members(
        n_members_total, float(getattr(data_cfg, "val_frac", 0.05)),
        float(getattr(data_cfg, "test_frac", 0.05)), int(getattr(data_cfg, "seed", 0)))
    split_members = {"train": tr, "val": va, "test": te}[args.split]

    ds = CEU3DPerFieldDataset(
        path=str(data_cfg.path), member_indices=split_members, time_indices=range(n_times),
        fields=fields, means=means, stds=stds,
        max_samples=args.max_samples, seed=123,
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)

    tok_ds = None
    if args.from_tokens is not None:
        import netCDF4 as nc
        tok_ds = nc.Dataset(args.from_tokens, "r")
        print(f"[eval-mr] from_tokens mode: reading token grids from {args.from_tokens}")
    else:
        print(f"[eval-mr] from_fields mode: running the fine encoder ({'EMA' if use_ema else 'raw'} coarse)")

    per_field_acc = {f: defaultdict(float) for f in fields}
    per_field_n = {f: 0 for f in fields}
    figure_cache = {}   # field -> (gt, full, low, true_amp_slice, pred_amp_slice)

    ema_ctx = task.ema.average_parameters() if use_ema else torch.no_grad()
    n_done = 0
    with torch.no_grad(), ema_ctx:
        for batch in loader:
            x = batch["field_variables_in"].to(device, non_blocking=True)
            gt_phys = batch["field_variables_out"].to(device, non_blocking=True)
            mean = batch["field_variables_in_mean"].to(device)
            std = batch["field_variables_in_std"].to(device)
            fnames = batch["field_name"]

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                if tok_ds is None:
                    enc = model(x, mode="encode")
                    fine_quant = enc["fine_quant"]
                    amplitude_hat = enc["amplitude_hat"]
                    true_amp_tok = enc["fine_tokens"][1]
                else:
                    # Read the saved fine + coarse tokens for this batch.
                    fine_quant, amplitude_hat, true_amp_tok = _from_tokens_batch(
                        tok_ds, model, ds, n_done, x.shape[0], fields, device)

                m, full_phys, low_phys, pred_amp = eval_batch(
                    model, fine_quant.float(), amplitude_hat.float(), true_amp_tok,
                    gt_phys, mean, std, k_mag, bands)

            for b in range(x.shape[0]):
                fn = str(fnames[b])
                for k, v in m[b].items():
                    per_field_acc[fn][k] += v
                per_field_n[fn] += 1
                if fn not in figure_cache:
                    mid = 32
                    figure_cache[fn] = (
                        gt_phys[b, 0, mid].float().cpu().numpy(),
                        full_phys[b, 0, mid].cpu().numpy(),
                        low_phys[b, 0, mid].cpu().numpy(),
                        true_amp_tok[b, fine_grid // 2].cpu().numpy(),
                        pred_amp[b, fine_grid // 2].cpu().numpy(),
                    )

            n_done += x.shape[0]
            if n_done % (args.batch_size * 10) == 0 or n_done >= len(ds):
                print(f"[eval-mr] {n_done}/{len(ds)}", flush=True)

    if tok_ds is not None:
        tok_ds.close()

    # ── Aggregate + report ───────────────────────────────────────────────────
    summary = {"split": args.split, "n_per_field": dict(per_field_n),
               "from_tokens": args.from_tokens, "per_field": {}}
    for fn in fields:
        n = max(per_field_n[fn], 1)
        summary["per_field"][fn] = {k: v / n for k, v in per_field_acc[fn].items()}

    with open(out_dir / "metrics.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Compact printed table
    print("\n=== Field reconstruction: full high-res amp vs low-res (coarse) amp ===")
    hdr = ["field", "full_relL1", "lowamp_relL1", "full_relL2", "lowamp_relL2",
           "amp_tok_exact%", "amp_tok_±1%", "amp_tok_MAE_idx"]
    print("  ".join(f"{h:>15s}" for h in hdr))
    for fn in fields:
        r = summary["per_field"][fn]
        row = [fn, r["full_rel_l1"], r["lowamp_rel_l1"], r["full_rel_l2"], r["lowamp_rel_l2"],
               r["amp_tok_exact_pct"], r["amp_tok_within1_pct"], r["amp_tok_mean_abs_idx_err"]]
        print("  ".join(f"{row[0]:>15s}" if i == 0 else f"{row[i]:>15.4f}" for i in range(len(row))))

    _make_figures(summary, figure_cache, fields, bands, out_dir)
    print(f"\n[eval-mr] wrote {out_dir/'metrics.json'} and figures")


def _from_tokens_batch(tok_ds, model, ds, start, B, fields, device):
    """Read the fine+coarse token grids for samples [start, start+B) and rebuild
    fine_quant + amplitude_hat (skips the fine encoder)."""
    import numpy as np
    fmorph, famp, cmorph, camp = [], [], [], []
    for i in range(start, start + B):
        m = int(ds._members[i]); t = int(ds._times[i]); fn = fields[int(ds._field_pos[i])]
        fmorph.append(tok_ds.variables[f"tokens_{fn}_fine_morph"][m, t])
        famp.append(tok_ds.variables[f"tokens_{fn}_fine_amp"][m, t])
        cmorph.append(tok_ds.variables[f"tokens_{fn}_coarse_morph"][m, t])
        camp.append(tok_ds.variables[f"tokens_{fn}_coarse_amp"][m, t])
    to = lambda a: torch.from_numpy(np.stack(a)).long().to(device)
    fmorph, famp, cmorph, camp = to(fmorph), to(famp), to(cmorph), to(camp)

    morph_quant = model.quantizer.get_codebook_entry(fmorph)
    amp_quant = model.approximate_continuous.get_codebook_entry(famp)
    fine_quant = torch.cat((morph_quant, amp_quant), dim=1)
    c_morph_quant = model.quantizer.get_codebook_entry(cmorph)
    c_amp_quant = model.approximate_continuous.get_codebook_entry(camp)
    coarse_quant = torch.cat((c_morph_quant, c_amp_quant), dim=1)
    amplitude_hat = model._coarse_decode(coarse_quant)
    return fine_quant, amplitude_hat, famp


def _make_figures(summary, cache, fields, bands, out_dir):
    # (1) Field recon comparison: GT / full / low-amp / error maps
    nf = len(fields)
    fig, axes = plt.subplots(nf, 5, figsize=(16, 3.1 * nf), squeeze=False)
    col_titles = ["GT field", "Recon full", "Recon low-amp", "|GT − full|", "|GT − low-amp|"]
    for i, fn in enumerate(fields):
        if fn not in cache:
            continue
        gt, full, low, _, _ = cache[fn]
        vmin, vmax = float(gt.min()), float(gt.max())
        emax = float(max(np.abs(gt - full).max(), np.abs(gt - low).max()) + 1e-9)
        ims = [(gt, "viridis", vmin, vmax), (full, "viridis", vmin, vmax),
               (low, "viridis", vmin, vmax),
               (np.abs(gt - full), "magma", 0, emax), (np.abs(gt - low), "magma", 0, emax)]
        for j, (img, cmap, lo, hi) in enumerate(ims):
            ax = axes[i][j]
            im = ax.imshow(img, cmap=cmap, vmin=lo, vmax=hi)
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(col_titles[j], fontsize=11)
            if j == 0:
                ax.set_ylabel(fn, fontsize=12)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("High-res amplitude vs low-res (coarse 8³) amplitude approximation", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_dir / "recon_comparison.png", dpi=115)
    plt.close(fig)

    # (2) Amplitude token field: true vs coarse-predicted (mid slice)
    fig, axes = plt.subplots(nf, 3, figsize=(10, 3.1 * nf), squeeze=False)
    for i, fn in enumerate(fields):
        if fn not in cache:
            continue
        _, _, _, true_amp, pred_amp = cache[fn]
        vmin = float(min(true_amp.min(), pred_amp.min()))
        vmax = float(max(true_amp.max(), pred_amp.max()))
        match = (true_amp == pred_amp).astype(float)
        for j, (img, cmap, lo, hi, ttl) in enumerate([
            (true_amp, "twilight", vmin, vmax, "true amp tokens"),
            (pred_amp, "twilight", vmin, vmax, "coarse-pred amp tokens"),
            (match, "RdYlGn", 0, 1, "exact match"),
        ]):
            ax = axes[i][j]
            im = ax.imshow(img, cmap=cmap, vmin=lo, vmax=hi)
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(ttl, fontsize=11)
            if j == 0:
                ax.set_ylabel(fn, fontsize=12)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Amplitude token field: recovery from low-res coarse tokens (32³ slice)", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_dir / "amp_token_recovery.png", dpi=115)
    plt.close(fig)


if __name__ == "__main__":
    main()
