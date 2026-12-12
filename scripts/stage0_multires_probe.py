"""Stage 0 probe for the multiresolution (VAR-style) tokenization plan.

Tests whether the Phaedra 2x AE can encode DOWNSAMPLED shear fields (the
"re-encode downsampled fields" approach) to produce a token pyramid:
    64^3 field -> 32^3 tokens (native, amp+morph)
    32^3 field -> 16^3 tokens (down 2x)
    16^3 field ->  8^3 tokens (down 4x)
For each scale + field it reports token-grid shapes, codebook usage, and
decode-roundtrip quality. Quality is reported as a scale-invariant L2-relative
nRMSE plus raw RMS(in)/RMS(recon) so we can tell a collapsed/exploded recon
apart from a low-energy-denominator artifact (avg-pool kills zero-mean fields'
energy, which inflates ratio metrics). Mid-plane slices are dumped to PNG so
the coarse recon quality can be inspected directly.
"""
import sys
from pathlib import Path

ROOT = Path(".")
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F
import h5py
from accelerate import Accelerator
from omegaconf import OmegaConf

from ariadne.systems import SYSTEM_REGISTRY

CKPT = Path("/path/to/home/ariadne/AE/Phaedra_2x/checkpoints/ariadne_2x_79750")
CFG = ROOT / "ariadne/configs/model_ae_phaedra_3d_2x.yaml"
DATA = "/path/to/raw_data/synthetic/IEU_3D_CylindricalShearFlowLowRes.nc"
OUTDIR = Path("/path/to/home/other_project/stage0_multires")
FIELDS = ["u", "v", "w"]
MEMBERS = [0, 1]
MEANS = {"u": 0.0, "v": 0.0, "w": 0.0}
STDS = {"u": 0.66485106, "v": 0.20502090, "w": 0.20383538}
# (name, avg_pool factor, input->token dims)
SCALES = [("native", 1, "64->32"), ("down2", 2, "32->16"), ("down4", 4, "16->8")]


def load_checkpoint(task, ckpt_dir, accelerator):
    wp = ckpt_dir / "pytorch_model.bin"
    if not wp.exists():
        accelerator.load_state(str(ckpt_dir))
    else:
        st = torch.load(wp, map_location=accelerator.device)
        cleaned = {k.removeprefix("module."): v for k, v in st.items()}
        # NB: avoid accelerator.unwrap_model() -- it imports deepspeed (needs
        # CUDA_HOME). task.model is unwrapped in this single-process probe.
        target = getattr(task.model, "module", task.model)
        target.load_state_dict(cleaned)
    task.ema.load_state_dict(torch.load(ckpt_dir / "ema.pt", map_location=accelerator.device))


def main():
    cfg = OmegaConf.load(str(CFG))
    accel = Accelerator()
    task = SYSTEM_REGISTRY["PhaedraAE3DSystem"](cfg)
    task.prepare_model(accel)
    load_checkpoint(task, CKPT, accel)
    task.eval()
    dev = accel.device

    with h5py.File(DATA, "r", swmr=True) as f:
        print("[data] field shapes:", {k: tuple(f[k].shape) for k in FIELDS}, flush=True)
        samples = []  # (field, member, tensor[1,1,D,D,D])
        for m in MEMBERS:
            for fld in FIELDS:
                arr = np.asarray(f[fld][m, 0, :, :, :], dtype=np.float32)
                norm = (arr - MEANS[fld]) / (STDS[fld] + 1e-6)
                samples.append((fld, m, torch.from_numpy(norm)[None, None].to(dev)))

    def enc_dec(x):
        """Encode->decode roundtrip. Returns (tokens_str, recon|None, metrics|None)."""
        with torch.no_grad(), task.ema.average_parameters():
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                quant, _, tokens, _ = task.model(x, mode="encode")
            morph, amp = tokens
            shp = (f"morph{tuple(morph.shape[-3:])} amp{tuple(amp.shape[-3:])} "
                   f"m_uniq{morph.unique().numel()}/8640 a_uniq{amp.unique().numel()}/1024")
            try:
                recon = task.model(quant, mode="decode").float()
                xf = x.float()
                err = recon - xf
                rms_x = xf.pow(2).mean().sqrt()
                metrics = dict(
                    nrmse=(err.pow(2).mean().sqrt() / rms_x.clamp_min(1e-8)).item(),
                    rel_l1=(err.abs().sum() / xf.abs().sum().clamp_min(1e-8)).item(),
                    rms_x=rms_x.item(),
                    rms_r=recon.pow(2).mean().sqrt().item(),
                )
                return shp, recon, metrics
            except Exception as e:
                return shp + f" decode FAILED: {type(e).__name__}: {e}", None, None

    plot_slices = {}  # (field, scale_name) -> (in_slice, recon_slice, metrics)  [member 0]
    print(f"\n{'sample':12s} {'scale':7s} {'nRMSE':>8s} {'relL1':>8s} {'rms_x':>8s} {'rms_rec':>8s}  tokens", flush=True)
    for (fld, m, t) in samples:
        tag = f"{fld}_m{m}"
        for (sname, factor, dims) in SCALES:
            x = t if factor == 1 else F.avg_pool3d(t, factor)
            shp, recon, metrics = enc_dec(x)
            if metrics is None:
                print(f"{tag:12s} {sname:7s}  FAILED   {shp}", flush=True)
                continue
            print(f"{tag:12s} {sname:7s} {metrics['nrmse']:8.4f} {metrics['rel_l1']:8.4f} "
                  f"{metrics['rms_x']:8.4f} {metrics['rms_r']:8.4f}  {shp}", flush=True)
            if m == 0:
                D = x.shape[-1]
                plot_slices[(fld, sname)] = (
                    x[0, 0, D // 2].float().cpu().numpy(),
                    recon[0, 0, D // 2].float().cpu().numpy(),
                    metrics,
                )

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        OUTDIR.mkdir(parents=True, exist_ok=True)
        ncols = len(SCALES) * 2
        fig, axes = plt.subplots(len(FIELDS), ncols, figsize=(2.2 * ncols, 2.4 * len(FIELDS)))
        for ax in axes.flat:
            ax.axis("off")
        for r, fld in enumerate(FIELDS):
            for c, (sname, factor, dims) in enumerate(SCALES):
                key = (fld, sname)
                if key not in plot_slices:
                    continue
                in_s, rec_s, metrics = plot_slices[key]
                vmax = max(float(np.abs(in_s).max()), 1e-6)
                for k, (img, ttl) in enumerate(
                    [(in_s, f"{fld} {dims} in"), (rec_s, f"recon nRMSE={metrics['nrmse']:.3f}")]
                ):
                    ax = axes[r, c * 2 + k]
                    ax.imshow(img, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
                    ax.set_title(ttl, fontsize=8)
        fig.tight_layout()
        fp = OUTDIR / "probe_slices.png"
        fig.savefig(fp, dpi=110, bbox_inches="tight")
        print(f"[plot] saved {fp}", flush=True)
    except Exception as e:
        print(f"[plot] skipped: {type(e).__name__}: {e}", flush=True)

    print("STAGE0_DONE", flush=True)


if __name__ == "__main__":
    main()
