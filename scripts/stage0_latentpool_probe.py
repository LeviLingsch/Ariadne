"""Stage 0b: validate LATENT-POOLING as the coarse-level recipe.

Instead of re-encoding an OOD downsampled field (which the AE breaks on at 8^3),
build the coarse level from the IN-DISTRIBUTION native 32^3 encode: pool the
amplitude latent to 16^3/8^3 and re-quantize through the 1024-level amp FSQ.
The coarse tokens are never decoded directly; here we naively upsample back to
32^3 and decode through the in-distribution decoder, which brackets what a
learned super-res can do:

  * oracle-morph: coarsen AMP only, keep native morphology -> amp-pooling info
    loss in isolation (optimistic bound; a good super-res approaches it).
  * both-pooled : coarsen amp + morph, naive upsample -> no-learning bound
    (pessimistic; super-res produces sharp latents and should beat it).

Reports nRMSE(decoded vs input) at each level + amp codebook usage and amp
re-quant error at the coarse grid. Slices dumped to PNG.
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
FACTORS = [2, 4]  # latent pool: 32^3 -> 16^3, 8^3


def load_checkpoint(task, ckpt_dir, accelerator):
    wp = ckpt_dir / "pytorch_model.bin"
    if not wp.exists():
        accelerator.load_state(str(ckpt_dir))
    else:
        st = torch.load(wp, map_location=accelerator.device)
        cleaned = {k.removeprefix("module."): v for k, v in st.items()}
        target = getattr(task.model, "module", task.model)  # avoid deepspeed import
        target.load_state_dict(cleaned)
    task.ema.load_state_dict(torch.load(ckpt_dir / "ema.pt", map_location=accelerator.device))


def nrmse(recon, x):
    err = (recon - x).pow(2).mean().sqrt()
    return (err / x.pow(2).mean().sqrt().clamp_min(1e-8)).item()


def main():
    cfg = OmegaConf.load(str(CFG))
    accel = Accelerator()
    task = SYSTEM_REGISTRY["PhaedraAE3DSystem"](cfg)
    task.prepare_model(accel)
    load_checkpoint(task, CKPT, accel)
    task.eval()
    dev = accel.device
    m = getattr(task.model, "module", task.model)

    with h5py.File(DATA, "r", swmr=True) as f:
        samples = []
        for mem in MEMBERS:
            for fld in FIELDS:
                arr = np.asarray(f[fld][mem, 0, :, :, :], dtype=np.float32)
                norm = (arr - MEANS[fld]) / (STDS[fld] + 1e-6)
                samples.append((fld, mem, torch.from_numpy(norm)[None, None].to(dev)))

    def native_latents(x):
        xp = m._pad_input(x)
        h = m.quant_conv(m.encoder(xp))
        morph, amp = h[:, :-1], h[:, -1:]
        low_quant, _ = m.quantizer(morph)
        high_quant, _ = m.approximate_continuous(amp)
        return morph, amp, low_quant, high_quant

    def decode(low_q, high_q):
        return m.decode(torch.cat([low_q, high_q], dim=1)).float()

    def up(t, size, mode):
        kw = dict(align_corners=False) if mode == "trilinear" else {}
        return F.interpolate(t, size=size, mode=mode, **kw)

    plot = {}  # (field, kind) -> slice  [member 0, factor 4]
    hdr = (f"\n{'sample':12s} {'native':>7s} | {'om_16':>6s} {'om_8':>6s} | "
           f"{'bp_16':>6s} {'bp_8':>6s} | {'amp_uq8':>7s} {'aq_err8':>7s}")
    print(hdr, flush=True)
    for (fld, mem, x) in samples:
        x = x.float()
        with torch.no_grad(), task.ema.average_parameters():
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                morph, amp, low_quant, high_quant = native_latents(x)
                S = tuple(low_quant.shape[-3:])  # native latent grid, e.g. (32,32,32)
                recon_native = decode(low_quant, high_quant)
                om, bp, amp_uq8, aq_err8 = {}, {}, None, None
                for fac in FACTORS:
                    amp_c = F.avg_pool3d(amp, fac)
                    hq_c, amp_tok_c = m.approximate_continuous(amp_c)
                    hq_up = up(hq_c, S, "trilinear")
                    om[fac] = decode(low_quant, hq_up)            # oracle morph
                    morph_c = F.avg_pool3d(morph, fac)
                    lq_c, _ = m.quantizer(morph_c)
                    lq_up = up(lq_c, S, "nearest")
                    bp[fac] = decode(lq_up, hq_up)                # both pooled
                    if fac == 4:
                        amp_uq8 = amp_tok_c.unique().numel()
                        aq_err8 = (amp_c.float() - hq_c.float()).pow(2).mean().sqrt().item() / \
                                  amp_c.float().pow(2).mean().sqrt().clamp_min(1e-8).item()
        nat = nrmse(recon_native, x)
        print(f"{fld}_m{mem:<9d} {nat:7.4f} | {nrmse(om[2], x):6.3f} {nrmse(om[4], x):6.3f} | "
              f"{nrmse(bp[2], x):6.3f} {nrmse(bp[4], x):6.3f} | {amp_uq8:7d} {aq_err8:7.4f}", flush=True)
        if mem == 0:
            D = x.shape[-1]
            plot[(fld, "in")] = x[0, 0, D // 2].cpu().numpy()
            plot[(fld, "native")] = recon_native[0, 0, D // 2].cpu().numpy()
            plot[(fld, "om8")] = om[4][0, 0, D // 2].cpu().numpy()
            plot[(fld, "bp8")] = bp[4][0, 0, D // 2].cpu().numpy()

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        OUTDIR.mkdir(parents=True, exist_ok=True)
        cols = [("in", "input"), ("native", "native 32³"),
                ("om8", "amp-pool 8³\n(oracle morph)"), ("bp8", "both-pool 8³")]
        fig, axes = plt.subplots(len(FIELDS), len(cols), figsize=(2.6 * len(cols), 2.6 * len(FIELDS)))
        for ax in axes.flat:
            ax.axis("off")
        for r, fld in enumerate(FIELDS):
            vmax = max(float(np.abs(plot[(fld, "in")]).max()), 1e-6)
            for c, (k, ttl) in enumerate(cols):
                ax = axes[r, c]
                ax.imshow(plot[(fld, k)], cmap="RdBu_r", vmin=-vmax, vmax=vmax)
                ax.set_title(f"{fld}: {ttl}" if c == 0 else ttl, fontsize=8)
        fig.tight_layout()
        fp = OUTDIR / "latentpool_slices.png"
        fig.savefig(fp, dpi=110, bbox_inches="tight")
        print(f"[plot] saved {fp}", flush=True)
    except Exception as e:
        print(f"[plot] skipped: {type(e).__name__}: {e}", flush=True)

    print("STAGE0B_DONE", flush=True)


if __name__ == "__main__":
    main()
