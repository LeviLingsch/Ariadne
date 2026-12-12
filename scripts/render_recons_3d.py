"""Reconstructions of the IEU shear field from three tokenizers, rendered both
as 2D u-slices and as the ParaView-style volumetric views used in
discrete_crystallization/scripts/render_3d.py.

One figure set PER TIMESTEP. Panels: reference, 16^3 arm A, 16^3 arm D, 32^3.

The conventions from render_3d.py are kept deliberately, because they are what
make the panels comparable:

  * ONE Q isolevel for every panel, taken from the REFERENCE field. A per-panel
    level would silently renormalise away the amplitude error - a tokenizer with
    uniformly weak vortices would look identical to the truth.
  * Colour limits (u, |omega|) likewise pinned to the reference.
  * Cubic x4 resample for DISPLAY only, with spacing=1/f handed to the gradient:
    Q is quadratic in the velocity gradient, so computing it on an f-times finer
    grid without dividing through inflates it by f^2 and the reference isolevel
    would then select a completely different surface.
  * Every printed statistic is taken on the NATIVE 64^3 grid.

These tokenizers are per-field (single channel), so u/v/w are encoded and
decoded independently and restacked - the vector field is only assembled
afterwards, for Q and |omega|.
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from omegaconf import OmegaConf
from accelerate import Accelerator
from ariadne.dataloader.dataloader import (CEU3DPerFieldDataset, _split_members,
                                             _split_members_contiguous)
from ariadne.systems import SYSTEM_REGISTRY
from ariadne.utils.normalization import denormalize_tensor

STORE = Path("/path/to/home/ariadne/AE")
CFG = ROOT / "ariadne" / "configs"
MODELS = [
    ("16^3 A",  CFG/"model_ae_phaedra_3d_16cubed_A.yaml",   STORE/"Phaedra_16cubed_A/checkpoints/ariadne_16cubed_A_79750"),
    ("16^3 D",  CFG/"model_ae_phaedra_3d_16cubed_D.yaml",   STORE/"Phaedra_16cubed_D/checkpoints/ariadne_16cubed_D_79750"),
    ("32^3",    CFG/"model_ae_phaedra_3d_2x_ieushear.yaml", STORE/"Phaedra_IEUShear_2x/checkpoints/ariadne_IEUShear_2x_79750"),
]

# ── the three helpers, transcribed from render_3d.py ─────────────────────────
def derived_fields(u, v, w, spacing=1.0):
    J = np.empty((3, 3) + u.shape, dtype=np.float32)
    for i, f in enumerate((u, v, w)):
        J[i, 0], J[i, 1], J[i, 2] = np.gradient(f, spacing, edge_order=2)
    S = 0.5 * (J + J.transpose(1, 0, 2, 3, 4))
    W = 0.5 * (J - J.transpose(1, 0, 2, 3, 4))
    Q = 0.5 * ((W ** 2).sum((0, 1)) - (S ** 2).sum((0, 1)))
    om = np.stack([J[2, 1] - J[1, 2], J[0, 2] - J[2, 0], J[1, 0] - J[0, 1]])
    return Q.astype(np.float32), np.linalg.norm(om, axis=0).astype(np.float32)

def upsample(vel, f):
    if f == 1: return vel
    from scipy.ndimage import zoom
    return np.stack([zoom(c, f, order=3, mode="reflect", prefilter=True) for c in vel])

def to_grid(pv, field, spacing=1.0):
    u, v, w = field
    Q, om = derived_fields(u, v, w, spacing)
    g = pv.ImageData(dimensions=u.shape, spacing=(spacing,)*3)
    for n, a in (("u",u),("v",v),("w",w),("Q",Q),("omega",om)):
        g.point_data[n] = np.asarray(a, dtype=np.float32).ravel(order="F")
    return g

def setup_pyvista():
    import pyvista as pv
    pv.OFF_SCREEN = True
    pv.global_theme.background = "white"
    pv.global_theme.font.color = "black"
    pv.global_theme.font.size = 11
    return pv

# ── reconstruction ───────────────────────────────────────────────────────────
try:
    from torch.nn.attention import SDPBackend, sdpa_kernel
    _sdpa = lambda: sdpa_kernel(
        [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.MATH])
except ImportError:
    import contextlib
    _sdpa = contextlib.nullcontext


@torch.no_grad()
def reconstruct(task, model, ds_by_field, device):
    """Encode+decode u,v,w independently; return (3,64,64,64) physical."""
    out = []
    with task.ema.average_parameters():
        for f in ("u", "v", "w"):
            s = ds_by_field[f]
            x = s["field_variables_in"].unsqueeze(0).to(device)
            mu = s["field_variables_in_mean"].unsqueeze(0).to(device)
            sd = s["field_variables_in_std"].unsqueeze(0).to(device)
            # sdpa_kernel, not just autocast: if SDPA rejects the shapes for both
            # fused kernels it silently falls back to MATH, which materialises the
            # full n x n score matrix (n = 32^3 = 32768 for the 2x model).
            with torch.autocast("cuda", torch.bfloat16, enabled=device.type == "cuda"), _sdpa():
                rec = model(x)[0]
            out.append(denormalize_tensor(rec.float(), mu, sd)[0, 0].cpu().numpy())
    return np.stack(out).astype(np.float32)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--member", type=int, default=None, help="default: first test-split member")
    ap.add_argument("--times", nargs="+", type=int, default=None, help="default: all")
    ap.add_argument("--upsample", type=int, default=4)
    ap.add_argument("--q-percentile", type=float, default=97.0)
    ap.add_argument("--size", type=int, default=620)
    ap.add_argument("--out", default="eval_out/recon_render")
    ap.add_argument("--no-vti", action="store_true")
    ap.add_argument("--data", default=str(CFG / "data_3d_ieu_shear.yaml"))
    ap.add_argument("--models", nargs="+", default=None,
                    help="NAME=CONFIG=CHECKPOINT triples; default = the IEU-Shear trio")
    args = ap.parse_args()

    models = MODELS
    if args.models:
        models = []
        for spec in args.models:
            name, cfg_p, ck = spec.split("=", 2)
            models.append((name, Path(cfg_p), Path(ck)))

    pv = setup_pyvista()
    acc = Accelerator(); device = acc.device
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    data_cfg = OmegaConf.load(args.data)
    means = {k: float(v) for k, v in dict(data_cfg.means).items()}
    stds  = {k: float(v) for k, v in dict(data_cfg.stds).items()}
    import h5py
    with h5py.File(str(data_cfg.path), "r", swmr=True) as h:
        n_mem, n_t = h["u"].shape[0], h["u"].shape[1]
        G = int(h["u"].shape[2])                 # cube edge, 64 for IEU / 32 for Taylor-Green
    # Honour the config's split mode: a contiguous-split dataset must be rendered
    # on ITS test members, not on a random draw that would silently overlap train.
    if str(getattr(data_cfg, "split_mode", "random")).lower() == "contiguous":
        _, _, test_m = _split_members_contiguous(n_mem, int(data_cfg.n_train_members))
    else:
        _, _, test_m = _split_members(n_mem, float(data_cfg.val_frac),
                                      float(data_cfg.test_frac), int(data_cfg.seed))
    member = args.member if args.member is not None else int(test_m[0])
    times = args.times if args.times is not None else list(range(n_t))
    print(f"[render] member {member} (test split), grid {G}^3, timesteps {times}, "
          f"upsample x{args.upsample}")

    # load all three tokenizers once
    tasks = []
    for name, cfg_p, ck in models:
        cfg = OmegaConf.load(cfg_p)
        t = SYSTEM_REGISTRY[cfg.system_class](cfg); t.prepare_model(acc)
        st = torch.load(ck / "pytorch_model.bin", map_location=device)
        acc.unwrap_model(t.model).load_state_dict(
            {k.removeprefix("module."): v for k, v in st.items()}, strict=True)
        t.ema.load_state_dict(torch.load(ck / "ema.pt", map_location=device))
        m = acc.unwrap_model(t.model); m.eval()
        bott = (G + sum(m.pad_d)) // m.total_factor
        tasks.append((name, t, m)); print(f"[load] {name:8s} bottleneck {bott}^3  ({ck.name})")

    for t_idx in times:
        dsf = {f: CEU3DPerFieldDataset(path=str(data_cfg.path), member_indices=[member],
                                       time_indices=[t_idx], fields=[f],
                                       means={f: means[f]}, stds={f: stds[f]})[0]
               for f in ("u", "v", "w")}
        fields = {"reference": np.stack(
            [dsf[f]["field_variables_out"][0].numpy() for f in ("u","v","w")]).astype(np.float32)}
        for name, task, model in tasks:
            fields[name] = reconstruct(task, model, dsf, device)
            torch.cuda.empty_cache()

        grids = {k: to_grid(pv, f) for k, f in fields.items()}          # native: statistics
        disp = (grids if args.upsample == 1 else                        # display only
                {k: to_grid(pv, upsample(f, args.upsample), spacing=1.0/args.upsample)
                 for k, f in fields.items()})

        ref = grids["reference"]
        level = float(np.percentile(ref.point_data["Q"], args.q_percentile))
        clim = (float(np.percentile(ref.point_data["u"], 2)),
                float(np.percentile(ref.point_data["u"], 98)))
        om_clim = (0.0, float(np.percentile(ref.point_data["omega"], 99.5)))
        # GenCFD-style panels render a raw VELOCITY COMPONENT. Transfer function
        # pinned to the reference for the same reason as the isolevel: per-panel
        # autoscaling would rescale away the amplitude error being judged.
        gv_clim = (float(np.percentile(ref.point_data["u"], 1)),
                   float(np.percentile(ref.point_data["u"], 99)))
        print(f"\n[t={t_idx}] Q isolevel {level:.4f} (p{args.q_percentile:g} of reference Q); "
              f"u range {clim[0]:.3f}..{clim[1]:.3f}; |omega| 0..{om_clim[1]:.3f}")
        for k, gr in grids.items():
            rel = (np.abs(fields[k]-fields['reference']).sum()/np.abs(fields['reference']).sum()*100
                   if k != "reference" else 0.0)
            print(f"   {k:12s} {100*float((gr.point_data['Q']>level).mean()):5.2f}% cells above isolevel"
                  + (f"   rel_l1={rel:5.2f}%" if k != "reference" else "   (reference)"))

        cols = list(fields); ncol = len(cols); g = (G, G, G)
        def render(kind, path):
            p = pv.Plotter(off_screen=True, shape=(1, ncol), border=False,
                           window_size=(args.size*ncol, args.size+40))
            for i, k in enumerate(cols):
                p.subplot(0, i); gr = disp[k]
                bar = dict(title={"iso": "u", "volume": "|omega|"}.get(kind, "u"), vertical=True,
                           position_x=0.86, position_y=0.22, width=0.05, height=0.56,
                           title_font_size=14, label_font_size=12, color="black")
                if kind == "iso":
                    iso = gr.contour(isosurfaces=[level], scalars="Q")
                    if iso.n_points:
                        p.add_mesh(iso, scalars="u", cmap="RdBu_r", clim=clim,
                                   smooth_shading=True, ambient=0.28, diffuse=0.85,
                                   specular=0.45, specular_power=18,
                                   show_scalar_bar=(i == 0), scalar_bar_args=bar)
                    else:
                        p.add_text("no cells above isolevel", position="lower_left", font_size=8)
                elif kind == "volume":
                    vol = p.add_volume(gr, scalars="omega", cmap="turbo",
                                       opacity="sigmoid_5", shade=True, clim=om_clim,
                                       show_scalar_bar=(i == 0), scalar_bar_args=bar)
                    vol.prop.interpolation_type = "linear"
                else:
                    # GenCFD's gen_gt_plotter_3d recipe, panel for panel: add_volume
                    # on a raw velocity component, shaded, viridis, sigmoid opacity.
                    # Sigmoid is GenCFD's own setting for "3D Cylindrical Shear
                    # Flow", which is exactly this dataset - not a taste call.
                    vol = p.add_volume(gr, scalars="u", cmap="viridis",
                                       opacity="sigmoid", shade=True, clim=gv_clim,
                                       show_scalar_bar=(i == 0), scalar_bar_args=bar)
                    vol.prop.interpolation_type = "linear"
                p.add_text(f"{k}  t={t_idx}", position="upper_edge", font_size=9)
                p.add_mesh(gr.outline(), color="#999999", line_width=1)
            p.link_views()
            # Focal point is the box CENTRE. The display grid spans 0..~64 in
            # physical units (256 cells at spacing 1/4), so the centre is ~32 --
            # using (64,64,64) puts the focus on a far corner and shrinks the
            # subject. Offset direction follows render_3d.py; zoom fills the panel.
            c = g[0] / 2.0
            # Set the VIEW DIRECTION from render_3d.py, then let reset_camera fit
            # the distance to the actual bounds: hardcoding a distance depends on
            # the grid size and the display spacing, and got this wrong twice
            # (too far with focal at a corner, then too close with a fixed zoom).
            p.camera_position = [(c + 2.4*c, c - 2.1*c, c + 1.7*c), (c, c, c), (0, 0, 1)]
            p.reset_camera()
            p.camera.zoom(1.05)
            p.screenshot(str(path)); p.close(); print(f"   wrote {path}")

        render("iso",    out / f"q_isosurface_t{t_idx}_m{member}.png")
        render("volume", out / f"vorticity_volume_t{t_idx}_m{member}.png")
        render("gencfd", out / f"velocity_volume_u_t{t_idx}_m{member}.png")

        # ── 2D mid-plane slices of u (+ error maps), reference-pinned scale ──
        mid = G // 2
        fig, ax = plt.subplots(2, ncol, figsize=(3.4*ncol, 7.0), squeeze=False)
        uref = fields["reference"][0][mid]
        vmax = float(np.abs(uref).max())
        emax = max(float(np.abs(fields[k][0][mid]-uref).max()) for k in cols if k != "reference")
        for i, k in enumerate(cols):
            im = ax[0][i].imshow(fields[k][0][mid], cmap="RdBu_r", vmin=-vmax, vmax=vmax)
            ax[0][i].set_title(f"{k}" + ("" if k=="reference" else ""), fontsize=12)
            fig.colorbar(im, ax=ax[0][i], fraction=0.046, pad=0.04)
            if k == "reference":
                ax[1][i].axis("off")
            else:
                e = np.abs(fields[k][0][mid]-uref)
                im2 = ax[1][i].imshow(e, cmap="magma", vmin=0, vmax=emax)
                ax[1][i].set_title(f"|error|  mean {e.mean():.4f}", fontsize=10)
                fig.colorbar(im2, ax=ax[1][i], fraction=0.046, pad=0.04)
            for r in (0, 1):
                ax[r][i].set_xticks([]); ax[r][i].set_yticks([])
        fig.suptitle(f"u, mid-plane slice (z={mid}) - member {member}, t={t_idx} "
                     f"(shared colour scale from reference)", fontsize=13)
        fig.tight_layout()
        fp = out / f"u_slice_t{t_idx}_m{member}.png"
        fig.savefig(fp, dpi=125); plt.close(fig); print(f"   wrote {fp}")

        if not args.no_vti:
            vd = out / "vti"; vd.mkdir(exist_ok=True)
            for k, gr in grids.items():
                gr.save(vd / f"{k.replace('^','').replace(' ','_')}_t{t_idx}_m{member}.vti")
        del grids, disp
    print("\nDONE")

if __name__ == "__main__":
    raise SystemExit(main())
