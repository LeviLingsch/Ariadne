#!/usr/bin/env python
"""Where do the conv tokenizer and the encoder-context tokenizer err? Error-field renders of kinetic energy and
vorticity, on the samples of the encoder-context comparison quadlooks.

Models (same tokens/field and same bits/token within a dataset):
  shear  IEU_3D_CylindricalShearFlowLowRes 64^3   conv 2x (quant)   vs  encctx1e4 (CtxDec_shear_p2_encctx_lr1e4)
         32,768 tokens/field x 23.08 bits
  tg     IEU_3D_TaylorGreenN32T50 32^3            conv tg16 (quant) vs  encctx (CtxDec_tg_p2_encctx)
         4,096 tokens/field x 17.61 bits
Reconstruction REUSES the existing code, exactly as render_quadlook_gnn.py builds its columns:
  conv    scripts/eval_patch_gnn_ae.py::load_conv + conv_recon(continuous=False)   (quantized path)
  encctx  scripts/eval_context_decoder_3d.py::make_column  (ctxdec3d column: whole-volume encoder-context tokens,
          encctx_carve on the whole-volume leaf graph, then the context decode)
  z-score in with the data config (mean, std + 1e-6) per field, de-normalise out; u, v, w each a separate volume.
Quantities are those of render_quadlook_gnn.py / render_recons_3d.py:
  KE = 0.5 |u|^2;  vorticity from render_recons_3d.derived_fields' gradient (np.gradient, edge_order=2, spacing 1 on
  the native grid; spacing 0.5 on the x2 cubic display upsample of the volume renders, as in the quadlook).
  derived_fields returns only |omega|, so vorticity_vec() below repeats its Jacobian/curl lines to keep the VECTOR,
  and every call is checked against derived_fields' |omega| (printed).
Errors: |KE_rec - KE_true| and |omega_rec - omega_true| (magnitude of the vorticity-vector error).

Edge stencil (a property of the quadlook convention, kept on purpose): np.gradient uses one-sided second-order
differences on the outermost planes, which roughly double |d omega| there (noise gain of (-3,4,-1)/2 vs (-1,0,1)/2).
The dark top layer of the omega-error volumes and the dark x = 0 / N-1 columns in the shear slices are mostly this.
The Taylor-Green domain is periodic, so the per-plane panels of the stats figure also show the error with a periodic
central stencil (periodic_vorticity_vec), which has no edge planes; that stencil is used for nothing else.

Spectra: periodic FFT of the raw volume, NO window (the TG data is periodic; the shear y/z faces are quiescent and
its x-wrap is mild, so the assumption is defensible but the lowest-k shear ratios depend on it; the Hann-windowed
conv/encctx ratio is drawn alongside as a check). ALL integer shells are kept, up to round(sqrt(3) N/2): shells
beyond N/2 are partial (cube corners) but carry ~25-50% of the error energy, so band shares are Parseval-complete.

Stages
  recon   (GPU) reconstruct the samples with both models, save npz (truth / conv / encctx, u,v,w physical units),
          print per-field rel-L1 and the sanity check against the quadlook titles/logs.
  render  (CPU ok) for every npz: A volume renders, B mid-z / quarter-z / mid-x slices, C statistics (spectra, per-band
          ratios and cumulative error energy, |omega|-conditioned error, per-plane error along x/y/z);
          prints the tables.
  all     both.

  python scripts/render_error_fields_3d.py --stage all --out renders/error_fields_3d
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.render_recons_3d import derived_fields, upsample        # noqa: E402

AE = "/path/to/home/ariadne/AE"
CFG = ROOT / "ariadne" / "configs"
FIELDS = ("u", "v", "w")
DATASETS = {
    "shear": dict(data=CFG / "data_3d_ieu_shear.yaml", name="IEU 3D cylindrical shear 64^3",
                  conv=("conv 2x (quant)", CFG / "model_ae_phaedra_3d_2x_ieushear.yaml",
                        f"{AE}/Phaedra_IEUShear_2x/checkpoints/ariadne_IEUShear_2x_79750"),
                  enc=("encctx1e4", f"{AE}/CtxDec_shear_p2_encctx_lr1e4/ckpt.pt")),
    "tg": dict(data=CFG / "data_3d_taylorgreen.yaml", name="IEU 3D Taylor-Green 32^3",
               conv=("conv tg16 (quant)", CFG / "model_ae_phaedra_3d_tg_16cubed.yaml",
                     f"{AE}/Phaedra_TG_16cubed/checkpoints/ariadne_TG_16cubed_79750"),
               enc=("encctx", f"{AE}/CtxDec_tg_p2_encctx/ckpt.pt")),
}
SAMPLES = [("shear", 3577, 4), ("tg", 9820, 50), ("tg", 9820, 20)]
# per-field rel-L1 (u, v, w) % of the existing quadlooks: the log line (render_quadlook_gnn prints .2f) and the PNG
# title string (.1f, "u/v/w ... mean ..."). The title is compared as a string: re-rounding the 2-decimal log value
# is not the same (11.25 -> "11.2", while the title of the unrounded 11.25x reads 11.3).
SANITY = {
    ("shear", 3577, 4): dict(src="ctxdec3d_encctx_CtxDec3D_encctx_compare_lr1e4_shear_15511994.out / "
                                 "renders/context_decoder/CtxDec3D_encctx_compare_lr1e4_shear/quadlook_encctx3d_shear_t4_m3577.png",
                             conv=((3.87, 10.28, 11.25), "3.9/10.3/11.3 mean 8.5"),
                             encctx=((3.16, 8.45, 9.23), "3.2/8.5/9.2 mean 6.9")),
    ("tg", 9820, 50): dict(src="ctxdec3d_encctx_CtxDec3D_encctx_compare4_tg_15506766.out / "
                               "renders/context_decoder/CtxDec3D_encctx_compare4_tg/quadlook_encctx3d_tg_t50_m9820.png",
                           conv=((31.15, 31.13, 38.76), "31.1/31.1/38.8 mean 33.7"),
                           encctx=((22.91, 22.85, 29.46), "22.9/22.9/29.5 mean 25.1")),
}
METHODS = ("conv", "encctx")
# categorical slots 2 (orange) and 1 (blue) of the dataviz reference palette; truth in neutral ink. Orange = conv and
# blue = encctx on purpose: the difference maps (RdBu_r) are red where conv is worse and blue where encctx is worse.
COL = {"conv": "#eb6834", "encctx": "#2a78d6", "truth": "#52514e"}
ERR_CMAP = "magma_r"
DIFF_CMAP = "RdBu_r"


def npz_path(out, ds, m, t):
    return Path(out) / "npz" / f"recon_{ds}_m{m}_t{t}.npz"


# ──────────────────────────────────────────────────────────────────────────────
# stage 1: reconstructions (GPU)
# ──────────────────────────────────────────────────────────────────────────────
def stage_recon(args):
    import h5py
    import torch
    from omegaconf import OmegaConf
    from scripts.eval_patch_gnn_ae import conv_recon, load_conv
    from scripts.eval_context_decoder_3d import is_encctx, load_ctx, make_column
    from scripts.zeroshot_slice2d import token_counter
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[recon] device {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else ""), flush=True)
    (Path(args.out) / "npz").mkdir(parents=True, exist_ok=True)
    for ds in dict.fromkeys(s[0] for s in SAMPLES):
        D = DATASETS[ds]
        d = OmegaConf.load(D["data"])
        conv_label, conv_cfg, conv_ck = D["conv"]
        enc_label, enc_ck = D["enc"]
        task, cm = load_conv(str(conv_cfg), conv_ck, dev)
        cnt = token_counter(cm)
        conv_bits = math.log2(int(cm.quantizer.codebook_size)) + math.log2(int(cm.approximate_continuous.codebook_size))
        enc_fn, enc_ntok = make_column([enc_label, "ctxdec3d", enc_ck], dev)
        _, em, info = load_ctx(enc_label, dev, path=enc_ck)            # only for bits / sanity of the model kind
        if not is_encctx(em):
            raise SystemExit(f"{enc_ck} is not an encoder-context checkpoint")
        enc_bits = float(em.tok.bits_per_site)
        print(f"[{ds}] conv  {conv_label}: {conv_ck}\n       FSQ {int(cm.quantizer.codebook_size)} x amplitude "
              f"{int(cm.approximate_continuous.codebook_size)} -> {conv_bits:.2f} bits/token")
        print(f"[{ds}] encctx {enc_label}: {enc_ck} (step {info['step']}, {info['enc_ctx']['n_layers']} encoder-context "
              f"hops, overlap {info['overlap']}, knn {info['knn']})\n       FSQ {list(em.tok.fsq_L)} x {int(em.tok.amp_L)} -> "
              f"{enc_bits:.2f} bits/token", flush=True)
        del em
        with h5py.File(str(d.path), "r", swmr=True) as h:
            for ds_, mem, t in SAMPLES:
                if ds_ != ds:
                    continue
                truth = np.stack([h[f][mem, t].astype(np.float32) for f in FIELDS])
                rec = {"conv": [], "encctx": []}
                for i, f in enumerate(FIELDS):
                    mu, sd = float(d.means[f]), float(d.stds[f]) + 1e-6
                    vn = ((truth[i] - mu) / sd).astype(np.float32)
                    rec["conv"].append(conv_recon(task, cm, vn, dev, continuous=False) * sd + mu)
                    rec["encctx"].append(enc_fn(vn) * sd + mu)
                rec = {k: np.stack(v).astype(np.float32) for k, v in rec.items()}
                ntok = {"conv": int(cnt["n"]), "encctx": int(enc_ntok(truth.shape[1:]))}
                if ntok["conv"] != ntok["encctx"]:
                    raise SystemExit(f"token counts differ: {ntok}")
                rel = {k: [100 * np.abs(rec[k][i] - truth[i]).sum() / np.abs(truth[i]).sum() for i in range(3)]
                       for k in METHODS}
                for k in METHODS:
                    print(f"  {ds} m{mem} t={t:<3} {k:7s} rel-L1 u/v/w {rel[k][0]:6.2f} {rel[k][1]:6.2f} {rel[k][2]:6.2f}"
                          f"  mean {np.mean(rel[k]):6.2f}   {ntok[k]:,} tok/field", flush=True)
                p = npz_path(args.out, ds, mem, t)
                np.savez_compressed(p, truth=truth, conv=rec["conv"], encctx=rec["encctx"], dataset=ds, name=D["name"],
                                    member=mem, t=t, labels=np.array([conv_label, enc_label]),
                                    ntok=np.array([ntok["conv"], ntok["encctx"]]), bits=np.array([conv_bits, enc_bits]),
                                    ckpts=np.array([f"{conv_cfg}={conv_ck}", enc_ck]))
                print(f"  wrote {p}")
        del task, cm, enc_fn
        if dev.type == "cuda":
            torch.cuda.empty_cache()


# ──────────────────────────────────────────────────────────────────────────────
# derived quantities
# ──────────────────────────────────────────────────────────────────────────────
def vorticity_vec(u, v, w, spacing=1.0):
    """The vorticity VECTOR, by render_recons_3d.derived_fields' own lines (same Jacobian, same curl, float32);
    derived_fields itself returns only its norm."""
    J = np.empty((3, 3) + u.shape, dtype=np.float32)
    for i, f in enumerate((u, v, w)):
        J[i, 0], J[i, 1], J[i, 2] = np.gradient(f, spacing, edge_order=2)
    return np.stack([J[2, 1] - J[1, 2], J[0, 2] - J[2, 0], J[1, 0] - J[0, 1]])


def checked_vorticity(vel, spacing, checks, tag):
    om = vorticity_vec(*vel, spacing=spacing)
    ref = derived_fields(*vel, spacing=spacing)[1]
    diff = float(np.abs(np.linalg.norm(om, axis=0) - ref).max())
    checks.append((tag, diff, float(ref.max())))
    if diff > 1e-5 * max(1.0, float(ref.max())):
        raise SystemExit(f"vorticity_vec disagrees with derived_fields on {tag}: max|diff| {diff}")
    return om


def ke(vel):
    return (0.5 * (vel[0] ** 2 + vel[1] ** 2 + vel[2] ** 2)).astype(np.float32)


def shell_spectrum(vec, window=None):
    """E(k) = 0.5 sum_{shell round|k| = k} sum_i |hat v_i|^2 with hat v = fftn / N^3 (sum_k E = 0.5 <|v|^2>).
    Integer wavenumbers as eval_patch_gnn_ae.top_band_coherence (fftfreq * N).
    PERIODIC FFT with NO window (window=None): the volume is treated as one period. window="hann" multiplies every
    component by a separable np.hanning(N) taper first (only as a check of how much the low-k values depend on the
    boundary treatment). ALL shells are returned, 0 .. round(sqrt(3) N/2); shells k > N/2 are partial (cube corners),
    so sum(E) is the full Parseval energy and band shares are complete."""
    N = vec.shape[-1]
    k = np.fft.fftfreq(N) * N
    KX, KY, KZ = np.meshgrid(k, k, k, indexing="ij")
    shell = np.rint(np.sqrt(KX ** 2 + KY ** 2 + KZ ** 2)).astype(np.int64).ravel()
    W = 1.0
    if window == "hann":
        w1 = np.hanning(N)
        W = w1[:, None, None] * w1[None, :, None] * w1[None, None, :]
    elif window is not None:
        raise ValueError(window)
    P = sum(np.abs(np.fft.fftn(c.astype(np.float64) * W) / N ** 3) ** 2 for c in vec).ravel()
    E = 0.5 * np.bincount(shell, weights=P)
    return np.arange(len(E)), E


def spectral_bands(N):
    """Wavenumber bands (inclusive): up to N/16, N/8, the token-grid Nyquist N/4, the grid Nyquist N/2, and the partial
    corner shells beyond N/2 (both tokenizers put one token per 2^3 voxels, so the token grid is N/2 per side)."""
    kmax = int(np.rint(np.sqrt(3) * N / 2))
    e = [0, N // 16, N // 8, N // 4, N // 2, kmax]
    names = ["", "", "", " (to token Nyquist)", " (to grid Nyquist)", " (corner shells)"]
    return [(e[i] + 1, e[i + 1], f"k {e[i] + 1}-{e[i + 1]}{names[i + 1]}") for i in range(len(e) - 1)]


def periodic_vorticity_vec(u, v, w):
    """Vorticity with PERIODIC second-order central differences (spacing 1). Only for the per-plane diagnostic of the
    stats figure, to separate np.gradient's one-sided edge planes from the flow; everything else uses vorticity_vec."""
    def d(f, a):
        return (np.roll(f, -1, a) - np.roll(f, 1, a)) * 0.5
    return np.stack([d(w, 1) - d(v, 2), d(u, 2) - d(w, 0), d(v, 0) - d(u, 1)]).astype(np.float32)


def face_interior(e, ref, ax):
    """(sum e / sum ref) on the two outermost planes along ax, over the same on the interior planes."""
    N = e.shape[ax]
    f, i = [0, N - 1], list(range(1, N - 1))
    return float((np.take(e, f, axis=ax).sum() / np.take(ref, f, axis=ax).sum())
                 / (np.take(e, i, axis=ax).sum() / np.take(ref, i, axis=ax).sum()))


def analyse(S):
    """Native-grid statistics of one sample (spacing 1, as the quadlook's printed numbers)."""
    truth = S["truth"]
    checks = []
    om_t = checked_vorticity(truth, 1.0, checks, "truth native")
    omn_t = np.linalg.norm(om_t, axis=0)
    ke_t = ke(truth)
    k, E_t = shell_spectrum(truth)
    N = truth.shape[-1]
    omp_t = periodic_vorticity_vec(*truth)
    ompn_t = np.linalg.norm(omp_t, axis=0)
    R = dict(ke_t=ke_t, omn_t=omn_t, om_t=om_t, k=k, E_t=E_t, checks=checks, m={}, N=N, bands=spectral_bands(N),
             plane_truth_om_per=ompn_t.mean(axis=(0, 1)))
    nb = 20
    qs = np.quantile(omn_t, np.linspace(0, 1, nb + 1))
    b = np.clip(np.searchsorted(qs, omn_t.ravel(), side="right") - 1, 0, nb - 1)
    top10 = omn_t >= np.quantile(omn_t, 0.9)
    ke_top10 = ke_t >= np.quantile(ke_t, 0.9)
    R["cond_x"] = 100 * (np.arange(nb) + 0.5) / nb
    R["cond_truth"] = np.bincount(b, weights=omn_t.ravel(), minlength=nb) / np.bincount(b, minlength=nb)
    for mth in METHODS:
        rec = S[mth]
        om_r = checked_vorticity(rec, 1.0, checks, f"{mth} native")
        e_om = np.linalg.norm(om_r - om_t, axis=0)
        e_ke = np.abs(ke(rec) - ke_t)
        per = [100 * np.abs(rec[i] - truth[i]).sum() / np.abs(truth[i]).sum() for i in range(3)]   # as the quadlook
        _, E_e = shell_spectrum(rec - truth)
        _, E_hann = shell_spectrum(rec - truth, window="hann")
        e_omp = np.linalg.norm(periodic_vorticity_vec(*rec) - omp_t, axis=0)
        e_vel = np.linalg.norm(rec - truth, axis=0)
        other = {0: (1, 2), 1: (0, 2), 2: (0, 1)}
        R["m"][mth] = dict(
            E_hann=E_hann,
            band_E=np.array([E_e[lo:hi + 1].sum() for lo, hi, _ in R["bands"]]),
            # plane means along axis a (0 = x, 1 = y, 2 = z): quadlook stencil, periodic stencil, velocity error
            plane_om={a: e_om.mean(axis=other[a]) for a in range(3)},
            plane_omp={a: e_omp.mean(axis=other[a]) for a in range(3)},
            plane_vel={a: e_vel.mean(axis=other[a]) for a in range(3)},
            face_int={f"{'xyz'[a]} {st}": face_interior(ee, rr, a) for a in (0, 2)
                      for st, ee, rr in (("np.gradient", e_om, omn_t), ("periodic", e_omp, ompn_t))},
            face_mean={f"{'xyz'[a]} {st}": (float(np.take(ee, [0, N - 1], axis=a).mean()),
                                            float(np.take(ee, list(range(1, N - 1)), axis=a).mean()))
                       for a in (0, 2) for st, ee in (("np.gradient", e_om), ("periodic", e_omp))},
            per=per, mean=float(np.mean(per)),
            pooled=100 * float(np.abs(rec - truth).sum() / np.abs(truth).sum()),
            ke_rel=100 * float(e_ke.astype(np.float64).sum() / ke_t.astype(np.float64).sum()),
            om_rel2=100 * float(np.sqrt((e_om.astype(np.float64) ** 2).sum() / (omn_t.astype(np.float64) ** 2).sum())),
            om_top10=100 * float(e_om[top10].sum() / e_om.sum()),
            ke_top10=100 * float(e_ke[ke_top10].sum() / e_ke.sum()),
            E_e=E_e, e_om=e_om, e_ke=e_ke,
            cond=np.bincount(b, weights=e_om.ravel(), minlength=nb) / np.bincount(b, minlength=nb))
    # spectral bands: each method's share of its own error energy, conv/encctx band ratio, share of the net reduction
    Bc, Be = R["m"]["conv"]["band_E"], R["m"]["encctx"]["band_E"]
    R["band"] = dict(share={m: 100 * R["m"][m]["band_E"] / R["m"][m]["band_E"].sum() for m in METHODS},
                     ratio=Bc / Be, red=100 * (Bc - Be) / (Bc.sum() - Be.sum()))
    R["cond_ratio"] = R["m"]["encctx"]["cond"] / R["m"]["conv"]["cond"]
    return R


# ──────────────────────────────────────────────────────────────────────────────
# stage 2: figures
# ──────────────────────────────────────────────────────────────────────────────
def load_sample(p):
    z = np.load(p, allow_pickle=False)
    S = {k: z[k] for k in ("truth", "conv", "encctx")}
    S.update(ds=str(z["dataset"]), name=str(z["name"]), member=int(z["member"]), t=int(z["t"]),
             labels=[str(x) for x in z["labels"]], ntok=[int(x) for x in z["ntok"]], bits=[float(x) for x in z["bits"]])
    if S["ntok"][0] != S["ntok"][1] or abs(S["bits"][0] - S["bits"][1]) > 5e-3:
        raise SystemExit(f"{p}: tokens {S['ntok']} / bits {S['bits']} differ between the methods")
    return S


def budget(S):
    return f"{S['ntok'][0]:,} tokens/field at {S['bits'][0]:.2f} bits/token (both methods)"


def headline(S):
    return f"{S['name']}, member {S['member']}, t={S['t']}: {S['labels'][0]} vs encoder-context {S['labels'][1]}"


def sym_opacity(n=256):
    """sigmoid_5 mirrored about the centre of the colour range: transparent at 0 difference, opaque at both ends."""
    import pyvista as pv
    half = np.asarray(pv.opacity_transfer_function("sigmoid_5", n // 2), dtype=float)
    return np.concatenate([half[::-1], half])


def render_panel(pv, arr, spacing, cmap, clim, opacity, size):
    from scripts.render_quadlook_gnn import frame_camera
    g = pv.ImageData(dimensions=arr.shape, spacing=(spacing,) * 3)
    g.point_data["s"] = np.asarray(arr, dtype=np.float32).ravel(order="F")
    pl = pv.Plotter(off_screen=True, window_size=(size, size), border=False)
    vv = pl.add_volume(g, scalars="s", cmap=cmap, opacity=opacity, shade=True, clim=clim, show_scalar_bar=False)
    vv.prop.interpolation_type = "linear"
    pl.add_mesh(g.outline(), color="#999999", line_width=1)
    cam = frame_camera(g)
    pl.camera_position = cam
    img = pl.screenshot(return_img=True)
    pl.close()
    return img, cam


def fig_volumes(S, R, out, size):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize, TwoSlopeNorm
    from matplotlib.cm import ScalarMappable
    import pyvista as pv
    pv.OFF_SCREEN = True
    pv.global_theme.background = "white"
    # display grid exactly as render_quadlook_gnn: cubic x2 upsample of the velocity, spacing 0.5, derived on it
    up = {k: upsample(S[k], 2) for k in ("truth",) + METHODS}
    chk = []
    om = {k: checked_vorticity(v, 0.5, chk, f"{k} display") for k, v in up.items()}
    R["checks"] += chk
    rows = []
    ke_t = ke(up["truth"])
    e = {m: np.abs(ke(up[m]) - ke_t) for m in METHODS}
    rows.append(("kinetic energy  0.5|u|^2", "KE", ke_t, e, "|KE_rec - KE_true|"))
    omn_t = np.linalg.norm(om["truth"], axis=0)
    e = {m: np.linalg.norm(om[m] - om["truth"], axis=0) for m in METHODS}
    rows.append(("vorticity  |omega|", "|omega|", omn_t, e, "|omega_rec - omega_true| (vector error)"))
    # on this x2 display grid np.gradient's one-sided stencil touches only the outermost display plane (half a native
    # voxel): its boost = outermost-plane mean / next-plane mean, averaged over the 6 faces and both methods
    D = e["conv"].shape[0]
    boost = float(np.mean([np.take(e[m], o, axis=a).mean() / np.take(e[m], n, axis=a).mean() for m in METHODS
                           for a in range(3) for o, n in ((0, 1), (D - 1, D - 2))]))
    sym = sym_opacity()
    imgs, lims, cams = [], [], []
    for title, short, tv, e, elab in rows:
        tl = (0.0, float(np.percentile(tv, 99.5)))                        # truth-based, as the quadlook
        el = (0.0, float(np.percentile(np.concatenate([e["conv"].ravel(), e["encctx"].ravel()]), 99.0)))
        diff = e["conv"] - e["encctx"]
        dl = float(np.percentile(np.abs(diff), 99.0))
        row = []
        for arr, cmap, clim, opa in ((tv, "turbo", tl, "sigmoid_5"), (e["conv"], ERR_CMAP, el, "sigmoid_5"),
                                     (e["encctx"], ERR_CMAP, el, "sigmoid_5"), (diff, DIFF_CMAP, (-dl, dl), sym)):
            img, cam = render_panel(pv, arr, 0.5, cmap, clim, opa, size)
            row.append(img); cams.append(cam)
        imgs.append(row)
        lims.append((tl, el, dl, float(diff.mean()), float((diff > 0).mean())))
    if any(c != cams[0] for c in cams):
        raise SystemExit("volume panels were rendered with different cameras")
    # crop every panel to the SAME box (union of non-white pixels) so framing stays identical
    allimg = np.stack([im for row in imgs for im in row])
    nonwhite = (allimg < 250).any(axis=(0, 3))
    ys, xs = np.where(nonwhite)
    pad = 6
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, allimg.shape[1])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, allimg.shape[2])
    M = R["m"]
    fig, axs = plt.subplots(2, 4, figsize=(17.5, 9.6), layout="constrained")
    L0, L1 = S["labels"]
    for r, (title, short, tv, e, elab) in enumerate(rows):
        tl, el, dl, dmean, dpos = lims[r]
        if short == "KE":
            nums = {m: f"rel-L1 KE {M[m]['ke_rel']:.1f}%" for m in METHODS}
        else:
            nums = {m: f"rel-L2 omega {M[m]['om_rel2']:.1f}%" for m in METHODS}
        heads = [f"truth {short}\ncolour 0..p99.5 of truth = {tl[1]:.3g}",
                 f"{L0}: {elab}\n{nums['conv']}   (colour shared with encctx)",
                 f"{L1}: {elab}\n{nums['encctx']}   (colour shared with conv)",
                 f"conv error - encctx error\nred: conv worse, blue: encctx worse ({100 * dpos:.0f}% of voxels red)"]
        for c in range(4):
            a = axs[r, c]
            a.imshow(imgs[r][c][y0:y1, x0:x1], interpolation="lanczos")
            a.set_xticks([]); a.set_yticks([])
            for s in a.spines.values():
                s.set_visible(False)
            a.set_title(heads[c], fontsize=9.5)
        axs[r, 0].set_ylabel(title, fontsize=11)
        cb = fig.colorbar(ScalarMappable(Normalize(*tl), "turbo"), ax=axs[r, 0], fraction=0.05, pad=0.01, shrink=0.8)
        cb.set_label(f"truth {short}", fontsize=8); cb.ax.tick_params(labelsize=7)
        cb = fig.colorbar(ScalarMappable(Normalize(*el), ERR_CMAP), ax=[axs[r, 1], axs[r, 2]], fraction=0.03, pad=0.01,
                          shrink=0.8)
        cb.set_label(f"{elab.split(' (')[0]}\nONE scale, 0..p99 of both = {el[1]:.3g}", fontsize=8)
        cb.ax.tick_params(labelsize=7)
        cb = fig.colorbar(ScalarMappable(TwoSlopeNorm(0.0, -dl, dl), DIFF_CMAP), ax=axs[r, 3], fraction=0.05, pad=0.01,
                          shrink=0.8)
        cb.set_label(f"conv err - encctx err  (+-p99 = {dl:.3g})\nred (+): conv worse  |  blue (-): encctx worse", fontsize=8)
        cb.ax.tick_params(labelsize=7)
    per = {m: "/".join(f"{x:.1f}" for x in M[m]["per"]) for m in METHODS}
    fig.suptitle(f"{headline(S)}; {budget(S)}\n"
                 f"rel-L1 u/v/w: {L0} {per['conv']}% (mean {M['conv']['mean']:.1f}%),  {L1} {per['encctx']}% "
                 f"(mean {M['encctx']['mean']:.1f}%).  Volume renders: x2 cubic display upsample, quadlook camera and "
                 f"sigmoid_5 opacity (mirrored for the difference)\n"
                 f"note: |omega| uses the quadlook's np.gradient; on this x2 display grid its one-sided edge stencil only "
                 f"touches the outermost display plane, raising |d omega| there x{boost:.2f} over the next plane\n("
                 + ("the dark top face is mostly flow: it lies on a high-|omega| Taylor-Green plane, z = 0 = N in the "
                    "periodic domain, like the mid-height band)" if S["ds"] == "tg" else
                    "it adds to the error on the x = max face, where the jet crosses the boundary)"),
                 fontsize=11)
    p = Path(out) / f"volumes_{S['ds']}_m{S['member']}_t{S['t']}.png"
    fig.savefig(p, dpi=130); plt.close(fig)
    print(f"  wrote {p}")
    return dict(ke=lims[0], omega=lims[1], camera=[list(map(float, v)) for v in cams[0]], display_edge_boost=boost)


def fig_slices(S, R, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    N = S["truth"].shape[-1]
    mid = N // 2
    # x = axis 0, y = 1, z = 2 (pyvista / curl). z = N/4 added because on Taylor-Green the mid-z plane is one of the
    # high-|omega| planes (z ~ 0, N/2) where the two tokenizers nearly tie at t=50; z = N/4 lies between them.
    planes = [("z", 2, mid, "x right, y up"), ("z", 2, N // 4, "x right, y up"), ("x", 0, mid, "y right, z up")]
    quants = [("KE", "kinetic energy 0.5|u|^2", R["ke_t"], {m: R["m"][m]["e_ke"] for m in METHODS}, "|dKE|"),
              ("|omega|", "vorticity |omega|", R["omn_t"], {m: R["m"][m]["e_om"] for m in METHODS},
               "|d omega| (vector)")]
    fig, axs = plt.subplots(2 * len(planes), 4, figsize=(15.5, 23.4), layout="constrained")
    L0, L1 = S["labels"]
    lims = {}
    for qi, (short, long_, tv, e, elab) in enumerate(quants):
        tsl = [tv.take(ix, axis=ax) for _, ax, ix, _ in planes]
        esl = {m: [e[m].take(ix, axis=ax) for _, ax, ix, _ in planes] for m in METHODS}
        dsl = [esl["conv"][i] - esl["encctx"][i] for i in range(len(planes))]
        tl = float(np.percentile(np.concatenate([x.ravel() for x in tsl]), 99.5))
        el = float(np.percentile(np.concatenate([x.ravel() for m in METHODS for x in esl[m]]), 99.5))
        dl = float(np.percentile(np.abs(np.concatenate([x.ravel() for x in dsl])), 99.5))
        lims[short] = (tl, el, dl)
        for pi, (pn, ax, ix, orient) in enumerate(planes):
            r = pi * 2 + qi
            T = tsl[pi]
            panels = [(f"truth {short}", T, "turbo", dict(vmin=0, vmax=tl))]
            for m, lab in zip(METHODS, (L0, L1)):
                E = esl[m][pi]
                panels.append((f"{lab}: {elab}\nslice mean {E.mean():.3g}  (slice sum|err| / sum truth "
                               f"{100 * E.sum() / np.abs(T).sum():.1f}%)", E, ERR_CMAP, dict(vmin=0, vmax=el)))
            D = dsl[pi]
            panels.append((f"conv err - encctx err\nred: conv worse ({100 * (D > 0).mean():.0f}%), blue: encctx worse",
                           D, DIFF_CMAP, dict(norm=TwoSlopeNorm(0.0, -dl, dl))))
            hs = []
            for j, (tt, im, cm, kw) in enumerate(panels):
                a = axs[r, j]
                hs.append(a.imshow(im.T, origin="lower", cmap=cm, interpolation="nearest", **kw))
                a.set_title(tt, fontsize=8.5)
                a.set_xticks([]); a.set_yticks([])
            where = ""
            if S["ds"] == "tg" and pn == "z":
                where = "\n(a high-|omega| plane)" if ix == mid else "\n(between the high-|omega| planes)"
            axs[r, 0].set_ylabel(f"{long_}\n{pn} = {ix} plane ({orient}){where}", fontsize=9.5)
            cb = fig.colorbar(hs[0], ax=axs[r, 0], fraction=0.046, pad=0.02); cb.ax.tick_params(labelsize=7)
            cb = fig.colorbar(hs[1], ax=[axs[r, 1], axs[r, 2]], fraction=0.03, pad=0.02)
            cb.set_label(f"{elab}: one scale, 0..{el:.3g}", fontsize=8); cb.ax.tick_params(labelsize=7)
            cb = fig.colorbar(hs[3], ax=axs[r, 3], fraction=0.046, pad=0.02)
            cb.set_label("+ red: conv worse / - blue: encctx worse", fontsize=8); cb.ax.tick_params(labelsize=7)
    M = R["m"]
    nb = [M[m]["face_mean"][f"{a} np.gradient"][0] / M[m]["face_mean"][f"{a} periodic"][0] for m in METHODS
          for a in "xz"]
    fig.suptitle(f"{headline(S)}; {budget(S)}\n"
                 f"slices z = {mid}, z = {N // 4}, x = {mid}, native grid. Colour limits per quantity, shared by all planes: "
                 f"truth 0..p99.5 of the truth; the two error columns ONE scale (0..p99.5 over both methods); difference "
                 f"+-p99.5.\n|omega| by the quadlook's np.gradient: the outermost rows/columns use one-sided differences, which "
                 f"raise |d omega| there {min(nb):.1f}-{max(nb):.1f}x over a periodic central stencil (x/z faces, both "
                 f"methods)"
                 + (";\nthe Taylor-Green domain is periodic, so those edge rows/columns are a stencil effect, not a boundary.\n"
                    if S["ds"] == "tg" else
                    ";\nthe dark x = 0 / N-1 columns are error where the jet crosses the boundary, amplified by that "
                    "stencil.\n")
                 + 
                 f"whole volume: rel-L1 KE {L0} {M['conv']['ke_rel']:.1f}% vs {L1} {M['encctx']['ke_rel']:.1f}%;  "
                 f"rel-L2 omega {L0} {M['conv']['om_rel2']:.1f}% vs {L1} {M['encctx']['om_rel2']:.1f}%", fontsize=10.5)
    p = Path(out) / f"slices_{S['ds']}_m{S['member']}_t{S['t']}.png"
    fig.savefig(p, dpi=120); plt.close(fig)
    print(f"  wrote {p}")
    return lims


def fig_stats(S, R, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    L0, L1 = S["labels"]
    lab = {"conv": L0, "encctx": L1}
    M = R["m"]
    N = R["N"]
    k = R["k"]
    ks = slice(1, None)
    INK, INK2, MUTED = "#0b0b0b", "#52514e", "#8a8984"
    SHADE = "#efeeec"
    fig, axs = plt.subplots(2, 4, figsize=(23, 11.6), layout="constrained")

    def kmarks(a, top_text=True):
        a.axvspan(N / 2 + 0.5, k[-1] + 0.5, color=SHADE, lw=0, zorder=0)
        a.axvline(N / 4, color="#999999", ls=":", lw=1)
        a.axvline(N / 2 + 0.5, color="#bbbbbb", ls="-", lw=0.8)
        if top_text:
            tr = a.get_xaxis_transform()
            a.text(N / 4, 0.99, " token-grid\n Nyquist N/4", fontsize=7.5, color=INK2, va="top", transform=tr)
            a.text(N / 2 + 0.7, 0.99, " partial shells\n (cube corners)", fontsize=7.5, color=INK2, va="top",
                   transform=tr)

    def style(a, legend=True, loc="best"):
        a.grid(True, which="major", color="#e6e6e6", lw=0.6)
        a.set_axisbelow(True)
        if legend:
            a.legend(fontsize=7.5, frameon=True, framealpha=0.92, edgecolor="none", loc=loc)

    klab = "wavenumber k (integer shells; periodic FFT, no window)"
    # (a) spectra, every shell
    a = axs[0, 0]
    a.loglog(k[ks], R["E_t"][ks], color=COL["truth"], lw=2, label="truth: kinetic-energy spectrum")
    for m in METHODS:
        a.loglog(k[ks], M[m]["E_e"][ks], color=COL[m], lw=2, label=f"{lab[m]}: spectrum of the velocity error")
    floor = 1e-7 * float(R["E_t"].max())
    a.set_ylim(bottom=max(a.get_ylim()[0], floor))
    kmarks(a)
    a.set_xlabel(klab)
    a.set_ylabel("E(k)  (0.5 sum |u_hat|^2 per shell)")
    a.set_title("(a) shell spectra: truth kinetic energy vs velocity error\n(shells past N/2 are partial, so E(k) falls "
                "there)", fontsize=9.5)
    style(a, loc="lower left")
    # (b) conv / encctx ratio of the error spectra, per shell and per band
    a = axs[0, 1]
    rat = M["conv"]["E_e"][ks] / M["encctx"]["E_e"][ks]
    rat_h = M["conv"]["E_hann"][ks] / M["encctx"]["E_hann"][ks]
    a.semilogy(k[ks], rat, color=INK, lw=2, marker="o", ms=3.5, label="per shell (periodic FFT, no window)")
    a.semilogy(k[ks], rat_h, color=MUTED, lw=1.3, ls="--", label="per shell, Hann window (boundary check)")
    for i, ((lo, hi, _), rb) in enumerate(zip(R["bands"], R["band"]["ratio"])):
        a.hlines(rb, lo - 0.4, hi + 0.4, color="#c9c8c3", lw=6, zorder=1, alpha=0.9,
                 label="ratio of the band-summed error energy" if i == 0 else None)
        a.text(np.sqrt((lo - 0.4) * (hi + 0.4)), rb / 1.13, f"x{rb:.2f}", ha="center", va="top", fontsize=7.5,
               color=INK, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8), zorder=4)
    a.axhline(1.0, color="#999999", lw=1, ls="--")
    a.set_xscale("log")
    kmarks(a)
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    lo_, hi_ = a.get_ylim()
    a.yaxis.set_major_locator(FixedLocator([v for v in (1 / 16, 1 / 8, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128)
                                            if lo_ <= v <= hi_]))
    a.yaxis.set_minor_locator(NullLocator())
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_xlabel(klab)
    a.set_ylabel("E_err conv(k) / E_err encctx(k)   (> 1: conv error larger)")
    lowk = {m: 100 * M[m]["E_e"][1:N // 8 + 1].sum() / M[m]["E_e"][1:].sum() for m in METHODS}
    a.set_title(f"(b) conv / encctx velocity-error energy, per shell and per band\n(k <= {N // 8} holds "
                f"{lowk['conv']:.1f}% of conv's and {lowk['encctx']:.1f}% of encctx's error energy; see (c))", fontsize=9.5)
    style(a, loc="lower left")
    # (c) cumulative error energy (running squared relative L2 error) + band shares
    a = axs[0, 2]
    Et = float(R["E_t"].sum())
    for m in METHODS:
        a.plot(k[ks], 100 * np.cumsum(M[m]["E_e"][ks]) / Et, color=COL[m], lw=2, label=lab[m])
    a.set_xscale("log")
    kmarks(a, top_text=False)
    a.set_ylim(bottom=0)
    a.set_xlabel(klab)
    a.set_ylabel("cumulative error energy sum_{1..k} E_err / total truth energy (%)")
    rows = [f"{'band':<22s}{'share conv':>11s}{'encctx':>8s}{'ratio':>7s}{'net':>9s}"]
    for (lo, hi, name), sc, se, rb, rd in zip(R["bands"], R["band"]["share"]["conv"], R["band"]["share"]["encctx"],
                                             R["band"]["ratio"], R["band"]["red"]):
        rows.append(f"{name.split(' (')[0]:<22s}{sc:10.1f}%{se:7.1f}%{rb:7.2f}{rd:8.1f}%")
    a.text(0.02, 0.97, "share of own error energy, conv/encctx ratio, net = band's %\nof the total conv - encctx "
           "error-energy difference\n" + "\n".join(rows), transform=a.transAxes, fontsize=7.2, family="monospace", va="top",
           color=INK, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#dddddd", alpha=0.95))
    a.set_title("(c) where the error energy sits: cumulative over k (end value = rel-L2^2)\nnet < 0: that band goes "
                "against the total difference", fontsize=9.5)
    style(a, loc="center left")
    # (d) summary
    a = axs[0, 3]
    groups = ["u rel-L1", "v rel-L1", "w rel-L1", "KE rel-L1", "omega rel-L2"]
    vals = {m: M[m]["per"] + [M[m]["ke_rel"], M[m]["om_rel2"]] for m in METHODS}
    x = np.arange(len(groups))
    wdt = 0.38
    for j, m in enumerate(METHODS):
        bars = a.bar(x + (j - 0.5) * wdt, vals[m], wdt * 0.94, color=COL[m], label=lab[m])
        for bx, bv in zip(bars, vals[m]):
            a.text(bx.get_x() + bx.get_width() / 2, bv, f"{bv:.1f}", ha="center", va="bottom", fontsize=7.5, color=INK)
    a.set_xticks(x); a.set_xticklabels(groups, fontsize=8.5)
    a.set_ylabel("relative error (%)")
    a.set_title("(d) relative errors\nwhole volume, native grid", fontsize=9.5)
    a.legend(fontsize=8, frameon=False)
    a.spines[["top", "right"]].set_visible(False)
    a.grid(True, axis="y", color="#e6e6e6", lw=0.6); a.set_axisbelow(True)
    # (e) vorticity error conditioned on the true |omega|
    a = axs[1, 0]
    cr = R["cond_ratio"]
    a.semilogy(R["cond_x"], R["cond_truth"], color=COL["truth"], lw=1.5, ls="--", label="mean true |omega| in bin")
    for m in METHODS:
        a.semilogy(R["cond_x"], M[m]["cond"], color=COL[m], lw=2, marker="o", ms=4,
                   label=f"{lab[m]}: mean |d omega|; top-10% |omega| voxels hold {M[m]['om_top10']:.0f}% of it")
    a.set_xlabel("percentile of true |omega| (20 equal-count bins: quiet -> vortex cores)")
    a.set_ylabel("|omega| or vector error magnitude (native grid)")
    a.set_title(f"(e) vorticity error conditioned on the true |omega|\nencctx / conv per bin: {cr.min():.2f} .. "
                f"{cr.max():.2f} (quietest bin {cr[0]:.2f}, median bins {cr[9]:.2f}/{cr[10]:.2f}, top bin {cr[-1]:.2f})",
                fontsize=9.5)
    style(a, loc="best")
    # (f) plane-mean |d omega| along z, quadlook stencil vs periodic stencil
    a = axs[1, 1]
    z = np.arange(N)
    tz = R["plane_truth_om_per"]
    hi = tz >= np.quantile(tz, 2 / 3)
    for zi in np.nonzero(hi)[0]:
        a.axvspan(zi - 0.5, zi + 0.5, color=SHADE, lw=0, zorder=0)
    for m in METHODS:
        a.plot(z, M[m]["plane_om"][2], color=COL[m], lw=1.8, label=f"{lab[m]}: quadlook np.gradient")
        a.plot(z, M[m]["plane_omp"][2], color=COL[m], lw=1.3, ls="--", label=f"{lab[m]}: periodic central")
    top = max(float(M[m][kk][2].max()) for m in METHODS for kk in ("plane_om", "plane_omp"))
    a.set_xlim(-0.5, N - 0.5); a.set_ylim(0, 1.32 * top)
    a.set_xlabel("z plane index (shaded: planes whose true plane-mean |omega| is in the top third)")
    a.set_ylabel("plane-mean |d omega| (native grid)")
    a.set_title("(f) plane-mean vorticity error along z\nnp.gradient's one-sided end planes (z = 0, N-1) vs the periodic "
                "stencil", fontsize=9.5)
    a.grid(True, which="major", color="#e6e6e6", lw=0.6); a.set_axisbelow(True)
    a.legend(fontsize=7.5, frameon=True, framealpha=0.92, edgecolor="none", loc="upper center", ncol=2)
    # (g) encctx / conv ratio of the plane means along x, y, z
    a = axs[1, 2]
    rz = M["encctx"]["plane_omp"][2] / M["conv"]["plane_omp"][2]
    for zi in np.nonzero(hi)[0]:
        a.axvspan(zi - 0.5, zi + 0.5, color=SHADE, lw=0, zorder=0)
    a.plot(z, M["encctx"]["plane_omp"][0] / M["conv"]["plane_omp"][0], color="#b5b4ae", lw=1.2,
           label="|d omega| along x")
    a.plot(z, M["encctx"]["plane_omp"][1] / M["conv"]["plane_omp"][1], color="#b5b4ae", lw=1.2, ls=":",
           label="|d omega| along y")
    a.plot(z, M["encctx"]["plane_vel"][2] / M["conv"]["plane_vel"][2], color=INK2, lw=1.4, ls="--",
           label="|d u| (velocity error, no derivative) along z")
    a.plot(z, rz, color=INK, lw=2, marker="o", ms=3.5, label="|d omega| along z")
    a.axhline(1.0, color="#999999", lw=1, ls="--")
    allr = np.concatenate([M["encctx"][kk][ax_] / M["conv"][kk][ax_] for kk in ("plane_omp", "plane_vel")
                           for ax_ in range(3)] + [np.array([1.0])])
    span = float(allr.max() - allr.min())
    a.set_xlim(-0.5, N - 0.5); a.set_ylim(float(allr.min()) - 0.05 * span, float(allr.max()) + 0.45 * span)
    a.set_xlabel("plane index along the axis (shading: high-|omega| z planes, as in (f))")
    a.set_ylabel("encctx / conv plane-mean error")
    lo3 = tz <= np.quantile(tz, 1 / 3)
    a.set_title(f"(g) encctx / conv plane-mean |d omega| along x, y, z (periodic stencil); < 1: encctx better\nalong z "
                f"{rz.min():.2f} .. {rz.max():.2f}: mean {rz[hi].mean():.2f} on the shaded high-|omega| planes, "
                f"{rz[lo3].mean():.2f} on the low-|omega| third", fontsize=9.5)
    a.grid(True, which="major", color="#e6e6e6", lw=0.6); a.set_axisbelow(True)
    a.legend(fontsize=7.5, frameon=True, framealpha=0.92, edgecolor="none", loc="upper center", ncol=2)
    # (h) relative spectral error
    a = axs[1, 3]
    # shells where the truth carries almost no energy (< 1e-6 of its peak shell, e.g. k = 1 of Taylor-Green) would make
    # the ratio meaningless; they are left out of the curve and of the crossing
    live = R["E_t"][ks] >= 1e-6 * float(R["E_t"].max())
    for m in METHODS:
        a.semilogy(k[ks][live], M[m]["E_e"][ks][live] / R["E_t"][ks][live], color=COL[m], lw=2, marker="o", ms=3.5,
                   label=lab[m])
    a.axhline(1.0, color="#999999", lw=1, ls="--")
    a.text(0.02, 1.0, "error energy = signal energy", fontsize=7.5, color=INK2, va="bottom",
           transform=a.get_yaxis_transform())
    kmarks(a, top_text=False)
    cross = {}
    for m in METHODS:
        r = M[m]["E_e"][ks][live] / R["E_t"][ks][live]
        c = np.nonzero(r >= 1.0)[0]
        cross[m] = int(k[ks][live][c[0]]) if len(c) else None
    reach = ", ".join(f"{lab[m]} k={cross[m]}" for m in METHODS if cross[m] is not None) or \
        f"neither, for k <= {int(k[-1])}"
    a.set_title(f"(h) relative spectral error E_err(k) / E_true(k)\nreaches 1 (error = signal): {reach}", fontsize=9.5)
    a.set_xlabel(klab); a.set_ylabel("relative spectral error")
    style(a, loc="lower right")
    fig.suptitle(f"{headline(S)}; {budget(S)}\n"
                 f"{L0}: u/v/w {'/'.join(f'{v:.1f}' for v in M['conv']['per'])}%, KE {M['conv']['ke_rel']:.1f}%, "
                 f"omega {M['conv']['om_rel2']:.1f}%   |   {L1}: u/v/w "
                 f"{'/'.join(f'{v:.1f}' for v in M['encctx']['per'])}%, KE {M['encctx']['ke_rel']:.1f}%, omega "
                 f"{M['encctx']['om_rel2']:.1f}%", fontsize=11)
    p = Path(out) / f"stats_{S['ds']}_m{S['member']}_t{S['t']}.png"
    fig.savefig(p, dpi=115); plt.close(fig)
    print(f"  wrote {p}")
    return dict(cross=cross)


def jsonable(v):
    if isinstance(v, dict):
        return {str(k): jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [jsonable(x) for x in v]
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v


def spectral_block(S, R):
    """Text table: where the velocity-error energy sits, per band, and the per-shell conv/encctx ratios."""
    M, L0, L1 = R["m"], *S["labels"]
    tag = f"{S['ds']} m{S['member']} t={S['t']}"
    out = [f"[spectral] {tag}: velocity-error energy by band (periodic FFT, no window; all shells, k > N/2 partial). "
           f"share = % of the method's own error energy (k >= 1; k = 0 mean offset: conv "
           f"{100 * M['conv']['E_e'][0] / M['conv']['E_e'].sum():.2f}%, encctx "
           f"{100 * M['encctx']['E_e'][0] / M['encctx']['E_e'].sum():.2f}%); ratio = conv / encctx band energy; "
           f"net = band's % of the total (conv - encctx) difference (negative: the band goes against the total)",
           f"  {'band':34s} {'conv share':>10s} {'encctx':>7s} {'ratio':>6s} {'net':>8s}"]
    for (lo, hi, name), sc, se, rb, rd in zip(R["bands"], R["band"]["share"]["conv"], R["band"]["share"]["encctx"],
                                             R["band"]["ratio"], R["band"]["red"]):
        out.append(f"  {name:34s} {sc:9.2f}% {se:6.2f}% {rb:6.2f} {rd:7.1f}%")
    r = M["conv"]["E_e"][1:] / M["encctx"]["E_e"][1:]
    rh = M["conv"]["E_hann"][1:] / M["encctx"]["E_hann"][1:]
    out.append("  per-shell conv/encctx, k = 1.." + str(len(r)) + ": " + " ".join(f"{x:.2f}" for x in r))
    out.append("  same with a Hann window,   k = 1..8: " + " ".join(f"{x:.2f}" for x in rh[:8]))
    return "\n".join(out)


def plane_block(S, R):
    """Text table: per-plane structure of the vorticity error (edge stencil and z banding)."""
    M = R["m"]
    tag = f"{S['ds']} m{S['member']} t={S['t']}"
    tz = R["plane_truth_om_per"]
    hi = tz >= np.quantile(tz, 2 / 3)
    lo = tz <= np.quantile(tz, 1 / 3)
    out = [f"[planes] {tag}: face/interior = (sum|d omega| / sum|omega|) on the two outermost planes over the same on "
           f"the interior; plane means x1000"]
    for key in ("z np.gradient", "z periodic", "x np.gradient", "x periodic"):
        out.append(f"  {key:14s} face/interior  conv {M['conv']['face_int'][key]:.2f}  encctx "
                   f"{M['encctx']['face_int'][key]:.2f};  face-plane mean |d omega| conv "
                   f"{1e3 * M['conv']['face_mean'][key][0]:.1f} encctx {1e3 * M['encctx']['face_mean'][key][0]:.1f}, "
                   f"interior conv {1e3 * M['conv']['face_mean'][key][1]:.1f} encctx "
                   f"{1e3 * M['encctx']['face_mean'][key][1]:.1f}")
    for nm, key in (("|d omega| periodic", "plane_omp"), ("|d omega| np.gradient", "plane_om"), ("|d u|", "plane_vel")):
        rz = M["encctx"][key][2] / M["conv"][key][2]
        out.append(f"  encctx/conv {nm:22s} along z: " + " ".join(f"{x:.2f}" for x in rz))
        out.append(f"      mean over high-|omega| z planes (top third of true plane-mean |omega|, "
                   f"z = {','.join(map(str, np.nonzero(hi)[0]))}): {rz[hi].mean():.2f};  low-|omega| third "
                   f"(z = {','.join(map(str, np.nonzero(lo)[0]))}): {rz[lo].mean():.2f}")
    for a in (0, 1):
        ra = M["encctx"]["plane_omp"][a] / M["conv"]["plane_omp"][a]
        out.append(f"  encctx/conv |d omega| periodic along {'xy'[a]}: {ra.min():.2f} .. {ra.max():.2f}")
    for m in METHODS:
        out.append(f"  {m:7s} plane-mean |d omega| x1000 along z, np.gradient: "
                   + " ".join(f"{1e3 * x:.1f}" for x in M[m]["plane_om"][2]))
        out.append(f"  {m:7s} plane-mean |d omega| x1000 along z, periodic:    "
                   + " ".join(f"{1e3 * x:.1f}" for x in M[m]["plane_omp"][2]))
    cr = R["cond_ratio"]
    out.append(f"  |omega|-conditioned encctx/conv per bin (quiet -> cores): " + " ".join(f"{x:.2f}" for x in cr))
    out.append(f"  mean |d omega| per bin x1000: conv " + " ".join(f"{1e3 * x:.2f}" for x in M["conv"]["cond"]))
    out.append(f"                               encctx " + " ".join(f"{1e3 * x:.2f}" for x in M["encctx"]["cond"]))
    out.append(f"                   true mean |omega| " + " ".join(f"{1e3 * x:.2f}" for x in R["cond_truth"]))
    return "\n".join(out)


def stage_render(args):
    out = Path(args.out)
    rows, js, spec_lines, plane_lines = [], {}, [], []
    for ds, mem, t in SAMPLES:
        p = npz_path(out, ds, mem, t)
        S = load_sample(p)
        R = analyse(S)
        print(f"[render] {headline(S)}; {budget(S)}", flush=True)
        vl = None if args.skip_volumes else fig_volumes(S, R, out, args.size)
        sl = fig_slices(S, R, out)
        st = fig_stats(S, R, out)
        print("  vorticity_vec vs derived_fields |omega| max|diff|: "
              + ", ".join(f"{tag} {d:.1e} (max |omega| {mx:.3g})" for tag, d, mx in R["checks"]))
        if vl is not None:
            print(f"  volume colour limits: KE truth 0..{vl['ke'][0][1]:.3g} err 0..{vl['ke'][1][1]:.3g} diff "
                  f"+-{vl['ke'][2]:.3g}; |omega| truth 0..{vl['omega'][0][1]:.3g} err 0..{vl['omega'][1][1]:.3g} diff "
                  f"+-{vl['omega'][2]:.3g}; camera {vl['camera']}; display-grid edge-plane boost of |d omega| "
                  f"x{vl['display_edge_boost']:.2f}")
        spec_lines.append(spectral_block(S, R))
        plane_lines.append(plane_block(S, R))
        for m, lab in zip(METHODS, S["labels"]):
            M = R["m"][m]
            rows.append((f"{ds} m{mem} t={t}", lab, M, S["ntok"][0], S["bits"][0], st["cross"][m]))
        js[f"{ds}_m{mem}_t{t}"] = dict(
            labels=S["labels"], ntok=S["ntok"], bits=S["bits"], volume_limits=vl, slice_limits=sl,
            spectral_cross=st["cross"], bands=[b[2] for b in R["bands"]],
            band_share=R["band"]["share"], band_ratio_conv_over_encctx=R["band"]["ratio"],
            band_share_of_net_gain=R["band"]["red"],
            shell_ratio_conv_over_encctx=R["m"]["conv"]["E_e"][1:] / R["m"]["encctx"]["E_e"][1:],
            shell_ratio_hann=R["m"]["conv"]["E_hann"][1:] / R["m"]["encctx"]["E_hann"][1:],
            cond_ratio_encctx_over_conv=R["cond_ratio"], plane_truth_om_periodic_z=R["plane_truth_om_per"],
            methods={m: {k: jsonable(v) for k, v in R["m"][m].items() if k not in ("e_om", "e_ke")} for m in METHODS})
        key = (ds, mem, t)
        if key in SANITY:
            ref = SANITY[key]
            print(f"  SANITY vs {ref['src']}")
            for m in METHODS:
                got = [float(g) for g in R["m"][m]["per"]]
                log_ref, title_ref = ref[m]
                ok2 = all(f"{g:.2f}" == f"{r:.2f}" for g, r in zip(got, log_ref))       # the log's .2f
                title = "/".join(f"{g:.1f}" for g in got) + f" mean {np.mean(got):.1f}"  # the quadlook title's .1f
                print(f"  SANITY {m:7s} log  u/v/w {'/'.join(f'{g:.2f}' for g in got)} vs "
                      f"{'/'.join(f'{r:.2f}' for r in log_ref)}: {'MATCH' if ok2 else 'MISMATCH'};  title '{title}' vs "
                      f"'{title_ref}': {'MATCH' if title == title_ref else 'MISMATCH'}")
    hdr = (f"{'sample':18s} {'method':18s} {'u':>6s} {'v':>6s} {'w':>6s} {'mean':>6s} {'pool':>6s} {'KE L1':>6s} "
           f"{'om L2':>6s} {'om@top10':>8s} {'KE@top10':>8s} {'k(E>=1)':>7s} {'tok/field':>9s} {'bits':>5s}")
    lines = ["rel-L1 % (physical units, sum|err|/sum|truth|) per field, mean of fields, pooled; KE rel-L1 %; omega "
             "rel-L2 % (vector); share (%) of the total |d omega| / |dKE| in the top-10% |omega| / KE voxels; first "
             "wavenumber where the velocity-error spectrum exceeds the truth spectrum (all shells; k > N/2 are partial "
             "corner shells where the truth carries almost no energy)", hdr]
    for smp, lab, M, nt, bt, cr in rows:
        lines.append(f"{smp:18s} {lab:18s} {M['per'][0]:6.2f} {M['per'][1]:6.2f} {M['per'][2]:6.2f} {M['mean']:6.2f} "
                     f"{M['pooled']:6.2f} {M['ke_rel']:6.2f} {M['om_rel2']:6.2f} {M['om_top10']:8.1f} "
                     f"{M['ke_top10']:8.1f} {str(cr) if cr is not None else '-':>7s} {nt:9,d} {bt:5.2f}")
    txt = "\n".join(lines) + "\n\n" + "\n\n".join(spec_lines) + "\n\n" + "\n\n".join(plane_lines)
    print("\n" + txt)
    (out / "error_fields_table.txt").write_text(txt + "\n")
    (out / "error_fields_stats.json").write_text(json.dumps(jsonable(js), indent=1, default=float))
    print(f"wrote {out / 'error_fields_table.txt'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["recon", "render", "all"], default="all")
    ap.add_argument("--out", default=str(ROOT / "renders" / "error_fields_3d"))
    ap.add_argument("--size", type=int, default=520, help="pixels per volume panel (square, as the quadlook's)")
    ap.add_argument("--skip-volumes", action="store_true", help="render stage: skip the (slow) volume renders")
    args = ap.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    if args.stage in ("recon", "all"):
        stage_recon(args)
    if args.stage in ("render", "all"):
        stage_render(args)


if __name__ == "__main__":
    main()
