#!/usr/bin/env python
"""Quadlook for tokenizer comparisons: Q-iso | |omega| | kinetic energy | |momentum|.

Same four rows and conventions as discrete_crystallization/scripts/render_quadlook.py,
with one column per method instead of truth/tokeniser/prediction:
  * Q isosurface at the TRUTH's p97 level, coloured by u (RdBu_r, clim +/- max|u_truth|)
  * turbo volumes, sigmoid_5 opacity, for |omega|, 0.5|u|^2 and |u|, colour limits
    0 .. p99.5 of the TRUTH -- every column is drawn on the truth's scale, so a column
    that under-predicts energy looks dimmer rather than being silently re-normalised.
Display upsample x2 (spacing 0.5), as in the original; the rel-L1 and Q-occupancy
printed and shown in headers are computed on the NATIVE grid, because the cubic
upsample changes isolevel occupancy by 1.5-1.9x.

Column spec:  LABEL::conv::CONFIG::CKPT::cont|quant   or   LABEL::gnn::CKPT::PATCH
("::" so a label may itself contain "="); further kinds (tok = quantized PatchGNNTokenizer,
ctx3d = context model on DIRECT 3D leaves, slice2d = 2D model slice by slice) are built by
scripts/zeroshot_direct3d.py::make_column; ctxdec3d (LABEL::ctxdec3d::CKPT) = a context decoder trained on the 3D
data itself (scripts/eval_context_decoder_3d.py::make_column, frame from the checkpoint). Headers give the per-field rel-L1 (u/v/w and their
mean, physical units, sum|err|/sum|truth| per field) and tokens per field; --save-npz keeps the
volumes for scripts/zeroshot_slice2d.py slices.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.render_recons_3d import derived_fields, to_grid, upsample   # noqa: E402
from scripts.eval_patch_gnn_ae import conv_recon, gnn_recon, load_conv    # noqa: E402
from ariadne.model.patch_gnn_ae import PatchGNNAE                       # noqa: E402

FIELDS = ("u", "v", "w")


def frame_camera(grid, azim=(2.4, -2.1, 1.7)):
    xmin, xmax, ymin, ymax, zmin, zmax = grid.bounds
    c = ((xmin + xmax) / 2, (ymin + ymax) / 2, (zmin + zmax) / 2)
    e = (xmax - xmin, ymax - ymin, zmax - zmin)
    return [(c[0] + azim[0] * e[0], c[1] + azim[1] * e[1], c[2] + azim[2] * e[2]), c, (0, 0, 1)]


def load_gnn(path, dev):
    ck = torch.load(path, map_location=dev)
    c = ck["config"]
    m = PatchGNNAE(latent_dim=c["latent_dim"], norm_mode=c["norm_mode"], d=c["d"], n_layers=c["layers"],
                   dec_width=c["dec_width"], dec_layers=c["dec_layers"], knn=c.get("knn")).to(dev)
    m.load_state_dict(ck["model"]); m.eval()
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--member", type=int, required=True)
    ap.add_argument("--times", type=int, nargs="+", required=True)
    ap.add_argument("--cols", nargs="+", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="eval_out/quadlook_gnn")
    ap.add_argument("--size", type=int, default=430)
    ap.add_argument("--save-npz", action="store_true", help="also save truth + reconstructions per time")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    d = OmegaConf.load(args.data)

    import pyvista as pv
    pv.OFF_SCREEN = True
    pv.global_theme.background = "white"
    pv.global_theme.font.color = "black"

    cols = []
    for spec in args.cols:
        parts = spec.split("::")
        label, kind = parts[0], parts[1]
        if kind == "conv":
            from scripts.zeroshot_slice2d import token_counter
            task, model = load_conv(parts[2], parts[3], dev)
            cont = parts[4] == "cont"
            fn = (lambda vn, task=task, model=model, cont=cont: conv_recon(task, model, vn, dev, continuous=cont))
            ntok = (lambda shape, c=token_counter(model): c["n"])
        elif kind == "gnn":
            gm, p = load_gnn(parts[2], dev), int(parts[3])
            fn = (lambda vn, gm=gm, p=p: gnn_recon(gm, vn, p, dev))
            ntok = (lambda shape, p=p: int(np.prod(shape)) // p ** 3)
        elif kind == "ctxdec3d":          # LABEL::ctxdec3d::CKPT  a context decoder TRAINED on this 3D data
            from scripts.eval_context_decoder_3d import make_column as make_ctxdec3d_column
            fn, ntok = make_ctxdec3d_column(parts, dev)
        else:
            from scripts.zeroshot_direct3d import make_column
            fn, ntok = make_column(parts, dev)
        cols.append((label, fn, ntok))
        print(f"[col] {label}")

    with h5py.File(str(d.path), "r", swmr=True) as h:
        for t in args.times:
            truth = np.stack([h[f][args.member, t].astype(np.float32) for f in FIELDS])
            fields = [("truth", truth)]
            ntoks = {}
            for label, fn, ntok in cols:
                rec = []
                for i, f in enumerate(FIELDS):
                    mu, sd = float(d.means[f]), float(d.stds[f]) + 1e-6
                    rec.append(fn(((truth[i] - mu) / sd).astype(np.float32)) * sd + mu)
                fields.append((label, np.stack(rec).astype(np.float32)))
                ntoks[label] = ntok(truth.shape[1:])

            # native-grid statistics
            Qt, _ = derived_fields(*truth)
            lvl_native = float(np.percentile(Qt, 97.0))
            stats = {}
            for nm, f in fields:
                Q, _ = derived_fields(*f)
                rl = 100 * np.abs(f - truth).sum() / np.abs(truth).sum()
                occ = 100 * float((Q > lvl_native).mean())
                per = [100 * np.abs(f[i] - truth[i]).sum() / np.abs(truth[i]).sum() for i in range(3)]
                stats[nm] = (rl, occ, per + [float(np.mean(per))])
                print(f"  t={t:<3} {nm:52s} rel-L1 u/v/w {per[0]:6.2f} {per[1]:6.2f} {per[2]:6.2f}  mean {np.mean(per):6.2f}  "
                      f"pooled {rl:6.2f}%   Q-occupancy {occ:5.2f}%" + (f"   {ntoks[nm]:,} tok/field" if nm in ntoks else ""))
            if args.save_npz:
                recs = [f for nm, f in fields[1:]]
                np.savez_compressed(out / f"recons_{args.tag}_t{t}_m{args.member}.npz", truth=truth, rec=np.stack(recs),
                                    labels=np.array([nm for nm, _ in fields[1:]]), member=args.member, t=t,
                                    ntok=np.array([ntoks[nm] for nm, _ in fields[1:]]),
                                    rel=np.array([stats[nm][2] for nm, _ in fields[1:]]))

            grids = []
            for nm, f in fields:
                fu = upsample(f, 2)
                gr = to_grid(pv, fu, spacing=0.5)
                s2 = fu[0] ** 2 + fu[1] ** 2 + fu[2] ** 2
                gr.point_data["ke"] = (0.5 * s2).astype(np.float32).ravel(order="F")
                gr.point_data["mom"] = np.sqrt(s2).astype(np.float32).ravel(order="F")
                grids.append((nm, gr))
            tg = grids[0][1]
            level = float(np.percentile(tg["Q"], 97.0))
            mx = float(np.abs(truth[0]).max())
            clim = {k: (0.0, float(np.percentile(tg[k], 99.5))) for k in ("omega", "ke", "mom")}
            rows = [("Q iso", None), ("|omega|", "omega"), ("kinetic energy", "ke"), ("|momentum|", "mom")]

            nc = len(grids)
            pl = pv.Plotter(off_screen=True, shape=(4, nc), border=False,
                            window_size=(args.size * nc, 4 * args.size + 60))
            for r, (label, scal) in enumerate(rows):
                for c, (nm, gr) in enumerate(grids):
                    pl.subplot(r, c)
                    bar = dict(title=label, vertical=True, position_x=0.86, position_y=0.22,
                               width=0.05, height=0.56, title_font_size=11, label_font_size=9, color="black")
                    if scal is None:
                        iso = gr.contour(isosurfaces=[level], scalars="Q")
                        if iso.n_points:
                            iso = iso.smooth_taubin(n_iter=20, pass_band=0.05).compute_normals(auto_orient_normals=True)
                            pl.add_mesh(iso, scalars="u", cmap="RdBu_r", clim=(-mx, mx), smooth_shading=True,
                                        ambient=0.28, diffuse=0.85, specular=0.45, specular_power=18,
                                        show_scalar_bar=(c == 0), scalar_bar_args=dict(bar, title="u"))
                    else:
                        vv = pl.add_volume(gr, scalars=scal, cmap="turbo", opacity="sigmoid_5", shade=True,
                                           clim=clim[scal], show_scalar_bar=(c == 0), scalar_bar_args=bar)
                        vv.prop.interpolation_type = "linear"
                    if r == 0:
                        rl, occ, per = stats[nm]
                        head = nm if nm == "truth" else (f"{nm}\nrel-L1 u/v/w {per[0]:.1f}/{per[1]:.1f}/{per[2]:.1f}%  "
                                                         f"mean {per[3]:.1f}%\n{ntoks[nm]:,} tok/field  Q-occ {occ:.2f}%")
                        pl.add_text(head, position="upper_edge", font_size=9)
                    pl.add_mesh(gr.outline(), color="#999999", line_width=1)
            pl.link_views()
            pl.camera_position = frame_camera(tg)
            path = out / f"quadlook_{args.tag}_t{t}_m{args.member}.png"
            pl.screenshot(str(path)); pl.close()
            print(f"wrote {path}")


if __name__ == "__main__":
    main()
