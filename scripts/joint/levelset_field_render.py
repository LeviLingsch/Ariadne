#!/usr/bin/env python
"""Render the whole signed level-set field on a synthetic cross-section: exact field vs Ariadne's decoded field (19 Oct
2026). The synthetic sharpness test (levelset_synthetic.py) only plots decoded surface samples; this shows the field
they come from.

Per synthetic item (same shapes and fixed rotations as levelset_synthetic.py): a dense grid on the mid-plane of the
extrusion, zoomed on the sharp feature, in the shape's own frame. Columns:
  exact field    the side-aware signed field the model was trained to reproduce (levelset_geometry.Field,
                 --field-k neighbours), with the true curve (black) and the field's zero level (white);
  decoded field  Ariadne's decoded field (levelset_codec.AsField, the item's 32-point leaves, every grid point decoded in
                 the leaf whose box contains it), with its zero level (red) = the decoded surface, and the true curve;
  error          decoded - exact, with the leaf boundaries in the plane (grey).
--field-squash C (a model trained with train_levelset_ft.py --field-squash C): both fields are the squashed
g = C s tanh(f / (C s)) (levelset_codec.squash_field), the model's training target.
Field values in point spacings, colour clipped at +-3 (field) and +-0.5 (error); grid points outside every leaf box are
blank (no leaf there, nothing is decoded).

  python scripts/joint/levelset_field_render.py --ckpt $AE/Ariadne_lsft_sdn3_k2_symthin/ckpt_final.pt --field-k 2 \
      --label "2-nb + sym + thin" --out renders/levelset_curvature/field
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

from ariadne.joint.patch_cache import build_patch_cache                             # noqa: E402


def load_module(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


SY = load_module("levelset_synthetic", HERE / "levelset_synthetic.py")
LC, LS, GC = SY.LC, SY.LS, SY.GC
GROUPS = {"fillet": ("fil90", [10, 3, 1, 0]), "leading_edge": ("le_t20", [5, 2, 1, 0.5]),
          "thin_leading_edge": ("le_c100", [8, 4, 2, 1])}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def window(fam, item):
    """The zoom window (local frame) of levelset_synthetic.report's cross-sections -> (x0, x1, y0, y1)."""
    d = item["dense"]
    if fam.startswith("le"):
        c0 = d[np.argmax(d[:, 0])]
        w = float(np.clip(max(4.0, 3 * item["R"], 1.5 * item["B"]), 4, 25))
        return c0[0] - 1.6 * w, c0[0] + 0.4 * w, c0[1] - w, c0[1] + w
    kap = SY.curve_normals_kappa(d)[1]
    c0 = d[np.argmax(kap)] if item["R"] > 0 else np.zeros(2)
    w = float(np.clip(max(4.0, 1.5 * item["R"]), 4, 25))
    return c0[0] - w, c0[0] + w, c0[1] - w, c0[1] + w


def own_leaves(Y, center, half, k=16):
    """Leaf whose box contains each point (-1 where none)."""
    _, nb = cKDTree(center).query(Y, min(k, len(center)), workers=-1)
    own = np.full(len(Y), -1, np.int64)
    for j in range(nb.shape[1]):
        c = nb[:, j]
        inside = (own < 0) & (np.abs(Y - center[c]) <= half[c, None] * (1 + 1e-9)).all(1)
        own[inside] = c[inside]
    return own


def field_slice(fam, x, coder, field_k, n=220, n_max=32, squash=0.0):
    name = f"{fam}_{x:g}"
    item = SY.rotate(SY.make(fam, x), name)
    it = SY.SynthItem(item["P"], item["N"], field_k=field_k)
    lc = build_patch_cache(item["P"].astype(np.float32), (n_max,), 8.0, 12, 12, key=name)[(n_max, 0)]
    fld = LC.AsField(it, lc, "signed", 3, coder, squash=squash)
    x0, x1, y0, y1 = window(fam, item)
    zmid = 0.5 * (item["P_local"][:, 2].min() + item["P_local"][:, 2].max())
    gx, gy = np.meshgrid(np.linspace(x0, x1, n), np.linspace(y0, y1, n), indexing="xy")
    L = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, zmid)], 1)
    Y = L @ item["Q"].T                                                # local -> coded frame
    own = own_leaves(Y, fld.center, fld.half)
    ok = own >= 0
    exact = np.full(len(Y), np.nan)
    dec = np.full(len(Y), np.nan)
    exact[ok] = LC.squash_field(it.field(Y[ok])[0], squash, it.sbar) / it.sbar
    dec[ok] = fld(Y[ok], own[ok]) / it.sbar
    return dict(item=item, extent=(x0, x1, y0, y1), gx=gx, gy=gy, exact=exact.reshape(gx.shape),
                dec=dec.reshape(gx.shape), own=own.reshape(gx.shape), relL1=fld.rel_l1())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--field-k", type=int, default=2)
    ap.add_argument("--label", default="")
    ap.add_argument("--field-squash", type=float, default=0.0, help="the model's train_levelset_ft.py --field-squash")
    ap.add_argument("--groups", default="fillet,leading_edge,thin_leading_edge")
    ap.add_argument("--grid", type=int, default=220)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True, help="output prefix: <out>_<group>.png")
    a = ap.parse_args()
    import torch
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dev = a.device if torch.cuda.is_available() else "cpu"
    coder = GC.Coder(a.ckpt, dev, chunk_q=1_000_000)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for g in a.groups.split(","):
        fam, xs = GROUPS[g]
        fig, axs = plt.subplots(len(xs), 3, figsize=(13.5, 4.3 * len(xs)), dpi=120, squeeze=False)
        for i, x in enumerate(xs):
            t0 = time.time()
            r = field_slice(fam, x, coder, a.field_k, a.grid, squash=a.field_squash)
            ext, d = r["extent"], r["item"]["dense"]
            err = r["dec"] - r["exact"]
            for j, (img, title) in enumerate(((r["exact"], "exact field (training target)"),
                                              (r["dec"], f"decoded field ({a.label})" if a.label else "decoded field"),
                                              (err, "decoded - exact"))):
                ax = axs[i][j]
                lim = 0.5 if j == 2 else 3.0
                im = ax.imshow(np.clip(img, -lim, lim), origin="lower", extent=ext, cmap="RdBu_r", vmin=-lim, vmax=lim,
                               interpolation="nearest")
                if j < 2:
                    ax.contour(r["gx"], r["gy"], img, levels=[0.0], colors=["white" if j == 0 else "red"],
                               linewidths=1.6)
                if j == 2:
                    o = r["own"]
                    edge = np.zeros(o.shape, bool)
                    edge[:, 1:] |= o[:, 1:] != o[:, :-1]
                    edge[1:, :] |= o[1:, :] != o[:-1, :]
                    ax.imshow(np.ma.masked_where(~edge, edge), origin="lower", extent=ext, cmap="Greys", vmin=0,
                              vmax=1.5, alpha=0.6, interpolation="nearest")
                ax.plot(d[:, 0], d[:, 1], "-", color="k", lw=1.0)
                ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
                ax.set_aspect("equal")
                ax.tick_params(labelsize=7)
                ax.set_title(title + (f"  (|err| at zero level: {np.nanmean(np.abs(err[np.abs(r['exact']) < 0.5])):.3f})"
                                      if j == 2 else ""), fontsize=8)
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02).ax.tick_params(labelsize=7)
            lab = {"fil90": f"90-deg fillet, R = {x:g}", "le_t20": f"leading edge R = {x:g} (thickness 20)",
                   "le_c100": f"thin leading edge, skins {x:g} apart"}[fam]
            axs[i][0].set_ylabel(lab + "\n(spacings)", fontsize=9)
            log(f"{fam} {x:g}: carriers relL1 {r['relL1']:.1f}% ({time.time() - t0:.0f} s)")
        fig.suptitle("Signed level-set field on the mid-plane cross-section (point spacings; black = true surface, white "
                     "= exact field's zero level, red = decoded zero level = decoded surface; grey = leaf boundaries)",
                     fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.975))
        p = Path(f"{out}_{g}.png")
        fig.savefig(p)
        plt.close(fig)
        log(f"wrote {p}")


if __name__ == "__main__":
    main()
