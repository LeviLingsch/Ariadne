#!/usr/bin/env python
"""Decoded points of the height-field geometry codecs for surface renders (scripts/joint/geometry_surface_render.py
--header heightfield), 16 Oct 2026.

Per test item and one patch size (--nmax), one results directory per column, each with <run>_<tag>.npz (X = decoded
points) and <run>.json (rows in geometry_codec.py's layout: tag, bits_per_point, accuracy_D2, + the height-field
counts the render header prints):
  ariadne-<label>  the height field coded by an Ariadne checkpoint (heightfield_ariadne.py: own-patch decoding, kNN
                   patch graph), dense decoded surface samples clipped to the leaf boxes;
  naive            the naive 23-bit token (heightfield_geometry.Model "bilinear2q") through the same patches / samples;
  gpcc             G-PCC octree at the depth whose rate is nearest (log scale) to the height field's, + the
                   decoder-side MLS projection when that is the better of the two at that depth (heightfield_geometry
                   .gpcc_mls, its "strongest G-PCC").
Height-field samples are uniformly subsampled to at most --max-points (NASA CRM decodes about 9 M samples, 20 per true
point, because its sparse mesh regions have leaves much larger than the median spacing; the render interpolates the
deviation field over the true surface, which needs far fewer). Accuracy in the JSON = heightfield_geometry's metric on
ALL samples (before subsampling).

  python scripts/joint/heightfield_render_points.py --runs superwing_507,drivaernet_76,nasa_crm_22 --nmax 64 \
      --ckpt fine-tuned=$AE/Ariadne_hfft_ext/ckpt_final.pt --out $SCRATCH/ariadne/heightfield_ariadne/render_pts
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import heightfield_ariadne as HA                                                        # noqa: E402

HG, GC = HA.HG, HA.GC


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def gpcc_points(P, N, sbar, lo, ext, depth, k=16, iters=1):
    """heightfield_geometry.gpcc_mls, returning the points: (raw voxel centres, MLS-projected points, bytes)."""
    BL = HG.load_module("geometry_codec_baselines", HERE / "geometry_codec_baselines.py")
    cell = ext / (1 << depth)
    Q = np.unique(np.clip(np.floor((P - lo) / cell).astype(np.int64), 0, (1 << depth) - 1), axis=0)
    nbytes, Qd = BL.gpcc(Q)
    X = lo + (np.unique(np.rint(Qd).astype(np.int64), axis=0) + 0.5) * cell
    Y = X.copy()
    for _ in range(iters):
        _, nb = cKDTree(Y).query(Y, min(k, len(Y)), workers=-1)
        C = Y[nb].mean(1)
        Qc = Y[nb] - C[:, None, :]
        _, V = np.linalg.eigh(np.einsum("nki,nkj->nij", Qc, Qc))
        m = V[:, :, 0]
        Y = Y - ((Y - C) * m).sum(1, keepdims=True) * m
    return X, Y, nbytes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="superwing_507,drivaernet_76,nasa_crm_22")
    ap.add_argument("--nmax", type=int, default=64)
    ap.add_argument("--ckpt", action="append", default=[], metavar="LABEL=CKPT", help="Ariadne column(s)")
    ap.add_argument("--ref", default=None, help="floor-study dir (default $SCRATCH/ariadne/heightfield)")
    ap.add_argument("--max-points", type=int, default=2_000_000)
    ap.add_argument("--joint-root", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ref = Path(a.ref or Path(os.environ.get("SCRATCH", "/path/to/scratch")) / "ariadne" / "heightfield")
    out = Path(a.out)
    tag = f"HF{a.nmax}"
    coders = [(lab, HA.HFCoder.from_ckpt(ck, a.device)) for lab, ck in (x.split("=", 1) for x in a.ckpt)]
    rng = np.random.default_rng(0)
    for run in a.runs.split(","):
        ds, item = run.rsplit("_", 1)
        item = int(item)
        P, N, ext, lo, sbar, base_div, d = HA.item_data(ds, item, root=a.joint_root)
        tP = cKDTree(P)
        lc = d.cache("test", item, a.nmax, 0)
        pt = HA.build_patches(P, N, lc)
        pt["c_leaf"], pt["h_leaf"] = np.asarray(lc.center, np.float64), np.asarray(lc.half, np.float64)
        tb, pb, eb = HA.bits(pt, lo, ext, base_div)
        hf_bits = (tb + pb + eb) / len(P)
        sp, su, sv = HA.sample_uv(pt, sbar)
        hf = dict(n_max=a.nmax, leaves=int(pt["n_leaves"]), patches=int(pt["n_patches"]),
                  split_leaves=int(pt["n_split_leaves"]), sub_patches=int(pt["n_sub"]), tree_bits=float(tb),
                  normal_bits=float(pt["n_patches"] * HA.QBITS), token_bits=float(pt["n_patches"] * HG.TOKEN_BITS),
                  split_bits=float(eb), bits_per_point=float(hf_bits))
        log(f"{run}: {len(P):,} points, n{a.nmax}: {pt['n_patches']:,} patches, {hf_bits:.3f} b/pt")
        cols = []
        for lab, coder in coders:
            (wp, ws), _, _ = coder.code(pt, ext, [(pt["pidx"], pt["u"], pt["v"]), (sp, su, sv)], "3d")
            cols.append((f"ariadne-{lab}", HA.surface(pt, sp, su, sv, ws), wp, dict(hf, codec=f"Ariadne ({lab})")))
        wp, ws = HA.fit_model(pt, "bilinear2q", sp, su, sv)
        cols.append(("naive", HA.surface(pt, sp, su, sv, ws), wp, dict(hf, codec="naive 23-bit token")))
        gp = [r for r in json.loads((ref / f"gpcc_{run}" / f"{run}.json").read_text())["rows"]
              if r["model"] == "G-PCC + MLS"]
        g = min(gp, key=lambda r: abs(np.log(r["bits_per_point"] / hf_bits)))
        X0, X1, nbytes = gpcc_points(P, N, sbar, lo, ext, g["depth"])
        mls = g["accuracy"] < g["accuracy_raw"]
        cols.append(("gpcc", X1 if mls else X0, None,
                     dict(codec="G-PCC + MLS" if mls else "G-PCC octree", depth=int(g["depth"]),
                          bits_per_point=float(8 * nbytes / len(P)), decoded_points=int(len(X0)))))
        for name, X, wpred, info in cols:
            herr = None
            if wpred is not None:
                herr = np.zeros(len(P))
                herr[pt["ids"]] = np.abs(pt["w"] - wpred) * pt["h"][pt["pidx"]]
            m = HA.metrics(P, N, sbar, np.zeros(len(P)) if herr is None else herr, X, tP)
            row = dict(info, tag=tag, accuracy_D2=dict(mean=m["accuracy"]["mean"], p99=m["accuracy"]["p99"]),
                       spurious_frac=m["spurious_frac"], completeness=m["completeness"], samples=m["samples"],
                       height_err=None if herr is None else m["height_err"])
            if len(X) > a.max_points:
                X = X[np.sort(rng.choice(len(X), a.max_points, replace=False))]
            row["saved_points"] = int(len(X))
            od = out / name
            od.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(od / f"{run}_{tag}.npz", X=X.astype(np.float32))
            (od / f"{run}.json").write_text(json.dumps(dict(run=run, n_points=len(P), sbar=sbar, rows=[row]), indent=1))
            log(f"  {name:20s} {row['bits_per_point']:.3f} b/pt | accuracy {m['accuracy']['mean']:.3f} | spurious "
                f"{100 * m['spurious_frac']:.2f}% | {m['samples']:,} points, saved {len(X):,}")


if __name__ == "__main__":
    main()
