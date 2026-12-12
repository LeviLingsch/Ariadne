#!/usr/bin/env python
"""Reconstructions of the fine-tuned CNNs at Ariadne's token count on the render items of an Ariadne figure cache
(scripts/joint/ariadne_figures.py), for the report's comparison figure (report/scripts/make_compare_figure.py).

Grids only, with scripts/joint/cnn_matched_eval.py's routes and weights: the 2D CNN (p2d) on 2D grids, conv 2x on 3D
grids, both on Ariadne's transformed values (its FieldCodec), errors after the inverse in physical units. The
reconstruction is stored like the cache stores Ariadne's: the full field on 2D grids, the same mid z-slice on 3D grids.

  python scripts/joint/cnn_render.py --ariadne-cache $SCRATCH/ariadne/ariadne_figures/Ariadne_v2q_F_vq8192_full \
      --out $SCRATCH/ariadne/cnn_figures --datasets riemann2d,shear3d
Output: <out>/<dataset>_cnn.npz (cnn/<field> arrays) + <out>/<dataset>_cnn.json (item, per-field rel-L1, tokens).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ariadne-cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--datasets", required=True, help="comma list of grid datasets in the Ariadne cache")
    ap.add_argument("--joint-root", default=os.environ.get("JOINT_LOCAL"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    CM = load_module("cnn_matched_eval", REPO / "scripts" / "joint" / "cnn_matched_eval.py")
    from ariadne.joint.format import JointDataset
    from ariadne.joint.registry import load_registry
    reg = load_registry()
    cnn = CM.CNNs(torch.device(a.device))
    cache, out = Path(a.ariadne_cache), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in a.datasets.split(","):
        t0 = time.time()
        typ = reg[name]["type"]
        if typ not in ("grid2d", "grid3d"):
            raise SystemExit(f"{name}: {typ}; the CNN renders are for grids only")
        j = json.loads((cache / f"{name}.json").read_text())
        rit = int(j["render"]["item"])
        ds = JointDataset(name, root=a.joint_root)
        codec = CM.ariadne_codec(name, ds)
        it = ds.item("test", rit)
        valid = np.asarray(it["valid"], bool)
        fl = [f for k, f in enumerate(ds.fields) if valid[k]]
        xg = np.stack([np.asarray(it["values"][list(ds.fields).index(f)], np.float64) for f in fl])   # (C, *grid)
        y = np.stack([codec.forward(f, xg[k], np.float64) for k, f in enumerate(fl)])
        route = "p2d" if typ == "grid2d" else "conv2x"
        ry = cnn.recon(route, y)
        rec = np.stack([codec.inverse(f, ry[k]) for k, f in enumerate(fl)])
        rel = {f: float(100.0 * np.abs(rec[k] - xg[k]).sum() / np.abs(xg[k]).sum()) for k, f in enumerate(fl)}
        tokens = int(np.prod([s // (4 if route == "p2d" else 2) for s in xg.shape[1:]]))
        if ds.dim == 3:                                    # the cache's view: the mid z-slice
            z = int(ds.grid_shape[2]) // 2
            rec, xg = rec[..., z], xg[..., z]
        zc = dict(np.load(cache / f"{name}_render.npz"))
        for k, f in enumerate(fl):                         # same item, same slice as the cache
            if f"truth/{f}" in zc and not np.allclose(zc[f"truth/{f}"], xg[k], equal_nan=True):
                raise RuntimeError(f"{name}/{f}: truth differs from the Ariadne cache's (item {rit})")
        np.savez_compressed(out / f"{name}_cnn.npz", **{f"cnn/{f}": rec[k].astype(np.float32) for k, f in enumerate(fl)})
        info = cnn.m[route]
        r = dict(dataset=name, item=rit, route=route, checkpoint=info["path"], step=info["step"], device=a.device,
                 cnn_relL1=rel, cnn_tokens_per_field=tokens, ariadne_relL1=j["render"]["ariadne_relL1"],
                 ariadne_tokens_per_field=j["render"]["ariadne_tokens_per_field"])
        (out / f"{name}_cnn.json").write_text(json.dumps(r, indent=1))
        print(f"[cnn-render] {name:16s} item {rit} ({route}, {tokens} tokens): CNN rel-L1 "
              + " ".join(f"{f} {v:.2f}" for f, v in rel.items()) + " | Ariadne "
              + " ".join(f"{f} {v:.2f}" for f, v in j["render"]["ariadne_relL1"].items())
              + f" | {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
