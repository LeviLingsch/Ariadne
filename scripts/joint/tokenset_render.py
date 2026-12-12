#!/usr/bin/env python
"""Reconstructions of the Supernode Perceiver (SP, the learned-token-set baseline) on the render items of an Ariadne
figure cache (scripts/joint/ariadne_figures.py), for side-by-side figures (report/scripts/make_sp_figure.py).

For every dataset in the Ariadne cache, the same test item (<cache>/<dataset>.json render.item) is tokenized and
reconstructed by SP with eval_tokenset.py's code path (eval_joint's whole-item windows, the evaluation protocol chosen
on validation), and the reconstruction is stored like the cache stores Ariadne's: grids as the full field (3D grids:
the same mid z-slice), point data as one value per point in the item's point order.

  python scripts/joint/tokenset_render.py --ckpt $AE/TokenSet_UPT_vq8192_qkn/ckpt_final.pt --protocol W \
      --ariadne-cache $SCRATCH/ariadne/ariadne_figures/Ariadne_v2q_F_vq8192_full --out $SCRATCH/ariadne/sp_figures
Output: <out>/<dataset>_sp.npz (sp/<field> arrays) + <out>/<dataset>_sp.json (item, per-field rel-L1, tokens).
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
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--protocol", choices=["G", "W"], required=True)
    ap.add_argument("--ariadne-cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--joint-root", default=os.environ.get("JOINT_LOCAL"))
    ap.add_argument("--datasets", default=None, help="comma list (default: every dataset in the Ariadne cache)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    ET = load_module("eval_tokenset", REPO / "scripts" / "joint" / "eval_tokenset.py")
    EJ = ET.EJ
    from ariadne.joint.format import JointDataset
    from ariadne.joint.pou_cache import PouCache
    from ariadne.joint.registry import load_registry
    from ariadne.joint.transforms import FieldCodec
    ET.STATE["protocol"] = a.protocol
    ET.install()
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = EJ.build_from_checkpoint(ck, dev)
    ev = EJ.Evaluator(model, dev, "bf16", n_max=32)
    reg = load_registry()
    cache, out = Path(a.ariadne_cache), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    names = a.datasets.split(",") if a.datasets else sorted(p.stem for p in cache.glob("*.json") if not p.stem.startswith("_"))
    for name in names:
        t0 = time.time()
        j = json.loads((cache / f"{name}.json").read_text())
        rit = int(j["render"]["item"])
        ds = JointDataset(name, root=a.joint_root)
        codec = (FieldCodec.from_record(cfg["transforms"][name]) if name in cfg.get("transforms", {})
                 else FieldCodec.from_dataset(ds))
        pou = PouCache(ds, overlap=EJ.OVERLAP, strict=True) if ds.kind == "points" else None
        keep = []
        acc = EJ.evaluate_set(ev, ds, codec, pou, reg[name]["type"], "test", [rit], keep=keep)
        s = acc.summary(reg[name]["type"])
        arrays = {}
        it = ds.item("test", rit)
        for k_ in keep:
            if k_["static"]:
                continue
            f = k_["field"]
            if ds.kind == "grid":
                N = int(np.prod(ds.grid_shape))
                full = np.full(N, np.nan)
                full[k_["gidx"]] = k_["pred"]
                full = full.reshape(ds.grid_shape)
                tr = np.asarray(it["values"][list(ds.fields).index(f)], np.float64)
                if ds.dim == 3:
                    z = int(ds.grid_shape[2]) // 2
                    full, tr = full[:, :, z], tr[:, :, z]
            else:
                N = int(len(ds.geometry("test", rit).points))
                full = np.full(N, np.nan)
                full[k_["gidx"]] = k_["pred"]
                tr = np.asarray(it["values"][:, list(ds.fields).index(f)], np.float64)
            arrays[f"sp/{f}"] = full.astype(np.float32)
            arrays[f"truth/{f}"] = tr.astype(np.float32)
        # the truth must be the cache's truth (same item, same slice, same point order)
        z = dict(np.load(cache / f"{name}_render.npz"))
        for f in [k.split("/", 1)[1] for k in arrays if k.startswith("truth/")]:
            if f"truth/{f}" in z:
                ok = np.allclose(z[f"truth/{f}"], arrays[f"truth/{f}"], equal_nan=True)
                if not ok:
                    raise RuntimeError(f"{name}/{f}: truth differs from the Ariadne cache's (item {rit})")
        np.savez_compressed(out / f"{name}_sp.npz", **{k: v for k, v in arrays.items() if k.startswith("sp/")})
        rec = dict(dataset=name, item=rit, checkpoint=str(Path(a.ckpt).resolve()), step=int(ck["step"]),
                   protocol=a.protocol, sp_relL1=s["per_field_relL1"], sp_tokens_per_field=s["tokens_per_field"]["mean"],
                   ariadne_relL1=j["render"]["ariadne_relL1"], ariadne_tokens_per_field=j["render"]["ariadne_tokens_per_field"])
        (out / f"{name}_sp.json").write_text(json.dumps(rec, indent=1))
        print(f"[sp-render] {name:18s} item {rit}: SP rel-L1 " + " ".join(f"{f} {v:.2f}" for f, v in s["per_field_relL1"].items())
              + f" | Ariadne " + " ".join(f"{f} {v:.2f}" for f, v in j["render"]["ariadne_relL1"].items())
              + f" | {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
