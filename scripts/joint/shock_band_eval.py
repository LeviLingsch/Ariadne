"""Shock-band analysis for the design ablation (6 Oct 2026): error and gradient sharpness near shocks.

For each model, test item and dynamic field, the shock band is the --band fraction (default 5 %) of points with the
largest gradient magnitude of the truth. Reported per dataset and model (pooled over items and fields):
  * rel-L1 % inside the band, outside it, and overall, and the share of all absolute error that lies in the band
  * sharpness = mean |grad pred| / mean |grad true| inside the band (< 1: the reconstruction is smoother than the
    truth there, i.e. smeared; > 1: overshoot or noise)
Gradients: 2D grids by central differences on the cell grid; meshes and point clouds by least squares over each
node's k nearest neighbours (f ~ f_j + g . (x - x_j)), which needs no triangulation and is unaffected by holes.
Reconstructions come from eval_joint.py's Evaluator (whole items, n_max 32, the checkpoint's precision).
  python scripts/joint/shock_band_eval.py --ckpt base=.../Abl_base/ckpt_final.pt nopn=... ov0=... \
      --datasets riemann2d,cone2d --items 16 --out renders/joint_eval_ablation/shock_band.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_joint import Acc, Evaluator  # noqa: E402

from ariadne.joint.format import JointDataset, default_root  # noqa: E402
from ariadne.joint.model import build_from_checkpoint  # noqa: E402
from ariadne.joint.pou_cache import PouCache  # noqa: E402
from ariadne.joint.transforms import FieldCodec  # noqa: E402
from ariadne.joint.windows import OVERLAP  # noqa: E402


def grad_grid(f):
    gs = np.gradient(np.asarray(f, np.float64))
    return np.sqrt(sum(g * g for g in gs))


def grad_points(pts, f, tree, k=8):
    """|grad f| at every node by least squares over its k nearest neighbours."""
    _, nb = tree.query(pts, k=k + 1)
    nb = nb[:, 1:]
    dx = pts[nb] - pts[:, None, :]                       # (N, k, d)
    df = f[nb] - f[:, None]                              # (N, k)
    A = np.einsum("nki,nkj->nij", dx, dx)                # normal equations, (N, d, d)
    rhs = np.einsum("nki,nk->ni", dx, df)
    A += 1e-12 * np.eye(pts.shape[1])[None] * np.maximum(np.trace(A, axis1=1, axis2=2), 1e-30)[:, None, None]
    g = np.linalg.solve(A, rhs[..., None])[..., 0]
    return np.linalg.norm(g, axis=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", nargs="+", required=True, help="name=path")
    ap.add_argument("--datasets", default="riemann2d,cone2d")
    ap.add_argument("--items", type=int, default=16, help="evenly spaced test items per dataset")
    ap.add_argument("--band", type=float, default=0.05)
    ap.add_argument("--joint-root", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    root = args.joint_root or str(default_root())
    names = [d for d in args.datasets.split(",") if d]
    res = {}
    for spec in args.ckpt:
        tag, path = spec.split("=", 1)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        cfg = ck["config"]
        model = build_from_checkpoint(ck, dev)
        prec = cfg.get("precision", {}).get("precision", "bf16")
        if dev.type != "cuda" or torch.cuda.get_device_capability(dev)[0] < 8:
            prec = "fp32"
        ev = Evaluator(model, dev, prec, n_max=32)
        res[tag] = {"checkpoint": path, "step": int(ck["step"]), "precision": prec, "datasets": {}}
        for name in names:
            ds = JointDataset(name, root=root)
            codec = (FieldCodec.from_record(cfg["transforms"][name]) if name in cfg.get("transforms", {})
                     else FieldCodec.from_dataset(ds))
            pou = PouCache(ds, overlap=OVERLAP, strict=True) if ds.kind == "points" else None
            n_all = ds.n_items("test")
            items = np.unique(np.linspace(0, n_all - 1, args.items).round().astype(int)).tolist()
            S = dict(err_in=0.0, tot_in=0.0, err_out=0.0, tot_out=0.0, sharp=[], n=0)
            for i in items:
                keep = []
                acc = Acc(ds.fields, ds.static_fields or [], caps=ev.caps)
                if ds.kind == "points":
                    ev.eval_point_item(ds, codec, pou, "test", i, acc, keep=keep)
                    pts = np.asarray(ds.geometry("test", i).points, np.float64)
                    pts = pts[:, :ds.dim]
                else:
                    ev.eval_grid_item(ds, codec, "test", i, acc, set(), ds.kind, keep=keep)
                for r in keep:
                    if r["static"]:
                        continue
                    if ds.kind == "points":
                        sub = pts[r["gidx"]]
                        tree = cKDTree(sub)
                        gt = grad_points(sub, np.asarray(r["true"], np.float64), tree)
                        gp = grad_points(sub, np.asarray(r["pred"], np.float64), tree)
                        t, p = np.asarray(r["true"], np.float64), np.asarray(r["pred"], np.float64)
                    else:
                        shape = tuple(ds.grid_shape)
                        t = np.empty(int(np.prod(shape))); p = np.empty_like(t)
                        t[r["gidx"]] = r["true"]; p[r["gidx"]] = r["pred"]
                        gt, gp = grad_grid(t.reshape(shape)).ravel(), grad_grid(p.reshape(shape)).ravel()
                    band = gt >= np.quantile(gt, 1.0 - args.band)
                    e = np.abs(p - t)
                    S["err_in"] += float(e[band].sum()); S["tot_in"] += float(np.abs(t[band]).sum())
                    S["err_out"] += float(e[~band].sum()); S["tot_out"] += float(np.abs(t[~band]).sum())
                    S["sharp"].append(float(gp[band].mean() / max(gt[band].mean(), 1e-30)))
                    S["n"] += 1
            out = dict(items=items, n_fields_items=S["n"],
                       relL1_band=100 * S["err_in"] / max(S["tot_in"], 1e-30),
                       relL1_outside=100 * S["err_out"] / max(S["tot_out"], 1e-30),
                       relL1_all=100 * (S["err_in"] + S["err_out"]) / max(S["tot_in"] + S["tot_out"], 1e-30),
                       error_share_in_band=S["err_in"] / max(S["err_in"] + S["err_out"], 1e-30),
                       sharpness_mean=float(np.mean(S["sharp"])),
                       sharpness_geomean=float(math.exp(np.mean(np.log(np.maximum(S["sharp"], 1e-12))))))
            res[tag]["datasets"][name] = out
            print(f"[shock] {tag:8s} {name:10s} band rel-L1 {out['relL1_band']:6.2f}%  outside {out['relL1_outside']:6.2f}%  "
                  f"all {out['relL1_all']:6.2f}%  error share in band {100 * out['error_share_in_band']:5.1f}%  "
                  f"sharpness {out['sharpness_geomean']:.3f}", flush=True)
        del model, ev
        torch.cuda.empty_cache()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(band=args.band, items_per_dataset=args.items, results=res), indent=1))
    print("[shock] wrote", out)


if __name__ == "__main__":
    main()
