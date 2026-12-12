"""Seam check for the design ablation (6 Oct 2026): do reconstruction errors jump at patch boundaries?

For each model, test item and dynamic field, neighbouring point pairs are split into pairs that straddle a patch
boundary ("cross") and pairs inside one patch ("within"). With e = prediction - truth (physical units):
  * jump ratio = mean |e_i - e_j| over cross pairs / mean over within pairs. About 1: seamless; above 1: the error
    changes faster across patch boundaries than inside patches, i.e. seams.
  * |d rec| / |d true| across boundaries = mean |rec_i - rec_j| / mean |true_i - true_j| over cross pairs (above 1: the
    reconstruction steps more at boundaries than the truth does).
Pairs: grids use adjacent cells along every axis with the evaluation blocks (4 x 4 in 2D, 2^3 in 3D, aligned at 0);
meshes and point clouds use each point's 8 nearest neighbours, a patch being the point's owner leaf (n_max 32). For
points the ratio is also computed within 10 pair-distance deciles and averaged ("distance-matched"), so that pairs of
different lengths are compared like for like. Pooled over items and fields per dataset.
A figure (--fig) shows |error| maps of the first two models on one RiemannCurved and one Cone item, zoomed in.
Reconstructions come from eval_joint.py's Evaluator (whole items, n_max 32, the checkpoint's precision).
  python scripts/joint/seam_eval.py --ckpt base=.../Abl_base/ckpt_final.pt overlap0=.../Abl_overlap0/ckpt_final.pt \
      --datasets riemann2d,shear3d,cone2d,nasa_crm,team7_cc --items 16 --out renders/joint_eval_ablation/seams.json \
      --fig renders/joint_eval_ablation/seams.png
"""
from __future__ import annotations

import argparse
import json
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
from ariadne.joint.windows import GRID_BLOCK, OVERLAP  # noqa: E402


def grid_pairs(shape, p):
    """Adjacent-cell pairs of a grid along every axis -> (a, b, cross) flat index arrays; cross = the pair straddles a
    block boundary (blocks of p cells per axis, aligned at 0)."""
    idx = np.arange(int(np.prod(shape))).reshape(shape)
    A, B, C = [], [], []
    for ax in range(len(shape)):
        n = shape[ax]
        a = np.take(idx, np.arange(n - 1), axis=ax).ravel()
        b = np.take(idx, np.arange(1, n), axis=ax).ravel()
        cross_pos = (np.arange(n - 1) % p) == p - 1
        cshape = [1] * len(shape); cshape[ax] = n - 1
        c = np.broadcast_to(cross_pos.reshape(cshape), np.take(idx, np.arange(n - 1), axis=ax).shape).ravel()
        A.append(a); B.append(b); C.append(c)
    return np.concatenate(A), np.concatenate(B), np.concatenate(C)


def point_pairs(pts, leaf, k=8):
    """Each point with its k nearest neighbours (unique unordered pairs) -> (a, b, cross, distance)."""
    tree = cKDTree(pts)
    d, nb = tree.query(pts, k=k + 1)
    a = np.repeat(np.arange(len(pts)), k)
    b = nb[:, 1:].ravel()
    dist = d[:, 1:].ravel()
    keep = a < b
    a, b, dist = a[keep], b[keep], dist[keep]
    return a, b, leaf[a] != leaf[b], dist


class SeamAcc:
    def __init__(self):
        self.s = dict(jc=0.0, nc=0, jw=0.0, nw=0, drc=0.0, dtc=0.0)
        self.bins = []                       # per item-field: (jc_bin, nc_bin, jw_bin, nw_bin) arrays (points only)

    def add(self, e, rec, true, a, b, cross, dist=None):
        je = np.abs(e[a] - e[b])
        self.s["jc"] += float(je[cross].sum()); self.s["nc"] += int(cross.sum())
        self.s["jw"] += float(je[~cross].sum()); self.s["nw"] += int((~cross).sum())
        self.s["drc"] += float(np.abs(rec[a] - rec[b])[cross].sum())
        self.s["dtc"] += float(np.abs(true[a] - true[b])[cross].sum())
        if dist is not None:
            edges = np.quantile(dist, np.linspace(0, 1, 11))
            q = np.clip(np.searchsorted(edges, dist, side="right") - 1, 0, 9)
            jc = np.bincount(q[cross], weights=je[cross], minlength=10)
            nc = np.bincount(q[cross], minlength=10)
            jw = np.bincount(q[~cross], weights=je[~cross], minlength=10)
            nw = np.bincount(q[~cross], minlength=10)
            self.bins.append((jc, nc, jw, nw))

    def result(self):
        s = self.s
        out = dict(jump_ratio=(s["jc"] / max(s["nc"], 1)) / max(s["jw"] / max(s["nw"], 1), 1e-30),
                   drec_over_dtrue_cross=s["drc"] / max(s["dtc"], 1e-30), cross_pairs=s["nc"], within_pairs=s["nw"])
        if self.bins:
            jc, nc, jw, nw = (np.sum([b[i] for b in self.bins], axis=0) for i in range(4))
            ok = (nc > 0) & (nw > 0)
            out["jump_ratio_distance_matched"] = float(np.mean((jc[ok] / nc[ok]) / np.maximum(jw[ok] / nw[ok], 1e-30)))
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", nargs="+", required=True, help="name=path")
    ap.add_argument("--datasets", default="riemann2d,shear3d,cone2d,nasa_crm,team7_cc")
    ap.add_argument("--items", type=int, default=16, help="evenly spaced test items per dataset")
    ap.add_argument("--joint-root", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fig", default=None, help="PNG with zoomed |error| maps of the first two models")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    root = args.joint_root or str(default_root())
    names = [d for d in args.datasets.split(",") if d]
    res, figdata = {}, {}
    for spec in args.ckpt:
        tag, path = spec.split("=", 1)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        cfg = ck["config"]
        model = build_from_checkpoint(ck, dev)
        prec = cfg.get("precision", {}).get("precision", "bf16")
        if dev.type != "cuda" or torch.cuda.get_device_capability(dev)[0] < 8:
            prec = "fp32"
        ev = Evaluator(model, dev, prec, n_max=32)
        res[tag] = {"checkpoint": path, "step": int(ck["step"]), "precision": prec,
                    "overlap": float(model.dec.overlap), "patch_norm": bool(getattr(model.dec, "patch_norm", True)),
                    "datasets": {}}
        for name in names:
            ds = JointDataset(name, root=root)
            codec = (FieldCodec.from_record(cfg["transforms"][name]) if name in cfg.get("transforms", {})
                     else FieldCodec.from_dataset(ds))
            pou = PouCache(ds, overlap=OVERLAP, strict=True) if ds.kind == "points" else None
            n_all = ds.n_items("test")
            items = np.unique(np.linspace(0, n_all - 1, args.items).round().astype(int)).tolist()
            S = SeamAcc()
            for i in items:
                keep = []
                acc = Acc(ds.fields, ds.static_fields or [], caps=ev.caps)
                if ds.kind == "points":
                    ev.eval_point_item(ds, codec, pou, "test", i, acc, keep=keep)
                    pts = np.asarray(ds.geometry("test", i).points, np.float64)[:, :ds.dim]
                else:
                    ev.eval_grid_item(ds, codec, "test", i, acc, set(), ds.kind, keep=keep)
                    shape = tuple(int(x) for x in ds.grid_shape)
                    ga, gb, gc = grid_pairs(shape, GRID_BLOCK[len(shape)])
                for r in keep:
                    if r["static"]:
                        continue
                    t, p = np.asarray(r["true"], np.float64), np.asarray(r["pred"], np.float64)
                    if ds.kind == "points":
                        sub = pts[r["gidx"]]
                        a, b, c, dist = point_pairs(sub, np.asarray(r["leaf"]))
                        S.add(p - t, p, t, a, b, c, dist)
                        if name == "cone2d" and i == items[len(items) // 2] and r["field"] == "rho":
                            figdata.setdefault(name, {})[tag] = dict(pts=sub, e=np.abs(p - t), leaf=np.asarray(r["leaf"]))
                    else:
                        T = np.empty(int(np.prod(shape))); P = np.empty_like(T)
                        T[r["gidx"]] = t; P[r["gidx"]] = p
                        S.add(P - T, P, T, ga, gb, gc)
                        if name == "riemann2d" and i == items[len(items) // 2] and r["field"] == "rho":
                            figdata.setdefault(name, {})[tag] = dict(e=np.abs(P - T).reshape(shape))
            out = dict(items=items, **S.result())
            res[tag]["datasets"][name] = out
            print(f"[seam] {tag:12s} {name:10s} jump ratio {out['jump_ratio']:.3f}"
                  + (f" (distance-matched {out['jump_ratio_distance_matched']:.3f})"
                     if "jump_ratio_distance_matched" in out else "")
                  + f"  |d rec|/|d true| across boundaries {out['drec_over_dtrue_cross']:.3f}", flush=True)
        del model, ev
        torch.cuda.empty_cache()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(items_per_dataset=args.items, results=res), indent=1, default=float))
    print("[seam] wrote", out)
    if args.fig and len(args.ckpt) >= 2:
        make_fig(figdata, [s.split("=", 1)[0] for s in args.ckpt[:2]], Path(args.fig))


def make_fig(figdata, tags, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    fig, axs = plt.subplots(2, 2, figsize=(11, 10), dpi=150)
    if "riemann2d" in figdata:
        es = [figdata["riemann2d"][t]["e"] for t in tags]
        # the 48 x 48 window with the largest error of the first model
        e0 = es[0]
        best, (a0, b0) = -1.0, (0, 0)
        for a in range(0, e0.shape[0] - 48 + 1, 4):
            for b in range(0, e0.shape[1] - 48 + 1, 4):
                s = float(e0[a:a + 48, b:b + 48].sum())
                if s > best:
                    best, (a0, b0) = s, (a, b)
        vmax = float(np.percentile(np.concatenate([e.ravel() for e in es]), 99.5))
        for r, (t, e) in enumerate(zip(tags, es)):
            ax = axs[r, 0]
            ax.imshow(e[a0:a0 + 48, b0:b0 + 48].T, origin="lower", cmap="magma", vmin=0, vmax=vmax,
                      interpolation="nearest", extent=(a0 - 0.5, a0 + 47.5, b0 - 0.5, b0 + 47.5))
            for k in range(a0, a0 + 49, 4):
                ax.axvline(k - 0.5, color="w", lw=0.3, alpha=0.5)
            for k in range(b0, b0 + 49, 4):
                ax.axhline(k - 0.5, color="w", lw=0.3, alpha=0.5)
            ax.set_title(f"{t}: RiemannCurved density |error| (4x4 blocks in white)", fontsize=10)
            ax.set_xticks([]); ax.set_yticks([])
    if "cone2d" in figdata:
        ds = [figdata["cone2d"][t] for t in tags]
        pts = ds[0]["pts"]
        # window around the largest errors of the first model
        c = pts[np.argsort(ds[0]["e"])[-200:]].mean(0)
        w = 0.35
        m = (np.abs(pts[:, 0] - c[0]) < w) & (np.abs(pts[:, 1] - c[1]) < w)
        lo = max(float(np.percentile(np.concatenate([d["e"][m] for d in ds]), 5)), 1e-6)
        hi = float(np.percentile(np.concatenate([d["e"][m] for d in ds]), 99.5))
        for r, (t, d) in enumerate(zip(tags, ds)):
            ax = axs[r, 1]
            mm = (np.abs(d["pts"][:, 0] - c[0]) < w) & (np.abs(d["pts"][:, 1] - c[1]) < w)
            ax.scatter(d["pts"][mm, 0], d["pts"][mm, 1], c=np.maximum(d["e"][mm], lo), s=4, cmap="magma",
                       norm=LogNorm(lo, hi), linewidths=0)
            ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{t}: Cone density |error| (log), largest-error window", fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    print("[seam] wrote", path)


if __name__ == "__main__":
    main()
