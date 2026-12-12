#!/usr/bin/env python
"""One test sample per dataset, reconstructed by a joint checkpoint from the encoder's own tokens, WITH and WITHOUT
quantization (24 Oct 2026; a quick look across the datasets, not an eval).

compute (GPU): per dataset the middle test item, rebuilt whole by eval_joint.Evaluator (as the eval does) twice: with
the quantized tokens, and with the continuous encoder embedding (eval_joint.bypass_quantization: the l2-normalised
pre-snap morphology vector + the unrounded amplitude). Relative L1 per field in physical units, sum |pred - true| /
sum |true| over the item -> <out>/<dataset>.npz.
render (login node): one figure per data type: rows = datasets, columns = truth / quantized / continuous of the first
field (2D grids: the field; 3D grids: the z slice where the truth varies most; 2D meshes: the points; surfaces: a 3D
view; volumes: a slab around the mid plane, zoomed to where its points are). Colour range: the shown truth's 1-99 %. Titles carry the field's relative L1 and the mean over the item's fields.

  JOINT_REGISTRY=ariadne/joint/registry_new_shapes.yaml python scripts/joint/sample_recon_figure.py compute \\
      --ckpt $AE/Ariadne_public_fields_geo/ckpt_step180000.pt --out <dir>
  python scripts/joint/sample_recon_figure.py render --out <dir> --fig renders/sample_recon
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
TYPES = ["grid2d", "grid3d", "mesh2d", "surface3d", "volume3d"]
TYPE_TITLE = {"grid2d": "2D grids", "grid3d": "3D grids (the z slice where the truth varies most)", "mesh2d": "2D meshes",
              "surface3d": "3D surfaces", "volume3d": "3D volumes (slab around the mid plane)"}


def load_module(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def rel_l1(p, t):
    return float(100 * np.abs(p - t).sum() / max(np.abs(t).sum(), 1e-30))


def compute(a):
    import torch
    import ariadne.joint.model as JM
    from ariadne.joint.format import JointDataset, default_root
    from ariadne.joint.model import build_from_checkpoint
    from ariadne.joint.pou_cache import PouCache
    from ariadne.joint.registry import load_registry
    from ariadne.joint.transforms import FieldCodec
    from ariadne.joint.windows import OVERLAP
    EJ = load_module("eval_joint", HERE / "eval_joint.py")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = build_from_checkpoint(ck, dev)
    model.eval()
    ev = EJ.Evaluator(model, dev, "bf16" if dev.type == "cuda" else "fp32", n_max=a.n_max)
    q_fn = JM.quantize                                 # the model's quantizer ...
    EJ.bypass_quantization()
    c_fn = JM.quantize                                 # ... and the continuous one (eval_joint --bypass-quant)
    JM.quantize = q_fn
    reg = load_registry()
    names = [n for n in (a.datasets.split(",") if a.datasets else cfg["datasets"]) if n]
    root = a.joint_root or str(default_root())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in names:
        f = out / f"{name}.npz"
        if f.exists():
            continue
        t0 = time.time()
        ds = JointDataset(name, root=root)
        typ = reg[name]["type"]
        codec = FieldCodec.from_record(cfg["transforms"][name])
        pou = PouCache(ds, overlap=OVERLAP, strict=True) if ds.kind == "points" else None
        i = ds.n_items("test") // 2
        res = {}
        for mode, fn in (("quant", q_fn), ("cont", c_fn)):
            JM.quantize = fn
            keep = []
            acc = EJ.Acc(ds.fields, ds.static_fields or [], caps=ev.caps)
            with torch.no_grad():
                if ds.kind == "grid":
                    ev.eval_grid_item(ds, codec, "test", i, acc, set(), typ, keep=keep)
                else:
                    ev.eval_point_item(ds, codec, pou, "test", i, acc, keep=keep, n_max=a.n_max)
            res[mode] = [k for k in keep if not k["static"]]
        JM.quantize = q_fn
        fields = [k["field"] for k in res["quant"]]
        z = dict(type=typ, item=i, fields=json.dumps(fields), kind=ds.kind, grid_shape=np.asarray(ds.grid_shape or [0]),
                 member=int(res["quant"][0]["member"]), time=int(res["quant"][0]["time"]))
        if ds.kind != "grid":
            z["points"] = np.asarray(ds.geometry("test", i).points, np.float32)
        rq, rc = {}, {}
        for kq, kc in zip(res["quant"], res["cont"]):
            fld = kq["field"]
            z[f"{fld}__true"] = kq["true"].astype(np.float32)
            z[f"{fld}__quant"] = kq["pred"].astype(np.float32)
            z[f"{fld}__cont"] = kc["pred"].astype(np.float32)
            z[f"{fld}__gidx"] = np.asarray(kq["gidx"], np.int64)
            rq[fld], rc[fld] = rel_l1(kq["pred"], kq["true"]), rel_l1(kc["pred"], kc["true"])
        z["relL1"] = json.dumps(dict(quant=rq, cont=rc))
        np.savez_compressed(f, **z)
        log(f"{typ:9s} {name:20s} item {i}: relL1 % quant " + " ".join(f"{k} {v:.2f}" for k, v in rq.items())
            + " | continuous " + " ".join(f"{k} {v:.2f}" for k, v in rc.items()) + f" ({time.time() - t0:.0f} s)")
    log("done")


def render(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out, fig_dir = Path(a.out), Path(a.fig)
    fig_dir.mkdir(parents=True, exist_ok=True)
    data = {}
    for f in sorted(out.glob("*.npz")):
        z = np.load(f)
        data.setdefault(str(z["type"]), []).append((f.stem, z))
    rng = np.random.default_rng(0)
    for typ in TYPES:
        rows = data.get(typ, [])
        if not rows:
            continue
        three_d = typ == "surface3d"
        fig = plt.figure(figsize=(12.5, 3.5 * len(rows) + 0.6), dpi=130)
        for r, (name, z) in enumerate(rows):
            fields = json.loads(str(z["fields"]))
            rel = json.loads(str(z["relL1"]))
            fld = fields[0]
            vals = {k: np.asarray(z[f"{fld}__{k}"], np.float64) for k in ("true", "quant", "cont")}
            mq, mc = np.mean(list(rel["quant"].values())), np.mean(list(rel["cont"].values()))
            titles = {"true": f"{name}: {fld} (truth)\ntest item {int(z['item'])}, {len(fields)} field(s)",
                      "quant": f"quantized tokens\n{fld} {rel['quant'][fld]:.2f}% (mean over fields {mq:.2f}%)",
                      "cont": f"continuous embedding (no quantization)\n{fld} {rel['cont'][fld]:.2f}% (mean {mc:.2f}%)"}
            gidx = np.asarray(z[f"{fld}__gidx"])
            pts = np.asarray(z["points"], np.float64) if "points" in z.files else None
            sel = None
            if pts is not None:
                P = pts[gidx]
                if typ == "volume3d":                  # a slab around the mid plane of the second axis
                    mid = np.median(P[:, 1])
                    w = 0.02 * float(np.ptp(P[:, 1]) or 1.0)
                    sel = np.flatnonzero(np.abs(P[:, 1] - mid) < w)
                    if len(sel) < 2000:
                        sel = np.argsort(np.abs(P[:, 1] - mid))[:20000]
                else:
                    sel = np.arange(len(P))
                if len(sel) > a.max_points:
                    sel = np.sort(rng.choice(sel, a.max_points, replace=False))
            slc = None
            if typ == "grid3d":                        # the z slice where the truth varies most
                shape = tuple(int(sz) for sz in z["grid_shape"])
                full = np.full(int(np.prod(shape)), np.nan)
                full[gidx] = vals["true"]
                slc = int(np.nanargmax(np.nanstd(full.reshape(shape), axis=(0, 1))))
                shown = full.reshape(shape)[:, :, slc].ravel()
            elif sel is not None:
                shown = vals["true"][sel]
            else:
                shown = vals["true"]
            lo, hi = np.nanpercentile(shown, [1, 99])
            if hi <= lo:
                hi = lo + 1e-12
            for c, k in enumerate(("true", "quant", "cont")):
                ax = fig.add_subplot(len(rows), 3, 3 * r + c + 1, projection="3d" if three_d else None)
                v = vals[k]
                if typ in ("grid2d", "grid3d"):
                    shape = tuple(int(s) for s in z["grid_shape"])
                    full = np.full(int(np.prod(shape)), np.nan)
                    full[gidx] = v
                    img = full.reshape(shape)
                    if typ == "grid3d":
                        img = img[:, :, slc]
                    ax.imshow(img.T, origin="lower", cmap="viridis", vmin=lo, vmax=hi, interpolation="nearest")
                    ax.set_xticks([]); ax.set_yticks([])
                elif three_d:
                    ax.scatter(P[sel, 0], P[sel, 1], P[sel, 2], c=v[sel], s=0.3, cmap="viridis", vmin=lo, vmax=hi,
                               linewidths=0)
                    ax.view_init(elev=22, azim=-60)
                    ax.set_box_aspect(np.ptp(P[sel], 0) + 1e-9)
                    ax.set_axis_off()
                else:                                  # 2D meshes: (x, y); volumes: the slab in (x, z)
                    xi, yi = (0, 1) if typ == "mesh2d" else (0, 2)
                    ax.scatter(P[sel, xi], P[sel, yi], c=v[sel], s=0.6 if len(sel) > 20000 else 2.0, cmap="viridis",
                               vmin=lo, vmax=hi, linewidths=0)
                    if typ == "volume3d":              # zoom to where the slab's points are (far fields are huge)
                        ax.set_xlim(*np.percentile(P[sel, xi], [3, 97]))
                        ax.set_ylim(*np.percentile(P[sel, yi], [3, 97]))
                    ax.set_aspect("equal")
                    ax.set_xticks([]); ax.set_yticks([])
                ax.set_title(titles[k], fontsize=8.5)
        fig.suptitle(f"{TYPE_TITLE[typ]}: one test sample per dataset\nreconstructed from the encoder's own tokens "
                     f"(quantized) and from its continuous embedding (no quantization)\n{a.label}; relative L1 in % "
                     f"(physical units, whole item)", fontsize=9.5)
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.9 / (3.5 * len(rows) + 0.6)))
        p = fig_dir / f"sample_recon_{typ}.png"
        fig.savefig(p, facecolor="white")
        plt.close(fig)
        log("wrote", p)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["compute", "render"])
    ap.add_argument("--ckpt", default="/path/to/work/ariadne/AE/Ariadne_public_fields_geo/ckpt_last.pt")
    ap.add_argument("--datasets", default="", help="comma list (default: the checkpoint's training datasets)")
    ap.add_argument("--joint-root", default=None)
    ap.add_argument("--n-max", type=int, default=32)
    ap.add_argument("--max-points", type=int, default=60000, help="render: points drawn per panel")
    ap.add_argument("--label", default="", help="render: checkpoint description for the title")
    ap.add_argument("--out", default="/path/to/scratch/ariadne/sample_recon")
    ap.add_argument("--fig", default="renders/sample_recon")
    a = ap.parse_args()
    compute(a) if a.mode == "compute" else render(a)


if __name__ == "__main__":
    main()
