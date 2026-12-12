#!/usr/bin/env python
"""One grid test item reconstructed by Phaedra and by Ariadne with the encoder's tokens and with searched tokens
(21 Oct 2026; field_token_search.py), side by side with the truth and the error maps.

Phaedra = the native 2D Phaedra fine-tuned on Ariadne's grid data at matched tokens / bits
(cnn_matched_eval.CNNs "p2d", $AE/CNN_ft_p2d/best.pt; 1024 tokens per 128^2 field, as Ariadne). All three see
Ariadne's FieldCodec values. Relative L1 in % per field, as the report.

  python scripts/joint/field_search_render.py --dataset riemann2d --item 2639 --fig renders/field_search
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
CKPT = "/path/to/work/ariadne/AE/Ariadne_v2q_F_vq8192/ckpt_final.pt"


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


def compute(a):
    import torch
    from ariadne.joint.format import JointDataset, default_root
    from ariadne.joint.mixture import prepare
    from ariadne.joint.model import build_from_checkpoint
    from ariadne.joint.transforms import FieldCodec
    from ariadne.joint.windows import collate_windows
    EJ = load_module("eval_joint", HERE / "eval_joint.py")
    TS = load_module("token_search", HERE / "token_search.py")
    CM = load_module("cnn_matched_eval", HERE / "cnn_matched_eval.py")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model = build_from_checkpoint(ck, dev)
    model.eval()
    ev = EJ.Evaluator(model, dev, "bf16" if dev.type == "cuda" else "fp32")
    ts = TS.TokenSearch(SimpleNamespace(model=model, dev=dev))
    ds = JointDataset(a.dataset, root=default_root())
    tr = ck["config"].get("transforms", {})
    codec = FieldCodec.from_record(tr[a.dataset]) if a.dataset in tr else FieldCodec.from_dataset(ds)
    bld = ev.grid_builder(ds)
    it = ds.item("test", a.item)
    x = np.asarray(it["values"], np.float64)
    fields = list(ds.fields)
    shape = tuple(ds.grid_shape)
    rec = {k: np.zeros((len(fields),) + shape) for k in ("ariadne", "ariadne_search", "phaedra")}
    info = {}
    for fi, f in enumerate(fields):
        y = codec.forward(f, x[fi])
        w = bld.window(y, dict(ds=ds.name, field=f))
        b = prepare(collate_windows([w]), dev)
        q = bld.gl.carve[w["q_leaf"], w["q_slot"]]
        t0 = time.time()
        z0, z, si = TS.search_batch(ts, b, np.asarray(y, np.float64).ravel()[q], a.topk, sweeps=a.sweeps)
        for k, zz in (("ariadne", z0), ("ariadne_search", z)):
            full = np.empty(int(np.prod(shape)))
            full[q] = codec.inverse(f, ts.decode(zz, b).double().cpu().numpy())
            rec[k][fi] = full.reshape(shape)
        info[f] = dict(changed=si["changed"], loss=si["loss"], search_s=time.time() - t0)
        log(f"{f}: search {time.time() - t0:.0f} s, {100 * si['changed']:.0f}% of tokens changed")
    cnn = CM.CNNs(dev)
    Y = np.stack([codec.forward(f, x[fi], np.float64) for fi, f in enumerate(fields)])
    ry = cnn.recon("p2d", Y)
    rec["phaedra"] = np.stack([codec.inverse(f, ry[fi]) for fi, f in enumerate(fields)])
    rel = {k: {f: float(100 * np.abs(r[fi] - x[fi]).sum() / np.abs(x[fi]).sum()) for fi, f in enumerate(fields)}
           for k, r in rec.items()}
    meta = dict(dataset=a.dataset, item=a.item, member=int(it["member"]), time=int(it["time"]), fields=fields,
                relL1=rel, search=info, ckpt=a.ckpt, phaedra=str(CM.FT["p2d"]))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{a.dataset}_{a.item}.npz", meta=json.dumps(meta), truth=x, **rec)
    log("relL1 %:", json.dumps(rel))


def render(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    z = np.load(Path(a.out) / f"{a.dataset}_{a.item}.npz")
    meta = json.loads(str(z["meta"]))
    fields = meta["fields"]
    truth = z["truth"]
    cols = [("phaedra", "Phaedra (2D, matched tokens / bits)"), ("ariadne", "Ariadne, the encoder's tokens"),
            ("ariadne_search", "Ariadne, searched tokens (same bits)")]
    nr, nc = len(fields), 1 + 2 * len(cols)
    fig, axs = plt.subplots(nr, nc, figsize=(2.55 * nc, 2.6 * nr + 0.8), dpi=140, squeeze=False)
    zx = [int(v) for v in a.zoom.split(",")] if a.zoom else None
    for r, f in enumerate(fields):
        tv = truth[r]
        lo, hi = np.percentile(tv, [0.5, 99.5])
        cmap = "RdBu_r" if f in ("u", "v", "w", "mx", "my") else "viridis"
        errs = [np.abs(z[k][r] - tv) for k, _ in cols]
        emax = max(np.percentile(e, 99.5) for e in errs)
        sl = (slice(zx[2], zx[3]), slice(zx[0], zx[1])) if zx else (slice(None), slice(None))
        panels = [("truth", tv[sl], dict(cmap=cmap, vmin=lo, vmax=hi), f"{f}: truth")]
        for k, lab in cols:
            panels.append((k, z[k][r][sl], dict(cmap=cmap, vmin=lo, vmax=hi),
                           f"{lab}\nrel-L1 {meta['relL1'][k][f]:.2f}%"))
        for (k, lab), e in zip(cols, errs):
            panels.append((k, e[sl], dict(cmap="magma", vmin=0, vmax=emax), f"|error| {lab.split(',')[0].split(' (')[0]}"
                           + (", searched" if k == "ariadne_search" else (", encoder" if k == "ariadne" else ""))))
        for c, (_, img, kw, tt) in enumerate(panels):
            ax = axs[r][c]
            ax.imshow(img, origin="lower", interpolation="nearest", **kw)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(tt, fontsize=7.5)
    sm = meta["search"]
    ch = np.mean([v["changed"] for v in sm.values()])
    fig.suptitle(f"{meta['dataset']} test item {meta['item']} (member {meta['member']}, t = {meta['time']})"
                 + (f", zoom x {zx[0]}-{zx[1]}, y {zx[2]}-{zx[3]}" if zx else "") + ": Phaedra vs Ariadne, 1024 tokens per "
                 f"field each; searched tokens = the same codebook re-chosen by decoded error ({100 * ch:.0f}% changed)",
                 fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    p = Path(a.fig) / f"field_search_{meta['dataset']}_{meta['item']}{'_zoom' if zx else ''}.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, facecolor="white")
    plt.close(fig)
    log("wrote", p)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["compute", "render"])
    ap.add_argument("--dataset", default="riemann2d")
    ap.add_argument("--item", type=int, default=2639)
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--topk", type=int, default=16)
    ap.add_argument("--sweeps", type=int, default=2)
    ap.add_argument("--zoom", default="", help="render: x0,x1,y0,y1 crop")
    ap.add_argument("--out", default="/path/to/scratch/ariadne/field_search/render")
    ap.add_argument("--fig", default="renders/field_search")
    a = ap.parse_args()
    compute(a) if a.mode == "compute" else render(a)


if __name__ == "__main__":
    main()
