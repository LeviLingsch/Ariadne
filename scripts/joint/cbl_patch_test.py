#!/usr/bin/env python
"""Zero-shot test of a joint field checkpoint on the dry 3D convective boundary layer (PyCLES, Sullivan & Patton 2011;
lab-data synthetic/ATM-CBL_3D_dry.nc: 10,000 samples x 25 times, u / v / w / temperature on 128^3) with 3D grid
blocks of 2^3 cells (as trained: a 64^3 token grid per field) and 4^3 cells (a 32^3 token grid) (25 Oct 2026).

compute (GPU): whole-domain windows (windows.grid3d_builder, crop = the full grid), one 23-bit token per block per
field, decoded at every cell; values z-scored per field with means / stds over --stat-samples snapshots (the dataset
is not in the joint registry, so there is no FieldCodec record). Relative L1 per field in physical units, and of the
anomaly (|pred - true| / |true - mean(true)|, the meaningful number for temperature ~300 K).
render (login node): truth / 2^3 / 4^3 on a horizontal slice and a vertical slice of w and temperature.
Opt-in (26 Oct 2026): --data reads another file of the same layout, e.g. the public GenCFD release on Zenodo
(10.5281/zenodo.21340739, DryConvectivePlanetaryBoundaryLayer.nc: members 0-9, bit-identical to members 0-9 here);
render --label / --data-note set the model name and a data line in the figure title.

  python scripts/joint/cbl_patch_test.py compute --out <dir>
  python scripts/joint/cbl_patch_test.py render --out <dir> --fig renders/cbl_patch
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
DATA = "/path/to/raw_data/synthetic/ATM-CBL_3D_dry.nc"
FIELDS = ["u", "v", "w", "temperature"]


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
    import h5py
    import torch
    from ariadne.joint.model import build_from_checkpoint
    from ariadne.joint.windows import KNN, OVERLAP, grid3d_builder
    EJ = load_module("eval_joint", HERE / "eval_joint.py")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model = build_from_checkpoint(ck, dev)
    model.eval()
    ev = EJ.Evaluator(model, dev, "bf16" if dev.type == "cuda" else "fp32", n_max=32)
    f = h5py.File(a.data, "r")
    samples = [int(s) for s in a.samples.split(",")]
    times = [int(t) for t in a.times.split(",")]
    stat = [int(s) for s in a.stat_samples.split(",")]
    mu, sd = {}, {}
    for fld in FIELDS:                                # z-score statistics over held-apart snapshots
        xs = np.stack([np.asarray(f[fld][s, t], np.float64) for s in stat for t in times])
        mu[fld], sd[fld] = float(xs.mean()), float(xs.std())
    log("stats", {k: (round(mu[k], 4), round(sd[k], 4)) for k in FIELDS})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, keep = [], {}
    shape = tuple(f["u"].shape[2:])
    for p in [int(b) for b in a.blocks.split(",")]:
        bld = grid3d_builder(shape, p, crop=shape[0], rim=0, overlap=OVERLAP, knn=KNN, enc_hops=0)
        log(f"blocks {p}^3: {bld.n_leaves:,} tokens per field ({round(np.prod(shape) * 32 / (23 * bld.n_leaves))}x fewer "
            f"bits than float32)")
        for s in samples:
            for t in times:
                for fld in FIELDS:
                    x = np.asarray(f[fld][s, t], np.float64)
                    y = ((x - mu[fld]) / sd[fld]).astype(np.float32)
                    w = bld.window(y, dict(ds="cbl3d", field=fld))
                    t0 = time.time()
                    preds, toks = ev.run([w])
                    q = bld.gl.carve[w["q_leaf"], w["q_slot"]]
                    xt = x.ravel()[q]
                    xp = mu[fld] + sd[fld] * preds[0]
                    r = dict(blocks=p, tokens=int(bld.n_leaves), sample=s, time=t, field=fld,
                             relL1=float(100 * np.abs(xp - xt).sum() / np.abs(xt).sum()),
                             relL1_anomaly=float(100 * np.abs(xp - xt).sum() / np.abs(xt - xt.mean()).sum()),
                             relL2=float(100 * np.sqrt(((xp - xt) ** 2).sum() / (xt ** 2).sum())), seconds=time.time() - t0)
                    rows.append(r)
                    log(f"p{p} s{s} t{t} {fld:11s} relL1 {r['relL1']:.3f}% anomaly {r['relL1_anomaly']:.2f}% "
                        f"({r['seconds']:.1f} s)")
                    if s == samples[0] and t == times[-1]:
                        full = np.empty(x.size)
                        full[q] = xp
                        keep[f"p{p}_{fld}"] = full.reshape(x.shape).astype(np.float32)
                        keep[f"true_{fld}"] = x.astype(np.float32)
    rec = dict(ckpt=a.ckpt, samples=samples, times=times, mu=mu, sd=sd, rows=rows)
    if a.data != DATA:
        rec.update(data=a.data, stat_samples=stat)
    (out / "rows.json").write_text(json.dumps(rec, indent=1))
    np.savez_compressed(out / "fields.npz", **keep)
    log("done")


def render(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(a.out)
    js = json.loads((out / "rows.json").read_text())
    z = np.load(out / "fields.npz")
    rows = js["rows"]
    blocks = sorted({r["blocks"] for r in rows})
    ex = None
    if a.extra:                                       # opt-in: one more run's panels (e.g. a fine-tuned checkpoint)
        ed = Path(a.extra)
        ex = dict(rows=json.loads((ed / "rows.json").read_text())["rows"], z=np.load(ed / "fields.npz"),
                  p=a.extra_blocks, label=a.extra_label)
    md = ["| field | " + " | ".join(f"{p}^3 blocks ({next(r['tokens'] for r in rows if r['blocks'] == p):,} tokens): "
                                     "relL1 / anomaly relL1" for p in blocks)
          + (f" | {ex['label']}: relL1 / anomaly relL1" if ex else "") + " |",
          "|---|" + "---|" * (len(blocks) + bool(ex))]
    for fld in FIELDS:
        cells = []
        for p in blocks:
            sel = [r for r in rows if r["blocks"] == p and r["field"] == fld]
            cells.append(f"{np.mean([r['relL1'] for r in sel]):.3f}% / {np.mean([r['relL1_anomaly'] for r in sel]):.2f}%")
        if ex:
            sel = [r for r in ex["rows"] if r["blocks"] == ex["p"] and r["field"] == fld]
            cells.append(f"{np.mean([r['relL1'] for r in sel]):.3f}% / {np.mean([r['relL1_anomaly'] for r in sel]):.2f}%")
        md.append(f"| {fld} | " + " | ".join(cells) + " |")
    txt = "\n".join(md)
    (out / ("table" + (f"_{a.tag}" if a.tag else "") + ".md")).write_text(txt + "\n")
    print(txt)
    show = ["w", "temperature"]
    nrow, ncol = 2 * len(show), 1 + len(blocks) + bool(ex)
    fig, axs = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 3.2 * nrow + 0.8), dpi=130, squeeze=False)
    for i, fld in enumerate(show):
        tv = z[f"true_{fld}"]
        k = int(np.argmax(np.std(tv, axis=(0, 1))))          # the height with the most structure
        for j, (lab, cut) in enumerate((("horizontal slice", lambda a_: a_[:, :, k].T),
                                       ("vertical slice", lambda a_: a_[:, a_.shape[1] // 2, :].T))):
            r = 2 * i + j
            lo, hi = np.percentile(cut(tv), [1, 99])
            panels = [("truth", tv)] + [(f"{p}^3 blocks" + (", zero-shot" if ex else ""), z[f"p{p}_{fld}"])
                                        for p in blocks]
            if ex:
                panels.append((ex["label"], ex["z"][f"p{ex['p']}_{fld}"]))
            for c, (name, arr) in enumerate(panels):
                ax = axs[r][c]
                ax.imshow(cut(arr), origin="lower", cmap="RdBu_r" if fld == "w" else "viridis", vmin=lo, vmax=hi,
                          interpolation="nearest", aspect="auto")
                ax.set_xticks([]); ax.set_yticks([])
                tt = f"{fld}, {lab}" + (f" (z index {k})" if j == 0 else "") + f"\n{name}"
                if c:
                    src, p = (rows, blocks[c - 1]) if c <= len(blocks) else (ex["rows"], ex["p"])
                    sel = [rr for rr in src if rr["blocks"] == p and rr["field"] == fld and rr["sample"] == js["samples"][0]
                           and rr["time"] == js["times"][-1]]
                    tt += f": relL1 {sel[0]['relL1']:.3f}%, anomaly {sel[0]['relL1_anomaly']:.2f}%"
                ax.set_title(tt, fontsize=8)
    fig.suptitle(f"Dry 3D convective boundary layer (PyCLES, 128^3), sample {js['samples'][0]} at time index "
                 f"{js['times'][-1]}" + (f" {a.data_note}" if a.data_note else "")
                 + f"\nzero-shot reconstruction by {a.label or Path(js['ckpt']).parent.name}"
                 + (f" and {ex['label']}" if ex else "") + ", one 23-bit token per block per field", fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fd = Path(a.fig)
    fd.mkdir(parents=True, exist_ok=True)
    name = "cbl_patch_slices" + (f"_{a.tag}" if a.tag else "") + ".png"
    fig.savefig(fd / name, facecolor="white")
    log("wrote", fd / name)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["compute", "render"])
    ap.add_argument("--ckpt", default="/path/to/work/ariadne/AE/Ariadne_v2q_F_vq8192/ckpt_final.pt")
    ap.add_argument("--samples", default="9990,9993,9996", help="snapshots tested (sample indices)")
    ap.add_argument("--times", default="12,24", help="time indices tested")
    ap.add_argument("--stat-samples", default="100,2000,4000,6000,8000", help="snapshots for the z-score statistics")
    ap.add_argument("--blocks", default="2,4", help="3D grid block edge in cells")
    ap.add_argument("--out", default="/path/to/scratch/ariadne/cbl_patch")
    ap.add_argument("--fig", default="renders/cbl_patch")
    ap.add_argument("--extra", default=None, help="render: another compute --out dir whose panels are added")
    ap.add_argument("--extra-label", default="4^3 blocks, fine-tuned", help="render: its panel label")
    ap.add_argument("--extra-blocks", type=int, default=4, help="render: its block size")
    ap.add_argument("--tag", default="", help="render: figure / table name suffix")
    ap.add_argument("--data", default=DATA, help="compute: netCDF of the same layout (opt-in; default the lab copy)")
    ap.add_argument("--label", default=None, help="render: model name in the title (default: checkpoint run dir)")
    ap.add_argument("--data-note", default=None, help="render: text appended to the title's data line")
    a = ap.parse_args()
    compute(a) if a.mode == "compute" else render(a)


if __name__ == "__main__":
    main()
