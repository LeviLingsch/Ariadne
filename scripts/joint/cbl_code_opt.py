#!/usr/bin/env python
"""Latent settings of a joint field checkpoint on the dry 3D convective boundary layer with 4^3-cell blocks (27 Oct 2026):
how much of the 4^3 error is the encoder's, how much the decoder's? code_opt_eval.py's four settings, on the CBL:

  quant      the encoder's tokens (= cbl_patch_test.py compute)
  cont       the encoder's continuous embedding, no quantization (eval_joint --bypass-quant)
  cont_opt   continuous embeddings optimised through the frozen decoder (Adam, --steps, warm-up + cosine, best kept)
  quant_opt  tokens re-chosen by the decoded error (soft-to-hard annealing + one polish sweep); --no-qopt skips it
             (then quant_opt is only the better of the encoder's tokens and the snapped optimum: not reported)

The optimisation is code_opt_eval.build_evaluator's CodeOptEvaluator, unchanged: its compute() on the snapshot's four
field windows. Data, windows and statistics are cbl_patch_test.py compute's: whole-domain windows (grid3d_builder, crop =
the full grid, one token per --block^3 block and field), values z-scored with the --stat-samples statistics (a z-score
FieldCodec stand-in). Objective = code_opt_eval's, relative L1 in physical units per window (field); it has the same
numerator as the anomaly relative L1 reported (sum |pred - true| / sum |true - mean(true)|).

compute (GPU): --samples x --times snapshots -> <out>/rows.jsonl, one line per snapshot (resumable; per field and
  setting relL1 / anomaly relL1 / relL2, the optimisation diagnostics, timings, peak memory); the four predictions of the
  first sample at the last time (cbl_patch_test.py's figure snapshot) -> <out>/fields.npz. --max-minutes: no new snapshot once the next would end after that.
report: --runs label=dir,... -> --fig/table.md, summary.json and cbl_code_opt_slices.png (the first snapshot).

Opt-in (7 Nov 2026, Table 1's CBL row): code_opt_eval.py's speed-up flags pass through (--fast-decode --compile
--sweep-local ...; Table 1's recipe c_a50sl = --steps 0 --qopt anneal --anneal-steps 50 --anneal-from cont --sweeps 1
--fast-decode --compile --sweep-local), and --frame-grid F lays the leaves out with dx = 1/F (cbl_frame.py's frame;
64 = the training h = 1/64 at 2^3 blocks). Defaults unchanged.

  python scripts/joint/cbl_code_opt.py compute --ckpt <ckpt> --data <nc> --out <dir>
  python scripts/joint/cbl_code_opt.py report --runs "zero-shot=<dir>,fine-tuned=<dir>" --fig renders/cbl_patch_public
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

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
FIELDS = ["u", "v", "w", "temperature"]
MODES = ("quant", "quant_opt", "cont", "cont_opt")
TITLE = {"quant": "quantized, encoder tokens", "quant_opt": "quantized, optimised tokens",
         "cont": "continuous, encoder embedding", "cont_opt": "continuous, optimised embedding"}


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


class ZCodec:
    """FieldCodec.params for z-scored fields: x = center + scale * y (kind none)."""

    def __init__(self, mu, sd):
        self.mu, self.sd = mu, sd

    def params(self, f):
        return (0.0, 1.0, float(self.mu[f]), float(self.sd[f]), 0.0)


def metrics(xp, xt):
    e = np.abs(xp - xt).sum()
    return dict(relL1=float(100 * e / np.abs(xt).sum()), relL1_anomaly=float(100 * e / np.abs(xt - xt.mean()).sum()),
                relL2=float(100 * np.sqrt(((xp - xt) ** 2).sum() / (xt ** 2).sum())))


def compute(a):
    import h5py
    import torch
    from ariadne.joint.model import build_from_checkpoint
    from ariadne.joint.windows import KNN, OVERLAP, grid3d_builder
    EJ = load_module("eval_joint", HERE / "eval_joint.py")
    TS = load_module("token_search", HERE / "token_search.py")
    CO = load_module("code_opt_eval", HERE / "code_opt_eval.py")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False                 # as code_opt_eval.compute
    torch.backends.cudnn.allow_tf32 = False
    if a.no_qopt:
        a.qopt, a.topk = "snap", 0
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = build_from_checkpoint(ck, dev)
    model.eval()
    precision = cfg.get("precision", {}).get("precision", "bf16") if dev.type == "cuda" else "fp32"
    Ev, _ = CO.build_evaluator(EJ, TS, torch, model, dev, a)
    ev = Ev(model, dev, precision, n_max=32, chunk=a.chunk)
    f = h5py.File(a.data, "r")
    samples = [int(s) for s in a.samples.split(",")]
    times = [int(t) for t in a.times.split(",")]
    stat = [int(s) for s in a.stat_samples.split(",")]
    stat_t = [int(t) for t in a.stat_times.split(",")]
    mu, sd = {}, {}
    for fld in FIELDS:                                # cbl_patch_test.py compute's statistics (the same snapshots)
        xs = np.stack([np.asarray(f[fld][s, t], np.float64) for s in stat for t in stat_t])
        mu[fld], sd[fld] = float(xs.mean()), float(xs.std())
    log("stats", {k: (round(mu[k], 4), round(sd[k], 4)) for k in FIELDS})
    ev.codec = ZCodec(mu, sd)
    shape = tuple(f["u"].shape[2:]) if not a.sub else (a.sub,) * 3
    cut = (slice(0, shape[0]), slice(0, shape[1]), slice(0, shape[2]))
    if a.frame_grid and a.frame_grid != shape[0]:    # opt-in leaf-size frame (cbl_frame.py): dx = 1 / frame_grid
        from ariadne.dataloader.region_patches_3d import volume_geometry
        from ariadne.joint.windows import Grid3DBuilder
        bld = Grid3DBuilder(shape, a.block, crop=shape[0], rim=0, overlap=OVERLAP, knn=KNN, enc_hops=0)
        bld.gl, bld.geo = volume_geometry(shape, a.block, 1.0 / a.frame_grid, OVERLAP, KNN)
    else:
        bld = grid3d_builder(shape, a.block, crop=shape[0], rim=0, overlap=OVERLAP, knn=KNN, enc_hops=0)
    settings = dict(block=a.block, steps=a.steps, warmup=a.warmup, lr_m=a.lr_m, lr_a=a.lr_a, qopt=a.qopt,
                    topk=a.topk, amp_steps=a.amp_steps, sweeps=a.sweeps, precision=precision,
                    ckpt=str(Path(a.ckpt).resolve()), step=int(ck["step"]), data=a.data, stat_samples=stat,
                    stat_times=stat_t)
    if a.sub:
        settings["sub"] = a.sub
    if a.frame_grid:
        settings["frame_grid"] = a.frame_grid
    for k in ("fast_decode", "compile", "sweep_local"):    # opt-in speed-ups, recorded only when on
        if getattr(a, k):
            settings[k] = True
    if a.qopt == "anneal":
        settings.update(anneal_steps=a.anneal_steps, anneal_k=a.anneal_k, kappa=a.kappa, anneal_lr_m=a.anneal_lr_m,
                        anneal_lr_a=a.anneal_lr_a, anneal_every=a.anneal_every, anneal_from=a.anneal_from)
    log(f"{a.ckpt} step {ck['step']}; {a.block}^3 blocks: {bld.n_leaves:,} tokens per field; settings {settings}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fr = out / "rows.jsonl"
    done = set()
    if fr.exists():
        for line in fr.read_text().splitlines():
            r = json.loads(line)
            if r.get("settings") == settings:
                done.add((r["sample"], r["time"]))
    snaps = [(s, t) for s in samples for t in times]
    keep_at = (tuple(int(x) for x in a.keep_at.split(":")) if a.keep_at   # the snapshot of cbl_patch_test.py's figures
               else (samples[0], times[-1]))
    todo = [st for st in snaps if st not in done]
    log(f"{len(snaps)} snapshots, {len(done)} done, {len(todo)} to do")
    t_job, last = time.time(), 0.0
    for s, t in todo:
        if a.max_minutes and (time.time() - t_job + last) / 60 > a.max_minutes:
            log(f"--max-minutes {a.max_minutes}: the next snapshot would end after it; stopping")
            break
        t0 = time.time()
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        xs = {fld: np.asarray(f[fld][s, t], np.float64)[cut] for fld in FIELDS}
        wins = [bld.window(((xs[fld] - mu[fld]) / sd[fld]).astype(np.float32), dict(ds="cbl3d", field=fld))
                for fld in FIELDS]
        ev.mode, ev.cache, ev.ptr, ev.diag = "compute", [], 0, []
        rec = ev.compute(wins)
        res, keep = {}, {}
        for j, (fld, w) in enumerate(zip(FIELDS, wins)):
            q = bld.gl.carve[w["q_leaf"], w["q_slot"]]
            xt = xs[fld].ravel()[q]
            res[fld] = {}
            for m in MODES:
                xp = mu[fld] + sd[fld] * rec["preds"][m][j]
                res[fld][m] = metrics(xp, xt)
                if (s, t) == keep_at:
                    full = np.empty(xs[fld].size)
                    full[q] = xp
                    keep[f"{m}_{fld}"] = full.reshape(xs[fld].shape).astype(np.float32)
            if (s, t) == keep_at:
                keep[f"true_{fld}"] = xs[fld].astype(np.float32)
        if keep:
            np.savez_compressed(out / "fields.npz", sample=s, time=t, block=a.block, **keep)
        peak = torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == "cuda" else 0.0
        last = time.time() - t0
        row = dict(sample=s, time=t, block=a.block, tokens=int(bld.n_leaves), settings=settings, fields=res,
                   diag=ev.diag, seconds=last, peak_gb=peak,
                   gpu=torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu")
        data = (json.dumps(row) + "\n").encode()        # one append per row: jobs on other snapshots share the file
        fd = os.open(fr, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            n = os.write(fd, data)
            if n != len(data):
                raise OSError(f"short append to {fr}: {n} of {len(data)} bytes")
        finally:
            os.close(fd)
        for fld in FIELDS:
            log(f"  s{s} t{t} {fld:11s} anomaly relL1: " + " | ".join(f"{m} {res[fld][m]['relL1_anomaly']:.2f}%"
                                                                    for m in MODES))
        secs = [d["seconds"] for d in ev.diag]
        log(f"  s{s} t{t}: {last / 60:.1f} min (cont_opt {sum(x['cont_opt'] for x in secs) / 60:.1f}, quant_opt "
            f"{sum(x['quant_opt'] for x in secs) / 60:.1f}), peak {peak:.1f} GB")
    log("done")


def report(a):
    runs = [tuple(x.split("=", 1)) for x in a.runs.split(",")]
    data = {}
    for lab, d in runs:
        rows = [json.loads(line) for line in (Path(d) / "rows.jsonl").read_text().splitlines()]
        qo = rows[0]["settings"].get("topk", 0) > 0 and rows[0]["settings"].get("sweeps", 0) > 0
        modes = [m for m in MODES if m != "quant_opt" or qo]
        per = {fld: {m: float(np.mean([r["fields"][fld][m]["relL1_anomaly"] for r in rows])) for m in modes}
               for fld in FIELDS}
        by_t = {fld: {m: {str(t): float(np.mean([r["fields"][fld][m]["relL1_anomaly"] for r in rows if r["time"] == t]))
                          for t in sorted({r["time"] for r in rows})} for m in modes} for fld in FIELDS}
        hist = [h for r in rows for dg in r["diag"] for h in [dg["cont_hist"]]]
        h = np.mean([np.asarray(x) / x[0] for x in hist], axis=0) if hist else None
        data[lab] = dict(dir=d, n=len(rows), snapshots=[[r["sample"], r["time"]] for r in rows], modes=modes,
                         anomaly_relL1=per, by_time=by_t, settings=rows[0]["settings"],
                         minutes_per_snapshot=float(np.median([r["seconds"] for r in rows]) / 60),
                         peak_gb=float(max(r["peak_gb"] for r in rows)), gpu=sorted({r.get("gpu", "") for r in rows}),
                         cont_opt_objective_vs_step=({str(k): float(h[k]) for k in sorted({0, 50, 100, 200, 300, len(h) - 1})
                                                     if k < len(h)}
                                                     if h is not None else None))
    fd = Path(a.fig)
    fd.mkdir(parents=True, exist_ok=True)
    ref = None
    if a.ref:                                         # opt-in reference row: cbl_patch_test.py's summary at --ref-block
        R = json.loads(Path(a.ref).read_text())["public"]
        ref = {fld: float(R[fld][str(a.ref_block)]) for fld in FIELDS}
    paper = {"quant": "quantized, encoder", "quant_opt": "quantized, optimized", "cont": "continuous, encoder",
             "cont_opt": "continuous, optimized"}
    blk = data[runs[0][0]]["settings"]["block"]
    vel = lambda v: float(np.mean([v["u"], v["v"], v["w"]]))
    md = [f"Anomaly relative L1 (%), sum |pred - true| / sum |true - mean(true)| per snapshot and field, mean over the "
          "snapshots. The optimizations minimize the decoded error of each snapshot and field (code_opt_eval.py's "
          "settings of the four-setting table); the encoder's tokens are the standard evaluation.", "",
          "| | u | v | w | temperature | velocity (mean of u, v, w) |", "|---|---|---|---|---|---|"]
    tex = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule", r" & $u$ & $v$ & $w$ & temperature \\", r"\midrule"]
    if ref:
        md += [f"| **{a.ref_block}^3 blocks, {a.ref_label}** | | | | | |",
               f"| {paper['quant']} | " + " | ".join(f"{ref[f]:.2f}" for f in FIELDS) + f" | {vel(ref):.2f} |"]
        tex += [rf"\multicolumn{{5}}{{@{{}}l}}{{\textit{{${a.ref_block}^3$ blocks, {a.ref_label}}}}} \\",
                f"{paper['quant']} & " + " & ".join(f"{ref[f]:.2f}" for f in FIELDS) + r" \\", r"\addlinespace"]
    for i, (lab, _) in enumerate(runs):
        D = data[lab]
        md.append(f"| **{blk}^3 blocks, {lab}** ({D['n']} snapshots) | | | | | |")
        if i:
            tex.append(r"\addlinespace")
        tex.append(rf"\multicolumn{{5}}{{@{{}}l}}{{\textit{{${blk}^3$ blocks, {lab.replace(f'{blk}^3', f'${blk}^3$')}}}}} \\")
        for m in D["modes"]:
            v = {fld: D["anomaly_relL1"][fld][m] for fld in FIELDS}
            md.append(f"| {paper[m]} | " + " | ".join(f"{v[f]:.2f}" for f in FIELDS) + f" | {vel(v):.2f} |")
            tex.append(f"{paper[m]} & " + " & ".join(f"{v[f]:.2f}" for f in FIELDS) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    md.append("")
    for lab, _ in runs:
        D = data[lab]
        q, c = D["anomaly_relL1"], D["anomaly_relL1"]
        md.append(f"- {lab}: continuous, optimized vs quantized, encoder: " + ", ".join(
            f"{fld} {100 * (c[fld]['cont_opt'] / q[fld]['quant'] - 1):+.0f}%" for fld in FIELDS)
            + f"; {D['n']} snapshots {', '.join(f's{x[0]} t{x[1]}' for x in sorted(D['snapshots']))}; "
            f"{D['minutes_per_snapshot']:.0f} min per snapshot (median), peak {D['peak_gb']:.0f} GB; "
            f"GPUs {', '.join(D['gpu'])}.")
    (fd / "table_code_opt.md").write_text("\n".join(md) + "\n")
    (fd / "table_code_opt.tex").write_text("\n".join(tex) + "\n")
    (fd / "summary_code_opt.json").write_text(json.dumps(dict(runs=data, reference=dict(block=a.ref_block,
                                                                                      label=a.ref_label, quant=ref)),
                                                          indent=1) + "\n")
    print("\n".join(md))
    print("\n".join(tex))
    render(a, runs, fd)


def render(a, runs, fd):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    zs = {lab: np.load(Path(d) / "fields.npz") for lab, d in runs}
    z0 = zs[runs[0][0]]
    show = ["w", "temperature"]
    short = {"quant": "encoder tokens", "quant_opt": "optimized tokens", "cont": "encoder continuous",
             "cont_opt": "optimized continuous"}
    cols = [("truth", None, None)] + [(f"{lab}: {short[m]}", lab, m) for lab, _ in runs for m in ("quant", "cont_opt")]
    fig, axs = plt.subplots(2 * len(show), len(cols), figsize=(3.4 * len(cols), 3.1 * 2 * len(show) + 0.8), dpi=130,
                            squeeze=False)
    for i, fld in enumerate(show):
        tv = z0[f"true_{fld}"]
        k = int(np.argmax(np.std(tv, axis=(0, 1))))
        for j, (lab_s, cut) in enumerate((("horizontal slice", lambda x: x[:, :, k].T),
                                         ("vertical slice", lambda x: x[:, x.shape[1] // 2, :].T))):
            r = 2 * i + j
            lo, hi = np.percentile(cut(tv), [1, 99])
            for c, (name, lab, m) in enumerate(cols):
                arr = tv if lab is None else zs[lab][f"{m}_{fld}"]
                ax = axs[r][c]
                ax.imshow(cut(arr), origin="lower", cmap="RdBu_r" if fld == "w" else "viridis", vmin=lo, vmax=hi,
                          interpolation="nearest", aspect="auto")
                ax.set_xticks([]); ax.set_yticks([])
                tt = f"{fld}, {lab_s}" + (f" (z index {k})" if j == 0 else "") + f"\n{name}"
                if lab is not None:
                    e = np.abs(arr - tv).sum() / np.abs(tv - tv.mean()).sum()
                    tt += f"\nanomaly rel. L1 {100 * e:.2f}%"
                ax.set_title(tt, fontsize=7.5)
    fig.suptitle(f"Dry 3D convective boundary layer (PyCLES, 128^3), sample {int(z0['sample'])} at time index "
                 f"{int(z0['time'])}" + (f" {a.data_note}" if a.data_note else "")
                 + f"\n{int(z0['block'])}^3 blocks: the encoder's tokens and the continuous embeddings optimized through "
                 "the frozen decoder", fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(fd / "cbl_code_opt_slices.png", facecolor="white")
    log("wrote", fd / "cbl_code_opt_slices.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["compute", "report"])
    ap.add_argument("--ckpt", default="/path/to/work/ariadne/AE/Ariadne_public_fields_geo/ckpt_final.pt")
    ap.add_argument("--data", default="/path/to/scratch/ariadne/raw/gencfd_pbl_zenodo/"
                                      "DryConvectivePlanetaryBoundaryLayer.nc")
    ap.add_argument("--samples", default="1,3,5,7,9", help="test members")
    ap.add_argument("--times", default="12,24", help="time indices tested")
    ap.add_argument("--stat-samples", default="0,2,4,6,8", help="members for the z-score statistics")
    ap.add_argument("--stat-times", default="12,24", help="time indices for the z-score statistics (cbl_patch_test.py's "
                                                         "--times)")
    ap.add_argument("--block", type=int, default=4, help="3D grid block edge in cells")
    ap.add_argument("--out", default="")
    ap.add_argument("--max-minutes", type=float, default=0.0)
    ap.add_argument("--no-qopt", action="store_true", help="skip the optimised tokens (quant_opt)")
    ap.add_argument("--sub", type=int, default=0, help="smoke test (opt-in): only the first --sub^3 cells")
    ap.add_argument("--keep-at", default="", help="sample:time whose predictions go to fields.npz (default: the first "
                                                  "sample at the last time)")
    # code_opt_eval.py's options, with the defaults of its FINAL four-setting run (26 Oct 2026)
    ap.add_argument("--chunk", type=int, default=1 << 18)
    ap.add_argument("--opt-max-leaves", type=int, default=32768, help="leaves per optimised batch of windows")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--lr-m", type=float, default=0.03)
    ap.add_argument("--lr-a", type=float, default=2.0)
    ap.add_argument("--topk", type=int, default=4)
    ap.add_argument("--amp-steps", default="-1,0,1")
    ap.add_argument("--sweeps", type=int, default=1)
    ap.add_argument("--qopt", choices=["snap", "anneal"], default="anneal")
    ap.add_argument("--anneal-steps", type=int, default=200)
    ap.add_argument("--anneal-k", type=int, default=16)
    ap.add_argument("--kappa", default="50,5000")
    ap.add_argument("--anneal-lr-m", type=float, default=0.01)
    ap.add_argument("--anneal-lr-a", type=float, default=1.0)
    ap.add_argument("--anneal-every", type=int, default=10)
    ap.add_argument("--anneal-from", choices=["cont_opt", "cont"], default="cont")
    # opt-in (7 Nov 2026): code_opt_eval.py's speed-up flags, same defaults (build_evaluator reads them)
    ap.add_argument("--fast-decode", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--fast-chunk", type=int, default=1 << 19)
    ap.add_argument("--anneal-points", type=int, default=0)
    ap.add_argument("--anneal-seed", type=int, default=0)
    ap.add_argument("--sweep-local", action="store_true")
    ap.add_argument("--sweep-top", type=float, default=1.0)
    ap.add_argument("--sweep-classes", type=int, default=0)
    ap.add_argument("--no-ctx-grad", action="store_true")
    ap.add_argument("--ctx-every", type=int, default=1)
    ap.add_argument("--frame-grid", type=int, default=0, help="opt-in: leaves with dx = 1/F (cbl_frame.py)")
    ap.add_argument("--runs", default="", help="report: label=out_dir,...")
    ap.add_argument("--fig", default="renders/cbl_patch_public")
    ap.add_argument("--data-note", default=None, help="report: text appended to the figure title's data line")
    ap.add_argument("--ref", default="", help="report: cbl_patch_test.py summary.json for a reference row (opt-in)")
    ap.add_argument("--ref-block", type=int, default=2, help="report: the reference row's block size")
    ap.add_argument("--ref-label", default="Ariadne", help="report: the reference row's model")
    a = ap.parse_args()
    compute(a) if a.mode == "compute" else report(a)


if __name__ == "__main__":
    main()
