#!/usr/bin/env python
"""Leaf-size frame of the 128^3 dry convective boundary layer (CBL) zero-shot at 2^3 blocks (5 Nov 2026).

Ariadne's only absolute-scale input is log h, the leaf half-size relative to the item's extent: edge offsets, log size
ratios and PoU coordinates are all divided by h (region_patches.knn_edges / pou_pairs), so the coordinate frame only
moves leaf_logh. cbl_patch_test.py compute, which made the paper's CBL numbers, builds its whole-domain windows in the
domain frame (windows.grid3d_builder: dx = 1/128, so 2^3 leaves get h = 1/128), while every training grid had h = 1/64
(64^3 grids at 2^3 blocks, 128^2 grids at 4^2 blocks). On a 256^3 MHD snapshot, h = 1/64 instead of the domain's
1/256 halved the 2^3 error (mhd_large.py --frame, renders/mhd_large/README.md section 2.2).

This script repeats cbl_patch_test.py compute (same file, z-score statistics, eval_joint.Evaluator in bf16 with
n_max 32, one whole-domain window per field, the same metrics) with one change: the leaves are laid out with
dx = 1 / G_frame (volume_geometry, as mhd_large.Window). Frame tokens as mhd_large.frame_of: 'h<k>' gives p^3 leaves
the half-size h = 1/k (G_frame = k p / 2), an int is G_frame itself. The domain frame (G_frame = 128) is
cbl_patch_test.py's geometry call exactly.

compute (GPU): every --frames x --samples x --times x field -> <out>/rows.jsonl, one line each: rel L1, anomaly rel L1,
  rel L2 (physical units, all cells), the per-height sums of |error| and |true - mean(true)| (the last axis is the
  height), the fraction of morph / amplitude tokens equal to the first frame's, seconds. <out>/meta.json: statistics,
  per-frame geometry check (every input but leaf_logh must equal the first frame's up to rounding), peak memory, GPU.
  --keep-at s:t keeps that snapshot's predictions per frame in <out>/fields.npz. --sub N (smoke test): the first N^3
  cells only. --cont adds the continuous-embedding
  setting (eval_joint.bypass_quantization: the decoder reads the unquantized latents) for every frame, after the
  quantized runs. --check-stats <rows.json of cbl_patch_test.py> asserts the same z-score statistics.
report (CPU): --calib <dir> --test <dir> [--ft <dir>] -> --fig: tables.md, summary.json, cbl_frame_sweep.png,
  cbl_frame_error_slices.png. The frame is chosen on the calibration rows only: the lowest mean anomaly rel L1 over
  the four fields and the --select-times snapshots, among --choose-from.

  python scripts/joint/cbl_frame.py compute --samples 8 --times 6,12,18,24 --frames h128,h16,h32,h64,h256 --out <calib>
  python scripts/joint/cbl_frame.py compute --samples 1,3,5,7,9 --times 12,24 --frames h128,h64,h32 --cont \
      --keep-at 1:24 --check-stats renders/cbl_patch_public/rows_public.json --out <test>
  python scripts/joint/cbl_frame.py report --calib <calib> --test <test> --ft <ft_test> --fig renders/cbl_frame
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
DATA = "/path/to/scratch/ariadne/raw/gencfd_pbl_zenodo/DryConvectivePlanetaryBoundaryLayer.nc"
CKPT = "/path/to/work/ariadne/AE/Ariadne_public_fields_geo/ckpt_final.pt"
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


def frame_of(token, p):
    """mhd_large.frame_of: frame G (dx = 1 / G) from an int, or 'h<k>' = the frame giving p^3 leaves h = 1 / k."""
    token = str(token)
    if token.startswith("h"):
        k = int(token[1:])
        if (k * p) % 2:
            raise ValueError(f"frame {token} with {p}^3 blocks: k p must be even")
        return k * p // 2
    return int(token)


def append_row(fr, row):
    data = (json.dumps(row) + "\n").encode()
    fd = os.open(fr, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        if os.write(fd, data) != len(data):
            raise OSError(f"short append to {fr}")
    finally:
        os.close(fd)


def geometry_check(geo, ref):
    """Every key of the leaves_geometry dict should equal the reference frame's, except leaf_logh (a constant shift),
    the scale-free float inputs (e_rel, e_logr, p_u) up to rounding (exactly for power-of-two frame ratios).
    -> dict: leaf_logh shift range, max |difference| per float key, the keys that differ otherwise (recorded, not
    fatal: the run goes on and the report shows them)."""
    out, bad = {}, []
    for k, v in ref.items():
        a, b = np.asarray(geo[k]), np.asarray(v)
        if a.shape != b.shape:
            bad.append(f"{k}: shape {a.shape} vs {b.shape}")
        elif k == "leaf_logh":
            d = a.astype(np.float64) - b.astype(np.float64)
            out["leaf_logh_shift"] = [float(d.min()), float(d.max())]
        elif a.dtype.kind == "f":
            out[k] = float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max()) if a.size else 0.0
        elif not np.array_equal(a, b):
            bad.append(k)
    out["other_keys_identical"] = not bad
    if bad:
        out["differ"] = bad
    return out


def compute(a):
    import h5py
    import torch
    from ariadne.dataloader.region_patches_3d import volume_geometry
    from ariadne.joint.model import build_from_checkpoint
    from ariadne.joint.windows import KNN, OVERLAP, finish
    EJ = load_module("eval_joint", HERE / "eval_joint.py")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model = build_from_checkpoint(ck, dev)
    model.eval()
    ev = EJ.Evaluator(model, dev, "bf16" if dev.type == "cuda" else "fp32", n_max=32)   # as cbl_patch_test.py
    gpu = torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"
    f = h5py.File(a.data, "r")
    samples = [int(s) for s in a.samples.split(",")]
    times = [int(t) for t in a.times.split(",")]
    stat = [int(s) for s in a.stat_samples.split(",")]
    stat_t = [int(t) for t in a.stat_times.split(",")]
    mu, sd = {}, {}
    for fld in FIELDS:                                # cbl_patch_test.py's statistics (members 0,2,4,6,8 at t 12,24)
        xs = np.stack([np.asarray(f[fld][s, t], np.float64) for s in stat for t in stat_t])
        mu[fld], sd[fld] = float(xs.mean()), float(xs.std())
    log("stats", {k: (round(mu[k], 4), round(sd[k], 4)) for k in FIELDS})
    if a.check_stats:
        R = json.loads(Path(a.check_stats).read_text())
        for fld in FIELDS:
            for name, mine, ref in (("mean", mu[fld], R["mu"][fld]), ("std", sd[fld], R["sd"][fld])):
                if abs(mine - ref) > 1e-9 * max(1.0, abs(ref)):
                    raise RuntimeError(f"{fld} {name} {mine!r} differs from {a.check_stats}: {ref!r}")
        log(f"statistics equal those of {a.check_stats}")
    p = int(a.block)
    shape = tuple(int(s) for s in f["u"].shape[2:]) if not a.sub else (int(a.sub),) * 3
    cut = tuple(slice(0, n) for n in shape)
    tokens = [t for t in a.frames.split(",") if t]
    frames = [(t, frame_of(t, p)) for t in tokens]
    keep_at = tuple(int(x) for x in a.keep_at.split(":")) if a.keep_at else None
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fr = out / "rows.jsonl"
    if fr.exists():
        raise SystemExit(f"{fr} exists: use a new --out")
    meta = dict(ckpt=str(Path(a.ckpt).resolve()), ckpt_step=int(ck["step"]), label=a.label, data=a.data,
                samples=samples, times=times, stat_samples=stat, stat_times=stat_t, mu=mu, sd=sd, block=p,
                grid=list(shape), sub=int(a.sub), frames={t: dict(G_frame=G, dx=1.0 / G, leaf_half_size=p / (2 * G)) for t, G in frames},
                gpu=gpu, host=os.uname().nodename, precision=ev.precision, geometry={}, peak_gb={}, settings=[])
    snapshot = Path(os.environ.get("PYTHONPATH", str(REPO)).split(":")[0]) / "SNAPSHOT_TIME"
    if snapshot.exists():
        meta["code_snapshot"] = f"{snapshot.parent} ({snapshot.read_text().strip()})"
    keep = {}
    ref_geo, ref_tok = None, {}
    geos = {}
    for tok, G in frames:                             # geometry once per frame (kept for the --cont pass)
        t0 = time.time()
        gl, geo = volume_geometry(shape, p, 1.0 / G, OVERLAP, KNN)
        tg = time.time() - t0
        if ref_geo is None:
            ref_geo = geo
            chk = dict(reference=True)
        else:
            chk = geometry_check(geo, ref_geo)
        chk["seconds"] = tg
        meta["geometry"][tok] = chk
        log(f"frame {tok}: dx = 1/{G}, {p}^3 leaves h = 1/{2 * G // p}; {len(gl.centers):,} tokens per field; "
            f"geometry {tg:.0f} s; check {chk}")
        geos[tok] = (gl, geo)
    settings = ["quant"] + (["cont"] if a.cont else [])
    for setting in settings:
        if setting == "cont":
            EJ.bypass_quantization()                  # global: every later call decodes the continuous latents
            log("continuous-embedding setting (eval_joint.bypass_quantization)")
        meta["settings"].append(setting)
        for tok, G in frames:
            gl, geo = geos[tok]
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            for s in samples:
                for t in times:
                    for fld in FIELDS:
                        x = np.asarray(f[fld][s, t], np.float64)[cut]
                        y = ((x - mu[fld]) / sd[fld]).astype(np.float32)
                        w = finish(geo, gl.carve, np.ascontiguousarray(y, np.float32).ravel(), 1.0,
                                   dict(ds="cbl3d", field=fld, whole=True, origin=None))   # = Grid3DBuilder.window
                        t0 = time.time()
                        preds, toks = ev.run([w])
                        sec = time.time() - t0
                        q = gl.carve[w["q_leaf"], w["q_slot"]]
                        xt = x.ravel()[q]
                        xp = mu[fld] + sd[fld] * preds[0]
                        full = np.empty(x.size)
                        full[q] = xp
                        full = full.reshape(x.shape)
                        if np.isnan(full).any() or len(np.unique(q)) != x.size:
                            raise RuntimeError("the whole-domain window does not cover every cell once")
                        err_z = np.abs(full - x).sum(axis=(0, 1))
                        dev_z = np.abs(x - x.mean()).sum(axis=(0, 1))
                        r = dict(setting=setting, label=a.label, frame=tok, G_frame=G, leaf_half_size=p / (2 * G),
                                 blocks=p, tokens=int(len(gl.centers)), sample=s, time=t, field=fld,
                                 relL1=float(100 * np.abs(xp - xt).sum() / np.abs(xt).sum()),
                                 relL1_anomaly=float(100 * np.abs(xp - xt).sum() / np.abs(xt - xt.mean()).sum()),
                                 relL2=float(100 * np.sqrt(((xp - xt) ** 2).sum() / (xt ** 2).sum())),
                                 err_z=[float(v) for v in err_z.astype(np.float32)],
                                 dev_z=[float(v) for v in dev_z.astype(np.float32)], seconds=sec)
                        key = (setting, s, t, fld)
                        if key not in ref_tok:
                            ref_tok[key] = toks[0]
                        else:
                            r["agree_morph"] = float((toks[0][0] == ref_tok[key][0]).mean())
                            r["agree_amp"] = float((toks[0][1] == ref_tok[key][1]).mean())
                        append_row(fr, r)
                        ag = (f"; tokens equal to frame {frames[0][0]}: morph {100 * r['agree_morph']:.1f}%, amp "
                              f"{100 * r['agree_amp']:.1f}%" if "agree_morph" in r else "")
                        log(f"{setting} {tok} s{s} t{t} {fld:11s} relL1 {r['relL1']:.3f}% anomaly "
                            f"{r['relL1_anomaly']:.2f}% ({sec:.1f} s){ag}")
                        if keep_at == (s, t):
                            keep[f"{setting}_{tok}_{fld}"] = full.astype(np.float32)
                            keep[f"true_{fld}"] = x.astype(np.float32)
            if dev.type == "cuda":
                meta["peak_gb"][f"{setting}_{tok}"] = torch.cuda.max_memory_allocated() / 2 ** 30
    if keep:
        np.savez_compressed(out / "fields.npz", sample=keep_at[0], time=keep_at[1], **keep)
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    log("done")


# ──────────────────────────────────────────────────────────────────────────────
# report
# ──────────────────────────────────────────────────────────────────────────────
def read_rows(d):
    rows = [json.loads(x) for x in (Path(d) / "rows.jsonl").read_text().splitlines() if x.strip()]
    meta = json.loads((Path(d) / "meta.json").read_text())
    return rows, meta


def mean_err(rows, setting, frame, fld=None, times=None, key="relL1_anomaly"):
    sel = [r[key] for r in rows if r["setting"] == setting and r["frame"] == frame
           and (fld is None or r["field"] == fld) and (times is None or r["time"] in times)]
    if not sel:
        raise ValueError(f"no rows for {setting} {frame} {fld} {times}")
    return float(np.mean(sel))


def choose(rows, candidates, times):
    score = {c: mean_err(rows, "quant", c, times=times) for c in candidates}
    return min(score, key=score.get), score


def report(a):
    fd = Path(a.fig)
    fd.mkdir(parents=True, exist_ok=True)
    cal, cmeta = read_rows(a.calib)
    tst, tmeta = read_rows(a.test)
    sel_t = [int(t) for t in a.select_times.split(",")]
    cand = [c for c in a.choose_from.split(",") if c]
    chosen, score = choose(cal, cand, sel_t)
    hk = lambda tok: cmeta["frames"][tok]["leaf_half_size"] if tok in cmeta["frames"] else tmeta["frames"][tok]["leaf_half_size"]
    hs = lambda tok: f"1/{round(1 / hk(tok))}"
    dom = next(t for t, v in tmeta["frames"].items() if v["G_frame"] == tmeta["grid"][0])   # the domain frame
    ref = json.loads(Path(a.ref).read_text())["public"]
    ref_rows = [r for r in json.loads(Path(a.ref_rows).read_text())["rows"] if r["blocks"] == tmeta["block"]]
    md, S = [], dict(chosen=chosen, chosen_leaf_half_size=hk(chosen), selection=dict(
        rule=f"lowest mean anomaly rel L1 over the four fields and member(s) {cmeta['samples']} at t "
             f"{sel_t}, among {cand}", score=score), domain_frame=dom)
    # 1) calibration sweep
    cf = sorted({r["frame"] for r in cal}, key=lambda t: -hk(t))
    ct = sorted({r["time"] for r in cal})
    other_t = [t for t in ct if t not in sel_t]
    md += [f"## Calibration sweep: member {', '.join(map(str, cmeta['samples']))}, {cmeta['block']}^3 blocks, anomaly "
           f"rel. L1 (%)", "",
           f"Selection (fixed before the test rows were read): {S['selection']['rule']}. Frames outside {cand} are "
           "context only.", "",
           "| leaf half-size h | " + " | ".join(FIELDS) + f" | mean, t = {'/'.join(map(str, sel_t))}"
           + (f" | mean, t = {'/'.join(map(str, other_t))}" if other_t else "") + " | vs domain frame |",
           "|---|" + "---|" * (len(FIELDS) + 2 + bool(other_t))]
    S["calibration"] = {}
    dom_c = mean_err(cal, "quant", dom, times=sel_t)
    for tok in cf:
        per = {fld: mean_err(cal, "quant", tok, fld, sel_t) for fld in FIELDS}
        m = mean_err(cal, "quant", tok, times=sel_t)
        mo = mean_err(cal, "quant", tok, times=other_t) if other_t else None
        S["calibration"][tok] = dict(leaf_half_size=hk(tok), per_field=per, mean_select_times=m, mean_other_times=mo,
                                     per_time={str(t): {fld: mean_err(cal, "quant", tok, fld, [t]) for fld in FIELDS}
                                               for t in ct})
        b = lambda s_: f"**{s_}**" if tok == chosen else s_
        tag = " (domain)" if tok == dom else ""
        md.append(f"| {b(hs(tok))}{tag}{'' if tok in cand else ' (context)'} | "
                  + " | ".join(b(f"{per[fld]:.2f}") for fld in FIELDS) + f" | {b(f'{m:.2f}')}"
                  + (f" | {mo:.2f}" if other_t else "") + f" | {100 * (m / dom_c - 1):+.1f}% |")
    # 2) test: paper vs domain-frame rerun vs chosen frame
    tf = sorted({r["frame"] for r in tst if r["setting"] == "quant"}, key=lambda t: -hk(t))
    md += ["", f"## Test: members {', '.join(map(str, tmeta['samples']))} at t {', '.join(map(str, tmeta['times']))}, "
           f"{tmeta['block']}^3 blocks, anomaly rel. L1 (%)", "",
           f"| field | paper (h = {hs(dom)}) | rerun, h = {hs(dom)} | **new, h = {hs(chosen)}** | change | "
           f"new, t = {' / '.join(map(str, tmeta['times']))} | "
           + " | ".join(f"h = {hs(t)}" for t in tf if t not in (dom, chosen)) + " |",
           "|---|---|---|---|---|---|" + "---|" * len([t for t in tf if t not in (dom, chosen)])]
    S["test"] = dict(per_field={}, frames={})
    for fld in FIELDS:
        old = float(ref[fld][str(tmeta["block"])])
        rr = mean_err(tst, "quant", dom, fld)
        new = mean_err(tst, "quant", chosen, fld)
        bt = [mean_err(tst, "quant", chosen, fld, [t]) for t in tmeta["times"]]
        oth = {t: mean_err(tst, "quant", t, fld) for t in tf if t not in (dom, chosen)}
        S["test"]["per_field"][fld] = dict(paper=old, rerun_domain=rr, new=new, change=new / old - 1,
                                           new_by_time={str(t): v for t, v in zip(tmeta["times"], bt)},
                                           **{f"frame_{t}": v for t, v in oth.items()})
        md.append(f"| {fld} | {old:.2f} | {rr:.2f} | **{new:.2f}** | {100 * (new / old - 1):+.0f}% | "
                  + " / ".join(f"{v:.2f}" for v in bt) + " | " + " | ".join(f"{v:.2f}" for v in oth.values()) + " |")
    for t in tf:
        S["test"]["frames"][t] = dict(leaf_half_size=hk(t), per_field={fld: mean_err(tst, "quant", t, fld)
                                                                        for fld in FIELDS},
                                      plain_relL1={fld: mean_err(tst, "quant", t, fld, key="relL1") for fld in FIELDS})
    vel_old = [S["test"]["per_field"][f_]["paper"] for f_ in ("u", "v", "w")]
    vel_new = [S["test"]["per_field"][f_]["new"] for f_ in ("u", "v", "w")]
    md += ["", f"Velocity range: paper {min(vel_old):.2f}-{max(vel_old):.2f} %, new {min(vel_new):.2f}-{max(vel_new):.2f} %; "
           f"temperature {S['test']['per_field']['temperature']['paper']:.2f} -> "
           f"{S['test']['per_field']['temperature']['new']:.2f} %."]
    # reproduction of the paper's rows by the domain-frame rerun
    d_rep = []
    for r0 in ref_rows:
        r1 = [r for r in tst if r["setting"] == "quant" and r["frame"] == dom and (r["sample"], r["time"], r["field"])
              == (r0["sample"], r0["time"], r0["field"])]
        if r1:
            d_rep.append(abs(r1[0]["relL1_anomaly"] - r0["relL1_anomaly"]))
    S["reproduction"] = dict(rows=len(d_rep), max_abs_diff_points=float(max(d_rep)) if d_rep else None,
                             mean_abs_diff_points=float(np.mean(d_rep)) if d_rep else None)
    if d_rep:
        md.append(f"Domain-frame rerun vs the paper's rows (rows_public.json): {len(d_rep)} rows, max |difference| "
                  f"{S['reproduction']['max_abs_diff_points']:.4f} points of anomaly rel. L1 (mean "
                  f"{S['reproduction']['mean_abs_diff_points']:.4f}).")
    else:
        md.append("Domain-frame rerun vs the paper's rows: no matching rows.")
    # per-row consistency and token agreement
    wins, rat = [], {fld: [] for fld in FIELDS}
    for r in tst:
        if r["setting"] == "quant" and r["frame"] == chosen:
            r0 = next(x for x in tst if x["setting"] == "quant" and x["frame"] == dom and
                      (x["sample"], x["time"], x["field"]) == (r["sample"], r["time"], r["field"]))
            wins.append(r["relL1_anomaly"] < r0["relL1_anomaly"])
            rat[r["field"]].append(r["relL1_anomaly"] / r0["relL1_anomaly"])
    S["test"]["chosen_better_rows"] = [int(sum(wins)), len(wins)]
    S["test"]["ratio_range"] = {fld: [float(min(v)), float(max(v))] for fld, v in rat.items()}
    md.append(f"h = {hs(chosen)} beats h = {hs(dom)} on {sum(wins)} of {len(wins)} (snapshot, field) rows; ratio per "
              "field " + ", ".join(f"{fld} {min(v):.2f}-{max(v):.2f}" for fld, v in rat.items()) + ".")
    ag = [(r["field"], r["agree_morph"], r["agree_amp"]) for r in tst
          if r["setting"] == "quant" and r["frame"] == chosen and "agree_morph" in r]
    if ag:
        S["test"]["tokens_equal_to_domain_frame"] = {fld: dict(morph=float(np.mean([m for f_, m, _ in ag if f_ == fld])),
                                                               amp=float(np.mean([x for f_, _, x in ag if f_ == fld])))
                                                     for fld in FIELDS}
        md.append("Tokens equal to the domain frame's (h = " + hs(chosen) + "): " + ", ".join(
            f"{fld} morph {100 * v['morph']:.0f}% / amplitude {100 * v['amp']:.0f}%"
            for fld, v in S["test"]["tokens_equal_to_domain_frame"].items()) + ".")
    # 3) continuous embedding (no quantization), if run
    if any(r["setting"] == "cont" for r in tst):
        md += ["", f"## Continuous embedding (no quantization), test, {tmeta['block']}^3 blocks, anomaly rel. L1 (%)", "",
               "| field | " + " | ".join(f"quantized, h = {hs(t)}" for t in tf) + " | "
               + " | ".join(f"continuous, h = {hs(t)}" for t in tf) + " |", "|---|" + "---|" * (2 * len(tf))]
        S["test"]["cont"] = {}
        for fld in FIELDS:
            qv = [mean_err(tst, "quant", t, fld) for t in tf]
            cv = [mean_err(tst, "cont", t, fld) for t in tf]
            S["test"]["cont"][fld] = {t: v for t, v in zip(tf, cv)}
            md.append(f"| {fld} | " + " | ".join(f"{v:.2f}" for v in qv) + " | " + " | ".join(f"{v:.2f}" for v in cv)
                      + " |")
    # 4) the 4^3-fine-tuned weights at 2^3 blocks (context for the appendix sentence), if run
    if a.ft:
        ft, fmeta = read_rows(a.ft)
        ff = sorted({r["frame"] for r in ft if r["setting"] == "quant"}, key=lambda t: -hk(t))
        md += ["", f"## The 4^3-fine-tuned weights at {fmeta['block']}^3 blocks, test, anomaly rel. L1 (%)", "",
               "| field | " + " | ".join(f"h = {hs(t)}" + (" (domain)" if t == dom else "") for t in ff)
               + " | Ariadne, new |", "|---|" + "---|" * (len(ff) + 1)]
        S["finetuned_at_2"] = dict(ckpt=fmeta["ckpt"], frames={})
        for fld in FIELDS:
            v = {t: mean_err(ft, "quant", t, fld) for t in ff}
            md.append(f"| {fld} | " + " | ".join(f"{v[t]:.2f}" for t in ff)
                      + f" | {S['test']['per_field'][fld]['new']:.2f} |")
        for t in ff:
            S["finetuned_at_2"]["frames"][t] = {fld: mean_err(ft, "quant", t, fld) for fld in FIELDS}
    S["meta"] = dict(calib={k: cmeta[k] for k in ("ckpt", "samples", "times", "gpu", "peak_gb", "geometry",
                                                   "code_snapshot") if k in cmeta},
                     test={k: tmeta[k] for k in ("ckpt", "samples", "times", "gpu", "peak_gb", "geometry",
                                                  "code_snapshot") if k in tmeta})
    (fd / "tables.md").write_text("\n".join(md) + "\n")
    (fd / "summary.json").write_text(json.dumps(S, indent=1) + "\n")
    print("\n".join(md))
    plots(a, cal, cmeta, tst, tmeta, chosen, dom, hk, fd)


def plots(a, cal, cmeta, tst, tmeta, chosen, dom, hk, fd):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # fields: the dataviz reference palette's first four categorical slots (adjacent-pair validated); frames: a neutral
    # ordinal gray ramp (darker = larger h), so that hue always means field
    col = {"u": "#2a78d6", "v": "#eb6834", "w": "#1baf7a", "temperature": "#eda100"}
    ink, ink2, grid_c = "#0b0b0b", "#52514e", "#e4e3df"
    plt.rcParams.update({"axes.edgecolor": ink2, "axes.labelcolor": ink, "xtick.color": ink2, "ytick.color": ink2,
                         "axes.spines.top": False, "axes.spines.right": False, "font.size": 8.5})
    sel_t = [int(t) for t in a.select_times.split(",")]
    fig, axs = plt.subplots(1, 3, figsize=(13.4, 4.0), dpi=150)
    # (a) calibration: error relative to the domain frame, per field
    ax = axs[0]
    cf = sorted({r["frame"] for r in cal}, key=lambda t: hk(t))
    hx = [hk(t) for t in cf]
    yvs = {}
    for fld in FIELDS:
        d0 = mean_err(cal, "quant", dom, fld, sel_t)
        yvs[fld] = [mean_err(cal, "quant", t, fld, sel_t) / d0 for t in cf]
        ax.plot(hx, yvs[fld], "-o", ms=4, lw=2, color=col[fld], label=fld, zorder=3)
    ax.axvline(hk(chosen), color=ink2, lw=0.8, ls=":", zorder=1)
    ax.axhline(1.0, color=grid_c, lw=1.0, zorder=0)
    ax.set_xscale("log", base=2)
    ax.set_xticks(hx)
    ax.set_xticklabels([f"1/{round(1 / h)}" + ("\n(domain)" if t == dom else "") for t, h in zip(cf, hx)])
    # direct labels at the end where the curves spread most (all are 1 at the domain frame), nudged apart
    gap_at = lambda j: float(np.min(np.diff(sorted(yvs[f_][j] for f_ in FIELDS)))) if len(FIELDS) > 1 else 1.0
    j = 0 if gap_at(0) > gap_at(len(cf) - 1) else len(cf) - 1
    ax.set_xlim(hx[0] / (2.6 if j == 0 else 1.3), hx[-1] * (2.6 if j else 1.3))
    lo_, hi_ = ax.get_ylim()
    gap = 0.05 * (hi_ - lo_)
    groups = []                                       # fields closer than the gap share one label ("u, v, w")
    for f_ in sorted(FIELDS, key=lambda f_: yvs[f_][j]):
        if groups and yvs[f_][j] - groups[-1][-1][1] < gap:
            groups[-1].append((f_, yvs[f_][j]))
        else:
            groups.append([(f_, yvs[f_][j])])
    ys = [float(np.mean([y for _, y in g])) for g in groups]
    for k in range(1, len(ys)):                       # keep the group labels apart, inside the axes
        ys[k] = max(ys[k], ys[k - 1] + gap)
    shift = max(0.0, ys[-1] - (hi_ - 0.5 * gap)) if ys else 0.0
    for g, y in zip(groups, ys):
        ax.text(hx[j] * (1.12 if j else 1 / 1.12), y - shift, ", ".join(f_ for f_, _ in g), ha="left" if j else "right",
                va="center", fontsize=7.5, color=ink)
    ax.set_xlabel("leaf half-size h fed to the model")
    ax.set_ylabel("anomaly rel. L1, relative to the domain frame")
    ax.set_title(f"(a) calibration: member {', '.join(map(str, cmeta['samples']))}, t = {'/'.join(map(str, sel_t))}",
                 fontsize=9.5, color=ink)
    ax.legend(fontsize=7.5, frameon=False, loc="best")
    # (b) test: per field, the frames
    ax = axs[1]
    tf = sorted({r["frame"] for r in tst if r["setting"] == "quant"}, key=lambda t: hk(t))
    light = iter(["#c2c1ba", "#94938c", "#6f6e69"])                     # the other frames, lighter for smaller h
    grays = [("#1f1e1c" if t == chosen else next(light)) for t in tf]
    xs = np.arange(len(FIELDS))
    wd = 0.8 / len(tf)
    top = 0.0
    for i, t in enumerate(tf):
        v = [mean_err(tst, "quant", t, fld) for fld in FIELDS]
        top = max(top, max(v))
        bars = ax.bar(xs + (i - (len(tf) - 1) / 2) * wd, v, wd - 0.03, color=grays[i],
                      label=f"h = 1/{round(1 / hk(t))}" + (" (domain, paper)" if t == dom else "")
                      + (" (chosen)" if t == chosen else ""))
        for b_, vv in zip(bars, v):
            ax.text(b_.get_x() + b_.get_width() / 2, vv + 0.01 * top, f"{vv:.1f}" if vv >= 10 else f"{vv:.2f}",
                    ha="center", va="bottom", fontsize=6.3, color=ink, fontweight="bold" if t == chosen else "normal")
    ax.set_ylim(0, top * 1.42)
    ax.set_xticks(xs)
    ax.set_xticklabels(FIELDS)
    ax.set_ylabel("anomaly rel. L1 (%)")
    ax.yaxis.grid(True, color=grid_c, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title(f"(b) test: members {', '.join(map(str, tmeta['samples']))}, t = "
                 f"{'/'.join(map(str, tmeta['times']))}", fontsize=9.5, color=ink)
    ax.legend(fontsize=7.2, frameon=False, loc="upper right")
    # (c) test: by height, the chosen frame's error relative to the domain frame's (sums over the test snapshots); a
    # ratio, because the per-level relative error explodes where the anomaly vanishes (w at the lid)
    ax = axs[2]
    for fld in FIELDS:
        e = {}
        for t in (dom, chosen):
            sel = [r for r in tst if r["setting"] == "quant" and r["frame"] == t and r["field"] == fld]
            e[t] = np.sum([r["err_z"] for r in sel], axis=0)
        ax.plot(e[chosen] / e[dom], np.arange(len(e[dom])), "-", lw=1.5, color=col[fld], label=fld)
    ax.axvline(1.0, color=ink2, lw=0.8, ls=":")
    ax.set_xlabel(f"|error|, h = 1/{round(1 / hk(chosen))}  /  |error|, h = 1/{round(1 / hk(dom))} (domain)")
    ax.set_ylabel("height index")
    ax.xaxis.grid(True, color=grid_c, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title("(c) test: error ratio per height level", fontsize=9.5, color=ink)
    ax.legend(fontsize=7.5, frameon=False, loc="best")
    fig.suptitle(f"Dry convective boundary layer, 128^3, {tmeta['block']}^3 blocks, zero-shot "
                 f"{tmeta.get('label', 'Ariadne')}: the leaf half-size fed to the model", fontsize=10.5, color=ink)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(fd / "cbl_frame_sweep.png", facecolor="white")
    log("wrote", fd / "cbl_frame_sweep.png")
    zp = Path(a.test) / "fields.npz"
    if not zp.exists():
        return
    z = np.load(zp)
    show = ["w", "temperature"]
    fig, axs = plt.subplots(2 * len(show), 5, figsize=(16.5, 3.1 * 2 * len(show) + 0.7), dpi=120, squeeze=False)
    for i, fld in enumerate(show):
        tv = z[f"true_{fld}"]
        k = int(np.argmax(np.std(tv, axis=(0, 1))))
        p0, p1 = z[f"quant_{dom}_{fld}"], z[f"quant_{chosen}_{fld}"]
        dvs = np.abs(tv - tv.mean()).sum()
        for j, (lab, cut) in enumerate((("horizontal slice", lambda a_: a_[:, :, k].T),
                                       ("vertical slice", lambda a_: a_[:, a_.shape[1] // 2, :].T))):
            r = 2 * i + j
            lo, hi = np.percentile(cut(tv), [1, 99])
            emax = np.percentile(np.abs(cut(p0) - cut(tv)), 99.5)
            panels = [("truth", cut(tv), "field"),
                      (f"h = 1/{round(1 / hk(dom))} (domain frame)", cut(p0), "field"),
                      (f"h = 1/{round(1 / hk(chosen))}", cut(p1), "field"),
                      (f"|error|, h = 1/{round(1 / hk(dom))}: snapshot anomaly rel. L1 "
                       f"{100 * np.abs(p0 - tv).sum() / dvs:.2f}%", np.abs(cut(p0) - cut(tv)), "err"),
                      (f"|error|, h = 1/{round(1 / hk(chosen))}: snapshot anomaly rel. L1 "
                       f"{100 * np.abs(p1 - tv).sum() / dvs:.2f}%", np.abs(cut(p1) - cut(tv)), "err")]
            for c, (name, arr, kind) in enumerate(panels):
                ax = axs[r][c]
                if kind == "field":
                    ax.imshow(arr, origin="lower", cmap="RdBu_r" if fld == "w" else "viridis", vmin=lo, vmax=hi,
                              interpolation="nearest", aspect="auto")
                else:
                    ax.imshow(arr, origin="lower", cmap="magma", vmin=0, vmax=emax, interpolation="nearest",
                              aspect="auto")
                ax.set_xticks([]); ax.set_yticks([])
                ax.set_title(f"{fld}, {lab}" + (f" (height index {k})" if j == 0 else "") + f"\n{name}", fontsize=7.5)
    fig.suptitle(f"Test member {int(z['sample'])} at time index {int(z['time'])}, {tmeta['block']}^3 blocks: the domain "
                 f"frame (h = 1/{round(1 / hk(dom))}) vs h = 1/{round(1 / hk(chosen))}; the two error panels of a row "
                 "share one colour scale", fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(fd / "cbl_frame_error_slices.png", facecolor="white")
    log("wrote", fd / "cbl_frame_error_slices.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["compute", "report"])
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--label", default="Ariadne")
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--samples", default="8", help="compute: members evaluated")
    ap.add_argument("--times", default="12,24", help="compute: time indices evaluated")
    ap.add_argument("--stat-samples", default="0,2,4,6,8", help="members of the z-score statistics (as the paper)")
    ap.add_argument("--stat-times", default="12,24", help="time indices of the z-score statistics (as the paper)")
    ap.add_argument("--block", type=int, default=2)
    ap.add_argument("--frames", default="h128,h64,h32", help="compute: frame tokens; the first is the token-agreement "
                                                             "reference")
    ap.add_argument("--cont", action="store_true", help="compute: also the continuous-embedding setting")
    ap.add_argument("--keep-at", default="", help="compute: sample:time whose predictions go to fields.npz")
    ap.add_argument("--check-stats", default="", help="compute: cbl_patch_test.py rows.json with the same statistics")
    ap.add_argument("--out", default="")
    ap.add_argument("--sub", type=int, default=0, help="compute, smoke test (opt-in): the first --sub^3 cells only")
    ap.add_argument("--calib", default="", help="report: calibration compute dir")
    ap.add_argument("--test", default="", help="report: test compute dir")
    ap.add_argument("--ft", default="", help="report: compute dir of the 4^3-fine-tuned weights on the test (opt-in)")
    ap.add_argument("--choose-from", default="h32,h64,h128")
    ap.add_argument("--select-times", default="12,24")
    ap.add_argument("--ref", default="renders/cbl_patch_public/summary.json")
    ap.add_argument("--ref-rows", default="renders/cbl_patch_public/rows_public.json")
    ap.add_argument("--fig", default="renders/cbl_frame")
    a = ap.parse_args()
    compute(a) if a.mode == "compute" else report(a)


if __name__ == "__main__":
    main()
