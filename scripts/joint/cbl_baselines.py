#!/usr/bin/env python
"""Table 1's baselines on the 128^3 dry convective boundary layer (CBL) at Ariadne's 2^3-block rate (user, 7 Nov 2026).

Data, test snapshots and statistics are the paper's CBL protocol (cbl_patch_test.py / cbl_frame.py): the public GenCFD
release (Zenodo 10.5281/zenodo.21340739, members 0-9), test members 1,3,5,7,9 at time indices 12 and 24, z-score
statistics from members 0,2,4,6,8 at 12 and 24 (--check-stats asserts them equal to the paper run's). Rate: one 23-bit
token per 2^3 cells and field (262,144 tokens per field, 2.875 bits per point and field). Metric, as the paper's CBL
numbers: relative L1 of the anomaly per snapshot and field, sum |pred - true| / sum |true - mean(true)| over all cells;
the mean over the snapshots per field; Table 1's cell = the mean over the four fields.

cnn       Table 1's CNN on 3D grids: the public conv2x tokenizer (cnn_matched_eval.CNNs, $AE/CNN_pub_conv2x/best.pt,
          2^3 voxels per token = Ariadne's tokens, 23.08 bits per token), fully convolutional on the z-scored 128^3
          field (the values Ariadne sees).
sp        Table 1's Supernode Perceiver ($AE/TokenSet_public_vq8192_qkn/ckpt_final.pt, protocol W as in its test
          evaluation) on cbl_frame.py's whole-domain 2^3 windows (leaf centres attached as eval_tokenset.py does), in
          each frame of --frames (as cbl_frame.py: 'h<k>' = leaf half-size 1/k). The frame is picked by cbl_frame.py's
          rule on calibration member 8 at t 12, 24 (run sp with --samples 8 --times 6,12,18,24) among h32, h64, h128.
siren     COIN at Ariadne's bits as inr_mhd256.py on MHD_256 (inr_baseline.FieldSet / fit_siren): per snapshot one
          SIREN for the four fields, the widest whose fp16 weights (+ bounding box) fit 23 bits x tokens x 4, depth 3,
          w0 30, the metric-matched l1m loss, --batch-points random cells per step, lr --lr x min(1, --w-ref / width) x
          factor; every --lr-factors value at the smallest budget, the best at the larger ones (--pick-best). Stored as
          fp16 and fp16 + fp32 first layer (both scored, as the INR study). --anomaly-loss (opt-in; Table 1's run): the
          fit sees each field minus its snapshot mean (4 floats of side information, stored in fp32), so the l1m loss,
          sum |e| / sum |x| per field, IS the CBL metric; without it temperature (~295 K, 1 % variation) gets ~1/100 of
          a velocity's weight in the loss.
neurcomp  inr_neurcomp.fit_field (the authors' network and k-means weight coder, commit c10f324) per field at 23 bits
          x tokens per field, --passes (75: the paper's), one run per --cluster-bits value.
report    --runs label=dir,... -> --render/summary.json + table.md: per method the variant Table 1 reports (SIREN:
          the storage x budget x factor with the lowest Table-1 cell, as the INR study picks its best variant on the
          test items; NeurComp: the best cluster bits; SP: the calibrated frame) with per-field means and the cell.
          The Ariadne columns come from cbl_frame.py rows (pre-trained / fine-tuned, frame h64) and cbl_code_opt.py rows
          (optimized tokens, quant_opt).

  python scripts/joint/cbl_baselines.py cnn --out $R/cnn
  python scripts/joint/cbl_baselines.py sp --samples 8 --times 6,12,18,24 --frames h128,h64,h32 --out $R/sp_calib
  python scripts/joint/cbl_baselines.py sp --frames h128,h64,h32 --out $R/sp_test
  python scripts/joint/cbl_baselines.py siren --samples 1,3 --out $R/siren
  python scripts/joint/cbl_baselines.py neurcomp --cluster-bits 6,9 --out $R/neurcomp
  python scripts/joint/cbl_baselines.py report --runs pre=<cbl_frame test>,ft=<cbl_frame>,opt=<cbl_code_opt>,cnn=..,\
      sp_calib=..,sp=..,siren=..,neurcomp=.. --render renders/cbl_baselines
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import socket
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
DATA = "/path/to/scratch/ariadne/raw/gencfd_pbl_zenodo/DryConvectivePlanetaryBoundaryLayer.nc"
AE = Path("/path/to/work/ariadne/AE")
CHECK = Path("./renders/cbl_patch_public/rows_public.json")   # not in the code snapshot
FIELDS = ["u", "v", "w", "temperature"]
TOKEN_BITS = 23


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
    """The CBL's z-score as a FieldCodec stand-in: x = center + scale * y (kind none), as cbl_code_opt.ZCodec."""

    def __init__(self, mu, sd):
        self.mu, self.sd = mu, sd

    def params(self, f):
        return (0.0, 1.0, float(self.mu[f]), float(self.sd[f]), 0.0)

    def forward_fields(self, fields, X, axis=1):
        X = np.asarray(X, np.float64)
        mu = np.array([self.mu[f] for f in fields]); sd = np.array([self.sd[f] for f in fields])
        sh = [1] * X.ndim
        sh[axis] = len(fields)
        return ((X - mu.reshape(sh)) / sd.reshape(sh)).astype(np.float32)


def setup(a):
    """-> (h5 file, mu, sd, snapshots): cbl_frame.py's statistics, checked against the paper run's."""
    import h5py
    f = h5py.File(a.data, "r")
    stat = [int(s) for s in a.stat_samples.split(",")]
    stat_t = [int(t) for t in a.stat_times.split(",")]
    mu, sd = {}, {}
    for fld in FIELDS:
        xs = np.stack([np.asarray(f[fld][s, t], np.float64) for s in stat for t in stat_t])
        mu[fld], sd[fld] = float(xs.mean()), float(xs.std())
    if a.check_stats:
        R = json.loads(Path(a.check_stats).read_text())
        for fld in FIELDS:
            for name, mine, ref in (("mean", mu[fld], R["mu"][fld]), ("std", sd[fld], R["sd"][fld])):
                if abs(mine - ref) > 1e-9 * max(1.0, abs(ref)):
                    raise RuntimeError(f"{fld} {name} {mine!r} differs from {a.check_stats}: {ref!r}")
    log("stats", {k: (round(mu[k], 4), round(sd[k], 4)) for k in FIELDS}, "(checked)" if a.check_stats else "")
    snaps = [(int(s), int(t)) for s in a.samples.split(",") for t in a.times.split(",")]
    return f, mu, sd, snaps


def score(xp, xt):
    e = float(np.abs(xp - xt).sum())
    tot, anom = float(np.abs(xt).sum()), float(np.abs(xt - xt.mean()).sum())
    return dict(abs_err=e, abs_true=tot, abs_anom=anom, relL1=100 * e / tot, relL1_anomaly=100 * e / anom)


def append_row(path, row):
    data = (json.dumps(row) + "\n").encode()          # one append per row: parallel jobs may share the file
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        if os.write(fd, data) != len(data):
            raise OSError(f"short append to {path}")
    finally:
        os.close(fd)


def read_rows(path):
    p = Path(path)
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def meta_of(a, extra=None):
    import torch
    m = dict(gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", host=socket.gethostname(),
             job=os.environ.get("SLURM_JOB_ID"), created=time.strftime("%Y-%m-%dT%H:%M:%S"), data=a.data)
    snap = Path(os.environ.get("PYTHONPATH", str(REPO)).split(":")[0]) / "SNAPSHOT_TIME"
    if snap.exists():
        m["code_snapshot"] = f"{snap.parent} ({snap.read_text().strip()})"
    return dict(m, **(extra or {}))


def frame_of(token, p):
    """cbl_frame.frame_of: 'h<k>' = the frame G giving p^3 leaves the half-size 1/k (G = k p / 2)."""
    token = str(token)
    if token.startswith("h"):
        return int(token[1:]) * p // 2
    return int(token)


# ──────────────────────────────────────────────────────────────────────────────
def run_cnn(a):
    import torch
    CM = load_module("cnn_matched_eval", HERE / "cnn_matched_eval.py")
    dev = torch.device("cuda")
    f, mu, sd, snaps = setup(a)
    cnn = CM.CNNs(dev, ft={"conv2x": Path(a.cnn_ckpt)})
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fr = out / "rows.jsonl"
    done = {(r["sample"], r["time"], r["field"]) for r in read_rows(fr)}
    meta = meta_of(a, dict(method="cnn", ckpt=a.cnn_ckpt, bits_per_token=23.08))
    for s, t in snaps:
        for fld in FIELDS:
            if (s, t, fld) in done:
                continue
            x = np.asarray(f[fld][s, t], np.float64)
            y = ((x - mu[fld]) / sd[fld]).astype(np.float32)
            t0 = time.time()
            rec = cnn.recon("conv2x", y[None], bs=1)[0]
            sec = time.time() - t0
            xp = mu[fld] + sd[fld] * rec
            r = dict(method="cnn", variant="conv2x", sample=s, time=t, field=fld, tokens=(x.shape[0] // 2) ** 3,
                     **score(xp.ravel(), x.ravel()), seconds=sec, meta=meta)
            append_row(fr, r)
            log(f"cnn s{s} t{t} {fld:11s} relL1 {r['relL1']:.3f}% anomaly {r['relL1_anomaly']:.2f}% ({sec:.1f} s)")
    log("done")


def run_sp(a):
    import torch
    from ariadne.dataloader.region_patches_3d import volume_geometry
    from ariadne.joint import tokenset as TS
    from ariadne.joint.windows import KNN, OVERLAP, finish
    EJ = load_module("eval_joint", HERE / "eval_joint.py")
    dev = torch.device("cuda")
    f, mu, sd, snaps = setup(a)
    ck = torch.load(a.sp_ckpt, map_location="cpu", weights_only=False)
    model = TS.build_from_checkpoint(ck, dev)
    model.eval()
    model.eval_protocol = a.protocol                  # eval_tokenset.py's test protocol (W on every 3D grid)
    model.eval_types = {"cbl3d": "grid3d"}
    ev = EJ.Evaluator(model, dev, "bf16", n_max=32)
    p = 2
    shape = tuple(int(s) for s in f["u"].shape[2:])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fr = out / "rows.jsonl"
    done = {(r["frame"], r["sample"], r["time"], r["field"]) for r in read_rows(fr)}
    meta = meta_of(a, dict(method="sp", ckpt=a.sp_ckpt, protocol=a.protocol, ckpt_step=int(ck.get("step", -1))))
    for tok in [t for t in a.frames.split(",") if t]:
        G = frame_of(tok, p)
        gl, geo = volume_geometry(shape, p, 1.0 / G, OVERLAP, KNN)
        ctr = TS._pad3(gl.centers)                    # = tokenset.grid_builder_centres of a whole-domain builder
        log(f"frame {tok}: dx = 1/{G}, {len(gl.centers):,} tokens per field")
        for s, t in snaps:
            for fld in FIELDS:
                if (tok, s, t, fld) in done:
                    continue
                x = np.asarray(f[fld][s, t], np.float64)
                y = ((x - mu[fld]) / sd[fld]).astype(np.float32)
                w = finish(geo, gl.carve, np.ascontiguousarray(y).ravel(), 1.0,
                           dict(ds="cbl3d", field=fld, whole=True, origin=None))
                w["leaf_ctr"] = ctr
                t0 = time.time()
                preds, _ = ev.run([w])
                sec = time.time() - t0
                q = gl.carve[w["q_leaf"], w["q_slot"]]
                if len(np.unique(q)) != x.size:
                    raise RuntimeError("the whole-domain window does not cover every cell once")
                xp = mu[fld] + sd[fld] * preds[0]
                r = dict(method="sp", variant=tok, frame=tok, G_frame=G, sample=s, time=t, field=fld,
                         tokens=int(len(gl.centers)), **score(xp, x.ravel()[q]), seconds=sec, meta=meta)
                append_row(fr, r)
                log(f"sp {tok} s{s} t{t} {fld:11s} relL1 {r['relL1']:.3f}% anomaly {r['relL1_anomaly']:.2f}% "
                    f"({sec:.1f} s)")
    log("done")


def run_siren(a):
    import torch
    IB = load_module("inr_baseline", HERE / "inr_baseline.py")
    dev = torch.device("cuda")
    f, mu, sd, snaps = setup(a)
    codec = ZCodec(mu, sd)
    Siren = IB.make_siren_class(torch)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fr = out / "rows.jsonl"
    done = {(r["sample"], r["time"], r["steps"], r["lr_factor"]): r for r in read_rows(fr)}
    budgets = sorted(int(s) for s in a.budgets.split(","))
    factors = [float(s) for s in a.lr_factors.split(",")]
    G = int(f["u"].shape[2])
    ax = np.arange(G, dtype=np.float32)
    pts = np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)
    u, _ = IB.norm_coords(pts, "bbox")
    del pts
    target = TOKEN_BITS * (G // 2) ** 3 * len(FIELDS)
    w = IB.width_for_bits(target, 3, a.depth, len(FIELDS), "fp16", "bbox")
    lr0 = a.lr * min(1.0, a.w_ref / w)
    meta = meta_of(a, dict(method="siren", script=f"cbl_baselines.py (inr_baseline.py md5 {IB.md5_self()})"))
    log(f"[siren] {G}^3 x {len(FIELDS)} fields on {IB.gpu_name()}: width {w} (depth {a.depth}), target {target} bits, "
        f"lr0 {lr0:.2e}, budgets {budgets}, factors {factors}")
    for s, t in snaps:
        X = np.stack([np.asarray(f[fld][s, t], np.float64).reshape(-1) for fld in FIELDS], 1)    # (N, 4) physical
        anom = [float(np.abs(X[:, j] - X[:, j].mean()).sum()) for j in range(len(FIELDS))]
        if a.anomaly_loss:            # same targets y; physical values shifted by the snapshot mean (the error is not)
            m = X.mean(0)
            item = dict(u=u, y=codec.forward_fields(FIELDS, X, axis=1), x=X - m, valid=np.ones(len(FIELDS), bool))
            cod = ZCodec({fld: mu[fld] - m[j] for j, fld in enumerate(FIELDS)}, sd)
        else:
            item = dict(u=u, y=codec.forward_fields(FIELDS, X, axis=1), x=X, valid=np.ones(len(FIELDS), bool))
            cod = codec
        fs = IB.FieldSet(torch, dev, [item], cod, FIELDS)
        del item
        best_f = None
        for S in budgets:
            fac = factors if (S == budgets[0] or not a.pick_best) else [best_f]
            for fct in fac:
                if (s, t, S, fct) in done:
                    continue
                r = IB.fit_siren(torch, Siren, fs, (w, a.depth), S, lr0 * fct, "l1m", a.batch_points, a.seed,
                                 storages=("fp16", "fp16f"), w0=a.w0)
                row = dict(method="siren", sample=s, time=t, steps=S, lr_factor=fct, lr=lr0 * fct, width=w,
                           anomaly_loss=bool(a.anomaly_loss),
                           depth=a.depth, w0=a.w0, batch_points=a.batch_points,
                           params=IB.siren_params(3, w, a.depth, len(FIELDS)), target_bits=target,
                           bits={st: IB.siren_bits(3, w, a.depth, len(FIELDS), st, "bbox") for st in ("fp16", "fp16f")},
                           t_fit=r["t_fit"], loss=r["loss"], err={}, meta=meta)
                for st in ("fp16", "fp16f"):
                    e, tt = r[st]["abs_err"][0], r[st]["abs_true"][0]
                    row["err"][st] = {fld: dict(abs_err=float(e[j]), abs_true=float(tt[j]), abs_anom=anom[j],
                                                relL1=100 * float(e[j]) / float(tt[j]),
                                                relL1_anomaly=100 * float(e[j]) / anom[j])
                                      for j, fld in enumerate(FIELDS)}
                append_row(fr, row)
                done[(s, t, S, fct)] = row
                log(f"[siren] s{s} t{t} {S} steps lr x{fct:g}: anomaly fp16 "
                    f"{np.mean([v['relL1_anomaly'] for v in row['err']['fp16'].values()]):.3f} %, fp16f "
                    f"{np.mean([v['relL1_anomaly'] for v in row['err']['fp16f'].values()]):.3f} % ({r['t_fit']:.0f} s)")
            if S == budgets[0]:
                cand = [done[(s, t, S, fc)] for fc in factors if (s, t, S, fc) in done]
                best_f = min(cand, key=lambda q: np.mean([v["relL1_anomaly"] for v in q["err"]["fp16f"].values()]))[
                    "lr_factor"]
        del fs
        torch.cuda.empty_cache()
    log("done")


def run_neurcomp(a):
    import torch
    NCM = load_module("inr_neurcomp", HERE / "inr_neurcomp.py")
    IB = load_module("inr_baseline", HERE / "inr_baseline.py")
    sys.path.insert(0, a.neurcomp)
    NC = dict(siren=NCM.load("siren", Path(a.neurcomp) / "siren.py"), data=NCM.load("data", Path(a.neurcomp) / "data.py"),
              coder=NCM.load("net_coder", Path(a.neurcomp) / "net_coder.py"),
              utils=NCM.load("utils", Path(a.neurcomp) / "utils.py"))
    NC["siren_size"] = lambda k: sum(p.numel() for p in NC["siren"].FieldNet(SimpleNamespace(
        d_in=3, d_out=1, n_layers=NCM.N_LAYERS, w0=30, is_residual=True, layers=[k] * NCM.N_LAYERS)).parameters())
    dev = torch.device("cuda")
    tmp = os.environ.get("TMPDIR", "/tmp")
    f, mu, sd, snaps = setup(a)
    G = int(f["u"].shape[2])
    target = TOKEN_BITS * (G // 2) ** 3                 # per field
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fr = out / "rows.jsonl"
    done = {(r["sample"], r["time"], r["field"], r["cluster_bits"]) for r in read_rows(fr)}
    meta = meta_of(a, dict(method="neurcomp", neurcomp="c10f324", passes=a.passes, pass_decay=a.pass_decay))
    for s, t in snaps:
        for fld in FIELDS:
            x = np.asarray(f[fld][s, t], np.float64)
            for b in (int(v) for v in a.cluster_bits.split(",")):
                if (s, t, fld, b) in done:
                    continue
                k = NCM.width_for(target, b)
                rec, nb, tm, n_params, lr = NCM.fit_field(NC, x, k, b, dev, tmp, a.seed, a.passes, a.pass_decay)
                assert nb <= target, (nb, target)
                r = dict(method="neurcomp", variant=f"b{b}", sample=s, time=t, field=fld, cluster_bits=b, width=k,
                         params=n_params, lr=lr, bits=nb, target_bits=target, bpp=nb / x.size,
                         **score(rec.ravel(), x.ravel()), timing=dict(tm, encode=tm["train"] + tm["compress"]),
                         meta=meta)
                append_row(fr, r)
                log(f"[neurcomp] s{s} t{t} {fld:11s} b{b} w{k}: anomaly {r['relL1_anomaly']:.2f}% at {r['bpp']:.3f} "
                    f"bits/pt (train {tm['train']:.0f} s)")
    log("done")


# ──────────────────────────────────────────────────────────────────────────────
def cell(per_field):
    return float(np.mean([per_field[f] for f in FIELDS]))


def per_field_mean(rows, snaps):
    """{field: mean over the snapshots of relL1_anomaly} for rows with keys sample, time, field, relL1_anomaly."""
    out = {}
    for fld in FIELDS:
        v = [r["relL1_anomaly"] for r in rows if r["field"] == fld and (r["sample"], r["time"]) in snaps]
        if len(v) != len(snaps):
            return None
        out[fld] = float(np.mean(v))
    return out


def report(a):
    runs = dict(x.split("=", 1) for x in a.runs.split(",") if x)
    snaps = {(s, t) for s in (1, 3, 5, 7, 9) for t in (12, 24)}
    calib = {(8, 12), (8, 24)}
    S = dict(protocol="relative L1 of the anomaly per snapshot and field, mean over the 10 test snapshots (members "
                      "1,3,5,7,9 at t 12, 24), Table 1's cell = mean over u, v, w, temperature", methods={})

    def put(name, per, **kw):
        if per is None:
            log(f"{name}: incomplete")
            return
        S["methods"][name] = dict(per_field=per, cell=cell(per), **kw)
        log(f"{name:10s} " + " ".join(f"{k} {v:.3f}" for k, v in per.items()) + f" | cell {cell(per):.3f}")

    def frame_rows(d, frame, setting="quant"):
        return [r for r in read_rows(Path(d) / "rows.jsonl") if r.get("frame") == frame and r.get("setting", setting) == setting]

    if "pre" in runs:
        put("ariadne", per_field_mean(frame_rows(runs["pre"], "h64"), snaps), source=runs["pre"], frame="h64")
    if "ft" in runs:
        put("ft", per_field_mean(frame_rows(runs["ft"], a.ft_frame), snaps), source=runs["ft"], frame=a.ft_frame)
    if "opt" in runs:
        rows = read_rows(Path(runs["opt"]) / "rows.jsonl")
        flat = [dict(sample=r["sample"], time=r["time"], field=fld, relL1_anomaly=r["fields"][fld]["quant_opt"]["relL1_anomaly"])
                for r in rows for fld in FIELDS]
        qa = [dict(sample=r["sample"], time=r["time"], field=fld, relL1_anomaly=r["fields"][fld]["quant"]["relL1_anomaly"])
              for r in rows for fld in FIELDS]
        put("opt", per_field_mean(flat, snaps), source=runs["opt"], settings=rows[0]["settings"] if rows else None,
            encoder_tokens=per_field_mean(qa, snaps), minutes_per_snapshot=float(np.median([r["seconds"] for r in rows]) / 60)
            if rows else None)
    if "cnn" in runs:
        put("cnn", per_field_mean(read_rows(Path(runs["cnn"]) / "rows.jsonl"), snaps), source=runs["cnn"])
    if "sp" in runs:
        rows = read_rows(Path(runs["sp"]) / "rows.jsonl")
        frames = sorted({r["frame"] for r in rows})
        choose = [x for x in a.choose_from.split(",") if x in frames]
        pick, cal = None, {}
        if "sp_calib" in runs:
            cr = read_rows(Path(runs["sp_calib"]) / "rows.jsonl")
            for fr_ in choose:
                pf = per_field_mean([r for r in cr if r["frame"] == fr_], calib)
                if pf:
                    cal[fr_] = cell(pf)
            pick = min(cal, key=cal.get) if cal else None
        per_frame = {fr_: per_field_mean([r for r in rows if r["frame"] == fr_], snaps) for fr_ in frames}
        if pick:
            put("sp", per_frame[pick], source=runs["sp"], frame=pick, calibration=cal,
                test_by_frame={k: (cell(v) if v else None) for k, v in per_frame.items()})
    if "siren" in runs:
        rows = read_rows(Path(runs["siren"]) / "rows.jsonl")
        cfgs = sorted({(r["steps"], r["lr_factor"]) for r in rows})
        best, table = None, {}
        for st in ("fp16", "fp16f"):
            for S_, fct in cfgs:
                flat = [dict(sample=r["sample"], time=r["time"], field=fld, relL1_anomaly=r["err"][st][fld]["relL1_anomaly"])
                        for r in rows if (r["steps"], r["lr_factor"]) == (S_, fct) for fld in FIELDS]
                pf = per_field_mean(flat, snaps)
                if pf:
                    table[f"{st}|{S_}|{fct:g}"] = cell(pf)
                    if best is None or cell(pf) < best[0]:
                        best = (cell(pf), pf, st, S_, fct)
        if best:
            ex = next(r for r in rows if (r["steps"], r["lr_factor"]) == best[3:])
            put("siren", best[1], source=runs["siren"], storage=best[2], steps=best[3], lr_factor=best[4],
                width=ex["width"], bits=ex["bits"][best[2]], bpp=ex["bits"][best[2]] / (128 ** 3 * 4),
                t_fit_median=float(np.median([r["t_fit"] for r in rows if (r["steps"], r["lr_factor"]) == best[3:]])),
                variants=table)
    if "neurcomp" in runs:
        rows = read_rows(Path(runs["neurcomp"]) / "rows.jsonl")
        table, best = {}, None
        for b in sorted({r["cluster_bits"] for r in rows}):
            pf = per_field_mean([r for r in rows if r["cluster_bits"] == b], snaps)
            if pf:
                table[f"b{b}"] = cell(pf)
                if best is None or cell(pf) < best[0]:
                    best = (cell(pf), pf, b)
        if best:
            put("neurcomp", best[1], source=runs["neurcomp"], cluster_bits=best[2], variants=table,
                bpp=float(np.mean([r["bpp"] for r in rows if r["cluster_bits"] == best[2]])))
    rd = Path(a.render); rd.mkdir(parents=True, exist_ok=True)
    (rd / "summary.json").write_text(json.dumps(S, indent=1) + "\n")
    order = ["ariadne", "cnn", "sp", "ft", "opt", "siren", "neurcomp"]
    md = ["| method | " + " | ".join(FIELDS) + " | Table 1 cell |", "|---|" + "---|" * (len(FIELDS) + 1)]
    for m in order:
        if m in S["methods"]:
            d = S["methods"][m]
            md.append(f"| {m} | " + " | ".join(f"{d['per_field'][f]:.3f}" for f in FIELDS) + f" | {d['cell']:.3f} |")
    (rd / "table.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["cnn", "sp", "siren", "neurcomp", "report"])
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--samples", default="1,3,5,7,9")
    ap.add_argument("--times", default="12,24")
    ap.add_argument("--stat-samples", default="0,2,4,6,8")
    ap.add_argument("--stat-times", default="12,24")
    ap.add_argument("--check-stats", default=str(CHECK))
    ap.add_argument("--out", default="")
    ap.add_argument("--cnn-ckpt", default=str(AE / "CNN_pub_conv2x" / "best.pt"))
    ap.add_argument("--sp-ckpt", default=str(AE / "TokenSet_public_vq8192_qkn" / "ckpt_final.pt"))
    ap.add_argument("--protocol", default="W", choices=["G", "W"])
    ap.add_argument("--frames", default="h128,h64,h32")
    ap.add_argument("--budgets", default="4000,16000")
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--w-ref", type=int, default=402, help="inr_mhd256.py's: the 64^3 MHD's tuned width at its main rate")
    ap.add_argument("--lr-factors", default="0.5,1,2")
    ap.add_argument("--pick-best", action="store_true", default=True)
    ap.add_argument("--anomaly-loss", action="store_true", help="siren: fit the fields minus their snapshot means")
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--w0", type=float, default=30.0)
    ap.add_argument("--batch-points", type=int, default=65536)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--neurcomp", default="/path/to/scratch/ariadne/inr_baseline/neurcomp")
    ap.add_argument("--cluster-bits", default="6,9")
    ap.add_argument("--passes", type=int, default=75)
    ap.add_argument("--pass-decay", type=int, default=20)
    ap.add_argument("--runs", default="", help="report: label=dir,... (pre, ft, opt, cnn, sp_calib, sp, siren, neurcomp)")
    ap.add_argument("--ft-frame", default="h64")
    ap.add_argument("--choose-from", default="h32,h64,h128")
    ap.add_argument("--render", default=str(REPO / "renders/cbl_baselines"))
    a = ap.parse_args()
    if a.mode != "report" and not a.out:
        raise SystemExit("--out is required")
    dict(cnn=run_cnn, sp=run_sp, siren=run_siren, neurcomp=run_neurcomp, report=report)[a.mode](a)


if __name__ == "__main__":
    main()
