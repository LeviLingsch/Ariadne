#!/usr/bin/env python
"""Train the learned-token-set baseline (UPT-style; ariadne/joint/tokenset.py) on Ariadne's exact data pipeline.

Design: scripts/joint/BASELINE_DESIGN.md. Imports Ariadne's streams, windows, mixture, staging, transforms and window
loss normalisation unchanged (ariadne/joint/mixture.py, windows.py, transforms.py); the sources are
tokenset.TokenSetSource, which only adds leaf centres to the very same windows. Value transforms are copied from
Ariadne's run config (--transforms-from), so y space is identical.

  JOINT_LOCAL=$(ARIADNE=$SNAP bash $SNAP/scripts/joint/stage_to_local.sh --datasets role:train --splits train,val \
                --pou-strict --pou-n-max 16,32,64) || exit 1
  export JOINT_POU_STRICT=1
  python scripts/joint/train_tokenset.py --joint-root $JOINT_LOCAL --out $AE/TokenSet_<run> [--steps 300000] \
      [--stop-at N] [--decoder local|global] [--lr 3e-4] [--resume auto]

One optimizer step = one micro-batch per data type (5), sequential forward / backward with loss x 1/5, global clip 1.0,
AdamW (wd 0.01), one learning rate: linear warm-up over --warmup steps, cosine to --lr-min at --steps (--stop-at
truncates on the same schedule). Micro-batch loss = sum over windows of (mean L1 over the window's scored points + aux
weight x mean aux over its scored leaves) / the type's running mean windows per micro-batch (mixture.WindowNorm, as
Ariadne), + the VQ commitment loss. Validation every --val-every steps on Ariadne's fixed validation windows (val split,
8 per dataset, seed 12345, n32): MAE in y and rel-L1 in physical units per field, codebook usage per type.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import socket
import sys
import time
from pathlib import Path

import numpy as np
import torch

from ariadne.joint.mixture import (DEFAULT_WORKERS, TYPES, StreamConfig, TypeLoader, TypeStream, WindowNorm,
                                     exclude_table, mixture_table, registry_train_exclude, val_windows)
from ariadne.joint.registry import load_registry
from ariadne.joint.tokenset import TS_KW, TokenSetTokenizer, build_sources_ts, n_params
from ariadne.joint.transforms import FieldCodec, TransformSpec, inverse_torch_vec, summary_lines
from ariadne.joint.windows import collate_windows
from ariadne.joint.mixture import prepare
from ariadne.model.mixed_precision import autocast as mp_autocast

ARIADNE_CONFIG = "/path/to/work/ariadne/AE/Ariadne_v2q_F_vq8192/config.json"
LOG2 = math.log(2.0)


def scatter_sum(v, idx, n):
    return torch.zeros(n, device=v.device, dtype=v.dtype).index_add_(0, idx, v)


def scatter_mean(v, idx, n):
    return scatter_sum(v, idx, n) / scatter_sum(torch.ones_like(v), idx, n).clamp_min(1.0)


def entropy_bits(idx, size):
    if idx.numel() == 0:
        return 0.0, 0
    c = torch.bincount(idx.reshape(-1).long(), minlength=size).double()
    p = c[c > 0] / c.sum()
    return float(-(p * p.log()).sum() / LOG2), int((c > 0).sum())


def parse_kv(s, cast=float):
    out = {}
    for tok in str(s).split(","):
        if tok.strip():
            k, v = tok.split("=") if "=" in tok else tok.split(":")
            out[k.strip()] = cast(v)
    return out


def save_atomic(obj, path):
    path = Path(path)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def lr_at(step, a):
    if step < a.warmup:
        return a.lr * (step + 1) / a.warmup
    t = min(1.0, (step - a.warmup) / max(1, a.steps - a.warmup))
    return a.lr_min + 0.5 * (a.lr - a.lr_min) * (1 + math.cos(math.pi * t))


def micro_batch_loss(model, b, aux_w, denom=None, train=True):
    """-> (loss, pieces). Window means of the L1 on the scored points + aux_w x the aux on the scored leaves, summed and
    divided by `denom` (None: the batch's own window mean), + the VQ commitment loss."""
    nw = int(b["n_win"])
    r = model.forward_windows(b, train=train)
    l_w = scatter_mean((r["out"] - b["q_val"].float()).abs(), b["q_win"], nw)
    sel = b["leaf_scored"]
    aux_leaf = (r["m0"] - r["mean"]).abs() + (r["s0"] - r["logstd"]).abs()
    a_w = scatter_mean(aux_leaf[sel], b["leaf_win"][sel], nw)
    per_win = l_w + aux_w * a_w
    loss = per_win.mean() if denom is None else per_win.sum() / float(denom)
    commit = model.tok.morph_q.pop_commit() if train else None
    if commit is not None:
        loss = loss + commit
    return loss, dict(l_w=l_w.detach(), a_w=a_w.detach(), commit=None if commit is None else float(commit.detach()),
                      morph=r["morph_idx"][sel].detach(), amp=r["amp_idx"][sel].detach(), out=r["out"].detach())


def dump_crash(out, step, typ, b, say):
    """Save the failing micro-batch (CPU) and print its shapes, for offline reproduction."""
    try:
        nw = int(b["n_win"])
        lw = torch.bincount(b["leaf_win"].cpu(), minlength=nw).tolist()
        qw = torch.bincount(b["q_win"].cpu(), minlength=nw).tolist()
        say(f"[crash] step {step} type {typ}: {nw} windows, tokens per window {lw}, queries per window {qw}, slots "
            f"{tuple(b['leaf_mask'].shape)}, datasets {[m['ds'] for m in b['meta']]}")
        cb = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in b.items()}
        torch.save(dict(step=step, type=typ, batch=cb), Path(out) / f"crash_step{step}_{typ}.pt")
        say(f"[crash] saved {Path(out) / f'crash_step{step}_{typ}.pt'}")
    except Exception as e:                                   # noqa: BLE001  (the CUDA context may be broken)
        say(f"[crash] could not save the batch: {type(e).__name__}: {e}")


def point_params(b, codecs, dev):
    rows = [codecs[m["ds"]].params(m["field"]) for m in b["meta"]]
    P = torch.tensor(rows, dtype=torch.float64, device=dev)
    pp = P[b["q_win"]]
    return pp[:, 0], pp[:, 1], pp[:, 2], pp[:, 3], pp[:, 4]


@torch.no_grad()
def validate(model, val_sets, types_of, codecs, dev, precision):
    was = model.training
    model.eval()
    per_ds, per_type = {}, {}
    for name, batches in val_sets.items():
        typ = types_of[name]
        acc = dict(e=0.0, n=0, fields={})
        T = per_type.setdefault(typ, dict(morph=[], amp=[]))
        for bc in batches:
            b = prepare(bc, dev)
            with mp_autocast(precision, dev):
                r = model.forward_windows(b, train=False)
            out, q = r["out"], b["q_val"].float()
            acc["e"] += float((out - q).abs().sum()); acc["n"] += int(q.numel())
            sel = b["leaf_scored"]
            T["morph"].append(r["morph_idx"][sel].cpu()); T["amp"].append(r["amp_idx"][sel].cpu())
            ia, c, ce, sc, z0 = point_params(b, codecs, dev)
            xp = inverse_torch_vec(out, ia, c, ce, sc, z0)
            xt = inverse_torch_vec(q, ia, c, ce, sc, z0)
            for w, m in enumerate(b["meta"]):
                pm = b["q_win"] == w
                fa = acc["fields"].setdefault(m["field"], [0.0, 0.0])
                fa[0] += float((xp[pm] - xt[pm]).abs().sum()); fa[1] += float(xt[pm].abs().sum())
        rel = {f: 100.0 * e / max(t, 1e-300) for f, (e, t) in acc["fields"].items()}
        pooled = 100.0 * sum(e for e, _ in acc["fields"].values()) / max(sum(t for _, t in acc["fields"].values()), 1e-300)
        per_ds[name] = dict(type=typ, mae=acc["e"] / max(acc["n"], 1), relL1_phys=rel,
                            relL1_mean=float(np.mean(list(rel.values()))) if rel else None, relL1_pooled=pooled,
                            n_points=acc["n"])
    for typ, T in per_type.items():
        mi, ai = torch.cat(T.pop("morph")), torch.cat(T.pop("amp"))
        T["morph_bits"], T["morph_codes_used"] = entropy_bits(mi, int(model.tok.morph_q.codebook_size))
        T["amp_bits"], T["amp_codes_used"] = entropy_bits(ai, int(model.tok.amp_L))
    model.train(was)
    gm = [v["relL1_mean"] for v in per_ds.values() if v["relL1_mean"]]
    return dict(per_dataset=per_ds, per_type=per_type, geomean_relL1=float(np.exp(np.mean(np.log(gm)))) if gm else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", default="role:train")
    ap.add_argument("--joint-root", default=os.environ.get("JOINT_LOCAL"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=300000, help="schedule horizon")
    ap.add_argument("--stop-at", type=int, default=None)
    ap.add_argument("--warmup", type=int, default=5000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-min", type=float, default=0.0)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--aux-weight", type=float, default=0.1)
    ap.add_argument("--min-scored", type=int, default=24000)
    ap.add_argument("--max-encoded", type=int, default=160000)
    ap.add_argument("--win-points", type=int, default=48000)
    ap.add_argument("--win-points-volume", type=int, default=64000)
    ap.add_argument("--nmax-probs", default="16:0.25,32:0.5,64:0.25")
    ap.add_argument("--pool-items", type=int, default=3)
    ap.add_argument("--refresh-every", type=int, default=256)
    ap.add_argument("--refresh-min", type=int, default=8)
    ap.add_argument("--refresh-k", type=float, default=4.0)
    ap.add_argument("--workers", default=",".join(f"{k}={v}" for k, v in DEFAULT_WORKERS.items()))
    ap.add_argument("--val-windows", type=int, default=8)
    ap.add_argument("--val-batch", type=int, default=2)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--ckpt-every", type=int, default=2000)
    ap.add_argument("--keep-every", type=int, default=10000)
    ap.add_argument("--resume", default="auto")
    ap.add_argument("--max-wall-hours", type=float, default=None)
    ap.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--transforms-from", default=ARIADNE_CONFIG,
                    help="Ariadne run config.json (or checkpoint): its per-dataset transform records are used verbatim")
    ap.add_argument("--train-exclude", choices=["registry", "none"], default="registry")
    ap.add_argument("--decoder", choices=["local", "global"], default=TS_KW["decoder"])
    ap.add_argument("--d", type=int, default=TS_KW["d"])
    ap.add_argument("--enc-depth", type=int, default=TS_KW["enc_depth"])
    ap.add_argument("--dec-depth", type=int, default=TS_KW["dec_depth"])
    ap.add_argument("--cross-depth", type=int, default=TS_KW["cross_depth"])
    ap.add_argument("--k-enc", type=int, default=TS_KW["k_enc"])
    ap.add_argument("--k-dec", type=int, default=TS_KW["k_dec"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--sync-debug", action="store_true", help="synchronize after every micro-batch (debugging)")
    ap.add_argument("--no-qk-norm", action="store_true", help="attention without QK-normalisation (runs before 13 Oct 2026)")
    ap.add_argument("--quant", choices=["vq", "cont"], default="vq",
                    help="vq: Ariadne's quantization (default); cont: continuous latents, same 9 channels, no quantization "
                         "(the unquantized baseline; Ariadne's --bypass-quant map). Ignored on resume (checkpoint's)")
    ap.add_argument("--gn-abort", type=float, default=1000.0,
                    help="divergence guard: gradient norm (before clipping) above this, or non-finite, ...")
    ap.add_argument("--gn-abort-steps", type=int, default=200,
                    help="... for this many consecutive optimizer steps -> save ckpt_diverged.pt, write DIVERGED, exit 4")
    ap.add_argument("--ignore-diverged", action="store_true", help="resume even though the run dir has a DIVERGED marker")
    args = ap.parse_args()

    if not args.joint_root:
        raise SystemExit("--joint-root (or $JOINT_LOCAL) is required")
    stop = min(args.stop_at or args.steps, args.steps)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device if (torch.cuda.is_available() or args.device == "cpu") else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    workers = {t: int(v) for t, v in parse_kv(args.workers, int).items()}
    nmax_probs = {int(k): float(v) for k, v in parse_kv(args.nmax_probs).items()}
    say = lambda *a: print(*a, flush=True)                  # noqa: E731

    if (out / "DIVERGED").exists() and not args.ignore_diverged:
        say(f"[tokenset] {out / 'DIVERGED'} exists: this run diverged; not resuming (pass --ignore-diverged to override)")
        sys.stdout.flush()
        os._exit(4)
    ck = None
    if args.resume not in ("none", "", None):
        p = out / "ckpt_last.pt" if args.resume == "auto" else Path(args.resume)
        if p.exists():
            ck = torch.load(p, map_location="cpu", weights_only=False)
            say(f"[tokenset] resuming from {p} (step {ck['step']}, resume #{ck.get('resume_count', 0) + 1})")
        elif args.resume != "auto":
            raise SystemExit(f"--resume {p}: not found")
    if ck is not None:          # the schedule and loss settings are the checkpoint's (a continuation keeps its run's lr)
        for k in ("steps", "warmup", "lr", "lr_min", "weight_decay", "clip", "aux_weight"):
            v = ck["config"]["args"][k]
            if getattr(args, k) != v:
                say(f"[tokenset] resume: --{k.replace('_', '-')} {getattr(args, k)} ignored, the checkpoint's {v} is used")
                setattr(args, k, v)
        stop = min(args.stop_at or args.steps, args.steps)
    resume_count = (ck.get("resume_count", 0) + 1) if ck else 0
    seed = args.seed
    torch.manual_seed(seed + 1000 * resume_count); np.random.seed(seed + 1000 * resume_count)
    random.seed(seed + 1000 * resume_count)

    reg = load_registry()
    names = reg.names(args.datasets)
    if any(reg[n]["role"] != "train" for n in names):
        raise SystemExit("held-out datasets can never be trained on")
    types_of = {n: reg[n]["type"] for n in names}
    cfg_s = StreamConfig(min_scored=args.min_scored, max_encoded=args.max_encoded, win_points=args.win_points,
                         win_points_volume=args.win_points_volume, nmax_probs=nmax_probs, pool_items=args.pool_items,
                         refresh_every=args.refresh_every, refresh_min=args.refresh_min, refresh_k=args.refresh_k)
    if ck is not None:
        tsrc = ck["config"]
    else:
        p = Path(args.transforms_from)
        tsrc = (json.loads(p.read_text()) if p.suffix == ".json" else
                torch.load(p, map_location="cpu", weights_only=False)["config"])
    codecs = {n: FieldCodec.from_record(r) for n, r in tsrc["transforms"].items() if n in names}
    missing = [n for n in names if n not in codecs]
    if missing:
        raise SystemExit(f"transform records missing for {missing} in {args.transforms_from}")
    ts = tsrc.get("transform_spec")
    spec = TransformSpec.parse(ts.get("text") if ts else None)
    if ck is not None:
        excl = {n: list(v) for n, v in (ck["config"].get("train_exclude_members") or {}).items()}
    else:
        excl = registry_train_exclude(reg, names) if args.train_exclude == "registry" else {}
        ref = tsrc.get("train_exclude_members") or {}
        if args.train_exclude == "registry" and {k: sorted(v) for k, v in excl.items()} != {k: sorted(v) for k, v in ref.items()}:
            say(f"[tokenset] WARNING: train_exclude differs from the transform source run's: {excl} vs {ref}")
    t0 = time.time()
    train_src = build_sources_ts(names, reg, args.joint_root, "train", cfg_s, codecs=codecs, strict=True, log=say,
                                 exclude=excl, spec=spec)
    for line in summary_lines(codecs):
        say(f"[tokenset] transform: {line}")
    val_src = build_sources_ts(names, reg, args.joint_root, "val", cfg_s, codecs=codecs, strict=True, log=None)
    say(f"[tokenset] sources built in {time.time() - t0:.0f} s")
    t0 = time.time()
    val_sets = {}
    for srcs in val_src.values():
        for s in srcs:
            ws = val_windows(s, args.val_windows, seed=12345, n_max=32)
            val_sets[s.name] = [collate_windows(ws[i:i + args.val_batch]) for i in range(0, len(ws), args.val_batch)]
    say(f"[tokenset] validation: {args.val_windows} windows x {len(val_sets)} datasets "
        f"({sum(int(b['n_q']) for v in val_sets.values() for b in v):,} scored points, {time.time() - t0:.0f} s; "
        f"Ariadne's fixed windows)")

    if ck is not None:
        model = TokenSetTokenizer.from_config(ck["config"]["model"]).to(dev)
    else:
        model = TokenSetTokenizer(decoder=args.decoder, d=args.d, enc_depth=args.enc_depth, dec_depth=args.dec_depth,
                                  cross_depth=args.cross_depth, k_enc=args.k_enc, k_dec=args.k_dec,
                                  qk_norm=not args.no_qk_norm, quant=args.quant).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0, weight_decay=args.weight_decay, betas=(0.9, 0.999))
    start, ema, emax, exposure = 0, {}, {}, {}
    wnorm = WindowNorm()
    if ck is not None:
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start = int(ck["step"])
        ema = dict(ck.get("ema", {}))
        wnorm = WindowNorm(ck.get("win_stat", {}))
        exposure = {n: list(v) for n, v in ck.get("exposure", {}).items()}
    cfg = dict(args=vars(args), model=model.config(), n_params=n_params(model), datasets=names, types=types_of,
               mixture=mixture_table(train_src), transforms={n: cd.record() for n, cd in codecs.items()},
               transform_spec=spec.to_dict(), transforms_from=str(args.transforms_from),
               train_exclude_members=excl, train_exclude=exclude_table(train_src),
               leaves=dict(grid_block={"2": 4, "3": 2}, crop3d=cfg_s.crop3d, rim3d=cfg_s.rim3d, nmax_probs=nmax_probs,
                           win_points=cfg_s.win_points, win_points_volume=cfg_s.win_points_volume,
                           eval_leaf="n32 (points), block (grids)", supernodes="one per leaf (train: random point; "
                           "eval: the point nearest the leaf centroid)"),
               precision=dict(label="bf16-autocast, head + quantizer fp32" if args.precision == "bf16" else "fp32",
                              tf32=False),
               code_snapshot=os.environ.get("JOINT_CODE_SNAPSHOT", str(Path(__file__).resolve().parents[2])),
               job_id=os.environ.get("SLURM_JOB_ID"), host=socket.gethostname(), joint_root=str(args.joint_root))
    (out / "config.json").write_text(json.dumps(cfg, indent=1, default=str))
    cont = model.kw.get("quant", "vq") == "cont"
    say(f"[tokenset] model {n_params(model):,} params ({model.kw['decoder']} decoder); "
        + ("CONTINUOUS latents (no quantization)" if cont else
           f"{cfg['model']['bits_per_token']:.4f} bits/token (morph {model.tok.morph_q.num_codes:,} codes x amp "
           f"{model.tok.amp_L:,} levels)")
        + f"; device {dev}; {cfg['precision']['label']}; TF32 off")
    say(f"[tokenset] schedule: horizon {args.steps}, warm-up {args.warmup}, lr {args.lr:g} -> {args.lr_min:g} (cosine), "
        f"stop at {stop}; start {start}")

    active = [t for t in TYPES if train_src[t]]
    streams = {t: TypeStream(t, train_src[t], cfg_s, seed=seed, resume_count=resume_count) for t in active}
    loaders = {t: TypeLoader(streams[t], workers.get(t, 2), dev) for t in active}
    say("[tokenset] streams: " + ", ".join(f"{t} ({len(train_src[t])} datasets, {workers.get(t, 2)} workers)" for t in active))

    def jlog(rec):
        with open(out / "metrics.jsonl", "a") as f:
            f.write(json.dumps(rec, default=float) + "\n")

    def save(tag, step):
        save_atomic(dict(model=model.state_dict(), opt=opt.state_dict(), step=step, config=cfg, resume_count=resume_count,
                         ema=ema, win_stat=wnorm.state(), exposure=exposure, saved=time.strftime("%Y-%m-%dT%H:%M:%S"),
                         rng=dict(torch=torch.get_rng_state(), numpy=np.random.get_state(), python=random.getstate(),
                                  cuda=torch.cuda.get_rng_state_all() if dev.type == "cuda" else None)), out / tag)

    def run_val(step):
        tv = time.time()
        r = validate(model, val_sets, types_of, codecs, dev, args.precision)
        for n, v in r["per_dataset"].items():
            fl = " ".join(f"{f} {x:.3f}" for f, x in v["relL1_phys"].items())
            say(f"[val {step:6d}] {v['type']:9s} {n:18s} MAE_y {v['mae']:.5f} | relL1% mean {v['relL1_mean']:.3f} "
                f"pooled {v['relL1_pooled']:.3f} | {fl}")
        for t, v in r["per_type"].items():
            say(f"[val {step:6d}] {t:9s} codebook morph {v['morph_bits']:.2f} bits ({v['morph_codes_used']} codes) amp "
                f"{v['amp_bits']:.2f} bits ({v['amp_codes_used']})")
        say(f"[val {step:6d}] geometric mean of mean rel-L1 over {len(r['per_dataset'])} datasets: {r['geomean_relL1']:.4f}% "
            f"({time.time() - tv:.0f} s)")
        jlog(dict(kind="val", step=step, time=time.time(), val_s=time.time() - tv, **r))
        return r

    model.train()
    if start == 0:
        run_val(0)
    t_start = time.time()
    t_log, s_log = time.time(), start
    wait0 = {t: 0.0 for t in active}
    peak = {t: 0.0 for t in active}
    acc = {t: dict(loss=[], aux=[], nwin=[]) for t in active}
    n_bad = 0                    # consecutive optimizer steps with an exploding / non-finite gradient norm
    step = start
    while step < stop:
        lr = lr_at(step, args)
        for g in opt.param_groups:
            g["lr"] = lr
        log_now = (step + 1) % args.log_every == 0 or step == start
        info = {}
        for t in active:
            b = loaders[t].sample()
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            nwin = int(b["n_win"])
            denom = wnorm.denom(t, nwin)
            if args.sync_debug:          # shapes recorded on the CPU before the forward (the CUDA context may break)
                last_shapes = dict(step=step, type=t, windows=nwin,
                                   tokens=torch.bincount(b["leaf_win"], minlength=nwin).tolist(),
                                   queries=torch.bincount(b["q_win"], minlength=nwin).tolist(),
                                   slots=tuple(b["leaf_mask"].shape), points=int(b["leaf_mask"].sum()),
                                   n_max=b.get("n_max"), datasets=[m["ds"] for m in b["meta"]])
            try:
                with mp_autocast(args.precision, dev):
                    loss, d = micro_batch_loss(model, b, args.aux_weight, denom=denom)
                wnorm.update(t, nwin)
                (loss / len(active)).backward()
                if args.sync_debug:
                    torch.cuda.synchronize()
            except Exception:
                if args.sync_debug:
                    say(f"[crash] shapes before the failing forward: {last_shapes}")
                dump_crash(out, step, t, b, say)
                raise
            if dev.type == "cuda":
                peak[t] = max(peak[t], torch.cuda.max_memory_allocated() / 2 ** 30)
            for m, lv in zip(b["meta"], d["l_w"].tolist()):
                ema[m["ds"]] = lv if m["ds"] not in ema else 0.98 * ema[m["ds"]] + 0.02 * lv
                emax[m["ds"]] = max(emax.get(m["ds"], 0.0), lv)
                ex = exposure.setdefault(m["ds"], [0, 0])
                ex[0] += 1; ex[1] += int(m["n_scored"])
            lval = float(loss.detach())
            if not math.isfinite(lval):
                raise SystemExit(f"[tokenset] non-finite loss at step {step} type {t}: {lval}")
            wmean = float((d["l_w"] + args.aux_weight * d["a_w"]).mean())
            acc[t]["loss"].append(wmean); acc[t]["aux"].append(float(d["a_w"].mean())); acc[t]["nwin"].append(nwin)
            if log_now:
                mb, mu = entropy_bits(d["morph"], int(model.tok.morph_q.codebook_size))
                ab, au = entropy_bits(d["amp"], int(model.tok.amp_L))
                info[t] = dict(loss=wmean, aux=float(d["a_w"].mean()), windows=nwin, n_max=b.get("n_max"),
                               scored=int(b["n_q"]), enc_points=int(b["leaf_mask"].sum()),
                               tokens=int(b["leaf_mask"].shape[0]), morph_bits=mb, morph_codes=mu, amp_bits=ab,
                               amp_codes=au, vq_commit=d.get("commit"))
            del b, loss, d
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        gnf = float(gn)
        n_bad = n_bad + 1 if (not math.isfinite(gnf) or gnf > args.gn_abort) else 0
        if n_bad >= args.gn_abort_steps:
            save("ckpt_diverged.pt", step)
            (out / "DIVERGED").write_text(json.dumps(dict(step=step, grad_norm=gnf, consecutive=n_bad,
                                                          threshold=args.gn_abort, time=time.strftime("%Y-%m-%dT%H:%M:%S"))))
            say(f"[tokenset] DIVERGED: gradient norm > {args.gn_abort:g} or non-finite for {n_bad} consecutive steps "
                f"(last {gnf:.3g}) at step {step}; saved ckpt_diverged.pt, wrote DIVERGED; stopping")
            jlog(dict(kind="diverged", step=step, grad_norm=gnf, consecutive=n_bad))
            sys.stdout.flush()
            os._exit(4)
        if log_now:
            el = time.time() - t_log
            sps = (step - s_log) / max(el, 1e-9)
            waits = {t: loaders[t].wait - wait0[t] for t in active}
            for t in active:
                i = info[t]
                i["peak_gb"] = peak[t]
                say(f"[step {step:6d}] {t:9s} loss {i['loss']:.5f} aux {i['aux']:.4f} | {i['windows']} win n_max "
                    f"{i['n_max']} | scored {i['scored']:,} enc {i['enc_points']:,} pts / {i['tokens']:,} tokens | codes "
                    f"morph {i['morph_bits']:.2f} b ({i['morph_codes']}) amp {i['amp_bits']:.2f} b ({i['amp_codes']}) | "
                    f"peak {i['peak_gb']:.2f} GB | wait {100 * waits[t] / max(el, 1e-9):.1f}%")
            vq = model.tok.morph_q
            if not cont:
              say(f"[vq   {step:6d}] active codes {vq.active_codes():,} of {vq.num_codes:,} | restarts so far "
                f"{int(vq.n_restarts):,} | commit " + " ".join(f"{t} {info[t]['vq_commit']:.4f}" for t in active
                                                               if info[t].get("vq_commit") is not None))
            say(f"[step {step:6d}] total loss {sum(np.mean(acc[t]['loss']) for t in active) / len(active):.5f} | gn "
                f"{float(gn):.3f} | lr {lr:.2e} | {sps:.2f} it/s | data wait {100 * sum(waits.values()) / max(el, 1e-9):.1f}% "
                f"| peak {max(peak.values()):.2f} GB | ema " + " ".join(f"{n} {ema[n]:.4f}/max {emax.get(n, 0):.3f}"
                                                                         for n in sorted(ema)))
            jlog(dict(kind="train", step=step, time=time.time(), it_s=sps, grad_norm=float(gn), lr=lr,
                      data_wait={t: waits[t] / max(el, 1e-9) for t in active},
                      data_wait_total=sum(waits.values()) / max(el, 1e-9),
                      loss_mean={t: float(np.mean(acc[t]["loss"])) for t in active}, types=info, ema=dict(ema),
                      window_loss_max=dict(emax), active_codes=vq.active_codes(), peak_gb=dict(peak),
                      exposure={n: dict(windows=v[0], scored_points=v[1]) for n, v in exposure.items()}))
            t_log, s_log = time.time(), step
            wait0 = {t: loaders[t].wait for t in active}
            peak = {t: 0.0 for t in active}
            acc = {t: dict(loss=[], aux=[], nwin=[]) for t in active}
            emax = {}
        if step % args.val_every == 0 or step == stop:
            run_val(step)
        if step % args.ckpt_every == 0 or step == stop:
            save("ckpt_last.pt", step)
            say(f"[tokenset] saved ckpt_last.pt at step {step}")
        if step % args.keep_every == 0:
            save(f"ckpt_step{step}.pt", step)
        if args.max_wall_hours and (time.time() - t_start) / 3600 > args.max_wall_hours and step < stop:
            save("ckpt_last.pt", step)
            say(f"[tokenset] wall-time limit: saved ckpt_last.pt at step {step}; resubmit with --resume auto")
            break
    if step >= stop:
        save("ckpt_final.pt" if stop == args.steps else f"ckpt_stop{step}.pt", step)
        say(f"[tokenset] done: step {step}")
    summ = dict(kind="summary", step=step, wall_s=time.time() - t_start,
                data_wait_total_s={t: loaders[t].wait for t in active},
                exposure={n: dict(windows=v[0], scored_points=v[1]) for n, v in exposure.items()})
    jlog(summ)
    say("[tokenset] SUMMARY " + json.dumps(summ, default=float))
    sys.stdout.flush()
    os._exit(0 if step >= stop else 3)


if __name__ == "__main__":
    main()
