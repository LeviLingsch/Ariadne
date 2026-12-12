#!/usr/bin/env python
"""Fine-tune a trained tokenizer (Ariadne or the Supernode Perceiver, SP) on ONE dataset (compression table, 3 Nov 2026;
renders/compression_finetune/README.md).

One recipe for every dataset and both models: start from the final checkpoint, train on that dataset's training split
alone for a fixed number of steps (linear warm-up over --warmup steps, then cosine decay to 0) and keep the checkpoint
with the lowest validation error.
  Ariadne  the phase-B parameters, loss and peak learning rates of the init run (train_joint.py phase B, as in
           train_cbl_blocks.py): tokenizer encoder + heads at lr_tok_min, encoder context at lr_ctx, context decoder at
           lr_dec; the local decoder stays frozen; loss = train_joint.micro_batch_loss(phase B): context-decoder L1 on the
           scored points + aux weight x aux + VQ commitment.
  SP       train_tokenset.py's parameters, loss (train_tokenset.micro_batch_loss) and peak learning rate (the init run's
           --lr), quantized checkpoints only.
Data: the init run's window settings (min_scored, max_encoded, window sizes, n_max mixture, pools), one micro-batch per
optimizer step (one data type's share of a pre-training step), the pre-training's window-loss normalisation
(mixture.WindowNorm), AdamW with the init run's weight decay, betas and clip. Values: the init checkpoint's transform
record for a training dataset; for a held-out dataset eval_joint.py's rule for it (FieldCodec.from_dataset, calib
statistics). The saved config records it, so eval_joint.py / eval_tokenset.py decode the fine-tuned model in that space.
Splits: training datasets: train (minus the init run's train_exclude members) / val. Held-out datasets (test + calib
only): the calib split, member-disjoint: every --calib-val-every-th calib member (sorted) is the validation set, the rest
is trained on ("few-shot"); the test split is never read.
Validation every --val-every steps (and at the end) on --val-windows fixed windows (mixture.val_windows, seed 12345, n32);
score = the mean over fields of the rel-L1 in physical units. ckpt_best.pt = the best step > 0 (best.json), ckpt_final.pt
= the last step, ckpt_last.pt = resume state (--resume auto, the default, continues from it).

  python scripts/joint/finetune_dataset.py --model ariadne --dataset drivaerml_surf --joint-root $JOINT_LOCAL \\
      --init $AE/Ariadne_public_fields_geo/ckpt_final.pt --out $AE/ft_ariadne_drivaerml_surf --steps 10000

Opt-in (3 Nov 2026, renders/inr_baseline): --norm sample fine-tunes with per-sample normalization (the normalization
test's arm C on any data type, sample_norm_codec): the saved transform record carries per-item constants, so the test
evaluation needs inr_baseline.py ariadne (eval_joint.py supports per-item records on grids only).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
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

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

from ariadne.joint.format import JointDataset                                 # noqa: E402
from ariadne.joint.mixture import (DatasetSource, StreamConfig, TypeLoader, TypeStream, WindowNorm,  # noqa: E402
                                     val_windows)
from ariadne.joint.registry import load_registry                              # noqa: E402
from ariadne.joint.transforms import FieldCodec                               # noqa: E402
from ariadne.joint.windows import collate_windows                             # noqa: E402
from ariadne.model.mixed_precision import autocast as mp_autocast             # noqa: E402

LOG2 = math.log(2.0)


def load_module(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def save_atomic(obj, path):
    path = Path(path)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def sha16(path, block=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(block)
            if not b:
                break
            h.update(b)
    return h.hexdigest()[:16]


def entropy_bits(idx, size):
    if idx.numel() == 0:
        return 0.0, 0
    c = torch.bincount(idx.reshape(-1).long(), minlength=size).double()
    p = c[c > 0] / c.sum()
    return float(-(p * p.log()).sum() / LOG2), int((c > 0).sum())


def lr_factor(step, warmup, steps):
    """Linear warm-up over `warmup` steps, then cosine to 0 at `steps` (0-based optimizer step)."""
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, steps - warmup))))


def sample_norm_codec(ds, base, split, exclude_members, spec, floor_frac, n_ref):
    """--norm sample (opt-in, 3 Nov 2026; renders/inr_baseline): per-sample normalization, the normalization test's
    arm C (ariadne/joint/item_norm.py, mode 'sample') on any data type. Every (item, field) by its own statistics
    (the registry's rule: mean / std, or winsorized 'clipped' moments), the scale floored at floor_frac x the per-dataset
    scale (base, arm A's); the kind per field by the transform rule of `spec` (asinh:32 above |z|max 100) on the
    per-item |z|max of up to n_ref evenly spaced training items (the split's members minus exclude_members)."""
    from ariadne.joint.item_norm import ItemNormCodec, robust_stats
    reg = load_registry()
    st = reg[ds.name].get("stats") or {}
    per = st.get("per_field") or {}
    rules = {f: ("clipped" if per.get(f, st.get("norm")) == "clipped" else "standard") for f in ds.fields}
    kind, kc = (spec or {}).get("rule", ["asinh", 32.0])
    thr = float((spec or {}).get("threshold", 100.0))
    mem, _ = ds.meta(split)
    excl = set(int(m) for m in exclude_members)
    cand = [i for i in range(ds.n_items(split)) if int(mem[i]) not in excl]
    sel = [cand[k] for k in np.unique(np.linspace(0, len(cand) - 1, min(n_ref, len(cand))).round().astype(int))]
    zmax = {f: 0.0 for f in ds.fields}
    for i in sel:
        it = ds.item(split, i)
        for fi, f in enumerate(ds.fields):
            if not it["valid"][fi]:
                continue
            x = np.asarray(it["values"][fi] if ds.kind == "grid" else it["values"][:, fi], np.float64).ravel()
            x = x[np.isfinite(x)]
            c, sd = robust_stats(x, rules[f])
            sc = max(sd, floor_frac * float(base.records[f]["scale"]))
            zmax[f] = max(zmax[f], float(max(abs(x.max() - c), abs(x.min() - c)) / sc))
    fields = {}
    for f in ds.fields:
        r = base.records[f]
        by_rule = zmax[f] > thr
        fields[f] = dict(kind=kind if by_rule else "none", c=float(kc) if by_rule else None, center=float(r["center"]),
                         scale=float(r["scale"]), base_center=float(r["center"]), base_scale=float(r["scale"]),
                         rule=rules[f], zmax=zmax[f], stats_split=f"{split} (per item, {len(sel)} items)",
                         threshold=thr, source="rule" if by_rule else "default")
    return ItemNormCodec(dict(dataset=ds.name, manifest_md5=base.md5, fields=fields,
                              item_norm=dict(mode="sample", floor_frac=float(floor_frac), field_order=list(ds.fields))))


def calib_members(ds, every):
    """Held-out datasets: (train members, validation members) of the calib split, member-disjoint: every `every`-th
    member of the sorted calib members validates."""
    mem, _ = ds.meta("calib")
    um = np.unique(np.asarray(mem, np.int64))
    if len(um) < 2:
        raise SystemExit(f"{ds.name}: calib has {len(um)} member(s); cannot split off a validation member")
    val = um[every - 1::every] if len(um) >= every else um[-1:]
    return [int(m) for m in um if m not in set(val.tolist())], [int(m) for m in val]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["ariadne", "sp"], required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--init", required=True, help="the trained (final) checkpoint to start from")
    ap.add_argument("--out", required=True)
    ap.add_argument("--joint-root", default=os.environ.get("JOINT_LOCAL"), help="staged root (default $JOINT_LOCAL)")
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--lr-tok", type=float, default=None, help="Ariadne tokenizer lr (default: the init run's lr_tok_min)")
    ap.add_argument("--lr-dec", type=float, default=None, help="Ariadne context-decoder lr (default: the init run's)")
    ap.add_argument("--lr-ctx", type=float, default=None, help="Ariadne encoder-context lr (default: the init run's)")
    ap.add_argument("--lr", type=float, default=None, help="SP lr (default: the init run's)")
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--val-windows", type=int, default=32)
    ap.add_argument("--val-batch", type=int, default=2, help="validation windows per forward")
    ap.add_argument("--calib-val-every", type=int, default=4,
                    help="held-out datasets: every k-th calib member (sorted) is the validation set")
    ap.add_argument("--workers", type=int, default=8, help="data-loader workers of the one stream")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--ckpt-every", type=int, default=1000, help="ckpt_last.pt (resume state) interval")
    ap.add_argument("--resume", default="auto", help="auto (ckpt_last.pt in --out if present) | none")
    ap.add_argument("--max-minutes", type=float, default=None,
                    help="save ckpt_last.pt and exit 3 after this many minutes (resubmit to continue)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--norm", default="dataset", choices=["dataset", "sample"],
                    help="opt-in 'sample': per-sample normalization (normalization test arm C, any data type)")
    ap.add_argument("--floor-frac", type=float, default=0.05, help="--norm sample: scale floor x the dataset scale")
    ap.add_argument("--norm-ref-items", type=int, default=64, help="--norm sample: training items for the asinh rule")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if not a.joint_root:
        raise SystemExit("--joint-root (or $JOINT_LOCAL) is required: stage the data first (stage_to_local.sh)")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "DONE").exists():
        say(f"[ft] {out / 'DONE'} exists: this fine-tune is complete; nothing to do")
        return
    dev = torch.device(a.device if (torch.cuda.is_available() or a.device == "cpu") else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False           # the models' fp32 islands must be true fp32
    torch.backends.cudnn.allow_tf32 = False
    ari = a.model == "ariadne"
    if ari:
        TJ = load_module("train_joint", HERE / "train_joint.py")
        from ariadne.joint.model import JointTokenizer as Model
        Source = DatasetSource
    else:
        TJ = load_module("train_tokenset", HERE / "train_tokenset.py")
        from ariadne.joint.tokenset import TokenSetSource as Source
        from ariadne.joint.tokenset import TokenSetTokenizer as Model

    # ── resume / init ────────────────────────────────────────────────────────
    ck = None
    if a.resume == "auto" and (out / "ckpt_last.pt").exists():
        ck = torch.load(out / "ckpt_last.pt", map_location="cpu", weights_only=False)
        if ck["config"]["args"]["steps"] != a.steps or ck["config"]["args"]["dataset"] != a.dataset:
            raise SystemExit(f"{out / 'ckpt_last.pt'} is another run (steps / dataset differ)")
        say(f"[ft] resuming from {out / 'ckpt_last.pt'} (step {ck['step']}, resume #{ck['resume_count'] + 1})")
    ck0 = torch.load(a.init, map_location="cpu", weights_only=False)
    c0 = ck0["config"]
    pa = c0["args"]
    resume_count = ck["resume_count"] + 1 if ck else 0
    torch.manual_seed(a.seed + 1000 * resume_count); np.random.seed(a.seed + 1000 * resume_count)
    random.seed(a.seed + 1000 * resume_count)

    reg = load_registry()
    name = a.dataset
    e = reg[name]
    typ, role = e["type"], e["role"]
    ds = JointDataset(name, root=a.joint_root)
    if role == "train":
        codec = FieldCodec.from_record(c0["transforms"][name])
        tr_split, va_split = "train", "val"
        tr_excl = list((c0.get("train_exclude_members") or {}).get(name) or [])
        va_excl, split_note = [], "train split (minus the init run's train_exclude members) / val split"
    else:                          # held-out: eval_joint.py's rule, calib only, member-disjoint validation
        if name in c0.get("transforms", {}):
            raise SystemExit(f"{name} is held out but the init checkpoint has a transform record for it")
        codec = FieldCodec.from_dataset(ds)
        tr_split = va_split = "calib"
        tr_m, va_m = calib_members(ds, a.calib_val_every)
        tr_excl, va_excl = va_m, tr_m
        split_note = (f"calib split, member-disjoint: {len(tr_m)} members trained on, {len(va_m)} validate "
                      f"(every {a.calib_val_every}th sorted member: {va_m}); test never read")
    if a.norm == "sample":                          # opt-in: per-sample normalization (normalization test arm C)
        codec = sample_norm_codec(ds, codec, tr_split, tr_excl, c0.get("transform_spec"), a.floor_frac,
                                  a.norm_ref_items)
        if FieldCodec.from_record(codec.record()).record() != codec.record():
            raise SystemExit(f"{name}: the per-sample record does not survive its round trip")
    else:
        rt = FieldCodec.from_record(codec.record())     # what eval_joint.py rebuilds from the saved config
        if any(rt.params(f) != codec.params(f) for f in codec.records):
            raise SystemExit(f"{name}: the value transform does not survive its record round trip")
    say(f"[ft] {a.model} on {name} ({typ}, {role}): {split_note}")
    say(f"[ft] values: " + ", ".join(f"{f} [{codec.describe(f)}]" for f in codec.records) + f"; md5 {codec.md5}")
    cfg_s = StreamConfig(min_scored=pa["min_scored"], max_encoded=pa["max_encoded"], win_points=pa["win_points"],
                         win_points_volume=pa["win_points_volume"],
                         nmax_probs={int(k): float(v) for k, v in TJ.parse_kv(pa["nmax_probs"]).items()},
                         pool_items=pa["pool_items"], refresh_every=pa["refresh_every"], refresh_min=pa["refresh_min"],
                         refresh_k=pa["refresh_k"])
    src_tr = Source(name, a.joint_root, tr_split, typ, cfg_s, codec=codec, strict=True, exclude_members=tr_excl,
                    window_closure=e.get("window_closure"))
    src_va = Source(name, a.joint_root, va_split, typ, cfg_s, codec=codec, strict=True, exclude_members=va_excl,
                    window_closure=e.get("window_closure"))
    say(f"[ft] train {tr_split}: {src_tr.n_items} items, {src_tr.n_comp} components ({len(src_tr.excluded_items)} items "
        f"excluded) | val {va_split}: {src_va.n_comp} components ({len(src_va.excluded_items)} items excluded)")
    t0 = time.time()
    ws = val_windows(src_va, a.val_windows, seed=12345, n_max=32)
    val_sets = {name: [collate_windows(ws[i:i + a.val_batch]) for i in range(0, len(ws), a.val_batch)]}
    say(f"[ft] validation: {len(ws)} windows ({sum(int(b['n_q']) for b in val_sets[name]):,} scored points, "
        f"{time.time() - t0:.0f} s)")
    del ws

    # ── model / optimizer ───────────────────────────────────────────────────
    model = Model.from_config(c0["model"]).to(dev)
    model.load_state_dict((ck or ck0)["model"])
    if ari:
        model.phase = ck0["phase"]
        if model.phase != "B":
            raise SystemExit(f"--init {a.init}: phase {model.phase}, the recipe fine-tunes a phase-B model")
        model.freeze_local_decoder()
        groups = model.param_groups()
        lr = dict(tok=a.lr_tok if a.lr_tok is not None else pa["lr_tok_min"], tok_dec=0.0,
                  dec=a.lr_dec if a.lr_dec is not None else pa["lr_dec"],
                  enc_ctx=a.lr_ctx if a.lr_ctx is not None else pa["lr_ctx"])
        opt = torch.optim.AdamW([{"params": groups[g], "lr": 0.0, "name": g} for g in lr],
                                weight_decay=pa["weight_decay"], betas=(0.9, 0.999))
    else:
        if model.kw.get("quant", "vq") != "vq":
            raise SystemExit("SP: the recipe fine-tunes the quantized SP only")
        lr = dict(all=a.lr if a.lr is not None else pa["lr"])
        opt = torch.optim.AdamW([{"params": list(model.parameters()), "lr": 0.0, "name": "all"}],
                                weight_decay=pa["weight_decay"], betas=(0.9, 0.999))
    clip, aux_w, precision = float(pa["clip"]), float(pa["aux_weight"]), pa.get("precision", "bf16")
    trainable = [p for p in model.parameters() if p.requires_grad]
    start, best, wnorm = 0, dict(score=float("inf"), step=None, val=None), WindowNorm()
    if ck is not None:
        opt.load_state_dict(ck["opt"])
        start, best, wnorm = int(ck["step"]), dict(ck["best"]), WindowNorm(ck["win_stat"])
    transforms = dict(c0.get("transforms") or {})
    transforms[name] = codec.record()
    cfg = dict(c0, args=vars(a), datasets=[name], types={name: typ}, transforms=transforms,
               pretrain=dict(path=str(Path(a.init).resolve()), step=int(ck0["step"]), sha256=sha16(a.init),
                             run=Path(pa["out"]).name, args=pa),
               finetune=dict(model=a.model, dataset=name, role=role, split=split_note, train_split=tr_split,
                             val_split=va_split, train_exclude_members=[int(m) for m in tr_excl],
                             val_exclude_members=[int(m) for m in va_excl], lr_peak=lr, warmup=a.warmup, steps=a.steps,
                             schedule="linear warm-up, cosine to 0", clip=clip, aux_weight=aux_w,
                             weight_decay=pa["weight_decay"], precision=precision,
                             frozen="local decoder (phase B)" if ari else None,
                             val=dict(windows=a.val_windows, seed=12345, n_max=32, every=a.val_every,
                                      score="mean over fields of the rel-L1 in physical units"),
                             selection="ckpt_best.pt = lowest validation score at a step > 0"),
               code_snapshot=os.environ.get("JOINT_CODE_SNAPSHOT", str(REPO)), job_id=os.environ.get("SLURM_JOB_ID"),
               host=socket.gethostname(), joint_root=str(a.joint_root))
    (out / "config.json").write_text(json.dumps(cfg, indent=1, default=str))
    say(f"[ft] init {a.init} (step {ck0['step']}); peak lr {lr}; wd {pa['weight_decay']}, clip {clip}, aux {aux_w}, "
        f"{precision}; {sum(p.numel() for p in trainable):,} of {sum(p.numel() for p in model.parameters()):,} "
        f"parameters trained; {a.steps} steps, warm-up {a.warmup}; start {start}")

    stream = TypeStream(typ, [src_tr], cfg_s, seed=a.seed, resume_count=resume_count)
    loader = TypeLoader(stream, a.workers, dev)
    jl = open(out / "metrics.jsonl", "a")

    def jlog(rec):
        jl.write(json.dumps(rec, default=float) + "\n"); jl.flush()

    def save(path, step, full=False):
        d = dict(model=model.state_dict(), step=step, config=cfg, saved=time.strftime("%Y-%m-%dT%H:%M:%S"))
        if ari:
            d["phase"] = model.phase
        if full:
            d.update(opt=opt.state_dict(), best=best, win_stat=wnorm.state(), resume_count=resume_count)
        save_atomic(d, path)

    def run_val(step):
        tv = time.time()
        r = TJ.validate(model, val_sets, {name: typ}, {name: codec}, dev, precision)
        v = r["per_dataset"][name]
        t = r["per_type"][typ]
        score = float(v["relL1_mean"])
        say(f"[val {step:6d}] relL1% mean {score:.4f} pooled {v['relL1_pooled']:.4f} | "
            + " ".join(f"{f} {x:.3f}" for f, x in v["relL1_phys"].items())
            + f" | morph {t['morph_bits']:.2f} b ({t['morph_codes_used']}) amp {t['amp_bits']:.2f} b ({t['amp_codes_used']})"
            + f" ({time.time() - tv:.0f} s)")
        jlog(dict(kind="val", step=step, time=time.time(), score=score, relL1_mean=score,
                  relL1_pooled=v["relL1_pooled"], relL1_phys=v["relL1_phys"], per_type=t))
        if step > 0 and score < best["score"]:
            best.update(score=score, step=step, val=dict(relL1_mean=score, relL1_pooled=v["relL1_pooled"],
                                                         relL1_phys=v["relL1_phys"]))
            save(out / "ckpt_best.pt", step)
            (out / "best.json").write_text(json.dumps(best, indent=1))
            say(f"[val {step:6d}] best so far -> ckpt_best.pt")
        return score

    model.train()
    if start == 0:
        run_val(0)
    t_train, t_log, s_log, w_log = time.time(), time.time(), start, 0.0
    acc = dict(loss=[], aux=[], gn=[], nwin=[])
    step = start
    while step < a.steps:
        if a.max_minutes and (time.time() - t_train) / 60 > a.max_minutes:
            save(out / "ckpt_last.pt", step, full=True)
            say(f"[ft] --max-minutes {a.max_minutes} reached at step {step}: saved ckpt_last.pt; resubmit to continue")
            jl.close()
            os._exit(3)
        fac = lr_factor(step, a.warmup, a.steps)
        for g in opt.param_groups:
            g["lr"] = lr[g["name"]] * fac
        b = loader.sample()
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        nwin = int(b["n_win"])
        denom = wnorm.denom(typ, nwin)
        with mp_autocast(precision, dev):
            loss, d = (TJ.micro_batch_loss(model, b, "B", aux_w, denom=denom) if ari else
                       TJ.micro_batch_loss(model, b, aux_w, denom=denom))
        wnorm.update(typ, nwin)
        lval = float(loss.detach())
        if not math.isfinite(lval):
            raise SystemExit(f"[ft] non-finite loss at step {step}: {lval}")
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(trainable, clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        acc["loss"].append(float((d["l_w"] + aux_w * d["a_w"]).mean())); acc["aux"].append(float(d["a_w"].mean()))
        acc["gn"].append(float(gn)); acc["nwin"].append(nwin)
        if step % a.log_every == 0 or step == start + 1:
            el = time.time() - t_log
            wt = loader.wait - w_log
            mb, mu = entropy_bits(d["morph"], int(model.tok.morph_q.codebook_size))
            ab, au = entropy_bits(d["amp"], int(model.tok.amp_L))
            pk = torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == "cuda" else 0.0
            vq = model.tok.morph_q
            rec = dict(kind="train", step=step, time=time.time(), loss=float(np.mean(acc["loss"])),
                       aux=float(np.mean(acc["aux"])), gn=float(np.mean(acc["gn"])), gn_max=float(np.max(acc["gn"])),
                       windows_mean=float(np.mean(acc["nwin"])), lr_factor=fac, it_s=(step - s_log) / max(el, 1e-9),
                       data_wait=wt / max(el, 1e-9), peak_gb=pk, morph_bits=mb, morph_codes=mu, amp_bits=ab,
                       amp_codes=au, commit=d.get("commit"),
                       vq_active=vq.active_codes() if hasattr(vq, "active_codes") else None,
                       vq_restarts=int(vq.n_restarts) if hasattr(vq, "n_restarts") else None)
            say(f"[step {step:6d}] loss {rec['loss']:.5f} aux {rec['aux']:.4f} | gn {rec['gn']:.3f} (max {rec['gn_max']:.2f}) "
                f"| lr x{fac:.3f} | {rec['it_s']:.2f} it/s | wait {100 * rec['data_wait']:.0f}% | {rec['windows_mean']:.2f} "
                f"win/mb | codes morph {mb:.2f} b ({mu}) amp {ab:.2f} b ({au}) | vq active {rec['vq_active']} restarts "
                f"{rec['vq_restarts']} | peak {pk:.1f} GB")
            jlog(rec)
            t_log, s_log, w_log = time.time(), step, loader.wait
            acc = dict(loss=[], aux=[], gn=[], nwin=[])
        del b, loss, d
        if step % a.val_every == 0 or step == a.steps:
            run_val(step)
        if step % a.ckpt_every == 0 and step < a.steps:
            save(out / "ckpt_last.pt", step, full=True)
    save(out / "ckpt_final.pt", step)
    summ = dict(kind="summary", step=step, best=best, wall_s=time.time() - t_train, data_wait_s=loader.wait,
                resume_count=resume_count)
    jlog(summ)
    (out / "DONE").write_text(json.dumps(summ, indent=1, default=float))
    (out / "ckpt_last.pt").unlink(missing_ok=True)          # resume state (with the optimizer) no longer needed
    say(f"[ft] done: step {step}; best step {best['step']} (val mean rel-L1 {best['score']:.4f}%) -> {out}")
    jl.close()
    sys.stdout.flush()
    os._exit(0)                  # persistent DataLoader workers: skip the slow interpreter shutdown


if __name__ == "__main__":
    main()
