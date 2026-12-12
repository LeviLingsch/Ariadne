#!/usr/bin/env python
"""Train (and evaluate) the GAOT-AE baseline on ONE point dataset: GAOT's MAGNO encoder + decoder without the ViT
processor as a tokenizer at Ariadne's information bottleneck (ariadne/joint/gaot_ae.py; budget from
scripts/joint/gaot_ae_budget.py).

  JOINT_LOCAL=$(ARIADNE=$SNAP bash $SNAP/scripts/joint/stage_to_local.sh --datasets superwing --splits train,val,test \
                --no-pou --budget-gb 60) || exit 1
  python scripts/joint/train_gaot_ae.py --dataset superwing --arm vq --out $AE/GAOT_AE/A/superwing \
      --budget renders/gaot_ae/budget.json --codecs renders/gaot_ae/codecs.json --steps 60000 --eval-out renders/gaot_ae/A
  python scripts/joint/train_gaot_ae.py --dataset superwing --arm vq --out ... --eval-only      # test eval of best.pt

Data and metric = Ariadne's: the dataset's train / val / test shards (registry train_exclude members never drawn),
values in Ariadne's model space y (manifest normalisation + the final run's transform, renders/gaot_ae/codecs.json),
the loss is L1 in y over the valid (point, field) entries (Ariadne's objective) + the VQ commitment loss; the metric is
rel-L1 % = 100 sum|x_hat - x| / sum|x| per field in physical units after the exact inverse, pooled over the test items
and points (eval_joint.py), mean over fields; invalid (item, field) pairs are skipped. Every item is encoded and decoded
WHOLE (all points) in training and evaluation. One step = items drawn at random until --batch-points points
(>= 1 item). AdamW (GAOT's weight decay 1e-5), linear warm-up then cosine to --min-lr, clip 1.0, fp32 (TF32 off unless
--tf32). Validation every --val-every steps on --val-items evenly spaced val items -> best.pt (lowest mean rel-L1);
the test evaluation uses best.pt (as the CNN baselines). --max-wall-hours: saves ckpt_last.pt and exits 3; rerun with
the same arguments to resume (--resume auto is the default).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from ariadne.joint.format import JointDataset, default_root, write_json_atomic
from ariadne.joint.gaot_ae import BITS_PER_TOKEN, Z_DIM, GaotAE, GaotNatural, n_params, natural_grid
from ariadne.joint.metrics import DEFINITIONS as METRIC_DEFINITIONS, SetMetrics
from ariadne.joint.mixture import registry_train_exclude
from ariadne.joint.registry import load_registry
from ariadne.joint.transforms import FieldCodec

LIVE_REPO = Path(os.environ.get("ARIADNE_LIVE", "."))
SCHEMA = "gaot-ae-eval-v1"


def say(*a):
    print(*a, flush=True)


# ──────────────────────────────────────────────────────────────────────────────
# data
# ──────────────────────────────────────────────────────────────────────────────
class Items(torch.utils.data.Dataset):
    """Items of one split: normalised coords (N, d) f32, y (N, F) f32 (non-finite / invalid -> 0), mask (N, F) bool,
    and with phys=True the physical float64 values (N, F) (val / test metric)."""

    def __init__(self, ds, split, codec, center, scale, phys=False):
        self.ds, self.split, self.codec, self.phys = ds, split, codec, phys
        self.center, self.scale = np.asarray(center, np.float64), np.asarray(scale, np.float64)   # scale: scalar | per axis

    def __len__(self):
        return self.ds.n_items(self.split)

    def __getitem__(self, i):
        it = self.ds.item(self.split, int(i))
        x = np.asarray(it["values"], np.float64)                       # (N, F) physical
        y = self.codec.forward_fields(self.ds.fields, x, axis=1)
        fin = np.isfinite(y)
        valid = np.asarray(it["valid"], bool)
        mask = fin & valid[None, :]
        y = np.where(mask, y, 0.0).astype(np.float32)
        p = (np.asarray(self.ds.geometry(self.split, int(i)).points, np.float64) - self.center) / self.scale
        out = dict(i=int(i), x=torch.from_numpy(p.astype(np.float32)), y=torch.from_numpy(y),
                   mask=torch.from_numpy(mask), valid=torch.from_numpy(valid), member=it["member"], time=it["time"])
        if self.phys:
            out["phys"] = torch.from_numpy(x)
        return out


def item_points(ds, split):
    n = []
    for s in ds.manifest["splits"][split]["shards"]:
        vp = np.asarray(ds._file(s["path"])["val_ptr"], np.int64)
        n.append(np.diff(vp))
    return np.concatenate(n)


class PointBudgetBatches(torch.utils.data.Sampler):
    """Infinite random batches of item indices with sum of points <= budget (>= 1 item, <= max_items if > 0)."""

    def __init__(self, items, npts, budget, seed, max_items=0):
        self.items, self.npts, self.budget, self.seed = np.asarray(items), np.asarray(npts), int(budget), int(seed)
        self.max_items = int(max_items)

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        while True:
            perm = rng.permutation(self.items)
            b, s = [], 0
            for i in perm:
                n = int(self.npts[i])
                if b and (s + n > self.budget or (self.max_items and len(b) >= self.max_items)):
                    yield b
                    b, s = [], 0
                b.append(int(i)); s += n
            if b:
                yield b


def eval_batches(items, npts, budget, max_items=0):
    out, b, s = [], [], 0
    for i in items:
        n = int(npts[i])
        if b and (s + n > budget or (max_items and len(b) >= max_items)):
            out.append(b); b, s = [], 0
        b.append(int(i)); s += n
    if b:
        out.append(b)
    return out


def collate(lst):
    return lst


def to_graph(batch, model, dev):
    xs = [b["x"].to(dev, non_blocking=True) for b in batch]
    g = model.graph(xs)
    y = torch.cat([b["y"] for b in batch]).to(dev, non_blocking=True)
    m = torch.cat([b["mask"] for b in batch]).to(dev, non_blocking=True)
    return g, y, m


# ──────────────────────────────────────────────────────────────────────────────
# evaluation
# ──────────────────────────────────────────────────────────────────────────────
def entropy_bits(c):
    c = np.asarray(c, np.float64)
    p = c[c > 0] / max(c.sum(), 1.0)
    return float(-(p * np.log2(p)).sum()) if p.size else 0.0


@torch.no_grad()
def evaluate(model, ds, codec, items_ds, items, npts, dev, budget, workers, codes=False, max_items=0):
    """-> summary dict: per-field rel-L1 / rel-L2 pooled over the items, tokens per item, codebook usage."""
    model.eval()
    met = SetMetrics()
    toks, occ, pts, n_invalid = [], [], [], 0
    mc = np.zeros(8192, np.int64)
    ac = np.zeros(1024, np.int64)
    batches = eval_batches(items, npts, budget, max_items)
    dl = torch.utils.data.DataLoader(items_ds, batch_sampler=batches, collate_fn=collate, num_workers=workers,
                                     persistent_workers=False, prefetch_factor=2 if workers else None)
    for batch in dl:
        g, y, m = to_graph(batch, model, dev)
        out, aux = model(g, y)
        out = out.double().cpu().numpy()
        pp = g["pt_ptr"].cpu().numpy()
        for k, b in enumerate(batch):
            yp = out[pp[k]:pp[k + 1]]
            xt = b["phys"].numpy()
            for fi, f in enumerate(ds.fields):
                if not bool(b["valid"][fi]):
                    n_invalid += 1
                    continue
                xp = codec.inverse(f, yp[:, fi])
                ok = np.isfinite(xt[:, fi])
                met.add(f, xp[ok], xt[ok, fi])
            pts.append(int(pp[k + 1] - pp[k]))
        toks += g["n_tok"].cpu().tolist()
        occ += g.get("n_occ", g["n_tok"]).cpu().tolist()
        if codes and aux["morph_idx"] is not None:
            mc += np.bincount(aux["morph_idx"].cpu().numpy(), minlength=8192)[:8192]
            ac += np.bincount(aux["amp_idx"].cpu().numpy().astype(np.int64), minlength=1024)[:1024]
    model.train()
    s = met.summary(ds.fields)
    tk, pt = np.asarray(toks, np.float64), np.asarray(pts, np.float64)
    s.update(tokens_per_sample=dict(mean=float(tk.mean()), min=float(tk.min()), max=float(tk.max())),
             occupied_tokens_per_sample=float(np.mean(occ)),
             points_per_item=dict(mean=float(pt.mean()), min=float(pt.min()), max=float(pt.max())),
             n_items=len(items), n_invalid_pairs=n_invalid)
    if codes and mc.sum():
        s["codebook_usage"] = dict(morph_bits=entropy_bits(mc), amp_bits=entropy_bits(ac),
                                   effective_bits=entropy_bits(mc) + entropy_bits(ac), capacity_bits=BITS_PER_TOKEN,
                                   morph_codes_used=int((mc > 0).sum()), amp_codes_used=int((ac > 0).sum()))
    return s


# ──────────────────────────────────────────────────────────────────────────────
# main
# ──────────────────────────────────────────────────────────────────────────────
def lr_at(step, args):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    t = min(1.0, (step - args.warmup) / max(1, args.steps - args.warmup))
    return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * t))


def save(path, **kw):
    tmp = Path(str(path) + ".tmp")
    torch.save(kw, tmp)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--arm", choices=["vq", "cont", "natural"], default="vq",
                    help="vq (A) / cont (B): matched bits; natural (N): GAOT's own grid + processor, continuous")
    ap.add_argument("--processor-layers", type=int, default=0, help="arm C: decoder-side token processor depth (0 = off)")
    ap.add_argument("--processor-radius", type=float, default=3.0, help="arm C: attention radius in lattice spacings")
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget", default=str(LIVE_REPO / "renders/gaot_ae/budget.json"))
    ap.add_argument("--codecs", default=str(LIVE_REPO / "renders/gaot_ae/codecs.json"))
    ap.add_argument("--radius-ratio", type=float, default=1.04, help="r / h (the budget must hold this ratio)")
    ap.add_argument("--transform", default="linear", choices=["linear", "nonlinear"])
    ap.add_argument("--lifting", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--mlp-layers", type=int, default=3)
    ap.add_argument("--agno-chunk", type=int, default=1 << 20,
                    help="max edges per checkpointed AGNO chunk (memory only, identical results; 0 = off)")
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--wd", type=float, default=1e-5)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--batch-points", type=int, default=262144)
    ap.add_argument("--max-items-per-step", type=int, default=0, help="cap on items per step (0 = none)")
    ap.add_argument("--eval-points", type=int, default=None, help="points per evaluation batch (default batch-points)")
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--val-items", type=int, default=32)
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--max-wall-hours", type=float, default=None)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tf32", action="store_true")
    ap.add_argument("--joint-root", default=os.environ.get("JOINT_LOCAL"))
    ap.add_argument("--eval-out", default=None, help="write <eval-out>/<dataset>.json after training (test, best.pt)")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--max-test-items", type=int, default=None, help="smoke only: evenly spaced test subset")
    ap.add_argument("--exclude-items", default="", help="opt-in: comma list of test item indices left out")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = bool(args.tf32)
    torch.backends.cudnn.allow_tf32 = bool(args.tf32)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    root = args.joint_root or str(default_root())
    reg = load_registry()
    name = args.dataset
    ds = JointDataset(name, root=root)
    if ds.kind != "points":
        raise SystemExit(f"{name}: GAOT-AE handles point datasets only")
    budget = json.loads(Path(args.budget).read_text())[name]
    gb = budget["gaot"][f"{args.radius_ratio:g}"]
    h = float(gb["h"])
    codecs = json.loads(Path(args.codecs).read_text())
    codec = FieldCodec.from_record(codecs[name])
    center, scale = budget["norm"]["center"], budget["norm"]["scale"]
    if args.arm == "natural":          # GAOT's per-axis [-1, 1] scaling (training bbox, 1% margin)
        lo, hi = np.asarray(budget["norm"]["train_bbox_lo"]), np.asarray(budget["norm"]["train_bbox_hi"])
        center, scale = ((lo + hi) / 2).tolist(), ((hi - lo) / 2 * 1.02).tolist()
    magno = dict(hidden_size=args.hidden, mlp_layers=args.mlp_layers, lifting_channels=args.lifting,
                 transform_type=args.transform)
    proc = (dict(n_layers=args.processor_layers, heads=4, radius=args.processor_radius) if args.processor_layers
            else None)
    if args.arm == "natural":
        ext = np.asarray(budget["norm"]["train_bbox_hi"]) - np.asarray(budget["norm"]["train_bbox_lo"])
        model = GaotNatural(len(ds.fields), ds.dim, natural_grid(ds.dim, ext), agno_chunk=args.agno_chunk).to(dev)
    else:
        model = GaotAE(len(ds.fields), ds.dim, h, args.radius_ratio, args.arm, magno=magno, processor=proc,
                       agno_chunk=args.agno_chunk).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    excl = set(registry_train_exclude(reg, [name]).get(name, []))
    cfg = dict(args=vars(args), model=model.config(), dataset=name, fields=list(ds.fields), norm=dict(center=center,
               scale=scale), budget=budget, codec=codecs[name], train_exclude_members=sorted(excl),
               n_params=n_params(model), bits_per_token=BITS_PER_TOKEN if args.arm == "vq" else None,
               token_dim=Z_DIM, gaot_src=os.environ.get("GAOT_SRC", "/path/to/home/GAOT"))
    if args.arm == "natural":
        say(f"[gaot-ae] {name} arm natural: GAOT grid {model.grid} ({model.n_grid} tokens x {model.node_latent_size} "
            f"floats), r {model.r}, processor {model.cfg['transformer']}, {n_params(model):,} params; Ariadne "
            f"{budget['ariadne']['tokens_per_sample']:.0f} tokens/sample")
    else:
        say(f"[gaot-ae] {name} arm {args.arm}{' + processor' if proc else ''}: h {h:.5f} r {model.r:.5f} "
            f"(r/h {args.radius_ratio}), transform {args.transform}, lifting {args.lifting}, hidden {args.hidden}, "
            f"{n_params(model):,} params; Ariadne {budget['ariadne']['tokens_per_sample']:.0f} tokens/sample")

    ev_pts = args.eval_points or args.batch_points
    step, best, best_step = 0, float("inf"), -1
    last = out / "ckpt_last.pt"
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        step, best, best_step = int(ck["step"]), float(ck["best"]), int(ck["best_step"])
        say(f"[gaot-ae] resumed from {last} at step {step} (best val {best:.4f} at {best_step})")

    if not args.eval_only and step < args.steps:
        mem, _ = ds.meta("train")
        npts_tr = item_points(ds, "train")
        tr_items = [i for i in range(ds.n_items("train")) if int(mem[i]) not in excl]
        say(f"[gaot-ae] train items {len(tr_items)} of {ds.n_items('train')} ({ds.n_items('train') - len(tr_items)} "
            f"excluded), points/item {npts_tr.mean():.0f} -> ~{max(1.0, args.batch_points / npts_tr.mean()):.1f} items/step")
        tr_ds = Items(ds, "train", codec, center, scale)
        sampler = PointBudgetBatches(tr_items, npts_tr, args.batch_points, seed=args.seed * 1000003 + step,
                                     max_items=args.max_items_per_step)
        dl = torch.utils.data.DataLoader(tr_ds, batch_sampler=sampler, collate_fn=collate, num_workers=args.workers,
                                         persistent_workers=args.workers > 0, prefetch_factor=4 if args.workers else None)
        va_ds = Items(ds, "val", codec, center, scale, phys=True)
        npts_va = item_points(ds, "val")
        va_items = np.unique(np.linspace(0, ds.n_items("val") - 1, min(args.val_items, ds.n_items("val")))
                             .round().astype(int)).tolist()
        t0 = time.time()
        t_log, wait, n_log = time.time(), 0.0, 0
        acc = dict(loss=0.0, commit=0.0, tok=0.0, edges=0.0, items=0.0)
        mlog = open(out / "metrics.jsonl", "a")
        it = iter(dl)
        model.train()
        while step < args.steps:
            tw = time.time()
            batch = next(it)
            wait += time.time() - tw
            for gr in opt.param_groups:
                gr["lr"] = lr_at(step, args)
            g, y, m = to_graph(batch, model, dev)
            pred, _ = model(g, y)
            mf = m.float()
            loss = ((pred - y).abs() * mf).sum() / mf.sum().clamp_min(1.0)
            commit = model.pop_commit()
            tot = loss + (commit if commit is not None else 0.0)
            opt.zero_grad(set_to_none=True)
            tot.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            if not torch.isfinite(gn):
                say(f"[gaot-ae] non-finite gradient at step {step}: skipped")
                opt.zero_grad(set_to_none=True)
            else:
                opt.step()
            step += 1
            acc["loss"] += float(loss.detach()); acc["commit"] += float(commit.detach()) if commit is not None else 0.0
            acc["tok"] += float(g["n_tok"].float().mean()); acc["edges"] += g["n_edges"]; acc["items"] += len(batch)
            n_log += 1
            if step % args.log_every == 0:
                dt = time.time() - t_log
                rec = dict(step=step, loss=acc["loss"] / n_log, commit=acc["commit"] / n_log, lr=lr_at(step, args),
                           gn=float(gn), tokens_per_item=acc["tok"] / n_log, edges=acc["edges"] / n_log,
                           items_per_step=acc["items"] / n_log, it_s=n_log / dt, data_wait=wait / dt,
                           peak_gb=torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == "cuda" else 0.0)
                if model.quant is not None:
                    rec["active_codes"] = model.quant.morph_q.active_codes()
                    rec["restarts"] = int(model.quant.morph_q.n_restarts)
                say(f"[step {step}] loss {rec['loss']:.5f} commit {rec['commit']:.4f} gn {rec['gn']:.3f} lr {rec['lr']:.2e} "
                    f"| {rec['items_per_step']:.1f} items, {rec['tokens_per_item']:.0f} tok/item, {rec['edges']:.0f} edges "
                    f"| {rec['it_s']:.2f} it/s, wait {100 * rec['data_wait']:.1f}%, peak {rec['peak_gb']:.1f} GB"
                    + (f" | codes {rec['active_codes']} active, {rec['restarts']} restarts" if 'active_codes' in rec else ""))
                mlog.write(json.dumps(rec) + "\n"); mlog.flush()
                acc = dict(loss=0.0, commit=0.0, tok=0.0, edges=0.0, items=0.0)
                t_log, wait, n_log = time.time(), 0.0, 0
            if step % args.val_every == 0 or step == args.steps:
                s = evaluate(model, ds, codec, va_ds, va_items, npts_va, dev, ev_pts, min(args.workers, 4), codes=True,
                             max_items=args.max_items_per_step)
                v = s["mean_relL1"]
                improved = v < best
                if improved:
                    best, best_step = v, step
                    save(out / "best.pt", model=model.state_dict(), config=cfg, step=step, val=s)
                rec = dict(step=step, val_mean_relL1=v, val_per_field_relL1=s["per_field_relL1"], best=best,
                           best_step=best_step, val_tokens=s["tokens_per_sample"]["mean"],
                           codebook=s.get("codebook_usage"))
                mlog.write(json.dumps(rec) + "\n"); mlog.flush()
                say(f"[val {step}] mean rel-L1 {v:.3f}% " + " ".join(f"{f} {x:.3f}" for f, x in s["per_field_relL1"].items())
                    + f" | {s['tokens_per_sample']['mean']:.0f} tok/item" + (" | best" if improved else "")
                    + (f" | morph {s['codebook_usage']['morph_bits']:.2f} b ({s['codebook_usage']['morph_codes_used']}) "
                       f"amp {s['codebook_usage']['amp_bits']:.2f} b" if s.get("codebook_usage") else ""))
            stop = args.max_wall_hours and (time.time() - t0) / 3600 > args.max_wall_hours
            if step % args.ckpt_every == 0 or step == args.steps or stop:
                save(last, model=model.state_dict(), opt=opt.state_dict(), config=cfg, step=step, best=best,
                     best_step=best_step)
            if stop and step < args.steps:
                say(f"[gaot-ae] wall-time limit: saved ckpt_last.pt at step {step}; rerun to resume")
                sys.exit(3)
        say(f"[gaot-ae] training done: {step} steps, best val {best:.4f}% at step {best_step} "
            f"({(time.time() - t0) / 3600:.2f} h)")

    if args.eval_out or args.eval_only:
        bp = out / "best.pt"
        ck = torch.load(bp, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        te_ds = Items(ds, "test", codec, center, scale, phys=True)
        npts_te = item_points(ds, "test")
        n_te = ds.n_items("test")
        items = (np.unique(np.linspace(0, n_te - 1, args.max_test_items).round().astype(int)).tolist()
                 if args.max_test_items and args.max_test_items < n_te else list(range(n_te)))
        if args.exclude_items:                # opt-in (rubber stress filter, 3 Dec 2026): drop listed test items
            drop = {int(x) for x in args.exclude_items.split(",") if x.strip()}
            items = [i for i in items if i not in drop]
        t1 = time.time()
        s = evaluate(model, ds, codec, te_ds, items, npts_te, dev, ev_pts, args.workers, codes=True,
                     max_items=args.max_items_per_step)
        ar = budget["ariadne"]
        tok = s["tokens_per_sample"]["mean"]
        nat = args.arm == "natural"
        rec = dict(schema=SCHEMA, dataset=name, type=budget["type"], arm=args.arm + ("+proc" if proc else ""),
                   model=("GAOT natural setup: own latent grid, MAGNO encoder + ViT processor + MAGNO decoder, continuous "
                          "tokens" if nat else "GAOT MAGNO encoder + decoder, no processor"
                          + (" (+ decoder-side token processor)" if proc else "")),
                   checkpoint=dict(path=str(bp.resolve()), step=int(ck["step"]), val_mean_relL1=float(ck["val"]["mean_relL1"])),
                   config=dict(model=model.config(), n_params=n_params(model), steps=args.steps, lr=args.lr,
                               batch_points=args.batch_points, max_items_per_step=args.max_items_per_step,
                               radius_ratio=None if nat else args.radius_ratio, h=None if nat else h),
                   fields=list(ds.fields),
                   eval_set=dict(split="test", n_items=len(items), items=None if len(items) == n_te else items),
                   per_field_relL1=s["per_field_relL1"], mean_relL1=s["mean_relL1"], pooled_relL1=s["pooled_relL1"],
                   per_field_relL2=s["per_field_relL2"], mean_relL2=s["mean_relL2"], pooled_relL2=s["pooled_relL2"],
                   tokens_per_sample=s["tokens_per_sample"], occupied_tokens_per_sample=s["occupied_tokens_per_sample"],
                   points_per_item=s["points_per_item"],
                   token_dim=model.node_latent_size if nat else Z_DIM,
                   bits_per_token=BITS_PER_TOKEN if args.arm == "vq" else None,
                   bits_per_sample=tok * BITS_PER_TOKEN if args.arm == "vq" else None,
                   floats_per_sample=(tok * model.node_latent_size if nat else tok * Z_DIM if args.arm == "cont" else None),
                   ariadne_tokens_per_sample=ar["tokens_per_sample"], ariadne_bits_per_sample=ar["bits_per_sample"],
                   token_ratio_vs_ariadne=tok / ar["tokens_per_sample"], n_invalid_pairs=s["n_invalid_pairs"],
                   codebook_usage=s.get("codebook_usage"), metric_definitions=METRIC_DEFINITIONS,
                   created=_dt.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"))
        dest = Path(args.eval_out or out)
        dest.mkdir(parents=True, exist_ok=True)
        write_json_atomic(dest / f"{name}.json", rec)
        say(f"[test] {name} {args.arm}: mean rel-L1 {s['mean_relL1']:.3f}% (pooled {s['pooled_relL1']:.3f}) "
            + " ".join(f"{f} {x:.3f}" for f, x in s["per_field_relL1"].items())
            + f" | {tok:.0f} tokens/sample vs Ariadne {ar['tokens_per_sample']:.0f} ({tok / ar['tokens_per_sample']:.3f}x) "
            f"| {len(items)} items, {time.time() - t1:.0f} s -> {dest / (name + '.json')}")


if __name__ == "__main__":
    main()
