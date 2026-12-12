#!/usr/bin/env python
"""Transform comparison evaluation (heavy-tail arms): per-field physical rel-L1 of one joint checkpoint on the VAL split
(every item, encoded and decoded WHOLE and exactly, as eval_joint.py: 2^3 / 4^2 blocks for grids, n32 phase 0 for points),
with checkpoint-independent reference floors at the same leaves, and per-frame (time) breakdowns.

  python scripts/joint/eval_tail_compare.py --ckpt <ckpt> --tag A --datasets ewa3d_seismic,seq2d_squarecloud,shift_crash \
      --joint-root $JOINT_LOCAL --out <dir> [--split val] [--max-items N]
  python scripts/joint/eval_tail_compare.py --combine <dir> --tags A,B,C[,tail_v1] --reference A   # tables + the rule

Metrics (all pooled: 100 * sum|pred - true| / sum|true| over every item and point of the split):
  model        the checkpoint (after the exact inverse transform, physical units)
  zero         predicting 0 everywhere (= 100% by construction; reported as the floor any model must beat)
  patch_mean   each point predicted by the EXACT mean of the true physical values of its leaf (the leaf that owns it)
Per time (frame): the same three per field, and pooled over the dynamic fields. (item, field) pairs whose true values
are all zero are excluded from every sum and counted ("all-zero frames excluded").
Static fields (grid static_fields) are evaluated once per member and reported as their own fields.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from ariadne.joint.format import JointDataset, default_root, write_json_atomic  # noqa: E402
from ariadne.joint.model import build_from_checkpoint  # noqa: E402
from ariadne.joint.pou_cache import PouCache  # noqa: E402
from ariadne.joint.transforms import FieldCodec  # noqa: E402
from ariadne.joint.windows import OVERLAP  # noqa: E402
from eval_joint import Acc, Evaluator  # noqa: E402

HARD = [("ewa3d_seismic", "velocity_E"), ("ewa3d_seismic", "velocity_N"), ("ewa3d_seismic", "velocity_Z"),
        ("shift_crash", "effective_plastic_strain"), ("shift_crash", "stress_vm")]


class Sums:
    def __init__(self):
        self.d = {}

    def add(self, key, model, true, pm):
        a = self.d.setdefault(key, [0.0, 0.0, 0.0, 0])
        a[0] += float(np.abs(model - true).sum())
        a[1] += float(np.abs(true).sum())
        a[2] += float(np.abs(pm - true).sum())
        a[3] += int(true.size)

    def table(self):
        return {k: dict(model=100 * v[0] / v[1], zero=100.0, patch_mean=100 * v[2] / v[1], sum_abs_true=v[1], n=v[3])
                for k, v in self.d.items() if v[1] > 0}


def patch_mean(true, leaf):
    L = int(leaf.max()) + 1
    s = np.bincount(leaf, weights=true, minlength=L)
    c = np.bincount(leaf, minlength=L)
    return (s / np.maximum(c, 1))[leaf]


def evaluate(args):
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = build_from_checkpoint(ck, dev)
    precision = cfg.get("precision", {}).get("precision", "bf16")
    ev = Evaluator(model, dev, precision, n_max=32)
    root = args.joint_root or str(default_root())
    out = dict(tag=args.tag, ckpt=str(Path(args.ckpt).resolve()), step=int(ck["step"]), phase=model.phase,
               split=args.split, precision=precision, transform_spec=cfg.get("transform_spec"),
               train_exclude=cfg.get("train_exclude"), datasets={})
    for name in args.datasets.split(","):
        ds = JointDataset(name, root=root)
        codec = FieldCodec.from_record(cfg["transforms"][name])
        pou = PouCache(ds, overlap=OVERLAP, strict=True) if ds.kind == "points" else None
        n = ds.n_items(args.split)
        items = (list(range(n)) if not args.max_items or args.max_items >= n
                 else np.unique(np.linspace(0, n - 1, args.max_items).round().astype(int)).tolist())
        acc = Acc(ds.fields, ds.static_fields or [])
        per_field, per_time, per_time_pooled = Sums(), Sums(), Sums()
        n_zero_pairs, zero_pairs = 0, []
        static_done = set()
        t0 = time.time()
        for k, i in enumerate(items):
            keep = []
            if ds.kind == "grid":
                ev.eval_grid_item(ds, codec, args.split, int(i), acc, static_done, cfg["types"][name], keep=keep)
            else:
                ev.eval_point_item(ds, codec, pou, args.split, int(i), acc, keep=keep)
            for r in keep:
                xt, xp = r["true"], r["pred"]
                if not np.any(xt != 0):
                    n_zero_pairs += 1
                    zero_pairs.append([int(i), r["field"], int(r["time"])])
                    continue
                pm = patch_mean(xt, np.asarray(r["leaf"], np.int64))
                per_field.add(r["field"], xp, xt, pm)
                if not r["static"]:
                    per_time.add(f"{r['field']}|{r['time']}", xp, xt, pm)
                    per_time_pooled.add(str(r["time"]), xp, xt, pm)
            if (k + 1) % 25 == 0:
                print(f"   {args.tag} {name}: {k + 1}/{len(items)} items ({time.time() - t0:.0f} s)", flush=True)
        pf = per_field.table()
        pt = {}
        for key, v in per_time.table().items():
            f, t = key.rsplit("|", 1)
            pt.setdefault(t, {})[f] = v
        rec = dict(n_items=len(items), n_total=n, fields=list(ds.fields), static_fields=list(ds.static_fields or []),
                   per_field=pf, per_time=dict(sorted(pt.items(), key=lambda kv: int(kv[0]))),
                   per_time_pooled=dict(sorted(per_time_pooled.table().items(), key=lambda kv: int(kv[0]))),
                   all_zero_pairs_excluded=n_zero_pairs, all_zero_pairs=zero_pairs[:50],
                   transforms={f: codec.describe(f) for f in list(ds.fields) + list(ds.static_fields or [])},
                   leaf="n32 phase 0" if ds.kind == "points" else f"{2 if ds.dim == 3 else 4}^{ds.dim} blocks",
                   seconds=time.time() - t0)
        out["datasets"][name] = rec
        print(f"[tcmp] {args.tag} {name}: {len(items)} items, {time.time() - t0:.0f} s, all-zero pairs {n_zero_pairs} | "
              + " ".join(f"{f} {v['model']:.2f} (pm {v['patch_mean']:.2f})" for f, v in pf.items()), flush=True)
        write_json_atomic(Path(args.out) / f"{args.tag}.json", out)
    write_json_atomic(Path(args.out) / f"{args.tag}.json", out)


# ──────────────────────────────────────────────────────────────────────────────
# combine + selection rule (pre-stated in agent_notes/tail-compare-run.md before any result existed)
# ──────────────────────────────────────────────────────────────────────────────
def combine(args):
    d = Path(args.combine)
    tags = args.tags.split(",")
    R = {t: json.loads((d / f"{t}.json").read_text()) for t in tags}
    ref = args.reference
    arms = [t for t in tags if t in args.arms.split(",")]
    lines = []
    say = lambda s="": lines.append(s)                                  # noqa: E731
    fields = []
    for name, rec in R[ref]["datasets"].items():
        for f in list(rec["fields"]) + list(rec["static_fields"]):
            if f in rec["per_field"]:
                fields.append((name, f))
    say("## Per-field physical rel-L1 % (pooled, val split, whole items)")
    say("| dataset / field | " + " | ".join(f"{t} ({R[t]['step']})" for t in tags) + " | zero | exact patch mean | transforms |")
    say("|---|" + "---|" * (len(tags) + 3))
    for name, f in fields:
        vals = [R[t]["datasets"][name]["per_field"][f]["model"] for t in tags]
        pm = R[ref]["datasets"][name]["per_field"][f]["patch_mean"]
        best = min(vals[i] for i, t in enumerate(tags) if t in arms)
        cells = [(f"**{v:.2f}**" if (tags[i] in arms and v == best) else f"{v:.2f}") for i, v in enumerate(vals)]
        tr = " / ".join(f"{t}:{R[t]['datasets'][name]['transforms'][f]}" for t in arms)
        hard = " (H)" if (name, f) in HARD else ""
        say(f"| {name} {f}{hard} | " + " | ".join(cells) + f" | 100 | {pm:.2f} | {tr} |")
    # EWA per frame
    for name in R[ref]["datasets"]:
        pt = R[ref]["datasets"][name]["per_time"]
        if len(pt) <= 1:
            continue
        say()
        say(f"## {name}: per frame (time) rel-L1 % -- pooled over the dynamic fields, then per field")
        say("| t | " + " | ".join(tags) + " | exact patch mean | sum|true| share |")
        say("|---|" + "---|" * (len(tags) + 2))
        tot = sum(v["sum_abs_true"] for v in R[ref]["datasets"][name]["per_time_pooled"].values())
        for t, v in R[ref]["datasets"][name]["per_time_pooled"].items():
            vals = [R[a]["datasets"][name]["per_time_pooled"][t]["model"] for a in tags]
            say(f"| {t} | " + " | ".join(f"{x:.2f}" for x in vals) + f" | {v['patch_mean']:.2f} | "
                f"{100 * v['sum_abs_true'] / tot:.1f}% |")
        fl = R[ref]["datasets"][name]["fields"]
        say()
        say("| t | " + " | ".join(f"{f} {a}" for f in fl for a in tags) + " | " + " | ".join(f"{f} pm" for f in fl) + " |")
        say("|---|" + "---|" * (len(fl) * (len(tags) + 1)))
        for t in pt:
            row = [R[a]["datasets"][name]["per_time"][t][f]["model"] for f in fl for a in tags]
            pmr = [pt[t][f]["patch_mean"] for f in fl]
            say(f"| {t} | " + " | ".join(f"{x:.1f}" for x in row) + " | " + " | ".join(f"{x:.1f}" for x in pmr) + " |")
        say(f"all-zero (item, field) pairs excluded: " + ", ".join(
            f"{a} {R[a]['datasets'][name]['all_zero_pairs_excluded']}" for a in tags))
    # rule
    say()
    say(f"## Selection rule (reference arm {ref}; arms {arms})")
    val = lambda t, n, f: R[t]["datasets"][n]["per_field"][f]["model"]          # noqa: E731
    hard = [(n, f) for n, f in HARD if (n, f) in fields]
    has_eps = ("shift_crash", "effective_plastic_strain") in fields
    elig = {}
    for t in arms:
        worse = [(n, f, 100 * (val(t, n, f) / val(ref, n, f) - 1)) for n, f in fields
                 if val(t, n, f) > 1.10 * val(ref, n, f)]
        eps = val(t, "shift_crash", "effective_plastic_strain") if has_eps else float("nan")
        ok = (not worse) and (eps < 100.0 or not has_eps)
        elig[t] = ok
        say(f"- {t}: eligible {ok}; fields > 10% worse than {ref}: "
            + (", ".join(f"{n}/{f} +{p:.1f}%" for n, f, p in worse) if worse else "none")
            + f"; plastic strain {eps:.2f}% ({'beats' if eps < 100 else 'does NOT beat'} zero)")
    winners = {}
    for n, f in hard:
        cand = sorted((val(t, n, f), t) for t in arms if elig[t])
        winners[(n, f)] = cand[0][1] if cand else None
        say(f"- lowest on {n}/{f}: " + ", ".join(f"{t} {v:.2f}" for v, t in sorted((val(t, n, f), t) for t in arms))
            + f" -> eligible winner {winners[(n, f)]}")
    el = [t for t in arms if elig[t]]
    if not el:
        say("- NO eligible arm")
        win = None
    elif len({w for w in winners.values()}) == 1:
        win = next(iter(winners.values()))
        say(f"- one arm wins every hard field: {win}")
    else:
        gm = {t: math.exp(np.mean([math.log(val(t, n, f) / val(ref, n, f)) for n, f in hard])) for t in el}
        say("- per-field winners split; geometric mean over H of (rel-L1 / " + ref + "): "
            + ", ".join(f"{t} {g:.4f}" for t, g in sorted(gm.items(), key=lambda kv: kv[1])))
        order = sorted(gm.items(), key=lambda kv: kv[1])
        win = order[0][0]
        if len(order) > 1 and order[1][1] <= order[0][1] * 1.02:
            pref = [t for t in ("A", "B", "C") if t in dict(order) and gm[t] <= order[0][1] * 1.02]
            say(f"- within 2% of the best: {pref} -> tie rule prefers {pref[0]}")
            win = pref[0]
    say(f"- WINNER: {win}" + (f" (spec {R[win]['transform_spec']['canonical']})" if win else ""))
    txt = "\n".join(lines)
    (d / "summary.md").write_text(txt + "\n")
    print(txt)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt")
    ap.add_argument("--tag")
    ap.add_argument("--datasets", default="ewa3d_seismic,seq2d_squarecloud,shift_crash")
    ap.add_argument("--joint-root", default=os.environ.get("JOINT_LOCAL"))
    ap.add_argument("--out")
    ap.add_argument("--split", default="val")
    ap.add_argument("--max-items", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--combine", default=None, help="directory of <tag>.json files -> summary.md + the rule")
    ap.add_argument("--tags", default="A,B,C")
    ap.add_argument("--arms", default="A,B,C", help="tags the rule chooses among")
    ap.add_argument("--reference", default="A")
    a = ap.parse_args()
    if a.combine:
        combine(a)
    else:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        evaluate(a)


if __name__ == "__main__":
    main()
