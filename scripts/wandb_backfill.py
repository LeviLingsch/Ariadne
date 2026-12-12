#!/usr/bin/env python
"""Replay a ariadne SLURM .out log into a W&B run.

Runs trained with `enable_wandb: false` still emit every metric to stdout via
utils/logger.log_metric, in the form

    [2026-08-17 16:16:25] [RANK 0] [epoch 1, step 79500] training_loss: -0.252845

which is a complete, step-stamped record. This script parses that back out and
replays it into W&B so a run that was never streamed live is still comparable
against runs that were.

Metrics are grouped by step and emitted in increasing step order (W&B rejects a
step that goes backwards), so one wandb.log call carries every metric recorded
at that step - exactly the shape a live run would have produced.
"""
from __future__ import annotations

import argparse
import ast
import re
from datetime import datetime
from pathlib import Path

TS = r"\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\]"
METRIC_RE = re.compile(
    TS + r" \[RANK \d+\] \[epoch (\d+), step (\d+)\] ([A-Za-z_0-9]+): (-?[\d.]+(?:e[+-]?\d+)?)$"
)
CONFIG_RE = re.compile(TS + r" \[RANK \d+\] (\{.*\})$")
TMAX_RE = re.compile(r"cosine_t_max = (\d+) \(auto: (.*)\)")
SPLIT_RE = re.compile(r"members split: train=(\d+), val=(\d+), test=(\d+)")


def parse(log_path: Path):
    steps: dict[int, dict[str, float]] = {}
    epoch_of: dict[int, int] = {}
    time_of: dict[int, datetime] = {}
    config: dict = {}
    extra: dict = {}
    t0: datetime | None = None

    for raw in log_path.read_text(errors="replace").splitlines():
        line = raw.rstrip()

        m = METRIC_RE.match(line)
        if m:
            ts, epoch, step, name, value = m.groups()
            step, when = int(step), datetime.strptime(ts, "%Y-%m-%d %H:%M:%S")
            t0 = when if t0 is None else min(t0, when)
            steps.setdefault(step, {})[name] = float(value)
            epoch_of[step] = int(epoch)
            # First timestamp seen at a step: metrics for one step span a second
            # or two, and the earliest is the honest one.
            time_of[step] = min(time_of.get(step, when), when)
            continue

        c = CONFIG_RE.match(line)
        if c and not config:
            try:
                config = ast.literal_eval(c.group(2))
            except (ValueError, SyntaxError):
                pass
            continue

        t = TMAX_RE.search(line)
        if t:
            extra["cosine_t_max"] = int(t.group(1))
            extra["cosine_t_max_derivation"] = t.group(2)
            continue

        s = SPLIT_RE.search(line)
        if s:
            extra["n_train_members"] = int(s.group(1))
            extra["n_val_members"] = int(s.group(2))
            extra["n_test_members"] = int(s.group(3))

    return steps, epoch_of, time_of, config, extra, t0


def flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, f"{key}."))
        else:
            out[key] = v
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--log", required=True, type=Path)
    ap.add_argument("--project", default="ariadne")
    ap.add_argument("--name", default=None, help="default: Exp-<experiment_name from config>")
    ap.add_argument("--entity", default=None)
    ap.add_argument("--notes", default=None)
    ap.add_argument("--tags", default="backfill", help="comma-separated")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    steps, epoch_of, time_of, config, extra, t0 = parse(args.log)
    if not steps:
        raise SystemExit(f"no metric lines matched in {args.log}")

    flat = flatten(config)
    exp_name = flat.get("training_hyperparameters.experiment_name", args.log.stem)
    name = args.name or f"Exp-{exp_name}"
    ordered = sorted(steps)
    metric_names = sorted({k for v in steps.values() for k in v})

    print(f"[backfill] {args.log}")
    print(f"[backfill]   run name   : {name}  (project={args.project}, entity={args.entity or 'default'})")
    print(f"[backfill]   steps      : {len(ordered)}  ({ordered[0]} .. {ordered[-1]})")
    print(f"[backfill]   metrics    : {len(metric_names)}  {metric_names}")
    print(f"[backfill]   epochs     : {sorted(set(epoch_of.values()))}")
    print(f"[backfill]   wall clock : {time_of[ordered[0]]} .. {time_of[ordered[-1]]}"
          f"  ({(time_of[ordered[-1]] - time_of[ordered[0]]).total_seconds() / 3600:.2f} h)")
    print(f"[backfill]   config keys: {len(flat)}  extra={extra}")
    if args.dry_run:
        print("[backfill] dry run - nothing written")
        return

    import wandb

    run = wandb.init(
        project=args.project,
        entity=args.entity,
        name=name,
        config={**flat, **extra, "backfilled_from": str(args.log)},
        notes=args.notes or f"Backfilled from {args.log.name} (run trained with enable_wandb: false).",
        tags=[t for t in args.tags.split(",") if t],
    )
    for step in ordered:
        payload = dict(steps[step])
        payload["epoch"] = epoch_of[step]
        payload["wall_time_s"] = (time_of[step] - t0).total_seconds()
        run.log(payload, step=step)
    run.finish()
    print(f"[backfill] wrote {len(ordered)} steps -> {run.url}")


if __name__ == "__main__":
    main()
