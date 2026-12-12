#!/usr/bin/env python
"""Compare GAOT-AE pilot configurations on VALIDATION (metrics.jsonl of each run): best and last val mean rel-L1 per
(config, dataset), the geometric mean over datasets of each config's best val relative to the first config, speed.

  python scripts/joint/gaot_ae_pilot_compare.py --tags pilot_lin_r104,pilot_nl_r104,pilot_nl_r15,pilot_nl_r104_w128 \
      --datasets gaot_naca2412,superwing
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

AE = Path("/path/to/home/ariadne/AE/GAOT_AE")


def read(tag, ds):
    p = AE / tag / ds / "metrics.jsonl"
    if not p.exists():
        return None
    val, its, last_step = [], [], 0
    for line in p.read_text().splitlines():
        r = json.loads(line)
        if "val_mean_relL1" in r:
            val.append((r["step"], r["val_mean_relL1"]))
        elif "it_s" in r:
            its.append(r["it_s"]); last_step = r["step"]
    if not val:
        return dict(step=last_step, best=None, last=None, it_s=sum(its[-20:]) / max(1, len(its[-20:])))
    b = min(val, key=lambda t: t[1])
    return dict(step=last_step, best=b[1], best_step=b[0], last=val[-1][1], last_val_step=val[-1][0],
                it_s=sum(its[-20:]) / max(1, len(its[-20:])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", required=True)
    ap.add_argument("--datasets", required=True)
    a = ap.parse_args()
    tags, dss = a.tags.split(","), a.datasets.split(",")
    res = {t: {d: read(t, d) for d in dss} for t in tags}
    print(f"{'config':24s} " + " ".join(f"{d:>34s}" for d in dss) + "   geo-mean vs first")
    ref = res[tags[0]]
    for t in tags:
        cells, rat = [], []
        for d in dss:
            r = res[t][d]
            if r is None or r["best"] is None:
                cells.append(f"{'(no val yet, step ' + str(r['step']) + ')' if r else '(not started)':>34s}")
                continue
            cells.append(f"best {r['best']:6.3f}@{r['best_step']:>5d} last {r['last']:6.3f} {r['it_s']:4.1f}it/s")
            rr = ref[d]
            if rr and rr["best"]:
                rat.append(r["best"] / rr["best"])
        g = math.exp(sum(map(math.log, rat)) / len(rat)) if len(rat) == len(dss) else None
        print(f"{t:24s} " + " ".join(cells) + (f"   {g:.3f}" if g else ""))


if __name__ == "__main__":
    main()
