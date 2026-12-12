#!/usr/bin/env python
"""Pilot decision for the learned-token-set baseline (BASELINE_DESIGN.md section 5.3, S1), fixed before the pilot ran.

Rule: per arm, the geometric mean over the 19 training datasets of the validation mean rel-L1 (physical units, Ariadne's
fixed validation windows), averaged over the validations with step in [--from, --to] (single validations swing 10-20 %).
Gates (section 5.4): validation error falls at every validation from 6k to the last; morph entropy >= 8 bits on every
type; > 2,000 morph codes used. The healthy arm with the lowest score wins.

  python scripts/joint/tokenset_pilot_compare.py --runs DIR_a DIR_b DIR_c [--from 14000 --to 20000] [--out pilot.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load_vals(run):
    vals = []
    for line in open(Path(run) / "metrics.jsonl"):
        r = json.loads(line)
        if r.get("kind") == "val":
            vals.append(r)
    return vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--from", dest="lo", type=int, default=14000)
    ap.add_argument("--to", dest="hi", type=int, default=20000)
    ap.add_argument("--gate-from", type=int, default=6000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = {}
    for run in a.runs:
        vals = load_vals(run)
        steps = [v["step"] for v in vals]
        gm = {v["step"]: v["geomean_relL1"] for v in vals}
        win = [gm[s] for s in steps if a.lo <= s <= a.hi]
        mono = [gm[s] for s in steps if s >= a.gate_from]
        falls = all(y < x for x, y in zip(mono, mono[1:])) if len(mono) > 1 else False
        last = vals[-1] if vals else None
        cb = {t: (v["morph_bits"], v["morph_codes_used"]) for t, v in (last["per_type"] if last else {}).items()}
        healthy = bool(win) and falls and all(b >= 8.0 and n > 2000 for b, n in cb.values())
        res[Path(run).name] = dict(score=float(np.mean(win)) if win else None, n_vals=len(win),
                                   geomean_by_step=gm, falls_every_val=falls, codebook_last=cb,
                                   healthy=healthy, last_step=steps[-1] if steps else None)
        print(f"{Path(run).name:36s} score {res[Path(run).name]['score']} ({len(win)} vals in [{a.lo}, {a.hi}]) | "
              f"falls every val from {a.gate_from}: {falls} | codebook (last) {cb} | healthy {healthy}")
    ok = {k: v["score"] for k, v in res.items() if v["healthy"] and v["score"] is not None}
    choice = min(ok, key=ok.get) if ok else None
    print(f"choice: {choice}" + ("" if choice else "  (no healthy arm: report back before the full run)"))
    if a.out:
        Path(a.out).write_text(json.dumps(dict(rule=__doc__, arms=res, choice=choice), indent=1))


if __name__ == "__main__":
    main()
