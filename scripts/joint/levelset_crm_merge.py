#!/usr/bin/env python
"""Collect the levelset_crm evaluation rows into one directory that levelset_ft_summary.py reads (18 Oct 2026).

levelset_codec.py writes <label>_<field>_<run>.json per call; the CRM decodes ran one leaf size per job (one output
directory each). This merges every --src directory's rows per (label, field, run) into --out, keeping each row once
per (label, n_max), and copies the reference files (sdn3 rows on SuperWing / DrivAerNet++ / NASA CRM with their exact
rows, the zero-shot rows) from --ref directories unchanged.

  python scripts/joint/levelset_crm_merge.py --out $SCRATCH/ariadne/levelset_crm/eval_merged \
      --src "$SCRATCH/ariadne/levelset_crm/eval/*" --ref $SCRATCH/ariadne/levelset_ft/eval \
      --ref $SCRATCH/ariadne/levelset_ft/eval_crm
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--src", action="append", default=[], help="directories (globs) of levelset_codec.py outputs")
    ap.add_argument("--ref", action="append", default=[], help="directories whose json files are merged as well")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    merged = {}
    dirs = [Path(d) for pat in a.ref + a.src for d in sorted(glob.glob(pat))]
    for d in dirs:
        for p in sorted(d.glob("*_*signed_*.json")):
            js = json.loads(p.read_text())
            m = merged.setdefault(p.name, dict({k: v for k, v in js.items() if k != "rows"}, rows={}))
            for r in js["rows"]:
                m["rows"][(r["label"], r["n_max"])] = r                  # later directories win (--src after --ref)
    for name, js in merged.items():
        rows = sorted(js.pop("rows").values(), key=lambda r: (r["label"], r["n_max"]))
        (out / name).write_text(json.dumps(dict(js, rows=rows), indent=1))
        print(name, [(r["label"], r["n_max"], round(r["accuracy"]["mean"], 4)) for r in rows])


if __name__ == "__main__":
    main()
