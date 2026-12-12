#!/usr/bin/env python
"""Ariadne on the two OLBC elastic plates in OLBC's own metric (review of 8 Nov 2026; tab:operator).

OLBC (Mousavi et al., arXiv 2602.04923, App. D.1) scores the relative L2 error per component "excluding singular
points": for each sample and component, the 0.2 % of the ground-truth values with the largest magnitude are left out;
the errors of the components are averaged per sample and the median over the test samples is reported. Its Fig. 2(b)
also averages over strain components, which our data do not hold (displacement u_x, u_y and stress s_xx, s_xy, s_yy
only). paper_tables.operator_metric ('medL2') uses every point; this script recomputes the three Ariadne columns of
tab:operator with OLBC's exclusion from per-point predictions:

  enc   the encoder's tokens at n_max 32 (code_opt_eval --keep, 'quant')
  opt   the optimized tokens (the same runs, 'quant_opt'; FINAL settings of operator_opt/settings.sh)
  n16   the encoder's tokens at n_max 16 (code_opt_eval --n-max 16 --keep, 'quant')

Items without some fields (the rubber plate's invalid stresses) average over the fields they have, as
paper_tables.operator_metric does (nanmean). Checks: without the exclusion, enc reproduces the official evaluation (paper_tables.operator_metric on
renders/joint_eval_public/.../<dataset>_items.npz) and opt the optimized-token column (renders/operator_threshold_opt).

  python scripts/joint/olbc_masked.py [--runs $SCRATCH/ariadne/review_olbc/runs] [--out renders/olbc_masked]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
DATASETS = ("olbc_sqh_linear", "olbc_sqh_rubber")
FIELDS = ("u_x", "u_y", "s_xx", "s_xy", "s_yy")
FRAC = 0.002


def load_module(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def rel_l2(pred, true, frac):
    """Relative L2 error of one component of one sample, without the round(frac * n) largest |true| values."""
    k = int(round(frac * len(true)))
    keep = np.ones(len(true), bool)
    if k > 0:
        keep[np.argsort(-np.abs(true), kind="stable")[:k]] = False
    e, x = (pred - true)[keep].astype(np.float64), true[keep].astype(np.float64)
    return float(np.sqrt((e ** 2).sum() / (x ** 2).sum()))


def samples(runs, prefix, ds):
    out = {}
    for f in sorted(Path(runs).glob(f"{prefix}_s*of*/samples/{ds}_*.npz")):
        z = np.load(f, allow_pickle=True)
        out[int(z["item"])] = z
    return out


def metric(S, mode, frac):
    per_item = []
    for i in sorted(S):
        z = S[i]
        have = [f for f in FIELDS if f"{f}__{mode}" in z.files]      # rubber: some items have no valid stresses;
        per_item.append(np.mean([rel_l2(z[f"{f}__{mode}"], z[f"{f}__true"], frac) for f in have]))  # as operator_metric
    return 100 * float(np.median(per_item)), len(per_item)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="/path/to/scratch/ariadne/review_olbc/runs")
    ap.add_argument("--evals", default=str(REPO / "renders" / "joint_eval_public" / "Ariadne_public_fields_geo"))
    ap.add_argument("--operator-opt", default=str(REPO / "renders" / "operator_threshold_opt" / "summary.json"))
    ap.add_argument("--out", default=str(REPO / "renders" / "olbc_masked"))
    a = ap.parse_args()
    PT = load_module("paper_tables", HERE / "paper_tables.py")
    opt_rows = {(r["ds"], r["qty"]): r for r in json.loads(Path(a.operator_opt).read_text())["rows"]}
    res = {}
    for ds in DATASETS:
        n_test = json.loads((Path(a.evals) / f"{ds}.json").read_text())["eval_set"]["n_items"]
        S32, S16 = samples(a.runs, "n32", ds), samples(a.runs, "n16", ds)
        if len(S32) != n_test or len(S16) != n_test:
            raise SystemExit(f"{ds}: {len(S32)} (n32) / {len(S16)} (n16) of {n_test} test items kept")
        r = dict(n_items=n_test, frac=FRAC, fields=list(FIELDS), masked={}, unmasked={})
        for key, S, mode in (("enc", S32, "quant"), ("opt", S32, "quant_opt"), ("n16", S16, "quant")):
            r["masked"][key] = metric(S, mode, FRAC)[0]
            r["unmasked"][key] = metric(S, mode, 0.0)[0]
        z = np.load(Path(a.evals) / f"{ds}_items.npz", allow_pickle=True)
        official = PT.operator_metric(z, FIELDS, "medL2", None)
        o = opt_rows[(ds, "all fields")]
        r["checks"] = dict(enc_unmasked_vs_official=r["unmasked"]["enc"] / official - 1,
                           opt_unmasked_vs_table=r["unmasked"]["opt"] / o["opt"] - 1,
                           n16_unmasked_vs_table=r["unmasked"]["n16"] / o["n16"] - 1,
                           official_enc=official, table_opt=o["opt"], table_n16=o["n16"])
        res[ds] = r
        print(ds, json.dumps(r, indent=1))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    print("wrote", out / "summary.json")


if __name__ == "__main__":
    main()
