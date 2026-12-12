#!/usr/bin/env python
"""Ariadne vs the Supernode Perceiver (SP) on the public mixture (26 Oct 2026): per-dataset and per-type test errors of
five settings, from their eval_joint-schema directories under renders/joint_eval_public/:

  Ariadne        Ariadne_public_fields_geo              quantized (23 bits/token)
  Ariadne cont   Ariadne_public_fields_geo_cont         the same checkpoint decoded from its continuous latents
  SP             TokenSet_public_vq8192_qkn             quantized like Ariadne (23 bits/token)
  SP bypass      TokenSet_public_vq8192_qkn_bypass      the same checkpoint decoded from its continuous latents
  SP cont        TokenSet_public_cont_qkn               trained and evaluated without quantization

Pairs compared: quantized (SP vs Ariadne), continuous like-for-like (SP bypass vs Ariadne cont: both quantization-trained
checkpoints, decoded without the snap) and continuous-trained (SP cont vs Ariadne cont). Ratio = SP / Ariadne mean
rel-L1 (> 1: Ariadne better); geometric means over datasets. A dataset is compared only when both sides evaluated the
same test items with the same token count. Writes <out>/summary.json and <out>/summary.md.

  python scripts/joint/sp_public_compare.py [--out renders/sp_public]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from ariadne.joint.registry import load_registry  # noqa: E402

EV = REPO / "renders" / "joint_eval_public"
SETTINGS = {"ariadne": "Ariadne_public_fields_geo", "ariadne_cont": "Ariadne_public_fields_geo_cont",
            "sp": "TokenSet_public_vq8192_qkn", "sp_bypass": "TokenSet_public_vq8192_qkn_bypass",
            "sp_cont": "TokenSet_public_cont_qkn"}
LABEL = {"ariadne": "Ariadne", "ariadne_cont": "Ariadne cont", "sp": "SP", "sp_bypass": "SP bypass", "sp_cont": "SP cont"}
PAIRS = {"quantized": ("sp", "ariadne"), "continuous (bypass)": ("sp_bypass", "ariadne_cont"),
         "continuous (trained)": ("sp_cont", "ariadne_cont")}
TYPES = ["grid2d", "grid3d", "mesh2d", "surface3d", "volume3d"]


def gmean(v):
    v = [x for x in v if x is not None and np.isfinite(x) and x > 0]
    return float(np.exp(np.mean(np.log(v)))) if v else None


def load(dirname, name):
    p = EV / dirname / f"{name}.json"
    if not p.exists():
        return None
    r = json.loads(p.read_text())
    return dict(relL1=r["mean_relL1"], relL2=r.get("mean_relL2"), lsd=r.get("mean_lsd"),
                n_items=r["eval_set"]["n_items"], tokens=r["tokens_per_field"]["mean"],
                step=r["checkpoint"]["step"], quantization=r.get("quantization", "quantized"))


def fmt(x, nd=2):
    return "–" if x is None else f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "renders" / "sp_public"))
    a = ap.parse_args()
    reg = load_registry()
    names = reg.names("all")
    rows = {}
    for n in names:
        rows[n] = dict(type=reg[n]["type"], role=reg[n]["role"], **{k: load(d, n) for k, d in SETTINGS.items()})
    pairs = {}
    for pname, (s, r) in PAIRS.items():
        per, bad = {}, []
        for n, row in rows.items():
            if row[s] is None or row[r] is None:
                continue
            if row[s]["n_items"] != row[r]["n_items"] or abs(row[s]["tokens"] - row[r]["tokens"]) > 0.5:
                bad.append(n)
                continue
            per[n] = row[s]["relL1"] / row[r]["relL1"]
        by_type = {t: gmean([per[n] for n in per if rows[n]["type"] == t]) for t in TYPES}
        by_role = {ro: gmean([per[n] for n in per if rows[n]["role"] == ro]) for ro in ("train", "heldout")}
        pairs[pname] = dict(sp=s, ariadne=r, n=len(per), ratio=per, geo_ratio=gmean(per.values()),
                            ariadne_wins=sum(v > 1 for v in per.values()), sp_wins=sum(v < 1 for v in per.values()),
                            by_type=by_type, by_role=by_role, mismatched=bad,
                            geo_relL1={k: gmean([rows[n][k]["relL1"] for n in per]) for k in (s, r)})
    proto = {}
    for k in ("sp", "sp_cont"):
        p = EV / SETTINGS[k] / "protocol_check.json"
        if p.exists():
            j = json.loads(p.read_text())
            proto[k] = dict(choice=j["choice"], geo_val_relL1=j["protocols"], datasets=list(j["per_dataset"]), step=j["step"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = dict(settings={k: str(EV / d) for k, d in SETTINGS.items()}, protocol=proto, pairs=pairs, per_dataset=rows,
               note="mean rel-L1 % over dynamic fields, test split, physical units; ratio = SP / Ariadne")
    (out / "summary.json").write_text(json.dumps(res, indent=1))

    L = ["# Ariadne vs Supernode Perceiver (SP), public mixture", "",
         "Test-split mean rel-L1 (%), all 28 public datasets (22 training, 6 held out). Ratio = SP / Ariadne "
         "(> 1: Ariadne better). Generated by `scripts/joint/sp_public_compare.py`.", ""]
    for k, pr in proto.items():
        L.append(f"- {LABEL[k]} evaluation protocol: **{pr['choice']}** (validation geometric mean "
                 + ", ".join(f"{p} {v:.3f}%" for p, v in pr["geo_val_relL1"].items())
                 + f" over {len(pr['datasets'])} datasets; step {pr['step']:,})")
    L += ["", "## Summary", "", "| pair | datasets | geo-mean ratio | Ariadne better | SP better | train | held out |",
          "|---|---|---|---|---|---|---|"]
    for pname, p in pairs.items():
        L.append(f"| {pname}: {LABEL[p['sp']]} / {LABEL[p['ariadne']]} | {p['n']} | {fmt(p['geo_ratio'])} | "
                 f"{p['ariadne_wins']} | {p['sp_wins']} | {fmt(p['by_role']['train'])} | {fmt(p['by_role']['heldout'])} |")
    L += ["", "## By data type (geometric-mean ratio SP / Ariadne)", "",
          "| type | " + " | ".join(PAIRS) + " |", "|---|" + "---|" * len(PAIRS)]
    for t in TYPES:
        L.append(f"| {t} | " + " | ".join(fmt(pairs[p]["by_type"][t]) for p in PAIRS) + " |")
    L += ["", "## Per dataset (mean rel-L1 %)", "",
          "| dataset | type | role | " + " | ".join(LABEL[k] for k in SETTINGS) + " | SP/A | SPbp/Ac | SPc/Ac |",
          "|---|---|---|" + "---|" * (len(SETTINGS) + 3)]
    for n, row in rows.items():
        rat = [pairs[p]["ratio"].get(n) for p in PAIRS]
        L.append(f"| {n} | {row['type']} | {row['role']} | "
                 + " | ".join(fmt(row[k]["relL1"], 3) if row[k] else "–" for k in SETTINGS) + " | "
                 + " | ".join(fmt(x) for x in rat) + " |")
    miss = {LABEL[k]: [n for n in names if rows[n][k] is None] for k in SETTINGS}
    miss = {k: v for k, v in miss.items() if v}
    if miss:
        L += ["", "Missing: " + "; ".join(f"{k}: {len(v)} ({', '.join(v)})" for k, v in miss.items())]
    for pname, p in pairs.items():
        if p["mismatched"]:
            L.append(f"Not compared ({pname}; item count or tokens differ): {', '.join(p['mismatched'])}")
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
