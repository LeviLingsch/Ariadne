"""Add acc_all / acc_p95 (12 Nov 2026: mean / 95th percentile distance over EVERY decoded vertex, no 3 sbar window) to
token_search.py eval outputs that were written before levelset_mesh_eval.mesh_scores returned them, from the decoded
samples their --keep-dir saved (dK = distance of XK to the true surface in sbar, exactly mesh_scores' d).

Each row is matched to its kept samples by the label "n{n_max} {label}"; the row's stored acc (mean of d below 3) is
recomputed from the kept d and must agree (float32 storage), else the item is skipped. Writes copies under --out.

  python scripts/joint/geometry_accall_from_keep.py --pairs SRC_DIR:KEEP_DIR[,SRC:KEEP...] --out DIR
"""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", required=True, help="comma list of SRC:KEEP directory pairs")
    ap.add_argument("--out", required=True, help="output root: SRC's basename is created under it")
    ap.add_argument("--tol", type=float, default=2e-4, help="relative tolerance on the recomputed acc")
    a = ap.parse_args()
    for pair in a.pairs.split(","):
        src, keep = (Path(x) for x in pair.split(":"))
        dst = Path(a.out) / src.name
        dst.mkdir(parents=True, exist_ok=True)
        for f in sorted(src.glob("*.json")):
            js = json.loads(f.read_text())
            k = keep / f"{f.stem}.npz"
            if not k.exists():
                print(f"{src.name}/{f.name}: no kept samples, skipped")
                continue
            z = np.load(k)
            labels = json.loads(str(z["labels"]))
            d = {lab: z[f"d{i}"].astype(np.float64) for i, lab in enumerate(labels)}
            bad, n = [], 0
            for r in js["rows"]:
                key = f"n{r['n_max']} {r['label']}"
                if key not in d or r.get("acc") is None:
                    continue
                dk = d[key]
                near = dk < 3
                acc = float(dk[near].mean())
                if abs(acc - r["acc"]) > a.tol * r["acc"] or abs(float((~near).mean()) - r["stray"]) > 1e-4:
                    bad.append((key, r["acc"], acc))
                    continue
                r["acc_all"], r["acc_p95"] = float(dk.mean()), float(np.percentile(dk, 95))
                r["acc_all_source"] = "keep"
                n += 1
            if bad:
                print(f"{src.name}/{f.name}: acc mismatch {bad}, skipped")
                continue
            (dst / f.name).write_text(json.dumps(js, indent=1))
            print(f"{src.name}/{f.name}: {n} rows")


if __name__ == "__main__":
    main()
