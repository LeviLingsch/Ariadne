#!/usr/bin/env python
"""Summary table for scripts/joint/geometry_codec.py runs: Ariadne routes (zero-shot and fine-tuned) against G-PCC and
Draco at matched bits per point.

For every Ariadne row (A<n>: implicit squared distance on a leaf lattice; Bg<b>: G-PCC-coded b-bit sites + offsets) the
G-PCC octree and Draco errors AT THE SAME BITS PER POINT are read off their rate curves by log-log interpolation between
the two neighbouring operating points (no extrapolation: outside a curve's range the entry is empty). ratio < 1 means
Ariadne has the smaller error at equal rate.

  python scripts/joint/geometry_codec_table.py --dirs zero-shot=$SCRATCH/ariadne/geometry_codec \
      fine-tuned=$SCRATCH/ariadne/geometry_codec_ft --runs superwing_507,drivaernet_76,nasa_crm_22 \
      --out renders/geometry_codec_ft/summary
Output: <out>.md (markdown tables) and <out>.json.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

NAME = {"nasa_crm": "NASA CRM", "drivaernet": "DrivAerNet++", "superwing": "SuperWing"}


def load_rows(d, run):
    d = Path(d)
    js = json.loads((d / f"{run}.json").read_text())
    rows = {r["tag"]: r for r in js["rows"]}
    cp = d / f"{run}_codecs.json"
    if cp.exists():
        rows.update({r["tag"]: r for r in json.loads(cp.read_text())["rows"]})
    return js, rows


def curve(rows, prefix, metric):
    r = sorted([x for x in rows.values() if x["tag"].startswith(prefix) and x["tag"][len(prefix):].isdigit()],
               key=lambda x: x["bits_per_point"])
    return np.array([x["bits_per_point"] for x in r]), np.array([x[metric]["mean"] for x in r])


def at_rate(b, e, bits):
    """log-log interpolation of a rate curve (b ascending) at `bits`; None outside its range."""
    if len(b) < 2 or bits < b[0] or bits > b[-1]:
        return None
    return float(np.exp(np.interp(np.log(bits), np.log(b), np.log(e))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True, help="label=dir (the first one also supplies the baselines "
                                                            "if a later one has none)")
    ap.add_argument("--runs", required=True)
    ap.add_argument("--tags", default="A64,A32,A16,Bg7,Bg8,Bg9")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dirs = [x.split("=", 1) for x in a.dirs]
    tags = a.tags.split(",")
    out, md = {}, []
    for run in a.runs.split(","):
        ds = run.rsplit("_", 1)[0]
        loaded = {lab: load_rows(d, run) for lab, d in dirs if (Path(d) / f"{run}.json").exists()}
        base = next(rw for _, rw in loaded.values() if any(t.startswith("G") for t in rw))
        js0 = next(iter(loaded.values()))[0]
        md.append(f"\n### {NAME.get(ds, ds)} (test item {js0['item']}, {js0['n_points']:,} points)\n")
        md.append("errors in median point spacings; G-PCC / Draco read off their rate curves at the same bits per point "
                  "(log-log interpolation); ratio = Ariadne / G-PCC (< 1: Ariadne better)\n")
        md.append("| route | model | bits/pt | accuracy | G-PCC acc. @ rate | ratio | Draco acc. @ rate | completeness | "
                  "G-PCC compl. @ rate | exact-field floor (acc.) |")
        md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        gb, ga = curve(base, "G", "accuracy_D2")
        _, gc = curve(base, "G", "completeness_D1")
        db, da = curve(base, "D", "accuracy_D2")
        res = []
        for t in tags:
            for lab, (js, rw) in loaded.items():
                x = rw.get(t)
                if x is None:
                    continue
                bits = x["bits_per_point"]
                acc, comp = x["accuracy_D2"]["mean"], x["completeness_D1"]["mean"]
                g_acc, g_comp, d_acc = at_rate(gb, ga, bits), at_rate(gb, gc, bits), at_rate(db, da, bits)
                ex = rw.get(re.sub(r"^(A|B|Bn|Blit|Bnlit)g?(\d+).*$", r"\1\2", t) + "x")   # floor: leaf-size free
                fl = ex["accuracy_D2"]["mean"] if ex else None
                rec = dict(run=run, tag=t, model=lab, bits_per_point=bits, accuracy=acc, completeness=comp,
                           accuracy_p99=x["accuracy_D2"]["p99"], gpcc_accuracy_at_rate=g_acc,
                           gpcc_completeness_at_rate=g_comp, draco_accuracy_at_rate=d_acc,
                           ratio_vs_gpcc=None if g_acc is None else acc / g_acc, exact_floor=fl,
                           field_relL1=x.get("field_relL1_at_carriers", x.get("offset_relL1")))
                res.append(rec)
                f = lambda v, k=3: "–" if v is None else f"{v:.{k}f}"      # noqa: E731
                md.append(f"| {t} | {lab} | {bits:.2f} | {acc:.3f} | {f(g_acc)} | {f(rec['ratio_vs_gpcc'], 2)} | "
                          f"{f(d_acc)} | {comp:.3f} | {f(g_comp)} | {f(fl)} |")
        md.append("\nG-PCC octree: " + ", ".join(f"depth {x['depth']}: {x['bits_per_point']:.2f} b/pt, acc "
                                                 f"{x['accuracy_D2']['mean']:.3f}" for x in sorted(
            [v for v in base.values() if v["tag"].startswith("G")], key=lambda v: v["bits_per_point"])))
        out[run] = res
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out + ".md").write_text("\n".join(md) + "\n")
    Path(a.out + ".json").write_text(json.dumps(out, indent=1))
    print("\n".join(md))
    print("wrote", a.out + ".md")


if __name__ == "__main__":
    main()
