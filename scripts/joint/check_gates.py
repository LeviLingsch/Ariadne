#!/usr/bin/env python
"""Evaluate the check-run gates G1-G7 (JOINT_TRAINER_DESIGN.md section 13.3) from a train_joint.py run directory
(metrics.jsonl) and the eval_joint.py outputs of its step-20k / step-30k checkpoints.

  python scripts/joint/check_gates.py --run $AE/Joint_check_v1 \
      --eval renders/joint_eval_check/Joint_check_v1 [--s-a 10000 --mid 20000 --end 30000] [--json out.json]

Prints one line per gate (PASS / FAIL / n/a with the numbers) and exits 0 only if every evaluable gate passes. Reads only.

Leaf settings of the G7 comparisons: the NASA-CRM specialist numbers (4.62 patch-local, 1.81 context + fine-tuned
encoder; renders/context_decoder/CtxDec3D_compare_nasa_crm/eval3d_nasa_crm_frozen_ft.json) are at n_max 24 (49,002
tokens per item), so G7 reads the joint model's `prior_eval_set_n24` for nasa_crm (same leaves; eval_joint writes it when
the n24 sidecars are staged, as eval_joint.sbatch does) and FAILS if it is missing; the n32 number is printed alongside.
Cone's threshold is an n32 number and is compared at n32 (`prior_eval_set`).

Per-dataset exposure: in the check run each type has ONE dataset, in the full run 3-4 (weight 1/P each), so a check
step k corresponds per dataset to full-run step ~P*k. The exposure table (cumulative windows / scored points per dataset,
logged by train_joint.py) is printed at the end for reading the curves against exposure rather than steps.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

PRIOR_LOCAL = {"riemann2d": 7.12, "shear3d": 6.56, "nasa_crm": 4.62, "cone2d": 1.3 * 1.05}   # G7a thresholds
PRIOR_FINAL = {"riemann2d": 4.04, "shear3d": 3.03, "nasa_crm": 1.81}                         # G7b ratios


def load(run):
    recs = [json.loads(l) for l in (Path(run) / "metrics.jsonl").read_text().splitlines() if l.strip()]
    return ([r for r in recs if r["kind"] == "train"], [r for r in recs if r["kind"] == "val"],
            [r for r in recs if r["kind"] == "collapse"], [r for r in recs if r["kind"] in ("summary", "probe")])


def headline(v):
    return v["relL1_pooled"] if v["type"] == "grid3d" else v["relL1_mean"]


def val_at(vals, step, phase=None):
    c = [v for v in vals if v["step"] == step and (phase is None or v["phase"] == phase)]
    return c[-1] if c else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--eval", default=None, help="dir with step<mid>/ and step<end>/ eval_joint outputs")
    ap.add_argument("--s-a", type=int, default=10000)
    ap.add_argument("--mid", type=int, default=20000)
    ap.add_argument("--end", type=int, default=30000)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    tr, vals, col, summ = load(a.run)
    res = {}

    def gate(name, ok, msg):
        res[name] = dict(ok=ok, msg=msg)
        print(f"{name:4s} {'n/a ' if ok is None else ('PASS' if ok else 'FAIL')}  {msg}", flush=True)

    trB = [r for r in tr if r["phase"] == "B"]
    trB_steady = trB[1:] if len(trB) > 1 else trB                 # the first log after a (re)start includes startup
    if trB_steady:
        its = float(np.median([r["it_s"] for r in trB_steady]))
        sc = float(np.median([sum(t["scored"] for t in r["types"].values()) for r in trB_steady]))
        gate("G1", its >= 2.0 and sc >= 120000, f"phase-B median {its:.2f} it/s (>= 2.0), {sc:,.0f} scored points / step (>= 120k)")
        dw = float(np.mean([r["data_wait_total"] for r in trB_steady]))
        per = {}
        for r in trB_steady:
            for t, v in r["data_wait"].items():
                per.setdefault(t, []).append(v)
        per = {t: float(np.mean(v)) for t, v in per.items()}
        gate("G2", dw < 0.05 and max(per.values()) < 0.10,
             f"data wait {100 * dw:.2f}% total (< 5%), per stream " + ", ".join(f"{t} {100 * v:.2f}%" for t, v in per.items()))
    else:
        gate("G1", None, "no phase-B training logs"); gate("G2", None, "no phase-B training logs")
    peaks = [max(r.get("peak_gb_run", {}).values() or [0]) for r in tr]
    probe = [max((s.get("peaks_gb") or s.get("probe_peaks_gb") or {0: 0}).values()) for s in summ]
    pk = max(peaks + probe + [0.0])
    gate("G3", pk < 20.0, f"peak allocated {pk:.2f} GB over the run incl. worst-case probes (< 20 GB)")
    # G4
    steps = [a.s_a, a.mid, a.end]
    vv = [val_at(vals, s, "B" if s > a.s_a else "A") or val_at(vals, s) for s in steps]
    if all(vv):
        dec = {n: [headline(v["per_dataset"][n]) for v in vv] for n in vv[0]["per_dataset"]}
        ok_a = all(x[0] > x[1] > x[2] for x in dec.values())
        gate("G4a", ok_a, "val rel-L1 at " + "/".join(map(str, steps)) + ": " +
             ", ".join(f"{n} {' > '.join(f'{x:.2f}' for x in v)}" for n, v in dec.items()))
    else:
        gate("G4a", None, f"validations at {steps} not all present")
    late = [r for r in trB if a.end - 5000 <= r["step"] <= a.end]
    if late:
        sh = {}
        for r in late:
            for t, v in r["types"].items():
                sh.setdefault(t, []).append(v.get("grad_share", 0.0))
        sh = {t: float(np.mean(v)) for t, v in sh.items()}
        gate("G4b", max(sh.values()) <= 0.5, "gradient share (mean over the last 5k steps): " +
             ", ".join(f"{t} {100 * v:.0f}%" for t, v in sh.items()))
    else:
        gate("G4b", None, "no training logs in the last 5k steps")
    fin = all(math.isfinite(r["grad_norm"]) and all(math.isfinite(x) for x in r["loss_mean"].values()) for r in tr)
    gn = np.array([r["grad_norm"] for r in tr], float)
    spikes = 0
    for i in range(len(gn)):
        med = np.median(gn[max(0, i - 50):i]) if i >= 10 else None
        spikes += int(med is not None and gn[i] > 10 * med)
    before = [np.mean(list(r["loss_mean"].values())) for r in tr if a.s_a - 1000 <= r["step"] <= a.s_a and r["phase"] == "A"]
    after = [np.mean(list(r["loss_mean"].values())) for r in tr if a.s_a < r["step"] <= a.s_a + 500]
    rec = [np.mean(list(r["loss_mean"].values())) for r in tr if a.s_a + 1500 < r["step"] <= a.s_a + 2000]
    if before and after:
        rise = max(after) / np.mean(before)
        rec_ok = (not rec) or np.mean(rec) <= 1.05 * np.mean(before)
        gate("G4c", fin and spikes == 0 and rise < 2.0 and rec_ok,
             f"finite {fin}; grad-norm spikes > 10x running median: {spikes}; loss at the switch x{rise:.2f} (< 2); "
             f"recovered by S_A+2k: {rec_ok} (phase-A loss {np.mean(before):.4f}, phase-B loss {np.mean(rec) if rec else float('nan'):.4f})")
    else:
        gate("G4c", fin and spikes == 0 if fin else False, f"finite {fin}; spikes {spikes}; switch window not logged")
    t7 = [(r["window_loss_max"].get("team7_cc"), r["ema"].get("team7_cc")) for r in tr if "team7_cc" in r.get("ema", {})]
    t7 = [(m, e) for m, e in t7 if m and e]
    if t7:
        ratio = max(m / e for m, e in t7[len(t7) // 2:])
        gate("G4d", ratio < 20, f"team7_cc max window loss / EMA window loss {ratio:.1f} (< 20; second half of the run)")
    else:
        gate("G4d", None, "team7_cc not in the logs")
    # G5
    so = {}
    # every phase-B validation in [mid, end] (val_every 2000 -> 20k, 22k, ..., 30k; there is no 25k validation)
    for s in sorted({v["step"] for v in vals if v["phase"] == "B" and a.mid <= v["step"] <= a.end}):
        v = val_at(vals, s, "B")
        so[s] = {t: x.get("spread_over_offset") for t, x in v["per_type"].items()}
    if so and (a.mid not in so or a.end not in so):
        print(f"     note: G5a validations found at {sorted(so)} (expected {a.mid} and {a.end} among them)", flush=True)
    flagged = False
    cnt = {}
    for c in col:
        cnt[c["type"]] = cnt.get(c["type"], 0) + 1 if c["ratio"] < 0.01 and c["offset"] > 0 else 0
        flagged |= cnt[c["type"]] >= 3
    if so:
        ok5 = all(x is not None and x >= 0.1 for d in so.values() for x in d.values()) and not flagged
        gate("G5a", ok5, "enc-ctx spread/offset " + "; ".join(f"{s}: " + ", ".join(f"{t} {x:.3g}" for t, x in d.items())
                                                              for s, d in so.items()) + f"; collapse flag fired {flagged}")
    else:
        gate("G5a", None, "no phase-B validations at the check steps")
    ve = val_at(vals, a.end, "B")
    if ve and any("nomsg_rise_pct" in v for v in ve["per_dataset"].values()):
        rise = {}
        for n, v in ve["per_dataset"].items():
            rise.setdefault(v["type"], []).append(v.get("nomsg_rise_pct", float("nan")))
        rise = {t: float(np.mean(v)) for t, v in rise.items()}
        gate("G5b", all(x >= 3.0 for x in rise.values()), "val MAE rise with the messages removed at "
             f"{a.end}: " + ", ".join(f"{t} {x:+.1f}%" for t, x in rise.items()) + " (>= 3%)")
    else:
        gate("G5b", None, f"no messages-removed validation at {a.end}")
    vm = val_at(vals, a.mid, "B")
    if vm and ve:
        g6 = {t: (ve["per_type"][t]["morph_bits"], ve["per_type"][t]["amp_bits"],
                  vm["per_type"][t]["morph_bits"] - ve["per_type"][t]["morph_bits"],
                  vm["per_type"][t]["amp_bits"] - ve["per_type"][t]["amp_bits"]) for t in ve["per_type"]}
        gate("G6", all(m >= 5 and am >= 6 and dm <= 0.5 and da <= 0.5 for m, am, dm, da in g6.values()),
             "codebook at the end (morph >= 5, amp >= 6 bits; drop <= 0.5 since mid): " +
             ", ".join(f"{t} {m:.2f}/{am:.2f} (drop {dm:+.2f}/{da:+.2f})" for t, (m, am, dm, da) in g6.items()))
    else:
        gate("G6", None, "validations at mid / end missing")
    # G7 from the eval outputs
    if a.eval:
        e = {}
        for s in (a.mid, a.end):
            d = Path(a.eval) / f"step{s}"
            e[s] = {p.stem: json.loads(p.read_text()) for p in d.glob("*.json") if not p.stem.startswith("_")} if d.exists() else {}

        def prior_val(rec, n, key=None):
            key = key or ("prior_eval_set_n24" if n == "nasa_crm" else "prior_eval_set")   # specialists' leaf setting
            p = rec.get(key)
            if not p:
                return None
            if n == "nasa_crm":
                return p["per_field_relL1"].get("PressureCoefficient")
            return p["pooled_relL1"] if rec["type"] == "grid3d" else p["mean_relL1"]

        def fmt(v):
            return "MISSING" if v is None else f"{v:.2f}"
        if e.get(a.end):
            got = {n: prior_val(e[a.end][n], n) for n in PRIOR_LOCAL if n in e[a.end]}
            miss = [n for n in PRIOR_LOCAL if n not in e[a.end]]
            crm32 = prior_val(e[a.end]["nasa_crm"], "nasa_crm", "prior_eval_set") if "nasa_crm" in e[a.end] else None
            gate("G7a", bool(got) and not miss and all(v is not None and v < PRIOR_LOCAL[n] for n, v in got.items()),
                 "prior sets at the end vs the specialists' patch-local tokenizers: " +
                 ", ".join(f"{n}{' (n24)' if n == 'nasa_crm' else ''} {fmt(v)} (< {PRIOR_LOCAL[n]:.2f})"
                           for n, v in got.items())
                 + (f"; nasa_crm at n32 {fmt(crm32)} (info)" if "nasa_crm" in got else "")
                 + (f"; no eval file for {miss}" if miss else ""))
            if e.get(a.mid):
                rr = {}
                for n, f in PRIOR_FINAL.items():
                    if n in e[a.mid] and n in e[a.end]:
                        v0, v1 = prior_val(e[a.mid][n], n), prior_val(e[a.end][n], n)
                        if v0 is not None and v1 is not None:
                            rr[n] = (v0 / f, v1 / f)
                missing = [n for n in PRIOR_FINAL if n not in rr]
                gate("G7b", bool(rr) and not missing and all(r1 < r0 for r0, r1 in rr.values()),
                     "joint / final specialist (nasa_crm at n24), mid -> end: "
                     + ", ".join(f"{n} {r0:.2f} -> {r1:.2f}" for n, (r0, r1) in rr.items())
                     + (f"; MISSING {missing}" if missing else ""))
            else:
                gate("G7b", None, f"no eval at step {a.mid}")
        else:
            gate("G7a", None, f"no eval at step {a.end}"); gate("G7b", None, "no eval")
    else:
        gate("G7a", None, "--eval not given"); gate("G7b", None, "--eval not given")
    if all(vv) and "team7_cc" in vv[0]["per_dataset"]:
        x = [headline(v["per_dataset"]["team7_cc"]) for v in vv]
        gate("G7c", x[0] > x[1] > x[2], f"team7_cc val rel-L1 {' > '.join(f'{y:.2f}' for y in x)}")
    else:
        gate("G7c", None, "team7_cc validations at the check steps missing")
    # per-dataset exposure (cumulative windows / scored points) at the last training log
    if tr and tr[-1].get("exposure"):
        ex = tr[-1]["exposure"]
        print(f"     exposure at step {tr[-1]['step']}: " + ", ".join(
            f"{n} {v['windows']:,} windows / {v['scored_points'] / 1e6:.0f}M scored points" for n, v in sorted(ex.items())),
            flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))
    ok = all(v["ok"] is not False for v in res.values())
    print("ALL EVALUABLE GATES PASS" if ok else "SOME GATES FAIL", flush=True)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
