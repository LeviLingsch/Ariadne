#!/usr/bin/env python
"""Summary of the level-set floor study (scripts/joint/levelset_geometry.py): rate-distortion plot and tables.

Per item, accuracy (decoded geometry -> true surface, point-to-plane with the source-mesh normals, median spacings)
against bits per true point for
  the level set (one 23-bit token per leaf, no frame): the best exact field of each variant (signed / unsigned; best of
    k, interpolant, sampled / fitted values and decoder at each leaf size: the representation's floor) and the best
    23-bit token (signed: naive corner token and scale-free token);
  the height field (heightfield_geometry.run_config in the level-set harness, n16-n128): exact 3 x 3 floor and naive
    token; checked against the stored rows of $SCRATCH/ariadne/heightfield/main_<run>;
  G-PCC raw and the strongest G-PCC (better of raw and + MLS per depth; $SCRATCH/ariadne/heightfield/gpcc_<run>);
  opt-in (--ariadne LABEL=DIR, repeatable): the height field coded by Ariadne (heightfield_ariadne.py rows).
Comparisons "at the same rate" interpolate the other curve log-log in bits per point (None outside its range).

  python scripts/joint/levelset_summary.py --dir $SCRATCH/ariadne/levelset --hf $SCRATCH/ariadne/heightfield \
      --out renders/levelset_geometry [--ariadne fine-tuned=$SCRATCH/ariadne/heightfield_ariadne/ft_hf]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

NAME = {"nasa_crm": "NASA CRM", "drivaernet": "DrivAerNet++", "superwing": "SuperWing"}


def at_rate(b, e, x):
    b, e = np.asarray(b, float), np.asarray(e, float)
    ok = np.isfinite(e) & (e > 0)
    b, e = b[ok], e[ok]
    o = np.argsort(b)
    b, e = b[o], e[o]
    if len(b) < 2 or x < b[0] * (1 - 1e-9) or x > b[-1] * (1 + 1e-9):
        return None
    return float(np.exp(np.interp(np.log(x), np.log(b), np.log(e))))


def fmt(v, d=3):
    return "-" if v is None or not np.isfinite(v) else f"{v:.{d}f}"


def ratio(a, b):
    return "-" if a is None or b is None or not np.isfinite(a) else f"{a / b:.2f}"


def best(rows, pred):
    rr = [r for r in rows if pred(r) and np.isfinite(r["accuracy"]["mean"])]
    return min(rr, key=lambda r: r["accuracy"]["mean"]) if rr else None


def short(r):
    t = r["tag"].replace("signed_", "").replace("unsigned_", "").replace("trilinear", "tri").replace("lagrange", "lag")
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--hf", required=True, help="height-field study dir (main_<run>, gpcc_<run>)")
    ap.add_argument("--runs", default="superwing_507,drivaernet_76,nasa_crm_22")
    ap.add_argument("--nmax", default="16,32,64,128")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ariadne", action="append", default=[], metavar="LABEL=DIR")
    ap.add_argument("--ariadne-graph", default="3d")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d, hfd, out = Path(a.dir), Path(a.hf), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = a.runs.split(",")
    nms = [int(x) for x in a.nmax.split(",")]
    fig, axs = plt.subplots(1, len(runs), figsize=(5.8 * len(runs), 6.0), dpi=130, squeeze=False)
    md = ["# Level-set vs height-field geometry: floors at equal bits (16 Oct 2026)\n",
          "Accuracy = decoded samples -> true surface (point-to-plane, source-mesh normals), mean over samples within 3 "
          "spacings, in median point spacings. Level set: bits/pt = leaf tree + one 23-bit token per leaf; FLOOR = best "
          "exact field at that leaf size (k, interpolant, sampled/fitted values, decoder). Height field: 8-bit normal + "
          "one 23-bit token per patch + split boxes; FLOOR = exact bilinear 3 x 3; NAIVE = 2 x 2 heights in 23 bits. "
          "'@ rate' = log-log interpolation along the other curve at the level set's bits/pt (- = outside its range). "
          "missed = true points with no decoded sample within 3 spacings.\n"]
    full = ["# Level-set study: all rows\n"]
    verdict = []
    for c, run in enumerate(runs):
        ds = run.rsplit("_", 1)[0]
        rows, meta = [], None
        for nm in nms:
            for p in (d / f"main_{run}_n{nm}" / f"{run}.json", d / f"main_{run}_n{nm}_split" / f"{run}.json"):
                if p.exists():
                    js = json.loads(p.read_text())
                    meta = meta or js
                    rows += js["rows"]
        if meta is None:
            print(f"{run}: no results yet")
            continue
        ls = [r for r in rows if r["rep"] == "levelset"]
        hf = [r for r in rows if r["rep"] == "heightfield"]
        stored = [r for r in json.loads((hfd / f"main_{run}" / f"{run}.json").read_text())["rows"]
                  if r["qbits"] == 8 and r["domain"] == "split"]
        for r in hf:                                                     # the harness reproduces the stored rows
            s = next((x for x in stored if x["model"] == r["model"] and x["n_max"] == r["n_max"]), None)
            if s is not None and (abs(s["bits_per_point"] - r["bits_per_point"]) > 1e-9
                                  or abs(s["accuracy"]["mean"] - r["accuracy"]["mean"]) > 1e-9):
                raise SystemExit(f"{run} n{r['n_max']} {r['model']}: harness row differs from the stored one")
        gp = [r for r in json.loads((hfd / f"gpcc_{run}" / f"{run}.json").read_text())["rows"]
              if r["model"] == "G-PCC + MLS"]
        gb = [r["bits_per_point"] for r in gp]
        g_raw = [r["accuracy_raw"] for r in gp]
        g_best = [min(r["accuracy_raw"], r["accuracy"]) for r in gp]
        hf3 = sorted([r for r in hf if r["model"] == "bilinear3"], key=lambda r: r["bits_per_point"])
        hf2q = sorted([r for r in hf if r["model"] == "bilinear2q"], key=lambda r: r["bits_per_point"])
        curves = {}
        for lab, pred in (
                ("ls_signed", lambda r: r["field"] == "signed" and r["values"] in ("sample", "fit") and not r.get("split")),
                ("ls_unsigned", lambda r: r["field"] == "unsigned" and r["values"] in ("sample", "fit")),
                ("ls_signed_tri_sample", lambda r: r["field"] == "signed" and r["values"] == "sample"
                 and r["interp"] == "trilinear" and not r.get("split")),
                ("ls_token_qs", lambda r: r["field"] == "signed" and r["values"].endswith("qs") and not r.get("split")),
                ("ls_token_q", lambda r: r["field"] == "signed" and r["values"].endswith("q")),
                ("ls_signed_k2", lambda r: r["field"] == "signed" and r["values"] in ("sample", "fit") and r["k"] == 2
                 and not r.get("split")),
                ("ls_signed_k3", lambda r: r["field"] == "signed" and r["values"] in ("sample", "fit") and r["k"] == 3
                 and not r.get("split")),
                ("ls_split", lambda r: r.get("split") and r["values"] in ("sample", "fit")),
                ("ls_split_token", lambda r: r.get("split") and r["values"].endswith("qs"))):
            curves[lab] = [b for b in (best([r for r in ls if r["n_max"] == nm], pred) for nm in nms) if b is not None]
        ax = axs[0][c]
        ax.plot(gb, g_raw, "o--", color="#ff7f0e", ms=3.5, lw=1.0, alpha=0.6, label="G-PCC octree (raw)")
        ax.plot(gb, g_best, "o-", color="#ff7f0e", ms=4, lw=1.4, label="strongest G-PCC (raw / + MLS)")
        sty = [(hf3, "#1f77b4", "s", "-", "height field, exact 3x3 (floor)"),
               (hf2q, "#1f77b4", "D", ":", "height field, naive 23-bit token"),
               (curves["ls_signed"], "#2ca02c", "o", "-", "level set signed, exact (floor)"),
               (curves["ls_split"], "#17becf", "o", "--", "level set signed + split two-sided leaves, exact"),
               (curves["ls_unsigned"], "#8c564b", "v", "-", "level set unsigned (route A), exact"),
               (curves["ls_token_qs"], "#2ca02c", "^", ":", "level set signed, scale-free 23-bit token"),
               (curves["ls_split_token"], "#17becf", "^", ":", "level set signed + split, scale-free token"),
               (curves["ls_token_q"], "#9467bd", "x", ":", "level set signed, naive corner token")]
        for rr, col, mk, ls_, lab in sty:
            ax.plot([r["bits_per_point"] for r in rr], [r["accuracy"]["mean"] for r in rr], mk + ls_, color=col, ms=5,
                    lw=1.4, label=lab)
            for r in rr:
                ax.annotate(f"n{r['n_max']}", (r["bits_per_point"], r["accuracy"]["mean"]), fontsize=6, color=col,
                            xytext=(3, -8), textcoords="offset points")
        ari_style = [("#d62728", "P"), ("#e377c2", "*"), ("#17becf", "h")]
        arows = []
        for k, x in enumerate(a.ariadne):
            lab, adir = x.split("=", 1)
            js = Path(adir) / f"{run}.json"
            if not js.exists():
                continue
            rr = sorted([r for r in json.loads(js.read_text())["rows"] if r.get("model") == "ariadne"
                         and r.get("graph") == a.ariadne_graph], key=lambda r: r["bits_per_point"])
            if not rr:
                continue
            col, mk = ari_style[k % len(ari_style)]
            ax.plot([r["bits_per_point"] for r in rr], [r["accuracy"]["mean"] for r in rr], mk + "-", color=col, ms=7,
                    lw=1.4, label=f"height field, Ariadne token ({lab})", zorder=4)
            arows += [(lab, r) for r in rr]
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("bits per true point")
        ax.set_ylabel("accuracy: decoded -> true surface (spacings)")
        ax.set_title(f"{NAME.get(ds, ds)} ({meta['n_points']:,} points)", fontsize=11)
        ax.grid(alpha=0.3, which="both")
        hb, ha = [r["bits_per_point"] for r in hf3], [r["accuracy"]["mean"] for r in hf3]
        qb, qa = [r["bits_per_point"] for r in hf2q], [r["accuracy"]["mean"] for r in hf2q]

        md.append(f"\n## {NAME.get(ds, ds)} (test {run.rsplit('_', 1)[1]}, {meta['n_points']:,} points; signed field "
                  f"has the right sign 0.5 spacings off the surface at {100 * meta['sign_ok_half_sbar']:.1f}% of the "
                  "points)\n")
        md.append("| leaves | LS bits/pt | two-sided pts | LS signed FLOOR (config) | one-sided / two-sided | missed | "
                  "LS signed k=2 / k=3 only | LS unsigned FLOOR | LS best token (config) | HF FLOOR @ rate | HF NAIVE @ "
                  "rate | strongest G-PCC @ rate | LS floor / HF floor | LS token / HF naive |")
        md.append("|---|---:|---:|---|---|---:|---|---:|---|---:|---:|---:|---:|---:|")
        ver = []
        for nm in nms:
            s = next((r for r in curves["ls_signed"] if r["n_max"] == nm), None)
            if s is None:
                continue
            u = next((r for r in curves["ls_unsigned"] if r["n_max"] == nm), None)
            k2, k3 = (next((r for r in curves[t] if r["n_max"] == nm), None) for t in ("ls_signed_k2", "ls_signed_k3"))
            tq = [r for r in (next((r for r in curves[t] if r["n_max"] == nm), None)
                              for t in ("ls_token_qs", "ls_token_q")) if r is not None]
            t = min(tq, key=lambda r: r["accuracy"]["mean"]) if tq else None
            b = s["bits_per_point"]
            hfa, hqa, gsa = at_rate(hb, ha, b), at_rate(qb, qa, b), at_rate(gb, g_best, b)
            md.append(f"| {nm} pts | {b:.2f} | {100 * s['two_sided_point_frac']:.0f}% | {s['accuracy']['mean']:.3f} "
                      f"({short(s)}) | {fmt(s['one_sided']['accuracy'])} / {fmt(s['two_sided']['accuracy'])} | "
                      f"{100 * s['missed_frac']:.2f}% | {fmt(k2 and k2['accuracy']['mean'])} / "
                      f"{fmt(k3 and k3['accuracy']['mean'])} | {fmt(u and u['accuracy']['mean'])} | "
                      f"{fmt(t and t['accuracy']['mean'])} ({t and short(t)}) | {fmt(hfa)} | {fmt(hqa)} | {fmt(gsa)} | "
                      f"{ratio(s['accuracy']['mean'], hfa)} | {ratio(t and t['accuracy']['mean'], hqa)} |")
            ver.append((nm, b, s["accuracy"]["mean"], hfa, t and t["accuracy"]["mean"], hqa, gsa))
        md.append("\nSame leaves, side by side (HF pays its normal and split bits on top, so it sits at a higher rate):\n")
        md.append("| leaves | LS bits/pt | HF bits/pt | LS signed floor | HF floor | LS floor @ HF rate (plain / split) | "
                  "LS acc. one-sided / two-sided | HF acc. one-sided / two-sided | LS missed (two-sided) | HF missed "
                  "(two-sided) | LS completeness | HF completeness |")
        md.append("|---|---:|---:|---:|---:|---|---|---|---:|---:|---:|---:|")
        cb = {t: ([r["bits_per_point"] for r in curves[t]], [r["accuracy"]["mean"] for r in curves[t]])
              for t in ("ls_signed", "ls_split")}
        for nm in nms:
            s = next((r for r in curves["ls_signed"] if r["n_max"] == nm), None)
            h = next((r for r in hf3 if r["n_max"] == nm), None)
            if s is None or h is None:
                continue
            lp, lsp = (at_rate(*cb[t], h["bits_per_point"]) for t in ("ls_signed", "ls_split"))
            md.append(f"| {nm} pts | {s['bits_per_point']:.2f} | {h['bits_per_point']:.2f} | {s['accuracy']['mean']:.3f} "
                      f"| {h['accuracy']['mean']:.3f} | {fmt(lp)} / {fmt(lsp)} ({ratio(lp, h['accuracy']['mean'])}x / "
                      f"{ratio(lsp, h['accuracy']['mean'])}x) | {fmt(s['one_sided']['accuracy'])} / "
                      f"{fmt(s['two_sided']['accuracy'])} | {fmt(h['one_sided']['accuracy'])} / "
                      f"{fmt(h['two_sided']['accuracy'])} | {100 * s['missed_frac']:.2f}% "
                      f"({100 * s['two_sided']['missed_frac']:.2f}%) | {100 * h['missed_frac']:.2f}% "
                      f"({100 * h['two_sided']['missed_frac']:.2f}%) | {s['completeness']:.3f} | {h['completeness']:.3f} |")
        if curves["ls_split"]:
            md.append("\nLevel set with two-sided leaves split (one token per side, each the signed field of that side's "
                      "points; + 23 bits per extra token + 1 flag per leaf; no domain box):\n")
            md.append("| leaves | bits/pt | tokens / leaves | split FLOOR (config) | one-sided / two-sided | spurious | "
                      "missed | best split token | HF FLOOR @ rate | HF NAIVE @ rate | split floor / HF floor |")
            md.append("|---|---:|---|---|---|---:|---:|---|---:|---:|---:|")
            for r in curves["ls_split"]:
                t = next((x for x in curves["ls_split_token"] if x["n_max"] == r["n_max"]), None)
                hfa, hqa = at_rate(hb, ha, r["bits_per_point"]), at_rate(qb, qa, r["bits_per_point"])
                md.append(f"| {r['n_max']} pts | {r['bits_per_point']:.2f} | {r['tokens']:,} / {r['leaves']:,} | "
                          f"{r['accuracy']['mean']:.3f} ({short(r).replace('split_', '')}) | "
                          f"{fmt(r['one_sided']['accuracy'])} / {fmt(r['two_sided']['accuracy'])} | "
                          f"{100 * r['spurious_frac']:.2f}% | {100 * r['missed_frac']:.2f}% | "
                          f"{fmt(t and t['accuracy']['mean'])} | {fmt(hfa)} | {fmt(hqa)} | "
                          f"{ratio(r['accuracy']['mean'], hfa)} |")
        if arows:
            md.append(f"\nHeight field coded by Ariadne (graph {a.ariadne_graph}):\n")
            md.append("| label | leaves | bits/pt | accuracy | HF floor | LS signed floor @ rate: k=2 / k=3 / best (k=4) | "
                      "LS unsigned floor @ rate | LS best token @ rate |")
            md.append("|---|---|---:|---:|---:|---|---:|---:|")
            cv = {t: ([r["bits_per_point"] for r in curves[t]], [r["accuracy"]["mean"] for r in curves[t]])
                  for t in ("ls_signed_k2", "ls_signed_k3", "ls_signed", "ls_unsigned", "ls_token_qs")}
            for lab, r in arows:
                b = r["bits_per_point"]
                h = next((x for x in hf3 if x["n_max"] == r["n_max"]), None)
                md.append(f"| {lab} | {r['n_max']} | {b:.2f} | {r['accuracy']['mean']:.3f} | "
                          f"{fmt(h and h['accuracy']['mean'])} | {fmt(at_rate(*cv['ls_signed_k2'], b))} / "
                          f"{fmt(at_rate(*cv['ls_signed_k3'], b))} / {fmt(at_rate(*cv['ls_signed'], b))} | "
                          f"{fmt(at_rate(*cv['ls_unsigned'], b))} | {fmt(at_rate(*cv['ls_token_qs'], b))} |")
        verdict.append((run, ver))
        # full table: every row
        full.append(f"\n## {run}\n")
        full.append("| n_max | config | bits/pt | residual | accuracy | one-sided | two-sided | spurious | completeness | "
                    "missed | two-sided missed | samples |")
        full.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in sorted(rows, key=lambda r: (r["n_max"], r["rep"], r["tag"])):
            res = r["residual"]["mean"] if r["rep"] == "levelset" else r["height_err"]["mean"]
            o, t = r.get("one_sided") or {}, r.get("two_sided") or {}
            full.append(f"| {r['n_max']} | {r['tag']} | {r['bits_per_point']:.3f} | {res:.3f} | "
                        f"{r['accuracy']['mean']:.3f} | {fmt(o.get('accuracy'))} | {fmt(t.get('accuracy'))} | "
                        f"{100 * r['spurious_frac']:.2f}% | {r['completeness']:.3f} | {100 * r['missed_frac']:.2f}% | "
                        f"{100 * t.get('missed_frac', float('nan')):.2f}% | {r['samples']:,} |")
    hs, ls_ = [], []
    for ax in axs[0]:
        for h_, l_ in zip(*ax.get_legend_handles_labels()):
            if l_ not in ls_:
                hs.append(h_)
                ls_.append(l_)
    fig.legend(hs, ls_, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle("Level set (one token per leaf, no frame) vs height field (normal + token): accuracy vs bits per point",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0.13, 1, 0.97))
    fig.savefig(out / "levelset_rd.png")
    (out / "summary_table.md").write_text("\n".join(md) + "\n")
    (out / "all_rows.md").write_text("\n".join(full) + "\n")
    (out / "verdict.json").write_text(json.dumps(verdict, indent=1))
    print("\n".join(md))
    print(f"wrote {out / 'levelset_rd.png'}, {out / 'summary_table.md'}, {out / 'all_rows.md'}")


if __name__ == "__main__":
    main()
