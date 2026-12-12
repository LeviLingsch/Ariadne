#!/usr/bin/env python
"""Appendix table of the token operator study (29-30 Oct 2026; study code /path/to/home/token_operator_study):
the same small operator trained on each representation with three training seeds, relative L1 (%) against the
simulation as mean +- standard deviation over the seeds, at lead 0->14 and over all pairs of frames (rubber: static,
the 7,058-sample runs at 60k steps), token models decoded by argmax and by the expected latent (soft_eval.py "all"),
with the floor in brackets: decode(the representation of the target) vs the simulation.

Reads <runs>/<problem>_<arm>[_tag][_s1|_s2]/{eval,eval_soft_all}/summary.json -> <report>/paper/tables/operator_study.tex.

  python scripts/joint/operator_study_table.py [--root /path/to/scratch/token_operator_study] [--report report]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
PROBLEMS = [("riemann2d", "", "RiemannCurved"), ("ieu2d_gauss", "", r"IEU Gauss$^{\ddagger}$"),   # IEU: encoder arms only
            ("awa2d_layer", "", "Acoustic, layered"),
            ("awa2d_csin", "", "Acoustic, disk"), ("olbc_sqh_rubber", "_all60k", r"Rubber$^{\dagger}$")]
SEEDS = ("", "_s1", "_s2")                         # seed 0 = the original runs; seeds 1 and 2 (slurm/launch_seeds.sh)
BLOCKS = [("0-14", r"lead $0\to14$ (rubber: static)"), ("all", "all pairs of frames")]
ROWS = [("ariadne_quant", "eval", "encoder tokens", "argmax"),
        ("ariadne_quant", "eval_soft_all", "", "expected latent"),
        ("ariadne_qopt", "eval", "optimized tokens", "argmax"),
        ("ariadne_qopt", "eval_soft_all", "", "expected latent"),
        ("ariadne_cont", "eval", "encoder continuous", "--"),
        ("ariadne_copt", "eval", "optimized continuous", "--"),
        ("phaedra", "eval", "Phaedra tokens", "argmax"),
        ("phaedra", "eval_soft_all", "", "expected latent")]


def nd(x):
    return 1 if x >= 10 else 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/path/to/scratch/token_operator_study")
    ap.add_argument("--report", default=str(REPO / "report"))
    a = ap.parse_args()
    root = Path(a.root)

    def cell(problem, tag, arm, sub, block):
        """-> (mean, sd, floor) over the seeds that exist, or None; the static rubber only in the first block."""
        if tag and block != "0-14":
            return None
        s = "all" if tag else block
        base = root / "rubber_all" / "runs" if tag else root / "runs"
        v, fl = [], None
        for seed in SEEDS:
            f = base / f"{problem}_{arm}{tag}{seed}" / sub / "summary.json"
            if f.exists():
                d = json.loads(f.read_text())["sets"][s]
                v.append(100 * d["relL1_sim"]["mean"])
                fl = 100 * d["floor_relL1"]["mean"] if fl is None else fl     # the floor does not depend on the seed
        if not v:
            return None
        return float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else None, fl

    L = [r"\begin{tabular}{@{}ll" + "r" * len(PROBLEMS) + "@{}}", r"\toprule",
         "representation & decoding & " + " & ".join(p[2] for p in PROBLEMS) + r" \\"]
    for block, head in BLOCKS:
        vals = {(r, p): cell(p[0], p[1], r[0], r[1], block) for r in ROWS for p in PROBLEMS}
        best = {p: min((v[0] for (r, q), v in vals.items() if q == p and v is not None), default=None)
                for p in PROBLEMS}
        best = {p: None if b is None else f"{b:.{nd(b)}f}" for p, b in best.items()}   # ties at the printed precision
        L += [r"\midrule", r"\multicolumn{" + str(2 + len(PROBLEMS)) + r"}{@{}l}{\emph{" + head + r"}} \\"]
        for r in ROWS:
            cells = []
            for p in PROBLEMS:
                v = vals[(r, p)]
                if v is None:
                    cells.append("" if p[1] and block != "0-14" else "--")
                    continue
                m, sd, fl = v
                k = nd(m)
                s = f"{m:.{k}f}" + ("" if sd is None else f" $\\pm$ {sd:.{k}f}")
                s = rf"\textbf{{{s}}}" if f"{m:.{k}f}" == best[p] else s
                if r[1] == "eval" and block == "0-14":    # the floor belongs to the representation, not to the decoding
                    s += f" ({fl:.{nd(fl)}f})"
                cells.append(s)
            L.append(f"{r[2]} & {r[3]} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    out = Path(a.report) / "paper" / "tables" / "operator_study.tex"
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print("wrote", out)


if __name__ == "__main__":
    main()
