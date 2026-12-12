#!/usr/bin/env python3
"""Table 1 whole-sample rows (user, 3 Dec 2026): under the row of every dataset the paper scores on 262,144-point
subsets, one more row with the same models on WHOLE native test samples (scripts/joint/full_volume.py batch; write-up
renders/full_volume_samples/README.md section 8). The rows stay outside the footer statistics.

Row: '\\quad whole samples[, N items]$^{\\S}$ & <compression> & <Ariadne> & -- & n.r. & <fine-tuned> & n.r. & n.r. & --'
  compression   32 / (23 bits x leaves / nodes) of the whole samples (no entropy coding, as the column above it)
  Ariadne       the pre-trained model, pooled over the batch's items (full test split for the small sets, 10 of the
                right group's 16 items for the large ones)
  fine-tuned    the per-dataset fine-tune (AE/ft_ariadne_<ds>/ckpt_best.pt) on the right group's items (16; large sets
                the same 10 items)
  Phaedra / NeurComp '--' as on every point-cloud row; SP, optimized tokens, SIREN 'n.r.' (not run at this size).
The JSON is full_volume.py batch-report's output with the keys '<ds>' (pre-trained) and '<ds> [ft]' (fine-tuned).

  python scripts/joint/whole_sample_rows.py --report <report.json> [--table report/paper/tables/main_combined.tex]
         [--out <file> | --in-place]
Idempotent: rows carrying MARK are removed before the new ones are inserted. main_table_paper.py --whole-rows <json>
(opt-in) applies the same insertion after it writes the table.
"""
import argparse
import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ROWS = [("drivaerml_surf", "DrivAerML surface$^{*}$"), ("emmi_wing_vol", "Emmi-Wing volume"),
        ("superwing_vol", "SuperWing volume"), ("drivaerml_vol", "DrivAerML volume$^{*}$"),
        ("hiliftaeroml_surf", "HiLiftAeroML surface"), ("hiliftaeroml_vol", "HiLiftAeroML volume")]
MARK = "% whole-sample row (scripts/joint/whole_sample_rows.py)"


def fmt_err(x):
    """paper_tables.fmt / tabmain_combined.fmt_err: 3 decimals below 1, 2 below 10, 1 above."""
    if x is None or not math.isfinite(x):
        return "--"
    nd = 3 if x < 1 else (2 if x < 10 else 1)
    return f"{x:.{nd}f}"


def row_cells(rep, ds):
    """-> (label suffix, compression, Ariadne, fine-tuned) or None when the dataset has no batch results."""
    base, ft = rep.get(ds), rep.get(f"{ds} [ft]")
    if not base:
        return None
    n, n_all = base["n_items"], base["n_paper_items"]
    items = "" if n == n_all else f", {n} items"
    comp = f"{base['bits']['whole_compression_vs_fp32']:.0f}$\\times$"
    return items, comp, fmt_err(base["whole"]["mean"]), fmt_err(ft["whole"]["mean"]) if ft else r"\pend"


def apply(table_text, rep):
    """Table text -> the text with one whole-sample row under each listed dataset that has results."""
    lines = [ln for ln in table_text.split("\n") if MARK not in ln]
    out, done = [], []
    for ln in lines:
        out.append(ln)
        for ds, label in ROWS:
            if ln.startswith(label + " & "):
                c = row_cells(rep, ds)
                if c:
                    items, comp, a, f = c
                    out.append(rf"\quad\emph{{whole samples{items}}}$^{{\S}}$ & {comp} & {a} & -- & n.r. & {f} & "
                               rf"n.r. & n.r. & -- \\ {MARK}")
                    done.append(ds)
    return "\n".join(out), done


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", required=True, help="full_volume.py batch-report JSON")
    ap.add_argument("--table", default=str(REPO / "report/paper/tables/main_combined.tex"))
    ap.add_argument("--out", default=str(REPO / "renders/full_volume_samples/main_combined_whole.tex"))
    ap.add_argument("--in-place", action="store_true", help="write into --table")
    a = ap.parse_args()
    rep = json.loads(Path(a.report).read_text())
    text, done = apply(Path(a.table).read_text(), rep)
    dst = Path(a.table) if a.in_place else Path(a.out)
    dst.write_text(text)
    print(f"whole-sample rows for {done} -> {dst}")


if __name__ == "__main__":
    main()
