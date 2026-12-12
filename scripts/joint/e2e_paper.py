#!/usr/bin/env python
"""The end-to-end compression numbers of the Ariadne paper (5 Nov 2026): CFD surface samples stored entirely as Ariadne
tokens (level-set geometry tokens + field tokens + side information) against fp32 coordinates and fields.

Reads renders/end_to_end_compression/summary.json (scripts/joint/end_to_end_compression.py report); the paper table is
that report's table.tex, copied verbatim. Leaf 32 is the geometry leaf size whose octree is also the field tree.

  macros(path)  -> {name: value} for paper/numbers.tex (scripts/joint/paper_tables.py --e2e)

  python scripts/joint/e2e_paper.py [--summary renders/end_to_end_compression/summary.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ORDER = ("superwing", "drivaernet", "nasa_crm")


def f1(x):
    return f"{x:.1f}"


def f0(x):
    return f"{x:.0f}"


def rng(name, vals, fmt):
    return {f"{name}Min": fmt(min(vals)), f"{name}Max": fmt(max(vals))}


def macros(path):
    D = json.loads(Path(path).read_text())["datasets"]
    H = {n: D[n]["headline"] for n in ORDER}
    e32 = {n: H[n]["leaf32 encoder"] for n in ORDER}
    o32 = {n: H[n]["leaf32 optimised"] for n in ORDER}
    enc = [H[n][f"leaf{L} encoder"] for n in ORDER for L in (16, 32, 64)]
    raw = {n: e32[n]["bits_per_point"] * e32[n]["ratio"] for n in ORDER}
    ref = {n: D[n]["references"] for n in ORDER}

    def at_p(n, variant):                       # stored-point field error of a field-part variant at geometry leaf 32
        rs = [r for r in D[n]["rows"] if r["variant"] == variant and r["n_geo"] == 32 and r["geo"] == "enc"
              and r["field"] == "quant" and r["n_field"] == 32]
        return rs[0]["fields"]["at_P"] if rs else None

    M = {"EeItems": sum(D[n]["n_items"] for n in ORDER)}
    M.update(rng("EeBits", [e32[n]["bits_per_point"] for n in ORDER], f1))
    M.update(rng("EeRatio", [e32[n]["ratio"] for n in ORDER], f0))
    M.update(rng("EeRatioEc", [e32[n]["ratio_ec"] for n in ORDER], f0))
    M.update(rng("EeRatioAll", [r["ratio"] for r in enc], f0))
    M.update(rng("EeRatioAllEc", [r["ratio_ec"] for r in enc], f0))
    M.update(rng("EeSaved", [r["saved_percent"] for r in enc], f1))
    M.update(rng("EeBitsAll", [r["bits_per_point"] for r in enc], f1))
    M.update(rng("EePointsRatio", [raw[n] / ref[n]["fp32_coords_plus_tokens"] for n in ORDER], f1))
    M.update(rng("EeFieldShare", [100 * e32[n]["field_bits"] / e32[n]["bits_per_point"] for n in ORDER], f0))
    M.update(rng("EeGeoShare", [100 * e32[n]["geometry_bits"] / e32[n]["bits_per_point"] for n in ORDER], f0))
    M.update(rng("EeSideShare", [100 * e32[n]["side_bits"] / e32[n]["bits_per_point"] for n in ORDER], f0))
    M.update(rng("EeSideBits", [e32[n]["side_bits"] for n in ORDER], lambda x: f"{x:.2f}"))
    M.update(rng("EeGeoBits", [e32[n]["geometry_bits"] for n in ORDER], f1))
    M.update(rng("EeCodecFactor", [e32[n]["codec_bits_same_acc"] / e32[n]["geometry_bits"] for n in ORDER], f1))
    M.update(rng("EeCodecRatio", [raw[n] / (e32[n]["codec_bits_same_acc"] + e32[n]["field_bits"]) for n in ORDER], f0))
    M.update(rng("EeErrDecoded", [e32[n]["field_err_decoded_lin"] for n in ORDER], f1))
    M.update(rng("EeErrTrue", [e32[n]["field_err_true_surface"] for n in ORDER], f1))
    M.update(rng("EeErrArea", [e32[n]["field_err_stored_area_weighted"] for n in ORDER], f1))
    M.update(rng("EeErrStored", [e32[n]["field_err_stored"] for n in ORDER], f1))
    M.update(rng("EeGeoCost", [100 * (e32[n]["field_err_decoded_lin"] / e32[n]["field_err_true_surface"] - 1)
                               for n in ORDER], f0))
    M.update(rng("EeOptDecoded", [100 * (1 - o32[n]["field_err_decoded_lin"] / e32[n]["field_err_decoded_lin"])
                                  for n in ORDER], f0))
    M.update(rng("EeOptStored", [100 * (1 - o32[n]["field_err_stored"] / e32[n]["field_err_stored"]) for n in ORDER], f0))
    M.update(rng("EeFloor", [e32[n]["nn_floor"] for n in ORDER], f1))
    t0 = {n: at_p(n, "T0") for n in ORDER}
    t = {n: at_p(n, "T") for n in ORDER}
    if all(t0.values()) and all(t.values()):
        M["EeNoCountsSW"] = f1(t0["superwing"] / t["superwing"])
        M["EeNoCountsCRM"] = f1(t0["nasa_crm"] / t["nasa_crm"])
        M["EeNoCountsDN"] = f0(100 * (t0["drivaernet"] / t["drivaernet"] - 1))
    return M


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", default=str(REPO / "renders" / "end_to_end_compression" / "summary.json"))
    a = ap.parse_args()
    for k, v in macros(a.summary).items():
        print(f"{k:22s} {v}")


if __name__ == "__main__":
    main()
