"""
One-shot helper: compute per-field means/stds on the CEU_3D file and dump
them to stdout as YAML you can paste into `data_3d_curved_riemann.yaml`.

Usage:
    python scripts/compute_field_stats.py \
        --path /path/to/raw_data/synthetic/CEU_3D_CurvedRiemann.nc \
        --n_samples 64
"""
import argparse
import sys
from pathlib import Path

# Make `ariadne` importable
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ariadne.dataloader.dataloader import estimate_field_stats, DEFAULT_FIELDS


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--path", default="/path/to/raw_data/synthetic/CEU_3D_CurvedRiemann.nc")
    p.add_argument("--n_samples", type=int, default=32)
    p.add_argument("--fields", nargs="+", default=list(DEFAULT_FIELDS))
    args = p.parse_args()

    means, stds = estimate_field_stats(args.path, fields=args.fields, n_samples=args.n_samples)
    print("means:")
    for k, v in means.items():
        print(f"  {k}: {v:.8f}")
    print("stds:")
    for k, v in stds.items():
        print(f"  {k}: {v:.8f}")


if __name__ == "__main__":
    main()
