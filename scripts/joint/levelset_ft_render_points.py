#!/usr/bin/env python
"""Results dirs for geometry_surface_render.py: the best level-set model vs the height-field fine-tune (19 Oct 2026).

Columns (one results dir each, tag LS32):
  ls   Ariadne_lsft_sdn3_k2_symthin, signed level set, 32-point leaves (levelset_codec.py --nearest-side --field-k 2
       --save-npz 32; DrivAerNet++ from the curvature study's decode, NASA CRM from render decode job 17500671);
  hf   the height-field fine-tune, 64-point patches (levelset_curvature.py's hf_ft_n64 decode), about the same bits.
Points are uniformly subsampled to at most --max-points (as levelset_render_points.py). Rows carry the eval's
accuracy (source normals, samples within 3 spacings) as accuracy_D2; the height-field row is tagged rep
"heightfield_ft" so the level-set header does not ask for its patch count.

  python scripts/joint/levelset_ft_render_points.py --runs drivaernet_76,nasa_crm_22
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

S = Path(os.environ.get("SCRATCH", "/path/to/scratch")) / "ariadne"
LABEL = "ft_sdn3_k2_symthin"


def ls_points(run):
    p = S / "levelset_ft/render_pts/raw" / f"{LABEL}_signed_{run}_n32.npz"
    return p if p.exists() else S / "levelset_curvature" / run / "points/ls_ft_k2_symthin_n32.npz"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="drivaernet_76,nasa_crm_22")
    ap.add_argument("--out", default=str(S / "levelset_ft/render_pts"))
    ap.add_argument("--max-points", type=int, default=2_000_000)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    for run in a.runs.split(","):
        ev = json.loads((S / "levelset_ft/eval" / f"{LABEL}_signed_{run}.json").read_text())
        lr = next(r for r in ev["rows"] if r["n_max"] == 32)
        hr = json.loads((S / "levelset_curvature" / run / "rows.json").read_text())["hf_ft_n64"]
        acc = lambda r: r["accuracy"]["mean"] if isinstance(r["accuracy"], dict) else r["accuracy"]   # noqa: E731
        cols = {
            "ls": (ls_points(run), dict(rep="levelset", codec="level set, signed (Ariadne_lsft_sdn3_k2_symthin)",
                                        n_max=32, leaves=lr["leaves"], bits_per_point=lr["bits_per_point"],
                                        accuracy=acc(lr), spurious_frac=lr["spurious_frac"], samples=lr["samples"])),
            "hf": (S / "levelset_curvature" / run / "points/hf_ft_n64.npz",
                   dict(rep="heightfield_ft", codec="height field fine-tune", n_max=64,
                        bits_per_point=hr["bits_per_point"], accuracy=acc(hr), spurious_frac=hr["spurious_frac"],
                        samples=hr["samples"])),
        }
        for name, (src, row) in cols.items():
            X = np.load(src)["X"]
            if len(X) > a.max_points:
                X = X[np.sort(rng.choice(len(X), a.max_points, replace=False))]
            d = Path(a.out) / name
            d.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(d / f"{run}_LS32.npz", X=X.astype(np.float32))
            row.update(tag="LS32", accuracy_D2={"mean": row["accuracy"]}, saved_points=int(len(X)), source=str(src))
            (d / f"{run}.json").write_text(json.dumps(dict(run=run, rows=[row]), indent=1))
            print(f"{run} {name}: {row['bits_per_point']:.2f} b/pt, accuracy {row['accuracy']:.3f}, spurious "
                  f"{100 * row['spurious_frac']:.1f}%, saved {len(X):,} of {row['samples']:,} from {src}", flush=True)


if __name__ == "__main__":
    main()
