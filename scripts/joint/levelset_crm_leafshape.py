#!/usr/bin/env python
"""Shape of the coded field sigma = f / ell inside each leaf (CPU, 18 Oct 2026; levelset_crm diagnosis).

Per leaf of an item's n_max cache: least-squares fits of the 27 carrier values (k = 3) with an affine and a quadratic
polynomial in leaf coordinates; residual RMS / leaf std (non-planarity, non-smoothness), |grad| of the affine fit
(h / ell for a plane), offset of the zero set from the leaf centre (|c0| / |grad|, leaf units); joined with the
per-leaf relL1 of levelset_crm_diag.py's npz (variant 0) when --diag-npz is given.

  python scripts/joint/levelset_crm_leafshape.py --runs nasa_crm_22,superwing_507,drivaernet_76 --nmax 16 \
      --nearest-side --diag-dir $SCRATCH/ariadne/levelset_crm/diag --label sdn3 --out $SCRATCH/ariadne/levelset_crm/analysis
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from ariadne.joint.format import JointDataset                                       # noqa: E402
from ariadne.joint.registry import load_registry                                    # noqa: E402

spec = importlib.util.spec_from_file_location("levelset_codec", HERE / "levelset_codec.py")
LC = importlib.util.module_from_spec(spec); sys.modules["levelset_codec"] = LC; spec.loader.exec_module(LC)
GC = LC.GC


def design(U, deg):
    x, y, z = U.T
    cols = [np.ones_like(x), x, y, z]
    if deg == 2:
        cols += [x * x, y * y, z * z, x * y, x * z, y * z]
    return np.stack(cols, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="nasa_crm_22,superwing_507,drivaernet_76")
    ap.add_argument("--nmax", default="16")
    ap.add_argument("--nearest-side", action="store_true")
    ap.add_argument("--diag-dir", default="")
    ap.add_argument("--label", default="sdn3")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    reg = load_registry()
    U = GC.lattice_offsets(3)
    A1, A2 = design(U, 1), design(U, 2)
    P1, P2 = np.linalg.pinv(A1), np.linalg.pinv(A2)
    res = {}
    for run in a.runs.split(","):
        name, item = run.rsplit("_", 1)
        ds = JointDataset(name)
        it = LC.Item(ds, "test", int(item), (reg[name].get("patch") or {}).get("base_div", 8), workers=a.workers,
                     nearest_side=a.nearest_side)
        for nm in [int(x) for x in a.nmax.split(",")]:
            lc = ds.cache("test", int(item), nm, 0)
            fld = LC.AsField(it, lc, "signed", 3, None)
            L = len(fld.center)
            S = fld.sig.reshape(L, 27)
            sd = S.std(1) + 1e-12
            c1 = S @ P1.T
            c2 = S @ P2.T
            r1 = np.sqrt(((S - c1 @ A1.T) ** 2).mean(1)) / sd
            r2 = np.sqrt(((S - c2 @ A2.T) ** 2).mean(1)) / sd
            g = np.linalg.norm(c1[:, 1:], axis=1)
            off = np.abs(c1[:, 0]) / np.maximum(g, 1e-12)
            h = fld.half / it.sbar
            d = dict(h=h, r1=r1, r2=r2, grad=g, off=off)
            npz = Path(a.diag_dir) / f"{a.label}_{run}_n{nm}.npz" if a.diag_dir else None
            if npz and npz.exists():
                z = np.load(npz)
                d["rel"] = z["leaf_relnum_v0"] / np.maximum(z["leaf_relden_v0"], 1e-30)
                d["relnum"], d["relden"] = z["leaf_relnum_v0"], z["leaf_relden_v0"]
            np.savez_compressed(Path(a.out) / f"leafshape_{run}_n{nm}.npz", **d)
            q = lambda v: np.percentile(v, [10, 50, 90, 99]).round(3).tolist()
            out = dict(L=L, r_affine_q=q(r1), r_quad_q=q(r2), grad_q=q(g), off_q=q(off))
            hb = [0, 1, 2, 4, 8, 16, np.inf]
            rows = []
            for i in range(len(hb) - 1):
                m = (h >= hb[i]) & (h < hb[i + 1])
                if not m.any():
                    continue
                r = dict(bin=f"{hb[i]:g}-{hb[i+1]:g}", n=int(m.sum()), r_affine=float(np.median(r1[m])),
                         r_quad=float(np.median(r2[m])), grad=float(np.median(g[m])))
                if "rel" in d:
                    r["relL1"] = float(100 * d["relnum"][m].sum() / d["relden"][m].sum())
                rows.append(r)
            out["by_h"] = rows
            if "rel" in d:
                for nmq, key in (("r_affine", r1), ("r_quad", r2)):
                    qs = np.quantile(key, [0, .25, .5, .75, .9, 1.0])
                    out[f"relL1_by_{nmq}"] = [dict(range=f"{qs[i]:.3f}-{qs[i+1]:.3f}", relL1=float(
                        100 * d["relnum"][(key >= qs[i]) & (key <= qs[i + 1])].sum()
                        / d["relden"][(key >= qs[i]) & (key <= qs[i + 1])].sum())) for i in range(len(qs) - 1)]
            res[f"{run}_n{nm}"] = out
            print(run, nm, json.dumps(out, indent=None), flush=True)
    (Path(a.out) / "leafshape.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
