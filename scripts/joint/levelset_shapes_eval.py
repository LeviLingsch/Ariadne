#!/usr/bin/env python
"""Signed level-set checkpoints on held-out geometry families (19 Oct 2026): the public shape corpus's test splits (ABC /
Thingi10K / GSO, registry_new_shapes.yaml) and DrivAerML test cars, with G-PCC on the same points.

Per item (a seeded random subset of each dataset's TEST split):
  shape corpus  the item is rotated by a uniformly random rotation (seeded by dataset + item; CAD faces would otherwise
                lie on octree leaf faces, and training rotated the corpus the same way); leaf trees are rebuilt on the
                rotated points with the dataset's patch parameters;
  DrivAerML     native orientation and the stored leaf caches; normals from geometry_codec.dense_pca_normals (the
                source file's normals do not match its points).
Each model (and the exact field) is decoded with levelset_codec.evaluate_item at every n_max (accuracy / completeness /
missed / two-sided leaves, bits per point = leaf tree + 23 per leaf). G-PCC: octree at --gpcc-depths, raw and with the
decoder-side MLS projection (heightfield_geometry.gpcc_mls); "strongest G-PCC" at a model's rate = the better of the
two per depth, log-log interpolated (None outside the depth range).

  JOINT_REGISTRY=ariadne/joint/registry_new_shapes.yaml python scripts/joint/levelset_shapes_eval.py \
      --runs abc:24,thingi10k:24,gso:24 --model cfd=$AE/Ariadne_lsft_sdn3_k2_symthin/ckpt_final.pt \
      --model mix=$AE/Ariadne_lsft_shapes_mix/ckpt_final.pt --field-k 2 --nearest-side --out $SCRATCH/.../corpus
Output: <out>/<dataset>_<item>.json per item (all rows), resumable (finished items are skipped).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

from ariadne.joint.format import JointDataset                                       # noqa: E402
from ariadne.joint.registry import load_registry                                    # noqa: E402


def load_module(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


LC = load_module("levelset_codec", HERE / "levelset_codec.py")
HG = load_module("heightfield_geometry", HERE / "heightfield_geometry.py")
GC = LC.GC
LS = LC.LS


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def rotate_item(it, R, nearest_side, field_k):
    it.P, it.N = it.P @ R.T, it.N @ R.T
    it.tree, it.lo = cKDTree(it.P), it.P.min(0)
    it.ext = float((it.P.max(0) - it.lo).max())
    it.field = LS.Field(it.P, it.N, it.sbar, it.tree, k=field_k, workers=-1, nearest_side=nearest_side,
                        k_near=max(16, 2 * field_k))


def at_rate(rows, bits):
    """strongest G-PCC accuracy at `bits` (log-log interpolation over depths; None outside)."""
    b = np.array([r["bits_per_point"] for r in rows])
    e = np.array([min(r["accuracy_raw"], r["accuracy"]) for r in rows])
    o = np.argsort(b)
    b, e = b[o], e[o]
    if len(b) < 2 or bits < b[0] or bits > b[-1]:
        return None
    return float(np.exp(np.interp(np.log(bits), np.log(b), np.log(e))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="abc:24,thingi10k:24,gso:24",
                    help="dataset:N (N seeded random test items) or dataset:=i;j (explicit test items)")
    ap.add_argument("--model", action="append", default=[], metavar="LABEL=CKPT")
    ap.add_argument("--field-k", type=int, default=2)
    ap.add_argument("--nearest-side", action="store_true")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--nmax", default="16,32,64")
    ap.add_argument("--no-exact", action="store_true")
    ap.add_argument("--gpcc-depths", default="", help="default: 5..10 (shape corpus), 8..11 (others)")
    ap.add_argument("--no-gpcc", action="store_true", help="skip G-PCC (e.g. per-model jobs; run it once with the exact)")
    ap.add_argument("--rotate", default="auto", choices=["auto", "yes", "no"],
                    help="auto = rotate the shape corpus (registry special.geometry_only), not the CFD items")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    from scipy.spatial.transform import Rotation
    from ariadne.joint.patch_cache import build_patch_cache
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    reg = load_registry()
    dev = a.device if torch.cuda.is_available() else "cpu"
    coders = []
    for m in a.model:
        lab, ck = m.split("=", 1)
        coders.append((lab, GC.Coder(ck, dev), ck))
        log(f"model {lab}: {ck} (step {coders[-1][1].step})")
    nmaxes = [int(x) for x in a.nmax.split(",") if x]
    for spec in a.runs.split(","):
        name, sel = spec.split(":", 1)
        ds = JointDataset(name)
        e = reg[name]
        patch = e.get("patch") or {}
        base_div = patch.get("base_div", 8)
        n_test = ds.n_items("test")
        if sel.startswith("="):
            items = [int(x) for x in sel[1:].split(";") if x]
        else:
            rng = np.random.default_rng([a.seed, zlib.crc32(name.encode())])
            items = sorted(rng.choice(n_test, min(int(sel), n_test), replace=False).tolist())
        shape = bool((e.get("special") or {}).get("geometry_only"))
        rot = a.rotate == "yes" or (a.rotate == "auto" and shape)
        depths = [int(x) for x in (a.gpcc_depths or ("5,6,7,8,9,10" if shape else "8,9,10,11")).split(",")]
        log(f"{name}: {len(items)} of {n_test} test items {items[:8]}{'...' if len(items) > 8 else ''}; rotate {rot}; "
            f"G-PCC depths {depths}")
        for i in items:
            f = out / f"{name}_{i}.json"
            if f.exists():
                continue
            t0 = time.time()
            it = LC.Item(ds, "test", int(i), base_div, nearest_side=a.nearest_side, field_k=a.field_k)
            R = None
            if rot:
                R = Rotation.random(random_state=zlib.crc32(f"{name}_{i}_{a.seed}".encode())).as_matrix()
                rotate_item(it, R, a.nearest_side, a.field_k)
            rows = []
            for nm in nmaxes:
                if rot:
                    lc = build_patch_cache(it.P, (nm,), patch.get("base_div", 8), patch.get("max_depth", 12),
                                           patch.get("knn", 12), key=f"eval_{name}_{i}")[(nm, 0)]
                else:
                    lc = ds.cache("test", int(i), nm, 0)
                _, _, own, two = LS.leaf_info(lc, it.N, len(it.P), 70.0)
                runs = ([] if a.no_exact else [("exact", None, None)]) + list(coders)
                for lab, cd, ck in runs:
                    row, _ = LC.evaluate_item(it, lc, "signed", a.k, cd, two[own])
                    row.update(label=lab, n_max=nm, ckpt=ck)
                    rows.append(row)
            gp = []
            for D in ([] if a.no_gpcc else depths):
                try:
                    gp.append(HG.gpcc_mls(it.P, it.N, it.sbar, it.lo, it.ext, D))
                except Exception as ex:                      # noqa: BLE001 (tmc3 on degenerate tiny items)
                    log(f"  G-PCC depth {D} failed: {str(ex)[:120]}")
            for r in rows:
                r["gpcc_accuracy_at_rate"] = at_rate(gp, r["bits_per_point"])
            res = dict(dataset=name, item=int(i), tag=ds.item("test", int(i))["tag"], n_points=int(len(it.P)),
                       sbar=it.sbar, extent=it.ext, rotated=rot, rotation=None if R is None else R.tolist(),
                       rows=rows, gpcc=gp, seconds=time.time() - t0)
            f.write_text(json.dumps(res, indent=1))
            msg = " | ".join(f"n{r['n_max']} {r['label']} {r['accuracy']['mean']:.3f}"
                             + (f"/G {r['gpcc_accuracy_at_rate']:.3f}" if r["gpcc_accuracy_at_rate"] else "")
                             for r in rows if r["n_max"] == 32)
            log(f"  {name} {i}: {len(it.P):,} pts, {time.time() - t0:.0f} s | {msg}")
    log("done")


if __name__ == "__main__":
    main()
