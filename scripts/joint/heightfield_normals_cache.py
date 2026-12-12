#!/usr/bin/env python
"""Source-mesh normals of whole splits in one compact file each, for the height-field fine-tune of Ariadne
(scripts/joint/train_heightfield_ft.py): the patch frames need the source normals of every training item, and the source
files are large (DrivAerNet++ about 425 MB per item), so they are read once here and staged to node-local disk with the
joint shards.

Per (dataset, split): <out>/<dataset>_<split>_normals.npy (M, 3) float16 unit normals in the joint point order (checked
against the joint item's points, as geometry_codec.source_normals does) and <out>/<dataset>_<split>_ptr.npy (n + 1,)
int64 point offsets per item.

  python scripts/joint/heightfield_normals_cache.py --datasets superwing,drivaernet --splits train,val \
      --out $SCRATCH/ariadne/heightfield_ariadne/normals --workers 16
"""
from __future__ import annotations

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

from ariadne.joint.format import JointDataset                                       # noqa: E402
from ariadne.joint.registry import load_registry                                    # noqa: E402

_DS = {}


def keys(dataset):
    g = "geometry/surface_points_"
    if dataset in ("superwing", "drivaernet", "shift_pump"):
        return [g + "normals_x", g + "normals_y", g + "normals_z"], [g + "x", g + "y", g + "z"]
    raise SystemExit(f"no source normals known for {dataset}")


def one(args):
    """(dataset, split, item, root) -> (item, float16 normals)."""
    import h5py
    name, split, i, root = args
    if name not in _DS:
        e = load_registry()[name]
        _DS[name] = (JointDataset(name, root=root), Path(e["source"]), (e.get("special") or {}).get("normals_fields"))
    ds, src, nf = _DS[name]
    if nf:
        # opt-in (shape corpus, 19 Oct 2026; registry_new_shapes.yaml): normals are point fields of the item
        N = np.asarray(ds.item(split, i)["values"], np.float64)[:, [ds.fields.index(f) for f in nf]]
        N /= np.linalg.norm(N, axis=1, keepdims=True)
        return i, N.astype(np.float16)
    h, j = ds.locate(split, i)
    tag = h["tag"][j].decode().rstrip("\x00")
    P = np.asarray(ds.geometry(split, i).points, np.float64)
    kn, kp = keys(name)
    with h5py.File(src / f"{tag}.h5", "r") as f:
        N = np.stack([f[k][:] for k in kn], 1).astype(np.float64)
        Q = np.stack([f[k][:] for k in kp], 1).astype(np.float64)
    if Q.shape != P.shape or not np.allclose(Q, P, atol=1e-6 * float(np.ptp(P, 0).max())):
        raise RuntimeError(f"{name} {split} {i} ({tag}): source points differ from the joint item")
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    return i, N.astype(np.float16)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", default="superwing,drivaernet")
    ap.add_argument("--splits", default="train,val")
    ap.add_argument("--root", default=None, help="joint root (default $JOINT_ROOT or $SCRATCH/ariadne/joint_cache)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in a.datasets.split(","):
        for split in a.splits.split(","):
            n = JointDataset(name, root=a.root).n_items(split)
            t0 = time.time()
            res = [None] * n
            with Pool(a.workers) as pool:
                for k, (i, N) in enumerate(pool.imap_unordered(one, [(name, split, i, a.root) for i in range(n)],
                                                               chunksize=4)):
                    res[i] = N
                    if (k + 1) % 500 == 0:
                        print(f"{time.strftime('%H:%M:%S')} {name} {split}: {k + 1}/{n} ({time.time() - t0:.0f} s)",
                              flush=True)
            ptr = np.concatenate([[0], np.cumsum([len(x) for x in res])]).astype(np.int64)
            tmp = out / f".{name}_{split}_normals.npy"
            np.save(tmp, np.concatenate(res))
            tmp.rename(out / f"{name}_{split}_normals.npy")
            np.save(out / f"{name}_{split}_ptr.npy", ptr)
            print(f"{time.strftime('%H:%M:%S')} {name} {split}: {n} items, {ptr[-1]:,} points -> "
                  f"{out / f'{name}_{split}_normals.npy'} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
