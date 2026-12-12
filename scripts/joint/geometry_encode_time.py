#!/usr/bin/env python
"""Encoding time of Ariadne's level-set geometry tokens for one CFD surface item (6 Nov 2026, the 3D geometry of the
paper's Fig. 1 strip). It times the work that turns the stored points and normals into tokens, without reading them
from disk, as Table 1 times the fields (leaf tree, windows, GPU encoder):

  field model    orient the normals, the points' KD-tree and median spacing, the side-aware signed-distance model
                 (levelset_codec.Item with nearest_side=True, field_k=2, as token_search.py --cfd)
  leaf tree      the octree at n_max (build_patch_cache)
  coded field    the 3x3x3 carriers of every leaf, their signed distance divided by the leaves' length scale
  encoder graph  Coder.leaves: canonical carrier slots and the kNN leaf graph
  GPU encoder    one Coder.code call with a single query: the encoder and quantizer run on every leaf, the decoder only
                 on the query's few partition-of-unity pairs

One warm-up run, then the mean (and each run) of --repeats runs on the same GPU.

  python scripts/joint/geometry_encode_time.py --dataset drivaernet --item 85 --n-max 32 --out <json>
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="/path/to/work/ariadne/AE/Ariadne_public_fields_geo/ckpt_final.pt")
    ap.add_argument("--dataset", default="drivaernet")
    ap.add_argument("--item", type=int, default=85)
    ap.add_argument("--n-max", type=int, default=32)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    import torch
    from scipy.spatial import cKDTree
    from ariadne.joint.format import JointDataset
    from ariadne.joint.patch_cache import build_patch_cache
    from ariadne.joint.registry import load_registry
    LC = load_module("levelset_codec", HERE / "levelset_codec.py")
    LS, GC = LC.LS, LC.GC

    coder = GC.Coder(a.ckpt, "cuda")
    patch = load_registry()[a.dataset].get("patch") or {}
    bd, md, kn = patch.get("base_div", 8), patch.get("max_depth", 12), patch.get("knn", 12)
    ds = JointDataset(a.dataset)
    t = time.perf_counter()
    g = ds.geometry("test", a.item)
    P = np.asarray(g.points, np.float64)
    ext = float(g.extent)
    N0, _ = GC.source_normals(ds.name, a.item, P, "test")
    t_read = time.perf_counter() - t

    def once(tag):
        T = {}
        t = time.perf_counter()
        N = LC.orient(P, N0)
        tree = cKDTree(P)
        sbar = float(np.median(tree.query(P, 2, workers=-1)[0][:, 1]))
        field = LS.Field(P, N, sbar, tree, k=2, workers=-1, nearest_side=True, k_near=16)
        T["field_model"] = time.perf_counter() - t
        t = time.perf_counter()
        lc = build_patch_cache(P, (a.n_max,), bd, md, kn, key=f"enc_time_{a.dataset}_{a.item}_{tag}")[(a.n_max, 0)]
        T["leaf_tree"] = time.perf_counter() - t
        t = time.perf_counter()
        center, half = np.asarray(lc.center, np.float64), np.asarray(lc.half, np.float64)
        depth, L = np.asarray(lc.depth), len(lc.center)
        U = GC.lattice_offsets(3)
        K = len(U)
        car = (center[:, None, :] + half[:, None, None] * U[None]).reshape(-1, 3)
        own_c = np.repeat(np.arange(L), K)
        f, _ = field(car)
        sig = f / GC.length_scale(car, own_c, center, half, depth)
        T["coded_field"] = time.perf_counter() - t
        t = time.perf_counter()
        cells = SimpleNamespace(idx=np.arange(L * K), start=np.arange(L) * K, count=np.full(L, K, np.int64),
                                center=center, half=half)
        lv = coder.leaves(car, cells, depth, lc.edge_src, lc.dst(), K)
        T["encoder_graph"] = time.perf_counter() - t
        torch.cuda.synchronize()
        t = time.perf_counter()
        coder.code(lv, ext, [sig], car[:1], own_c[:1])
        torch.cuda.synchronize()
        T["gpu_encoder"] = time.perf_counter() - t
        T["total"] = float(sum(T.values()))
        T["leaves"], T["points"], T["sbar"] = int(L), int(len(P)), sbar
        return T

    warm = once("warm")
    runs = [once(f"r{r}") for r in range(a.repeats)]
    keys = ["field_model", "leaf_tree", "coded_field", "encoder_graph", "gpu_encoder", "total"]
    mean = {k: float(np.mean([r[k] for r in runs])) for k in keys}
    res = dict(dataset=a.dataset, item=a.item, n_max=a.n_max, gpu=torch.cuda.get_device_name(0),
               cpus=len(__import__("os").sched_getaffinity(0)), read_s=t_read, warmup=warm, runs=runs, mean=mean)
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
