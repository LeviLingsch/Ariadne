#!/usr/bin/env python
"""Fine-tune SparsePCGC's dense models (sparsepcgc_torch.py, from the published weights) on the public geometry
training shapes (5 Nov 2026; the learned_pcc_baseline.py domain-shift arm).

Data: the TRAIN splits of the shape corpus (registry_new_shapes.yaml: abc / thingi10k / gso), each item's stored points
randomly rotated (the test items are randomly rotated too) and voxelised at depth D = D0 + k, D0 = round(log2(extent /
s)), s = the median nearest-neighbour spacing, k drawn from --rel (the depths SparsePCGC is run at near Ariadne's
rates) -- the voxel sets the codec sees at test time, which the ShapeNet-trained weights (dense 8-bit voxelised
surfaces) never saw at the sparse depths.
Objective = the authors' (SparsePCGC train/train.py, models/loss.py get_bce / get_bits): over 4 scales (the voxel set
floor-divided by 2^j), the occupancy BCE in bits summed over all candidates of every stage, divided by the number of
input voxels; the SLNE autoencoder adds the latents' bits (beta = 1: the total code length). Adam, weight decay 1e-4,
batch 1, --lr constant after a 200-step warm-up. One model per run (--model dense | dense_1stage | dense_slne).
Every --val-every steps: the ideal lossless code length (bits per voxel) of --val-items fixed validation items at every
--rel depth, for the current weights (the step-0 row is the pretrained model).

-> <out>/<model>/epoch_last.pth ({'model': state_dict}, the published layout) + <out>/<model>/log.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_points(names, split, max_items, seed):
    from ariadne.joint.format import JointDataset
    out = []
    for name in names:
        ds = JointDataset(name)
        n = ds.n_items(split)
        idx = np.random.default_rng([seed, zlib.crc32(name.encode())]).permutation(n)[:max_items]
        for i in sorted(idx.tolist()):
            P = np.asarray(ds.geometry(split, int(i)).points, np.float64)
            if len(P) >= 64:
                out.append((name, int(i), P))
        log(f"{name} {split}: {len(idx)} of {n} items loaded")
    return out


def voxelise(P, k, rng, rotate=True):
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation
    if rotate:
        P = P @ Rotation.random(random_state=rng).as_matrix().T
    s = float(np.median(cKDTree(P).query(P, 2)[0][:, 1]))
    lo = P.min(0)
    ext = float((P.max(0) - lo).max())
    D0 = int(round(np.log2(ext / s)))
    D = D0 + k
    cell = ext / (1 << D)
    return np.unique(np.clip(np.floor((P - lo) / cell).astype(np.int64), 0, (1 << D) - 1), axis=0).astype(np.int32), D


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpts", required=True, help="the published models (ckpts/dense, dense_1stage, dense_slne)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True, choices=["dense", "dense_1stage", "dense_slne"])
    ap.add_argument("--datasets", default="abc,thingi10k,gso")
    ap.add_argument("--max-items", type=int, default=3000, help="training items per dataset")
    ap.add_argument("--val-items", type=int, default=12, help="validation items per dataset (val split)")
    ap.add_argument("--rel", default="-2,-1,0,1", help="voxelisation depths relative to D0")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--scales", type=int, default=4)
    ap.add_argument("--beta", type=float, default=1.0, help="dense_slne: weight of the latent bits")
    ap.add_argument("--max-voxels", type=int, default=200000)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    import minkowski_shim as ME
    import sparsepcgc_torch as SP
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    stage, enc = {"dense": (8, "pooling"), "dense_1stage": (1, "pooling"), "dense_slne": (1, "ae")}[a.model]
    model = SP.PCCModel(stage=stage, enc_type=enc).to(dev)
    model.load_state_dict(torch.load(f"{a.ckpts}/{a.model}/epoch_last.pth", map_location=dev, weights_only=True)["model"])
    names = [x for x in a.datasets.split(",") if x]
    rels = [int(x) for x in a.rel.split(",") if x]
    train = load_points(names, "train", a.max_items, a.seed)
    val = load_points(names, "val", a.val_items, a.seed + 1)
    val_sets = [(n, i, k, *voxelise(P, k, np.random.default_rng([a.seed, i, k + 10]))) for n, i, P in val for k in rels]
    bce = torch.nn.BCEWithLogitsLoss(reduction="sum")

    def loss_of(Q, training=True):
        """the authors' objective in bits per input voxel (+ the latents' bits for SLNE)"""
        gt = SP.sparse(Q, dev)
        total, n0 = 0.0, len(gt)
        for j in range(a.scales):
            x = gt if j == 0 else SP.sparse(np.unique(Q >> j, axis=0), dev)
            if len(x) < 2:
                break
            if enc == "pooling":
                cls = model.upsampler(model.downsampler(x), x)
            else:
                x_low, lik = model.downsampler(x)
                cls = model.upsampler(x_low, x)
                total = total + a.beta * (-torch.log2(lik).sum())
            for c in cls:
                total = total + bce(c.F.squeeze(-1), SP.isin(c.C, x.C).float()) / math.log(2)
        return total / n0

    opt = torch.optim.Adam(model.parameters(), lr=a.lr, betas=(0.9, 0.999), weight_decay=1e-4)
    out = Path(a.out) / a.model
    out.mkdir(parents=True, exist_ok=True)
    hist = dict(args=vars(a), train_items=len(train), val=[], train=[])

    def validate(step):
        model.eval()
        with torch.no_grad():
            res = {}
            for k in rels:
                v = [float(loss_of(Q)) for n, i, kk, Q, D in val_sets if kk == k]
                res[k] = float(np.mean(v))
        model.train()
        hist["val"].append(dict(step=step, bits_per_voxel=res))
        log(f"step {step}: validation bits per voxel " + " ".join(f"D0{k:+d}: {v:.4f}" for k, v in res.items()))

    validate(0)
    model.train()
    t0, run = time.time(), []
    for step in range(1, a.steps + 1):
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1.0, step / 200)
        n, i, P = train[rng.integers(len(train))]
        Q, D = voxelise(P, int(rng.choice(rels)), rng)
        if not 64 <= len(Q) <= a.max_voxels:
            continue
        loss = loss_of(Q)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        run.append(float(loss.detach()))
        if step % 100 == 0:
            hist["train"].append(dict(step=step, loss=float(np.mean(run)), sec=time.time() - t0))
            log(f"step {step}: train bits/voxel {np.mean(run):.4f} ({time.time() - t0:.0f} s)")
            run = []
        if step % a.val_every == 0 or step == a.steps:
            validate(step)
            torch.save({"model": model.state_dict()}, out / "epoch_last.pth")
            (out / "log.json").write_text(json.dumps(hist, indent=1))
    log("done")


if __name__ == "__main__":
    main()
