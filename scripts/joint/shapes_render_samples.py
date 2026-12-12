#!/usr/bin/env python
"""Example items of the public shape corpus (19 Oct 2026): per dataset one item per sampling mode (iso / aniso /
adapt), points coloured by their outward normal (RGB = (n + 1) / 2), and below each a close-up (the points within a
small ball, projected onto their mean tangent plane) showing the local spacing pattern.

  JOINT_REGISTRY=ariadne/joint/registry_new_shapes.yaml python scripts/joint/shapes_render_samples.py \
      --datasets abc,thingi10k,gso --out renders/shapes_corpus/samples.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

from ariadne.joint.format import JointDataset                                       # noqa: E402

NAME = {"abc": "ABC", "thingi10k": "Thingi10K", "gso": "GSO"}


def pick(ds, split, mode, level, rng, tries=400):
    n = ds.n_items(split)
    for i in rng.permutation(n)[:tries]:
        t = ds.item(split, int(i))["tag"]
        if f"_{mode}_" in t and t.endswith(f"_L{level}"):
            return int(i)
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", default="abc,thingi10k,gso")
    ap.add_argument("--split", default="val")
    ap.add_argument("--level", type=int, default=64)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = a.datasets.split(",")
    modes = ["iso", "aniso", "adapt"]
    fig = plt.figure(figsize=(5.0 * len(modes) * 2 / 2, 5.2 * len(names)), dpi=120)
    rng = np.random.default_rng(a.seed)
    for r, name in enumerate(names):
        ds = JointDataset(name)
        nf = ds.fields
        for c, mode in enumerate(modes):
            i = pick(ds, a.split, mode, a.level, rng)
            if i is None:
                continue
            it, g = ds.item(a.split, i), ds.geometry(a.split, i)
            P = np.asarray(g.points, np.float64)
            N = np.asarray(it["values"], np.float64)[:, [nf.index(f) for f in ("nx", "ny", "nz")]]
            N /= np.linalg.norm(N, axis=1, keepdims=True)
            ax = fig.add_subplot(len(names) * 2, len(modes), (2 * r) * len(modes) + c + 1, projection="3d")
            sub = rng.choice(len(P), min(len(P), 25000), replace=False)
            ax.scatter(P[sub, 0], P[sub, 1], P[sub, 2], s=0.4, c=np.clip((N[sub] + 1) / 2, 0, 1), linewidths=0)
            ax.set_box_aspect(np.ptp(P, 0) + 1e-3)
            ax.set_axis_off()
            ax.set_title(f"{NAME.get(name, name)} {a.split} {i}: {it['tag']} ({len(P):,} pts)", fontsize=8)
            # close-up: the 600 nearest points of a random point, in their tangent plane
            from scipy.spatial import cKDTree
            tr = cKDTree(P)
            j = int(rng.integers(len(P)))
            _, nb = tr.query(P[j], 600)
            Q = P[nb] - P[nb].mean(0)
            U = np.linalg.svd(Q, full_matrices=False)[2]
            xy = Q @ U[:2].T
            ax2 = fig.add_subplot(len(names) * 2, len(modes), (2 * r + 1) * len(modes) + c + 1)
            ax2.scatter(xy[:, 0], xy[:, 1], s=3, c=np.clip((N[nb] + 1) / 2, 0, 1))
            ax2.set_aspect("equal")
            ax2.set_xticks([]); ax2.set_yticks([])
            ax2.set_title("600 nearest points of a random point, tangent-plane view", fontsize=7)
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
