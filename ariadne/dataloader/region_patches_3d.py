"""3D grid leaves for the context decoder (model/patch_context_decoder.py): p^3 voxel blocks.

region_patches.py builds 2D grid windows (grid_leaves); its geometry primitives are written for
any dimension and are reused here unchanged:
  knn_edges   cKDTree over the (L, 3) centres, ties at the k-th distance included, offsets
              rel = (c_j - c_i) / h_i already 3-vectors (the _pad3 is a no-op). On the interior of
              a cubic leaf lattice k = 12 selects the 6 face + 12 edge neighbours (distances 1 and
              sqrt 2 leaf spacings; the 12th distance is sqrt 2, a tie of 12), i.e. degree 18.
  pou_pairs   one L-inf ball query per tree level (one level here), u = (q - c_j) / h_j (P, 3).
  leaves_geometry / with_values / collate   dimension-free.
scripts/zeroshot_direct3d.py geomcheck verifies both against brute force on the 32^3 lattice.

Conventions (identical to scripts/eval_patch_gnn_ae.py carve / assemble and
synthetic_fields.grid_cell_centers):
  volume (D, H, W) = axes (x, y, z) of the IEU / CEU 3D files; voxel (i, j, k) sits at
  ((i0 + i + 0.5) dx, (j0 + j + 0.5) dx, (k0 + k + 0.5) dx) (cubic cells), its flat row is
  (i H + j) W + k (C order).
  leaf b = (bi nJ + bj) nK + bk (C order over the leaf grid), slot s = (a p + b') p + c (C order
  over the voxel inside the leaf), i.e. exactly
      vol.reshape(nI, p, nJ, p, nK, p).transpose(0, 2, 4, 1, 3, 5).reshape(-1, p ** 3)
  and slot s has canonical position grid_cell_centers(p)[s] = -1 + (2 (a, b', c) + 1) / p, which
  equals the voxel's PoU coordinate u = (x - c_b) / h_b in its own leaf (h = p dx / 2).

Frame. The context decoder's only absolute-scale input is the leaf log half-size (edge features
and PoU coordinates are ratios of h). The RiemannCurved model was trained on 4x4-pixel leaves of
a 128^2 field in the unit square: h_train = 4 / 128 / 2 = 1/64. dx_for(p) picks the voxel size
that gives the same h for p^3 leaves (p = 2 -> dx = 1/64, i.e. a 64^3 volume in the unit cube).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ariadne.dataloader.region_patches import leaves_geometry

H_TRAIN_RIEMANN = 4.0 / 128.0 / 2.0      # leaf half-size the Riemann context decoder was trained with


def dx_for(p, h=H_TRAIN_RIEMANN):
    """Voxel size giving p-voxel leaves the half-size h."""
    return 2.0 * float(h) / int(p)


def patch_positions_3d(p):
    """Canonical positions of a p^3 leaf, slot (a p + b) p + c -> (c_a, c_b, c_c), c_i = -1 + (2i + 1)/p
    (= synthetic_fields.grid_cell_centers(p), as numpy)."""
    c = -1.0 + (2.0 * np.arange(p) + 1.0) / p
    a, b, e = np.meshgrid(c, c, c, indexing="ij")
    return np.stack([a.ravel(), b.ravel(), e.ravel()], 1).astype(np.float32)


@dataclass
class GridLeaves3D:
    centers: np.ndarray        # (L, 3)
    halves: np.ndarray         # (L,)
    levels: np.ndarray         # (L,)
    counts: np.ndarray         # (L,)
    points: np.ndarray         # (N, 3) voxel centres, flat C order over (D, H, W)
    carve: np.ndarray          # (L, p^3) flat voxel row of each (leaf, slot)
    bi: np.ndarray
    bj: np.ndarray
    bk: np.ndarray
    grid: tuple                # (nI, nJ, nK)
    p: int
    dx: float


def grid_leaves_3d(nI, nJ, nK, p, dx, i0=0, j0=0, k0=0):
    """p^3 voxel blocks tiling an (nI p, nJ p, nK p) volume whose first voxel is global voxel (i0, j0, k0)."""
    bi, bj, bk = (a.ravel() for a in np.meshgrid(np.arange(nI), np.arange(nJ), np.arange(nK), indexing="ij"))
    L = nI * nJ * nK
    centers = np.stack([(i0 + bi * p + p / 2) * dx, (j0 + bj * p + p / 2) * dx, (k0 + bk * p + p / 2) * dx], 1)
    D, H, W = nI * p, nJ * p, nK * p
    ii, jj, kk = (a.ravel() for a in np.meshgrid(np.arange(D), np.arange(H), np.arange(W), indexing="ij"))
    points = np.stack([(i0 + ii + 0.5) * dx, (j0 + jj + 0.5) * dx, (k0 + kk + 0.5) * dx], 1)
    carve = np.empty((L, p ** 3), dtype=np.int64)
    leaf = ((ii // p) * nJ + jj // p) * nK + kk // p
    slot = ((ii % p) * p + jj % p) * p + kk % p
    carve[leaf, slot] = (ii * H + jj) * W + kk
    return GridLeaves3D(centers=centers, halves=np.full(L, p * dx / 2), levels=np.zeros(L, np.int64),
                        counts=np.full(L, p ** 3, np.int64), points=points, carve=carve, bi=bi, bj=bj, bk=bk,
                        grid=(nI, nJ, nK), p=int(p), dx=float(dx))


def volume_geometry(shape, p, dx, overlap, knn, workers=1):
    """Whole-volume leaves + leaves_geometry (encoder positions, kNN leaf graph, PoU pairs of every voxel).
    -> (GridLeaves3D, geometry dict as region_patches.leaves_geometry)."""
    D, H, W = shape
    if D % p or H % p or W % p:
        raise ValueError(f"volume {shape} not divisible into {p}^3 leaves")
    gl = grid_leaves_3d(D // p, H // p, W // p, p, dx)
    L = len(gl.centers)
    pos = np.broadcast_to(patch_positions_3d(p), (L, p ** 3, 3))
    geo = leaves_geometry(pos, np.ones((L, p ** 3), bool), gl.carve, gl.centers, gl.halves, gl.levels, gl.counts,
                          gl.points, overlap, knn, workers=workers)
    return gl, geo
