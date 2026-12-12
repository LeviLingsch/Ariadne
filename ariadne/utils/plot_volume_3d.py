"""
Oblique 3D visualization for a single field.

Renders three outer faces of the data cube as colored surfaces on a 3D axes —
the result is a recognizable cube viewed obliquely. For comparison plots
(GT vs reconstruction), both volumes share a single GT-derived colormap range
so any drift in scale is visible.
"""
from __future__ import annotations

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (registers 3d projection)
import torch


def _to_numpy(x):
    if torch.is_tensor(x):
        return x.detach().float().cpu().numpy()
    return np.asarray(x)


def _draw_face(ax, data, axis: int, position: int, cmap, norm):
    """
    Draw one outer face of a volume as a colored surface.

    Parameters
    ----------
    ax: matplotlib 3D axes
    data: ndarray of shape (D, H, W)
    axis: which axis the face is perpendicular to (0 = z/depth, 1 = y/height, 2 = x/width)
    position: integer slice index along `axis`
    """
    D, H, W = data.shape
    if axis == 0:
        face = data[position, :, :]                           # (H, W)
        Y, X = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
        Z = np.full_like(X, position, dtype=float)
    elif axis == 1:
        face = data[:, position, :]                           # (D, W)
        Z, X = np.meshgrid(np.arange(D), np.arange(W), indexing="ij")
        Y = np.full_like(X, position, dtype=float)
    else:
        face = data[:, :, position]                           # (D, H)
        Z, Y = np.meshgrid(np.arange(D), np.arange(H), indexing="ij")
        X = np.full_like(Y, position, dtype=float)

    fc = cmap(norm(face))
    ax.plot_surface(
        X, Y, Z,
        facecolors=fc,
        rstride=1, cstride=1,
        shade=False, antialiased=False,
        linewidth=0,
    )


def plot_volume_oblique(
    gt: torch.Tensor | np.ndarray,
    rec: torch.Tensor | np.ndarray,
    save_path: str,
    *,
    field_name: str | None = None,
    cmap: str = "turbo",
    elev: float = 25.0,
    azim: float = -55.0,
    title_suffix: str | None = None,
):
    """
    Side-by-side oblique 3D plot of GT and reconstruction.

    Both volumes are colored with the same `vmin/vmax`, taken from the GT, so
    the eye can detect any scale drift in the reconstruction.

    Three outer faces are drawn (the ones facing the camera at the chosen
    elev/azim): the +z, +y, and +x boundary planes of the cube.
    """
    gt = _to_numpy(gt).squeeze()
    rec = _to_numpy(rec).squeeze()
    assert gt.ndim == 3 and rec.ndim == 3 and gt.shape == rec.shape, (
        f"expected matching 3D shapes; got gt={gt.shape}, rec={rec.shape}"
    )
    D, H, W = gt.shape

    vmin, vmax = float(gt.min()), float(gt.max())
    norm = plt.Normalize(vmin, vmax)
    cm = plt.get_cmap(cmap)

    fig = plt.figure(figsize=(13, 5.5))
    for col, (vol, label) in enumerate([(gt, "Ground truth"), (rec, "Reconstruction")]):
        ax = fig.add_subplot(1, 2, col + 1, projection="3d")
        # Three "back" faces facing toward the viewer at azim ≈ -55°, elev ≈ 25°:
        # plot the far faces (z = D-1, y = H-1, x = W-1) so the front-corner
        # of the cube is open and the structure on the far walls is visible.
        _draw_face(ax, vol, axis=0, position=D - 1, cmap=cm, norm=norm)
        _draw_face(ax, vol, axis=1, position=H - 1, cmap=cm, norm=norm)
        _draw_face(ax, vol, axis=2, position=W - 1, cmap=cm, norm=norm)

        ax.set_xlim(0, W - 1)
        ax.set_ylim(0, H - 1)
        ax.set_zlim(0, D - 1)
        ax.view_init(elev=elev, azim=azim)
        ax.set_box_aspect((1, 1, 1))
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")
        ax.set_title(label, fontsize=12)

    # Single shared colorbar
    sm = plt.cm.ScalarMappable(cmap=cm, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=fig.get_axes(), shrink=0.6, pad=0.04)
    cbar.set_label("value")

    sup = []
    if field_name:
        sup.append(str(field_name))
    if title_suffix:
        sup.append(title_suffix)
    if sup:
        fig.suptitle(" — ".join(sup), fontsize=13, y=0.98)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
