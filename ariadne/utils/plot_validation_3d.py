"""3D-volume visualization: save 3 orthogonal mid-slices side-by-side.

Each row corresponds to one batch element; columns are
(GT xy, Rec xy, GT xz, Rec xz, GT yz, Rec yz). Each (GT, Rec) pair shares a
colorbar so the scale comparison is honest. Inputs and reconstructions MUST be
in the same units — the caller is responsible for denormalizing before plotting.
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
import torch


def _to_numpy(x):
    if torch.is_tensor(x):
        return x.detach().float().cpu().numpy()
    return np.asarray(x)


def save_orthogonal_slices(
    inputs: torch.Tensor,
    recons: torch.Tensor,
    save_path: str,
    max_samples: int = 4,
    field_names: list[str] | None = None,
    cmap: str = "viridis",
):
    """
    Save mid-plane slices (xy, xz, yz) for a batch of 3D volumes.

    Args
    ----
    inputs:  (B, C, D, H, W) ground-truth tensor (physical units)
    recons:  (B, C, D, H, W) reconstruction tensor (physical units, same scale as inputs)
    save_path: output PNG path
    max_samples: how many batch elements to draw
    field_names: optional list of length B with field labels (e.g. ["rho","mx",...])
    cmap: matplotlib colormap
    """
    inputs = _to_numpy(inputs)
    recons = _to_numpy(recons)

    assert inputs.ndim == 5 and recons.ndim == 5, (
        f"Expected 5D (B,C,D,H,W); got {inputs.shape} / {recons.shape}"
    )
    assert inputs.shape == recons.shape, (
        f"inputs/recons shape mismatch: {inputs.shape} vs {recons.shape}"
    )

    B = min(inputs.shape[0], max_samples)
    rows = B
    cols = 6  # (xy, xz, yz) × (GT, Rec)

    fig, axes = plt.subplots(
        rows, cols,
        figsize=(2.6 * cols, 2.6 * rows + 0.4),
        squeeze=False,
    )
    plane_titles = ["GT xy", "Rec xy", "GT xz", "Rec xz", "GT yz", "Rec yz"]

    for b in range(B):
        gt = inputs[b, 0]
        rc = recons[b, 0]
        D, H, W = gt.shape
        slices_gt = [gt[D // 2], gt[:, H // 2], gt[:, :, W // 2]]
        slices_rc = [rc[D // 2], rc[:, H // 2], rc[:, :, W // 2]]

        for j, (sgt, src) in enumerate(zip(slices_gt, slices_rc)):
            ax_gt = axes[b][2 * j]
            ax_rc = axes[b][2 * j + 1]

            # Shared color limits per (GT, Rec) pair: use the GT's range so the
            # reconstruction's appearance reflects how well it matches GT.
            vmin = float(sgt.min())
            vmax = float(sgt.max())
            if vmin == vmax:
                vmin -= 1e-6
                vmax += 1e-6

            im_gt = ax_gt.imshow(sgt, cmap=cmap, vmin=vmin, vmax=vmax)
            ax_rc.imshow(src, cmap=cmap, vmin=vmin, vmax=vmax)
            ax_gt.set_axis_off()
            ax_rc.set_axis_off()

            if b == 0:
                ax_gt.set_title(plane_titles[2 * j], fontsize=9)
                ax_rc.set_title(plane_titles[2 * j + 1], fontsize=9)

            # One shared colorbar per pair, on the right of the Rec axis.
            divider = make_axes_locatable(ax_rc)
            cax = divider.append_axes("right", size="5%", pad=0.05)
            cb = fig.colorbar(im_gt, cax=cax)
            cb.ax.tick_params(labelsize=6)

        if field_names is not None and b < len(field_names):
            axes[b][0].set_ylabel(
                str(field_names[b]),
                rotation=0, ha="right", va="center", labelpad=18, fontsize=10,
            )
            # set_axis_off above hides the ylabel; explicitly re-enable it
            axes[b][0].axis("on")
            axes[b][0].set_xticks([])
            axes[b][0].set_yticks([])
            for spine in axes[b][0].spines.values():
                spine.set_visible(False)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=110)
    plt.close(fig)
