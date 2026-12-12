"""Tensor normalization helpers. Works for 2D and 3D (uses ndim to broadcast)."""
import torch


def normalize_tensor(data: torch.Tensor, mean: torch.Tensor, std: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Normalize data with per-sample mean/std. Supports 4D (B,C,H,W) and 5D (B,C,D,H,W)."""
    mean = _broadcast_stat(mean, data.ndim)
    std = _broadcast_stat(std, data.ndim)
    return (data - mean) / (std + eps)


def denormalize_tensor(data: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """Inverse of normalize_tensor."""
    mean = _broadcast_stat(mean, data.ndim)
    std = _broadcast_stat(std, data.ndim)
    return data * std + mean


def _broadcast_stat(stat: torch.Tensor, target_ndim: int) -> torch.Tensor:
    """Reshape (B,C) or (B,C,1,...) stat to broadcast against a target tensor."""
    if stat.ndim == target_ndim:
        return stat
    # add trailing singleton dims until matches target
    while stat.ndim < target_ndim:
        stat = stat.unsqueeze(-1)
    return stat
