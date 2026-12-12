"""Reconstruction error metrics. Dimension-agnostic (2D, 3D)."""
import numpy as np
import torch


def _safe_rel_ratio(numerator: torch.Tensor, denominator: torch.Tensor, eps: float = 1e-12):
    return numerator / torch.clamp(denominator, min=eps)


def rel_l1_error_tensor(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Relative L1 error (%)."""
    num = torch.mean(torch.abs(pred - target))
    den = torch.mean(torch.abs(target))
    return _safe_rel_ratio(num, den, eps=eps) * 100


def rel_l2_error_tensor(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Relative L2 error (%)."""
    num = torch.sqrt(torch.mean((pred - target) ** 2))
    den = torch.sqrt(torch.mean(target ** 2))
    return _safe_rel_ratio(num, den, eps=eps) * 100


def _flatten_metric_tensors(pred: torch.Tensor, target: torch.Tensor):
    if pred.shape != target.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape} vs target {target.shape}")
    if pred.ndim < 2:
        raise ValueError("Expected tensors with at least batch and channel dimensions")
    pred_flat = pred.reshape(-1, int(np.prod(pred.shape[2:])))
    target_flat = target.reshape(-1, int(np.prod(target.shape[2:])))
    return pred_flat, target_flat


def top_percent_abs_rel_l1_error(pred, target, top_percent: float = 1.0, eps: float = 1e-12):
    """Relative L1 over the top-k% magnitude region."""
    if not (0.0 < top_percent <= 100.0):
        raise ValueError(f"top_percent must be in (0, 100], got {top_percent}")
    pred_flat, target_flat = _flatten_metric_tensors(pred, target)
    abs_target = torch.abs(target_flat)
    q = 1.0 - (top_percent / 100.0)
    thresholds = torch.quantile(abs_target, q=q, dim=1, keepdim=True)
    mask = abs_target >= thresholds
    abs_error = torch.abs(pred_flat - target_flat)
    num = torch.sum(abs_error * mask, dim=1)
    den = torch.sum(abs_target * mask, dim=1)
    return (_safe_rel_ratio(num, den, eps=eps) * 100).mean()


def tail_conditional_rel_l1_error(pred, target, tail_quantile: float = 0.95, eps: float = 1e-12):
    if not (0.0 < tail_quantile < 1.0):
        raise ValueError(f"tail_quantile must be in (0, 1), got {tail_quantile}")
    pred_flat, target_flat = _flatten_metric_tensors(pred, target)
    abs_target = torch.abs(target_flat)
    threshold = torch.quantile(abs_target, q=tail_quantile, dim=1, keepdim=True)
    mask = abs_target >= threshold
    num = torch.sum(torch.abs(pred_flat - target_flat) * mask, dim=1)
    den = torch.sum(abs_target * mask, dim=1)
    return (_safe_rel_ratio(num, den, eps=eps) * 100).mean()


def tail_conditional_rel_l2_error(pred, target, tail_quantile: float = 0.95, eps: float = 1e-12):
    if not (0.0 < tail_quantile < 1.0):
        raise ValueError(f"tail_quantile must be in (0, 1), got {tail_quantile}")
    pred_flat, target_flat = _flatten_metric_tensors(pred, target)
    abs_target = torch.abs(target_flat)
    threshold = torch.quantile(abs_target, q=tail_quantile, dim=1, keepdim=True)
    mask = abs_target >= threshold
    sq_error = (pred_flat - target_flat) ** 2
    sq_target = target_flat ** 2
    num = torch.sqrt(torch.sum(sq_error * mask, dim=1))
    den = torch.sqrt(torch.sum(sq_target * mask, dim=1))
    return (_safe_rel_ratio(num, den, eps=eps) * 100).mean()


def gradient_magnitude_3d(x: torch.Tensor) -> torch.Tensor:
    """|∇x| over the last three spatial axes."""
    if x.ndim < 5:
        raise ValueError("Expected input of shape [B, C, D, H, W]")
    dz, dy, dx = torch.gradient(x, dim=(-3, -2, -1))
    return torch.sqrt(dz * dz + dy * dy + dx * dx + 1e-12)


def gradient_top_percent_abs_rel_l1_error_3d(pred, target, top_percent: float = 1.0, eps: float = 1e-12):
    pred_grad = gradient_magnitude_3d(pred)
    target_grad = gradient_magnitude_3d(target)
    return top_percent_abs_rel_l1_error(pred_grad, target_grad, top_percent=top_percent, eps=eps)
