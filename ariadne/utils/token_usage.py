"""Token usage diagnostics — works for any token shape."""
import torch


def compute_token_usage(tokens):
    """
    Return (usage_pct, unique_count, total_count) for one or several token tensors.
    Works for 2D-grid tokens, 3D-grid tokens, or hierarchical lists/tuples.
    """
    if tokens is None:
        return 0.0, 0, 0

    if isinstance(tokens, (list, tuple)):
        flat = []
        for t in tokens:
            if t is None:
                continue
            if torch.is_tensor(t):
                flat.append(t.detach().cpu().flatten())
            else:
                # nested
                for tt in t:
                    if tt is not None and torch.is_tensor(tt):
                        flat.append(tt.detach().cpu().flatten())
        if not flat:
            return 0.0, 0, 0
        tokens_flat = torch.cat(flat)
    else:
        if not torch.is_tensor(tokens):
            return 0.0, 0, 0
        tokens_flat = tokens.detach().cpu().flatten()

    unique_count = int(torch.unique(tokens_flat).numel())
    total_count = int(tokens_flat.numel())
    if total_count == 0:
        return 0.0, 0, 0
    return (unique_count / total_count) * 100.0, unique_count, total_count


def compute_codebook_usage(tokens, codebook_size: int):
    _, unique_count, _ = compute_token_usage(tokens)
    if codebook_size == 0:
        return 0.0, unique_count
    return (unique_count / codebook_size) * 100.0, unique_count
