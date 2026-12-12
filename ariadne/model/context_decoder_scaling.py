"""Function-preserving warm start of a WIDER / DEEPER context-decoder field (Track B1, isolating runs).

ContextDecoder.warm_start copies the tokenizer's local decoder into the context decoder's field and
therefore needs the same width and depth. To scale the point decoder (the B1 "is it model size?" run)
without losing the warm start, warm_start_expanded embeds the trained w-wide, n-layer field into a
W-wide (W >= w), N-layer (N >= n) one so that at step 0 the output is EXACTLY the local decoder's
(own-leaf term), as with the plain warm start:

  units [:w] (the old residual stream)    copied: inp, lat (z columns; mixer columns 0), FiLM (z
                                          columns), the first n layers' w x w blocks, out
  old units reading new units             0      (layer blocks [:w, w:], so the old stream never
                                                  sees the new one at init)
  new units [w:] (inp, lat, layer rows)   default random init: they carry a live signal, so the
                                          zero weights that read them get gradient at step 1
  out columns for new units               0
  FiLM rows for new units / new layers    0      (identity FiLM, as the field's own init)
  extra layers n..N-1, rows [:w]          0      (gelu(0) = 0: an identity residual step on the old
                                                  units; gelu'(0) = 1/2, so they get gradient)

The mixer and the m / s heads are handled exactly as in ContextDecoder.warm_start (mixer columns of
lat / film / heads zero). With W = w and N = n this IS ContextDecoder.warm_start.
"""
from __future__ import annotations

import torch

from ariadne.model.patch_context_decoder import ContextDecoder, _copy_cols


@torch.no_grad()
def warm_start_expanded(dec: ContextDecoder, tok):
    d, f = tok.dec, dec.field
    w, n, W, N = d.width, d.n_layers, f.width, f.n_layers
    if W < w or N < n:
        raise ValueError(f"expanded warm start needs dec_width >= {w} and dec_layers >= {n} (got {W}, {N})")
    if d.pe.out_dim != f.pe.out_dim:
        raise ValueError("warm start needs pe_freq equal to the tokenizer's")
    if (W, N) == (w, n):
        dec.warm_start(tok)
        return
    nz = dec.z_dim
    # input projections: rows [:w] copied (lat: z columns only), rows [w:] keep their random init
    f.inp.weight[:w].copy_(d.inp.weight); f.inp.bias[:w].copy_(d.inp.bias)
    f.lat.weight[:w].zero_(); f.lat.weight[:w, :nz].copy_(d.lat.weight); f.lat.bias[:w].copy_(d.lat.bias)
    # FiLM: output index ((layer * 2 + k) * width + unit); copy the old rows, everything else identity (0)
    f.film.weight.zero_(); f.film.bias.zero_()
    fw = f.film.weight.view(N, 2, W, -1); fb = f.film.bias.view(N, 2, W)
    fw[:n, :, :w, :nz].copy_(d.film.weight.view(n, 2, w, -1)); fb[:n, :, :w].copy_(d.film.bias.view(n, 2, w))
    # residual layers
    for i, a in enumerate(f.layers):
        if i < n:
            b = d.layers[i]
            a.weight[:w, :w].copy_(b.weight); a.weight[:w, w:].zero_(); a.bias[:w].copy_(b.bias)
        else:
            a.weight[:w].zero_(); a.bias[:w].zero_()
    f.out.weight.zero_(); f.out.weight[:, :w].copy_(d.out.weight); f.out.bias.copy_(d.out.bias)
    for mine, theirs in ((dec.head_m, tok.head_m), (dec.head_s, tok.head_s)):
        _copy_cols(mine[0], theirs[0], nz)
        mine[2].load_state_dict(theirs[2].state_dict())


def n_params(m) -> int:
    return sum(p.numel() for p in m.parameters()) if m is not None else 0
