"""Learned morphology codebook for the joint tokenizer (quantizer comparison, arm F, 3 Oct 2026).

Drop-in replacement for the morph FSQ: called by patch_encoder_context.quantize as
``tok.morph_q(z (L, 1, d)) -> (out (L, 1, d), idx (L, 1))``. quantize() multiplies ``out`` by ``tok.fsq_scale``, so
``out = q / scale`` and the decoder sees the code vector q itself (unit norm, comparable to FSQ's [-1, 1] codes).

* Cosine VQ (ViT-VQGAN-style): inputs and codes are l2-normalised, assignment = largest dot product.
* Codebook = EMA of the normalised encoder outputs assigned to each code (no gradient to the codebook).
* Data-dependent initialisation on the first training call; dead-code restarts: a code whose EMA assignment count falls
  below ``dead`` is re-seeded from a random encoder output of the current batch.
* Straight-through estimator to the encoder, plus the commitment loss ``beta * mean ||n(z) - sg(q)||^2``, stored on
  every training forward and collected by the trainer with ``pop_commit()``.
Updates happen only with ``self.training`` and gradients enabled (training micro-batches); evaluation is a pure lookup.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CosineVQ(nn.Module):
    def __init__(self, num_codes: int = 8192, dim: int = 8, scale: float = 10.0, decay: float = 0.99,
                 beta: float = 0.25, dead: float = 0.01, chunk: int = 8192):
        super().__init__()
        self.num_codes = self.codebook_size = int(num_codes)       # codebook_size: same attribute name as FSQ
        self.dim, self.scale, self.decay = int(dim), float(scale), float(decay)
        self.beta, self.dead, self.chunk = float(beta), float(dead), int(chunk)
        e = F.normalize(torch.randn(self.num_codes, self.dim), dim=-1)
        self.register_buffer("embed", e)                            # (K, d) unit-norm codes
        self.register_buffer("ema_sum", e.clone())                  # EMA of summed assigned inputs (direction = code)
        self.register_buffer("ema_count", torch.ones(self.num_codes))   # EMA of assignments per micro-batch
        self.register_buffer("initted", torch.zeros((), dtype=torch.bool))
        self.register_buffer("n_restarts", torch.zeros((), dtype=torch.long))
        self._commit = None

    @torch.no_grad()
    def assign(self, zn):
        """Nearest code (cosine) for unit vectors zn (N, d) -> (N,) long, in row chunks."""
        idx = torch.empty(zn.shape[0], dtype=torch.long, device=zn.device)
        et = self.embed.t()
        for i in range(0, zn.shape[0], self.chunk):
            idx[i:i + self.chunk] = (zn[i:i + self.chunk] @ et).argmax(dim=1)
        return idx

    @torch.no_grad()
    def _seed(self, zn, n):
        """n new unit codes drawn from the batch's normalised inputs (with a little noise to split duplicates)."""
        sel = torch.randint(0, zn.shape[0], (n,), device=zn.device)
        return F.normalize(zn[sel] + 0.01 * torch.randn_like(zn[sel]), dim=-1)

    @torch.no_grad()
    def _update(self, zn, idx):
        K = self.num_codes
        cnt = torch.bincount(idx, minlength=K).to(zn.dtype)
        sums = torch.zeros(K, self.dim, device=zn.device, dtype=zn.dtype).index_add_(0, idx, zn)
        self.ema_count.mul_(self.decay).add_(cnt, alpha=1.0 - self.decay)
        self.ema_sum.mul_(self.decay).add_(sums, alpha=1.0 - self.decay)
        self.embed.copy_(F.normalize(self.ema_sum, dim=-1, eps=1e-12))
        dead = self.ema_count < self.dead
        nd = int(dead.sum())
        if nd:
            new = self._seed(zn, nd)
            self.embed[dead] = new
            self.ema_sum[dead] = new
            self.ema_count[dead] = 1.0
            self.n_restarts += nd

    def forward(self, z):
        shp = z.shape
        zn = F.normalize(z.reshape(-1, self.dim).float(), dim=-1, eps=1e-6)
        train = self.training and torch.is_grad_enabled()
        if train and not bool(self.initted):
            with torch.no_grad():
                init = self._seed(zn.detach(), self.num_codes)
                self.embed.copy_(init); self.ema_sum.copy_(init); self.ema_count.fill_(1.0)
                self.initted.fill_(True)
        idx = self.assign(zn.detach())
        q = self.embed[idx].clone()                                 # the codes as they were when assigned
        if train:
            self._commit = self.beta * (zn - q).pow(2).sum(-1).mean()
            self._update(zn.detach(), idx)
        out = (zn + (q - zn).detach()) / self.scale                 # straight-through; quantize() multiplies by scale
        return out.reshape(shp).to(z.dtype), idx.reshape(shp[:-1])

    def pop_commit(self):
        """The commitment loss of the last training forward (None if there was none), cleared on read."""
        c, self._commit = self._commit, None
        return c

    @torch.no_grad()
    def active_codes(self) -> int:
        return int((self.ema_count >= self.dead).sum())

    def extra_repr(self):
        return (f"num_codes={self.num_codes}, dim={self.dim}, decay={self.decay}, beta={self.beta}, dead={self.dead}, "
                f"scale={self.scale}")
