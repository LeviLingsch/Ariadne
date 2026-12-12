"""Index Backpropagation Quantization (IBQ) for the morphology codebook of the joint tokenizer (7 Oct 2026).

Shi et al., "Scalable Image Tokenization with Index Backpropagation Quantization" (arXiv 2412.02692; code: SEED-Voken).
A fixed version of IndexPropagationQuantize in the Phaedra library (Phaedra/model/building_blocks/quantizers/
quantizers.py), which follows the official code. Changes against that class:
  * beta weights the commitment term ||z - sg(z_q')||^2 and the codebook term ||sg(z) - z_q'||^2 has weight 1, as in
    the paper's loss (Eq. 12); the Phaedra / official code had them the other way round;
  * the entropy loss is weighted (entropy_weight, 0.05 as in the official config imagenet_ibqgan_16384.yaml) instead of
    being added at weight 1;
  * cosine=True now does what the unused cosine_similarity flag promised: logits from l2-normalised inputs and codes,
    divided by a temperature, and the decoder reads the normalised code (off by default, as in the paper);
  * codebook usage is tracked (EMA of the per-micro-batch assignment counts, for logging only).
Mechanism (unchanged): logits = z C^T, soft = softmax(logits), hard = one-hot(argmax); Ind = hard - sg(soft) + soft and
z_q = Ind C, so every code receives a gradient through the softmax; z_q' = hard C.
  L_Q = ||z_q - z||^2 + ||sg(z) - z_q'||^2 + beta ||z - sg(z_q')||^2 + entropy_weight * L_E,
L_E the MAGVIT-v2 entropy loss (per-token entropy minimised, entropy of the batch-mean distribution maximised).
Drop-in for the morph FSQ, like joint/vq.py: called as tok.morph_q(z (L, 1, d)) -> (out (L, 1, d), idx (L, 1)); quantize()
multiplies out by tok.fsq_scale, so out = z_q / scale and the decoder reads z_q. L_Q is stored on every training forward
and collected by the trainer with pop_commit().
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def entropy_loss(logits, temperature=0.01, sample_weight=1.0, batch_weight=1.0, eps=1e-5):
    """MAGVIT-v2 entropy loss of unnormalised logits (N, K), as compute_entropy_loss in the Phaedra library."""
    probs = F.softmax(logits / temperature, -1)
    log_probs = F.log_softmax(logits / temperature + eps, -1)
    avg_probs = probs.mean(0)
    avg_entropy = -(avg_probs * torch.log(avg_probs + eps)).sum()
    sample_entropy = -(probs * log_probs).sum(-1).mean()
    return sample_weight * sample_entropy - batch_weight * avg_entropy


class IndexBackpropQuantize(nn.Module):
    def __init__(self, num_codes: int = 8192, dim: int = 8, scale: float = 10.0, beta: float = 0.25,
                 entropy_weight: float = 0.05, entropy_temperature: float = 0.01, cosine: bool = False,
                 cosine_temperature: float = 0.1, usage_decay: float = 0.99, chunk: int = 4096):
        super().__init__()
        self.num_codes = self.codebook_size = int(num_codes)          # codebook_size: same attribute name as FSQ
        self.dim, self.scale, self.beta = int(dim), float(scale), float(beta)
        self.entropy_weight, self.entropy_temperature = float(entropy_weight), float(entropy_temperature)
        self.cosine, self.cosine_temperature = bool(cosine), float(cosine_temperature)
        self.usage_decay, self.chunk = float(usage_decay), int(chunk)
        self.embedding = nn.Embedding(self.num_codes, self.dim)        # default N(0, 1) init, as in the official code
        self.register_buffer("ema_count", torch.ones(self.num_codes))   # assignments per micro-batch (logging only)
        self.register_buffer("n_restarts", torch.zeros((), dtype=torch.long))   # IBQ has no restarts (log format)
        self._commit = None

    def _logits(self, z):
        C = self.embedding.weight
        if self.cosine:
            return F.normalize(z, dim=-1) @ F.normalize(C, dim=-1).t() / self.cosine_temperature
        return z @ C.t()

    def codes(self):
        """The code vectors the decoder reads."""
        C = self.embedding.weight
        return F.normalize(C, dim=-1) if self.cosine else C

    @torch.no_grad()
    def assign(self, z):
        """Hard indices for z (N, d), in row chunks (evaluation does not need the soft distribution)."""
        idx = torch.empty(z.shape[0], dtype=torch.long, device=z.device)
        for i in range(0, z.shape[0], self.chunk):
            idx[i:i + self.chunk] = self._logits(z[i:i + self.chunk]).argmax(dim=1)
        return idx

    def forward(self, z):
        shp = z.shape
        zf = z.reshape(-1, self.dim).float()
        train = self.training and torch.is_grad_enabled()
        if not train:                                                  # pure lookup
            idx = self.assign(zf)
            zq = self.codes()[idx]
            return (zq / self.scale).reshape(shp).to(z.dtype), idx.reshape(shp[:-1])
        logits = self._logits(zf)
        soft = F.softmax(logits, dim=1)
        idx = soft.argmax(dim=1)
        hard = torch.zeros_like(soft).scatter_(1, idx[:, None], 1.0)
        C = self.codes()
        zq = (hard - soft.detach() + soft) @ C                         # index backpropagation
        zq_hard = C[idx]
        target = F.normalize(zf, dim=-1) if self.cosine else zf
        loss = (((zq - target) ** 2).mean() + ((zq_hard - target.detach()) ** 2).mean()
                + self.beta * ((target - zq_hard.detach()) ** 2).mean())
        if self.entropy_weight > 0:
            loss = loss + self.entropy_weight * entropy_loss(logits, temperature=self.entropy_temperature)
        self._commit = loss
        with torch.no_grad():
            cnt = torch.bincount(idx, minlength=self.num_codes).to(self.ema_count.dtype)
            self.ema_count.mul_(self.usage_decay).add_(cnt, alpha=1.0 - self.usage_decay)
        return (zq / self.scale).reshape(shp).to(z.dtype), idx.reshape(shp[:-1])

    def pop_commit(self):
        """L_Q of the last training forward (None if there was none), cleared on read."""
        c, self._commit = self._commit, None
        return c

    @torch.no_grad()
    def active_codes(self, threshold: float = 0.01) -> int:
        return int((self.ema_count >= threshold).sum())

    def extra_repr(self):
        return (f"num_codes={self.num_codes}, dim={self.dim}, beta={self.beta}, entropy_weight={self.entropy_weight}, "
                f"entropy_temperature={self.entropy_temperature}, cosine={self.cosine}, scale={self.scale}")
