"""Patch graph autoencoder: a set of points carrying field values -> one latent vector.

Encoder: message passing over the points of ONE patch. Nodes carry (value, Fourier
position encoding); edges carry the relative offset x_j - x_i. The graph is complete by
default (patches are small, so N^2 is cheap) or kNN. After a few layers the nodes are
pooled -- multi-head attention pooling plus a mean -- into a single latent vector.
Because nothing depends on point count or ordering, the same weights take a 2^3 grid
patch, a 4^3 grid patch, or 17 scattered points.

Decoder: a neural field. Given the patch latent and ANY query position in [-1, 1]^3 it
predicts the value there (Fourier features + FiLM conditioning). Reconstructing at the
input points is the autoencoding case; decoding elsewhere is interpolation.

Normalisation (norm_mode):
  none     the raw values go in and come out.
  mean     the patch mean is removed on the way in and stored as latent channel 0.
  meanstd  the patch mean and log-std are removed / stored as channels 0 and 1, and the
           network only ever sees unit-scale residuals.
"meanstd" is Phaedra's own amplitude/morphology split falling out of the patch
formulation: the stats channels are the amplitude, the learned channels the morphology.
It also makes the network scale-invariant, which a data-free generator needs because
real z-scored patches span offsets of O(1) carrying fluctuations of O(1e-2). The stats
count against latent_dim, so budgets stay comparable across modes.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ariadne.model.mixed_precision import run_fp32   # bf16 autocast: head + FSQ + stat heads in fp32 (identity in fp32)

_N_STATS = {"none": 0, "mean": 1, "meanstd": 2}


class FourierPE(nn.Module):
    def __init__(self, n_freq: int = 6):
        super().__init__()
        self.register_buffer("freqs", (2.0 ** torch.arange(n_freq)) * math.pi, persistent=False)
        self.out_dim = 3 + 6 * n_freq

    def forward(self, x, gate=None):                        # (..., 3)
        xf = x[..., None] * self.freqs                       # (..., 3, F)
        if gate is None:
            return torch.cat([x, torch.sin(xf).flatten(-2), torch.cos(xf).flatten(-2)], dim=-1)
        # opt-in band limit (7 Nov 2026, renders/queryable_field): gate (..., F), broadcastable to x's leading dims,
        # scales each frequency's sin / cos on every axis (joint.model.nyquist_gate); x itself is never gated
        g = gate.to(xf.dtype).unsqueeze(-2)                  # (..., 1, F)
        return torch.cat([x, (torch.sin(xf) * g).flatten(-2), (torch.cos(xf) * g).flatten(-2)], dim=-1)


def nyquist_gate(logn, dim3, n_freq):
    """Per-leaf band limit of FourierPE (opt-in, 7 Nov 2026; renders/queryable_field/README.md): the frequency 2^k pi
    (in the leaf frame u in [-1, 1]) is kept with weight clamp(log2(p) - k, 0, 1), p = n^(1/d) the leaf's points per
    axis (n = point count, d = 3 for ambient-3D leaves (dim3 = 1), else 2). Fully on up to the regular-lattice
    Nyquist frequency pi p / 2, off from twice it. 2^3 grid leaves: k = 0 only; 4 x 4 leaves: k <= 1.
    logn (L,) = log(max(n, 1)), dim3 (L,) -> (L, n_freq) fp32."""
    d = torch.where(dim3.float() > 0.5, 3.0, 2.0)
    t = logn.float() / (math.log(2.0) * d)
    k = torch.arange(int(n_freq), device=logn.device, dtype=torch.float32)
    return (t[:, None] - k[None]).clamp(0.0, 1.0)


class MessagePassingLayer(nn.Module):
    """m_ij = MLP(W_q h_i + W_k h_j + W_e e_ij);  h_i <- LN(h_i + MLP([h_i, mean_j m_ij])).

    The first edge layer is decomposed so the (B, N, N, 2d+E) concatenation is never
    materialised -- only (B, N, N, d)."""

    def __init__(self, d: int, edge_dim: int):
        super().__init__()
        self.q, self.k, self.e = nn.Linear(d, d), nn.Linear(d, d, bias=False), nn.Linear(edge_dim, d, bias=False)
        self.msg = nn.Sequential(nn.GELU(), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.upd = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, d))
        self.norm = nn.LayerNorm(d)

    def forward(self, h, e, adj):                           # h (B,N,d)  e (B,N,N,E)  adj (B,N,N)
        m = self.msg(self.q(h)[:, :, None] + self.k(h)[:, None, :] + self.e(e))
        agg = (m * adj[..., None]).sum(2) / adj.sum(2, keepdim=True).clamp_min(1.0)
        return self.norm(h + self.upd(torch.cat([h, agg], dim=-1)))


class PatchEncoder(nn.Module):
    def __init__(self, out_dim: int, d: int = 64, n_layers: int = 3, n_heads: int = 4,
                 pe_freq: int = 6, edge_pe_freq: int = 4, knn: int | None = None, ctx_dim: int = 0):
        super().__init__()
        self.ctx_dim = ctx_dim
        self.pe, self.epe, self.knn, self.n_heads = FourierPE(pe_freq), FourierPE(edge_pe_freq), knn, n_heads
        self.embed = nn.Sequential(nn.Linear(1 + self.pe.out_dim, d), nn.GELU(), nn.Linear(d, d))
        self.layers = nn.ModuleList(MessagePassingLayer(d, self.epe.out_dim + 1) for _ in range(n_layers))
        self.pool_q = nn.Parameter(torch.randn(n_heads, d // n_heads) * 0.02)
        self.pool_k, self.pool_v = nn.Linear(d, d), nn.Linear(d, d)
        self.head = nn.Sequential(nn.Linear(2 * d + ctx_dim, d), nn.GELU(), nn.Linear(d, out_dim))

    def forward(self, pos, feat, mask, ctx=None):
        B, N, _ = pos.shape
        h = self.embed(torch.cat([feat, self.pe(pos)], dim=-1))
        rel = pos[:, None, :, :] - pos[:, :, None, :]        # [b, i, j] = x_j - x_i
        dist = rel.norm(dim=-1, keepdim=True)
        e = torch.cat([self.epe(rel), dist], dim=-1)
        eye = torch.eye(N, dtype=torch.bool, device=pos.device)[None]
        adj = mask[:, :, None] & mask[:, None, :] & ~eye
        if self.knn is not None and self.knn < N - 1:
            dd = dist[..., 0].masked_fill(~adj, float("inf"))
            kth = dd.topk(self.knn, dim=-1, largest=False).values[..., -1:]
            adj = adj & (dd <= kth)
        adj = adj.float()
        for layer in self.layers:
            h = layer(h, e, adj)
        H, dh = self.n_heads, h.shape[-1] // self.n_heads
        k = self.pool_k(h).view(B, N, H, dh)
        v = self.pool_v(h).view(B, N, H, dh)
        s = (k * self.pool_q).sum(-1) / math.sqrt(dh)
        a = s.masked_fill(~mask[..., None], float("-inf")).softmax(dim=1)
        pooled = (a[..., None] * v).sum(1).reshape(B, -1)
        mf = mask[..., None].float()
        mean = (h * mf).sum(1) / mf.sum(1).clamp_min(1.0)
        parts = [pooled, mean] + ([ctx] if self.ctx_dim else [])
        # the head produces the pre-quantization code: fp32 under bf16 autocast (mixed_precision), else unchanged
        return run_fp32(self.head, torch.cat(parts, dim=-1))


class PatchDecoder(nn.Module):
    def __init__(self, latent_dim: int, width: int = 128, n_layers: int = 4, pe_freq: int = 6):
        super().__init__()
        self.pe, self.n_layers, self.width = FourierPE(pe_freq), n_layers, width
        self.inp = nn.Linear(self.pe.out_dim, width)
        self.lat = nn.Linear(latent_dim, width)
        self.film = nn.Linear(latent_dim, 2 * width * n_layers)
        nn.init.zeros_(self.film.weight); nn.init.zeros_(self.film.bias)   # identity FiLM at init
        self.layers = nn.ModuleList(nn.Linear(width, width) for _ in range(n_layers))
        self.out = nn.Linear(width, 1)

    def forward(self, z, q, gate=None):                      # z (B,C)  q (B,M,3)  gate (B,F) opt-in band limit
        B = z.shape[0]
        h = self.inp(self.pe(q) if gate is None else self.pe(q, gate[:, None, :])) + self.lat(z)[:, None, :]
        g = self.film(z).view(B, self.n_layers, 2, self.width)
        for i, lin in enumerate(self.layers):
            h = h + F.gelu(lin(h) * (1 + g[:, i, 0, None, :]) + g[:, i, 1, None, :])
        return self.out(h).squeeze(-1)                       # (B,M)


class PatchGNNAE(nn.Module):
    def __init__(self, latent_dim: int = 9, norm_mode: str = "meanstd", d: int = 64,
                 n_layers: int = 3, dec_width: int = 128, dec_layers: int = 4,
                 knn: int | None = None, pe_freq: int = 6, std_floor: float = 1e-4):
        super().__init__()
        if norm_mode not in _N_STATS:
            raise ValueError(f"norm_mode must be one of {list(_N_STATS)}")
        self.norm_mode, self.latent_dim, self.std_floor = norm_mode, latent_dim, std_floor
        self.n_stats = _N_STATS[norm_mode]
        if latent_dim <= self.n_stats:
            raise ValueError(f"latent_dim={latent_dim} leaves no learned channels under {norm_mode}")
        self.enc = PatchEncoder(latent_dim - self.n_stats, d=d, n_layers=n_layers, knn=knn, pe_freq=pe_freq)
        self.dec = PatchDecoder(latent_dim - self.n_stats, width=dec_width, n_layers=dec_layers, pe_freq=pe_freq)

    def _stats(self, val, mask):
        m = mask.float()
        cnt = m.sum(1, keepdim=True).clamp_min(1.0)
        mean = (val * m).sum(1, keepdim=True) / cnt
        std = ((((val - mean) ** 2) * m).sum(1, keepdim=True) / cnt + self.std_floor ** 2).sqrt()
        return mean, std

    def to_norm(self, latent, val):
        """Map raw values into the space the decoder predicts (for the loss)."""
        if self.norm_mode == "none":
            return val
        mean = latent[:, 0:1]
        if self.norm_mode == "mean":
            return val - mean
        return (val - mean) / latent[:, 1:2].exp()

    def from_norm(self, latent, out):
        if self.norm_mode == "none":
            return out
        mean = latent[:, 0:1]
        if self.norm_mode == "mean":
            return out + mean
        return out * latent[:, 1:2].exp() + mean

    def encode(self, pos, val, mask):                       # val (B,N) -> latent (B, latent_dim)
        if self.norm_mode == "none":
            return self.enc(pos, val[..., None], mask)
        mean, std = self._stats(val, mask)
        stats = [mean] if self.norm_mode == "mean" else [mean, std.log()]
        resid = (val - mean) if self.norm_mode == "mean" else (val - mean) / std
        z = self.enc(pos, (resid * mask.float())[..., None], mask)
        return torch.cat(stats + [z], dim=-1)

    def decode_norm(self, latent, qpos):                    # prediction in normalised space
        return self.dec(latent[:, self.n_stats:], qpos)

    def decode(self, latent, qpos):                         # prediction in raw space
        return self.from_norm(latent, self.decode_norm(latent, qpos))

    def forward(self, pos, val, mask, qpos=None):
        latent = self.encode(pos, val, mask)
        return latent, self.decode(latent, pos), (None if qpos is None else self.decode(latent, qpos))


class PatchGNNTokenizer(nn.Module):
    """Patch graph autoencoder with PHAEDRA QUANTIZATION -- a tokenizer, not just an AE.

    mode="learned"   (the conv tokenizer's exact setup)
        The encoder emits len(fsq_L)+1 channels: the first len(fsq_L) go through the
        morphology FSQ, the last through the 1-D amplitude FSQ -- the same FSQ class and
        config keys (fsq_L, fsq_scale, continuous_L, continuous_scale) ariadne uses, so
        bits per site are identical to the conv tokenizer's. The encoder is GIVEN the patch
        mean and log-std (inputs are patch-normalised and the stats enter as context), but
        they are NOT transmitted: the decoder sees only the quantized channels and must
        recover mean, scale and shape from them (out = m + exp(s) * shape, with m and s
        read off the quantized latent). An auxiliary loss pulls m, s toward the true
        stats so the network learns to route them through the code quickly.

    mode="stats"
        The patch mean and log-std ARE transmitted explicitly, each through a uniform
        scalar quantizer (amp_L and std_L levels), and the learned channels only carry the
        shape of the residual. The encoder normalises by the QUANTIZED stats, so stat
        quantization is self-consistent: it perturbs the residual's scale slightly but
        cannot by itself introduce reconstruction error. Choose std_L and fsq_L so the
        total bits match the conv tokenizer's.

    Every bit the decoder uses is counted in bits_per_site.
    """

    def __init__(self, mode="learned", fsq_L=(5, 4, 4, 3, 3, 3, 2, 2), fsq_scale=10.0,
                 amp_L=1024, amp_scale=0.1, std_L=32, mean_range=6.0, logstd_range=(-7.0, 2.5),
                 d=64, n_layers=3, dec_width=128, dec_layers=4, knn=None, pe_freq=6,
                 std_floor=1e-4, aux_weight=0.1, patch_norm=True):
        super().__init__()
        from ariadne.model.building_blocks.quantizers.fsq_quant import FSQ
        # patch_norm=False (learned mode only; ablation, 6 Oct 2026): the encoder sees the raw values with no patch
        # statistics as context, and the decoder outputs the shape network directly instead of m + exp(s) * shape
        self.patch_norm = bool(patch_norm)
        if not self.patch_norm and mode != "learned":
            raise ValueError("patch_norm=False needs mode='learned'")
        if mode not in ("learned", "stats"):
            raise ValueError("mode must be 'learned' or 'stats'")
        self.mode, self.fsq_L, self.nm = mode, [int(x) for x in fsq_L], len(fsq_L)
        self.fsq_scale, self.amp_scale, self.amp_L, self.std_L = fsq_scale, amp_scale, amp_L, std_L
        self.mean_range, self.logstd_range = mean_range, tuple(logstd_range)
        self.std_floor, self.aux_weight = std_floor, aux_weight
        self.morph_q = FSQ(levels=self.fsq_L, dim=self.nm, scale=fsq_scale)
        if mode == "learned":
            self.amp_q = FSQ(levels=[int(amp_L)], dim=1, scale=amp_scale)
            self.enc = PatchEncoder(self.nm + 1, d=d, n_layers=n_layers, knn=knn, pe_freq=pe_freq, ctx_dim=2)
            dz = self.nm + 1
            self.head_m = nn.Sequential(nn.Linear(dz, 64), nn.GELU(), nn.Linear(64, 1))
            self.head_s = nn.Sequential(nn.Linear(dz, 64), nn.GELU(), nn.Linear(64, 1))
        else:
            self.enc = PatchEncoder(self.nm, d=d, n_layers=n_layers, knn=knn, pe_freq=pe_freq)
            dz = self.nm
        self.dec = PatchDecoder(dz, width=dec_width, n_layers=dec_layers, pe_freq=pe_freq)

    @property
    def bits_per_site(self) -> float:
        b = math.log2(math.prod(self.fsq_L)) + math.log2(self.amp_L)
        return b + (math.log2(self.std_L) if self.mode == "stats" else 0.0)

    def _stats(self, val, mask):
        m = mask.float()
        cnt = m.sum(1, keepdim=True).clamp_min(1.0)
        mean = (val * m).sum(1, keepdim=True) / cnt
        std = ((((val - mean) ** 2) * m).sum(1, keepdim=True) / cnt + self.std_floor ** 2).sqrt()
        return mean, std

    @staticmethod
    def _uniform_q(x, lo, hi, L):
        """Uniform scalar quantizer with a straight-through gradient; returns (value, index)."""
        x = x.clamp(lo, hi)
        step = (hi - lo) / (L - 1)
        idx = torch.round((x - lo) / step)
        return x + (idx * step + lo - x).detach(), idx.long()

    def encode(self, pos, val, mask):
        mean, std = self._stats(val, mask)
        logstd = std.log()
        mk = mask.float()
        if self.mode == "learned":
            if self.patch_norm:
                resid = (val - mean) / std * mk
                ctx = torch.cat([mean, logstd], dim=-1)
            else:
                resid, ctx = val * mk, torch.zeros_like(torch.cat([mean, logstd], dim=-1))
            z = self.enc(pos, resid[..., None], mask, ctx=ctx)
            # FSQs in fp32 under bf16 autocast (z is already fp32: the encoder head runs in fp32 too); fp32 latents out
            mq, midx = run_fp32(self.morph_q, z[:, None, : self.nm])
            aq, aidx = run_fp32(self.amp_q, z[:, None, self.nm:])
            latent = torch.cat([mq[:, 0] * self.fsq_scale, aq[:, 0] * self.amp_scale], dim=-1)
            return dict(latent=latent, morph_idx=midx[:, 0], amp_idx=aidx[:, 0], mean=mean, logstd=logstd)
        mean_q, aidx = self._uniform_q(mean, -self.mean_range, self.mean_range, self.amp_L)
        ls_q, sidx = self._uniform_q(logstd, *self.logstd_range, self.std_L)
        std_q = ls_q.exp()
        resid = (val - mean_q) / std_q * mk
        z = self.enc(pos, resid[..., None], mask)
        mq, midx = run_fp32(self.morph_q, z[:, None, :])
        return dict(latent=mq[:, 0] * self.fsq_scale, morph_idx=midx[:, 0], amp_idx=aidx[:, 0],
                    std_idx=sidx[:, 0], mean_q=mean_q, std_q=std_q, mean=mean, logstd=logstd)

    def decode(self, enc, qpos, gate=None):
        z = enc["latent"]
        shape = self.dec(z, qpos) if gate is None else self.dec(z, qpos, gate)
        if self.mode == "learned":
            # stat heads read the quantized code in fp32 under bf16 autocast (the 1024-level amplitude code needs 10
            # significant bits); m + exp(s) * shape then promotes to fp32. Unchanged in fp32.
            m, s = run_fp32(self.head_m, z), run_fp32(self.head_s, z)
            if not self.patch_norm:
                return shape.float(), (m, s)
            return m + s.exp() * shape, (m, s)
        return enc["mean_q"] + enc["std_q"] * shape, None

    def forward(self, pos, val, mask, qpos=None):
        enc = self.encode(pos, val, mask)
        rec, heads = self.decode(enc, pos if qpos is None else qpos)
        return rec, enc, heads

    def loss(self, pos, val, mask):
        """L1 in field (z-scored) space -- the conv tokenizer's objective -- plus, in learned
        mode, the auxiliary pull of the decoded stats toward the true ones."""
        rec, enc, heads = self(pos, val, mask)
        m = mask.float()
        l_rec = ((rec - val).abs() * m).sum() / m.sum()
        aux = torch.zeros((), device=val.device)
        if heads is not None:
            aux = (heads[0] - enc["mean"]).abs().mean() + (heads[1] - enc["logstd"]).abs().mean()
        return l_rec + self.aux_weight * aux, rec, dict(l_rec=l_rec.detach(), aux=aux.detach())
