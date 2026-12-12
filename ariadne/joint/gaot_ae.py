"""GAOT's MAGNO encoder + MAGNO decoder as a point-cloud tokenizer (autoencoder), WITHOUT the ViT processor: the
continuous / quantized GAOT baseline of the Ariadne paper (professor's requirement 4, 15 Oct 2026; design 24 Oct 2026).

  points x (N, d) + field values y (N, F)   (y = Ariadne's FieldCodec space: manifest norm + the run's transform)
    --> MAGNOEncoder (GAOT, unchanged)       latent tokens (T, C) at the OCCUPIED nodes of a regular lattice
    --> Linear(C, 9) --> bottleneck          arm "vq": Ariadne's quantizer (cosine VQ 8,192 x 8 + amplitude FSQ 1,024
                                             = 23.00 bits / token, exactly patch_encoder_context.quantize);
                                             arm "cont": identity (9 continuous floats / token)
    --> [arm C only: a small processor over the tokens, decoder side]
    --> Linear(9, C) --> MAGNODecoder (GAOT, unchanged) at the query points --> y_hat (N, F)

All fields of an item are coded JOINTLY in one token per lattice node (GAOT's design), whereas Ariadne codes one token per
leaf per field; the lattice spacing h of a dataset is chosen so that the mean number of occupied nodes matches Ariadne's
leaves x fields at n_max 32 (scripts/joint/gaot_ae_budget.py).

Lattice: GAOT places latent tokens on a regular grid over the domain (latent_tokens_size, linspace over the bounding
box). Here the grid is the infinite lattice h Z^d in the dataset's normalised coordinates (dataset bbox centre at 0, the
longest half side = 1, the same scale on every axis, so the ball radius is isotropic in physical units). Only the nodes
with at least one point within the radius r carry tokens. That is exact for GAOT, not an approximation: an empty node's
encoder output is a constant, and the decoder reads only nodes within r of a query, which (queries = the item's points)
are occupied. So the token count is the number of occupied nodes, and every point sees >= 1 node when r >= sqrt(d)/2 h.
Neighbourhoods are exact radius balls, computed here on the lattice (MAGNO precompute_edges=True).

Batching: several items are concatenated into one graph (explicit CSR, so the overlapping coordinates of different
items never interact). GAOT's statistical geometric embedding standardises its features over the queries of ONE
geometry; GeoEmbedPerItem keeps that per item.

GAOT code (~/GAOT, commit 549c5a5, no licence declared) is imported, not copied: set GAOT_SRC to its root.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

GAOT_SRC = os.environ.get("GAOT_SRC", "/path/to/home/GAOT")
if GAOT_SRC not in sys.path:
    sys.path.insert(0, GAOT_SRC)
from src.model.layers.agno import AGNO   # noqa: E402  (GAOT)
from src.model.layers.magno import MAGNOConfig, MAGNODecoder, MAGNOEncoder   # noqa: E402  (GAOT)

from ariadne.joint.vq import CosineVQ   # noqa: E402

BITS_PER_TOKEN = math.log2(8192) + math.log2(1024)      # 23.00, = model.bits_per_token of Ariadne's final config
Z_DIM = 9                                                # Ariadne's token width: 8 morphology + 1 amplitude channel
KEY_BITS = 18                                            # lattice index bits per axis in the node key
KEY_OFF = 1 << (KEY_BITS - 1)


# ──────────────────────────────────────────────────────────────────────────────
# Lattice neighbourhoods
# ──────────────────────────────────────────────────────────────────────────────
def _offsets(rho, d, device):
    lo, hi = -int(math.floor(rho)), int(math.ceil(rho))
    r = torch.arange(lo, hi + 1, device=device)
    return torch.stack(torch.meshgrid(*([r] * d), indexing="ij"), dim=-1).reshape(-1, d)


@torch.no_grad()
def lattice_pairs(x, h, r, chunk=1 << 17):
    """Pairs (point p, lattice node k) with |x_p - h k| <= r, point-major, for normalised coords x (N, d).
    -> pt (E,) int64, node (E, d) int64 lattice indices."""
    N, d = x.shape
    rho = r / h
    off = _offsets(rho, d, x.device)                       # (O, d)
    pts, nodes = [], []
    for a in range(0, N, chunk):
        u = x[a:a + chunk].double() / h
        base = torch.floor(u).long()
        k = base[:, None, :] + off[None]                   # (n, O, d)
        dist2 = ((k.double() - u[:, None, :]) ** 2).sum(-1)
        ok = dist2 <= rho * rho * (1 + 1e-9)
        pi, oi = ok.nonzero(as_tuple=True)
        pts.append(pi + a)
        nodes.append(k[pi, oi])
    return torch.cat(pts), torch.cat(nodes)


def node_key(node, item):
    """Unique int64 key per (item, lattice node): 18 bits per axis, the item id above."""
    d = node.shape[1]
    if bool((node.abs() >= KEY_OFF - 1).any()):
        raise ValueError("lattice index out of the key range: the spacing h is too small for the normalised domain")
    key = torch.zeros(node.shape[0], dtype=torch.long, device=node.device)
    for j in range(d):
        key |= (node[:, j] + KEY_OFF) << (KEY_BITS * j)
    return key | (item.long() << (KEY_BITS * d))


@torch.no_grad()
def build_graph(xs, h, r):
    """Concatenated graph of a list of items' normalised point sets xs [(N_i, d)] (same device).
    -> dict: x (N, d) f32, lat (T, d) f32 occupied-node coordinates, enc / dec CSR dicts (GAOT's neighbors_index /
    neighbors_row_splits), pt_ptr (B+1,), tok_ptr (B+1,), n_tok per item (B,) and the point / token item ids."""
    dev = xs[0].device
    d = xs[0].shape[1]
    pts, keys, n_pts = [], [], []
    a = 0
    for b, x in enumerate(xs):
        p, k = lattice_pairs(x, h, r)
        if p.numel() == 0 or int(torch.unique(p).numel()) != x.shape[0]:
            raise RuntimeError(f"item {b}: a point has no lattice node within r = {r} (need r >= sqrt(d)/2 h)")
        pts.append(p + a)
        keys.append(node_key(k, torch.full((k.shape[0],), b, device=dev)))
        n_pts.append(x.shape[0])
        a += x.shape[0]
    pt = torch.cat(pts)
    key = torch.cat(keys)
    ukey, tok = torch.unique(key, return_inverse=True)     # sorted by key: grouped by item (item id in the top bits)
    T = int(ukey.numel())
    mask = (1 << KEY_BITS) - 1
    lat = torch.stack([((ukey >> (KEY_BITS * j)) & mask) - KEY_OFF for j in range(d)], dim=-1).float() * h
    tok_item = ukey >> (KEY_BITS * d)
    B = len(xs)
    n_tok = torch.bincount(tok_item, minlength=B)
    tok_ptr = torch.zeros(B + 1, dtype=torch.long, device=dev)
    tok_ptr[1:] = torch.cumsum(n_tok, 0)
    N = a
    # decoder CSR: queries = points (pairs are point-major already), neighbours = tokens
    cnt_p = torch.bincount(pt, minlength=N)
    dec_rs = torch.zeros(N + 1, dtype=torch.long, device=dev)
    dec_rs[1:] = torch.cumsum(cnt_p, 0)
    # encoder CSR: queries = tokens, neighbours = points
    order = torch.argsort(tok, stable=True)
    cnt_t = torch.bincount(tok, minlength=T)
    enc_rs = torch.zeros(T + 1, dtype=torch.long, device=dev)
    enc_rs[1:] = torch.cumsum(cnt_t, 0)
    pt_ptr = torch.zeros(B + 1, dtype=torch.long, device=dev)
    pt_ptr[1:] = torch.cumsum(torch.tensor(n_pts, device=dev), 0)
    return dict(x=torch.cat(xs).float(), lat=lat, n_tok=n_tok, tok_ptr=tok_ptr, pt_ptr=pt_ptr, n_edges=int(pt.numel()),
                enc=dict(neighbors_index=pt[order], neighbors_row_splits=enc_rs),
                dec=dict(neighbors_index=tok, neighbors_row_splits=dec_rs))


@torch.no_grad()
def occupied_count(x, h, r):
    """Number of occupied lattice nodes of one item (budget calibration)."""
    _, k = lattice_pairs(x, h, r)
    return int(torch.unique(node_key(k, torch.zeros(k.shape[0], dtype=torch.long, device=k.device))).numel())


# ──────────────────────────────────────────────────────────────────────────────
# Per-item geometric embedding
# ──────────────────────────────────────────────────────────────────────────────
def eigvalsh_small(a):
    """Eigenvalues (ascending, like torch.linalg.eigvalsh) of symmetric 2x2 / 3x3 matrices in closed form (float64
    inside). GAOT's statistical geometric embedding calls eigvalsh on one 3x3 covariance per query; batched CUDA eigvalsh
    asks cuSOLVER for a workspace of ~8 GiB per 32k matrices (OOM on 3D surfaces), this needs none."""
    n = a.shape[-1]
    x = a.double()
    if n == 2:
        m = 0.5 * (x[..., 0, 0] + x[..., 1, 1])
        d = torch.sqrt((0.5 * (x[..., 0, 0] - x[..., 1, 1])) ** 2 + x[..., 0, 1] ** 2)
        return torch.stack([m - d, m + d], -1).to(a.dtype)
    if n != 3:
        return _EIGVALSH(a)
    # Smith (1961): trigonometric solution of the characteristic cubic
    p1 = x[..., 0, 1] ** 2 + x[..., 0, 2] ** 2 + x[..., 1, 2] ** 2
    q = (x[..., 0, 0] + x[..., 1, 1] + x[..., 2, 2]) / 3
    p2 = (x[..., 0, 0] - q) ** 2 + (x[..., 1, 1] - q) ** 2 + (x[..., 2, 2] - q) ** 2 + 2 * p1
    p = torch.sqrt(p2 / 6)
    eye = torch.eye(3, dtype=x.dtype, device=x.device)
    b = (x - q[..., None, None] * eye) / torch.where(p > 0, p, torch.ones_like(p))[..., None, None]
    r = (torch.linalg.det(b) / 2).clamp(-1.0, 1.0)
    phi = torch.acos(r) / 3
    e1 = q + 2 * p * torch.cos(phi)
    e3 = q + 2 * p * torch.cos(phi + 2 * math.pi / 3)
    e2 = 3 * q - e1 - e3
    return torch.stack([e3, e2, e1], -1).to(a.dtype)


_EIGVALSH = torch.linalg.eigvalsh


class _SmallEigvalsh:
    """Context: torch.linalg.eigvalsh -> eigvalsh_small (only around GAOT's geometric embedding)."""

    def __enter__(self):
        torch.linalg.eigvalsh = eigvalsh_small

    def __exit__(self, *exc):
        torch.linalg.eigvalsh = _EIGVALSH


class GeoEmbedPerItem(nn.Module):
    """Wraps GAOT's GeometricEmbedding: with segments set (list of (q0, q1, d0, d1): query and data index ranges of one
    item), the embedding runs per item, so its feature standardisation over the queries is per geometry, as in GAOT.
    Its eigvalsh runs in closed form (eigvalsh_small)."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.segments = None

    def forward(self, input_geom, latent_queries, spatial_nbrs):
        with _SmallEigvalsh():
            if self.segments is None or len(self.segments) == 1:
                return self.inner(input_geom, latent_queries, spatial_nbrs)
            idx, rs = spatial_nbrs["neighbors_index"], spatial_nbrs["neighbors_row_splits"]
            out = []
            for q0, q1, d0, d1 in self.segments:
                e0, e1 = int(rs[q0]), int(rs[q1])
                nb = dict(neighbors_index=idx[e0:e1] - d0, neighbors_row_splits=rs[q0:q1 + 1] - rs[q0])
                out.append(self.inner(input_geom[d0:d1], latent_queries[q0:q1], nb))
            return torch.cat(out)


class ChunkedAGNO(nn.Module):
    """Wraps GAOT's AGNO: graphs with more than max_edges edges run in chunks of query rows (CSR rows; the attention
    softmax and the reduction are per row, so the result is identical), each chunk under activation checkpointing when
    gradients are on, so only one chunk's per-edge activations are alive in backward."""

    def __init__(self, inner, max_edges=1 << 18):
        super().__init__()
        self.inner, self.max_edges = inner, int(max_edges)

    def forward(self, y, neighbors, x=None, f_y=None, weights=None):
        idx, rs = neighbors["neighbors_index"], neighbors["neighbors_row_splits"]
        if idx.numel() <= self.max_edges or weights is not None:
            return self.inner(y, neighbors, x=x, f_y=f_y, weights=weights)
        x = y if x is None else x
        Q = rs.numel() - 1
        # query boundaries: cumulative edge counts cut every max_edges (>= 1 row per chunk)
        cuts = torch.searchsorted(rs, torch.arange(self.max_edges, int(rs[-1]), self.max_edges, device=rs.device))
        bounds = torch.unique(torch.cat([cuts.new_zeros(1), cuts.clamp(1, Q), cuts.new_full((1,), Q)])).tolist()
        grad = torch.is_grad_enabled()
        outs = []
        for q0, q1 in zip(bounds[:-1], bounds[1:]):
            e0, e1 = rs[q0], rs[q1]
            sub = dict(neighbors_index=idx[e0:e1], neighbors_row_splits=rs[q0:q1 + 1] - e0)

            def run(xq, fy, sub=sub):
                return self.inner(y, sub, x=xq, f_y=fy)
            outs.append(checkpoint(run, x[q0:q1], f_y, use_reentrant=False) if grad else run(x[q0:q1], f_y))
        return torch.cat(outs, dim=1 if (f_y is not None and f_y.ndim == 3) else 0)


# ──────────────────────────────────────────────────────────────────────────────
# Bottleneck
# ──────────────────────────────────────────────────────────────────────────────
class Quant23(nn.Module):
    """Ariadne's per-token quantizer on a 9-dim code z: cosine VQ (8,192 codes x 8, EMA codebook, commitment beta 0.25,
    dead-code restarts) on z[:, :8] and the 1,024-level amplitude FSQ on z[:, 8]; latent = [code * 10, amp * 0.1], the
    same arithmetic as patch_encoder_context.quantize with Ariadne's tok_kw (fsq_scale 10, amp_scale 0.1)."""

    def __init__(self, num_codes=8192, dim=8, amp_L=1024, fsq_scale=10.0, amp_scale=0.1, beta=0.25):
        super().__init__()
        from ariadne.model.building_blocks.quantizers.fsq_quant import FSQ
        self.nm, self.fsq_scale, self.amp_scale = int(dim), float(fsq_scale), float(amp_scale)
        self.morph_q = CosineVQ(num_codes=num_codes, dim=dim, scale=fsq_scale, beta=beta)
        self.amp_q = FSQ(levels=[int(amp_L)], dim=1, scale=amp_scale)
        self.codebook_size, self.amp_L = int(num_codes), int(amp_L)

    def forward(self, z):
        z = z.float()
        mq, midx = self.morph_q(z[:, None, : self.nm])
        aq, aidx = self.amp_q(z[:, None, self.nm:])
        latent = torch.cat([mq[:, 0] * self.fsq_scale, aq[:, 0] * self.amp_scale], dim=-1)
        return latent, midx[:, 0], aidx[:, 0]

    def pop_commit(self):
        return self.morph_q.pop_commit()


class TokenProcessor(nn.Module):
    """Arm C: a small processor on the decoder side of the bottleneck: pre-LN transformer blocks with attention among
    the tokens of one item within a radius (a few lattice spacings), relative-position bias by an MLP of the offset."""

    def __init__(self, dim, n_layers=2, heads=4, radius=3.0):
        super().__init__()
        self.radius = float(radius)
        self.blocks = nn.ModuleList()
        for _ in range(n_layers):
            self.blocks.append(nn.ModuleDict(dict(
                ln1=nn.LayerNorm(dim), qkv=nn.Linear(dim, 3 * dim), out=nn.Linear(dim, dim),
                pos=nn.Sequential(nn.Linear(4, 32), nn.GELU(), nn.Linear(32, heads)),
                ln2=nn.LayerNorm(dim), mlp=nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim)))))
        self.heads = heads
        for b in self.blocks:
            nn.init.zeros_(b["out"].weight); nn.init.zeros_(b["out"].bias)
            nn.init.zeros_(b["mlp"][-1].weight); nn.init.zeros_(b["mlp"][-1].bias)

    def forward(self, f, lat, tok_ptr, h):
        """f (T, C) token features, lat (T, d) coordinates, tok_ptr (B+1,): tokens of item b = [ptr[b], ptr[b+1])."""
        from torch_scatter import scatter_max, scatter_sum
        src, dst = [], []
        rad = self.radius * h
        for b in range(len(tok_ptr) - 1):
            a, e = int(tok_ptr[b]), int(tok_ptr[b + 1])
            p, k = lattice_pairs(lat[a:e], h, rad)
            # neighbour tokens = occupied nodes among the lattice nodes in the ball
            key_all = node_key(k, torch.zeros(len(p), dtype=torch.long, device=f.device))
            key_tok = node_key(torch.round(lat[a:e] / h).long(), torch.zeros(e - a, dtype=torch.long, device=f.device))
            order = torch.argsort(key_tok)
            pos = torch.searchsorted(key_tok[order], key_all).clamp_max(e - a - 1)
            hit = key_tok[order][pos] == key_all
            src.append(order[pos[hit]] + a)
            dst.append(p[hit] + a)
        src, dst = torch.cat(src), torch.cat(dst)
        d = lat.shape[1]
        rel = (lat[src] - lat[dst]) / rad
        rel = torch.cat([rel, rel.new_zeros(rel.shape[0], 3 - d)], -1) if d < 3 else rel
        rel = torch.cat([rel, rel.norm(dim=-1, keepdim=True)], -1)
        T, C = f.shape
        H = self.heads
        for b in self.blocks:
            q, kk, v = b["qkv"](b["ln1"](f)).view(T, 3, H, C // H).unbind(1)
            logit = (q[dst] * kk[src]).sum(-1) / math.sqrt(C // H) + b["pos"](rel)            # (E, H)
            mx = scatter_max(logit, dst, dim=0, dim_size=T)[0]
            w = (logit - mx[dst]).exp()
            den = scatter_sum(w, dst, dim=0, dim_size=T)
            att = scatter_sum(w[..., None] * v[src], dst, dim=0, dim_size=T) / den[..., None].clamp_min(1e-12)
            f = f + b["out"](att.reshape(T, C))
            f = f + b["mlp"](b["ln2"](f))
        return f


# ──────────────────────────────────────────────────────────────────────────────
# The autoencoder
# ──────────────────────────────────────────────────────────────────────────────
DEFAULT_MAGNO = dict(hidden_size=64, mlp_layers=3, lifting_channels=64, transform_type="linear", use_attention=True,
                     attention_type="cosine", use_geoembed=True, embedding_method="statistical", scales=[1.0])


class GaotAE(nn.Module):
    def __init__(self, n_fields, dim, h, radius_ratio=1.04, arm="vq", magno=None, processor=None, agno_chunk=1 << 18):
        """h: lattice spacing (normalised units); radius r = radius_ratio * h (GAOT's examples: r = 0.033 on a
        64 x 64 grid over [-1, 1]^2, i.e. 1.04 spacings). arm: "vq" (23-bit tokens) | "cont" (9 continuous floats).
        processor: None or dict(n_layers, heads, radius) (arm C). agno_chunk: max edges per checkpointed AGNO chunk
        (memory only, identical results; 0 / None = off)."""
        super().__init__()
        mk = dict(DEFAULT_MAGNO, **(magno or {}))
        self.cfg = dict(n_fields=int(n_fields), dim=int(dim), h=float(h), radius_ratio=float(radius_ratio), arm=arm,
                        magno=mk, processor=processor, agno_chunk=agno_chunk)
        self.h, self.r = float(h), float(radius_ratio) * float(h)
        if self.r < math.sqrt(dim) / 2 * self.h:
            raise ValueError(f"radius {radius_ratio} h does not cover the lattice cell (need >= sqrt(d)/2 h)")
        mc = MAGNOConfig(coord_dim=int(dim), radius=self.r, precompute_edges=True, **mk)
        C = int(mk["lifting_channels"])
        self.encoder = MAGNOEncoder(in_channels=int(n_fields), out_channels=C, config=mc)
        self.decoder = MAGNODecoder(in_channels=C, out_channels=int(n_fields), config=mc)
        if mc.transform_type in ("nonlinear", "nonlinear_kernelonly"):
            # GAOT bug (commit 549c5a5): MAGNOEncoder sizes the nonlinear kernel input for the RAW input channels, but
            # its AGNO receives the LIFTED features (lifting_channels wide), so the option crashes unless the two are
            # equal. Rebuild the encoder's AGNO with the correct input width (the decoder's is already consistent).
            kd = self.encoder._compute_kernel_coord_dim()
            self.encoder.agno = AGNO(channel_mlp_layers=[2 * kd + C] + [mc.hidden_size] * mc.mlp_layers + [C],
                                     transform_type=mc.transform_type, use_attn=mc.use_attention,
                                     attention_type=mc.attention_type, coord_dim=kd,
                                     use_torch_scatter=mc.use_torch_scatter)
        chunk = int(agno_chunk) if agno_chunk else 1 << 62          # always wrapped: state-dict keys do not depend on it
        self.encoder.agno = ChunkedAGNO(self.encoder.agno, chunk)
        self.decoder.agno = ChunkedAGNO(self.decoder.agno, chunk)
        if mk.get("use_geoembed", True):
            self.encoder.geoembed = GeoEmbedPerItem(self.encoder.geoembed)
            self.decoder.geoembed = GeoEmbedPerItem(self.decoder.geoembed)
        self.to_z = nn.Linear(C, Z_DIM)
        self.from_z = nn.Linear(Z_DIM, C)
        if arm not in ("vq", "cont"):
            raise ValueError(f"unknown arm {arm!r}")
        self.quant = Quant23() if arm == "vq" else None
        self.proc = TokenProcessor(C, **processor) if processor else None

    def config(self):
        return dict(self.cfg)

    @classmethod
    def from_config(cls, c):
        return cls(c["n_fields"], c["dim"], c["h"], c["radius_ratio"], c["arm"], c["magno"], c.get("processor"),
                   c.get("agno_chunk", 1 << 18))

    def graph(self, xs):
        return build_graph(xs, self.h, self.r)

    def _segments(self, g, enc):
        tp, pp = g["tok_ptr"].tolist(), g["pt_ptr"].tolist()
        B = len(tp) - 1
        if enc:      # queries = tokens, data = points
            return [(tp[b], tp[b + 1], pp[b], pp[b + 1]) for b in range(B)]
        return [(pp[b], pp[b + 1], tp[b], tp[b + 1]) for b in range(B)]

    def bottleneck(self, f):
        """-> latent (T, 9) fp32, morph_idx, amp_idx (None for "cont")."""
        z = self.to_z(f).float()
        if self.quant is None:
            return z, None, None
        return self.quant(z)

    def encode(self, g, vals):
        if isinstance(self.encoder.geoembed, GeoEmbedPerItem):
            self.encoder.geoembed.segments = self._segments(g, enc=True)
        return self.encoder(x_coord=g["x"], pndata=vals[None], latent_tokens_coord=g["lat"],
                            encoder_nbrs=[g["enc"]])[0]

    def decode(self, g, latent):
        """Decode at every point of the graph. (No query subsampling: GAOT's decoder geometric embedding standardises
        its features over ALL query points of a geometry, so a subset would change the function.)"""
        f = self.from_z(latent)
        if self.proc is not None:
            f = self.proc(f, g["lat"], g["tok_ptr"], self.h)
        if isinstance(self.decoder.geoembed, GeoEmbedPerItem):
            self.decoder.geoembed.segments = self._segments(g, enc=False)
        return self.decoder(latent_tokens_coord=g["lat"], rndata=f[None], query_coord=g["x"],
                            decoder_nbrs=[g["dec"]])[0]

    def forward(self, g, vals):
        f = self.encode(g, vals)
        latent, mi, ai = self.bottleneck(f)
        out = self.decode(g, latent)
        return out, dict(morph_idx=mi, amp_idx=ai)

    def pop_commit(self):
        return self.quant.pop_commit() if self.quant is not None else None


def n_params(m):
    return int(sum(p.numel() for p in m.parameters()))


# ──────────────────────────────────────────────────────────────────────────────
# Arm N: GAOT in its natural setup (no bit matching)
# ──────────────────────────────────────────────────────────────────────────────
# GAOT as published, trained as an identity map: its own regular latent grid over the domain (per-axis [-1, 1] scaling),
# continuous lifting_channels-wide tokens (no bottleneck, no quantizer) and its ViT processor between encoder and decoder.
# 2D = the GAOT repository's examples (64 x 64 tokens, r 0.033, MAGNO hidden 64 x 3 layers, lifting 64, geometric
# embedding in encoder and decoder, ViT patch 2 / hidden 256 / 3 layers / absolute positions). 3D = GAOT-3D's published
# DrivAerNet config (config/examples/drivaernet/pressure.yaml): 64 x 64 x 32 tokens (32 on the shortest bbox axis), r 0.033,
# lifting 32, geometric embedding in the encoder only, 'bidirectional' neighbours (radius pairs + every point's nearest
# token), decoder projection MLP with 256 hidden channels, positions as extra encoder inputs, ViT patch 2 / hidden 256 /
# 10 layers / 8 heads / RoPE. GAOT-3D's own code base is not used: its settings are applied to GAOT's layers.
NATURAL = {
    2: dict(grid=(64, 64), radius=0.033, magno=dict(hidden_size=64, mlp_layers=3, lifting_channels=64),
            geoembed=(True, True), neighbors="radius", projection_hidden=None, pos_input=False,
            transformer=dict(patch_size=2, hidden_size=256, num_layers=3, positional_embedding="absolute")),
    3: dict(grid=(64, 64, 32), radius=0.033, magno=dict(hidden_size=64, mlp_layers=3, lifting_channels=32),
            geoembed=(True, False), neighbors="bidirectional", projection_hidden=256, pos_input=True,
            transformer=dict(patch_size=2, hidden_size=256, num_layers=10, positional_embedding="rope")),
}


def natural_grid(dim, extent):
    """GAOT's latent grid shape for a dataset with bbox extents `extent` (axis order of the data)."""
    g = list(NATURAL[dim]["grid"])
    if dim == 3:                       # GAOT-3D's 64 x 64 x 32: the 32 goes to the shortest axis
        g = [64, 64, 64]
        g[int(np.argmin(extent))] = 32
    return tuple(g)


@torch.no_grad()
def grid_pairs(xn, shape, r, nearest, chunk=1 << 17):
    """Pairs (point, grid token) for points xn (N, d) in [-1, 1]^d and the grid linspace(-1, 1, n_j) per axis (row-major
    token index, GAOT's meshgrid 'ij' order): |x - g| <= r, plus every point's nearest token when nearest=True (GAOT-3D
    'bidirectional') or for points with no token within r (outside the training bbox). -> pt (E,), tok (E,) unique."""
    N, d = xn.shape
    n = torch.tensor(shape, device=xn.device)
    hs = 2.0 / (n - 1).double()
    u = (xn.double() + 1) / hs                                          # grid-index coordinates
    rho = (r / hs).tolist()
    rngs = [torch.arange(-int(math.floor(p)), int(math.ceil(p)) + 1, device=xn.device) for p in rho]
    off = torch.stack(torch.meshgrid(*rngs, indexing="ij"), -1).reshape(-1, d)
    strides = torch.tensor([int(np.prod(shape[j + 1:])) for j in range(d)], device=xn.device)
    pts, toks = [], []
    for a in range(0, N, chunk):
        ua = u[a:a + chunk]
        k = torch.floor(ua).long()[:, None, :] + off[None]
        inb = ((k >= 0) & (k < n)).all(-1)
        g = k.double() * hs - 1
        ok = inb & (((g - xn[a:a + chunk, None, :].double()) ** 2).sum(-1) <= r * r * (1 + 1e-9))
        pi, oi = ok.nonzero(as_tuple=True)
        pts.append(pi + a); toks.append((k[pi, oi] * strides).sum(-1))
        kn = torch.round(ua).long().clamp(min=torch.zeros_like(n), max=n - 1)
        need = torch.ones(len(ua), dtype=torch.bool, device=xn.device) if nearest else ~ok.any(1)
        ni = need.nonzero()[:, 0]
        pts.append(ni + a); toks.append((kn[ni] * strides).sum(-1))
    pt, tok = torch.cat(pts), torch.cat(toks)
    G = int(np.prod(shape))
    key = torch.unique(pt * G + tok)                                    # sorted: point-major, de-duplicated
    return key // G, key % G


class GaotNatural(nn.Module):
    """Arm N (see NATURAL): MAGNO encoder -> GAOT ViT processor -> MAGNO decoder on GAOT's full latent grid."""

    def __init__(self, n_fields, dim, grid, agno_chunk=1 << 20, **over):
        super().__init__()
        from src.model.gaot import GAOT
        from src.model.layers.attn import AttentionConfig, Transformer, TransformerConfig
        from src.model.layers.mlp import ChannelMLP
        cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in NATURAL[dim].items()}
        cfg.update(over)
        cfg["grid"] = tuple(grid)
        self.cfg = dict(n_fields=int(n_fields), dim=int(dim), agno_chunk=agno_chunk, **cfg)
        self.coord_dim, self.grid, self.r = int(dim), tuple(int(g) for g in grid), float(cfg["radius"])
        self.H, self.W = self.grid[0], self.grid[1]
        self.D = self.grid[2] if dim == 3 else None
        self.n_grid = int(np.prod(self.grid))
        self.pos_input, self.nearest = bool(cfg["pos_input"]), cfg["neighbors"] == "bidirectional"
        mk = dict(DEFAULT_MAGNO, **cfg["magno"])
        mk.pop("use_geoembed", None)
        C = self.node_latent_size = int(mk["lifting_channels"])
        enc_c = MAGNOConfig(coord_dim=dim, radius=self.r, precompute_edges=True, use_geoembed=cfg["geoembed"][0], **mk)
        dec_c = MAGNOConfig(coord_dim=dim, radius=self.r, precompute_edges=True, use_geoembed=cfg["geoembed"][1], **mk)
        self.encoder = MAGNOEncoder(in_channels=int(n_fields) + (dim if self.pos_input else 0), out_channels=C, config=enc_c)
        self.decoder = MAGNODecoder(in_channels=C, out_channels=int(n_fields), config=dec_c)
        if cfg["projection_hidden"]:                    # GAOT-3D projection_channels
            self.decoder.projection = ChannelMLP(in_channels=C, hidden_channels=int(cfg["projection_hidden"]),
                                                 out_channels=int(n_fields), n_layers=2)
        chunk = int(agno_chunk) if agno_chunk else 1 << 62
        self.encoder.agno = ChunkedAGNO(self.encoder.agno, chunk)
        self.decoder.agno = ChunkedAGNO(self.decoder.agno, chunk)
        for m in (self.encoder, self.decoder):
            if m.use_geoembed:
                m.geoembed = GeoEmbedPerItem(m.geoembed)
        tc = dict(cfg["transformer"])
        self.patch_size = P = int(tc["patch_size"])
        pv = P ** dim
        self.patch_linear = nn.Linear(pv * C, pv * C)
        self.positional_embedding_name = tc.get("positional_embedding", "absolute")
        self.positions = GAOT._get_patch_positions(self)
        self.processor = Transformer(input_size=C * pv, output_size=C * pv,
                                     config=TransformerConfig(attn_config=AttentionConfig(), **tc))
        self._process = GAOT.process
        self._abs = GAOT._compute_absolute_embeddings
        self.quant = None

    def _compute_absolute_embeddings(self, positions, embed_dim):      # used by GAOT.process
        return self._abs(self, positions, embed_dim)

    def config(self):
        return dict(self.cfg, arm="natural")

    @torch.no_grad()
    def graph(self, xs):
        """Concatenated graph: every item gets the full grid (n_grid tokens); empty rows stay in the encoder CSR."""
        dev = xs[0].device
        G = self.n_grid
        axes = [torch.linspace(-1, 1, g, device=dev) for g in self.grid]
        lat1 = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, self.coord_dim)
        pts, toks, n_pts, occ = [], [], [], []
        a = 0
        for b, x in enumerate(xs):
            p, t = grid_pairs(x, self.grid, self.r, self.nearest)
            pts.append(p + a); toks.append(t + b * G)
            occ.append(int(torch.unique(t).numel()))
            n_pts.append(x.shape[0]); a += x.shape[0]
        pt, tok = torch.cat(pts), torch.cat(toks)
        B, N, T = len(xs), a, G * len(xs)
        cnt_p = torch.bincount(pt, minlength=N)
        dec_rs = torch.zeros(N + 1, dtype=torch.long, device=dev); dec_rs[1:] = torch.cumsum(cnt_p, 0)
        order = torch.argsort(tok, stable=True)
        enc_rs = torch.zeros(T + 1, dtype=torch.long, device=dev); enc_rs[1:] = torch.cumsum(torch.bincount(tok, minlength=T), 0)
        pt_ptr = torch.zeros(B + 1, dtype=torch.long, device=dev); pt_ptr[1:] = torch.cumsum(torch.tensor(n_pts, device=dev), 0)
        tok_ptr = torch.arange(B + 1, device=dev) * G
        return dict(x=torch.cat(xs).float(), lat=lat1.repeat(B, 1), n_tok=torch.full((B,), G, device=dev),
                    n_occ=torch.tensor(occ, device=dev), tok_ptr=tok_ptr, pt_ptr=pt_ptr, n_edges=int(pt.numel()),
                    enc=dict(neighbors_index=pt[order], neighbors_row_splits=enc_rs),
                    dec=dict(neighbors_index=tok, neighbors_row_splits=dec_rs))

    def _segments(self, g, enc):
        return GaotAE._segments(self, g, enc)

    def forward(self, g, vals):
        x = g["x"]
        inp = torch.cat([vals, x], -1) if self.pos_input else vals
        if isinstance(self.encoder.geoembed, GeoEmbedPerItem):
            self.encoder.geoembed.segments = self._segments(g, enc=True)
        f = self.encoder(x_coord=x, pndata=inp[None], latent_tokens_coord=g["lat"], encoder_nbrs=[g["enc"]])[0]
        B = len(g["tok_ptr"]) - 1
        f = self._process(self, f.view(B, self.n_grid, -1)).reshape(B * self.n_grid, -1)
        if self.decoder.use_geoembed and isinstance(self.decoder.geoembed, GeoEmbedPerItem):
            self.decoder.geoembed.segments = self._segments(g, enc=False)
        out = self.decoder(latent_tokens_coord=g["lat"], rndata=f[None], query_coord=x, decoder_nbrs=[g["dec"]])[0]
        return out, dict(morph_idx=None, amp_idx=None)

    def pop_commit(self):
        return None
