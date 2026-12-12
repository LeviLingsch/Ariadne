"""Data-free training data for patch autoencoders.

Each sample is one PATCH: a set of points in the canonical cube [-1, 1]^3 carrying the
values of a random analytic field. Because the field is analytic it can also be
evaluated at arbitrary QUERY points, so the decoder can be trained as a genuine neural
field (reconstruct anywhere in the patch, not only at the input points) -- something a
grid dataset cannot supply.

Point configurations are a mixture of
  * explicit s^3 grids at cell centres (s in grid_sizes): exactly how a p^3 patch carved
    from a regular grid is presented at test time (see grid_cell_centers), and
  * random uniform clouds of n_min..n_max points: the point-cloud / mesh regime.

Fields are  offset + scale * normalize(w_g * gradient + w_m * fourier + w_s * steps):
  * gradient : a random linear ramp. Inside a small patch most real fields are close to
               linear, so this component matters more than it looks.
  * fourier  : 0..k_max plane waves, |f| log-uniform in [f_min, f_max] cycles per canonical
               unit, amplitude ~ |f|^-beta with beta random, random directions and phases.
  * steps    : 0..max_steps smoothed half-space steps H(n.x - c) with widths from sharp to
               smooth -- a stand-in for shocks and contact discontinuities.
Each component is normalised to unit std over the patch's INPUT points before mixing, so
the mixture weights control shape rather than being dominated by whichever component
happens to be large. The total fluctuation is then scaled to a log-uniform target and a
wide random DC offset is added: in z-scored real data a small patch is typically a large
offset carrying a tiny fluctuation, and the generator has to cover that.

Frequency units: a p^3 grid patch spans p cells across 2 canonical units, so the grid
Nyquist (0.5 cycles/cell) sits at p/4 cycles per canonical unit -- 0.5 for p=2, 1.0 for
p=4. f_max=1.5 covers both with margin.
"""
from __future__ import annotations

import math

import torch


def grid_cell_centers(s: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """Cell centres of an s^3 patch in canonical [-1, 1]^3 coordinates, shape (s^3, 3).

    Ordering is C-order over (d, h, w) -- first coordinate varies slowest -- which is the
    order a (d, h, w) volume patch flattens to. The evaluation carves real grids with
    this exact function, which is what makes "train on random points, test on explicit
    grid patches" consistent."""
    c = -1.0 + (2.0 * torch.arange(s, device=device, dtype=dtype) + 1.0) / s
    a, b, e = torch.meshgrid(c, c, c, indexing="ij")
    return torch.stack([a, b, e], dim=-1).reshape(-1, 3)


def _unit(v: torch.Tensor) -> torch.Tensor:
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _loguniform(shape, lo, hi, device):
    return torch.empty(shape, device=device).uniform_(math.log(lo), math.log(hi)).exp()


class SyntheticPatchSampler:
    def __init__(
        self,
        n_min: int = 4,
        n_max: int = 64,
        grid_sizes=(2, 3, 4),
        p_grid: float = 0.5,
        grid_jitter: float = 0.0,
        n_query: int = 32,
        k_max: int = 8,
        p_no_modes: float = 0.25,
        f_min: float = 0.05,
        f_max: float = 1.5,
        beta_range=(0.0, 2.0),
        p_step: float = 0.3,
        max_steps: int = 3,
        width_range=(0.01, 0.5),
        offset_std: float = 1.5,
        scale_range=(0.01, 2.0),
        device="cpu",
    ):
        if max(s ** 3 for s in grid_sizes) > n_max:
            raise ValueError(f"grid sizes {grid_sizes} need up to {max(s**3 for s in grid_sizes)} points > n_max={n_max}")
        self.__dict__.update({k: v for k, v in locals().items() if k != "self"})
        self.device = torch.device(device)
        self._grids = [grid_cell_centers(s, device=self.device) for s in grid_sizes]

    # ── field parameters ──────────────────────────────────────────────────────
    def _params(self, B: int) -> dict:
        dev, K, S = self.device, self.k_max, self.max_steps
        nk = torch.randint(1, K + 1, (B,), device=dev)
        nk = torch.where(torch.rand(B, device=dev) < self.p_no_modes, torch.zeros_like(nk), nk)
        kact = (torch.arange(K, device=dev)[None] < nk[:, None]).float()
        fmag = _loguniform((B, K), self.f_min, self.f_max, dev)
        beta = torch.empty(B, 1, device=dev).uniform_(*self.beta_range)
        ns = torch.randint(1, S + 1, (B,), device=dev)
        has_step = torch.rand(B, device=dev) < self.p_step
        sact = ((torch.arange(S, device=dev)[None] < ns[:, None]) & has_step[:, None]).float()
        w = torch.rand(B, 3, device=dev)
        w[:, 1] *= (nk > 0).float()
        w[:, 2] *= has_step.float()
        return dict(
            freqs=fmag[..., None] * _unit(torch.randn(B, K, 3, device=dev)),
            amps=fmag.pow(-beta) * torch.randn(B, K, device=dev).abs() * kact,
            phase=torch.empty(B, K, device=dev).uniform_(0, 2 * math.pi),
            grad=_unit(torch.randn(B, 3, device=dev)),
            snorm=_unit(torch.randn(B, S, 3, device=dev)),
            soff=torch.empty(B, S, device=dev).uniform_(-1, 1),
            sh=torch.randn(B, S, device=dev) * sact,
            sw=_loguniform((B, S), *self.width_range, dev),
            w=w,
            offset=torch.randn(B, 1, device=dev) * self.offset_std,
            scale=_loguniform((B, 1), *self.scale_range, dev),
        )

    @staticmethod
    def _components(p: dict, x: torch.Tensor):
        """Raw (un-normalised) components at points x (B, P, 3) -> 3 tensors (B, P)."""
        ph = 2 * math.pi * torch.einsum("bpd,bkd->bpk", x, p["freqs"]) + p["phase"][:, None, :]
        fourier = (torch.cos(ph) * p["amps"][:, None, :]).sum(-1)
        gradient = (x * p["grad"][:, None, :]).sum(-1)
        s = (torch.einsum("bpd,bsd->bps", x, p["snorm"]) - p["soff"][:, None, :]) / p["sw"][:, None, :]
        steps = (0.5 * (1 + torch.tanh(s)) * p["sh"][:, None, :]).sum(-1)
        return gradient, fourier, steps

    # ── sampling ──────────────────────────────────────────────────────────────
    @torch.no_grad()
    def sample(self, B: int) -> dict:
        dev, N = self.device, self.n_max
        pos = torch.empty(B, N, 3, device=dev).uniform_(-1, 1)
        counts = torch.randint(self.n_min, N + 1, (B,), device=dev)
        is_grid = torch.rand(B, device=dev) < self.p_grid
        gsel = torch.randint(0, len(self.grid_sizes), (B,), device=dev)
        for gi, s in enumerate(self.grid_sizes):
            idx = torch.nonzero(is_grid & (gsel == gi)).squeeze(-1)
            if idx.numel() == 0:
                continue
            g = self._grids[gi]
            n = g.shape[0]
            pts = g.unsqueeze(0).expand(idx.numel(), n, 3).clone()
            if self.grid_jitter > 0:
                pts += self.grid_jitter * (2.0 / s) * (torch.rand_like(pts) - 0.5)
            pos[idx, :n] = pts
            counts[idx] = n
        mask = torch.arange(N, device=dev)[None, :] < counts[:, None]
        qpos = torch.empty(B, self.n_query, 3, device=dev).uniform_(-1, 1)

        # Normalise over the PATCH DOMAIN, not over the input points. Using input-point
        # statistics blows up whenever a sparse input sample misses variation that exists
        # elsewhere in the patch -- e.g. 4 points all on one side of a step: their std is
        # ~0, dividing by it makes the field enormous at query points across the step, and
        # the query loss hit 6.8e7. The query points are uniform over [-1,1]^3, so the union
        # (inputs + queries) is a fair sample of the domain.
        p = self._params(B)
        m_in = mask.float()
        m_all = torch.cat([m_in, torch.ones(B, self.n_query, device=dev)], dim=1)
        cnt = m_all.sum(1, keepdim=True)
        comps_in = self._components(p, pos)
        comps_q = self._components(p, qpos)
        fl_in = torch.zeros(B, N, device=dev)
        fl_q = torch.zeros(B, self.n_query, device=dev)
        for i, (ci, cq) in enumerate(zip(comps_in, comps_q)):
            call = torch.cat([ci, cq], dim=1)
            mu = (call * m_all).sum(1, keepdim=True) / cnt
            sd = (((call - mu) ** 2) * m_all).sum(1, keepdim=True).div(cnt).sqrt()
            wi = p["w"][:, i:i + 1] * (sd > 1e-6).float()
            fl_in += wi * (ci - mu) / sd.clamp_min(1e-6)
            fl_q += wi * (cq - mu) / sd.clamp_min(1e-6)
        fall = torch.cat([fl_in, fl_q], dim=1)
        mu = (fall * m_all).sum(1, keepdim=True) / cnt
        sd = (((fall - mu) ** 2) * m_all).sum(1, keepdim=True).div(cnt).sqrt().clamp_min(1e-6)
        k = p["scale"] / sd
        val = (p["offset"] + k * (fl_in - mu)) * m_in
        qval = p["offset"] + k * (fl_q - mu)
        kind = torch.full((B,), -1, dtype=torch.long, device=dev)          # -1 = random cloud
        kind[is_grid] = torch.as_tensor(self.grid_sizes, device=dev)[gsel[is_grid]]
        # `scale` is the patch-DOMAIN fluctuation std: the right yardstick for query
        # errors, which the model's input-point normalisation is not.
        return dict(pos=pos, val=val, mask=mask, qpos=qpos, qval=qval, kind=kind, scale=p["scale"])
