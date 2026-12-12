#!/usr/bin/env python
"""Encode-time token search for the level-set geometry route (21 Oct 2026; DeepSDF / DeepLS test-time code fitting,
made discrete).

The encoder knows the exact signed distance, so instead of keeping the token the encoder head + VQ pick (the code
nearest the encoder output), each leaf's token is re-chosen by the DECODED error: with the decoder frozen, the leaf's
top-k morph codes (cosine similarity to the encoder output; the first is the encoder's own choice) x amplitude steps
around the current amplitude level are decoded and scored by the L1 of the normalised field against the exact one at
objective queries owned by the leaf (surface samples of the mesh + offsets along the normal + the leaf's lattice
carriers), weighted 1 / (1 + |f| / s) by default (--weight near) so the zero level, not the far field, decides. Leaves are swept by colour classes of the kNN leaf graph (neighbours never change at the same time; the
decoder's mixer still couples them, so a candidate is kept only if it lowers the leaf's loss with its neighbours at
their current tokens), `sweeps` times. Same tree, same 23 bits per leaf, same decoder: only the token choice changes.

Opt-in (23 Oct 2026, cost study): --configs k x a x s[,...] runs several searches per item from the encoder's tokens
(k morph candidates, a amplitude steps: 1 = (0), 3 = (-1..1), 5 = (-2..2), 9 = the default +-8 ladder, s sweeps), each
timed; --dense-level / --dense-mode build the leaves from a point set of the mesh (as levelset_mesh_eval.py).
Opt-in gradient start (23 Oct 2026; a 4th config field g, k x a x s x g): before the discrete search, the leaves'
CONTINUOUS embeddings (morph latent on its code sphere + amplitude) are optimised jointly for g Adam steps through the
frozen decoder on the same objective, then snapped to the nearest code / amplitude level; the discrete search then
starts from the snapped tokens with the k codes nearest the optimised direction (k = 0: snap only). The unsnapped
optimum is also decoded as a reference ("continuous", not a valid token). The g field may carry a suffix: p<lam> adds
lam x the mean of (1 - cosine to the nearest code) over the leaves (keeps the optimum where the codes are, so that
snapping loses less); ste decodes the snapped tokens in every step with straight-through gradients to the continuous
embeddings (optimises the loss of what is kept).

Opt-in --shape-field points (27 Oct 2026): on the shape corpus, code and search the field of the stored points + normals
(the CFD field, rotate_item's) instead of the source mesh's signed distance; scoring stays against the mesh.

Opt-in --keep-tokens (4 Nov 2026, with --keep-dir): the npz also holds each token row's indices (M<k> morphology code,
A<k> amplitude level; the nearest code / level of its latents), for entropy-coded rates.

eval (GPU): levelset_mesh_eval.py's items / rotations / metrics for the encoder's tokens and the searched ones ->
<out>/<dataset>_<item>.json (+ objective loss before / after, share of tokens changed); `report` -> summary_table.md.

  JOINT_REGISTRY=ariadne/joint/registry_new_shapes.yaml python scripts/joint/token_search.py eval \\
      --runs abc:24,thingi10k:24,gso:24 --ckpt $AE/Ariadne_lsft_mesh_signed/ckpt_final.pt --out <dir>
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))


def load_module(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def greedy_colours(L, src, dst):
    """Greedy colouring of the (symmetrised) kNN leaf graph, largest degree first -> colour per leaf."""
    nb = [set() for _ in range(L)]
    for a, b in zip(np.asarray(src), np.asarray(dst)):
        if a != b:
            nb[int(a)].add(int(b))
            nb[int(b)].add(int(a))
    col = np.full(L, -1, np.int64)
    for v in np.argsort([-len(n) for n in nb], kind="stable"):
        used = {col[u] for u in nb[v] if col[u] >= 0}
        c = 0
        while c in used:
            c += 1
        col[v] = c
    return col


class TokenSearch:
    """Search / decode with fixed tokens on top of geometry_codec.Coder (its model, device and precision)."""

    def __init__(self, coder, exact_levels=False):
        import torch
        from ariadne.model.mixed_precision import run_fp32
        self.torch = torch
        self.c, self.model, self.dev = coder, coder.model, coder.dev
        tok = self.model.tok
        self.nm = int(tok.nm)
        vq = tok.morph_q
        self.code_dir = vq.embed.float().to(self.dev)                         # unit codes (K, nm)
        self.code_lat = self.code_dir * (float(tok.fsq_scale) / float(vq.scale))   # their dequantised latents
        x = torch.linspace(-12.0, 12.0, 600_001, device=self.dev)[:, None, None]  # every amplitude level
        with torch.no_grad():
            aq, ai = run_fp32(tok.amp_q, x)
        lat = torch.full((int(tok.amp_L),), float("nan"), device=self.dev)
        lat[ai.flatten().long()] = aq.flatten().float() * float(tok.amp_scale)
        ok = ~torch.isnan(lat)
        if not bool(ok.all()):                                                 # unseen levels: nearest seen one
            idx = torch.arange(len(lat), device=self.dev)
            seen = idx[ok]
            near = seen[(idx[:, None] - seen[None]).abs().argmin(1)]
            lat = lat[near]
        if exact_levels:                                 # opt-in (26 Oct 2026): every level from the FSQ's index -> code
            with torch.no_grad():                        # map (the probe above reaches 853 of 1,024 levels)
                lat = tok.amp_q.indices_to_codes(torch.arange(int(tok.amp_L), device=self.dev)).float()
                lat = lat.reshape(int(tok.amp_L), -1)[:, 0] * float(tok.amp_scale)
        self.amp_lat = lat
        self.amp_L = int(tok.amp_L)

    def pairs(self, lv, Y, own):
        """PoU (query, leaf) pairs of the queries Y (pou_pairs: sorted by query, then leaf)."""
        from ariadne.dataloader.region_patches import pou_pairs
        from ariadne.joint.windows import OVERLAP
        return pou_pairs(Y, lv["center"], lv["half"], lv["depth"], OVERLAP, own=np.asarray(own, np.int64), workers=16)

    @staticmethod
    def sub_pairs(pairs, q, n):
        """The pairs of the query subset q (ascending ids into n queries), renumbered: exactly what pou_pairs returns
        for those queries alone (pairs are per query), so a subset batch need not search the tree again."""
        p_pt, p_leaf, p_u, p_own = pairs
        rank = np.full(n, -1, np.int64)
        rank[q] = np.arange(len(q))
        m = rank[p_pt] >= 0
        return rank[p_pt[m]], p_leaf[m], p_u[m], p_own[m]

    def batch(self, lv, extent, vals, Y, own, pairs=None):
        from ariadne.joint.mixture import prepare
        from ariadne.joint.windows import collate_windows, finish
        own = np.asarray(own, np.int64)
        p_pt, p_leaf, p_u, p_own = self.pairs(lv, Y, own) if pairs is None else pairs
        geo = dict(lv["geo"], p_pt=p_pt, p_leaf=p_leaf, p_u=p_u, p_own=p_own, q_leaf=own,
                   q_slot=np.zeros(len(Y), np.int64), q_gidx=np.zeros(len(Y), np.int64), n_q=len(Y))
        w = finish(geo, lv["idx"], np.asarray(vals, np.float32), 1.0, dict(geometry_codec=True), extent=extent)
        return prepare(collate_windows([w]), self.dev)

    def _ctx(self):
        from ariadne.model.mixed_precision import precision_mode
        return precision_mode("bf16" if self.dev.type == "cuda" else "fp32", self.dev)

    def encode(self, lv, extent, vals, Y0, own0):
        torch = self.torch
        b = self.batch(lv, extent, vals, Y0, own0)
        with torch.no_grad(), self._ctx():
            tk = self.model.tokens(b, use_ctx=(self.model.phase == "B"))
        return tk["z"].float(), tk["zpre"].float(), tk["morph_idx"].long(), tk["amp_idx"].long()

    def decode(self, z, b):
        torch = self.torch
        with torch.no_grad(), self._ctx():
            out, _ = self.model.decode_ctx(z, b, chunk=1 << 18)        # chunked as eval_joint.Evaluator
        return out.float()

    def refine(self, lv, extent, vals, Yo, own_o, tq, w, z0, steps, lr_m=0.03, lr_a=2.0, max_q=120_000, pen=0.0,
               ste=False, warmup=0, cosine=False, keep_best=False):
        """Opt-in: optimise the continuous embeddings z (L, nm + 1) for `steps` Adam steps through the frozen decoder on
        the weighted L1 objective (all leaves jointly; query chunks of <= max_q, gradients accumulated). The morph
        latent stays on the code sphere (radius of the dequantised codes), the amplitude within the level range.
        lr_m: step in units of the sphere radius; lr_a: in amplitude-level spacings. -> (z, loss history).
        Opt-in (26 Oct 2026, as code_opt_eval.py): warmup (linear, steps), cosine (decay to 5 %), keep_best (return the
        iterate of lowest loss instead of the last)."""
        torch = self.torch
        n = len(Yo)
        P = self.pairs(lv, Yo, own_o)
        chunks = []
        for a0 in range(0, n, max_q):
            q = np.arange(a0, min(n, a0 + max_q))
            chunks.append((torch.as_tensor(q, device=self.dev),
                           self.batch(lv, extent, vals, Yo[q], own_o[q], pairs=self.sub_pairs(P, q, n))))
        R = float(self.code_lat.norm(dim=1).mean())
        lo, hi = float(self.amp_lat.min()), float(self.amp_lat.max())
        da = float((self.amp_lat[1:] - self.amp_lat[:-1]).abs().median())
        m = z0[:, :self.nm].clone().float().requires_grad_(True)
        a = z0[:, self.nm:].clone().float().requires_grad_(True)
        opt = torch.optim.Adam([{"params": [m], "lr": lr_m * R}, {"params": [a], "lr": lr_a * da}])
        req = [p.requires_grad for p in self.model.parameters()]
        self.model.requires_grad_(False)
        wsum = float(w.sum())
        hist = []
        base = [g["lr"] for g in opt.param_groups]
        best_tot, best_z = float("inf"), None
        try:
            for t_ in range(int(steps)):
                opt.zero_grad(set_to_none=True)
                tot = 0.0
                for q, b in chunks:
                    zin = torch.cat([m, a], 1)
                    if ste:                              # opt-in: decode the snapped tokens, gradients straight through
                        with torch.no_grad():
                            zs, _ = self.snap(zin.detach())
                        zin = zs + (zin - zin.detach())
                    with self._ctx():
                        out, _ = self.model.decode_ctx(zin, b)
                    loss = ((out.float() - tq[q]).abs() * w[q]).sum() / wsum
                    loss.backward()
                    tot += float(loss.detach())
                if pen:                                  # opt-in: stay where the codes are
                    cmax = (torch.nn.functional.normalize(m, dim=-1) @ self.code_dir.T).max(1).values
                    (pen * (1.0 - cmax).mean()).backward()
                if keep_best and tot < best_tot:         # opt-in: the loss above is that of the current iterate
                    best_tot, best_z = tot, torch.cat([m, a], 1).detach().clone()
                if cosine or warmup:                     # opt-in step-size schedule
                    fac = (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * t_ / max(1, int(steps) - 1)))) if cosine else 1.0
                    fac *= min(1.0, (t_ + 1) / warmup) if warmup else 1.0
                    for g_, lr0 in zip(opt.param_groups, base):
                        g_["lr"] = lr0 * fac
                opt.step()
                with torch.no_grad():
                    m.mul_(R / m.norm(dim=1, keepdim=True).clamp_min(1e-12))
                    a.clamp_(lo, hi)
                hist.append(tot)
        finally:
            for p_, r_ in zip(self.model.parameters(), req):
                p_.requires_grad_(r_)
        if keep_best and best_z is not None:
            return best_z, hist
        return torch.cat([m, a], 1).detach(), hist

    def anneal(self, lv, extent, vals, Yo, own_o, tq, w, z0, steps, k=16, kappa=(50.0, 5000.0), lr_m=0.01, lr_a=1.0,
               every=10, max_q=120_000):
        """Opt-in (26 Oct 2026, as code_opt_eval.py --qopt anneal): soft-to-hard annealed quantization on the weighted
        L1 objective. The morphology enters the decoder as a softmax mixture of its k nearest codes (weights
        softmax(kappa cos), back on the code sphere), kappa raised geometrically over `steps` Adam steps until the
        mixture is one code (Agustsson et al. 2017; Yang et al. 2020); the amplitude is rounded to its level with a
        straight-through gradient. Every `every` steps and at the end the hard tokens are decoded; the best are kept.
        -> (z hard (L, nm + 1), amplitude indices, the continuous embedding at the best (search direction), history)."""
        torch = self.torch
        F_ = torch.nn.functional
        n = len(Yo)
        P = self.pairs(lv, Yo, own_o)
        chunks = []
        for a0 in range(0, n, max_q):
            q = np.arange(a0, min(n, a0 + max_q))
            chunks.append((torch.as_tensor(q, device=self.dev),
                           self.batch(lv, extent, vals, Yo[q], own_o[q], pairs=self.sub_pairs(P, q, n))))
        R = float(self.code_lat.norm(dim=1).mean())
        lo = min(float(self.amp_lat.min()), float(z0[:, self.nm].min()))
        hi = max(float(self.amp_lat.max()), float(z0[:, self.nm].max()))
        da = float((self.amp_lat[1:] - self.amp_lat[:-1]).abs().median())
        m = z0[:, :self.nm].clone().float().requires_grad_(True)
        a = z0[:, self.nm:].clone().float().requires_grad_(True)
        opt = torch.optim.Adam([{"params": [m], "lr": lr_m * R}, {"params": [a], "lr": lr_a * da}])
        wsum = float(w.sum())
        k0, k1 = float(kappa[0]), float(kappa[1])
        best = (float("inf"), None, None, None)
        hist = dict(soft=[], hard=[])
        req = [p.requires_grad for p in self.model.parameters()]
        self.model.requires_grad_(False)

        def hard_loss(zh):
            s_ = 0.0
            for q, b in chunks:
                s_ += float(((self.decode(zh, b) - tq[q]).abs() * w[q]).sum()) / wsum
            return s_
        try:
            for t in range(int(steps) + 1):
                kap = k0 * (k1 / k0) ** (min(t, int(steps) - 1) / max(1, int(steps) - 1))
                with torch.no_grad():
                    mn0 = F_.normalize(m, dim=-1)
                    idx = (mn0 @ self.code_dir.T).topk(int(k), dim=1).indices
                    ai = (self.amp_lat[None, :] - a[:, 0][:, None]).abs().argmin(1)
                    aq = self.amp_lat[ai][:, None]
                if t % int(every) == 0 or t == int(steps):
                    with torch.no_grad():
                        zh = torch.cat([self.code_lat[idx[:, 0]], aq], 1)
                        hl = hard_loss(zh)
                    hist["hard"].append((t, hl))
                    if hl < best[0]:
                        best = (hl, zh.clone(), ai.clone(), torch.cat([m, a], 1).detach().clone())
                if t == int(steps):
                    break
                opt.zero_grad(set_to_none=True)
                tot = 0.0
                for q, b in chunks:
                    mn = F_.normalize(m, dim=-1)
                    cos = (mn[:, None, :] * self.code_dir[idx]).sum(-1)
                    pk = torch.softmax(kap * cos, dim=1)
                    ms = (pk[..., None] * self.code_lat[idx]).sum(1)
                    ms = ms * (R / ms.norm(dim=1, keepdim=True).clamp_min(1e-12))
                    zin = torch.cat([ms, a + (aq - a).detach()], 1)
                    with self._ctx():
                        out, _ = self.model.decode_ctx(zin, b)
                    loss = ((out.float() - tq[q]).abs() * w[q]).sum() / wsum
                    loss.backward()
                    tot += float(loss.detach())
                hist["soft"].append(tot)
                opt.step()
                with torch.no_grad():
                    m.mul_(R / m.norm(dim=1, keepdim=True).clamp_min(1e-12))
                    a.clamp_(lo, hi)
        finally:
            for p_, r_ in zip(self.model.parameters(), req):
                p_.requires_grad_(r_)
        return best[1], best[2], best[3], hist

    def continuous(self, zpre):
        """Opt-in (--cont-encoder, 26 Oct 2026): the encoder's CONTINUOUS embedding of pre-quantization codes, as
        eval_joint.bypass_quantization: the l2-normalised morphology vector on the code sphere + the bounded, unrounded
        amplitude."""
        torch = self.torch
        from ariadne.model.mixed_precision import run_fp32
        tok = self.model.tok

        def fsq_cont(q, z):
            return q.bound(z * q.scale) / (q._levels // 2) / q.scale

        def f(zz):
            zm, za = zz[:, : tok.nm], zz[:, tok.nm:]
            m = torch.nn.functional.normalize(zm, dim=-1, eps=1e-6) / tok.morph_q.scale
            return torch.cat([m * tok.fsq_scale, fsq_cont(tok.amp_q, za) * tok.amp_scale], dim=-1)
        with torch.no_grad():
            return run_fp32(f, zpre).float()

    def snap(self, zc):
        """Continuous embeddings -> the nearest valid tokens: the code of largest cosine, the nearest amplitude level.
        -> (z (L, nm + 1), amplitude indices)."""
        torch = self.torch
        mi = (torch.nn.functional.normalize(zc[:, :self.nm], dim=-1) @ self.code_dir.T).argmax(1)
        ai = (self.amp_lat[None, :] - zc[:, self.nm][:, None]).abs().argmin(1)
        return torch.cat([self.code_lat[mi], self.amp_lat[ai][:, None]], 1), ai

    def search(self, lv, extent, sig, Yo, own_o, so, src, dst, topk=16, amp_steps=(-8, -4, -2, -1, 0, 1, 2, 4, 8),
               sweeps=2, wo=None, grad_steps=0, grad_pen=0.0, grad_ste=False, cont_encoder=False, anneal_steps=0,
               cont_steps=0):
        """sig: carrier sigma (encoder input, physical); Yo / own_o / so: objective queries, owners and exact sigma;
        wo: per-query weights (default 1). -> z (L, nm + 1) searched tokens, z0 (the encoder's), info.
        cont_encoder (opt-in): info["z_enc_cont"] = the encoder's continuous embedding (TokenSearch.continuous)."""
        torch = self.torch
        mu, sd = float(sig.mean()), float(sig.std() + 1e-30)
        vals = (sig - mu) / sd
        L = len(lv["center"])
        z0, zpre, mi, ai = self.encode(lv, extent, vals, Yo[:1], own_o[:1])
        z = z0.clone()
        tq_all = torch.as_tensor((so - mu) / sd, dtype=torch.float32, device=self.dev)
        w_all = torch.as_tensor(np.ones(len(so)) if wo is None else wo, dtype=torch.float32, device=self.dev)
        extra = {}
        zn = torch.nn.functional.normalize(zpre[:, :self.nm], dim=-1)
        cur_ai = ai.clone()
        if grad_steps:                                   # opt-in: continuous optimum, snapped, as the search's start
            zc, ghist = self.refine(lv, extent, vals, Yo, np.asarray(own_o, np.int64), tq_all, w_all, z0, grad_steps,
                                    pen=grad_pen, ste=grad_ste)
            z, cur_ai = self.snap(zc)
            zn = torch.nn.functional.normalize(zc[:, :self.nm], dim=-1)
            extra = dict(z_cont=zc, grad_loss=ghist)
        if cont_encoder:                                 # opt-in: the encoder's continuous embedding (reference)
            extra["z_enc_cont"] = self.continuous(zpre)
        if cont_steps:                                   # opt-in (26 Oct 2026, as code_opt_eval.py): the continuous
            zce = self.continuous(zpre)                  # optimum from the encoder's continuous embedding (reference)
            zc, ghist = self.refine(lv, extent, vals, Yo, np.asarray(own_o, np.int64), tq_all, w_all, zce, cont_steps,
                                    warmup=10, cosine=True, keep_best=True)
            extra.update(z_cont=zc, grad_loss=ghist)
        if anneal_steps:                                 # opt-in: soft-to-hard annealing from the encoder's continuous
            za, ai_a, zdir, ahist = self.anneal(lv, extent, vals, Yo, np.asarray(own_o, np.int64), tq_all, w_all,
                                                self.continuous(zpre), anneal_steps)
            z, cur_ai = za, ai_a                         # embedding; the discrete search polishes its tokens
            zn = torch.nn.functional.normalize(zdir[:, :self.nm], dim=-1)
            extra["anneal_loss"] = ahist
        cand = (zn @ self.code_dir.T).topk(max(int(topk), 1), dim=1).indices    # (L, k); column 0 = the start's code
        col = greedy_colours(L, src, dst)
        own_t = torch.as_tensor(own_o, device=self.dev)
        steps = torch.as_tensor(amp_steps, device=self.dev)
        loss_hist = []
        n_col = int(col.max()) + 1
        cls = [np.flatnonzero(col == c) for c in range(n_col)]
        # objective queries per colour class: the PoU pairs of all queries once, sliced per class (23 Oct 2026: the
        # per-class pou_pairs searches and np.isin scans were most of the search's setup time; same batches)
        own_o = np.asarray(own_o, np.int64)
        P_all = self.pairs(lv, Yo, own_o)
        qcls = col[own_o]
        order = np.argsort(qcls, kind="stable")                                # ascending ids within each class
        bounds = np.concatenate([[0], np.cumsum(np.bincount(qcls, minlength=n_col))])
        sub = []
        for c, Lc in enumerate(cls):
            q = order[bounds[c]:bounds[c + 1]]
            sub.append((Lc, q, self.batch(lv, extent, vals, Yo[q], own_o[q], pairs=self.sub_pairs(P_all, q, len(Yo)))
                        if len(q) else None))

        def leaf_loss(out, q):
            e = (out - tq_all[q]).abs() * w_all[q]
            o = own_t[q]
            return torch.zeros(L, device=self.dev).index_add_(0, o, e), torch.zeros(L, device=self.dev).index_add_(
                0, o, w_all[q])

        def total():
            s, n = 0.0, 0
            for Lc, q, b in sub:
                if b is None:
                    continue
                ll, nn = leaf_loss(self.decode(z, b), torch.as_tensor(q, device=self.dev))
                s, n = s + float(ll.sum()), n + int(nn.sum())
            return s / max(n, 1)
        loss_hist.append(total())
        changed = torch.zeros(L, dtype=torch.bool, device=self.dev)
        for _ in range(int(sweeps) if topk else 0):
            for Lc, q, b in sub:
                if b is None:
                    continue
                Lt = torch.as_tensor(Lc, device=self.dev)
                qt = torch.as_tensor(q, device=self.dev)
                base, _ = leaf_loss(self.decode(z, b), qt)
                best, bz = base[Lt].clone(), z[Lt].clone()
                for j in range(topk):
                    mlat = self.code_lat[cand[Lt, j]]
                    for da in steps:
                        aidx = (cur_ai[Lt] + da).clamp(0, self.amp_L - 1)
                        zc = z.clone()
                        zc[Lt, :self.nm] = mlat
                        zc[Lt, self.nm] = self.amp_lat[aidx]
                        ll, _ = leaf_loss(self.decode(zc, b), qt)
                        better = ll[Lt] < best - 1e-9
                        if bool(better.any()):
                            best = torch.where(better, ll[Lt], best)
                            bz = torch.where(better[:, None], zc[Lt], bz)
                imp = best < base[Lt] - 1e-9
                if bool(imp.any()):
                    z[Lt[imp]] = bz[imp]
                    changed[Lt[imp]] = True
                    # the amplitude index of the new token (nearest level)
                    cur_ai[Lt[imp]] = (self.amp_lat[None, :] - bz[imp, self.nm][:, None]).abs().argmin(1)
            loss_hist.append(total())
        changed = changed | (z != z0).any(1)
        return z, z0, dict(loss=loss_hist, changed=float(changed.float().mean()), mu=mu, sd=sd, colours=int(col.max() + 1),
                           **extra)


def search_batch(ts, b, tq, topk=16, amp_steps=(-8, -4, -2, -1, 0, 1, 2, 4, 8), sweeps=2):
    """Token search on one prepared window b whose queries cover its leaves (e.g. a whole grid field): every candidate
    is scored by decoding all queries; tq = the true values at the queries in the window's value space (the codec's y).
    Objective: L1 per leaf over the queries it owns (b["q_leaf"]). -> z0 (encoder), z (searched), info."""
    torch = ts.torch
    with torch.no_grad(), ts._ctx():
        tk = ts.model.tokens(b, use_ctx=(ts.model.phase == "B"))
    z0, zpre, ai = tk["z"].float(), tk["zpre"].float(), tk["amp_idx"].long()
    L = z0.shape[0]
    own = b["q_leaf"].long()
    tq = torch.as_tensor(tq, dtype=torch.float32, device=ts.dev)
    col = torch.as_tensor(greedy_colours(L, b["e_src"].cpu().numpy(), b["e_dst"].cpu().numpy()), device=ts.dev)
    zn = torch.nn.functional.normalize(zpre[:, :ts.nm], dim=-1)
    cand = (zn @ ts.code_dir.T).topk(topk, dim=1).indices
    steps = torch.as_tensor(amp_steps, device=ts.dev)

    def per_leaf(z):
        e = (ts.decode(z, b) - tq).abs()
        return torch.zeros(L, device=ts.dev).index_add_(0, own, e)
    z, cur_ai = z0.clone(), ai.clone()
    hist = [float(per_leaf(z).sum()) / len(tq)]
    changed = torch.zeros(L, dtype=torch.bool, device=ts.dev)
    for _ in range(int(sweeps)):
        for c in range(int(col.max()) + 1):
            Lt = torch.nonzero(col == c)[:, 0]
            base = per_leaf(z)[Lt]
            best, bz = base.clone(), z[Lt].clone()
            for j in range(topk):
                mlat = ts.code_lat[cand[Lt, j]]
                for da in steps:
                    zc = z.clone()
                    zc[Lt, :ts.nm] = mlat
                    zc[Lt, ts.nm] = ts.amp_lat[(cur_ai[Lt] + da).clamp(0, ts.amp_L - 1)]
                    ll = per_leaf(zc)[Lt]
                    better = ll < best - 1e-9
                    if bool(better.any()):
                        best = torch.where(better, ll, best)
                        bz = torch.where(better[:, None], zc[Lt], bz)
            imp = best < base - 1e-9
            if bool(imp.any()):
                z[Lt[imp]] = bz[imp]
                changed[Lt[imp]] = True
                cur_ai[Lt[imp]] = (ts.amp_lat[None, :] - bz[imp, ts.nm][:, None]).abs().argmin(1)
        hist.append(float(per_leaf(z).sum()) / len(tq))
    return z0, z, dict(loss=hist, changed=float(changed.float().mean()), colours=int(col.max()) + 1)


AMP_STEPS = {1: (0,), 3: (-1, 0, 1), 5: (-2, -1, 0, 1, 2), 9: (-8, -4, -2, -1, 0, 1, 2, 4, 8)}


def random_surface_queries(S, SN, own_S, n_surf, offsets, sbar, seed=0):
    """Opt-in (--objective random, 23 Oct 2026): surface_carriers' objective queries with a random pick of up to n_surf
    mesh samples per leaf instead of farthest-point sampling (one vectorised pass instead of a Python loop over the
    leaves) -> (positions, owner leaf)."""
    rng = np.random.default_rng(seed)
    ids = np.flatnonzero(own_S >= 0)
    ids = ids[np.lexsort((rng.random(len(ids)), own_S[ids]))]                 # by leaf, random within a leaf
    ow = own_S[ids]
    rank = np.arange(len(ids)) - np.searchsorted(ow, ow, side="left")
    sel = ids[rank < n_surf]
    p, n, own = S[sel], SN[sel], own_S[sel]
    Y, O = [p], [own]
    for dlt in offsets:
        for sg in (1, -1):
            Y.append(p + sg * dlt * sbar * n)
            O.append(own)
    return np.concatenate(Y), np.concatenate(O)


def search_field(it, lc, coder, ts, mesh, topk=16, sweeps=2, n_surf=48, offsets=(0.25, 0.5, 1.0), weight="near",
                 amp_steps=AMP_STEPS[9], objective="fps", grad_steps=0, grad_pen=0.0, grad_ste=False,
                 cont_encoder=False, anneal_steps=0, cont_steps=0):
    """-> (AsField-like decoded field with the searched tokens, the encoder-token AsField, search info).
    mesh = None (opt-in, CFD point clouds, 23 Oct 2026): the objective's surface samples are the item's own stored
    points and normals and its target the field the item is coded with (it.field: the field built from the points, or
    a grid surface), instead of a source mesh."""
    LC = load_module("levelset_codec", HERE / "levelset_codec.py")
    SC = load_module("surface_carriers", HERE / "surface_carriers.py")
    GC = LC.GC
    fld = LC.AsField(it, lc, "signed", 3, coder)
    center, half, depth = fld.center, fld.half, fld.depth
    # objective queries: surface samples in each leaf (FPS, n_surf) +- offsets along the normal + the lattice carriers
    if mesh is not None:
        S, SN, target = mesh.Sc, mesh.fn[mesh.Scf], mesh
    else:                                            # opt-in (CFD point clouds): the item's points, its own field
        S, SN, target = it.P, it.N, it.field
    own_S = SC.own_box(S, center, half)
    if objective == "random":                        # opt-in: vectorised random pick instead of FPS
        Ys, own_s = random_surface_queries(S, SN, own_S, n_surf, offsets, it.sbar)
    else:
        Ys, own_s, _ = SC.surface_carriers(center, half, S, SN, own_S, n_surf, [(o, "s") for o in offsets], it.sbar)
    Yo = np.concatenate([Ys, fld.car])
    own_o = np.concatenate([own_s, fld.own_c])
    fo, _ = target(Yo)
    so = fo / GC.length_scale(Yo, own_o, center, half, depth)
    # near: weight 1 / (1 + |f| / s), so the token is chosen for where the zero level sits, not for the far field
    wo = 1.0 / (1.0 + np.abs(fo) / it.sbar) if weight == "near" else None
    z, z0, info = ts.search(fld.lv, it.ext, fld.sig, Yo, own_o, so, lc.edge_src, lc.dst(), topk=topk, sweeps=sweeps,
                            wo=wo, amp_steps=tuple(amp_steps), grad_steps=grad_steps, grad_pen=grad_pen,
                            grad_ste=grad_ste, cont_encoder=cont_encoder, anneal_steps=anneal_steps,
                            cont_steps=cont_steps)

    class Fixed(LC.AsField):
        def __init__(self, zz):
            self.it, self.kind, self.k, self.coder, self.squash, self.inside = it, "signed", 3, coder, 0.0, 0.0
            self.center, self.half, self.depth = center, half, depth
            self.car, self.own_c, self.sig, self.lv, self.z = fld.car, fld.own_c, fld.sig, fld.lv, zz

        def __call__(self, Y, own):
            out = np.empty(len(Y))
            vals = (self.sig - info["mu"]) / info["sd"]
            for i in range(0, len(Y), 1_000_000):
                b = ts.batch(self.lv, it.ext, vals, Y[i:i + 1_000_000], np.asarray(own[i:i + 1_000_000]))
                out[i:i + 1_000_000] = info["mu"] + info["sd"] * ts.decode(self.z, b).cpu().numpy()
            return out * GC.length_scale(Y, own, self.center, self.half, self.depth)
    if "z_cont" in info:                             # opt-in gradient start: the unsnapped optimum (reference)
        info["cont_field"] = Fixed(info.pop("z_cont"))
    if "z_enc_cont" in info:                         # opt-in: the encoder's continuous embedding (reference)
        info["enc_cont_field"] = Fixed(info.pop("z_enc_cont"))
    return Fixed(z), Fixed(z0), info


def cfd_truth(ds, i, it):
    """Opt-in (--cfd): the triangulated true surface of a CFD item in its stored frame (as mesh_models_render.py
    --truth-tri): the grid's own quads for structured items (SuperWing), else the chart triangulation of the stored
    points; wound outward by the stored normals. -> (MeshField, is_grid)."""
    MF = load_module("mesh_field", HERE / "mesh_field.py")
    GS = load_module("geometry_surface_render", HERE / "geometry_surface_render.py")
    shape = GS.grid_shape(it.P, it.sbar)
    if shape is not None:
        ni, nj = shape
        q = np.arange(ni * nj).reshape(ni, nj)
        a0, b0, c0, d0 = q[:-1, :-1].ravel(), q[:-1, 1:].ravel(), q[1:, 1:].ravel(), q[1:, :-1].ravel()
        T = np.concatenate([np.stack([a0, b0, c0], 1), np.stack([a0, c0, d0], 1)])
    else:
        lc64 = ds.cache("test", i, 64, 0)
        T = np.asarray(GS.triangulate(it.P, it.N, lc64, GS.charts(it.P, it.N, lc64), it.sbar), np.int64)
    fn = np.cross(it.P[T[:, 1]] - it.P[T[:, 0]], it.P[T[:, 2]] - it.P[T[:, 0]])
    flip = (fn * it.N[T].sum(1)).sum(1) < 0
    T[flip] = T[flip][:, [0, 2, 1]]
    return MF.MeshField(it.P, T, it.sbar, True, workers=-1), shape is not None


def evaluate(a):
    import torch
    from scipy.spatial.transform import Rotation
    from ariadne.joint.format import JointDataset
    from ariadne.joint.patch_cache import build_patch_cache
    from ariadne.joint.registry import load_registry
    EV = load_module("levelset_shapes_eval", HERE / "levelset_shapes_eval.py")
    MF = load_module("mesh_field", HERE / "mesh_field.py")
    ME = load_module("levelset_mesh_eval", HERE / "levelset_mesh_eval.py")
    LC, LS, GC = EV.LC, EV.LS, EV.GC
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    coder = GC.Coder(a.ckpt, a.device if torch.cuda.is_available() else "cpu")
    ts = TokenSearch(coder, exact_levels=a.exact_levels)
    log(f"model {a.ckpt} (step {coder.step}); amplitude levels {ts.amp_L}, codes {len(ts.code_dir)}")
    nmaxes = [int(x) for x in a.nmax.split(",")]
    valleys = [float(x) for x in a.valley.split(",")]
    reg = load_registry()
    for spec in a.runs.split(","):
        name, sel = spec.split(":", 1)
        ds = JointDataset(name)
        patch = reg[name].get("patch") or {}
        bd, md, kn = patch.get("base_div", 8), patch.get("max_depth", 12), patch.get("knn", 12)
        items = ([int(x) for x in sel[1:].split(";") if x] if sel.startswith("=") else
                 sorted(np.random.default_rng([a.seed, zlib.crc32(name.encode())]).choice(
                     ds.n_items("test"), int(sel), replace=False).tolist()))
        for i in items:
            f = out / f"{name}_{i}.json"
            if f.exists():
                continue
            t0 = time.time()
            member = int(ds.item("test", i)["member"])
            it = LC.Item(ds, "test", int(i), bd, nearest_side=True, field_k=2)
            s0 = it.sbar
            if a.cfd:                                 # opt-in: a CFD point cloud (stored frame, no source mesh)
                score_mesh, is_grid = cfd_truth(ds, i, it)
                mesh = score_mesh if (a.cfd_target == "grid" and is_grid) else None
                if mesh is not None:                  # SuperWing: coded / searched against its grid surface
                    it.field = mesh
                sm, smiss = it.sbar, None
            else:
                R = Rotation.random(random_state=zlib.crc32(f"{name}_{i}_{a.seed}".encode())).as_matrix()
                EV.rotate_item(it, R, True, 2)
                s0 = it.sbar
                if a.dense_level:                     # opt-in: leaves from a point set of the mesh
                    MF.densify(it, *MF.load_frame(Path(a.meshes) / name / f"{member}.npz", R), a.dense_level, a.seed,
                               a.dense_mode)
                point_field = it.field                # rotate_item's field of the stored points (2-nb side-aware)
                mesh = MF.MeshField.from_npz(Path(a.meshes) / name / f"{member}.npz", it.sbar, True, R=R, workers=-1)
                it.field = mesh
                score_mesh = mesh
                if a.shape_field == "points":         # opt-in (27 Oct 2026): encoder field + search objective from the
                    it.field, mesh = point_field, None    # stored points + normals only (as --cfd); scored vs the mesh
                sm, smiss = (s0, max(s0, it.sbar)) if a.dense_level else (it.sbar, None)
            rows = []
            keepd = {}                                # opt-in --keep-dir: decoded samples per row
            keept = {}                                # opt-in --keep-tokens: (morph, amplitude) indices per row
            for nm in nmaxes:
                lc = build_patch_cache(it.P, (nm,), bd, md, kn, key=f"eval_{name}_{i}")[(nm, 0)]
                _, _, own, two = LS.leaf_info(lc, it.N, len(it.P), 70.0)
                tb, _, _ = GC.octree_bits_leaves(np.asarray(lc.center), np.asarray(lc.half), it.lo, it.ext, bd)
                import re
                cfgs = []
                for c in (a.configs.split(",") if a.configs else [f"{a.topk}x9x{a.sweeps}"]):
                    f_ = c.split("x")
                    gm = re.fullmatch(r"(\d+)(?:p([0-9.]+)|(ste))?", f_[3]) if len(f_) > 3 else None
                    am = re.fullmatch(r"A(\d+)c(\d+)", f_[3]) if len(f_) > 3 else None   # opt-in: anneal A / cont c
                    cfgs.append((int(f_[0]), int(f_[1]), int(f_[2]), int(gm.group(1)) if gm else 0,
                                 float(gm.group(2)) if gm and gm.group(2) else 0.0, bool(gm and gm.group(3)),
                                 f_[3] if len(f_) > 3 else "", int(am.group(1)) if am else 0,
                                 int(am.group(2)) if am else 0))
                runs = []
                for ci, (k_, na, sw, gs, gp, gst, gtag, an_, cs_) in enumerate(cfgs):
                    ts0 = time.time()
                    fs, f0, info = search_field(it, lc, coder, ts, mesh, k_, sw, n_surf=a.obj_surf,
                                                offsets=tuple(float(v) for v in a.obj_offsets.split(",")),
                                                weight=a.weight, amp_steps=AMP_STEPS[na], objective=a.objective,
                                                grad_steps=gs, grad_pen=gp, grad_ste=gst, cont_encoder=a.cont_encoder,
                                                anneal_steps=an_, cont_steps=cs_)
                    if a.device != "cpu":
                        torch.cuda.synchronize()
                    t_search = time.time() - ts0
                    lab = "search" if not a.configs else f"search k{k_}a{na}s{sw}" + (f"g{gtag}" if (gs or an_ or cs_) else "")
                    cont = info.pop("cont_field", None)
                    enc_cont = info.pop("enc_cont_field", None)
                    runs += ([("encoder", f0, info, 0.0)] if ci == 0 else []) + [(lab, fs, info, t_search)]
                    if enc_cont is not None and ci == 0:
                        runs.append(("encoder continuous (not a token)", enc_cont, info, 0.0))
                    if cont is not None:
                        runs.append((f"continuous g{gtag} (not a token)", cont, info, t_search))
                for lab, fld, info, t_search in runs:
                    for vt in valleys:
                        X, dinfo = LC.decode_signed(fld, fld.center, fld.half, it.sbar, valley=vt)
                        X = LS.thin(X, it.lo, it.sbar)
                        if a.keep_dir and not vt:
                            keepd[f"n{nm} {lab}"] = X
                            if a.keep_tokens and "not a token" not in lab:   # opt-in: the row's token indices
                                with torch.no_grad():
                                    zt = torch.as_tensor(fld.z, dtype=torch.float32, device=ts.dev)
                                    _, ai_t = ts.snap(zt)
                                    mi_t = (torch.nn.functional.normalize(zt[:, :ts.nm], dim=-1)
                                            @ ts.code_dir.T).argmax(1)
                                keept[f"n{nm} {lab}"] = (mi_t.cpu().numpy(), ai_t.cpu().numpy())
                        rows.append(dict(label=lab + (f" @valley {vt:g}" if vt else ""), n_max=nm, valley=vt,
                                         leaves=lc.n_leaves, bits_per_point=float((tb + 23 * lc.n_leaves) / len(it.P)),
                                         bits_total=float(tb + 23 * lc.n_leaves),
                                         search_loss=info["loss"], changed=info["changed"], colours=info["colours"],
                                         grad_loss=info.get("grad_loss"),
                                         search_s=t_search, **ME.mesh_scores(score_mesh, X, it.P, sm, two[own], smiss)))
            f.write_text(json.dumps(dict(dataset=name, item=int(i), member=member, n_points=int(len(it.P)),
                                         sbar=it.sbar, stored_sbar=s0, dense_level=a.dense_level,
                                         dense_mode=a.dense_mode if a.dense_level else None, rows=rows,
                                         seconds=time.time() - t0), indent=1))
            if a.keep_dir:                            # opt-in: decoded samples + their distance to the true surface
                kd = Path(a.keep_dir)
                kd.mkdir(parents=True, exist_ok=True)
                arr = dict(P=np.asarray(it.P, np.float32), N=np.asarray(it.N, np.float32), sbar=float(sm),
                           labels=json.dumps(list(keepd)))
                for k_i, (lab_k, X_k) in enumerate(keepd.items()):
                    _, _, d_k = score_mesh.closest(X_k)
                    arr[f"X{k_i}"] = np.asarray(X_k, np.float32)
                    arr[f"d{k_i}"] = np.asarray(d_k / sm, np.float32)
                    if lab_k in keept:                # opt-in --keep-tokens
                        arr[f"M{k_i}"] = keept[lab_k][0].astype(np.int16)
                        arr[f"A{k_i}"] = keept[lab_k][1].astype(np.int16)
                np.savez_compressed(kd / f"{name}_{i}.npz", **arr)
            log(f"{name} {i}: {len(it.P):,} pts, {time.time() - t0:.0f} s | " + " | ".join(
                f"n{r['n_max']} {r['label']} {'-' if r['acc'] is None else format(r['acc'], '.3f')}/"
                f"{100 * r['missed']:.0f}%" for r in rows) + f" | loss {info['loss'][0]:.4f}->{info['loss'][-1]:.4f}, "
                f"changed {100 * info['changed']:.0f}%")
    log("done")


def report(a):
    rows = []
    for f in sorted(Path(a.out).glob("*.json")):
        js = json.loads(f.read_text())
        rows += [dict(r, dataset=js["dataset"], item=js["item"]) for r in js["rows"]]
    md = ["| dataset | leaves | tokens | items | changed | objective L1 before -> after | acc (mesh) | thin parts | missed | "
          "stray | search s |", "|---|---:|---|---:|---:|---|---:|---:|---:|---:|---:|"]
    for ds in sorted({r["dataset"] for r in rows}) + ["all"]:
        for nm in sorted({r["n_max"] for r in rows}):
            for lab in dict.fromkeys(r["label"] for r in rows):
                sel = [r for r in rows if (ds == "all" or r["dataset"] == ds) and r["n_max"] == nm and r["label"] == lab]
                if not sel:
                    continue
                m = lambda k: np.nanmean([np.nan if r[k] is None else r[k] for r in sel])   # noqa: E731
                l0 = np.mean([r["search_loss"][0] for r in sel]); l1 = np.mean([r["search_loss"][-1] for r in sel])
                md.append(f"| {ds} | {nm} | {lab} | {len(sel)} | {100 * m('changed'):.0f}% | {l0:.4f} -> {l1:.4f} | "
                          f"{m('acc'):.4f} | {m('thin'):.4f} | {100 * m('missed'):.2f}% | {100 * m('stray'):.2f}% | "
                          f"{np.median([r.get('search_s', 0.0) for r in sel]):.1f} |")
    txt = "\n".join(md) + "\n"
    print(txt)
    (Path(a.out) / "summary_table.md").write_text(txt)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["eval", "report"])
    ap.add_argument("--runs", default="abc:24,thingi10k:24,gso:24")
    ap.add_argument("--ckpt", default="/path/to/work/ariadne/AE/Ariadne_lsft_mesh_signed/ckpt_final.pt")
    ap.add_argument("--nmax", default="32")
    ap.add_argument("--topk", type=int, default=16)
    ap.add_argument("--sweeps", type=int, default=2)
    ap.add_argument("--weight", choices=["near", "uniform"], default="near",
                    help="objective weights: 1 / (1 + |f| / s) (near the zero level) or uniform")
    ap.add_argument("--valley", default="0", help="decode with these valley thresholds as well (e.g. 0,0.3)")
    ap.add_argument("--cfd", action="store_true",
                    help="opt-in: CFD point clouds (no source mesh): stored frame, the objective from the stored points "
                         "and the field the item is coded with, scored against the triangulated true surface")
    ap.add_argument("--cfd-target", choices=["points", "grid"], default="points",
                    help="--cfd: the field coded / searched (grid: a structured item's own surface, SuperWing)")
    ap.add_argument("--shape-field", choices=["mesh", "points"], default="mesh",
                    help="shape corpus: the field coded / searched, the source mesh's signed distance (default) or the "
                         "field of the stored points + normals (opt-in; scoring stays against the mesh)")
    ap.add_argument("--objective", choices=["fps", "random"], default="fps",
                    help="objective surface samples per leaf: farthest-point sampling, or a vectorised random pick")
    ap.add_argument("--obj-surf", type=int, default=48, help="objective: mesh samples per leaf")
    ap.add_argument("--obj-offsets", default="0.25,0.5,1.0", help="objective: +- offsets along the normal (spacings)")
    ap.add_argument("--configs", default="", help="opt-in cost study: k x a x s list, e.g. 1x5x1,4x3x1,16x9x2")
    ap.add_argument("--dense-level", type=int, default=0, help="opt-in: leaves from a point set of the mesh at this level")
    ap.add_argument("--cont-encoder", action="store_true",
                    help="opt-in: also decode the encoder's continuous (unquantized) embedding")
    ap.add_argument("--keep-dir", default="",
                    help="opt-in: save each row's decoded surface samples and their distance to the true surface")
    ap.add_argument("--keep-tokens", action="store_true",
                    help="opt-in (with --keep-dir): also save each row's token indices (M<k> morph, A<k> amplitude)")
    ap.add_argument("--exact-levels", action="store_true",
                    help="opt-in: every amplitude level from the FSQ's own index -> code map (not the input probe)")
    ap.add_argument("--dense-mode", choices=["iso", "vfill"], default="vfill")
    ap.add_argument("--meshes", default="/path/to/scratch/ariadne/shapes/meshes")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="/path/to/scratch/ariadne/levelset_mesh/search_eval")
    a = ap.parse_args()
    evaluate(a) if a.mode == "eval" else report(a)


if __name__ == "__main__":
    main()
