#!/usr/bin/env python
"""One patch of a 2D grid sample in the four latent settings, and its latent (27 Oct 2026).

What the figure shows: the patch and its neighbours (truth and the four reconstructions of code_opt_eval.py: encoder
tokens, optimised tokens, the encoder's continuous embedding, the optimised continuous embedding), and where the
patch's latent z = [m, a] lies (morphology m on the code sphere of radius R in 8 dimensions, amplitude a on its
1,024 levels): the encoder's latent is close to the decoder's optimum but not at it.

compute (GPU): the field's window (the whole 128^2 grid, 4x4-cell patches) through the exact four-setting procedure
of code_opt_eval.py (its CodeOptEvaluator.batch with the final run's settings, FINAL), keeping the four latents. Then,
for a few candidate patches P, the error of P's neighbourhood (5 x 5 patches, relative L1 in physical units) as a
function of P's latent alone, every other patch fixed:
  continuous panels: the others at their optimised continuous embedding (cont_opt), so P's optimum is the minimum;
  token panels:      the others at their optimised tokens (quant_opt).
Exact slices of the latent space (no projection): with b0 = P's optimised morphology direction,
  slice2  the great 2-sphere through m_cont, m_opt and the optimised token's code, gnomonic chart at b0 (great
          circles, hence the boundaries of the codes' Voronoi cells, are straight lines); amplitude at its optimum;
  path    the great circle from m_cont to m_opt x the amplitude axis (both continuous latents lie in it);
  scan    every one of the 8,192 codes as P's token (the best of 7 amplitude levels around the optimised token's);
  slice3  the great 3-sphere through all four morphologies (gnomonic, a 3D chart; the interactive view).
Decodes of the probes in fp32 (bf16 rounding speckles the landscapes); the four reconstructions as evaluated (bf16).
-> <out>/<dataset>_<item>_<field>.npz + .json.

plot: -> renders/latent_patch/<dataset>_<item>_<field>_leaf<P>.{png,pdf}.

  python scripts/joint/latent_patch_figure.py compute --dataset riemann2d --item 2601 --field rho --out <dir>
  python scripts/joint/latent_patch_figure.py plot --data <dir>/riemann2d_2601_rho.npz [--leaf P]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
MODES = ("quant", "quant_opt", "cont", "cont_opt")
# the final four-setting run (code_opt/JOBS.txt, 26 Oct 13:21): code_opt_eval.py compute flags
FINAL = dict(steps=400, lr_m=0.03, lr_a=2.0, warmup=10, qopt="anneal", anneal_from="cont", anneal_steps=200,
             anneal_k=16, kappa="50,5000", anneal_lr_m=0.01, anneal_lr_a=1.0, anneal_every=10, topk=4,
             amp_steps="-1,0,1", sweeps=1, opt_max_leaves=65536, n_max=32, chunk=1 << 18)
HALF = 2                     # neighbourhood: (2 HALF + 1)^2 patches around P


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class PatchProbe:
    """Relative L1 (physical units) over the cells of P's (2 half + 1)^2-patch neighbourhood, for candidate latents of P
    with every other patch at zref: ctx.K copies of the window decoded at once; only the neighbourhood's points are
    decoded (their PoU pairs; the leaf graph and the mixer run on whole copies, so the values are exact)."""

    def __init__(self, ctx, p, half):
        torch, dev = ctx.torch, ctx.dev
        i0, j0 = int(ctx.bi[p]) - half, int(ctx.bj[p]) - half
        n = 2 * half + 1
        rows = np.arange(i0 * 4, (i0 + n) * 4)
        cols = np.arange(j0 * 4, (j0 + n) * 4)
        cells = (rows[:, None] * ctx.Y + cols[None, :]).ravel()
        sel = np.flatnonzero(np.isin(ctx.q_gidx, cells))
        self.ns = len(sel)
        pp1, pl1, pu1, po1 = ctx.b["p_pt"].long(), ctx.b["p_leaf"].long(), ctx.b["p_u"], ctx.b["p_own"]
        rank = torch.full((ctx.Q,), -1, dtype=torch.long, device=dev)
        rank[torch.as_tensor(sel, device=dev)] = torch.arange(self.ns, device=dev)
        keep = rank[pp1] >= 0
        pp, pl, pu, po = rank[pp1[keep]], pl1[keep], pu1[keep], po1[keep]
        K, off = ctx.K, torch.arange(ctx.K, device=dev)
        self.b = dict(ctx.bK)
        self.b.update(p_pt=(pp[None] + off[:, None] * self.ns).reshape(-1),
                      p_leaf=(pl[None] + off[:, None] * ctx.L).reshape(-1),
                      p_u=pu.repeat(K, *([1] * (pu.dim() - 1))), p_own=po.repeat(K), n_q=K * self.ns)
        t = torch.as_tensor(ctx.tflat, device=dev)[torch.as_tensor(ctx.q_gidx[sel], device=dev)]
        self.t, self.den = t, t.abs().sum()
        self.ctx, self.p, self.cells, self.origin = ctx, p, cells, (i0, j0)

    def __call__(self, zref, cand, prec=None):
        c_ = self.ctx
        torch, K, L = c_.torch, c_.K, c_.L
        res = []
        for i in range(0, len(cand), K):
            c = cand[i:i + K]
            zz = zref.repeat(K, 1)
            zz[torch.arange(len(c), device=c_.dev) * L + self.p] = c
            with torch.no_grad(), c_.precision_mode(prec or c_.prec, c_.dev):
                o, _ = c_.model.decode_ctx(zz, self.b, chunk=c_.chunk)
            o = c_.inverse_torch_vec(o.float().view(K, self.ns)[:len(c)], *c_.prm)
            res.append((o - self.t).abs().sum(1) / self.den)
        return 100 * torch.cat(res)


# ──────────────────────────────────────────────────────────────────────────────
# compute
# ──────────────────────────────────────────────────────────────────────────────
def compute(a):
    import torch
    import torch.nn.functional as F
    from ariadne.joint.format import JointDataset, default_root
    from ariadne.joint.mixture import prepare
    from ariadne.joint.model import build_from_checkpoint
    from ariadne.joint.transforms import FieldCodec, inverse_torch_vec
    from ariadne.joint.windows import collate_windows
    from ariadne.model.mixed_precision import precision_mode
    sys.path.insert(0, str(HERE))
    import code_opt_eval as CO
    EJ = CO.load_module("eval_joint", HERE / "eval_joint.py")
    TS = CO.load_module("token_search", HERE / "token_search.py")
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = build_from_checkpoint(ck, dev)
    model.eval()
    precision = cfg.get("precision", {}).get("precision", "bf16")
    opt = SimpleNamespace(**FINAL)
    Ev, _ = CO.build_evaluator(EJ, TS, torch, model, dev, opt)
    ev = Ev(model, dev, precision, n_max=opt.n_max, chunk=opt.chunk)
    ds = JointDataset(a.dataset, root=a.joint_root or str(default_root()))
    if ds.kind != "grid" or ds.dim != 2:
        raise SystemExit("2D grid datasets only")
    codec = (FieldCodec.from_record(cfg["transforms"][a.dataset]) if a.dataset in cfg.get("transforms", {})
             else FieldCodec.from_dataset(ds))
    ev.codec = codec
    it = ds.item("test", a.item)
    fi = list(ds.fields).index(a.field)
    xf = np.asarray(it["values"][fi], np.float64)                       # (X, Y) physical
    bld = ev.grid_builder(ds)
    w = bld.window(codec.forward(a.field, it["values"][fi]), dict(ds=ds.name, field=a.field))
    b = prepare(collate_windows([w]), dev)
    q_gidx = bld.gl.carve[w["q_leaf"], w["q_slot"]]
    X, Y = xf.shape
    L, Q = len(w["leaf_logh"]), len(q_gidx)
    log(f"{a.dataset} test item {a.item} field {a.field}: {L} patches, {Q} points, member {it['member']} "
        f"time {it['time']}; {ck['step']} steps, {precision}")

    # ── the four settings, exactly as code_opt_eval.py (its batch(), with the latents kept) ──
    cap = {}
    f_opt, f_ann, f_srch = ev.optimise, ev.anneal, ev.search

    def optimise(b_, obj_, z0):
        z, h = f_opt(b_, obj_, z0)
        cap.update(z_c=z0.detach().clone(), z_co=z.detach().clone(), cont_hist=h)
        return z, h

    def anneal(b_, obj_, z0):
        r = f_ann(b_, obj_, z0)
        cap.update(z_ann=r[0].detach().clone(), z_dir=r[3].detach().clone())
        return r

    def search(b_, obj_, z, mi, ai, z_dir, ai_base):
        r = f_srch(b_, obj_, z, mi, ai, z_dir, ai_base)
        cap.update(z_start=z.detach().clone(), z_qo=r[0].detach().clone(), mi_qo=r[1].clone(), ai_qo=r[2].clone())
        return r
    ev.optimise, ev.anneal, ev.search = optimise, anneal, search
    t0 = time.time()
    outs, toks, info = ev.batch(b)
    log(f"four settings in {time.time() - t0:.0f} s: window errors "
        + ", ".join(f"{m} {100 * info['E'][m][0]:.3f}%" for m in MODES))
    mi_q, ai_q = toks["quant"][0].long(), toks["quant"][1].long()
    nm = ev.nm
    code_dir, code_lat, amp_lat = ev.code_dir, ev.code_lat, ev.amp_lat
    R, da = ev.R, ev.da
    z_q = torch.cat([code_lat[mi_q], amp_lat[ai_q][:, None]], 1)
    z_c, z_co, z_qo = cap["z_c"], cap["z_co"], cap["z_qo"]
    mi_qo, ai_qo = cap["mi_qo"].long(), cap["ai_qo"].long()
    with torch.no_grad(), precision_mode(ev._mode(), dev):
        tk = model.tokens(b, use_ctx=(model.phase == "B"))
    if not (torch.equal(tk["morph_idx"].long(), mi_q) and float((tk["z"].float() - z_q).abs().max()) < 1e-4):
        raise RuntimeError("the code space does not reproduce the encoder's tokens")
    Z = dict(quant=z_q, quant_opt=z_qo, cont=z_c, cont_opt=z_co)

    # physical predictions on the grid (as eval_grid_item)
    grid = {"true": xf}
    for m in MODES:
        g = np.empty(X * Y, np.float64)
        g[q_gidx] = codec.inverse(a.field, outs[m].double().cpu().numpy())
        grid[m] = g.reshape(X, Y)
    rel = {m: 100 * float(np.abs(grid[m] - xf).sum() / np.abs(xf).sum()) for m in MODES}
    log("field rel-L1 " + ", ".join(f"{m} {rel[m]:.3f}%" for m in MODES))

    # ── per patch ──
    carve = bld.gl.carve
    bi, bj = np.asarray(bld.gl.bi), np.asarray(bld.gl.bj)
    nI, nJ = int(bi.max()) + 1, int(bj.max()) + 1
    tflat = xf.ravel()
    abs_t = np.abs(tflat[carve]).sum(1)
    leaf_err = {m: 100 * np.abs(grid[m].ravel()[carve] - tflat[carve]).sum(1) / abs_t for m in MODES}
    leaf_std = tflat[carve].std(1)
    with torch.no_grad():
        u_c = F.normalize(z_c[:, :nm], dim=1)
        u_co = F.normalize(z_co[:, :nm], dim=1)
        cos_all = u_c @ code_dir.T                                       # (L, K)
        cos_qo = cos_all.gather(1, mi_qo[:, None])[:, 0]
        rank_qo = (cos_all > cos_qo[:, None] + 1e-7).sum(1)                  # 0 = the code nearest to m_cont
        ang = lambda u, v: torch.rad2deg(torch.arccos((u * v).sum(1).clamp(-1, 1)))  # noqa: E731
        ang_c_co = ang(u_c, u_co)
        ang_c_q = ang(u_c, code_dir[mi_q])
        ang_co_qo = ang(u_co, code_dir[mi_qo])
        ang_q_qo = ang(code_dir[mi_q], code_dir[mi_qo])
        cc = code_dir @ code_dir.T
        cc.fill_diagonal_(-2.0)
        nn_ang = torch.rad2deg(torch.arccos(cc.max(1).values.clamp(-1, 1)))  # each code to its nearest code
        del cc
    per_leaf = dict(bi=bi, bj=bj, std=leaf_std, ang_c_co=ang_c_co, ang_c_q=ang_c_q, ang_co_qo=ang_co_qo,
                    ang_q_qo=ang_q_qo, rank_qo=rank_qo, mi_q=mi_q, ai_q=ai_q, mi_qo=mi_qo, ai_qo=ai_qo,
                    a_c=z_c[:, nm], a_co=z_co[:, nm], **{f"err_{m}": leaf_err[m] for m in MODES})
    per_leaf = {k: (v.detach().cpu().numpy() if torch.is_tensor(v) else np.asarray(v)) for k, v in per_leaf.items()}

    # candidate patches: away from the edge, structured (top 15 % within-patch std), a different token after the
    # optimisation; spread over the improvement quant -> cont_opt (percentiles PCTS), or --leaves
    inner = (bi >= HALF) & (bi < nI - HALF) & (bj >= HALF) & (bj < nJ - HALF)
    if a.leaves:
        cands = [int(x) for x in a.leaves.split(",")]
    else:
        ok = inner & (leaf_std >= np.quantile(leaf_std, 0.85)) & (per_leaf["mi_q"] != per_leaf["mi_qo"])
        idx = np.flatnonzero(ok)
        gain = leaf_err["quant"][idx] / np.maximum(leaf_err["cont_opt"][idx], 1e-9)
        order = idx[np.argsort(gain)]
        cands = sorted({int(order[int(round(q * (len(order) - 1)))]) for q in (0.5, 0.7, 0.85, 0.95)})
    log(f"candidate patches {cands} (of {int(inner.sum())} inner)")

    # ── probes: the neighbourhood error as a function of one patch's latent ──
    K = int(a.copies)
    bK = prepare(collate_windows([w] * K), dev)
    if not (torch.equal(bK["leaf_win"].cpu(), torch.arange(K).repeat_interleave(L))
            and torch.equal(bK["q_win"].cpu(), torch.arange(K).repeat_interleave(Q))):
        raise RuntimeError("unexpected window layout in the collated copies")
    prm = [torch.tensor(v, dtype=torch.float64, device=dev) for v in codec.params(a.field)]
    ctx = SimpleNamespace(torch=torch, dev=dev, model=model, bK=bK, b=b, q_gidx=q_gidx, Q=Q, L=L, K=K, Y=Y, bi=bi,
                          bj=bj, tflat=tflat, prm=prm, chunk=opt.chunk, prec=a.probe_precision,
                          inverse_torch_vec=inverse_torch_vec, precision_mode=precision_mode)

    def Probe(p):
        return PatchProbe(ctx, p, HALF)

    def gnomonic(basis, uv):
        """chart coordinates (N, d) -> unit vectors normalize(b0 + sum_k uv_k b_k) (N, nm)."""
        return F.normalize(basis[0][None] + uv @ basis[1:], dim=1)

    def orth(vs, v):
        for u in vs:
            v = v - (v @ u) * u
        n = float(v.norm())
        return (v / n, n) if n > 1e-4 else (None, n)

    def nearest(u):
        out = []
        for i in range(0, len(u), 65536):
            out.append((u[i:i + 65536] @ code_dir.T).argmax(1))
        return torch.cat(out)

    res = dict(dataset=a.dataset, item=int(a.item), field=a.field, member=int(it["member"]), time=int(it["time"]),
               step=int(ck["step"]), precision=precision, R=R, da=da, nm=nm, half=HALF, grid_shape=[X, Y],
               rel=rel, window_E={m: 100 * info["E"][m][0] for m in MODES}, settings=FINAL, candidates=cands,
               seconds=dict(four_settings=info["seconds"]), probes={})
    arrays = dict(true=xf, **{f"pred_{m}": grid[m] for m in MODES}, nn_ang=nn_ang.cpu().numpy(),
                  code_dir=code_dir.cpu().numpy(),
                  amp_lat=amp_lat.cpu().numpy(), **{f"leaf_{k}": v for k, v in per_leaf.items()},
                  **{f"z_{m}": Z[m].cpu().numpy() for m in MODES})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"{a.dataset}_{a.item}_{a.field}"
    np.savez_compressed(f"{stem}.npz", **arrays)           # the item: fields, the four latents, per-patch statistics
    Path(f"{stem}.json").write_text(json.dumps(res, indent=1, default=float))
    log(f"wrote {stem}.npz / .json")
    for p in cands:
        t1 = time.time()
        pr = Probe(p)
        zc, zco, zq, zqo = z_c[p], z_co[p], z_q[p], z_qo[p]
        uc, uco = F.normalize(zc[:nm], dim=0), F.normalize(zco[:nm], dim=0)
        eq, eqo = code_dir[mi_q[p]], code_dir[mi_qo[p]]
        # checks: the probe reproduces the evaluated decodes (bf16) at the four latents
        chk = {}
        for m, (zr, zp) in dict(quant=(z_q, zq), quant_opt=(z_qo, zqo), cont=(z_c, zc), cont_opt=(z_co, zco)).items():
            bf = float(pr(zr, zp[None], prec=ev._mode())[0])
            f32 = float(pr(zr, zp[None], prec="fp32")[0])
            ev_ = 100 * float(np.abs(grid[m].ravel()[pr.cells] - tflat[pr.cells]).sum() / np.abs(tflat[pr.cells]).sum())
            chk[m] = dict(probe_bf16=bf, probe_fp32=f32, evaluated=ev_)
        # basis: b0 = P's optimised morphology, towards m_cont, the optimised token's code, the encoder's token's code
        basis, names = [uco], ["cont_opt"]
        extra = []
        for nme, v in (("cont", uc), ("quant_opt", eqo), ("quant", eq)):
            u, n = orth(basis, v.clone())
            if u is not None:
                basis.append(u)
                names.append(nme)
            else:
                extra.append([nme, float(n)])
        while len(basis) < 4:                       # degenerate (a token equal to another vector): any direction
            u, _ = orth(basis, torch.randn(nm, device=dev))
            basis.append(u)
            names.append("random")
        B = torch.stack(basis)                     # (4, nm) orthonormal
        pts = torch.stack([uc, uco, eq, eqo])        # the four morphologies (on the 3-sphere of B, exactly)
        pts_c = (pts @ B[1:].T) / (pts @ B[0])[:, None]            # gnomonic chart coordinates (3D)
        theta = max(float(torch.rad2deg(torch.arccos((pts @ uco).clamp(-1, 1))).max()), 1e-3)
        W = float(np.tan(np.deg2rad(min(60.0, max(a.zoom * theta, 1.5 * float(nn_ang.median()))))))
        # codes: chart coordinates of their projections onto the slices, and their angle off each slice
        cB = code_dir @ B.T                                          # (K, 4)
        code_c3 = cB[:, 1:] / cB[:, :1].clamp_min(1e-9)
        off3 = torch.rad2deg(torch.arccos(cB.norm(dim=1).clamp(-1, 1)))
        off2 = torch.rad2deg(torch.arccos(cB[:, :3].norm(dim=1).clamp(-1, 1)))
        # slice2: the 2D chart through uc, uco, eqo (B[0], B[1], B[2])
        g1 = torch.linspace(-W, W, a.grid, device=dev)
        uu, vv = torch.meshgrid(g1, g1, indexing="xy")
        uv = torch.stack([uu.reshape(-1), vv.reshape(-1)], 1)
        dirs = gnomonic(B[:3], uv)
        cand = torch.cat([dirs * R, zco[nm:].expand(len(dirs), 1)], 1)
        E2 = pr(z_co, cand).view(a.grid, a.grid)
        g2 = torch.linspace(-W, W, a.label_grid, device=dev)
        uu2, vv2 = torch.meshgrid(g2, g2, indexing="xy")
        lab2 = nearest(gnomonic(B[:3], torch.stack([uu2.reshape(-1), vv2.reshape(-1)], 1))).view(a.label_grid,
                                                                                               a.label_grid)
        # path: the great circle through uc (t = 0) and uco (t = 1) x the amplitude (in level spacings from a_co)
        Om = float(torch.arccos((uc @ uco).clamp(-1, 1)))
        tt = torch.linspace(-a.path_ext, 1 + a.path_ext, a.path_n, device=dev)
        perp = F.normalize(uco - (uco @ uc) * uc, dim=0)
        gam = torch.cos(tt[:, None] * Om) * uc[None] + torch.sin(tt[:, None] * Om) * perp[None]
        dA = float((zc[nm] - zco[nm]) / da)
        A = max(8.0, 1.6 * abs(dA))
        aa = torch.linspace(-A, A, a.amp_n, device=dev)
        cand = torch.cat([(gam * R)[None].expand(a.amp_n, -1, -1).reshape(-1, nm),
                          (zco[nm] + aa * da)[:, None].expand(-1, a.path_n).reshape(-1, 1)], 1)
        Ep = pr(z_co, cand).view(a.amp_n, a.path_n)
        tfine = torch.linspace(-a.path_ext, 1 + a.path_ext, 4000, device=dev)
        lab_path = nearest(torch.cos(tfine[:, None] * Om) * uc[None] + torch.sin(tfine[:, None] * Om) * perp[None])
        # scan: every code as P's token, amplitude levels around the optimised token's level; others at quant_opt
        lv = (ai_qo[p] + torch.arange(-a.scan_levels, a.scan_levels + 1, device=dev)).clamp(0, len(amp_lat) - 1)
        Kc = len(code_dir)
        cand = torch.cat([code_lat[:, None].expand(-1, len(lv), -1).reshape(-1, nm),
                          amp_lat[lv][None].expand(Kc, -1).reshape(-1, 1)], 1)
        Es = pr(z_qo, cand).view(Kc, len(lv))
        scan_best, scan_arg = Es.min(1)
        enc_tok_swap = float(pr(z_qo, zq[None])[0])                 # the encoder's own token, others optimised
        # slice3: the 3D chart through all four morphologies (amplitude at its optimum; others at cont_opt)
        g3 = torch.linspace(-W, W, a.grid3, device=dev)
        c3 = torch.stack(torch.meshgrid(g3, g3, g3, indexing="ij"), -1).reshape(-1, 3)
        d3 = gnomonic(B, c3)
        E3 = pr(z_co, torch.cat([d3 * R, zco[nm:].expand(len(d3), 1)], 1)).view(a.grid3, a.grid3, a.grid3)
        lab3 = nearest(d3).view(a.grid3, a.grid3, a.grid3)
        key = f"leaf{p}"
        res["probes"][key] = dict(leaf=p, block=[int(bi[p]), int(bj[p])], origin=list(pr.origin), checks=chk,
                                  W=W, theta_max_deg=float(np.rad2deg(np.arctan(W))), Omega_deg=float(np.rad2deg(Om)),
                                  dA_levels=dA, A_levels=A, path_ext=a.path_ext, scan_levels=a.scan_levels,
                                  enc_token_swap=enc_tok_swap, degenerate=extra, basis_from=names,
                                  tokens=dict(q=[int(mi_q[p]), int(ai_q[p])], qo=[int(mi_qo[p]), int(ai_qo[p])]),
                                  seconds=time.time() - t1)
        parr = ({f"{key}_B": B.cpu().numpy(), f"{key}_pts_c": pts_c.cpu().numpy(), f"{key}_cB": cB.cpu().numpy(),
                       f"{key}_code_c3": code_c3.cpu().numpy(), f"{key}_off2": off2.cpu().numpy(),
                       f"{key}_off3": off3.cpu().numpy(), f"{key}_E2": E2.cpu().numpy(), f"{key}_lab2": lab2.cpu().numpy(),
                       f"{key}_Ep": Ep.cpu().numpy(), f"{key}_lab_path": lab_path.cpu().numpy(),
                       f"{key}_scan": Es.cpu().numpy(), f"{key}_scan_levels": lv.cpu().numpy(),
                       f"{key}_cos_c": (code_dir @ uc).cpu().numpy(), f"{key}_cos_co": (code_dir @ uco).cpu().numpy(),
                       f"{key}_E3": E3.cpu().numpy(), f"{key}_lab3": lab3.cpu().numpy(),
                       f"{key}_cells": pr.cells})
        np.savez_compressed(f"{stem}_{key}.npz", **parr)    # each patch as soon as it is done (plot --leaf P)
        Path(f"{stem}.json").write_text(json.dumps(res, indent=1, default=float))
        log(f"  patch {p} (block {int(bi[p])},{int(bj[p])}): theta {theta:.1f} deg, chart {np.rad2deg(np.arctan(W)):.1f} deg, "
            f"Omega {np.rad2deg(Om):.1f} deg, dA {dA:+.1f} levels; best token {float(scan_best.min()):.3f}% "
            f"(code {int(scan_best.argmin())}), optimised token {float(scan_best[mi_qo[p]]):.3f}%, encoder token "
            f"(swapped in) {enc_tok_swap:.3f}%; checks " + ", ".join(f"{m} {v['evaluated']:.3f}/{v['probe_bf16']:.3f}"
                                                                   f"/{v['probe_fp32']:.3f}" for m, v in chk.items())
            + f" ({time.time() - t1:.0f} s)")
    log("done")


def sphere(a):
    """GPU: the latent views of one patch P from the latents saved by compute (no re-optimisation), with the error over
    P's (2 --half + 1)^2-patch neighbourhood:
      sph    the whole great 2-sphere of compute's slice (through the encoder's latent, the optimum and the optimised
             token's code) on a (theta, phi) grid around the optimum; amplitude at its optimum, others at their
             optimised continuous latents;
      amp    the amplitude alone, the morphology fixed: continuous at the optimised and at the encoder's morphology
             (others: optimised continuous latents), and the optimised and the encoder's token's code at every level
             (others: optimised tokens);
      scan   every code as P's token, --scan-levels levels around the optimised token's (others: optimised tokens).
    -> <stem>_leaf<P>_n<n>.npz and probes[leaf<P>]["n<n>"] in the item's json."""
    import torch
    import torch.nn.functional as F
    from ariadne.joint.format import JointDataset, default_root
    from ariadne.joint.mixture import prepare
    from ariadne.joint.model import build_from_checkpoint
    from ariadne.joint.transforms import FieldCodec, inverse_torch_vec
    from ariadne.joint.windows import GRID_BLOCK, KNN, OVERLAP, Grid2DBuilder, collate_windows
    from ariadne.model.mixed_precision import precision_mode
    dev = torch.device(a.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    t0 = time.time()
    z, js, p, key = load(a)
    data = Path(a.data)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model = build_from_checkpoint(ck, dev)
    model.eval()
    ds = JointDataset(js["dataset"], root=a.joint_root or str(default_root()))
    cfg = ck["config"]
    codec = (FieldCodec.from_record(cfg["transforms"][ds.name]) if ds.name in cfg.get("transforms", {})
             else FieldCodec.from_dataset(ds))
    it = ds.item("test", js["item"])
    fi = list(ds.fields).index(js["field"])
    xf = np.asarray(it["values"][fi], np.float64)
    if not np.array_equal(xf, z["true"]):
        raise RuntimeError("the item differs from the compute run's")
    bld = Grid2DBuilder(ds.grid_shape, GRID_BLOCK[2], OVERLAP, KNN)          # as eval_joint.Evaluator.grid_builder
    w = bld.window(codec.forward(js["field"], it["values"][fi]), dict(ds=ds.name, field=js["field"]))
    b = prepare(collate_windows([w]), dev)
    q_gidx = bld.gl.carve[w["q_leaf"], w["q_slot"]]
    L, Q, K = len(w["leaf_logh"]), len(q_gidx), int(a.copies)
    bK = prepare(collate_windows([w] * K), dev)
    ctx = SimpleNamespace(torch=torch, dev=dev, model=model, bK=bK, b=b, q_gidx=q_gidx, Q=Q, L=L, K=K, Y=xf.shape[1],
                          bi=np.asarray(bld.gl.bi), bj=np.asarray(bld.gl.bj), tflat=xf.ravel(),
                          prm=[torch.tensor(v, dtype=torch.float64, device=dev) for v in codec.params(js["field"])],
                          chunk=FINAL["chunk"], prec=a.probe_precision, inverse_torch_vec=inverse_torch_vec,
                          precision_mode=precision_mode)
    pr = PatchProbe(ctx, p, int(a.half))
    tok = model.tok
    code_dir = tok.morph_q.embed.float().to(dev)
    code_lat = code_dir * (float(tok.fsq_scale) / float(tok.morph_q.scale))
    with torch.no_grad():
        amp_lat = tok.amp_q.indices_to_codes(torch.arange(int(tok.amp_L), device=dev)).float()
        amp_lat = amp_lat.reshape(int(tok.amp_L), -1)[:, 0] * float(tok.amp_scale)
    if float(np.abs(code_dir.cpu().numpy() - z["code_dir"]).max()) > 1e-6:
        raise RuntimeError("the codebook differs from the compute run's")
    da = float((amp_lat[1:] - amp_lat[:-1]).abs().median())
    R = float(code_lat.norm(dim=1).mean())
    nm = code_dir.shape[1]
    Z = {m: torch.as_tensor(z[f"z_{m}"], device=dev) for m in MODES}
    zc, zco = Z["cont"][p], Z["cont_opt"][p]
    mi_q, mi_qo = int(z["leaf_mi_q"][p]), int(z["leaf_mi_qo"][p])
    ai_qo = int(z["leaf_ai_qo"][p])
    chk = {}
    for m in MODES:
        ev_ = 100 * float(np.abs(z[f"pred_{m}"].ravel()[pr.cells] - xf.ravel()[pr.cells]).sum()
                          / np.abs(xf.ravel()[pr.cells]).sum())
        chk[m] = dict(evaluated=ev_, probe_bf16=float(pr(Z[m], Z[m][p][None], prec="bf16")[0]),
                      probe=float(pr(Z[m], Z[m][p][None])[0]))
    log(f"patch {p}, {2 * a.half + 1}x{2 * a.half + 1} neighbourhood: checks "
        + ", ".join(f"{m} {v['evaluated']:.3f}/{v['probe_bf16']:.3f}/{v['probe']:.3f}" for m, v in chk.items()))
    B = torch.as_tensor(z[f"{key}_B"], device=dev, dtype=torch.float32)
    th = torch.linspace(0, np.pi, a.sph_nt, device=dev)
    ph = torch.arange(a.sph_np, device=dev) * (2 * np.pi / a.sph_np)
    T, P_ = torch.meshgrid(th, ph, indexing="ij")
    x = (torch.cos(T)[..., None] * B[0] + torch.sin(T)[..., None]
         * (torch.cos(P_)[..., None] * B[1] + torch.sin(P_)[..., None] * B[2])).reshape(-1, nm)
    sph = pr(Z["cont_opt"], torch.cat([F.normalize(x, dim=1) * R, zco[nm:].expand(len(x), 1)], 1))
    log(f"  sphere {a.sph_nt}x{a.sph_np}: {float(sph.min()):.3f}-{float(sph.max()):.3f}% ({time.time() - t0:.0f} s)")
    A = float(a.amp_range)
    aa = torch.linspace(-A, A, a.amp_n, device=dev)
    amp = {}
    for nme, mv in (("cont_opt", zco[:nm]), ("cont", zc[:nm])):
        amp[nme] = pr(Z["cont_opt"], torch.cat([mv.expand(len(aa), nm), (zco[nm] + aa * da)[:, None]], 1))
    lv = torch.arange(ai_qo - int(A) - 3, ai_qo + int(A) + 4, device=dev).clamp(0, len(amp_lat) - 1).unique()
    for nme, k in (("quant_opt", mi_qo), ("quant", mi_q)):
        amp[nme] = pr(Z["quant_opt"], torch.cat([code_lat[k].expand(len(lv), nm), amp_lat[lv][:, None]], 1))
    slv = (ai_qo + torch.arange(-a.scan_levels, a.scan_levels + 1, device=dev)).clamp(0, len(amp_lat) - 1)
    ks = (torch.arange(len(code_dir), device=dev) if a.scan_codes <= 0       # smoke tests: the nearest codes only
          else (code_dir @ F.normalize(zc[:nm], dim=0)).topk(a.scan_codes).indices)
    scan = torch.full((len(code_dir), len(slv)), float("nan"), device=dev, dtype=torch.float64)
    scan[ks] = pr(Z["quant_opt"], torch.cat([code_lat[ks][:, None].expand(-1, len(slv), -1).reshape(-1, nm),
                                             amp_lat[slv][None].expand(len(ks), -1).reshape(-1, 1)], 1)
                  ).view(len(ks), len(slv))
    n = 2 * int(a.half) + 1
    out = data.with_name(f"{data.stem}_{key}_n{n}.npz")
    np.savez_compressed(out, sph=sph.view(a.sph_nt, a.sph_np).cpu().numpy(), sph_theta=th.cpu().numpy(),
                        sph_phi=ph.cpu().numpy(), amp_x=aa.cpu().numpy(),
                        **{f"amp_{k}": v.cpu().numpy() for k, v in amp.items()}, amp_levels=lv.cpu().numpy(),
                        amp_level_x=((amp_lat[lv] - zco[nm]) / da).cpu().numpy(), scan=scan.cpu().numpy(),
                        scan_levels=slv.cpu().numpy(), cells=pr.cells)
    js["probes"][key][f"n{n}"] = dict(half=int(a.half), checks=chk, amp_range=A, da=da, R=R,
                                      precision=a.probe_precision, seconds=time.time() - t0,
                                      grid=[int(a.sph_nt), int(a.sph_np)])
    data.with_suffix(".json").write_text(json.dumps(js, indent=1, default=float))
    log(f"wrote {out} ({time.time() - t0:.0f} s)")


# ──────────────────────────────────────────────────────────────────────────────
# plot
# ──────────────────────────────────────────────────────────────────────────────
ENC, OPT = "#eb6834", "#2a78d6"        # encoder / optimised: categorical slots 2 and 1 of the reference palette
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#8a8984"
TITLE = {"quant": "quantized, encoder", "quant_opt": "quantized, optimized", "cont": "continuous, encoder",
         "cont_opt": "continuous, optimized"}
STYLE = {"quant": ("s", ENC, True), "quant_opt": ("s", OPT, True), "cont": ("o", ENC, False),
         "cont_opt": ("o", OPT, False)}
NAMES = {"riemann2d": "RiemannCurved", "pdebench_cns2d": "PDEBench CNS", "ieu2d_gauss": "IEU Gauss",
         "awa2d_layer": "Acoustic, layered", "alc2d_sin": "Allen-Cahn"}
FIELDS = {"rho": "density", "p": "pressure", "u": "velocity $u$", "v": "velocity $v$"}


def err_cmap():
    """Errors: one neutral ramp, light (small) to dark (large), so the orange / blue marks stay readable on it."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("err", ["#fbfbfa", "#d9d8d3", "#a8a7a1", "#6e6d68", "#3a3936", "#141413"])


def marker(ax, x, y, m, ms=7.5, z=8, **kw):
    """The setting's mark: tokens filled squares, continuous latents hollow circles; orange encoder, blue optimised;
    a white ring keeps them readable on dark ground."""
    import matplotlib.patheffects as pe
    mk, col, filled = STYLE[m]
    h, = ax.plot([x], [y], mk, ms=ms, mfc=col if filled else "none", mec="white" if filled else col,
                 mew=0.9 if filled else 1.8, zorder=z, **kw)
    if not filled:
        h.set_path_effects([pe.Stroke(linewidth=3.2, foreground="white"), pe.Normal()])
    return h


def load(a):
    """The compute output: the item's npz (+ its json) and the patch's arrays (in the item's npz, or in
    <stem>_leaf<P>.npz, written as soon as that patch was done)."""
    data = Path(a.data)
    z = dict(np.load(data))
    js = json.loads(data.with_suffix(".json").read_text())
    p = int(a.leaf) if a.leaf >= 0 else int(js["candidates"][0])
    key = f"leaf{p}"
    if f"{key}_E2" not in z:
        z.update(np.load(data.with_name(f"{data.stem}_{key}.npz")))
    return z, js, p, key


def ordinal(k):
    return f"{k}{'th' if 10 <= k % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(k % 10, 'th')}"


def view_frame(c, elev=22.0, azim=-12.0):
    """Orthographic camera on the unit sphere of the slice (coordinates along b0, b1, b2): looking at c from a little
    below and to the side -> (right, up, towards the viewer), orthonormal, right x up = towards."""
    c = c / np.linalg.norm(c)
    r = np.array([0.0, 1.0, 0.0]) - c[1] * c
    r /= np.linalg.norm(r)                                   # towards b1 (the encoder's side) as seen from c
    u = np.cross(c, r)
    e, z_ = np.deg2rad(elev), np.deg2rad(azim)
    d = np.cos(e) * c - np.sin(e) * u                        # view from below c: c appears above the centre
    u = np.sin(e) * c + np.cos(e) * u
    d, r = np.cos(z_) * d + np.sin(z_) * r, np.cos(z_) * r - np.sin(z_) * d
    return r, u, d


def render_sphere(ax, cax, z, js, p, key, new, near, n, sbest=None, top=15):
    """The great 2-sphere of the slice through the encoder's latent, the optimum and the optimised token's code, seen
    from outside: the error over P's neighborhood (magma, others at their optimised continuous latents, amplitude at
    its optimum), the encoder's error level, the cells of the codes within `near` degrees of this slice, and the four
    latents. new = the sphere probe (n x n neighborhood) or None (the compute run's chart, 5 x 5, where it reaches).
    sbest (opt-in): every code's error as P's token -> the drawn cells of the `top` best tokens are labelled with their
    rank among all codes (1 = best), and so are the encoder's and the optimised token."""
    import matplotlib
    import matplotlib.patheffects as pe
    import torch
    from matplotlib.colors import LogNorm
    from scipy.interpolate import RegularGridInterpolator
    B = z[f"{key}_B"].astype(np.float64)
    cd = z["code_dir"].astype(np.float64)
    kq, kqo = int(z["leaf_mi_q"][p]), int(z["leaf_mi_qo"][p])
    unit = lambda v: v / np.linalg.norm(v)                 # noqa: E731
    s_c = B[:3] @ unit(z["z_cont"][p][:8].astype(np.float64))
    s_co = B[:3] @ unit(z["z_cont_opt"][p][:8].astype(np.float64))
    s_qo, s_q = B[:3] @ cd[kqo], B[:3] @ cd[kq]
    off = np.rad2deg(np.arccos(np.clip(np.linalg.norm(cd @ B[:3].T, axis=1), -1, 1)))   # each code's angle off the slice
    if new is not None:
        th, ph, E = new["sph_theta"], new["sph_phi"], new["sph"]
        f = RegularGridInterpolator((th, np.append(ph, 2 * np.pi)), np.log(np.concatenate([E, E[:, :1]], 1)))

        def land(s):
            t = np.arccos(np.clip(s[:, 0], -1, 1))
            q = np.mod(np.arctan2(s[:, 2], s[:, 1]), 2 * np.pi)
            return np.exp(f(np.stack([t, q], 1)))
    else:
        W = float(js["probes"][key]["W"])
        E2 = z[f"{key}_E2"]
        g = np.linspace(-W, W, E2.shape[0])
        f = RegularGridInterpolator((g, g), np.log(E2), bounds_error=False, fill_value=np.nan)

        def land(s):
            with np.errstate(divide="ignore", invalid="ignore"):
                u, v = s[:, 1] / s[:, 0], s[:, 2] / s[:, 0]
            out = np.exp(f(np.stack([v, u], 1)))
            out[s[:, 0] <= 0.05] = np.nan
            return out
    cen = unit(unit(s_c) + unit(s_co) + unit(s_q) + unit(s_qo))
    r, u, d = view_frame(cen)
    N = 720
    gx = np.linspace(-1, 1, N)
    PX, PY = np.meshgrid(gx, gx, indexing="xy")
    rr = PX ** 2 + PY ** 2
    inside = rr < 1
    S = (PX[..., None] * r + PY[..., None] * u + np.sqrt(np.clip(1 - rr, 0, None))[..., None] * d)[inside]
    Ein = land(S)
    e_enc = float(land(s_c[None])[0])
    fin = Ein[np.isfinite(Ein)]
    norm = LogNorm(vmin=float(fin.min()) * 0.98, vmax=float(np.percentile(fin, 92)))
    cmap = matplotlib.colormaps["magma"]
    rgb = np.ones((N, N, 4))
    rgb[..., 3] = 0.0
    col = cmap(norm(np.where(np.isfinite(Ein), Ein, fin.min())))
    col[~np.isfinite(Ein), :3] = [0.85, 0.85, 0.83]
    light = unit(0.75 * d + 0.45 * u - 0.35 * r)
    shade = 0.62 + 0.38 * np.clip(S @ light, 0, 1)
    col[:, :3] *= shade[:, None]
    rgb[inside] = col
    ax.imshow(rgb, origin="lower", extent=[-1, 1, -1, 1], interpolation="bilinear", zorder=1)
    halo = [pe.withStroke(linewidth=2.6, foreground=INK)]
    halo_w = [pe.withStroke(linewidth=2.6, foreground="white")]
    Eimg = np.full((N, N), np.nan)
    Eimg[inside] = Ein
    cs = ax.contour(PX, PY, Eimg, levels=[e_enc], colors="white", linewidths=1.5, zorder=4)
    for c_ in cs.collections if hasattr(cs, "collections") else [cs]:
        c_.set_path_effects(halo)
    # the codes' cells (exact: nearest of all 8,192 codes), drawn only for codes within `near` degrees of the slice
    lab = np.full((N, N), -1, np.int64)
    X8 = torch.as_tensor(S @ B[:3], dtype=torch.float32)
    C8 = torch.as_tensor(cd, dtype=torch.float32)
    lab[inside] = torch.cat([(X8[i:i + 32768] @ C8.T).argmax(1) for i in range(0, len(X8), 32768)]).numpy()
    shown = [int(k) for k in np.unique(lab[inside]) if off[k] <= near or k in (kq, kqo)]
    for k in sorted(shown, key=lambda k_: -off[k_]):          # nearer codes drawn last, on top
        m = (lab == k).astype(float)
        if k in (kq, kqo):
            cc = ax.contour(PX, PY, m, levels=[0.5], colors=[ENC if k == kq else OPT], linewidths=1.8, zorder=6)
            for c_ in cc.collections if hasattr(cc, "collections") else [cc]:
                c_.set_path_effects(halo_w)
        else:                                                   # fainter the farther the code is off the slice
            f_ = min(1.0, off[k] / max(near, 1e-9))
            ax.contour(PX, PY, m, levels=[0.5], colors="white", linewidths=0.9 - 0.45 * f_, alpha=0.95 - 0.6 * f_,
                       zorder=5)

    def proj(s3):
        s3 = np.atleast_2d(s3)
        return s3 @ r, s3 @ u, s3 @ d
    for k in shown:                       # each code at its projection onto the slice, if that lies in its own cell
        if k in (kq, kqo):
            continue
        x_, y_, d_ = proj(unit(B[:3] @ cd[k]))
        i_, j_ = int(round((y_[0] + 1) / 2 * (N - 1))), int(round((x_[0] + 1) / 2 * (N - 1)))
        if d_[0] > 0 and 0 <= i_ < N and 0 <= j_ < N and lab[i_, j_] == k:
            f_ = min(1.0, off[k] / max(near, 1e-9))
            ax.plot(x_, y_, "o", ms=3.6 - 2.2 * f_, mfc="white", mec=INK, mew=0.4, alpha=1.0 - 0.5 * f_, zorder=6)
    # rings of equal angle from the optimum, the limb
    for ang in range(10, 90, 10):
        t = np.linspace(0, 2 * np.pi, 400)
        ring = np.stack([np.full_like(t, np.cos(np.deg2rad(ang))), np.sin(np.deg2rad(ang)) * np.cos(t),
                         np.sin(np.deg2rad(ang)) * np.sin(t)], 1)
        x_, y_, d_ = proj(ring)
        x_, y_ = np.where(d_ > 0, x_, np.nan), np.where(d_ > 0, y_, np.nan)
        ax.plot(x_, y_, color="white", lw=0.45, ls=(0, (1.5, 2.0)), alpha=0.65, zorder=3)
        if ang in (10, 20, 30, 40):
            k = int(np.nanargmin(np.where(d_ > 0, 0.9 * y_ + x_, np.nan)))      # the ring's lower-left point
            ax.text(x_[k], y_[k], f"{ang}°", fontsize=5.0, color="white", ha="center", va="center", zorder=7,
                    path_effects=[pe.withStroke(linewidth=1.8, foreground=INK)])
    t = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(t), np.sin(t), color=INK2, lw=0.7, zorder=2)
    # the encoder's latent -> the optimum along the great circle
    om = np.arccos(np.clip(unit(s_c) @ unit(s_co), -1, 1))
    tt = np.linspace(0, 1, 60)
    arc = (np.sin((1 - tt) * om)[:, None] * unit(s_c) + np.sin(tt * om)[:, None] * unit(s_co)) / np.sin(om)
    x_, y_, _ = proj(arc)
    ax.plot(x_[3:-6], y_[3:-6], color="white", lw=1.1, zorder=7, path_effects=halo)
    ax.annotate("", xy=(x_[-5], y_[-5]), xytext=(x_[-9], y_[-9]), zorder=8,
                arrowprops=dict(arrowstyle="-|>", color="white", lw=1.1, mutation_scale=8))
    xm, ym = x_[30], y_[30]
    ax.text(xm, ym - 0.06, f"{np.rad2deg(om):.0f}°", fontsize=6, color="white", ha="center", va="top", zorder=8,
            path_effects=[pe.withStroke(linewidth=2.0, foreground=INK)])
    for s3, m in ((s_qo, "quant_opt"), (unit(s_q), "quant"), (s_c, "cont"), (s_co, "cont_opt")):
        x_, y_, _ = proj(unit(s3))
        marker(ax, x_[0], y_[0], m)
    if sbest is not None:                    # each drawn cell's token: its error rank among all codes (1 = best)
        rank = np.empty(len(sbest), int)
        rank[np.argsort(np.where(np.isfinite(sbest), sbest, np.inf), kind="stable")] = np.arange(1, len(sbest) + 1)
        lab_halo = [pe.withStroke(linewidth=2.2, foreground=INK)]
        for k in shown:
            if k in (kq, kqo) or rank[k] > top:
                continue
            ii, jj = np.nonzero(lab == k)
            if len(ii) < 30:                 # a sliver at the limb: no room for a label
                continue
            ax.text(float(gx[jj].mean()), float(gx[ii].mean()), str(rank[k]), fontsize=6.2, fontweight="bold",
                    color="white", ha="center", va="center", zorder=9, path_effects=lab_halo)
        for k, s3, col in ((kq, unit(s_q), ENC), (kqo, s_qo, OPT)):       # beside the tokens' squares
            x_, y_, _ = proj(unit(s3))
            ax.text(x_[0] + 0.075, y_[0] + 0.005, str(rank[k]), fontsize=6.6, fontweight="bold", color=col,
                    ha="left", va="center", zorder=9, path_effects=[pe.withStroke(linewidth=2.4, foreground="white")])
    ax.set_xlim(-1.03, 1.03); ax.set_ylim(-1.03, 1.03); ax.set_aspect("equal")
    ax.axis("off")
    if cax is None:
        cax = ax.inset_axes([0.2, -0.045, 0.6, 0.028])
    cb = ax.figure.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cb.ax.tick_params(labelsize=5.6, length=2, pad=1)
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    tks = [v for v in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 15, 20, 30) if norm.vmin <= v <= norm.vmax]
    cb.ax.xaxis.set_major_locator(FixedLocator(tks))
    cb.ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    cb.ax.xaxis.set_minor_formatter(NullFormatter())
    cb.set_label(f"error over the {n}$\\times${n} neighborhood (%); white: the encoder's level", fontsize=5.8,
                 labelpad=1)
    cb.ax.axvline(e_enc, color="white", lw=1.6)
    cb.ax.axvline(e_enc, color=INK, lw=0.5)
    return dict(e_enc=e_enc, shown=shown, off_q=float(off[kq]), omega=float(np.rad2deg(om)), preview=new is None)


def plot(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    z, js, p, key = load(a)
    pj = js["probes"][key]
    half = int(a.half)
    n = 2 * half + 1
    data = Path(a.data)
    nfile = data.with_name(f"{data.stem}_{key}_n{n}.npz")
    new = dict(np.load(nfile)) if nfile.exists() else None
    plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.2, "axes.labelsize": 6.8, "xtick.labelsize": 6.3,
                         "ytick.labelsize": 6.3, "legend.fontsize": 6.2, "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.edgecolor": INK2,
                         "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "font.family": "DejaVu Sans", "mathtext.default": "regular"})
    ecm = err_cmap()
    true = z["true"]
    bi, bj = int(z["leaf_bi"][p]), int(z["leaf_bj"][p])
    i0, j0 = bi - half, bj - half
    sl = (slice(i0 * 4, (i0 + n) * 4), slice(j0 * 4, (j0 + n) * 4))
    pc = half * 4 - 0.5
    tflat = true.ravel()
    rows, cols = np.arange(i0 * 4, (i0 + n) * 4), np.arange(j0 * 4, (j0 + n) * 4)
    cells = (rows[:, None] * true.shape[1] + cols[None, :]).ravel()
    rows, cols = np.arange(bi * 4, bi * 4 + 4), np.arange(bj * 4, bj * 4 + 4)
    Pcells = (rows[:, None] * true.shape[1] + cols[None, :]).ravel()

    def rel(m, where):
        return 100 * float(np.abs(z[f"pred_{m}"].ravel()[where] - tflat[where]).sum() / np.abs(tflat[where]).sum())
    errP = {m: rel(m, Pcells) for m in MODES}
    errN = {m: rel(m, cells) for m in MODES}
    short = {"quant": "quantized,\nencoder", "quant_opt": "quantized,\noptimized", "cont": "continuous,\nencoder",
             "cont_opt": "continuous,\noptimized"}

    fig = plt.figure(figsize=(7.2, 9.6))
    outer = fig.add_gridspec(2, 1, height_ratios=[2.35, 4.95], hspace=0.12, left=0.075, right=0.93, top=0.965,
                             bottom=0.05)
    top = outer[0].subgridspec(2, 7, width_ratios=[1, 1, 1, 1, 1, 1, 0.07], wspace=0.08, hspace=0.42)
    bot = outer[1].subgridspec(2, 1, height_ratios=[1.25, 1], hspace=0.42)

    # ── fields ──
    vlo, vhi = np.percentile(true[sl], [1, 99])
    ax = fig.add_subplot(top[0, 0])
    ax.imshow(true.T, origin="lower", cmap="viridis", vmin=float(np.percentile(true, 1)),
              vmax=float(np.percentile(true, 99)), interpolation="nearest")
    for lw_, c_ in ((1.6, "white"), (0.6, INK)):
        ax.add_patch(Rectangle((i0 * 4 - 0.5, j0 * 4 - 0.5), n * 4, n * 4, fill=False, ec=c_, lw=lw_))
    ax.set_title(f"{NAMES.get(js['dataset'], js['dataset'])},\n{FIELDS.get(js['field'], js['field'])}", pad=3)
    ax.set_xticks([]); ax.set_yticks([])
    ax.text(0.5, -0.05, f"test item {js['item']}", transform=ax.transAxes, ha="center", va="top", fontsize=6,
            color=INK2)

    def region(axr, img, cmap, vmin, vmax, title, sub=None):
        im = axr.imshow(img.T, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        for k in range(1, n):
            axr.axvline(k * 4 - 0.5, color="white", lw=0.45, alpha=0.75)
            axr.axhline(k * 4 - 0.5, color="white", lw=0.45, alpha=0.75)
        axr.add_patch(Rectangle((pc, pc), 4, 4, fill=False, ec="white", lw=2.2, zorder=5))
        axr.add_patch(Rectangle((pc, pc), 4, 4, fill=False, ec=INK, lw=0.9, zorder=6))
        axr.set_xticks([]); axr.set_yticks([])
        if title:
            axr.set_title(title, pad=3)
        if sub:
            axr.text(0.5, -0.05, sub, transform=axr.transAxes, ha="center", va="top", fontsize=6.1, color=INK,
                     linespacing=1.25)
        return im
    im = region(fig.add_subplot(top[0, 1]), true[sl], "viridis", vlo, vhi, "truth:\npatch P (box)",
                f"P and its {n * n - 1}\nneighbors")
    for k, m in enumerate(MODES):
        ax = fig.add_subplot(top[0, 2 + k])
        region(ax, z[f"pred_{m}"][sl], "viridis", vlo, vhi, short[m],
               f"P: {errP[m]:.2f}%\n{n}$\\times${n}: {errN[m]:.2f}%")
        mk, col, filled = STYLE[m]
        ax.plot([0.09], [0.91], mk, transform=ax.transAxes, ms=5.5, mfc=col if filled else "white",
                mec="white" if filled else col, mew=0.8 if filled else 1.5, zorder=9, clip_on=False)
    cb = fig.colorbar(im, cax=fig.add_subplot(top[0, 6]))
    cb.ax.tick_params(labelsize=5.8)
    emax = max(float(np.percentile(np.abs(z[f"pred_{m}"][sl] - true[sl]), 99)) for m in MODES)
    axt = fig.add_subplot(top[1, 0:2])
    axt.axis("off")
    q = [int(z["leaf_mi_q"][p]), int(z["leaf_ai_q"][p])]
    qo = [int(z["leaf_mi_qo"][p]), int(z["leaf_ai_qo"][p])]
    txt = (f"P: $4\\times4$ cells, one 23-bit token\n(8,192 codes $\\times$ 1,024 levels)\n"
           f"errors: relative $L^1$ over P and over\nits ${n}\\times{n}$ neighborhood of patches\n"
           f"encoder's token: code {q[0]}, level {q[1]}\noptimized token: code {qo[0]}, level {qo[1]}")
    axt.text(-0.02, 1.02, txt, transform=axt.transAxes, va="top", ha="left", fontsize=6.1, color=INK,
             linespacing=1.32)
    handles = [Line2D([], [], ls="none", marker=STYLE[m][0], ms=5.5, mfc=STYLE[m][1] if STYLE[m][2] else "white",
                      mec="white" if STYLE[m][2] else STYLE[m][1], mew=0.8 if STYLE[m][2] else 1.5,
                      label=short[m].replace(",\n", ", ")) for m in MODES]
    axt.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.04, -0.12), frameon=False, ncol=1,
               handletextpad=0.3, borderaxespad=0.0, labelspacing=0.25, fontsize=5.9)
    for k, m in enumerate(MODES):
        ime = region(fig.add_subplot(top[1, 2 + k]), np.abs(z[f"pred_{m}"][sl] - true[sl]), ecm, 0.0, emax,
                     "|error|")
    cb = fig.colorbar(ime, cax=fig.add_subplot(top[1, 6]))
    cb.ax.tick_params(labelsize=5.8)

    # ── the latent of P: morphology on its sphere, amplitude alone ──
    g3 = bot[0].subgridspec(1, 2, width_ratios=[1.0, 0.92], wspace=0.22)
    axs = fig.add_subplot(g3[0])
    sbest_all = (new["scan"] if new is not None else z[f"{key}_scan"]).min(1)
    info = render_sphere(axs, None, z, js, p, key, new, float(a.near), n if new else 5, sbest=sbest_all)
    axs.set_title("morphology: a great sphere through the latents", pad=2)
    near_txt = (f"an exact slice of the 8D sphere (amplitude at its optimum; others: optimized latents).\n"
                f"Cells and dots: the codes within {a.near:g}° of the slice, fainter the farther off it (the "
                f"encoder's\ntoken's code is {info['off_q']:.0f}° off it, the optimized token's on it). Numbers: the "
                f"token's error rank of 8,192.")
    axs.text(0.5, -0.135, near_txt, transform=axs.transAxes, ha="center", va="top", fontsize=5.6, color=INK2,
             linespacing=1.3)
    ga = g3[1].subgridspec(2, 1, height_ratios=[1, 1.35], hspace=0.12)
    axq = fig.add_subplot(ga[0])
    ax = fig.add_subplot(ga[1], sharex=axq)
    if new is not None:
        x, yc, ycc = new["amp_x"], new["amp_cont_opt"], new["amp_cont"]
        lx, yqo, yq = new["amp_level_x"], new["amp_quant_opt"], new["amp_quant"]
    else:                                     # preview: the compute run's morphology x amplitude plane (5 x 5)
        Ep = z[f"{key}_Ep"]
        Om, ext, A = float(pj["Omega_deg"]), float(pj["path_ext"]), float(pj["A_levels"])
        tg = np.linspace(-ext, 1 + ext, Ep.shape[1])
        x = np.linspace(-A, A, Ep.shape[0])
        yc = np.array([np.interp(1.0, tg, row) for row in Ep])
        ycc = np.array([np.interp(0.0, tg, row) for row in Ep])
        lv = z[f"{key}_scan_levels"]
        a_co = float(z["leaf_a_co"][p])
        lx = (z["amp_lat"][lv] - a_co) / float(js["da"])
        yqo, yq = z[f"{key}_scan"][qo[0]], z[f"{key}_scan"][q[0]]
    a_co = float(z["leaf_a_co"][p])
    dA = (float(z["leaf_a_c"][p]) - a_co) / float(js["da"])
    xlo, xhi = float(max(min(x.min(), lx.min()), -max(abs(x.min()), 1))), float(max(x.max(), lx.max()))
    mids = 0.5 * (lx[1:] + lx[:-1])
    for ax_ in (axq, ax):
        for m_ in mids:
            ax_.axvline(m_, color="#e4e3df", lw=0.6, zorder=1)
        for s_ in ("top", "right"):
            ax_.spines[s_].set_visible(False)
    axq.plot(lx, yqo, "-s", ms=3.0, lw=0.7, color=OPT, mfc=OPT, mec="white", mew=0.4, zorder=4,
             label="optimized token's code")
    axq.plot(lx, yq, "-s", ms=3.0, lw=0.7, color=ENC, mfc=ENC, mec="white", mew=0.4, zorder=4,
             label="encoder's token's code")
    lv_all = new["amp_levels"] if new is not None else z[f"{key}_scan_levels"]
    for lev, yy, m in ((qo[1], yqo, "quant_opt"), (q[1], yq, "quant")):
        hit = np.flatnonzero(lv_all == lev)
        if len(hit):
            marker(axq, float(lx[hit[0]]), float(yy[hit[0]]), m)
    axq.set_title("amplitude alone (morphology fixed)", pad=3)
    axq.text(0.02, 0.97, "tokens: every level\n(others: optimized tokens)", transform=axq.transAxes, ha="left",
             va="top", fontsize=5.7, color=INK2)
    axq.legend(loc="upper right", frameon=False, fontsize=5.6, handlelength=1.6, borderaxespad=0.1)
    yy_ = np.concatenate([yqo, yq])                          # headroom above the curves for the label and legend
    axq.set_ylim(float(yy_.min()) - 0.10 * float(np.ptp(yy_)), float(yy_.max()) + 0.60 * float(np.ptp(yy_)))
    plt.setp(axq.get_xticklabels(), visible=False)
    ax.plot(x, yc, color=OPT, lw=1.4, zorder=3, label="optimized morphology")
    ax.plot(x, ycc, color=ENC, lw=1.4, ls=(0, (4, 2)), zorder=3, label="encoder's morphology")
    marker(ax, 0.0, float(np.interp(0.0, x, yc)), "cont_opt")
    marker(ax, dA, float(np.interp(dA, x, ycc)), "cont")
    ax.set_xlim(xlo, xhi)
    ax.set_xlabel("amplitude: level spacings from the optimized\ncontinuous amplitude (grey: the levels' cells)")
    ax.text(0.02, 0.04, "continuous\n(others: optimized latents)", transform=ax.transAxes, ha="left", va="bottom",
            fontsize=5.7, color=INK2)
    ax.legend(loc="lower right", frameon=False, fontsize=5.6, handlelength=1.8, borderaxespad=0.1)
    nn_ = n if new else 5
    ax.set_ylabel(f"error over the {nn_}$\\times${nn_} neighborhood (%)")
    ax.yaxis.set_label_coords(-0.13, 0.93)

    # ── every code, every patch ──
    g4 = bot[1].subgridspec(1, 2, width_ratios=[1.3, 1], wspace=0.24)
    ax = fig.add_subplot(g4[0])
    sbest = (new["scan"] if new is not None else z[f"{key}_scan"]).min(1)
    cos_c = z[f"{key}_cos_c"]
    ang = np.rad2deg(np.arccos(np.clip(cos_c, -1, 1)))
    ax.scatter(ang, sbest, s=2.0, c=MUTED, alpha=0.45, lw=0, rasterized=True, zorder=2)
    rank_ang = np.empty(len(ang), int)
    rank_ang[np.argsort(-cos_c, kind="stable")] = np.arange(len(ang))
    rank_err = np.empty(len(ang), int)
    rank_err[np.argsort(sbest, kind="stable")] = np.arange(len(ang))
    kq, kqo, kb = q[0], qo[0], int(np.nanargmin(sbest))
    if kb != kqo:
        ax.plot([ang[kb]], [sbest[kb]], "D", ms=5, mfc="white", mec=INK, mew=1.0, zorder=7)
    marker(ax, ang[kq], sbest[kq], "quant")
    marker(ax, ang[kqo], sbest[kqo], "quant_opt")
    ax.set_yscale("log")
    y0, y1 = float(np.nanmin(sbest)), float(np.nanmax(sbest))
    tk = [t for t in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 80, 100)
          if y0 * 0.97 <= t <= y1 * 1.03]
    ax.yaxis.set_major_locator(FixedLocator(tk))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(0, float(np.percentile(ang, 99.8)))
    ax.set_xlabel("angle between the code and the encoder's latent (°)")
    ax.set_ylabel(f"error over the {n if new else 5}$\\times${n if new else 5} neighborhood (%)")
    ax.set_title("all 8,192 codes as P's token (others: optimized tokens)", pad=3)
    note = (f"encoder's token = the code nearest to its latent:\n   error rank {rank_err[kq] + 1:,} of {len(ang):,}\n"
            f"optimized token: the {ordinal(rank_ang[kqo] + 1)}-nearest code,\n   error rank {rank_err[kqo] + 1:,}")
    if kb != kqo:
        note += f"\n$\\diamond$ best single-patch token: the {ordinal(rank_ang[kb] + 1)}-nearest code"
    ax.text(0.98, 0.04, note, transform=ax.transAxes, ha="right", va="bottom", fontsize=5.9, color=INK,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#d9d8d3", lw=0.5), zorder=9)
    ax.grid(True, which="major", color="#ecebe7", lw=0.5, zorder=0)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax = fig.add_subplot(g4[1])
    a_cc, a_cq = z["leaf_ang_c_co"], z["leaf_ang_c_q"]
    nn = float(np.median(z["nn_ang"]))
    bins = np.linspace(0, float(np.percentile(np.concatenate([a_cc, a_cq]), 99.5)), 40)
    ax.hist(a_cc, bins=bins, color=OPT, alpha=0.28, lw=0, zorder=2)
    ax.hist(a_cc, bins=bins, histtype="step", color=OPT, lw=1.2, zorder=3, label="to the optimized latent")
    ax.hist(a_cq, bins=bins, histtype="step", color=ENC, lw=1.2, zorder=3, label="to its own token's code")
    ax.axvline(nn, color=INK, lw=0.8, ls=(0, (3, 2)), zorder=4)
    halo = [pe.withStroke(linewidth=2.2, foreground="white")]
    ax.text(nn + 0.8, ax.get_ylim()[1] * 0.985, "median angle\nbetween codes", fontsize=5.6, va="top", ha="left",
            color=INK, path_effects=halo, zorder=5)
    ax.plot([a_cc[p]], [0], "^", ms=6, mfc=OPT, mec="white", mew=0.6, clip_on=False, zorder=6)
    ax.annotate("P", (a_cc[p], 0), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=6, color=INK)
    ax.set_xlabel("angle from the encoder's latent (°)")
    ax.set_ylabel("patches")
    ax.set_title(f"all {len(a_cc):,} patches of this field", pad=3)
    ax.legend(loc="upper right", frameon=False, handlelength=1.4, borderaxespad=0.1)
    chg = float(np.mean(z["leaf_mi_q"] != z["leaf_mi_qo"]))
    lchg = float(np.mean(z["leaf_ai_q"] != z["leaf_ai_qo"]))
    near4 = float(np.mean(z["leaf_rank_qo"] < 4))
    da_lv = np.abs(z["leaf_a_c"] - z["leaf_a_co"]) / float(js["da"])
    stats = (f"medians: {np.median(a_cq):.0f}° to its token, {np.median(a_cc):.0f}° to the optimum\n"
             f"optimized token: a new code for {100 * chg:.0f}% and a new\nlevel for {100 * lchg:.0f}% of the "
             f"patches; its code is one of\nthe 4 nearest to the encoder's latent for {100 * near4:.0f}%\n"
             f"optimized amplitude: median {np.median(da_lv):.1f} levels away")
    ax.text(0.98, 0.76, stats, transform=ax.transAxes, ha="right", va="top", fontsize=5.6, color=INK2,
            linespacing=1.3, path_effects=halo)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    if new is None:
        fig.text(0.5, 0.996, "PREVIEW: latent panels from the first run (5$\\times$5 neighborhood; grey: not "
                 "evaluated); the 3$\\times$3 sphere probe is pending", ha="center", va="top", fontsize=6,
                 color="#b3261e")
    out = Path(a.fig_out)
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"{js['dataset']}_{js['item']}_{js['field']}_leaf{p}_n{n}"
    fig.savefig(f"{stem}.png", dpi=220)
    fig.savefig(f"{stem}.pdf")
    plt.close(fig)
    print("wrote", f"{stem}.png", f"{stem}.pdf", info)


PLOTLY = "https://cdn.jsdelivr.net/npm/plotly.js-dist-min@2.35.2/plotly.min.js"


def plot3d(a):
    """Interactive 3D view (standalone HTML, Plotly from a CDN): the great 3-sphere through all four morphologies of P
    in a gnomonic chart (Voronoi cells are convex polyhedra there). Shown: the region where P's continuous latent beats
    the encoder's (an isosurface of the error, amplitude at its optimum, others at their optimised latents), the exact
    cells of the encoder's and the optimised token (half-space intersections over all 8,192 codes), the codes near this
    3-sphere shaded by the error with that token, and the four latents."""
    from scipy.interpolate import RegularGridInterpolator
    from scipy.spatial import ConvexHull, HalfspaceIntersection
    z, js, p, key = load(a)
    pj = js["probes"][key]
    W = float(pj["W"])
    E3, cB, pts = z[f"{key}_E3"], z[f"{key}_cB"].astype(np.float64), z[f"{key}_pts_c"].astype(np.float64)
    g = np.linspace(-W, W, E3.shape[0])
    f = RegularGridInterpolator((g, g, g), E3)
    e_enc = float(f(np.clip(pts[0], -W, W)[None])[0])
    e_min = float(E3.min())
    sbest = z[f"{key}_scan"].min(1)
    kq, kqo = int(pj["tokens"]["q"][0]), int(pj["tokens"]["qo"][0])

    def cell(k, inside):
        d = cB[k][None] - cB                                        # (K, 4): (e_k - e_j) . [b0, b1, b2, b3]
        d = np.delete(d, k, axis=0)
        hs = np.concatenate([-d[:, 1:], -d[:, :1]], 1)               # A x + c <= 0  <=>  d0 + d[1:] . x >= 0
        box = np.concatenate([np.eye(3), -np.eye(3)])
        hs = np.concatenate([hs, np.concatenate([box, np.full((6, 1), -W)], 1)])
        hi = HalfspaceIntersection(hs, np.asarray(inside, np.float64))
        hull = ConvexHull(hi.intersections)
        return hi.intersections, hull.simplices
    meshes = []
    for k, inside, col, name in ((kq, pts[0], ENC, "cell of the encoder's token"),
                                 (kqo, pts[3], OPT, "cell of the optimized token")):
        try:
            v, t = cell(k, inside)
            meshes.append(dict(type="mesh3d", x=v[:, 0].round(5).tolist(), y=v[:, 1].round(5).tolist(),
                               z=v[:, 2].round(5).tolist(), i=t[:, 0].tolist(), j=t[:, 1].tolist(),
                               k=t[:, 2].tolist(), color=col, opacity=0.18, flatshading=True, name=name,
                               showlegend=True, hoverinfo="name"))
        except Exception as e:                                      # noqa: BLE001
            print(f"cell of code {k}: {e}")
    c3 = cB[:, 1:] / np.where(cB[:, :1] > 1e-9, cB[:, :1], np.nan)
    off3 = z[f"{key}_off3"]
    sel = np.flatnonzero((np.abs(c3) <= W).all(1) & (off3 < float(np.percentile(off3[(np.abs(c3) <= W).all(1)], 40))))
    lvl = np.log10(sbest)
    codes = dict(type="scatter3d", mode="markers", x=c3[sel, 0].round(5).tolist(), y=c3[sel, 1].round(5).tolist(),
                 z=c3[sel, 2].round(5).tolist(),
                 marker=dict(size=(7 - 5 * off3[sel] / max(float(off3[sel].max()), 1e-9)).round(2).tolist(),
                             color=lvl[sel].round(4).tolist(), colorscale=[[0, "#fbfbfa"], [0.5, "#8a8984"],
                                                                          [1, "#141413"]],
                             cmin=float(np.log10(max(e_min, 1e-6))), cmax=float(np.percentile(lvl[sel], 95)),
                             line=dict(width=0.5, color="#52514e"), opacity=0.9),
                 text=[f"code {int(k)}: error {sbest[k]:.2f}%, {off3[k]:.1f}° off this slice" for k in sel],
                 hoverinfo="text", name="codes near this slice (shade: error with that token)")
    lat = []
    for idx, m, sym in ((0, "cont", "circle-open"), (1, "cont_opt", "circle-open"), (2, "quant", "square"),
                        (3, "quant_opt", "square")):
        _, col, _ = STYLE[m]
        lat.append(dict(type="scatter3d", mode="markers", x=[float(pts[idx, 0])], y=[float(pts[idx, 1])],
                        z=[float(pts[idx, 2])], marker=dict(size=9, color=col, symbol=sym, line=dict(width=3, color=col)),
                        name=TITLE[m], hoverinfo="name"))
    lat.append(dict(type="scatter3d", mode="lines", x=[float(pts[0, 0]), float(pts[1, 0])],
                    y=[float(pts[0, 1]), float(pts[1, 1])], z=[float(pts[0, 2]), float(pts[1, 2])],
                    line=dict(color=INK, width=4), name="encoder latent → optimum", hoverinfo="name"))
    iso = dict(type="isosurface", value=np.log10(E3).ravel().round(5).tolist(),
               isomin=float(np.log10(e_enc)), isomax=float(np.log10(e_enc)), surface=dict(count=1),
               caps=dict(x=dict(show=False), y=dict(show=False), z=dict(show=False)),
               colorscale=[[0, "#6e6d68"], [1, "#6e6d68"]], showscale=False, opacity=0.22,
               name=f"continuous latents better than the encoder's (< {e_enc:.2f}%)", showlegend=True,
               hoverinfo="name")
    payload = dict(grid=g.round(6).tolist(), iso=iso, meshes=meshes, codes=codes, lat=lat)
    title = (f"{NAMES.get(js['dataset'], js['dataset'])} item {js['item']}, {js['field']}: the latent of patch {p} "
             f"in an exact 3D slice of the 8D morphology sphere")
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Patch latent in 3D</title>
<script src="{PLOTLY}"></script>
<style>
:root {{ --surface: #fcfcfb; --ink: #0b0b0b; --ink2: #52514e; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ --surface: #1a1a19; --ink: #f0efec; --ink2: #c3c2b7; }} }}
:root[data-theme="dark"] {{ --surface: #1a1a19; --ink: #f0efec; --ink2: #c3c2b7; }}
body {{ margin: 0; background: var(--surface); color: var(--ink); font: 14px/1.45 system-ui, sans-serif; }}
main {{ max-width: 1100px; margin: 0 auto; padding: 16px; }}
h1 {{ font-size: 17px; margin: 4px 0 6px; }}
p {{ color: var(--ink2); margin: 4px 0 10px; max-width: 70ch; }}
#plot {{ width: 100%; height: min(78vh, 760px); }}
</style></head><body><main>
<h1>{title}</h1>
<p>Each point of this 3D chart is one morphology direction on the 3-sphere through all four latents of the patch
(gnomonic chart centred on the optimized latent, so Voronoi cells are flat-faced polyhedra). The gray surface encloses
the morphologies that give a lower error than the encoder's continuous latent (amplitude at its optimum, every other
patch at its optimized latent). The orange and blue polyhedra are the exact cells of the encoder's and the optimized
token. Drag to rotate; click legend entries to hide them.</p>
<div id="plot"></div>
</main>
<script>
const D = {json.dumps(payload)};
const g = D.grid, n = g.length, X = [], Y = [], Z = [];
for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) for (let k = 0; k < n; k++) {{ X.push(g[i]); Y.push(g[j]); Z.push(g[k]); }}
Object.assign(D.iso, {{x: X, y: Y, z: Z}});
const ink = getComputedStyle(document.documentElement).getPropertyValue('--ink').trim();
const ax = t => ({{title: {{text: t}}, showticklabels: false, zeroline: false, gridcolor: 'rgba(128,128,128,0.25)', showbackground: false}});
Plotly.newPlot('plot', [D.iso, ...D.meshes, D.codes, ...D.lat], {{
  paper_bgcolor: 'rgba(0,0,0,0)', font: {{color: ink, size: 12}}, margin: {{l: 0, r: 0, t: 0, b: 0}},
  legend: {{x: 0, y: 1, bgcolor: 'rgba(0,0,0,0)'}},
  scene: {{xaxis: ax('toward the encoder latent'), yaxis: ax('toward the optimized token'), zaxis: ax("toward the encoder's token"), aspectmode: 'cube'}}
}}, {{responsive: true, displaylogo: false}});
</script></body></html>
"""
    out = Path(a.fig_out)
    out.mkdir(parents=True, exist_ok=True)
    f_ = out / f"{js['dataset']}_{js['item']}_{js['field']}_leaf{p}_3d.html"
    f_.write_text(html)
    print("wrote", f_, f"({f_.stat().st_size / 1e6:.1f} MB; encoder-level {e_enc:.3f}%, min {e_min:.3f}%)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["compute", "sphere", "plot", "plot3d"])
    ap.add_argument("--ckpt", default="/path/to/work/ariadne/AE/Ariadne_public_fields_geo/ckpt_final.pt")
    ap.add_argument("--dataset", default="riemann2d")
    ap.add_argument("--item", type=int, default=2601, help="test item (2601 = the appendix render of the four settings)")
    ap.add_argument("--field", default="rho")
    ap.add_argument("--leaves", default="", help="compute: candidate patches (comma list) instead of the automatic pick")
    ap.add_argument("--joint-root", default="")
    ap.add_argument("--copies", type=int, default=128, help="compute: window copies per probe decode")
    ap.add_argument("--zoom", type=float, default=1.6, help="compute: chart half-width / the largest angle to b0")
    ap.add_argument("--grid", type=int, default=121, help="compute: 2D landscape grid")
    ap.add_argument("--label-grid", type=int, default=601, help="compute: 2D Voronoi label grid")
    ap.add_argument("--grid3", type=int, default=41, help="compute: 3D landscape grid")
    ap.add_argument("--path-n", type=int, default=161)
    ap.add_argument("--amp-n", type=int, default=121)
    ap.add_argument("--path-ext", type=float, default=0.6, help="compute: path beyond both latents (fraction of it)")
    ap.add_argument("--scan-levels", type=int, default=3, help="compute: amplitude levels each side in the scan")
    ap.add_argument("--probe-precision", choices=["fp32", "bf16"], default="fp32",
                    help="compute: precision of the probe decodes (fp32: smooth landscapes; bf16 about 3x faster)")
    ap.add_argument("--out", default="/path/to/scratch/ariadne/latent_patch")
    ap.add_argument("--data", default="", help="plot: the compute npz")
    ap.add_argument("--leaf", type=int, default=-1, help="plot: the patch (default: the first candidate)")
    ap.add_argument("--half", type=int, default=1, help="sphere / plot: neighbourhood of (2 half + 1)^2 patches")
    ap.add_argument("--sph-nt", type=int, default=181, help="sphere: polar angles from the optimum (0-180 deg)")
    ap.add_argument("--sph-np", type=int, default=180, help="sphere: azimuths")
    ap.add_argument("--amp-range", type=float, default=12, help="sphere: amplitude levels each side of the optimum")
    ap.add_argument("--device", default="cuda", help="sphere: torch device (cpu only for smoke tests)")
    ap.add_argument("--scan-codes", type=int, default=0, help="sphere: scan only the n codes nearest to the "
                    "encoder's latent (smoke tests; 0 = all)")
    ap.add_argument("--near", type=float, default=25.0, help="plot: show the cells of codes within this angle (deg) "
                    "of the slice")
    ap.add_argument("--fig-out", default=str(REPO / "renders" / "latent_patch"))
    a = ap.parse_args()
    if a.mode == "compute":
        compute(a)
    elif a.mode == "sphere":
        sphere(a)
    elif a.mode == "plot":
        plot(a)
    else:
        plot3d(a)


if __name__ == "__main__":
    main()
