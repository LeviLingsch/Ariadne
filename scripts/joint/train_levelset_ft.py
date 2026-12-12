#!/usr/bin/env python
"""Fine-tune Ariadne to code the SIGNED level-set field (route As of scripts/joint/levelset_codec.py; 16 Oct 2026).

The signed counterpart of train_geometry_ft.py's route A. Starts from a phase-B checkpoint (default: Ariadne) and
trains what phase B trains (tokenizer encoder + heads, encoder context, context decoder; the local decoder stays frozen;
23 bits per token unchanged). Data: scripts/joint/levelset_ft_data.py (k^3 carriers per leaf of the n_max 16 / 32 / 64
caches carrying sigma = f / ell, f the signed source-normal distance field).
One optimizer step = one micro-batch; AdamW (wd 0.01), clip 1.0, lr warm-up then cosine to 0 at --steps.
Loss = field + aux + VQ commitment + geo_weight * geo:
  field  window mean of |pred - target| over the decoded queries (normalised sigma);
  aux    0.1 |stat heads - patch mean / log-std| on the scored leaves (as phase B);
  geo    mean over geometry sites of |n* . (X - p*)| / h + tan_weight |X - X*| / h, X = one Newton step of the decoded
         field from the site (central differences, levelset_ft_data docstring), h the own leaf's half-size.
Opt-in thin-part handling (19 Oct 2026): --field-squash C codes g = C sbar tanh(f / (C sbar)) instead of f (geo targets
then the exact g's Newton step; validation and levelset_codec.py with the same --field-squash); --band-weight B weights
the field loss by 1 + B on queries with |f| < 1 spacing (logged `field` stays the unweighted mean).
Opt-in (21 Oct 2026): --carriers <scheme> (surface-following encoder carriers, levelset_ft_data / surface_carriers.py),
--inside-slope K (slope K inside the surface, levelset_codec.inside_field), --corner-slope K (slope up to K at sharp
features, mesh_field.SharpField), --pair-weight a,s,cos (facing rule n . n_x < cos, e.g. 0.5 for corners too).
Opt-in (22 Oct 2026): --dense-mode vfill|iso --dense-level L[,L2] --dense-p p (with --mesh-target): with probability p
an item's leaves are built from a point set of its mesh (mesh vertices + gap centroids + fill, or an iso resample; as
levelset_mesh_eval.py --dense-level / --dense-mode) instead of its stored samples.
Validation (--val-every, and at steps 0 / end): levelset_codec's signed dense decode (marching cubes + Newton refine)
at n_max 32 on whole val items with the in-memory model; accuracy / completeness in median spacings, source normals.

  python scripts/joint/train_levelset_ft.py --joint-root $JOINT_LOCAL --normals $NORMALS_LOCAL \
      --out $AE/Ariadne_lsft_k3 --datasets drivaernet:1
"""
from __future__ import annotations

import argparse
import json
import math
import os
import socket
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

import levelset_ft_data as SD                                                           # noqa: E402
from ariadne.joint.format import JointDataset                                         # noqa: E402
from ariadne.joint.model import JointTokenizer, n_params                              # noqa: E402
from ariadne.model.mixed_precision import autocast as mp_autocast                     # noqa: E402

GD, LC, GC = SD.GD, SD.LC, SD.GC
TG = GD.load_module("train_geometry_ft", HERE / "train_geometry_ft.py")
LS = LC.LS


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def geo_disp(out, b):
    """One decoder step, D = (X - Y) / h (G, 3): a Newton step of the decoded signed field ('As') or route A's
    projection -grad s of the decoded unsigned field ('Au', the --field unsigned control)."""
    y = out[b["g_gi"]].float()
    scale = b["g_ell7"] if b["g_kind"] == "As" else b["g_ell7"] ** 2
    f = (b["g_mu"][:, None] + b["g_sd"][:, None] * y) * scale
    g = (f[:, 1:4] - f[:, 4:7]) / (2.0 * b["g_fd"] * b["g_h"])[:, None]
    if b["g_kind"] == "Au":
        return -g / b["g_h"][:, None]
    return -(f[:, 0] / (g * g).sum(1).clamp_min(0.25))[:, None] * g / b["g_h"][:, None]


def mb_loss(model, b, aux_w, geo_w, tan_w, grad_w=0.0):
    nw = int(b["n_win"])
    lw = b["leaf_win"]
    tk = model.tokens(b, use_ctx=True, grad=True)
    m0, s0 = model.stat_heads(tk["z"])
    out, _ = model.decode_ctx(tk["z"], b, m0, s0)
    l_w = TG.scatter_mean((out - b["q_val"]).abs(), b["q_win"], nw)
    l_fit = l_w if "g_qw" not in b else (TG.scatter_mean(b["g_qw"] * (out - b["q_val"]).abs(), b["q_win"], nw)
                                         / TG.scatter_mean(b["g_qw"], b["q_win"], nw))      # opt-in --band-weight
    sel = b["leaf_scored"]
    aux_leaf = (m0 - tk["mean"]).abs() + (s0 - tk["logstd"]).abs()
    a_w = TG.scatter_mean(aux_leaf[sel], lw[sel], nw)
    field = (l_fit + aux_w * a_w).mean()
    d2, d1 = TG.geo_errors(geo_disp(out, b), b)
    geo = d2.mean() + tan_w * d1.mean()
    loss = field + geo_w * geo
    lgrad = None
    if grad_w and "g_gg_i" in b:                      # opt-in gradient supervision (as_window grad)
        yg = out[b["g_gg_i"]].float()
        fg = (b["g_gg_mu"][:, None] + b["g_gg_sd"][:, None] * yg) * b["g_gg_ell"]
        gdec = (fg[:, :3] - fg[:, 3:]) / (2.0 * b["g_gg_d"])[:, None]
        lgrad = (gdec - b["g_gg_ex"]).abs().sum(1).mean()
        loss = loss + grad_w * lgrad
    commit = model.tok.morph_q.pop_commit() if hasattr(model.tok.morph_q, "pop_commit") else None
    if commit is not None:
        loss = loss + commit
    return loss, dict(field=float(l_w.mean()), aux=float(a_w.mean()), geo_d2=float(d2.mean()), geo_d1=float(d1.mean()),
                      grad=float(lgrad) if lgrad is not None else 0.0,
                      geo_d2_p95=float(torch.quantile(d2.detach().float(), 0.95)) if d2.numel() else 0.0,
                      n_q=int(b["n_q"]), n_leaves=int(b["leaf_mask"].shape[0]), n_sites=int(d2.numel()),
                      morph=tk["morph_idx"][sel].detach(), meta=b["meta"][0])


class ValItem:
    def __init__(self, root, normals, name, i, base_div, n_max=32, nearest_side=False, field_k=8):
        ds = JointDataset(name, root=root)
        self.name = name
        self.it = LC.Item(ds, "val", i, base_div, normals, nearest_side=nearest_side, field_k=field_k)
        self.lc = ds.cache("val", i, n_max, 0)
        _, _, own, two = LS.leaf_info(self.lc, self.it.N, len(self.it.P), 70.0)
        self.two_pt = two[own]


@torch.no_grad()
def carriers_row(v, coder, scheme, inside=0.0):
    """opt-in --carriers validation: evaluate_item's decode and score with the encoder on surface-following carriers
    (built from the item's stored points, normalised by the lattice's statistics, as in training)."""
    SC = SD.load_module("surface_carriers", HERE / "surface_carriers.py")
    t0 = time.time()
    car, count = SC.build_carriers(v.lc, scheme, v.it.sbar, v.it.P, v.it.N, pad=True)
    fld = SC.carrier_field(v.it, v.lc, car, count, coder, SC.lattice_stats(v.it, v.lc, inside), inside)
    X, info = LC.decode_signed(fld, fld.center, fld.half, v.it.sbar)
    Xt = LS.thin(X, v.it.lo, v.it.sbar)
    sc = LS.score(Xt, v.it.P, v.it.N, v.it.tree, v.it.sbar, v.two_pt)
    return dict(relL1=fld.rel_l1(), seconds=time.time() - t0, **info, **sc)


def validate(model, coder, items, k, kind="signed", logh=None, squash=0.0, carriers=None, inside=0.0):
    was = model.training
    model.eval()
    out = {}
    for v in items:
        if carriers:
            row = carriers_row(v, coder, carriers, inside)
        else:
            row, _ = LC.evaluate_item(v.it, v.lc, kind, k, coder, v.two_pt, logh=logh, squash=squash, inside=inside)
        out[f"{v.name}_{v.it.i}"] = dict(acc=row["accuracy"]["mean"], acc_p99=row["accuracy"]["p99"],
                                         comp=row["completeness"], missed=row["missed_frac"], spur=row["spurious_frac"],
                                         relL1=row["relL1"], refined=row.get("refined", float("nan")), n=row["samples"],
                                         s=row["seconds"])
    model.train(was)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", default=GC.CKPT)
    ap.add_argument("--joint-root", default=os.environ.get("JOINT_LOCAL"))
    ap.add_argument("--normals", default=os.environ.get("NORMALS_LOCAL"), help="heightfield_normals_cache.py output")
    ap.add_argument("--out", required=True)
    ap.add_argument("--datasets", default="drivaernet:1")
    ap.add_argument("--k", type=int, default=3, help="carriers per leaf axis")
    ap.add_argument("--nearest-side", action="store_true",
                    help="side-aware field (levelset_geometry.Field nearest_side: only the nearest point's side counts)")
    ap.add_argument("--field-k", type=int, default=8, help="neighbours blended in the field (levelset_geometry.Field k)")
    ap.add_argument("--logh", default="extent",
                    help="leaf_logh rule (levelset_codec.leaf_logh: extent | x<s> | med<v>[clip] | const<v>), train + val")
    ap.add_argument("--logh-aug", type=float, default=0.0,
                    help="per-window random leaf_logh shift U(-A, A) (extent times exp(U)); 0 = off")
    ap.add_argument("--thin-p", type=float, default=0.0,
                    help="density augmentation: probability per item visit of a non-uniform thinning "
                         "(levelset_ft_data.thin_mask; leaf trees and field rebuilt on the kept points); 0 = off")
    ap.add_argument("--thin-max-log2", type=float, default=9.0, help="thinning: max log2 reduction factor per ball")
    ap.add_argument("--sym-p", type=float, default=0.0,
                    help="orientation augmentation: probability per item visit of a random axis permutation + mirror")
    ap.add_argument("--rot-p", type=float, default=0.0,
                    help="orientation augmentation for --rot-datasets: probability per item visit of a uniformly random "
                         "3-D rotation (leaf trees rebuilt; replaces --sym-p for that visit); 0 = off")
    ap.add_argument("--rot-datasets", default="", help="datasets --rot-p applies to (comma list), e.g. abc,thingi10k,gso")
    ap.add_argument("--field-squash", type=float, default=0.0,
                    help="thin parts: code C sbar tanh(f / (C sbar)) (levelset_codec.squash_field, C in spacings; the "
                         "same zero level); evaluate with levelset_codec.py --field-squash C; 0 = off")
    ap.add_argument("--band-weight", type=float, default=0.0,
                    help="field-loss weight 1 + B on queries with |f| < 1 spacing (levelset_ft_data.as_window band); 0 = off")
    ap.add_argument("--compose", choices=["kink", "gate"], default=None,
                    help="opt-in composed decoder output (ContextDecoder.enable_compose, warm-started: the model is "
                         "unchanged at step 0); kink = A + max(0, P) + min(0, Q), gate = A + [Q > 0] P (smoothed by tau)")
    ap.add_argument("--compose-tau", type=float, default=0.01, help="--compose smoothing scale (z-scored units)")
    ap.add_argument("--compose-tau-end", type=float, default=None,
                    help="--compose: anneal tau geometrically from --compose-tau to this over --steps (saved config: "
                         "the end value); default: constant tau")
    ap.add_argument("--field", choices=["signed", "unsigned"], default="signed",
                    help="unsigned = the matched route-A control (s / ell^2, route A's projection loss and decoder)")
    ap.add_argument("--mesh-target", choices=["signed", "unsigned"], default=None,
                    help="opt-in (20 Oct 2026): train on the distance to each item's SOURCE MESH (mesh_field.MeshField; "
                         "shape corpus, scripts/joint/shapes_mesh_cache.py) instead of the field built from its samples; "
                         "sets --field (unsigned = the route-Au field d^2 / 2)")
    ap.add_argument("--mesh-root", default=os.environ.get("MESH_LOCAL"), help="<root>/<dataset>/<member>.npz")
    ap.add_argument("--carriers", default=None, choices=["surf80", "surf36", "latsurf"],
                    help="opt-in: the encoder sees surface-following carriers (surface_carriers.SCHEMES) instead of the "
                         "k^3 lattice; the lattice stays as extra decoder queries")
    ap.add_argument("--inside-slope", type=float, default=0.0,
                    help="opt-in: code the signed field with slope K inside (levelset_codec.inside_field); 0 = off")
    ap.add_argument("--grad-weight", type=float, default=0.0,
                    help="opt-in: weight of the gradient loss (decoded vs exact central differences at near-surface "
                         "sites, as_window grad); 0 = off")
    ap.add_argument("--grad-sites", type=int, default=2000, help="--grad-weight: gradient sites per window")
    ap.add_argument("--grad-step", type=float, default=0.1, help="--grad-weight: stencil step in median spacings")
    ap.add_argument("--corner-slope", type=float, default=0.0,
                    help="opt-in: field slope up to K at sharp edges / corners (mesh_field.SharpField); 0 = off")
    ap.add_argument("--pair-weight", default="",
                    help="opt-in 'alpha,sigma': field-loss weight 1 + alpha exp(-d2 / (sigma sbar)), d2 = distance to the "
                         "nearest opposite-facing surface (needs --mesh-target)")
    ap.add_argument("--dense-mode", choices=["vfill", "iso"], default=None,
                    help="opt-in (needs --mesh-target): build leaves from a point set of the item's mesh "
                         "(mesh_field.densify) with probability --dense-p")
    ap.add_argument("--dense-level", default="128", help="--dense-mode: corpus level(s) L (spacing 0.85 / L), comma list")
    ap.add_argument("--dense-p", type=float, default=1.0, help="--dense-mode: share of visits with mesh-built leaves")
    ap.add_argument("--side-patches", action="store_true",
                    help="opt-in (20 Oct 2026): two-sided cubes split into their two skins, the two sides of the surface "
                         "coded as separate passes with one-sided fields (levelset_ft_data.SItem.side_route)")
    ap.add_argument("--nmax", default="16,32,64")
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--lr-tok", type=float, default=1e-4)
    ap.add_argument("--lr-dec", type=float, default=1.25e-4)
    ap.add_argument("--lr-ctx", type=float, default=2.5e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--aux-weight", type=float, default=0.1)
    ap.add_argument("--geo-weight", type=float, default=1.0)
    ap.add_argument("--tan-weight", type=float, default=0.25)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--max-leaves", type=int, default=3000)
    ap.add_argument("--per-visit", type=int, default=12, help="windows per loaded item (large items)")
    ap.add_argument("--val-items", default="drivaernet:0,drivaernet:7")
    ap.add_argument("--val-every", type=int, default=3000)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--ckpt-every", type=int, default=2000)
    ap.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--smoke", type=int, default=0, help="run this many steps, then one validation (timing)")
    args = ap.parse_args()
    if not args.joint_root or not args.normals:
        raise SystemExit("--joint-root ($JOINT_LOCAL) and --normals ($NORMALS_LOCAL) are required")
    if args.mesh_target:
        if not args.mesh_root:
            raise SystemExit("--mesh-target needs --mesh-root ($MESH_LOCAL)")
        args.field = args.mesh_target
    if args.pair_weight and not args.mesh_target:
        raise SystemExit("--pair-weight needs --mesh-target")
    if args.dense_mode and not args.mesh_target:
        raise SystemExit("--dense-mode needs --mesh-target")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    ck0 = torch.load(args.init, map_location="cpu", weights_only=False)
    if ck0.get("phase", "B") != "B":
        raise SystemExit("--init must be a phase-B checkpoint")
    model = JointTokenizer.from_config(ck0["config"]["model"]).to(dev)
    model.load_state_dict(ck0["model"])
    model.phase = "B"
    model.freeze_local_decoder()
    if args.compose:
        if ck0["config"]["model"]["dec_kw"].get("compose"):
            raise SystemExit("--init already has a composed decoder")
        model.dec.enable_compose(args.compose, args.compose_tau)
        model.dec_kw.update(compose=args.compose, compose_tau=args.compose_tau_end or args.compose_tau)   # saved config
    groups = model.param_groups()
    peak = dict(tok=args.lr_tok, dec=args.lr_dec, enc_ctx=args.lr_ctx)
    opt = torch.optim.AdamW([{"params": groups[g], "lr": 0.0, "name": g} for g in peak],
                            weight_decay=args.weight_decay, betas=(0.9, 0.999))
    trainable = [p for g in peak for p in groups[g] if p.requires_grad]
    datasets = [(t.split(":")[0], float(t.split(":")[1]) if ":" in t else 1.0) for t in args.datasets.split(",") if t]
    cfg = dict(model=model.config(), init_from=args.init, init_step=int(ck0["step"]), args=vars(args),
               datasets=datasets, n_params=n_params(model), host=socket.gethostname(),
               job_id=os.environ.get("SLURM_JOB_ID"), code_snapshot=str(REPO),
               note="signed level-set (route As) fine-tune of Ariadne (scripts/joint/train_levelset_ft.py)")
    (out / "config.json").write_text(json.dumps(cfg, indent=1, default=str))
    say(f"[lsft] init {args.init} (step {ck0['step']}), {n_params(model):,} params, "
        f"{cfg['model']['bits_per_token']:.2f} bits/token; trainable {sum(p.numel() for p in trainable):,}; datasets "
        f"{datasets}; field {args.field}{' (nearest side)' if args.nearest_side else ''}; field k {args.field_k}; "
        f"k {args.k}; geo weight "
        f"{args.geo_weight}; logh {args.logh}, aug {args.logh_aug}; thin p {args.thin_p}; sym p {args.sym_p}; "
        f"rot p {args.rot_p} on {args.rot_datasets or '-'}"
        + (f"; field squash {args.field_squash:g}" if args.field_squash else "")
        + (f"; band weight {args.band_weight:g}" if args.band_weight else "")
        + (f"; composed decoder {args.compose} (tau {args.compose_tau:g})" if args.compose else "")
        + ("; side-aware patches" if args.side_patches else "")
        + (f"; MESH target ({args.mesh_target}) from {args.mesh_root}" if args.mesh_target else "")
        + (f"; two-surface weight {args.pair_weight}" if args.pair_weight else "")
        + (f"; SURFACE CARRIERS {args.carriers}" if args.carriers else "")
        + (f"; inside slope {args.inside_slope:g}" if args.inside_slope else "")
        + (f"; corner slope {args.corner_slope:g}" if args.corner_slope else "")
        + (f"; DENSE leaves {args.dense_mode} L{args.dense_level} p {args.dense_p:g}" if args.dense_mode else "")
        + (f"; gradient loss x{args.grad_weight:g} ({args.grad_sites} sites, step {args.grad_step:g} s)"
           if args.grad_weight else ""))
    kw = dict(max_leaves=args.max_leaves)
    if args.logh != "extent":
        kw["logh"] = args.logh
    if args.logh_aug:
        kw["logh_aug"] = args.logh_aug
    if args.band_weight:
        kw["band"] = args.band_weight
    if args.pair_weight:
        kw["pair"] = tuple(float(x) for x in args.pair_weight.split(","))
    if args.grad_weight:
        kw["grad"] = (args.grad_sites, args.grad_step)
    st = SD.AsStream(datasets, args.joint_root, args.normals, "train", seed=args.seed,
                     nmax=[int(x) for x in args.nmax.split(",")], k=args.k, per_visit=args.per_visit, kw=kw, kind=args.field, nearest_side=args.nearest_side,
                     field_k=args.field_k,
                     thin=dict(p=args.thin_p, max_log2=args.thin_max_log2) if args.thin_p else None,
                     sym_p=args.sym_p, rot_p=args.rot_p,
                     rot_datasets=[x for x in args.rot_datasets.split(",") if x], squash=args.field_squash,
                     side_patch=args.side_patches, mesh_root=args.mesh_root if args.mesh_target else None,
                     mesh_signed=args.mesh_target != "unsigned", carriers=args.carriers, inside=args.inside_slope,
                     corner=args.corner_slope,
                     dense=(args.dense_mode, [int(x) for x in args.dense_level.split(",")], args.dense_p)
                     if args.dense_mode else None)
    loader = GD.GeoLoader(st, args.workers, dev)
    normals = LC.NormalsCache(args.normals)
    reg = GD.load_registry()
    val_items = []
    for t in [x for x in args.val_items.split(",") if x]:
        n, i = t.split(":")
        val_items.append(ValItem(args.joint_root, normals, n, int(i), GD.base_div_of(n, reg),
                                 nearest_side=args.nearest_side, field_k=args.field_k))
    if args.corner_slope:                              # validation items see the same corner-aware field
        MFm = SD.load_module("mesh_field", HERE / "mesh_field.py")
        for v in val_items:
            v.it.field = MFm.SharpField(v.it.field, args.corner_slope)
    coder = TG.MemCoder(model, dev, chunk_q=4_000_000)
    jl = open(out / "metrics.jsonl", "a")

    def run_val(step):
        t0 = time.time()
        r = validate(model, coder, val_items, args.k, args.field, args.logh, args.field_squash, args.carriers,
                     args.inside_slope)
        tag = "As" if args.field == "signed" else "Au"
        for k, v in r.items():
            say(f"[val {step:6d}] {k:16s} {tag}32 acc {v['acc']:.3f} p99 {v['acc_p99']:.2f} comp {v['comp']:.3f} missed "
                f"{100 * v['missed']:.2f}% spur {100 * v['spur']:.2f}% relL1 {v['relL1']:.1f}% refined "
                f"{100 * v['refined']:.0f}% ({v['s']:.0f} s)")
        gm = float(np.exp(np.mean([np.log(v["acc"]) for v in r.values()])))
        say(f"[val {step:6d}] geo-mean accuracy {tag}32 {gm:.3f} ({time.time() - t0:.0f} s)")
        jl.write(json.dumps(dict(kind="val", step=step, items=r, geo_mean=gm)) + "\n"); jl.flush()
        return gm

    def save(path, step, with_opt):
        d = dict(model=model.state_dict(), step=step, phase="B", config=cfg, saved=time.strftime("%Y-%m-%dT%H:%M:%S"))
        if with_opt:
            d["opt"] = opt.state_dict()
        tmp = path.with_name(f".{path.name}.tmp")
        torch.save(d, tmp)
        os.replace(tmp, path)

    if val_items and not args.smoke:
        run_val(0)
    stop = args.smoke or args.steps
    model.train()
    t_log, s_log, wait0, accs, morph = time.time(), 0, 0.0, [], []
    for step in range(stop):
        f = TG.lr_factor(step, args.warmup, args.steps)
        for g in opt.param_groups:
            g["lr"] = peak[g["name"]] * f
        if args.compose and args.compose_tau_end:            # opt-in tau annealing of the composed decoder output
            model.dec.compose_tau = args.compose_tau * (args.compose_tau_end / args.compose_tau) ** min(1.0, step / args.steps)
        b = loader.sample()
        with mp_autocast(args.precision, dev):
            loss, d = mb_loss(model, b, args.aux_weight, args.geo_weight, args.tan_weight, args.grad_weight)
        if not math.isfinite(float(loss)):
            raise SystemExit(f"non-finite loss at step {step}: {float(loss)} ({d['meta']})")
        loss.backward()
        morph.append(d.pop("morph").cpu())
        accs.append(d)
        del b, loss
        gn = torch.nn.utils.clip_grad_norm_(trainable, args.clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        s = step + 1
        if s % args.log_every == 0 or s == 1 or s == stop:
            el = time.time() - t_log
            rec = dict(kind="train", step=s, it_s=(s - s_log) / max(el, 1e-9), grad_norm=float(gn), lr_factor=f,
                       wait=(loader.wait - wait0) / max(el, 1e-9))
            mo = torch.cat(morph)
            cnt = torch.bincount(mo.long(), minlength=int(model.tok.morph_q.codebook_size)).double()
            p = cnt[cnt > 0] / cnt.sum()
            rec["morph_bits"] = float(-(p * p.log2()).sum())
            q = model.tok.morph_q
            rec["vq_active"] = q.active_codes() if hasattr(q, "active_codes") else None
            for k in ("field", "aux", "geo_d2", "geo_d1", "geo_d2_p95", "n_q", "n_leaves", "n_sites", "grad"):
                rec[k] = float(np.mean([x.get(k, 0.0) for x in accs]))
            say(f"[step {s:6d}] field {rec['field']:.4f} geo {rec['geo_d2']:.4f}/{rec['geo_d1']:.4f} (p95 "
                f"{rec['geo_d2_p95']:.3f}) q {rec['n_q']:.0f} L {rec['n_leaves']:.0f} | gn {float(gn):.3f} lr x{f:.3f} | "
                f"{rec['it_s']:.2f} it/s wait {100 * rec['wait']:.0f}% | morph {rec['morph_bits']:.2f} b, active "
                f"{rec['vq_active']}" + (f" | grad {rec['grad']:.3f}" if args.grad_weight else ""))
            jl.write(json.dumps(rec) + "\n"); jl.flush()
            t_log, s_log, wait0, accs, morph = time.time(), s, loader.wait, [], []
        if s % args.ckpt_every == 0 and s != stop:
            save(out / "ckpt_last.pt", s, True)
        if val_items and not args.smoke and (s % args.val_every == 0 or s == stop):
            run_val(s)
            save(out / f"ckpt_step{s}.pt", s, False)
    if val_items and args.smoke:
        run_val(stop)
    save(out / "ckpt_final.pt", stop, False)
    say(f"[lsft] done: {stop} steps -> {out / 'ckpt_final.pt'}")
    jl.close()
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
