#!/usr/bin/env python
"""Train a patch graph autoencoder with NO dataset: every batch is freshly sampled random
point patches carrying random analytic fields (ariadne/dataloader/synthetic_fields.py).

The loss is taken in the decoder's normalised space (see PatchGNNAE.to_norm): under
"meanstd" every patch reaches the network at unit scale, so a raw-space loss would just
reweight patches by their random std^2 and add noise to the gradient. It is applied at
the input points (autoencoding) and at extra query points the analytic field supplies
(neural-field interpolation), weighted by --query-weight.

Validation uses a FIXED synthetic set and reports raw-space relative L1 separately for
each point configuration (2^3, 3^3, 4^3 grids, random clouds), because those are
different regimes: a 2^3 patch holds 8 values, so with latent_dim >= 8 it is
information-trivially reconstructible, whereas a 4^3 patch forces a choice.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from ariadne.dataloader.synthetic_fields import SyntheticPatchSampler
from ariadne.dataloader.real_patches import RealPatchSampler
from ariadne.model.patch_gnn_ae import PatchGNNAE, PatchGNNTokenizer


def rel_l1(pred, true, mask):
    m = mask.float()
    return ((pred - true).abs() * m).sum() / ((true.abs() * m).sum() + 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--latent-dim", type=int, default=9)
    ap.add_argument("--norm-mode", default="meanstd", choices=["none", "mean", "meanstd"])
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--dec-width", type=int, default=128)
    ap.add_argument("--dec-layers", type=int, default=4)
    ap.add_argument("--knn", type=int, default=None)
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--query-weight", type=float, default=0.5)
    ap.add_argument("--n-max", type=int, default=64)
    ap.add_argument("--log-every", type=int, default=250)
    ap.add_argument("--val-every", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=0)
    # Real-data mode: patches carved from a gridded dataset instead of synthetic fields.
    ap.add_argument("--data-config", default=None, help="data yaml; if set, train on REAL patches")
    ap.add_argument("--patch", type=int, default=None, help="patch edge p for real-data mode")
    ap.add_argument("--num-workers", type=int, default=6)
    # Point-cloud mode: patches are adaptive quadtree/octree leaves of an unstructured
    # dataset (ariadne/dataloader/pointcloud_patches.py), with its recommended n_max /
    # base_div unless overridden.
    ap.add_argument("--pc-dataset", default=None, choices=[None, "cone", "nasa_crm"])
    ap.add_argument("--pc-nmax", type=int, default=None)
    ap.add_argument("--pc-basediv", type=float, default=None)
    ap.add_argument("--init-from", default=None, help="checkpoint to initialise weights from")
    # Quantized tokenizer (Phaedra morph FSQ + 1-D amplitude). Defaults = the conv 2x / 2D
    # Phaedra config: morph [5,4,4,3,3,3,2,2], amp 1024 levels -> 23.08 bits per site.
    ap.add_argument("--quantized", action="store_true")
    ap.add_argument("--tok-mode", default="learned", choices=["learned", "stats"])
    ap.add_argument("--fsq-L", default="5,4,4,3,3,3,2,2")
    ap.add_argument("--fsq-scale", type=float, default=10.0)
    ap.add_argument("--amp-L", type=int, default=1024)
    ap.add_argument("--amp-scale", type=float, default=0.1)
    ap.add_argument("--std-L", type=int, default=32)
    ap.add_argument("--aux-weight", type=float, default=0.1)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    dev = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    real = args.data_config is not None or args.pc_dataset is not None
    if args.pc_dataset is not None:
        from ariadne.dataloader.pointcloud_patches import PointCloudPatchSampler, RECOMMENDED, make_source
        rec = RECOMMENDED[args.pc_dataset]
        pc_nmax = args.pc_nmax or rec["n_max"]; pc_bd = args.pc_basediv or rec["base_div"]
        pc_src = make_source(args.pc_dataset)
        args.query_weight = 0.0
        sampler = PointCloudPatchSampler(pc_src, n_max=pc_nmax, base_div=pc_bd, batch=args.batch,
                                         split="train", num_workers=args.num_workers, seed=args.seed, device=dev)
        print(f"[patch-ae] point cloud {args.pc_dataset}: n_max {pc_nmax}, base_div {pc_bd}", flush=True)
    elif real:
        if args.patch is None:
            raise SystemExit("--patch is required with --data-config")
        if args.query_weight != 0:
            print("[patch-ae] real data has no off-grid query targets; forcing --query-weight 0", flush=True)
            args.query_weight = 0.0
        sampler = RealPatchSampler(args.data_config, args.patch, args.batch, split="train",
                                   num_workers=args.num_workers, seed=args.seed, device=dev)
    else:
        sampler = SyntheticPatchSampler(n_max=args.n_max, device=dev)
    if args.quantized:
        tok_kw = dict(mode=args.tok_mode, fsq_L=[int(x) for x in args.fsq_L.split(",")],
                      fsq_scale=args.fsq_scale, amp_L=args.amp_L, amp_scale=args.amp_scale,
                      std_L=args.std_L, aux_weight=args.aux_weight, d=args.d, n_layers=args.layers,
                      dec_width=args.dec_width, dec_layers=args.dec_layers, knn=args.knn)
        model = PatchGNNTokenizer(**tok_kw).to(dev)
    else:
        tok_kw = None
        model = PatchGNNAE(latent_dim=args.latent_dim, norm_mode=args.norm_mode, d=args.d,
                           n_layers=args.layers, dec_width=args.dec_width,
                           dec_layers=args.dec_layers, knn=args.knn).to(dev)
    if args.init_from:
        ck0 = torch.load(args.init_from, map_location=dev)
        model.load_state_dict(ck0["model"])
        print(f"[patch-ae] initialised from {args.init_from} (step {ck0.get('step')})", flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    cfg = {**vars(args), "n_params": n_params,
           "model_class": "PatchGNNTokenizer" if args.quantized else "PatchGNNAE",
           "tok_kw": tok_kw,
           "bits_per_site": getattr(model, "bits_per_site", None)}
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    desc = (f"TOKENIZER {args.tok_mode} {model.bits_per_site:.2f} bits/site" if args.quantized
            else f"latent {args.latent_dim} ({args.norm_mode})")
    print(f"[patch-ae] {n_params:,} params | {desc} | device {dev}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    def lr_at(s):
        if s < args.warmup:
            return (s + 1) / args.warmup
        return 0.5 * (1 + math.cos(math.pi * (s - args.warmup) / max(1, args.steps - args.warmup)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)

    # fixed validation set, independent of the training stream
    g_state = torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if dev.type == "cuda" else None
    torch.manual_seed(12345)
    if args.pc_dataset is not None:
        # the encoder is dense O(n_max^2) per patch: size val batches by pairs, keep 4096 val patches
        vB = max(16, min(1024, 32768 // pc_nmax))
        vs = PointCloudPatchSampler(pc_src, stats=sampler.stats, n_max=pc_nmax, base_div=pc_bd, batch=vB,
                                    split="val", num_workers=0, seed=12345, device=dev)
        val_set = [vs.sample(vB) for _ in range(4096 // vB)]
    elif real:
        vs = RealPatchSampler(args.data_config, args.patch, 1024, split="val", num_workers=0, seed=12345, device=dev)
        val_set = [vs.sample(1024) for _ in range(4)]
    else:
        val_set = [sampler.sample(1024) for _ in range(4)]
    torch.random.set_rng_state(g_state)
    if cuda_state is not None:
        torch.cuda.set_rng_state_all(cuda_state)

    @torch.no_grad()
    def validate():
        model.eval()
        res = {}
        for kind_val, name in [(2, "grid2"), (3, "grid3"), (4, "grid4"), (-1, "random")]:
            num = den = qnum = qden = 0.0
            for b in val_set:
                sel = b["kind"] == kind_val
                if sel.sum() == 0:
                    continue
                pos, val, mask, qpos, qval = (b[k][sel] for k in ("pos", "val", "mask", "qpos", "qval"))
                if args.quantized:
                    rec = model(pos, val, mask)[0]
                    qrec = model(pos, val, mask, qpos)[0]
                else:
                    _, rec, qrec = model(pos, val, mask, qpos)
                m = mask.float()
                num += ((rec - val).abs() * m).sum().item(); den += (val.abs() * m).sum().item()
                qnum += (qrec - qval).abs().sum().item(); qden += qval.abs().sum().item()
            res[name] = (100 * num / max(den, 1e-12), 100 * qnum / max(qden, 1e-12))
        model.train()
        return res

    t0 = time.time()
    for step in range(args.steps):
        b = sampler.sample(args.batch)
        if args.quantized:
            loss, rec_q, logs = model.loss(b["pos"], b["val"], b["mask"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            if step % args.log_every == 0 or step == args.steps - 1:
                r = 100 * rel_l1(rec_q.detach(), b["val"], b["mask"]).item()
                el = time.time() - t0
                print(f"[step {step:6d}] l1 {logs['l_rec'].item():.3e} aux {logs['aux'].item():.3e} "
                      f"batch relL1 {r:6.3f}%  lr {sched.get_last_lr()[0]:.2e}  {step/max(el,1e-9):.1f} it/s", flush=True)
            if (step % args.val_every == 0 and step > 0) or step == args.steps - 1:
                v = validate()
                print("[val] " + "  ".join(f"{k}: in {a:6.3f}%" for k, (a, q) in v.items()), flush=True)
                torch.save({"model": model.state_dict(), "config": cfg, "step": step, "val": v}, out / "ckpt.pt")
            continue
        latent = model.encode(b["pos"], b["val"], b["mask"])
        pred_in = model.decode_norm(latent, b["pos"])
        tgt_in = model.to_norm(latent.detach(), b["val"])
        m = b["mask"].float()
        loss_in = (((pred_in - tgt_in) ** 2) * m).sum() / m.sum()
        # Query error in RAW space, scaled by the patch's true fluctuation std. The model's
        # own normalisation divides by the INPUT-point std, which is ~0 whenever sparse
        # inputs miss variation the queries see -- an unobservable case that then dominates
        # the mean. The domain scale is well-defined regardless of sampling.
        if args.query_weight > 0:
            pred_q_raw = model.decode(latent, b["qpos"])
            loss_q = (((pred_q_raw - b["qval"]) / b["scale"]) ** 2).mean()
            loss = loss_in + args.query_weight * loss_q
        else:
            # skipped rather than multiplied by 0: a single inf in the term would
            # turn 0 * inf into NaN and poison the whole update
            loss_q = torch.zeros((), device=dev)
            loss = loss_in
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()

        if step % args.log_every == 0 or step == args.steps - 1:
            with torch.no_grad():
                rec = model.from_norm(latent, pred_in)
                r = 100 * rel_l1(rec, b["val"], b["mask"]).item()
            el = time.time() - t0
            print(f"[step {step:6d}] loss_in {loss_in.item():.3e} loss_q {loss_q.item():.3e} "
                  f"batch relL1 {r:6.3f}%  lr {sched.get_last_lr()[0]:.2e}  {step/max(el,1e-9):.1f} it/s", flush=True)
        if (step % args.val_every == 0 and step > 0) or step == args.steps - 1:
            v = validate()
            print("[val] " + "  ".join(f"{k}: in {a:6.3f}% / query {q:6.3f}%" for k, (a, q) in v.items()), flush=True)
            torch.save({"model": model.state_dict(), "config": cfg, "step": step, "val": v}, out / "ckpt.pt")
    print(f"[patch-ae] done in {(time.time()-t0)/60:.1f} min -> {out/'ckpt.pt'}", flush=True)


if __name__ == "__main__":
    main()
