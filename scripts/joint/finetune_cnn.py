#!/usr/bin/env python
"""Fine-tune a convolutional Phaedra tokenizer on Ariadne's grid training data (13 Oct 2026).

Purpose: the CNN baselines of the report at matched tokens, bits AND training data. Ariadne was trained on 4 2D and 4 3D
grid datasets (25% each within its data type); the CNNs had seen at most one or two of them. Each CNN here is
fine-tuned on exactly Ariadne's grid training items (the joint train shards), with Ariadne's value transform, at its
own native rate (morph FSQ [5,4,4,3,3,3,2,2] = 8,640 codes + amplitude 1,024 levels = 23.08 bits per token):

  p2d     native 2D Phaedra AE_FSQ_4x4 (97.8M, 4x4 pixels per token)    on riemann2d, ieu2d_gauss, awa2d_layer, ot2_mhd2d
  conv2x  conv Phaedra 2x, CurvedRiemann base (5.5M, 2^3 voxels)         on shear3d, tg3d, curvedriemann3d, ewa3d_seismic
  conv4x  conv Phaedra 4x, CurvedRiemann base (5.7M, 4^3 voxels)         same 3D datasets (used for voxelised point clouds)

Data: JointDataset train splits (the items Ariadne trained on; no grid dataset has a train_exclude), dynamic fields
only (static fields are not scored), every valid field of a drawn item up to --fields-per-item. One step = one batch
from ONE dataset drawn uniformly (Ariadne's grid mixture: 0.25 each). Values: Ariadne's FieldCodec of that dataset
(the checkpoint's records: per-field affine + asinh where Ariadne uses it), so both tokenizers see the same y.
Loss: each model's own training loss in y space (2D: L1 + MSE; 3D: L1 + the morphology commitment term).
Optimizer: AdamW (wd 0.01), linear warm-up then cosine to lr/100, grad clip 1.0, bf16 autocast, EMA 0.999 of the
weights (evaluation uses the EMA weights, as for the original CNNs). Start: the original EMA weights.
Validation every --val-every steps on --val-items evenly spaced items of each dataset's val split: rel-L1 (%) in
physical units, pooled over points and items per field, mean over fields; the checkpoint with the lowest geometric
mean over the datasets is kept as best.pt (EMA weights), plus last.pt.

  JOINT_LOCAL=$(bash scripts/joint/stage_to_local.sh --datasets riemann2d,ieu2d_gauss,awa2d_layer,ot2_mhd2d \
                --splits train,val --no-pou) || exit 1
  python scripts/joint/finetune_cnn.py --model p2d --joint-root $JOINT_LOCAL --out $AE/CNN_ft_p2d [--steps 30000]

Public-data redo (26 Oct 2026, opt-in flags; the defaults above are unchanged): --datasets picks the training sets
(the public registry's grid training sets), --ariadne-config the FieldCodec records (the final Ariadne run's
config.json), and --init scratch starts from the architecture's own random initialisation instead of the base weights
(the conv bases were trained on the private Curved Riemann 3D; the 2D base on Poseidon's public pre-training data).
  python scripts/joint/finetune_cnn.py --model conv2x --init scratch --steps 100000 \
      --datasets shear3d,gencfd_tg3d,gencfd_cloudshock3d,well_tgc64 \
      --ariadne-config $AE/Ariadne_public_fields_geo/config.json --joint-root $JOINT_LOCAL --out $AE/CNN_pub_conv2x
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

ARIADNE_CKPT = "/path/to/work/ariadne/AE/Ariadne_v2q_F_vq8192/ckpt_final.pt"
D2 = ["riemann2d", "ieu2d_gauss", "awa2d_layer", "ot2_mhd2d"]
D3 = ["shear3d", "tg3d", "curvedriemann3d", "ewa3d_seismic"]
MODELS = {"p2d": dict(dim=2, datasets=D2), "conv2x": dict(dim=3, key="conv2x_ceu", datasets=D3),
          "conv4x": dict(dim=3, key="conv4x_ceu", datasets=D3)}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def codecs_for(names, joint_root, config=None):
    """Ariadne's FieldCodec per dataset (the checkpoint's records; the legacy rule for datasets without one)."""
    from ariadne.joint.format import JointDataset
    from ariadne.joint.transforms import FieldCodec
    cfg = json.loads(Path(config or Path(ARIADNE_CKPT).parent / "config.json").read_text())
    out = {}
    for n in names:
        rec = cfg.get("transforms", {}).get(n)
        out[n] = FieldCodec.from_record(rec) if rec else FieldCodec.from_dataset(JointDataset(n, root=joint_root))
    return out


# ──────────────────────────────────────────────────────────────────────────────
# models
# ──────────────────────────────────────────────────────────────────────────────
def build_scratch(name, dev):
    """The architecture of `name` with its own random initialisation; no base weights are read."""
    from omegaconf import OmegaConf
    if name == "p2d":
        P = load_module("phaedra2d_baseline", REPO / "scripts" / "phaedra2d_baseline.py")
        if str(P.PHAEDRA_ROOT) not in sys.path:
            sys.path.insert(0, str(P.PHAEDRA_ROOT))
        from Phaedra.systems import PhaedraAEFSQSystem
        return PhaedraAEFSQSystem(OmegaConf.load(P.PHAEDRA_CONFIG)).model.to(dev)
    from ariadne.systems import SYSTEM_REGISTRY
    GR = load_module("grid_route_matched", REPO / "scripts" / "joint" / "grid_route_matched.py")
    cfg = OmegaConf.load(REPO / GR.CONV[MODELS[name]["key"]]["config"])
    return SYSTEM_REGISTRY[cfg.get("system_class", "FSQAE3DSystem")](cfg).model.to(dev)


def loss_2d(m, x):
    """The native 2D Phaedra's training loss: L1 + MSE."""
    recon = m(x)[0]
    return torch.nn.functional.l1_loss(recon, x) + torch.nn.functional.mse_loss(recon, x)


def loss_3d(m, x):
    """The conv Phaedra's training loss: L1 + the morphology commitment term."""
    recon, emb_loss, *_ = m(x)
    return torch.nn.functional.l1_loss(recon, x) + emb_loss


def load_cnn(name, dev, init="base"):
    """-> (nn.Module with the ORIGINAL EMA weights, or a random init for init='scratch', loss fn(model, x) -> scalar)."""
    loss_fn = loss_2d if name == "p2d" else loss_3d
    if init == "scratch":
        return build_scratch(name, dev), loss_fn
    if name == "p2d":
        P = load_module("phaedra2d_baseline", REPO / "scripts" / "phaedra2d_baseline.py")
        h = P.load_phaedra2d(dev)                       # EMA weights already copied into the parameters
        return h.model, loss_fn
    GR = load_module("grid_route_matched", REPO / "scripts" / "joint" / "grid_route_matched.py")
    M = GR.Models(dev)
    task, model = M.conv(MODELS[name]["key"])
    task.ema.copy_to(model.parameters())                # start from the EMA weights the evaluations use
    return model, loss_fn


# ──────────────────────────────────────────────────────────────────────────────
# data
# ──────────────────────────────────────────────────────────────────────────────
class GridStream(IterableDataset):
    """Batches (B, 1, *grid) float32 in Ariadne's y space, each from one dataset drawn uniformly."""

    def __init__(self, names, root, codecs, batch_voxels, fields_per_item, seed):
        self.names, self.root, self.codecs = list(names), root, codecs
        self.batch_voxels, self.fpi, self.seed = int(batch_voxels), int(fields_per_item), int(seed)

    def __iter__(self):
        from ariadne.joint.format import JointDataset
        wi = get_worker_info()
        wid = wi.id if wi else 0
        rng = np.random.default_rng([self.seed, wid, os.getpid()])
        dss = {n: JointDataset(n, root=self.root) for n in self.names}
        while True:
            n = self.names[rng.integers(len(self.names))]
            ds = dss[n]
            vox = int(np.prod(ds.grid_shape))
            B = max(1, self.batch_voxels // vox)
            out = []
            while len(out) < B:
                it = ds.item("train", int(rng.integers(ds.n_items("train"))))
                ok = [k for k, v in enumerate(it["valid"]) if v]
                for k in rng.permutation(ok)[:self.fpi]:
                    y = self.codecs[n].forward(ds.fields[k], it["values"][k])
                    if np.isfinite(y).all():
                        out.append(y)
                    if len(out) == B:
                        break
            yield n, torch.from_numpy(np.stack(out)[:, None].astype(np.float32))


def val_sets(names, root, codecs, n_items):
    from ariadne.joint.format import JointDataset
    out = {}
    for n in names:
        ds = JointDataset(n, root=root)
        N = ds.n_items("val")
        idx = sorted(set(np.linspace(0, N - 1, min(n_items, N)).round().astype(int).tolist()))
        items = []
        for i in idx:
            it = ds.item("val", i)
            items.append([(ds.fields[k], np.asarray(it["values"][k], np.float64)) for k, v in enumerate(it["valid"]) if v])
        out[n] = items
    return out


@torch.no_grad()
def validate(model, vsets, codecs, dev, bs):
    model.eval()
    res = {}
    for n, items in vsets.items():
        err, tot = {}, {}
        flat = [(f, x) for item in items for f, x in item]
        for i in range(0, len(flat), bs):
            chunk = flat[i:i + bs]
            y = np.stack([codecs[n].forward(f, x) for f, x in chunk])[:, None]
            with torch.autocast("cuda", torch.bfloat16, enabled=dev.type == "cuda"):
                r = model(torch.from_numpy(y.astype(np.float32)).to(dev))[0]
            r = r.float().cpu().numpy()[:, 0]
            for (f, x), rr in zip(chunk, r):
                xp = codecs[n].inverse(f, rr)
                err[f] = err.get(f, 0.0) + float(np.abs(xp - x).sum())
                tot[f] = tot.get(f, 0.0) + float(np.abs(x).sum())
        res[n] = float(np.mean([100 * err[f] / max(tot[f], 1e-300) for f in err]))
    model.train()
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--joint-root", default=os.environ.get("JOINT_LOCAL"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--batch-voxels", type=int, default=None, help="voxels per batch (2D default 16 x 128^2, "
                    "3D 4 x 64^3, i.e. 32 TG fields)")
    ap.add_argument("--fields-per-item", type=int, default=2)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--val-items", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-wall-hours", type=float, default=None)
    ap.add_argument("--datasets", default=None, help="comma list of training datasets (default: the model's 13 Oct "
                    "list)")
    ap.add_argument("--ariadne-config", default=None, help="config.json whose FieldCodec records give the values "
                    "(default: the run F checkpoint's)")
    ap.add_argument("--init", choices=["base", "scratch"], default="base", help="base: the original EMA weights; "
                    "scratch: the architecture's random initialisation")
    args = ap.parse_args()
    t_start = time.time()
    spec = MODELS[args.model]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    torch.manual_seed(args.seed)
    names = args.datasets.split(",") if args.datasets else spec["datasets"]
    codecs = codecs_for(names, args.joint_root, args.ariadne_config)
    model, loss_fn = load_cnn(args.model, dev, args.init)
    model.train()
    for p in model.parameters():
        p.requires_grad_(True)
    n_par = sum(p.numel() for p in model.parameters())
    from torch_ema import ExponentialMovingAverage
    ema = ExponentialMovingAverage(model.parameters(), decay=args.ema)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=0.01)

    def lr_at(s):
        if s < args.warmup:
            return args.lr * (s + 1) / args.warmup
        p = (s - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1.0, p))))

    bv = args.batch_voxels or (16 * 128 * 128 if spec["dim"] == 2 else 4 * 64 ** 3)
    stream = GridStream(names, args.joint_root, codecs, bv, args.fields_per_item, args.seed)
    loader = DataLoader(stream, batch_size=None, num_workers=args.workers, prefetch_factor=4, persistent_workers=True)
    vsets = val_sets(names, args.joint_root, codecs, args.val_items)
    vbs = 16 if spec["dim"] == 2 else 4
    hist = []
    v0 = validate(model, vsets, codecs, dev, vbs)
    g0 = float(np.exp(np.mean(np.log(list(v0.values())))))
    log(f"[ft] {args.model} (init {args.init}): {n_par / 1e6:.2f}M params, datasets {names}, {args.steps} steps, "
        f"lr {args.lr}, {bv} voxels per batch; step 0 val rel-L1 % "
        + ", ".join(f"{n} {v:.3f}" for n, v in v0.items()) + f" | geo {g0:.4f}")
    hist.append(dict(step=0, val=v0, geo=g0))
    best = g0
    torch.save(dict(model=model.state_dict(), step=0, val=v0, geo=g0, base=args.model, init=args.init,
                    datasets=names, args=vars(args)), out / "best.pt")
    t0, tw, nw, run_loss, cnt = time.time(), 0.0, 0, {}, {}
    it = iter(loader)
    for step in range(1, args.steps + 1):
        tw0 = time.time()
        name, x = next(it)
        tw += time.time() - tw0
        x = x.to(dev, non_blocking=True)
        for g in opt.param_groups:
            g["lr"] = lr_at(step - 1)
        with torch.autocast("cuda", torch.bfloat16):
            loss = loss_fn(model, x)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ema.update()
        run_loss[name] = run_loss.get(name, 0.0) + float(loss.detach())
        cnt[name] = cnt.get(name, 0) + 1
        if step % 200 == 0:
            el = time.time() - t0
            log(f"[ft] step {step}: {step / el:.2f} it/s, data wait {100 * tw / el:.1f}%, lr {lr_at(step - 1):.2e}, "
                f"grad {float(gn):.3f}, loss " + ", ".join(f"{n} {run_loss[n] / cnt[n]:.4f}" for n in run_loss))
            run_loss, cnt = {}, {}
        stop = args.max_wall_hours and (time.time() - t_start) > 3600 * args.max_wall_hours
        if step % args.val_every == 0 or step == args.steps or stop:
            with ema.average_parameters():
                v = validate(model, vsets, codecs, dev, vbs)
                g = float(np.exp(np.mean(np.log(list(v.values())))))
                state = {k: t.detach().clone() for k, t in model.state_dict().items()}
            hist.append(dict(step=step, val=v, geo=g))
            log(f"[ft] step {step} val rel-L1 % (EMA) " + ", ".join(f"{n} {vv:.3f}" for n, vv in v.items())
                + f" | geo {g:.4f} (step 0: {g0:.4f})")
            ck = dict(model=state, step=step, val=v, geo=g, base=args.model, init=args.init, datasets=names,
                      args=vars(args))
            torch.save(ck, out / "last.pt")
            if g < best:
                best = g
                torch.save(ck, out / "best.pt")
                log(f"[ft] new best {g:.4f} at step {step}")
            (out / "history.json").write_text(json.dumps(hist, indent=1))
        if stop:
            log(f"[ft] wall-clock limit reached at step {step}")
            break
    log(f"[ft] done; best geo {best:.4f} (step 0 {g0:.4f})")


if __name__ == "__main__":
    main()
