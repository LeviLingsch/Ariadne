#!/usr/bin/env python
"""Fine-tune Ariadne to code GEOMETRY fields (exploratory, 15 Oct 2026; scripts/joint/geometry_codec.py routes A / B).

Starts from a phase-B joint checkpoint (default: Ariadne) and trains what phase B trains: the tokenizer encoder (incl.
its head and stat heads), the encoder context and the context decoder; the local decoder stays frozen, the cosine-VQ
codebook keeps its EMA / dead-code machinery, 23 bits per token unchanged. Data: scripts/joint/geometry_ft_data.py
(route-A lattice windows of s / ell^2 at n_max 16 / 32 / 64, route-B offset windows at 7 / 8 / 9 bits and --b-nmax leaf
sizes, B-lit with p 0.3).
One optimizer step = one route-A and one route-B micro-batch (loss x 1/2 each), AdamW (wd 0.01), clip 1.0, lr warm-up
then cosine to 0 at --steps for every group.

Loss per micro-batch = field + aux + VQ commitment + geo_weight * geo:
  field  window mean of |pred - target| over the decoded queries (normalised field values), mean over windows;
  aux    0.1 |stat heads - patch mean / log-std| on the scored leaves (as phase B);
  geo    mean over geometry sites of |n* . (X - p*)| + tan_weight |X - X*| in route lengths (A: own leaf half-size,
         B: half a cell), X the decoded point (A: one central-difference projection step; B: C + V).
Validation (--val-every, and at steps 0 / end): geometry_codec.py's route_a (A32) and route_b (B8, B<b>n<n>) on whole val items
with the in-memory model, metrics in multiples of the median spacing of the true points.

  python scripts/joint/train_geometry_ft.py --joint-root $JOINT_LOCAL --out $AE/Ariadne_geomft_geo --geo-weight 1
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

import geometry_ft_data as GD                                                           # noqa: E402
from ariadne.joint.format import JointDataset                                         # noqa: E402
from ariadne.joint.model import JointTokenizer, n_params                              # noqa: E402
from ariadne.model.mixed_precision import autocast as mp_autocast                     # noqa: E402

GC = GD.GC
CKPT = GC.CKPT


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def scatter_mean(v, idx, n):
    s = torch.zeros(n, device=v.device, dtype=v.dtype).index_add_(0, idx, v)
    c = torch.zeros(n, device=v.device, dtype=v.dtype).index_add_(0, idx, torch.ones_like(v))
    return s / c.clamp_min(1.0)


def geo_disp(out, b):
    """Decoded displacement D = (X - Y) / len (G, 3) from the micro-batch's predictions (geometry_ft_data docstring)."""
    y = out[b["g_gi"]]
    if b["g_kind"] == "A":
        sig = b["g_mu"][:, None] + b["g_sd"][:, None] * y
        return -(sig[:, 1:4] * b["g_kp"] - sig[:, 4:7] * b["g_km"])
    return b["g_b"] + b["g_a"] * y


def geo_errors(D, b):
    """-> point-to-plane |n* . (X - p*)| and |X - X*| per site, in route lengths."""
    return (b["g_c0"] + (b["g_n"] * D).sum(1)).abs(), (b["g_dY"] + D).norm(dim=1)


def mb_loss(model, b, aux_w, geo_w, tan_w):
    nw = int(b["n_win"])
    lw = b["leaf_win"]
    tk = model.tokens(b, use_ctx=True, grad=True)
    m0, s0 = model.stat_heads(tk["z"])
    out, _ = model.decode_ctx(tk["z"], b, m0, s0)
    l_w = scatter_mean((out - b["q_val"]).abs(), b["q_win"], nw)
    sel = b["leaf_scored"]
    aux_leaf = (m0 - tk["mean"]).abs() + (s0 - tk["logstd"]).abs()
    a_w = scatter_mean(aux_leaf[sel], lw[sel], nw)
    field = (l_w + aux_w * a_w).mean()
    d2, d1 = geo_errors(geo_disp(out, b), b)
    geo = d2.mean() + tan_w * d1.mean()
    loss = field + geo_w * geo
    commit = model.tok.morph_q.pop_commit() if hasattr(model.tok.morph_q, "pop_commit") else None
    if commit is not None:
        loss = loss + commit
    return loss, dict(field=float(l_w.mean()), aux=float(a_w.mean()), geo_d2=float(d2.mean()), geo_d1=float(d1.mean()),
                      geo_d2_p95=float(torch.quantile(d2.detach().float(), 0.95)) if d2.numel() else 0.0,
                      commit=None if commit is None else float(commit.detach()), n_q=int(b["n_q"]),
                      n_leaves=int(b["leaf_mask"].shape[0]), n_sites=int(d2.numel()),
                      morph=tk["morph_idx"][sel].detach(), meta=b["meta"][0])


def lr_factor(step, warmup, horizon):
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, horizon - warmup))))


class MemCoder(GC.Coder):
    """geometry_codec.Coder around an in-memory model (validation during training)."""

    def __init__(self, model, device, step=0, chunk_q=1_000_000):
        self.dev = torch.device(device)
        self.model = model
        EJ = GD.load_module("eval_joint", REPO / "scripts" / "joint" / "eval_joint.py")
        self.ev = EJ.Evaluator(model, self.dev, "bf16" if self.dev.type == "cuda" else "fp32", n_max=32)
        self.step, self.chunk_q = int(step), int(chunk_q)


class ValItem:
    def __init__(self, root, name, i, base_div):
        ds = JointDataset(name, root=root)
        g = ds.geometry("val", i)
        self.name, self.i, self.base_div = name, int(i), base_div
        self.P = np.asarray(g.points, np.float64)
        self.ext, self.lo = float(g.extent), self.P.min(0)
        self.surf = GC.Surface(self.P)
        self.lc = ds.cache("val", i, 32, 0)


@torch.no_grad()
def validate(model, coder, items, routes):
    was = model.training
    model.eval()
    out = {}
    for it in items:
        sb, rows = it.surf.sbar, {}
        for r in routes:
            t0 = time.time()
            if r == "A32":
                X, info = GC.route_a(coder, it.surf, it.lc, it.ext, it.base_div, it.lo)
                rel = info.get("field_relL1_at_carriers")
            else:                          # B<b>[n<n>] or Bn<b>[n<n>]
                fn = GC.route_bn if r.startswith("Bn") else GC.route_b
                bits, _, nb = r[2 if r.startswith("Bn") else 1:].partition("n")
                X, info = fn(coder, it.surf, it.P, it.ext, it.lo, int(bits), it.base_div, n_max=int(nb or 32))
                rel = info.get("offset_relL1")
            d1, d2 = it.surf.errors(X)
            comp = it.surf.completeness(X)
            rows[r] = dict(acc=float(d2.mean() / sb), acc_p99=float(np.percentile(d2, 99) / sb), d1=float(d1.mean() / sb),
                           comp=float(comp.mean() / sb), relL1=rel, n=int(len(X)), s=time.time() - t0)
        out[f"{it.name}_{it.i}"] = rows
    model.train(was)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", default=CKPT)
    ap.add_argument("--joint-root", default=os.environ.get("JOINT_LOCAL"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--datasets", default="superwing:1,drivaernet:1",
                    help="name:weight list (nasa_crm is held out by default: its train / val / test items are one "
                         "deformed mesh)")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--lr-tok", type=float, default=1e-4)
    ap.add_argument("--lr-dec", type=float, default=1.25e-4)
    ap.add_argument("--lr-ctx", type=float, default=2.5e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--aux-weight", type=float, default=0.1)
    ap.add_argument("--geo-weight", type=float, default=0.0, help="weight of the end-to-end geometric loss")
    ap.add_argument("--tan-weight", type=float, default=0.25, help="weight of |X - X*| inside the geometric loss")
    ap.add_argument("--routes", default="A,B")
    ap.add_argument("--workers-a", type=int, default=7)
    ap.add_argument("--workers-b", type=int, default=7)
    ap.add_argument("--a-max-leaves", type=int, default=3000)
    ap.add_argument("--b-max-leaves", type=int, default=2500, help="route-B window leaves at n_max 32 (x 32 / n_max)")
    ap.add_argument("--b-nmax", default="32", help="route-B leaf sizes drawn in training (comma list)")
    ap.add_argument("--p-normal", type=float, default=0.0,
                    help="share of route-B visits that train route Bn (one field: the offset along the site normal)")
    ap.add_argument("--val-items", default="superwing:0,superwing:100,drivaernet:0,nasa_crm:0")
    ap.add_argument("--val-routes", default="A32,B8")
    ap.add_argument("--val-every", type=int, default=5000)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--ckpt-every", type=int, default=2000)
    ap.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--smoke", type=int, default=0, help="smoke test: run this many steps, then one validation (timing)")
    args = ap.parse_args()
    if not args.joint_root:
        raise SystemExit("--joint-root (or $JOINT_LOCAL) is required")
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
    groups = model.param_groups()
    peak = dict(tok=args.lr_tok, dec=args.lr_dec, enc_ctx=args.lr_ctx)
    opt = torch.optim.AdamW([{"params": groups[g], "lr": 0.0, "name": g} for g in peak],
                            weight_decay=args.weight_decay, betas=(0.9, 0.999))
    trainable = [p for g in peak for p in groups[g] if p.requires_grad]
    datasets = [(t.split(":")[0], float(t.split(":")[1]) if ":" in t else 1.0) for t in args.datasets.split(",") if t]
    cfg = dict(model=model.config(), init_from=args.init, init_step=int(ck0["step"]), args=vars(args),
               datasets=datasets, n_params=n_params(model), host=socket.gethostname(), job_id=os.environ.get("SLURM_JOB_ID"),
               code_snapshot=str(REPO), note="geometry fine-tune of Ariadne (scripts/joint/train_geometry_ft.py)")
    (out / "config.json").write_text(json.dumps(cfg, indent=1, default=str))
    say(f"[geomft] init {args.init} (step {ck0['step']}), {n_params(model):,} params, {cfg['model']['bits_per_token']:.2f} "
        f"bits/token; trainable {sum(p.numel() for p in trainable):,}; datasets {datasets}; geo weight {args.geo_weight}")

    routes = [r for r in args.routes.split(",") if r]
    akw = dict(max_leaves=args.a_max_leaves)
    bkw = dict(max_leaves=args.b_max_leaves)
    loaders = {}
    for r in routes:
        st = GD.GeoStream(r, datasets, args.joint_root, "train", seed=args.seed, a_kw=akw, b_kw=bkw,
                          b_nmax=[int(x) for x in args.b_nmax.split(",")], p_normal=args.p_normal)
        loaders[r] = GD.GeoLoader(st, args.workers_a if r == "A" else args.workers_b, dev)

    val_items = []
    reg = GD.load_registry()
    for t in [x for x in args.val_items.split(",") if x]:
        n, i = t.split(":")
        val_items.append(ValItem(args.joint_root, n, int(i), GD.base_div_of(n, reg)))
    coder = MemCoder(model, dev)
    vroutes = [r for r in args.val_routes.split(",") if r]
    jl = open(out / "metrics.jsonl", "a")

    def run_val(step):
        t0 = time.time()
        r = validate(model, coder, val_items, vroutes)
        for k, rows in r.items():
            say(f"[val {step:6d}] {k:16s} " + " | ".join(
                f"{rt} acc {v['acc']:.3f} p99 {v['acc_p99']:.2f} comp {v['comp']:.3f} relL1 {v['relL1']:.1f}%"
                for rt, v in rows.items()))
        geo_mean = {rt: float(np.exp(np.mean([np.log(rows[rt]["acc"]) for rows in r.values()]))) for rt in vroutes}
        say(f"[val {step:6d}] geo-mean accuracy " + " ".join(f"{k} {v:.3f}" for k, v in geo_mean.items())
            + f" ({time.time() - t0:.0f} s)")
        jl.write(json.dumps(dict(kind="val", step=step, items=r, geo_mean=geo_mean)) + "\n"); jl.flush()
        return geo_mean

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
    t_log, s_log, wait0 = time.time(), 0, {r: 0.0 for r in routes}
    acc = {r: [] for r in routes}
    morph = []
    for step in range(stop):
        f = lr_factor(step, args.warmup, args.steps)
        for g in opt.param_groups:
            g["lr"] = peak[g["name"]] * f
        for r in routes:
            b = loaders[r].sample()
            with mp_autocast(args.precision, dev):
                loss, d = mb_loss(model, b, args.aux_weight, args.geo_weight, args.tan_weight)
            if not math.isfinite(float(loss)):
                raise SystemExit(f"non-finite loss at step {step} route {r}: {float(loss)} ({d['meta']})")
            (loss / len(routes)).backward()
            morph.append(d.pop("morph").cpu())
            acc[r].append(d)
            del b, loss
        gn = torch.nn.utils.clip_grad_norm_(trainable, args.clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        s = step + 1
        if s % args.log_every == 0 or s == 1 or s == stop:
            el = time.time() - t_log
            rec = dict(kind="train", step=s, it_s=(s - s_log) / max(el, 1e-9), grad_norm=float(gn), lr_factor=f,
                       wait={r: (loaders[r].wait - wait0[r]) / max(el, 1e-9) for r in routes}, routes={})
            mo = torch.cat(morph)
            cnt = torch.bincount(mo.long(), minlength=int(model.tok.morph_q.codebook_size)).double()
            p = cnt[cnt > 0] / cnt.sum()
            rec["morph_bits"] = float(-(p * p.log2()).sum())
            q = model.tok.morph_q
            rec["vq_active"] = q.active_codes() if hasattr(q, "active_codes") else None
            rec["vq_restarts"] = int(q.n_restarts) if hasattr(q, "n_restarts") else None
            for r in routes:
                L = acc[r]
                rec["routes"][r] = {k: float(np.mean([x[k] for x in L])) for k in
                                    ("field", "aux", "geo_d2", "geo_d1", "geo_d2_p95", "n_q", "n_leaves", "n_sites")}
                rec["routes"][r]["datasets"] = sorted({x["meta"]["ds"] for x in L})
            say(f"[step {s:6d}] " + " | ".join(
                f"{r}: field {v['field']:.4f} geo {v['geo_d2']:.4f}/{v['geo_d1']:.4f} (p95 {v['geo_d2_p95']:.3f}) "
                f"q {v['n_q']:.0f} L {v['n_leaves']:.0f}" for r, v in rec["routes"].items())
                + f" | gn {float(gn):.3f} lr x{f:.3f} | {rec['it_s']:.2f} it/s wait "
                + " ".join(f"{r} {100 * w:.0f}%" for r, w in rec["wait"].items())
                + f" | morph {rec['morph_bits']:.2f} b, active {rec['vq_active']}, restarts {rec['vq_restarts']}")
            jl.write(json.dumps(rec) + "\n"); jl.flush()
            t_log, s_log = time.time(), s
            wait0 = {r: loaders[r].wait for r in routes}
            acc = {r: [] for r in routes}
            morph = []
        if s % args.ckpt_every == 0 and s != stop:
            save(out / "ckpt_last.pt", s, True)
        if val_items and not args.smoke and (s % args.val_every == 0 or s == stop):
            run_val(s)
            save(out / f"ckpt_step{s}.pt", s, False)
    if val_items and args.smoke:             # smoke: one validation at the end (timing)
        run_val(stop)
    save(out / "ckpt_final.pt", stop, False)
    say(f"[geomft] done: {stop} steps -> {out / 'ckpt_final.pt'}")
    jl.close()
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
