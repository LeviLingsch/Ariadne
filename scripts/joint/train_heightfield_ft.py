#!/usr/bin/env python
"""Fine-tune Ariadne to code per-patch HEIGHT FIELDS (16 Oct 2026; representation and codec:
scripts/joint/heightfield_ariadne.py).

Starts from a phase-B joint checkpoint (default: Ariadne) and trains what phase B trains (pattern:
scripts/joint/train_geometry_ft.py): the tokenizer encoder (incl. its head and stat heads), the encoder context and the
context decoder; the local decoder stays frozen; the cosine-VQ codebook keeps its EMA / dead-code machinery, so a token
is still 23 bits (8,192 morph codes x 1,024 amplitude levels).

Data: SuperWing + DrivAerNet++ TRAIN items (NASA CRM is held out: its train / val / test items are one deformed mesh).
Per visit one item and one leaf size (--nmax), its height-field patches (heightfield_ariadne.build_patches with the
source-mesh normals from scripts/joint/heightfield_normals_cache.py, staged to node-local disk) and their kNN patch
graph; windows = the patches nearest a random seed patch (geometry_ft_data.pick_window, --max-patches) or the whole item;
scored patches = window patches at least 3 graph hops from the window edge. Small whole items are packed into one
micro-batch up to --min-patches patches. One optimizer step = one SuperWing and one DrivAerNet++ micro-batch (loss x 1/2
each), AdamW (wd 0.01), clip 1.0, lr warm-up then cosine to 0 at --steps.

Loss per micro-batch, over the true points of the scored patches (queries decoded in their own patch, as the codec does):
  field  mean |w_pred - w| in the item-normalised units of w;
  herr   --herr-weight x mean |w_pred - w| h / sbar: the height error at the true points, in median point spacings;
  aux    --aux-weight x |stat heads - patch mean / log-std| on the scored patches (as phase B);
  + the VQ commitment term;
  ext    (opt-in, --ext-weight) the same field + herr terms on EXTENSION points of unsplit scored patches: the true points
         in the shell 1 < |(p - c) / h|_inf <= 1.5 around the leaf box whose source normal is within 70 deg of the
         patch normal, in the patch's own frame (|u|, |v| <= 1.8). The decoded surface is clipped to the leaf box, so
         this teaches the field to continue the surface out of the box (as the PoU overlap of Ariadne's training
         does) instead of bending back into it (spurious surface).
Validation (--val-every, and at steps 0 / end): heightfield_ariadne.evaluate on whole val items at every --nmax (height
error, accuracy of the dense decoded samples, spurious fraction, completeness).

  python scripts/joint/train_heightfield_ft.py --joint-root $JOINT_LOCAL --normals $NORMALS_LOCAL \
      --out $AE/Ariadne_hfft
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import socket
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

import heightfield_ariadne as HA                                                        # noqa: E402
from ariadne.joint.format import JointDataset                                         # noqa: E402
from ariadne.joint.model import JointTokenizer, n_params                              # noqa: E402
from ariadne.joint.registry import load_registry                                      # noqa: E402
from ariadne.joint.windows import window_edges                                        # noqa: E402
from ariadne.model.mixed_precision import autocast as mp_autocast                     # noqa: E402

GD = HA.load_module("geometry_ft_data", HERE / "geometry_ft_data.py")
CKPT = HA.GC.CKPT


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ── data ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
class NormalsCache:
    """heightfield_normals_cache.py output: per (dataset, split) float16 normals + item offsets (memory-mapped)."""

    def __init__(self, root):
        self.root, self._m = Path(root), {}

    def get(self, name, split, i):
        k = (name, split)
        if k not in self._m:
            self._m[k] = (np.load(self.root / f"{name}_{split}_normals.npy", mmap_mode="r"),
                          np.load(self.root / f"{name}_{split}_ptr.npy"))
        N, ptr = self._m[k]
        n = np.asarray(N[ptr[i]:ptr[i + 1]], np.float64)
        return n / np.linalg.norm(n, axis=1, keepdims=True)


class HFItem:
    def __init__(self, ds, split, i, normals, base_div=8):
        g = ds.geometry(split, i)
        self.ds, self.split, self.i, self.base_div = ds, split, int(i), base_div
        self.P = np.asarray(g.points, np.float64)
        self.ext, self.lo = float(g.extent), self.P.min(0)
        N = normals.get(ds.name, split, i)
        if N.shape != self.P.shape:
            raise RuntimeError(f"{ds.name} {split} {i}: normals {N.shape} vs points {self.P.shape}")
        self.N = HA.orient(self.P, N)
        self.tree = cKDTree(self.P)
        self.sbar = float(np.median(self.tree.query(self.P, 2, workers=1)[0][:, 1]))

    def patches(self, n_max, graph="3d"):
        lc = self.ds.cache(self.split, self.i, n_max, 0)
        pt = HA.build_patches(self.P, self.N, lc)
        pt["src"], pt["dst"] = HA.patch_graph(pt, graph)
        return pt, lc


def extension(item, pt, gp, rng, n_ext):
    """Extension points of the patches gp (item ids) -> (row in gp, u, v, w), at most n_ext (module docstring)."""
    c, h = pt["c"][gp], pt["h"][gp]
    lists = item.tree.query_ball_point(c, r=1.5 * h * (1 + 1e-9), p=np.inf, workers=1)
    lens = np.fromiter((len(x) for x in lists), np.int64, count=len(gp))
    pid = np.fromiter(itertools.chain.from_iterable(lists), np.int64, count=int(lens.sum()))
    row = np.repeat(np.arange(len(gp)), lens)
    g = gp[row]
    D = (item.P[pid] - pt["c"][g]) / pt["h"][g][:, None]
    u, v = (D * pt["t1"][g]).sum(1), (D * pt["t2"][g]).sum(1)
    keep = ((np.abs(D).max(1) > 1.0) & ((item.N[pid] * pt["n"][g]).sum(1) >= np.cos(np.radians(HA.MAX_ANGLE)))
            & (np.abs(u) <= HA.FULL_BOX) & (np.abs(v) <= HA.FULL_BOX))
    k = np.flatnonzero(keep)
    if len(k) > n_ext:
        k = np.sort(rng.choice(k, int(n_ext), replace=False))
    return row[k], u[k], v[k], (D[k] * pt["n"][g[k]]).sum(1)


def hf_window(item, pt, rng, max_patches, n_q, meta, n_ext=0):
    """-> numpy micro-batch part: heightfield_ariadne.window of the window patches + the scored patches' true points
    (+ up to n_ext extension points)."""
    win, in_win, sc = GD.pick_window(pt["c"], pt["src"], pt["dst"], max_patches, rng, hops=3)
    edges = window_edges(dict(src=pt["src"], dst=pt["dst"], center=pt["c"], half=HA.S_BOX * pt["h"]), win, in_win)
    w = HA.window(pt, item.ext, win, edges)
    S = np.flatnonzero(sc)
    cnt = pt["cnt"][win[S]]
    slot = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    j = np.repeat(pt["ptr"][win[S]], cnt) + slot
    qp = np.repeat(S, cnt)
    if len(j) > n_q:
        k = np.sort(rng.choice(len(j), int(n_q), replace=False))
        j, qp = j[k], qp[k]
    w["q_patch"] = qp.astype(np.int64)
    w["q_u"], w["q_v"] = pt["u"][j].astype(np.float32), pt["v"][j].astype(np.float32)
    w["q_val"] = ((pt["w"][j] - pt["mu"]) / pt["sd"]).astype(np.float32)
    w["q_scale"] = (pt["sd"] * pt["h"][win[qp]] / item.sbar).astype(np.float32)
    w["q_ext"] = np.zeros(len(j), bool)
    n_e = 0
    if n_ext > 0:
        E = S[~pt["split"][win[S]]]
        if len(E):
            r, eu, ev, ew = extension(item, pt, win[E], rng, n_ext)
            qe = E[r]
            n_e = len(qe)
            w["q_patch"] = np.concatenate([w["q_patch"], qe]).astype(np.int64)
            w["q_u"] = np.concatenate([w["q_u"], eu.astype(np.float32)])
            w["q_v"] = np.concatenate([w["q_v"], ev.astype(np.float32)])
            w["q_val"] = np.concatenate([w["q_val"], ((ew - pt["mu"]) / pt["sd"]).astype(np.float32)])
            w["q_scale"] = np.concatenate([w["q_scale"], (pt["sd"] * pt["h"][win[qe]] / item.sbar).astype(np.float32)])
            w["q_ext"] = np.concatenate([w["q_ext"], np.ones(n_e, bool)])
    w["leaf_scored"] = np.zeros(len(win), bool)
    w["leaf_scored"][S] = True
    w["_meta"] = dict(meta, item=item.i, patches=int(len(win)), scored=int(len(S)), n_q=int(len(j)), n_ext=int(n_e),
                      whole=bool(len(win) == pt["n_patches"]))
    return w


def collate(ws):
    """Windows -> one flat micro-batch (torch): leaf slots padded to the largest window's, indices offset."""
    n = max(w["leaf_pos"].shape[1] for w in ws)
    out = {}
    lo = np.cumsum([0] + [len(w["leaf_logh"]) for w in ws])[:-1]
    for k in ws[0]:
        if k == "_meta":
            continue
        if k in ("leaf_pos", "leaf_val", "leaf_mask"):
            parts = []
            for w in ws:
                a = w[k]
                pad = [(0, 0), (0, n - a.shape[1])] + [(0, 0)] * (a.ndim - 2)
                parts.append(np.pad(a, pad))
            a = np.concatenate(parts)
        elif k in ("e_src", "e_dst", "q_patch"):
            a = np.concatenate([w[k] + o for w, o in zip(ws, lo)])
        else:
            a = np.concatenate([w[k] for w in ws])
        out[k] = torch.from_numpy(np.ascontiguousarray(a))
    out["meta"] = [w["_meta"] for w in ws]
    return out


class HFStream(IterableDataset):
    """Endless micro-batches of one dataset's `split` items (module docstring)."""

    def __init__(self, name, root, normals_root, split="train", seed=0, nmax=(32, 64), max_patches=4096,
                 min_patches=2048, n_q=65536, per_visit=6, graph="3d", n_ext=0):
        super().__init__()
        self.name, self.root, self.normals_root, self.split, self.seed = name, root, normals_root, split, int(seed)
        self.nmax, self.max_patches, self.min_patches = tuple(nmax), int(max_patches), int(min_patches)
        self.n_q, self.per_visit, self.graph, self.n_ext = int(n_q), int(per_visit), graph, int(n_ext)

    def __iter__(self):
        wi = get_worker_info()
        wid = wi.id if wi else 0
        rng = np.random.default_rng([self.seed, sum(map(ord, self.name)), wid])
        ds = JointDataset(self.name, root=self.root)
        normals = NormalsCache(self.normals_root)
        n_items = ds.n_items(self.split)
        pend, npat = [], 0
        while True:
            t0 = time.perf_counter()
            it = HFItem(ds, self.split, int(rng.integers(n_items)), normals)
            nm = int(rng.choice(self.nmax))
            pt, _ = it.patches(nm, self.graph)
            whole = pt["n_patches"] <= self.max_patches
            meta = dict(ds=self.name, n_max=nm, load_s=time.perf_counter() - t0)
            for _ in range(1 if whole else self.per_visit):
                w = hf_window(it, pt, rng, self.max_patches, self.n_q, meta, self.n_ext)
                pend.append(w)
                npat += len(w["leaf_logh"])
                if npat >= self.min_patches:
                    yield collate(pend)
                    pend, npat = [], 0


def _worker_init(_):
    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)


class Loader:
    def __init__(self, stream, num_workers, device, prefetch_factor=4):
        self.device = torch.device(device)
        n = int(num_workers)
        self._it = iter(DataLoader(stream, batch_size=None, num_workers=n, pin_memory=self.device.type == "cuda",
                                   persistent_workers=n > 0, prefetch_factor=prefetch_factor if n > 0 else None,
                                   worker_init_fn=_worker_init if n > 0 else None))
        self.wait = 0.0

    def sample(self):
        t0 = time.perf_counter()
        b = next(self._it)
        self.wait += time.perf_counter() - t0
        return {k: (v.to(self.device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}


# ── training ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def mb_loss(model, b, aux_w, herr_w, ext_w=0.0):
    tk = model.tokens(b, use_ctx=True, grad=True)
    ctx = HA.leaf_context(model, tk, b)
    pred = HA.own_values(model, ctx, b["q_patch"], b["q_u"], b["q_v"])
    res = (pred - b["q_val"]).abs()
    ext_q = b["q_ext"]
    own_q = ~ext_q
    field = res[own_q].mean()
    herr = (res * b["q_scale"])[own_q].mean()
    ext = (res[ext_q].mean() + herr_w * (res * b["q_scale"])[ext_q].mean()) if bool(ext_q.any()) else res.sum() * 0
    m0, s0 = ctx[3], ctx[4]
    sel = b["leaf_scored"]
    aux = ((m0 - tk["mean"]).abs() + (s0 - tk["logstd"]).abs())[sel].mean()
    loss = field + aux_w * aux + herr_w * herr + ext_w * ext
    commit = model.tok.morph_q.pop_commit() if hasattr(model.tok.morph_q, "pop_commit") else None
    if commit is not None:
        loss = loss + commit
    return loss, dict(field=float(field), herr=float(herr), aux=float(aux), ext=float(ext), n_ext=int(ext_q.sum()),
                      commit=None if commit is None else float(commit.detach()), n_q=int(res.numel()),
                      n_patches=int(b["leaf_mask"].shape[0]), morph=tk["morph_idx"][sel].detach(), meta=b["meta"])


def lr_factor(step, warmup, horizon):
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, horizon - warmup))))


class ValItem:
    def __init__(self, root, normals, name, i, base_div):
        ds = JointDataset(name, root=root)
        self.it = HFItem(ds, "val", i, normals, base_div)
        self.name, self.i, self.ds = name, int(i), ds


@torch.no_grad()
def validate(coder, items, nmax, graph):
    out = {}
    for v in items:
        it = v.it
        rows = {}
        for nm in nmax:
            lc = v.ds.cache("val", v.i, nm, 0)
            r = HA.evaluate(coder, it.P, it.N, lc, it.ext, it.lo, it.base_div, it.sbar, graph, it.tree)[-1]
            rows[f"n{nm}"] = dict(herr=r["height_err"]["mean"], acc=r["accuracy"]["mean"], spur=r["spurious_frac"],
                                  comp=r["completeness"], bits=r["bits_per_point"], relL1=r["field_relL1"],
                                  codes=r["morph_codes_used"])
        out[f"{v.name}_{v.i}"] = rows
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", default=CKPT)
    ap.add_argument("--joint-root", default=os.environ.get("JOINT_LOCAL"))
    ap.add_argument("--normals", default=os.environ.get("NORMALS_LOCAL"), help="heightfield_normals_cache.py output")
    ap.add_argument("--out", required=True)
    ap.add_argument("--datasets", default="superwing,drivaernet", help="one micro-batch of each per step")
    ap.add_argument("--nmax", default="32,64")
    ap.add_argument("--graph", choices=["3d", "none"], default="3d")
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--lr-tok", type=float, default=1e-4)
    ap.add_argument("--lr-dec", type=float, default=1.25e-4)
    ap.add_argument("--lr-ctx", type=float, default=2.5e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--aux-weight", type=float, default=0.1)
    ap.add_argument("--herr-weight", type=float, default=1.0, help="weight of the height error (median spacings)")
    ap.add_argument("--ext-weight", type=float, default=0.0, help="opt-in extension loss (module docstring)")
    ap.add_argument("--n-ext", type=int, default=32768, help="extension points per window (with --ext-weight)")
    ap.add_argument("--max-patches", type=int, default=4096)
    ap.add_argument("--min-patches", type=int, default=2048)
    ap.add_argument("--n-q", type=int, default=65536)
    ap.add_argument("--workers", type=int, default=7, help="data workers per dataset")
    ap.add_argument("--val-items", default="superwing:0,superwing:100,drivaernet:0")
    ap.add_argument("--val-every", type=int, default=3000)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--ckpt-every", type=int, default=2000)
    ap.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--smoke", type=int, default=0, help="smoke test: run this many steps, then one validation (timing)")
    args = ap.parse_args()
    if not args.joint_root or not args.normals:
        raise SystemExit("--joint-root ($JOINT_LOCAL) and --normals ($NORMALS_LOCAL) are required")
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
    names = [n for n in args.datasets.split(",") if n]
    nmax = [int(x) for x in args.nmax.split(",")]
    cfg = dict(model=model.config(), init_from=args.init, init_step=int(ck0["step"]), args=vars(args), datasets=names,
               n_params=n_params(model), host=socket.gethostname(), job_id=os.environ.get("SLURM_JOB_ID"),
               code_snapshot=str(REPO), s_box=HA.S_BOX,
               note="height-field fine-tune of Ariadne (scripts/joint/train_heightfield_ft.py)")
    (out / "config.json").write_text(json.dumps(cfg, indent=1, default=str))
    say(f"[hfft] init {args.init} (step {ck0['step']}), {n_params(model):,} params, {cfg['model']['bits_per_token']:.2f} "
        f"bits/token; trainable {sum(p.numel() for p in trainable):,}; datasets {names}; n_max {nmax}; graph "
        f"{args.graph}; herr weight {args.herr_weight}; ext weight {args.ext_weight}")

    loaders = {n: Loader(HFStream(n, args.joint_root, args.normals, "train", seed=args.seed, nmax=nmax,
                                  max_patches=args.max_patches, min_patches=args.min_patches, n_q=args.n_q,
                                  graph=args.graph, n_ext=args.n_ext if args.ext_weight > 0 else 0),
                          args.workers, dev) for n in names}
    reg = load_registry()
    normals = NormalsCache(args.normals)
    val_items = []
    for t in [x for x in args.val_items.split(",") if x]:
        n, i = t.split(":")
        val_items.append(ValItem(args.joint_root, normals, n, int(i), GD.base_div_of(n, reg)))
    coder = HA.HFCoder(model, dev, precision=args.precision)
    jl = open(out / "metrics.jsonl", "a")

    def run_val(step):
        t0 = time.time()
        r = validate(coder, val_items, nmax, args.graph)
        for k, rows in r.items():
            say(f"[val {step:6d}] {k:16s} " + " | ".join(
                f"{n}: herr {v['herr']:.3f} acc {v['acc']:.3f} spur {100 * v['spur']:.2f}% comp {v['comp']:.3f} "
                f"relL1 {v['relL1']:.1f}% codes {v['codes']}" for n, v in rows.items()))
        gm = {f"{n}_{m}": float(np.exp(np.mean([np.log(rows[n][m]) for rows in r.values()])))
              for n in (f"n{x}" for x in nmax) for m in ("herr", "acc")}
        say(f"[val {step:6d}] geo-mean " + " ".join(f"{k} {v:.3f}" for k, v in gm.items()) + f" ({time.time() - t0:.0f} s)")
        jl.write(json.dumps(dict(kind="val", step=step, items=r, geo_mean=gm)) + "\n"); jl.flush()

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
    t_log, s_log, wait0 = time.time(), 0, {n: 0.0 for n in names}
    acc = {n: [] for n in names}
    morph = []
    for step in range(stop):
        f = lr_factor(step, args.warmup, args.steps)
        for g in opt.param_groups:
            g["lr"] = peak[g["name"]] * f
        for n in names:
            b = loaders[n].sample()
            with mp_autocast(args.precision, dev):
                loss, d = mb_loss(model, b, args.aux_weight, args.herr_weight, args.ext_weight)
            if not math.isfinite(float(loss)):
                raise SystemExit(f"non-finite loss at step {step} ({n}): {float(loss)} ({d['meta']})")
            (loss / len(names)).backward()
            morph.append(d.pop("morph").cpu())
            acc[n].append(d)
            del b, loss
        gn = torch.nn.utils.clip_grad_norm_(trainable, args.clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        s = step + 1
        if s % args.log_every == 0 or s == 1 or s == stop:
            el = time.time() - t_log
            rec = dict(kind="train", step=s, it_s=(s - s_log) / max(el, 1e-9), grad_norm=float(gn), lr_factor=f,
                       wait={n: (loaders[n].wait - wait0[n]) / max(el, 1e-9) for n in names}, datasets={})
            mo = torch.cat(morph)
            cnt = torch.bincount(mo.long(), minlength=int(model.tok.morph_q.codebook_size)).double()
            p = cnt[cnt > 0] / cnt.sum()
            rec["morph_bits"] = float(-(p * p.log2()).sum())
            q = model.tok.morph_q
            rec["vq_active"] = q.active_codes() if hasattr(q, "active_codes") else None
            rec["vq_restarts"] = int(q.n_restarts) if hasattr(q, "n_restarts") else None
            for n in names:
                L = acc[n]
                rec["datasets"][n] = {k: float(np.mean([x[k] for x in L])) for k in ("field", "herr", "aux", "ext", "n_q",
                                                                                    "n_ext", "n_patches")}
            say(f"[step {s:6d}] " + " | ".join(
                f"{n}: field {v['field']:.4f} herr {v['herr']:.4f} aux {v['aux']:.3f} ext {v['ext']:.4f} q {v['n_q']:.0f} "
                f"P {v['n_patches']:.0f}" for n, v in rec["datasets"].items())
                + f" | gn {float(gn):.3f} lr x{f:.3f} | {rec['it_s']:.2f} it/s wait "
                + " ".join(f"{n} {100 * w:.0f}%" for n, w in rec["wait"].items())
                + f" | morph {rec['morph_bits']:.2f} b, active {rec['vq_active']}, restarts {rec['vq_restarts']}")
            jl.write(json.dumps(rec) + "\n"); jl.flush()
            t_log, s_log = time.time(), s
            wait0 = {n: loaders[n].wait for n in names}
            acc = {n: [] for n in names}
            morph = []
        if s % args.ckpt_every == 0 and s != stop:
            save(out / "ckpt_last.pt", s, True)
        if val_items and not args.smoke and (s % args.val_every == 0 or s == stop):
            run_val(s)
            save(out / f"ckpt_step{s}.pt", s, False)
    if val_items and args.smoke:
        run_val(stop)
    save(out / "ckpt_final.pt", stop, False)
    say(f"[hfft] done: {stop} steps -> {out / 'ckpt_final.pt'}")
    jl.close()
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
