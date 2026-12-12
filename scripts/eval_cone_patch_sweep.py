"""Patch-size sweep of the QUANTIZED patch GNN tokenizer on CEU Cone: rate-distortion from
~1k to ~20k tokens per item per field.

One PatchGNNTokenizer is trained per leaf size n_max (same architecture, same 23.08-bit
quantizer; scripts/run_slurm_patch_tok_cone_sweep.sbatch). Larger leaves mean fewer tokens
per item. For every config and every held-out item (the standard linspace test items) and
field this computes, at that config's quadtree leaves:

  gnn_quant     the model trained at this n_max, quantized (the tokenizer itself)
  gnn_cont      the same model with the FSQ rounding bypassed (infinite codebook), which
                separates rounding loss from the one-latent-per-leaf bottleneck
  zeroshot      the n_max-16 model applied UNCHANGED at these (larger) leaves: train on
                small patches, choose the patch size at test time
  leaf_mean     exact per-leaf mean, i.e. what the amplitude channel alone can express
  tiled         the budget-matched grid route: split the bounding box into kx*ky windows
                with kx*ky ~ n_tokens / 1024 for THIS item, interpolate each onto 128^2,
                native 2D Phaedra (1,024 tokens per window), interpolate back. Scored at
                the tokens it ACTUALLY used (windows with < 16 points get their mean and
                use 0 tokens; a 1x1 split is the single 1,024-token grid)
  tiled_interp  the same windows with the tokenizer removed (the interpolation floor)

plus the single 128^2 grid (1,024 tokens) whatever the config. Errors are relative L1 in
physical units, mean|pred - true| / mean|true|, POOLED per field over items (sum |err| /
sum |truth|), and their mean over fields. Budgets are PER FIELD: the 4 fields (p, rho, v1,
v2) are tokenized independently, and the 2D Phaedra baseline likewise spends 1,024 tokens
per field per grid. They are reported as tokens / item / field and bits / point / field at
23.08 bits/token (the GNN and the 2D Phaedra tokenizer share the quantizer). gnn_cont,
leaf_mean and tiled_interp are unquantized references with no bit rate; they are drawn at
the tokens of the quantized curve they accompany.

The tiled baseline is eval_tok_pointclouds.tiled_baseline (bit-identical, one field per
call) plus the interpolation-only round trip; it depends only on the token count, so it is
cached per (item, kx, ky).

Outputs in --out: cone_patch_sweep.json (everything, incl. per-item numbers),
cone_patch_sweep_rd.png (rate-distortion), cone_patch_sweep_visual.png (render item,
near-body and wake windows), cone_patch_sweep_render.npz (arrays for --replot).

Configs whose checkpoint is missing or unreadable are skipped with a warning, so this runs
while the sweep is still training (intermediate checkpoints are flagged in every output).

  python scripts/eval_cone_patch_sweep.py --out renders/cone_patch_sweep \
    --zeroshot-ckpt $AE/PatchTok_cone/ckpt.pt \
    --configs n16::$AE/PatchTok_cone/ckpt.pt::16::10  n32::$AE/PatchTok_cone_n32/ckpt.pt::32::10 ...
"""
import argparse
import json
import logging
import sys
import time
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_tok_pointclouds as etp                                   # noqa: E402  (also loads p2d)
from ariadne.dataloader.pointcloud_patches import (RECOMMENDED, field_stats, make_source,  # noqa: E402
                                                     reconstruct_item)
from ariadne.model.patch_gnn_ae import PatchGNNTokenizer          # noqa: E402

p2d = etp.p2d
log = logging.getLogger("cone_sweep")

BITS_PER_TOKEN = 23.08            # log2(5*4*4*3*3*3*2*2) + log2(1024) = 23.077, as reported elsewhere
TOKENS_PER_GRID = 1024            # native 2D Phaedra: 128^2 input, 4x4 patches -> 32x32 tokens
WINDOWS = [("near body", (-1.5, 3.0, -1.5, 1.5)), ("wake", (-4.0, 12.0, -5.0, 5.0))]
METHODS = ["gnn_quant", "gnn_cont", "zeroshot", "leaf_mean", "tiled", "tiled_interp"]
M_LABEL = {"gnn_quant": "GNN trained at this n_max (quantized)",
           "gnn_cont": "GNN trained, FSQ rounding bypassed (unquantized reference)",
           "zeroshot": "n16 model zero-shot at these leaves (quantized)",
           "leaf_mean": "leaf mean (exact floats; reference)",
           "tiled": "tiled 128^2 -> 2D Phaedra (quantized, matched)",
           "tiled_interp": "tiled interpolation only (no tokenizer; at tiled tokens)"}
TOK_UNIT, BIT_UNIT = "tokens / item / field", "bits / point / field"

# categorical slots (fixed order) + neutral ink for references
C_GNN, C_ZS, C_TILE, C_REF = "#2a78d6", "#eb6834", "#1baf7a", "#52514e"
PALE = LinearSegmentedColormap.from_list("pale", ["#f6f6f4", "#a9a9a5"])   # backdrop under leaf outlines


# ----------------------------------------------------------------------------- inputs
def parse_config(s):
    parts = s.split("::")
    if len(parts) != 4:
        raise argparse.ArgumentTypeError(f"config must be LABEL::CKPT::NMAX::BASEDIV, got {s!r}")
    label, ckpt, nmax, bd = parts
    bd = float(bd)
    return dict(label=label, ckpt=ckpt, n_max=int(nmax), base_div=int(bd) if bd.is_integer() else bd)


def train_meta(cfg):
    """Training batch and point slots per step from a checkpoint's config dict. The leaf size
    trained at is pc_nmax, or the dataset's RECOMMENDED n_max when pc_nmax was not given
    (train_patch_gnn_ae.py does the same; the config's own 'n_max' is the synthetic
    sampler's and does not apply to point clouds)."""
    bs = cfg.get("batch")
    nm = cfg.get("pc_nmax") or RECOMMENDED.get(cfg.get("pc_dataset"), {}).get("n_max")
    return dict(train_batch=bs, train_leaf_nmax=nm,
                train_point_slots=int(bs) * int(nm) if bs is not None and nm is not None else None)


def backfill_train_meta(S):
    """--replot of a json written before train_batch was recorded: read it from each
    checkpoint's config (CPU, metadata only; the batch is fixed for a run). In memory only."""
    for c in S["configs"]:
        ci = c["ckpt_info"]
        if "train_point_slots" in ci:
            continue
        try:
            ci.update(train_meta(torch.load(c["ckpt"], map_location="cpu")["config"]), train_meta_backfilled=True)
        except Exception as e:
            log.warning("config %s: no training batch in the json and checkpoint unreadable (%s: %s)",
                        c["label"], type(e).__name__, e)


def slots_note(configs):
    """'n512 trained at 4,096 point slots/step vs 8,192 for the others' when the configs'
    training budgets per step differ, else ''."""
    sl = {c["label"]: c["ckpt_info"].get("train_point_slots") for c in configs}
    sl = {L: s for L, s in sl.items() if s}
    if len(set(sl.values())) < 2:
        return ""
    vals = list(sl.values())
    common = max(set(vals), key=lambda s: (vals.count(s), s))
    odd = ", ".join(f"{L} trained at {s:,} point slots/step" for L, s in sl.items() if s != common)
    return f"{odd} vs {common:,} for the others (batch x n_max)"


def try_load(path, dev):
    """Same construction as eval_tok_pointclouds.load_tok, plus the checkpoint's metadata.
    Returns (model, info) or (None, reason)."""
    p = Path(path)
    if not p.is_file():
        return None, "checkpoint missing (not saved yet?)"
    try:
        ck = torch.load(p, map_location="cpu")
        cfg = ck["config"]
        m = PatchGNNTokenizer(**cfg["tok_kw"]).to(dev)
        m.load_state_dict(ck["model"])
        m.eval()
    except Exception as e:                       # partially written while training, wrong format, ...
        return None, f"checkpoint unreadable ({type(e).__name__}: {e})"
    step, total = int(ck.get("step", -1)), int(cfg.get("steps", -1))
    info = dict(step=step, total_steps=total, partial=bool(total > 0 and step < total - 1),
                train_pc_nmax=cfg.get("pc_nmax"), train_pc_basediv=cfg.get("pc_basediv"),
                bits_per_site=float(cfg.get("bits_per_site", float("nan"))), mtime=p.stat().st_mtime,
                **train_meta(cfg))
    return m, info


class ItemCache:
    """reconstruct_item only calls source.load(split, i, field): read an item's fields once."""

    def __init__(self, src, fields):
        self.src, self.fields, self.key = src, list(fields), None

    def n_items(self, split):
        return self.src.n_items(split)

    def load_all(self, split, i):
        if self.key != (split, i):
            self.pts, self.vals = self.src.load_all(split, i, self.fields)
            self.key = (split, i)
        return self.pts, self.vals

    def load(self, split, i, field):
        pts, vals = self.load_all(split, i)
        return pts, vals[field]


# ----------------------------------------------------------------------------- baselines
def tile_grid(pts, n_tiles):
    """(kx, ky) exactly as eval_tok_pointclouds.tiled_baseline chooses them."""
    xy = np.asarray(pts, np.float64)[:, :2]
    ext = xy.max(0) - xy.min(0)
    kx = max(1, int(round(np.sqrt(n_tiles * ext[0] / ext[1]))))
    ky = max(1, int(round(n_tiles / kx)))
    return kx, ky


def tiled_multi(pts, V, handle, mu, sd, kx, ky):
    """eval_tok_pointclouds.tiled_baseline (bit-identical for one column) that also returns
    the interpolation-only round trip. V (N, C) with per-column stats mu, sd (length C).
    Returns (recon (N, C), interp_only (N, C), tokens used per field).

    With C > 1 all columns share one triangulation per window and go through the 2D
    Phaedra model as one batch, which changes its cuDNN TF32 numerics (up to ~1% relative
    on v2); evaluate() therefore calls it one field at a time, like tiled_baseline."""
    xy = np.asarray(pts, np.float64)[:, :2]
    V = np.asarray(V, np.float64)
    lo, hi = xy.min(0), xy.max(0)
    ext = hi - lo
    ij = np.minimum(((xy - lo) / ext * [kx, ky]).astype(int), [kx - 1, ky - 1])
    key = ij[:, 0] * ky + ij[:, 1]
    out, itp, used = np.empty_like(V), np.empty_like(V), 0
    for c in np.unique(key):
        sel = np.flatnonzero(key == c)
        if len(sel) < 16:                         # too few points for a triangulation
            out[sel] = itp[sel] = V[sel].mean(0)
            continue
        rec, aux = p2d.pointcloud_baseline(xy[sel], V[sel], handle, (mu, sd), quantized=True, return_aux=True)
        out[sel], itp[sel] = rec, aux["interp_only"]
        used += TOKENS_PER_GRID
    return out, itp, used


class Acc:
    """Pooled |err| and |truth| sums per (config, method, field) + per-item rel-L1."""

    def __init__(self):
        self.e, self.t, self.item = defaultdict(float), defaultdict(float), {}

    def add(self, cfg, meth, k, f, rec, truth):
        truth = np.asarray(truth, np.float64)
        e = float(np.abs(np.asarray(rec, np.float64) - truth).sum())
        t = float(np.abs(truth).sum())
        self.e[(cfg, meth, f)] += e
        self.t[(cfg, meth, f)] += t
        self.item[(cfg, meth, k, f)] = 100 * e / t

    def pooled(self, cfg, meth, fields):
        if (cfg, meth, fields[0]) not in self.e:
            return None
        row = {f: 100 * self.e[(cfg, meth, f)] / self.t[(cfg, meth, f)] for f in fields}
        row["mean"] = float(np.mean([row[f] for f in fields]))
        return row

    def per_item(self, cfg, meth, fields, n):
        return {f: [self.item.get((cfg, meth, k, f)) for k in range(n)] for f in fields}


def stats3(x):
    x = np.asarray(x, np.float64)
    return dict(mean=float(x.mean()), min=float(x.min()), max=float(x.max()), per_item=x.tolist())


# ----------------------------------------------------------------------------- main eval
def evaluate(args, dev, out):
    src = make_source("cone")
    fields = list(args.fields or src.fields)
    stats = field_stats(src, fields=fields)
    mus = np.array([stats[f][0] for f in fields])
    sds = np.array([stats[f][1] for f in fields])
    items = np.linspace(0, src.n_items("test") - 1, args.n_items).round().astype(int)
    kr = len(items) - 1                                          # render item = the last one
    rfield = args.render_field if args.render_field in fields else fields[0]

    zs_model, zs_info = try_load(args.zeroshot_ckpt, dev) if args.zeroshot_ckpt else (None, "not given")
    if zs_model is None:
        log.warning("zero-shot model skipped: %s (%s)", zs_info, args.zeroshot_ckpt)
    cfgs, skipped = [], []
    for c in args.configs:
        m, info = try_load(c["ckpt"], dev)
        if m is None:
            log.warning("SKIPPING config %s: %s (%s)", c["label"], info, c["ckpt"])
            skipped.append(dict(c, reason=info))
            continue
        if info["train_pc_nmax"] not in (None, c["n_max"]):
            log.warning("config %s: evaluated at n_max %d but trained at pc_nmax %s", c["label"], c["n_max"],
                        info["train_pc_nmax"])
        if info["partial"]:
            log.warning("config %s: INTERMEDIATE checkpoint, step %d of %d", c["label"], info["step"],
                        info["total_steps"])
        c = dict(c, model=m, info=info, chunk=max(16, int(args.pairs_per_forward // c["n_max"] ** 2)),
                 usage=etp.Usage(), zs_usage=etp.Usage(),
                 zs_same=zs_model is not None and Path(c["ckpt"]).resolve() == Path(args.zeroshot_ckpt).resolve(),
                 ntok=[], npts=[], leaf_counts=[], grid=[], tiled_used=[])
        cfgs.append(c)
    if not cfgs:
        raise SystemExit("no config has a readable checkpoint")
    cfgs.sort(key=lambda c: c["n_max"])
    log.info("configs: %s | skipped: %s", [(c["label"], c["n_max"], c["chunk"]) for c in cfgs],
             [s["label"] for s in skipped])
    handle = p2d.load_phaedra2d(dev)

    acc = Acc()
    cache = ItemCache(src, fields)
    render = {}
    sg_used = []
    t0 = time.time()
    for k, i in enumerate(items):
        i = int(i)
        ti = time.time()
        pts, vals = cache.load_all("test", i)
        log.info("item %d/%d: test %d, %s", k + 1, len(items), i, src.describe("test", i))
        need = {(1, 1)}
        for c in cfgs:
            tc = time.time()
            kw = dict(n_max=c["n_max"], base_div=c["base_div"], chunk=c["chunk"], device=dev)
            L = c["label"]
            for f in fields:
                r = reconstruct_item(etp.tok_fn(c["model"], c["usage"]), cache, "test", i, f, stats, **kw)
                truth = r["truth"]
                acc.add(L, "gnn_quant", k, f, r["recon"], truth)
                with etp.continuous(c["model"]):
                    rc = reconstruct_item(etp.tok_fn(c["model"]), cache, "test", i, f, stats, **kw)
                acc.add(L, "gnn_cont", k, f, rc["recon"], truth)
                if c["zs_same"]:                                   # the zero-shot model IS this model
                    acc.add(L, "zeroshot", k, f, r["recon"], truth)
                elif zs_model is not None:
                    rz = reconstruct_item(etp.tok_fn(zs_model, c["zs_usage"]), cache, "test", i, f, stats, **kw)
                    acc.add(L, "zeroshot", k, f, rz["recon"], truth)
                rl = reconstruct_item(etp.leafmean_fn, cache, "test", i, f, stats, **kw)
                acc.add(L, "leaf_mean", k, f, rl["recon"], truth)
                if k == kr and f == rfield:
                    cl = r["cells"]
                    render[L] = dict(recon=r["recon"].astype(np.float32), center=cl.center.astype(np.float32),
                                     half=cl.half.astype(np.float32))
            c["ntok"].append(r["n_tokens"])
            c["npts"].append(len(truth))
            c["leaf_counts"].append(np.asarray(r["points_per_token"]))
            c["grid"].append(tile_grid(pts, r["n_tokens"] / TOKENS_PER_GRID))
            need.add(c["grid"][-1])
            log.info("   %-6s n_max %4d chunk %6d: %6d tokens, gnn %.3f%% (mean over fields), %.1fs", L, c["n_max"],
                     c["chunk"], r["n_tokens"],
                     np.mean([acc.item[(L, "gnn_quant", k, f)] for f in fields]), time.time() - tc)
        # grid baselines, cached per (kx, ky); one field per call = eval_tok_pointclouds' numerics
        V = np.stack([vals[f] for f in fields], 1)
        tiles = {}
        for g in sorted(need):
            tt = time.time()
            per = [tiled_multi(pts, V[:, j:j + 1], handle, mus[j:j + 1], sds[j:j + 1], *g) for j in range(len(fields))]
            tiles[g] = (np.concatenate([q[0] for q in per], 1), np.concatenate([q[1] for q in per], 1), per[0][2])
            log.info("   tiled %dx%d: %5d tokens used, %.1fs", g[0], g[1], tiles[g][2], time.time() - tt)
        for c in cfgs:
            rec, itp, used = tiles[c["grid"][-1]]
            c["tiled_used"].append(used)
            for j, f in enumerate(fields):
                acc.add(c["label"], "tiled", k, f, rec[:, j], V[:, j])
                acc.add(c["label"], "tiled_interp", k, f, itp[:, j], V[:, j])
        rec, itp, used = tiles[(1, 1)]
        sg_used.append(used)
        for j, f in enumerate(fields):
            acc.add("single_grid", "tiled", k, f, rec[:, j], V[:, j])
            acc.add("single_grid", "tiled_interp", k, f, itp[:, j], V[:, j])
        if k == kr:
            j = fields.index(rfield)
            render["_truth"] = dict(points=np.asarray(pts, np.float32), truth=V[:, j].astype(np.float32),
                                    item=i, field=rfield)
        log.info("   item done in %.1fs (total %.1f min)", time.time() - ti, (time.time() - t0) / 60)
        summary = summarize(args, cfgs, skipped, acc, fields, items, stats, sg_used, zs_info, complete=k == kr)
        (out / "cone_patch_sweep.json").write_text(json.dumps(summary, indent=1))
    np.savez_compressed(out / "cone_patch_sweep_render.npz", **flatten_render(render))
    return summary


def summarize(args, cfgs, skipped, acc, fields, items, stats, sg_used, zs_info, complete):
    n = len(cfgs[0]["ntok"])
    ppi = float(np.mean(cfgs[0]["npts"]))
    S = dict(meta=dict(dataset="CEU Cone (dedup nodes)", split="test", items=items[:n].tolist(),
                       n_items_requested=len(items), complete=complete, fields=fields,
                       stats={f: list(stats[f]) for f in fields}, points_per_item=ppi,
                       points_per_item_all=cfgs[0]["npts"], bits_per_token=BITS_PER_TOKEN,
                       tokens_per_grid=TOKENS_PER_GRID, pairs_per_forward=args.pairs_per_forward,
                       zeroshot_ckpt=args.zeroshot_ckpt,
                       zeroshot_info=zs_info if isinstance(zs_info, dict) else dict(error=zs_info),
                       metric="rel-L1 %, physical units, pooled per field over items; mean = mean over fields",
                       token_unit=f"per field; the {len(fields)} fields are tokenized independently",
                       units=dict(tokens=TOK_UNIT, bits_per_point=BIT_UNIT, tiled_tokens=TOK_UNIT,
                                  tiled_bits_per_point=BIT_UNIT, single_grid_tokens=TOK_UNIT),
                       unquantized_references=["gnn_cont", "leaf_mean", "tiled_interp"],
                       train_point_slots_note=slots_note([dict(label=c["label"], ckpt_info=c["info"])
                                                          for c in cfgs]) or None,
                       methods=M_LABEL),
             configs=[], skipped=[{k: v for k, v in s.items()} for s in skipped])
    for c in cfgs:
        L = c["label"]
        lc = np.concatenate(c["leaf_counts"])
        tok = np.asarray(c["ntok"], np.float64)
        S["configs"].append(dict(
            label=L, n_max=c["n_max"], base_div=c["base_div"], ckpt=c["ckpt"], chunk=c["chunk"],
            ckpt_info=c["info"], zeroshot_is_same_model=c["zs_same"],
            tokens=stats3(tok), points=stats3(c["npts"]),
            bits_per_point=BITS_PER_TOKEN * float(tok.sum()) / float(np.sum(c["npts"])),
            points_per_leaf=dict(mean=float(lc.mean()), median=float(np.median(lc)), max=int(lc.max()),
                                 frac_le_16=float((lc <= 16).mean())),
            usage_bits=dict(zip(("morph", "amp"), c["usage"].bits())),
            zeroshot_usage_bits=dict(zip(("morph", "amp"), (c["usage"] if c["zs_same"] else c["zs_usage"]).bits())),
            tiled_grid_per_item=[list(g) for g in c["grid"]], tiled_tokens=stats3(c["tiled_used"]),
            tiled_bits_per_point=BITS_PER_TOKEN * float(np.sum(c["tiled_used"])) / float(np.sum(c["npts"])),
            relL1={m: acc.pooled(L, m, fields) for m in METHODS},
            relL1_per_item={m: acc.per_item(L, m, fields, n) for m in METHODS if acc.pooled(L, m, fields)}))
    S["single_grid"] = dict(tokens=stats3(sg_used),
                            relL1=dict(phaedra=acc.pooled("single_grid", "tiled", fields),
                                       interp_only=acc.pooled("single_grid", "tiled_interp", fields)),
                            relL1_per_item=dict(phaedra=acc.per_item("single_grid", "tiled", fields, n),
                                                interp_only=acc.per_item("single_grid", "tiled_interp", fields, n)))
    return S


def flatten_render(render):
    flat = {}
    for L, d in render.items():
        for key, v in d.items():
            flat[f"{L}|{key}"] = np.asarray(v)
    return flat


def unflatten_render(npz):
    render = defaultdict(dict)
    for name in npz.files:
        L, key = name.split("|", 1)
        v = npz[name]
        render[L][key] = v.item() if v.ndim == 0 else v
    return render


def print_summary(S):
    fields = S["meta"]["fields"]
    print(f"\n== CEU Cone patch sweep: {len(S['meta']['items'])} test items {S['meta']['items']}, "
          f"{S['meta']['points_per_item']:,.0f} points/item, {BITS_PER_TOKEN} bits/token  (rel-L1 %, pooled)")
    print(f"   tokens and bits are PER FIELD ({TOK_UNIT}, {BIT_UNIT}): the {len(fields)} fields are tokenized "
          f"independently; 2D Phaedra = {TOKENS_PER_GRID:,} tokens per field per grid")
    hdr = f"{'config':>8s} {'tok/item/field':>14s} {'[min, max]':>16s} {'bits/pt/field':>13s} {'pts/leaf':>8s} | " + \
          " ".join(f"{m:>12s}" for m in METHODS) + f" {'tiled tok/item/field':>20s} {'usage m/a':>11s}"
    print(hdr)
    for c in S["configs"]:
        t = c["tokens"]
        flag = "*" if c["ckpt_info"]["partial"] else " "
        rng = "[{:,.0f}, {:,.0f}]".format(t["min"], t["max"])
        row = f"{c['label'] + flag:>8s} {t['mean']:14,.0f} {rng:>16s} " \
              f"{c['bits_per_point']:13.3f} {c['points_per_leaf']['mean']:8.1f} | " + \
              " ".join(f"{(c['relL1'][m] or {}).get('mean', float('nan')):12.3f}" for m in METHODS) + \
              f" {c['tiled_tokens']['mean']:20,.0f} {c['usage_bits']['morph']:5.2f}/{c['usage_bits']['amp']:5.2f}"
        print(row)
    sg = S["single_grid"]
    print(f"{'1 grid':>8s} {sg['tokens']['mean']:14,.0f} {'':16s} {'':13s} {'':8s} | " + " " * 52 +
          f"{sg['relL1']['phaedra']['mean']:12.3f} {sg['relL1']['interp_only']['mean']:12.3f}")
    print("   gnn_cont, leaf_mean, tiled_interp are unquantized references (no bit rate; listed at the tokens of the "
          "matching quantized method)")
    for m in METHODS:
        print(f"\n   {M_LABEL[m]}: per field")
        print(f"   {'config':>8s} " + "".join(f"{f:>9s}" for f in fields) + f"{'mean':>9s}")
        for c in S["configs"]:
            r = c["relL1"][m]
            if r:
                print(f"   {c['label']:>8s} " + "".join(f"{r[f]:9.3f}" for f in fields) + f"{r['mean']:9.3f}")
    if any(c["ckpt_info"]["partial"] for c in S["configs"]):
        print("\n   * intermediate checkpoint: " + ", ".join(
            f"{c['label']} step {c['ckpt_info']['step']}/{c['ckpt_info']['total_steps']}"
            for c in S["configs"] if c["ckpt_info"]["partial"]))
    sn = slots_note(S["configs"])
    if sn:
        print(f"\n   note: {sn}")
    for s in S["skipped"]:
        print(f"   skipped {s['label']}: {s['reason']}")


# ----------------------------------------------------------------------------- figures
def _label(c):
    return f"{c['n_max']}" + ("*" if c["ckpt_info"]["partial"] else "")


def _nice_ticks(ax, axis, lo, hi, cands, fmt):
    t = [v for v in cands if lo <= v <= hi]
    if len(t) >= 2:
        getattr(ax, f"set_{axis}ticks")(t)
        getattr(ax, f"set_{axis}ticklabels")([fmt(v) for v in t])
        getattr(ax, f"{axis}axis").set_minor_formatter(NullFormatter())


def _tok_fmt(v):
    return f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"


def plot_rd(S, out):
    fields = S["meta"]["fields"]
    panels = ["mean"] + fields
    cf = sorted(S["configs"], key=lambda c: c["n_max"])
    ppi = S["meta"]["points_per_item"]
    sg = S["single_grid"]
    foot = [f"Tokens and bits are per field: the {len(fields)} fields ({', '.join(fields)}) are tokenized independently, "
            f"and 2D Phaedra likewise spends {TOKENS_PER_GRID:,} tokens per field per 128² grid.",
            f"The {BIT_UNIT} axis (top, {BITS_PER_TOKEN} bits/token) applies only to the solid (quantized) lines; "
            "dotted/dashed lines are unquantized references with no bit rate, drawn at the tokens of the matching "
            "quantized curve."]
    sn = slots_note(cf)
    if sn:
        foot.append(f"Training budget differs: {sn}.")
    foot_in = 0.19 * len(foot) + 0.1              # footnote block height (inches), added below the legend
    if len(fields) == 4:                          # big mean panel + 2x2 per-field panels
        H0 = 10.5
        fig = plt.figure(figsize=(19, H0 + foot_in))
        gs = fig.add_gridspec(2, 4, wspace=0.28, hspace=0.42)
        axs = [fig.add_subplot(gs[:, :2])] + [fig.add_subplot(gs[r, c]) for r in (0, 1) for c in (2, 3)]
    else:
        H0 = 5.5
        fig, axs = plt.subplots(1, len(panels), figsize=(4.9 * len(panels), H0 + foot_in), squeeze=False)
        axs = list(axs[0])
    H = H0 + foot_in
    fb = foot_in / H                              # the same block as a figure fraction
    x = np.array([c["tokens"]["mean"] for c in cf])
    xs_all = list(x) + [sg["tokens"]["mean"]] + [c["tiled_tokens"]["mean"] for c in cf]
    # x.min() * 0.5: room for the smallest config's "n=..." label (drawn left of its point)
    # inside the axes, clear of the y tick labels
    lo, hi = min(min(xs_all) * 0.75, x.min() * 0.5, 700), max(max(xs_all) * 1.35, 25000)
    for ax, key in zip(axs, panels):
        big = key == "mean" and len(axs) == 5

        def y(m):
            return np.array([(c["relL1"][m] or {}).get(key, np.nan) for c in cf])

        # tiled: one point per distinct (actual tokens, error), plus the single grid
        def tiled_curve(m, sgm):
            d = {round(c["tiled_tokens"]["mean"], 3): c["relL1"][m][key] for c in cf}
            d.setdefault(round(sg["tokens"]["mean"], 3), sg["relL1"][sgm][key])
            tx = np.array(sorted(d))
            return tx, np.array([d[t] for t in tx])

        ys_all = []
        tx, ty = tiled_curve("tiled_interp", "interp_only")
        ax.plot(tx, ty, ls=":", lw=1.5, color=C_TILE, alpha=0.8, zorder=2)
        ys_all += list(ty)
        tx, ty = tiled_curve("tiled", "phaedra")
        ax.plot(tx, ty, ls="-", lw=2, marker="^", ms=8, color=C_TILE, zorder=3)
        ys_all += list(ty)
        ax.plot(x, y("leaf_mean"), ls="--", lw=1.5, marker="D", ms=6, color=C_REF, zorder=3)
        ys_all += list(y("leaf_mean"))
        if any(c["relL1"]["zeroshot"] for c in cf):
            ax.plot(x, y("zeroshot"), ls="-", lw=2, marker="s", ms=8, color=C_ZS, zorder=4)
            ys_all += list(y("zeroshot"))
        ax.plot(x, y("gnn_cont"), ls=":", lw=1.5, marker="o", ms=8, mfc="white", color=C_GNN, zorder=4)
        ax.plot(x, y("gnn_quant"), ls="-", lw=2, marker="o", ms=8, color=C_GNN, zorder=5)
        ys_all += list(y("gnn_quant")) + list(y("gnn_cont"))
        for c, xi, yi in zip(cf, x, y("gnn_quant")):
            ax.annotate(f"n={_label(c)}", (xi, yi), xytext=(-5, -5), textcoords="offset points",
                        fontsize=10 if big else 8, color="#0b0b0b", ha="right", va="top")
        sgx, sgy = sg["tokens"]["mean"], sg["relL1"]["phaedra"][key]
        ax.scatter([sgx], [sgy], marker="*", s=300 if big else 220, color=C_TILE, edgecolor="#0b0b0b", lw=0.8, zorder=6)
        ax.annotate(f"single 128² grid, {sgx:,.0f} tok/field", (sgx, sgy), xytext=(9, 2), textcoords="offset points",
                    fontsize=10 if big else 8, color="#0b0b0b", va="bottom")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ys = np.array([v for v in ys_all if np.isfinite(v) and v > 0])
        ylo, yhi = ys.min() / 1.3, ys.max() * 1.3
        ax.set_ylim(ylo, yhi)
        _nice_ticks(ax, "x", lo, hi, [500, 1000, 2000, 5000, 10000, 20000, 50000], _tok_fmt)
        _nice_ticks(ax, "y", ylo, yhi, [0.1, 0.2, 0.3, 0.5, 1, 2, 3, 5, 10, 20, 30, 50, 100], lambda v: f"{v:g}")
        ax.set_xlabel(f"{TOK_UNIT} (mean over items)", fontsize=11 if big else 9)
        ax.set_ylabel("rel-L1 %  (pooled over items)" if key == "mean" else "rel-L1 %", fontsize=11 if big else 9)
        ax.set_title("mean over fields" if key == "mean" else key, fontsize=14 if big else 12)
        ax.grid(True, which="major", lw=0.6, alpha=0.3)
        ax.grid(True, which="minor", lw=0.4, alpha=0.12)
        sec = ax.secondary_xaxis("top", functions=(lambda t: BITS_PER_TOKEN * np.asarray(t) / ppi,
                                                   lambda b: np.asarray(b) * ppi / BITS_PER_TOKEN))
        blo, bhi = BITS_PER_TOKEN * lo / ppi, BITS_PER_TOKEN * hi / ppi
        _nice_ticks(sec, "x", blo, bhi, [0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10], lambda v: f"{v:g}")
        sec.set_xlabel(f"{BIT_UNIT}  (solid lines only)", fontsize=10 if big else 8)
    handles = [Line2D([], [], color=C_GNN, lw=2, marker="o", ms=8, label="GNN trained at each n_max (quantized)"),
               Line2D([], [], color=C_GNN, lw=1.5, ls=":", marker="o", mfc="white", ms=8,
                      label="same, FSQ rounding bypassed (unquantized reference)"),
               Line2D([], [], color=C_ZS, lw=2, marker="s", ms=8, label="n16 model zero-shot at larger leaves (quantized)"),
               Line2D([], [], color=C_REF, lw=1.5, ls="--", marker="D", ms=6, label="leaf mean (exact floats; reference)"),
               Line2D([], [], color=C_TILE, lw=2, marker="^", ms=8,
                      label="tiled 128² grids -> 2D Phaedra (quantized, at tokens used)"),
               Line2D([], [], color=C_TILE, lw=1.5, ls=":",
                      label="tiled interpolation only (no tokenizer; drawn at tiled tokens)"),
               Line2D([], [], color=C_TILE, lw=0, marker="*", ms=14, mec="#0b0b0b",
                      label="single 128² grid -> 2D Phaedra (1,024 tok/field)")]
    fig.text(0.5, 0.06 / H, "\n".join(foot), ha="center", va="bottom", fontsize=9.5, color="#3a3a38", linespacing=1.4)
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=9.5, frameon=False, bbox_to_anchor=(0.5, fb))
    part = [c for c in cf if c["ckpt_info"]["partial"]]
    note = ("\n* intermediate checkpoint: " + ", ".join(
        f"n={c['n_max']} step {c['ckpt_info']['step']}/{c['ckpt_info']['total_steps']}" for c in part)) if part else ""
    fig.suptitle(f"CEU Cone: patch-size sweep of the quantized patch GNN tokenizer, {len(S['meta']['items'])} test items, "
                 f"{ppi:,.0f} points/item, {BITS_PER_TOKEN} bits/token (GNN and 2D Phaedra share the quantizer); "
                 "tokens and bits per field" + note, fontsize=12)
    top = 0.86 if part else 0.89                  # fractions of the original H0 layout, kept in inches
    fig.subplots_adjust(left=0.05, right=0.985, top=1 - (1 - top) * H0 / H, bottom=0.14 * H0 / H + fb)
    fig.savefig(out / "cone_patch_sweep_rd.png", dpi=120)
    plt.close(fig)


def in_cone_body(xy, tol=1e-4):
    """The solid body: triangle with apex (-0.5, 0) and base x = 0.5, |y| <= 0.5 (mesh nodes
    sit on its walls, none inside; checked on test items 0, 91, 303, 639)."""
    x, y = xy[:, 0], xy[:, 1]
    return (x < 0.5 - tol) & (np.abs(y) < 0.5 * (x + 0.5) - tol)


def mesh_triangulation(pts):
    """Delaunay of the mesh nodes minus the triangles Delaunay puts inside the body (which
    would otherwise paint an interpolated flow field across the solid)."""
    x, y = pts[:, 0].astype(np.float64), pts[:, 1].astype(np.float64)
    T = mtri.Triangulation(x, y).triangles
    cen = np.stack([x, y], 1)[T].mean(1)
    keep = ~in_cone_body(cen)
    return x, y, T[keep], cen[keep]


def _leaf_segments(center, half, w):
    sel = (np.abs(center[:, 0] - (w[0] + w[1]) / 2) <= half + (w[1] - w[0]) / 2) & \
          (np.abs(center[:, 1] - (w[2] + w[3]) / 2) <= half + (w[3] - w[2]) / 2)
    c, h = center[sel].astype(np.float64), half[sel].astype(np.float64)[:, None]
    ll, lr, ur, ul = c + h * [-1, -1], c + h * [1, -1], c + h * [1, 1], c + h * [-1, 1]
    return np.concatenate([np.stack([a, b], 1) for a, b in ((ll, lr), (lr, ur), (ur, ul), (ul, ll))])


def plot_visual(S, render, out, overlay=None):
    T = render["_truth"]
    pts, v = T["points"], T["truth"].astype(np.float64)
    field, item = str(T["field"]), int(T["item"])
    cf = [c for c in sorted(S["configs"], key=lambda c: c["n_max"]) if c["label"] in render]
    k = S["meta"]["items"].index(item)
    x, y, tris, cen = mesh_triangulation(pts)
    wtri = {}
    for wn, w in WINDOWS:
        m = w[1] - w[0]
        sel = (cen[:, 0] > w[0] - 0.02 * m) & (cen[:, 0] < w[1] + 0.02 * m) & \
              (cen[:, 1] > w[2] - 0.02 * m) & (cen[:, 1] < w[3] + 0.02 * m)
        wtri[wn] = mtri.Triangulation(x, y, triangles=tris[sel])
    inwin = {wn: (pts[:, 0] >= w[0]) & (pts[:, 0] <= w[1]) & (pts[:, 1] >= w[2]) & (pts[:, 1] <= w[3])
             for wn, w in WINDOWS}
    err = {c["label"]: np.abs(render[c["label"]]["recon"].astype(np.float64) - v) for c in cf}
    anyw = np.logical_or.reduce(list(inwin.values()))
    emax = max(float(np.percentile(e[anyw], 99.5)) for e in err.values())
    efloor = emax / 1e3
    enorm = LogNorm(vmin=efloor, vmax=emax)
    # value limits per window (truth points inside it), shared by every config in that row
    vlim = {wn: np.percentile(v[inwin[wn]], [0.5, 99.5]) for wn, _ in WINDOWS}
    if overlay is None:                           # the two largest leaves: legible outlines
        overlay = [c["label"] for c in cf][-2:][::-1]
    overlay = [L for L in overlay if L in render][:2]
    ov_col = [C_GNN, C_ZS]

    ncol = 1 + len(cf)
    fig, axs = plt.subplots(2 * len(WINDOWS), ncol, figsize=(3.3 * ncol + 1.2, 2.55 * 2 * len(WINDOWS) + 0.8),
                            squeeze=False, layout="constrained")
    kw = dict(shading="gouraud", rasterized=True)
    for wi, (wn, w) in enumerate(WINDOWS):
        rf, re = 2 * wi, 2 * wi + 1
        tri = wtri[wn]
        vmin, vmax = vlim[wn]
        imf = axs[rf, 0].tripcolor(tri, v, cmap="RdBu_r", vmin=vmin, vmax=vmax, **kw)
        axs[rf, 0].set_title(f"[{wn}] truth ({field})\ntest item {item}, {len(v):,} points", fontsize=9)
        axs[re, 0].tripcolor(tri, v, cmap=PALE, vmin=vmin, vmax=vmax, **kw)
        for L, col, lw, z in zip(overlay, ov_col, (1.1, 0.55), (4, 3)):
            d = render[L]
            axs[re, 0].add_collection(LineCollection(_leaf_segments(d["center"], d["half"], w), colors=col,
                                                     linewidths=lw, zorder=z))
        cmap_n = {c["label"]: c["n_max"] for c in cf}
        axs[re, 0].set_title("leaves: " + ", ".join(f"n_max {cmap_n[L]} ({'blue' if j == 0 else 'orange'})"
                                                   for j, L in enumerate(overlay)), fontsize=9)
        for j, c in enumerate(cf, start=1):
            L = c["label"]
            rec = render[L]["recon"].astype(np.float64)
            ntok = c["tokens"]["per_item"][k]
            e_item = c["relL1_per_item"]["gnn_quant"][field][k]
            iw = inwin[wn]
            e_win = 100 * err[L][iw].sum() / np.abs(v[iw]).sum()
            axs[rf, j].tripcolor(tri, rec, cmap="RdBu_r", vmin=vmin, vmax=vmax, **kw)
            axs[rf, j].set_title(f"n_max {_label(c)} | {ntok:,.0f} tokens/field\nrel-L1 {e_item:.2f}% (whole item)",
                                 fontsize=9)
            ime = axs[re, j].tripcolor(tri, np.maximum(err[L], efloor), cmap="magma", norm=enorm, **kw)
            axs[re, j].set_title(f"|err| n_max {_label(c)}, rel-L1 {e_win:.2f}% in window", fontsize=9)
        for r_ in (rf, re):
            for a in axs[r_]:
                a.set_xlim(w[0], w[1]); a.set_ylim(w[2], w[3]); a.set_aspect("equal")
                a.set_xticks([]); a.set_yticks([])
                a.set_facecolor("#9a9a96")          # the solid body (no mesh) shows as flat gray
        fig.colorbar(imf, ax=axs[rf, :].tolist(), fraction=0.012, pad=0.005, extend="both",
                     label=f"{field} ({wn} window)")
        cb = fig.colorbar(ime, ax=axs[re, :].tolist(), fraction=0.012, pad=0.005, extend="both")
        cb.set_label(f"|err| {field} (shared, log)\n< {efloor:.1e} clipped to floor", fontsize=9)
    part = [c for c in cf if c["ckpt_info"]["partial"]]
    note = ("\n* intermediate checkpoint: " + ", ".join(
        f"n={c['n_max']} step {c['ckpt_info']['step']}/{c['ckpt_info']['total_steps']}" for c in part)) if part else ""
    fig.suptitle(f"CEU Cone: quantized patch GNN tokenizer at each leaf size (one model trained per n_max), {field} on "
                 f"test item {item}. Value limits per window (0.5-99.5 percentile of the truth in it); one |err| scale "
                 f"for all configs and both windows; gray = solid body{note}", fontsize=12)
    fig.savefig(out / "cone_patch_sweep_visual.png", dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Patch-size sweep of the quantized patch GNN tokenizer on CEU Cone "
                                             "(rate-distortion, ~1k to ~20k tokens per item per field).")
    ap.add_argument("--configs", nargs="+", type=parse_config, default=[],
                    help="LABEL::CKPT::NMAX::BASEDIV, one per trained patch size")
    ap.add_argument("--zeroshot-ckpt", help="n_max-16 model applied unchanged at every config's leaves")
    ap.add_argument("--n-items", type=int, default=8, help="np.linspace(0, 639, n).round() test items")
    ap.add_argument("--fields", nargs="+", default=None, help="default: all four (p rho v1 v2)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--pairs-per-forward", type=float, default=4e6,
                    help="dense encoder memory: chunk = max(16, pairs // n_max^2) patches per forward")
    ap.add_argument("--render-field", default="rho")
    ap.add_argument("--leaf-overlay", nargs="*", default=None, help="config labels whose leaves to outline (max 2)")
    ap.add_argument("--replot", action="store_true", help="redraw the figures from --out's json + npz only")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.replot:
        S = json.loads((out / "cone_patch_sweep.json").read_text())
        backfill_train_meta(S)                     # jsons written before train_batch was recorded
    else:
        if not args.configs:
            ap.error("--configs is required (unless --replot)")
        dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if dev.type == "cuda":
            log.info("device %s (%s)", dev, torch.cuda.get_device_name(dev))
        S = evaluate(args, dev, out)
    print_summary(S)
    plot_rd(S, out)
    npz = out / "cone_patch_sweep_render.npz"
    if npz.exists():
        with np.load(npz, allow_pickle=False) as z:
            render = unflatten_render(z)
        plot_visual(S, render, out, overlay=args.leaf_overlay)
    print("wrote", out)


if __name__ == "__main__":
    main()
