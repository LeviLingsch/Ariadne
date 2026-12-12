#!/usr/bin/env python
"""Implicit-neural-representation (INR) compression baselines against Ariadne (3 Nov 2026; renders/inr_baseline).

An INR codec stores each sample as the weights of a small network fitted to it. The held-out dataset of each data type
(alc2d_sin, well_mhd64, hea2d_lsin, shift_pump, drivaerml_vol) plus, on request, seven training datasets (INDIST), each
with a fixed set of evenly spaced test items, the same for every method: the four-setting table's subsets
(scripts/joint/code_opt_eval.py, rate_distortion.py), 32 items for grids and 2D meshes, 16 for surfaces and volumes.
Metric: eval_joint.py's relative L1 in physical units, sum |pred - true| / sum |true| per field pooled over the items,
then the mean over the fields. Rate: stored bits per point and field (bits per item / (points x valid fields));
coordinates are never counted (every decoder here needs them), shared models (Ariadne's decoder, the meta-INR's base
network) neither.

ariadne (GPU)  Ariadne at each rate level. Point sets: leaves of n_max points; leaves AND PoU pairs are built live for
               every n_max (nmax_sweep_eval.py's builders, after check_dataset() has shown them bit-identical to the
               stored caches), so the geometry cost of a new sample is measured. Grids: their trained blocks (4x4, 2^3)
               plus 8x8 (2D) / 4^3 (3D) blocks. Every item is evaluated exactly as eval_joint.py evaluates it; only
               Evaluator.run is replaced, to time the encoder (model.tokens) and the decoder (model.decode_ctx)
               separately (CUDA-synchronised), and the CPU geometry steps are timed by wrapping eval_joint's helpers.
               One untimed warm-up item per (dataset, rate). --tag pre / ft (any checkpoint, e.g. the per-dataset
               fine-tunes of renders/compression_finetune). --norm sample: per-sample normalization (SampleNorm, the
               normalization test's arm C on every data type; 64 bits of side information per field counted); a
               checkpoint that carries per-item constants (arm C / D) uses them. -> <out>/ariadne/<tag>/<dataset>/
               <rate>.jsonl (+ .npz code histograms for the entropy-coded rate).
siren (GPU)    COIN (Dupont et al. 2021): per item one SIREN (Sitzmann et al. 2020; sine MLP) from the coordinates,
               mapped per axis from the item's bounding box onto [-1, 1] (opt-in: coords=quantile, a per-axis
               piecewise-linear warp through `knots` empirical quantiles, stored in fp32), to all fields (z-scored with
               the manifest constants, no value transform). Loss 'l1m' = the item's own relative L1 (the metric) or
               'mse'. Adam, warm-up + cosine decay, a separate fit per step budget (the accuracy-vs-encoding-time
               sweep), --batch-points random points per step (<= 0: all); lr x min(1, lr_wref / width) (lr_wref=-1:
               the item's width at the dataset's main rate). Rate matching: per item and rate level, the largest width
               (at `depth` sine layers) whose stored bits do not exceed Ariadne's bits for that item (tokens x valid
               fields x 23; the leaf counts come from the same leaf builder, model independent). Stored formats
               (scored after the fit): fp32 (reference), fp16 (COIN), fp16f (fp16 with the first layer in fp32),
               int8 (8-bit affine per tensor, fp32 ranges), int8m (int8 with the first layer and the biases in fp16);
               qat > 0 adds that fraction of quantization-aware steps (straight-through), scored as '<format>qat'.
               Items of equal width are fitted as one batched network (independent per item: Adam is elementwise);
               single-item times come from --group 1 runs (the timing tag). Configs: --configs 'name:key=v,...;...'.
               -> <out>/siren/<tag>/<config>/<dataset>/<rate>.jsonl (+ weights/ with --save-weights)
meta (GPU)     COIN++ / functa (Dupont et al. 2022): one shared SIREN base network with shift modulations generated
               linearly from a k-dimensional latent per patch; Meta-SGD MAML (Finn et al. 2017; Li et al. 2017), --inner
               steps from z = 0 with learned per-dimension step sizes; a loss-spike guard skips outer steps whose loss
               exceeds --spike x its running average; --qnoise b trains with uniform noise of a b-bit latent quantizer.
               Meta-trained on the dataset's CALIB split (the only non-test data of a held-out set: few-shot, like
               Ariadne's fine-tune), --val-frac of the calib items held out (best-validation checkpoint kept).
               Patches: grid blocks (--patch cells per side) or, on point sets, the octree leaves of capacity --patch
               points (Ariadne's leaf builder; disjoint, no blending). Encoding a test item: the meta-learned steps,
               then --extra Adam steps on the latents (--qaware: through the --main-bits quantizer, straight-through),
               best iterate per patch kept. Storage: uniform scalar quantization per latent dimension, b bits, ranges
               fitted on calib latents (shared, MSE-optimal quantiles; --ranges item: per item, stored).
               -> <out>/meta/<tag>/<dataset>/k<k>/{model.pt,train.jsonl,ranges.pt,eval.jsonl,hist_*.npy}
report         everything above (+ the four-setting table's optimized tokens on the same items, re-timed on an RTX
               4090 in <out>/code_opt_timing) -> <render>/summary.json, rd_<dataset>.{pdf,png} (error against bits per
               point and field), enctime_<dataset>.{pdf,png} (error against encoding time per sample, at Ariadne's
               main rate), rd_all / enctime_all (held out), rd_indist / enctime_indist (training sets),
               table_main.md, table_timing.md, table_results.md. With <out>/code_opt_ft (optimized tokens of the
               per-dataset fine-tuned model at several budgets, scripts/joint/inr_codeopt.sbatch): every codec on
               those runs' items -> table_opt_ft.md, enctime_opt_ft.{pdf,png}.

  python scripts/joint/inr_baseline.py ariadne --ckpt $CK --tag pre --datasets shift_pump --out $ROOT
  python scripts/joint/inr_baseline.py siren --datasets shift_pump --rates n8,n16,n32,n64,n128 --out $ROOT --tag main \\
      --configs 'fp16:depth=5,lr=1e-3,loss=l1m,lr_wref=190' --batch-points 65536 --group 1
  python scripts/joint/inr_baseline.py meta --datasets shift_pump --k 16,32,64 --patch 128 --out $ROOT --tag main
  python scripts/joint/inr_baseline.py report --out $ROOT --render renders/inr_baseline
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import socket
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
HELDOUT = ("alc2d_sin", "well_mhd64", "hea2d_lsin", "shift_pump", "drivaerml_vol")
AUTO_ITEMS = {"grid2d": 32, "grid3d": 32, "mesh2d": 32, "surface3d": 16, "volume3d": 16}
MAIN_RATE = {"grid2d": "blk4", "grid3d": "blk2", "mesh2d": "n32", "surface3d": "n32", "volume3d": "n32"}
ARIADNE_RATES = {"grid2d": "blk4,blk8", "grid3d": "blk2,blk4", "mesh2d": "n8,n16,n24,n32,n48,n64,n128",
                 "surface3d": "n8,n16,n24,n32,n48,n64,n128", "volume3d": "n8,n16,n24,n32,n48,n64,n128"}
TRAINED = {"blk4": "grid2d", "blk2": "grid3d", "n16": None, "n32": None, "n64": None}   # leaf sizes seen in training
TOKEN_BITS = 23.0
CODE_OPT = Path("/path/to/scratch/ariadne/code_opt/final")
CODE_OPT_FT = (("sweep", "1 sweep"), ("sweep3", "3 sweeps"), ("a50", "50 annealing steps"),
               ("a200s", "200 annealing steps + 1 sweep"))     # <out>/code_opt_ft/<variant> (inr_codeopt.sbatch)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_module(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def md5_self():
    return hashlib.md5(Path(__file__).read_bytes()).hexdigest()


def select(n_all, max_items):
    """eval_joint.py --max-items: evenly spaced test items (code_opt_eval.select)."""
    if max_items and max_items < n_all:
        return np.unique(np.linspace(0, n_all - 1, max_items).round().astype(int)).tolist()
    return list(range(n_all))


def gpu_name():
    import torch
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


def sync():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def run_meta(job_kind):
    return dict(gpu=gpu_name(), host=socket.gethostname(), job=os.environ.get("SLURM_JOB_ID"),
                script=f"scripts/joint/inr_baseline.py (md5 {md5_self()})", kind=job_kind,
                created=time.strftime("%Y-%m-%dT%H:%M:%S"))


def items_for(ds, typ, split, a):
    if getattr(a, "items", None):
        return [int(x) for x in a.items.split(",")]
    mx = AUTO_ITEMS[typ] if a.max_items == "auto" else int(a.max_items)
    return select(ds.n_items(split), mx)


def done_items(path, key=lambda r: r["item"]):
    out = set()
    if Path(path).exists():
        for line in Path(path).read_text().splitlines():
            if line.strip():
                out.add(key(json.loads(line)))
    return out


def append_jsonl(path, row):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


# Test items left out of every codec's numbers in the report (not in the fits, whose resume reads the same files):
# PDEBench CNS item 2469 (member 224, t 10), a low-amplitude sample (0.4 % of the dataset's total |truth|) on which
# Ariadne's reconstruction collapses (6.5 % pre-trained, 11.9 % fine-tuned, vs <= 1.1 % on every other item; SIREN
# 0.97 %). User request 5 Nov 2026; the pooled errors of every codec move by <= 2 % without it.
EXCLUDE_ITEMS = {"pdebench_cns2d": (2469,)}
_REPORT = False


def read_jsonl(path):
    p = Path(path)
    rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []
    if _REPORT:
        rows = [r for r in rows if r.get("item") not in EXCLUDE_ITEMS.get(r.get("dataset"), ())]
    return rows


# ──────────────────────────────────────────────────────────────────────────────
# items, rates
# ──────────────────────────────────────────────────────────────────────────────
def open_dataset(name, root):
    from ariadne.joint.format import JointDataset
    from ariadne.joint.registry import load_registry
    from ariadne.joint.transforms import FieldCodec
    reg = load_registry()
    ds = JointDataset(name, root=root)
    # the INRs fit z-scores (the manifest's normalisation constants, calib statistics on held-out sets) with no value
    # transform: none is selected on a held-out set anyway (eval_joint's legacy rule), and on a training set the
    # metric-matched loss then equals the relative L1 exactly
    codec = FieldCodec.from_dataset(ds, threshold=float("inf"))
    return ds, codec, reg[name]["type"]


def load_item(ds, codec, split, i):
    """-> dict(pts (N, d) f64 stored coordinates (grids: cell centres (index + 0.5) / G), x (N, F) f64 physical values,
    y (N, F) f32 normalised values, valid (F,) bool, member, time)."""
    it = ds.item(split, i)
    if ds.kind == "grid":
        G = [int(g) for g in ds.grid_shape]
        axes = [(np.arange(g, dtype=np.float64) + 0.5) / max(G) for g in G]
        pts = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, len(G))
        x = np.asarray(it["values"], np.float64).reshape(len(ds.fields), -1).T
    else:
        pts = np.asarray(ds.geometry(split, i).points, np.float64)
        x = np.asarray(it["values"], np.float64)
    y = codec.forward_fields(ds.fields, x, axis=1)
    return dict(pts=pts, x=x, y=np.ascontiguousarray(y, np.float32), valid=np.asarray(it["valid"], bool),
                member=int(it["member"]), time=int(it["time"]))


def rate_file(r):
    """File name of a rate level ('blk4*0.25' -> 'blk4x0.25')."""
    return str(r).replace("*", "x")


def parse_rung(r):
    """'n32' | 'blk4' | '<base>*<mult>' -> (base, mult)."""
    base, _, m = str(r).partition("*")
    return base, (float(m) if m else 1.0)


class LeafCounter:
    """Ariadne's tokens per field of an item at a rate level (model independent): grid blocks, or the number of leaves
    of the octree / quadtree at n_max (the shards' cache when stored, else the live builder of nmax_sweep_eval.py)."""

    def __init__(self, ds):
        self.ds, self.memo = ds, {}
        self.NS = load_module("nmax_sweep_eval", HERE / "nmax_sweep_eval.py")

    def __call__(self, split, i, base):
        ds = self.ds
        if base.startswith("blk"):
            p = int(base[3:])
            return int(np.prod([int(g) // p for g in ds.grid_shape]))
        n = int(base[1:])
        gid = ds._geom_file(split, i)[2]
        key = (split, gid, n)
        if key not in self.memo:
            try:
                self.memo[key] = ds.cache(split, i, n, 0).n_leaves
            except KeyError:
                self.memo[key] = self.NS.live_leaf_cache(ds, ds.geometry(split, i).points, n).n_leaves
        return self.memo[key]

    def bits(self, split, i, rung, n_valid):
        base, mult = parse_rung(rung)
        return mult * self(split, i, base) * n_valid * TOKEN_BITS


def field_rules(name, fields):
    """Per field 'clipped' (winsorized 0.1 / 99.9 % moments) or 'standard' (mean / std): the registry's statistics rule,
    as scripts/joint/item_norm_tables.py reads it."""
    from ariadne.joint.registry import load_registry
    st = load_registry()[name].get("stats") or {}
    per = st.get("per_field") or {}
    return {f: ("clipped" if per.get(f, st.get("norm")) == "clipped" else "standard") for f in fields}


class SampleNorm:
    """Per-sample normalization, arm C of the normalization test (renders/normalization_test), on any data type: every
    (item, field) is normalized by its own statistics (the field's per-dataset rule, ariadne/joint/item_norm.
    robust_stats), the scale floored at floor_frac x the per-dataset scale (arm A's). The kind per field follows the
    checkpoint's transform rule (asinh:32 where |z|max > 100) applied to the per-item |z|max of up to ref_items
    evenly spaced items of the reference split (calib on held-out sets, val on training sets; arm C used the training
    split). The constants travel as side information: center + scale in fp32 = 64 bits per valid field and item."""

    SIDE_BITS = 64

    def __init__(self, ds, base_codec, spec, ref_split, floor_frac=0.05, ref_items=64):
        self.ds, self.fields = ds, list(ds.fields)
        self.rules = field_rules(ds.name, self.fields)
        self.base = {f: (float(base_codec.records[f]["center"]), float(base_codec.records[f]["scale"]))
                     for f in self.fields}
        self.floor_frac = float(floor_frac)
        kind, kc = (spec or {}).get("rule", ["asinh", 32.0])
        thr = float((spec or {}).get("threshold", 100.0))
        zmax = {f: 0.0 for f in self.fields}
        items = select(ds.n_items(ref_split), ref_items)
        for i in items:
            it = ds.item(ref_split, i)
            for fi, f in enumerate(self.fields):
                if not it["valid"][fi]:
                    continue
                x = np.asarray(self.column(it, fi), np.float64)
                x = x[np.isfinite(x)]
                c, sc = self.constants(f, x)
                zmax[f] = max(zmax[f], float(max(abs(x.max() - c), abs(x.min() - c)) / sc))
        self.kind = {f: (kind, float(kc)) if zmax[f] > thr else ("none", None) for f in self.fields}
        self.zmax = zmax
        self.ref = dict(split=ref_split, items=len(items), threshold=thr, rule=[kind, kc], floor_frac=self.floor_frac,
                        rules=self.rules, kinds={f: k[0] for f, k in self.kind.items()}, zmax=zmax)

    def column(self, it, fi):
        v = it["values"]
        return v[fi] if self.ds.kind == "grid" else v[:, fi]

    def constants(self, f, x):
        from ariadne.joint.item_norm import robust_stats
        c, sd = robust_stats(x, self.rules[f])
        return c, max(sd, self.floor_frac * self.base[f][1])

    def codec(self, it):
        """A FieldCodec with this item's constants (JointDataset.item(...) dict)."""
        from ariadne.joint.transforms import FieldCodec
        recs = {}
        for fi, f in enumerate(self.fields):
            c, sc = self.constants(f, self.column(it, fi)) if it["valid"][fi] else self.base[f]
            k, kc = self.kind[f]
            recs[f] = dict(kind=k, c=kc, center=c, scale=sc, zmax=self.zmax[f], stats_split=self.ref["split"],
                           threshold=self.ref["threshold"])
        return FieldCodec(recs, dataset=self.ds.name)


# ──────────────────────────────────────────────────────────────────────────────
# Ariadne: eval_joint's evaluation with the encoder, decoder and geometry timed
# ──────────────────────────────────────────────────────────────────────────────
def cmd_ariadne(a):
    import torch
    from ariadne.joint.format import JointDataset, default_root
    from ariadne.joint.mixture import prepare
    from ariadne.joint.model import build_from_checkpoint
    from ariadne.joint.pou_cache import PouCache
    from ariadne.joint.transforms import FieldCodec
    from ariadne.joint.windows import KNN, OVERLAP, Grid2DBuilder, collate_windows, grid3d_builder
    from ariadne.model.mixed_precision import precision_mode
    ET = None
    if a.sp_protocol:      # opt-in (6 Nov 2026): the Supernode Perceiver baseline through eval_tokenset.py's hooks
        ET = load_module("eval_tokenset", HERE / "eval_tokenset.py")
        ET.STATE["protocol"] = a.sp_protocol
        ET.install()
        EJ = ET.EJ                                   # the eval_joint instance the hooks patch
    else:
        EJ = load_module("eval_joint", HERE / "eval_joint.py")
    NS = load_module("nmax_sweep_eval", HERE / "nmax_sweep_eval.py")
    LiveDS, LivePou = NS.make_classes(JointDataset, PouCache)
    LiveDS.workers = int(a.live_workers)

    class ForceLive(LiveDS):
        """Every n_max built live (leaves + PoU pairs), also where the shards store it: the geometry cost of a new
        sample. check_dataset() proves the live builders equal the stored caches before the evaluation."""

        def has_stored(self, split, i, n_max, phase=0):
            return False

    T = defaultdict(float)

    def timed(bucket, fn):
        def w(*args, **kw):
            t0 = time.perf_counter()
            r = fn(*args, **kw)
            T[bucket] += time.perf_counter() - t0
            return r
        return w

    class TimedPointItem(EJ.PointItem):
        def __init__(self, *args, **kw):
            t0 = time.perf_counter()
            super().__init__(*args, **kw)
            T["load"] += time.perf_counter() - t0

        def leaves(self, n_max, phase=0):
            t0 = time.perf_counter()
            l0, p0 = self.ds.t_leaves, self.ds.t_pairs
            r = super().leaves(n_max, phase)
            T["tree"] += self.ds.t_leaves - l0
            T["pairs"] += self.ds.t_pairs - p0
            T["tree_pairs_other"] += time.perf_counter() - t0 - (self.ds.t_leaves - l0) - (self.ds.t_pairs - p0)
            return r

    EJ.PointItem = TimedPointItem
    for nm in ("window_edges", "canonical", "leaves_geometry_cached", "finish"):
        setattr(EJ, nm, timed("windows", getattr(EJ, nm)))

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    if ET is not None:     # SP: TokenSetTokenizer with the context protocol set, bf16 as eval_tokenset / eval_joint
        model = EJ.build_from_checkpoint(ck, dev)
        precision = "bf16" if dev.type == "cuda" else "fp32"
        TSM = sys.modules["ariadne.joint.tokenset"]
    else:
        model = build_from_checkpoint(ck, dev)
        precision = ck["config"].get("precision", {}).get("precision", "bf16") if dev.type == "cuda" else "fp32"
        if model.phase != "B":
            raise SystemExit("phase-A checkpoint: the timed run() covers the context decoder only")

    def sp_encode(b):
        """SP: TokenSetTokenizer.reconstruct's encoder half, verbatim (leaf table, contexts, encoder + quantizer)."""
        lt = model.leaf_table(b, train=False)
        if model.eval_protocol == "G":
            ctx = TSM.Contexts.windows(b)
            tk = model.encode(b, lt, ctx)
            return dict(lt=lt, ctx=ctx, z=tk["z"], morph_idx=tk["morph_idx"], amp_idx=tk["amp_idx"])
        ctxs = TSM.protocol_w_contexts(b, lt, model.kw["w_points"], model.eval_types)
        L = int(b["leaf_win"].shape[0])
        Z = torch.zeros(L, int(model.kw["code_dim"]) + 1, device=lt["c"].device)
        mi = torch.zeros(L, dtype=torch.long, device=Z.device)
        ai = torch.zeros(L, dtype=torch.long, device=Z.device)
        enc_ctx, keep = ctxs["contexts"], ctxs["core"]
        tk = model.encode(b, lt, enc_ctx)
        Z[enc_ctx.leaf[keep]] = tk["z"][keep].float()
        mi[enc_ctx.leaf[keep]] = tk["morph_idx"][keep].long()
        ai[enc_ctx.leaf[keep]] = tk["amp_idx"][keep].long()
        return dict(lt=lt, ctx=enc_ctx, z=Z, morph_idx=mi, amp_idx=ai)

    def sp_decode(b, e):
        """SP: reconstruct's decoder half, verbatim."""
        if model.eval_protocol == "G":
            return model.decode(b, e["lt"], e["ctx"], e["z"])
        ctx = e["ctx"]
        out = torch.zeros(int(b["q_win"].shape[0]), device=e["z"].device)
        out[ctx.q] = model.decode(b, e["lt"], ctx, e["z"][ctx.leaf])
        return out

    class TimedEvaluator(EJ.Evaluator):
        block = None
        sample_norm = None                   # --norm sample: SampleNorm of the dataset (per-item constants)

        def eval_grid_item(self, ds, codec, split, i, acc, static_done, typ, agree_key=None, keep=None):
            if self.sample_norm is not None:
                t0 = time.perf_counter()
                codec = self.sample_norm.codec(ds.item(split, i))
                T["norm"] += time.perf_counter() - t0
            return super().eval_grid_item(ds, codec, split, i, acc, static_done, typ, agree_key=agree_key, keep=keep)

        def eval_point_item(self, ds, codec, pou, split, i, acc, agree_key=None, keep=None, n_max=None):
            if self.sample_norm is not None:
                t0 = time.perf_counter()
                codec = self.sample_norm.codec(ds.item(split, i))
                T["norm"] += time.perf_counter() - t0
            elif hasattr(codec, "for_item"):  # a checkpoint trained with per-item constants (finetune --norm sample)
                t0 = time.perf_counter()
                codec = codec.for_item(ds.item(split, i), split, field_axis=1)
                T["norm"] += time.perf_counter() - t0
            return super().eval_point_item(ds, codec, pou, split, i, acc, agree_key=agree_key, keep=keep,
                                           n_max=n_max)

        def grid_builder(self, ds):
            p = int(self.block or EJ.GRID_BLOCK[ds.dim])
            key = (ds.dim, tuple(ds.grid_shape), p)
            if key not in self._grid:
                if ds.dim == 2:
                    bld = Grid2DBuilder(ds.grid_shape, p, OVERLAP, KNN)
                else:
                    G = int(ds.grid_shape[0])
                    bld = grid3d_builder(ds.grid_shape, p, crop=G, rim=0, overlap=OVERLAP, knn=KNN, enc_hops=0)
                if not getattr(bld, "_timed", False):
                    bld.window = timed("windows", bld.window)
                    bld._timed = True
                self._grid[key] = ET._CtrBuilder(bld) if ET is not None else bld      # SP: windows carry leaf_ctr
            return self._grid[key]

        def run(self, windows, collect_tokens=True, agree_key=None):
            preds, toks = [], []
            L = len(windows[0]["leaf_logh"])
            per = max(1, self.max_batch_leaves // max(L, 1))
            for i in range(0, len(windows), per):
                sync()
                t0 = time.perf_counter()
                b = prepare(collate_windows(windows[i:i + per]), self.dev)
                sync()
                t1 = time.perf_counter()
                with torch.no_grad(), precision_mode(self._mode(), self.dev):
                    tk = sp_encode(b) if ET is not None else self.model.tokens(b, use_ctx=True)
                sync()
                t2 = time.perf_counter()
                with torch.no_grad(), precision_mode(self._mode(), self.dev):
                    if ET is not None:
                        out = sp_decode(b, tk)
                    else:
                        out, _ = self.model.decode_ctx(tk["z"], b, chunk=self.chunk)
                sync()
                t3 = time.perf_counter()
                T["prep"] += t1 - t0
                T["encode"] += t2 - t1
                T["decode"] += t3 - t2
                T["batches"] += 1
                T["leaves"] += int(tk["z"].shape[0])
                T["pairs_n"] += int(b["p_leaf"].shape[0])
                T["queries"] += int(b["n_q"])
                qw, lw = b["q_win"], b["leaf_win"]
                o64 = out.double()
                for w in range(int(b["n_win"])):
                    preds.append(o64[qw == w].cpu().numpy())
                    toks.append((tk["morph_idx"][lw == w].cpu().numpy(), tk["amp_idx"][lw == w].cpu().numpy()))
            return preds, toks

    ev = TimedEvaluator(model, dev, precision, n_max=32, chunk=a.chunk)
    root = a.joint_root or os.environ.get("JOINT_LOCAL") or str(default_root())
    out = Path(a.out) / "ariadne" / a.tag
    meta = run_meta("ariadne")
    ckinfo = dict(path=str(Path(a.ckpt).resolve()), step=int(ck["step"]), precision=precision)
    log(f"[ariadne] {a.ckpt} step {ck['step']} ({precision}); GPU {meta['gpu']} on {meta['host']}")
    for name in a.datasets.split(","):
        ds0, _, typ = open_dataset(name, root)
        ds = ForceLive(name, root=root) if ds0.kind == "points" else ds0
        codec = (FieldCodec.from_record(ck["config"]["transforms"][name])
                 if name in ck["config"].get("transforms", {}) else FieldCodec.from_dataset(ds))
        per_item = hasattr(codec, "for_item")          # a checkpoint trained with per-item constants (arm C / D)
        ev.sample_norm = None
        if a.norm == "sample":
            if per_item:
                raise SystemExit(f"{name}: the checkpoint already carries per-item constants; use --norm dataset")
            ref = "calib" if ds.n_items("calib") else "val"
            t0 = time.time()
            ev.sample_norm = SampleNorm(ds0, codec, ck["config"].get("transform_spec"), ref, a.floor_frac, a.ref_items)
            per_item = True
            log(f"[ariadne] {name}: per-sample normalization, kinds from {ev.sample_norm.ref['items']} {ref} items "
                f"({time.time() - t0:.0f} s): " + ", ".join(f"{f} {k[0]} (|z|max {ev.sample_norm.zmax[f]:.3g})"
                                                            for f, k in ev.sample_norm.kind.items()))
        pou = LivePou(ds, overlap=OVERLAP, strict=True) if ds.kind == "points" else None
        items = items_for(ds, typ, "test", a)
        rates = (a.rates or ARIADNE_RATES[typ]).split(",")
        if any(not r.startswith("blk" if ds.kind == "grid" else "n") for r in rates):
            raise SystemExit(f"{name}: rates {rates} do not fit a {ds.kind} dataset (grids: blk<p>, points: n<n_max>)")
        check = None
        if ds.kind == "points" and not a.no_verify:
            check = NS.check_dataset(name, root, a.verify_items, a.live_workers)
            log(f"[ariadne] check {name}: {'OK' if check['ok'] else 'FAILED'} (leaves n"
                f"{sorted(int(k) for k in check['leaves'])}, pairs n{sorted(int(k) for k in check['pairs'])}, items "
                f"{check['items']}, {check['seconds']} s) {'; '.join(check['bad'])}")
            if not check["ok"]:
                raise SystemExit(f"live leaves of {name} do not reproduce the stored caches: aborting")
            check = {k: check[k] for k in ("items", "seconds", "ok")}
        for rate in rates:
            f = out / name / f"{rate}.jsonl"
            done = done_items(f)
            todo = [i for i in items if i not in done]
            log(f"[ariadne] {name} ({typ}) {rate}: {len(items)} items, {len(done)} done")
            if not todo:
                continue
            n_max = int(rate[1:]) if rate.startswith("n") else None
            ev.block = int(rate[3:]) if rate.startswith("blk") else None
            acc = EJ.Acc(ds.fields, ds.static_fields or [], caps=ev.caps)

            def eval_one(i, acc_):
                ev.items = []
                if ds.kind == "grid":
                    ev.eval_grid_item(ds, codec, "test", i, acc_, set(), typ)
                else:
                    ev.eval_point_item(ds, codec, pou, "test", i, acc_, n_max=n_max)
                recs, ev.items = ev.items, None
                return recs

            eval_one(todo[0], EJ.Acc(ds.fields, ds.static_fields or [], caps=ev.caps))     # untimed warm-up
            if ds.kind == "points":
                ds._lc.clear()
                ds._ip.clear()
            for i in todo:
                T.clear()
                sync()
                t0 = time.perf_counter()
                recs = eval_one(i, acc)
                sync()
                tot = time.perf_counter() - t0
                L = int(acc.tokens[-1])
                nv = len(recs)
                row = dict(dataset=name, item=i, member=int(recs[0][2]) if recs else None,
                           time=int(recs[0][1]) if recs else None, rate=rate, tokens_per_field=L, n_valid=nv,
                           points=int(acc.points[-1]),
                           bits=L * nv * TOKEN_BITS + (SampleNorm.SIDE_BITS * nv if per_item else 0),
                           side_bits=SampleNorm.SIDE_BITS * nv if per_item else 0,
                           norm=(dict(mode="sample", **ev.sample_norm.ref) if ev.sample_norm is not None else
                                 ("checkpoint per-item" if per_item else "dataset")),
                           fields=[dict(field=r[3], n=int(r[4]), abs_err=float(r[5]), abs_true=float(r[7]),
                                        sq_err=float(r[6]), sq_true=float(r[8])) for r in recs],
                           timing=dict({k: round(v, 5) for k, v in T.items()}, total=round(tot, 5),
                                       geometry_reused=(ds.kind == "points" and T.get("tree", 0.0) == 0.0)),
                           ckpt=ckinfo, check=check, meta=meta)
                append_jsonl(f, row)
                rel = np.mean([100 * r["abs_err"] / max(r["abs_true"], 1e-300) for r in row["fields"]])
                log(f"  {name} {rate} item {i}: {L} tokens/field, {rel:.3f}% | enc {T['encode']*1e3:.1f} ms dec "
                    f"{T['decode']*1e3:.1f} ms tree {T.get('tree', 0)*1e3:.0f} ms pairs {T.get('pairs', 0)*1e3:.0f} ms "
                    f"windows {T.get('windows', 0)*1e3:.0f} ms total {tot:.2f} s")
            np.savez_compressed(out / name / f"{rate}_codes_{len(todo)}.npz", morph=acc.morph, amp=acc.amp,
                                items=np.asarray(todo))
    log("[ariadne] done")


# ──────────────────────────────────────────────────────────────────────────────
# the matched CNN baselines' encoding time (combined tab:main, 6 Nov 2026)
# ──────────────────────────────────────────────────────────────────────────────
def cmd_cnntime(a):
    """Encoding time per sample of the paper's matched CNN baselines (renders/cnn_matched_public, cnn_matched_eval.py)
    on the INR study's test items, each dataset with its paper route (--routes), CUDA-synchronised, one untimed warm-up
    item per dataset:
      geometry  the off-grid route's interpolation structure of a new sample, built per item (cnn_matched_eval caches
                it per geometry; a new sample has none): 2D meshes Tri2D (Delaunay triangulation, barycentric weights
                onto the bounding-box node grid of 16 L pixels), surfaces / volumes IDW3D (8 nearest points per voxel)
      prep      the values onto the grid (to_grid), Ariadne's value transform per field, p2d's tiles stacked
      encode    host-to-device copy, the CNN's encoder + both quantizers (model.encode under bf16 autocast, the batches
                of cnn_matched_eval: 16 fields per call in 2D, 2 on 3D grids, 1 on voxel grids), tokens to the host
    L (the token count matched to Ariadne's leaves) is read from the stored n32 leaf cache, untimed. The decoder and the
    interpolation back to the points are not timed. -> <out>/cnn/<route>/<dataset>.jsonl"""
    import torch
    from ariadne.joint.format import default_root
    CM = load_module("cnn_matched_eval", HERE / "cnn_matched_eval.py")
    G = CM.gr()
    routes = {r["dataset"]: r["route"] for r in json.loads(Path(a.routes).read_text())["rows"]}
    dev = torch.device("cuda")
    cnn = CM.CNNs(dev, {m: Path(a.ft_pattern.format(m=m)) for m in CM.FT})
    root = a.joint_root or os.environ.get("JOINT_LOCAL") or str(default_root())
    meta = run_meta("cnntime")
    log(f"[cnntime] GPU {meta['gpu']} on {meta['host']}")
    for name in a.datasets.split(","):
        ds, _, typ = open_dataset(name, root)
        codec = CM.ariadne_codec(name, ds, a.ariadne_config)
        c = routes[name]
        model = cnn.get(c)
        items = items_for(ds, typ, "test", a)
        f = Path(a.out) / "cnn" / c / f"{name}.jsonl"
        done = done_items(f)
        todo = [i for i in items if i not in done]
        log(f"[cnntime] {name} ({typ}) route {c}: {len(items)} items, {len(done)} done")
        if not todo:
            continue
        fields = list(ds.fields)

        def enc(y, bs, T):
            """y (B, *grid) float -> morph tokens counted; model.encode as CNNs.recon runs it (bf16 autocast)."""
            n = 0
            for k in range(0, len(y), bs):
                t0 = time.perf_counter()
                x = torch.from_numpy(np.ascontiguousarray(y[k:k + bs], dtype=np.float32))[:, None].to(dev)
                with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                    r = model.encode(x)
                mt, at = r[2]
                mt, at = mt.cpu(), at.cpu()
                T["encode"] += time.perf_counter() - t0
                n += int(mt.numel())
            return n

        def one(i):
            T = defaultdict(float)
            it = ds.item("test", i)
            x, valid = it["values"], np.asarray(it["valid"], bool)
            fi = [k for k in range(len(fields)) if valid[k]]
            fl = [fields[k] for k in fi]
            if ds.kind == "grid":
                sync()
                t0 = time.perf_counter()
                xg = np.stack([np.asarray(x[k], np.float64) for k in fi])
                y = np.stack([codec.forward(f_, xg[j], np.float64) for j, f_ in enumerate(fl)])
                T["prep"] += time.perf_counter() - t0
                ntok = enc(y, 16 if y.ndim == 3 else 2, T)
                npts, L = int(xg[0].size), None
            else:
                g = ds.geometry("test", i)
                pts = np.asarray(g.points, np.float64)
                L = int(len(ds.cache("test", i, 32, 0).count))
                xv = np.stack([np.asarray(x[:, k], np.float64) for k in fi], 1)
                npts = len(pts)
                sync()
                t0 = time.perf_counter()
                if typ == "mesh2d":
                    p2 = pts[:, :2]
                    nx, ny = CM.mesh_grid_shape(L, np.ptp(p2[:, 0]), np.ptp(p2[:, 1]))
                    tr = G.Tri2D(p2, nx, ny)
                    t1 = time.perf_counter()
                    Gp = tr.to_grid(xv)
                    Y = np.stack([codec.forward(f_, Gp[..., j], np.float64) for j, f_ in enumerate(fl)], -1)
                    cx, cy = CM.tile_cuts(nx), CM.tile_cuts(ny)
                    groups = {}
                    for ia in range(len(cx) - 1):
                        for ib in range(len(cy) - 1):
                            sl = (slice(cx[ia], cx[ia + 1]), slice(cy[ib], cy[ib + 1]))
                            groups.setdefault((cx[ia + 1] - cx[ia], cy[ib + 1] - cy[ib]), []).append(sl)
                    stacks = [np.stack([Y[sl][..., k] for sl in sls for k in range(Y.shape[-1])])
                              for sls in groups.values()]
                    t2 = time.perf_counter()
                    T["geometry"] += t1 - t0
                    T["prep"] += t2 - t1
                    ntok = sum(enc(s, 16, T) for s in stacks)
                else:
                    m = CM.DOWN[c]
                    dims = G.voxel_dims(pts.max(0) - pts.min(0), (m ** 3) * L, m)
                    idw = G.IDW3D(pts, dims)
                    t1 = time.perf_counter()
                    Gp = idw.to_grid(xv)
                    Y = np.stack([codec.forward(f_, Gp[..., j], np.float64) for j, f_ in enumerate(fl)])
                    t2 = time.perf_counter()
                    T["geometry"] += t1 - t0
                    T["prep"] += t2 - t1
                    ntok = enc(Y, 1, T)
            sync()
            T["total"] = T["geometry"] + T["prep"] + T["encode"]
            return dict(dataset=name, item=i, route=c, type=typ, n_valid=len(fl), points=npts,
                        tokens_per_field=ntok / max(len(fl), 1), ariadne_tokens=L,
                        timing={k: round(v, 6) for k, v in T.items()}, meta=meta)

        one(todo[0])                                                  # untimed warm-up (kernels, allocator, caches)
        for i in todo:
            row = one(i)
            append_jsonl(f, row)
            t = row["timing"]
            log(f"  {name} {c} item {i}: {row['tokens_per_field']:.0f} tokens/field | geometry "
                f"{t.get('geometry', 0) * 1e3:.1f} ms prep {t.get('prep', 0) * 1e3:.1f} ms encode "
                f"{t['encode'] * 1e3:.1f} ms total {t['total'] * 1e3:.1f} ms")
    log("[cnntime] done")


# ──────────────────────────────────────────────────────────────────────────────
# SIREN (COIN): batched per-item fits
# ──────────────────────────────────────────────────────────────────────────────
def siren_params(d_in, width, depth, d_out):
    """Parameters of a SIREN with `depth` sine layers of `width` units and a linear output layer."""
    return (d_in + 1) * width + (depth - 1) * (width + 1) * width + (width + 1) * d_out


def siren_tensors(depth):
    return 2 * (depth + 1)


def width_for(p_max, d_in, depth, d_out):
    """Largest width whose parameter count is <= p_max (0 if none)."""
    w = 0
    lo, hi = 1, 1 << 16
    while lo <= hi:
        m = (lo + hi) // 2
        if siren_params(d_in, m, depth, d_out) <= p_max:
            w, lo = m, m + 1
        else:
            hi = m - 1
    return w


def coord_bits(d_in, coords, knots=64):
    """Stored bits of the coordinate map: the bounding box (2 d fp32) or the quantile knots (knots x d fp32)."""
    return 2 * d_in * 32 if coords == "bbox" else knots * d_in * 32


def storage_bits(n_params, depth, d_in, storage, coords="bbox", knots=64):
    """Stored bits of one fitted SIREN: weights + coordinate map [+ per-tensor fp32 ranges for int8]."""
    box = coord_bits(d_in, coords, knots)
    if storage == "fp16":
        return 16 * n_params + box
    if storage == "int8":
        return 8 * n_params + 64 * siren_tensors(depth) + box
    if storage == "fp32":
        return 32 * n_params + box
    raise KeyError(storage)


def siren_bits(d_in, width, depth, d_out, storage, coords="bbox", knots=64):
    """Stored bits of a SIREN of this shape. 'int8m' (mixed): the first layer's weights and every bias in fp16 (the
    first layer's phase is w0 = 30 times its weights: 8 bits there cost ~0.1 rad), the other weight matrices in 8-bit
    affine per tensor with fp32 ranges."""
    if storage == "fp16f":                          # fp16, the first layer (weights + bias) in fp32
        n = siren_params(d_in, width, depth, d_out)
        return 16 * n + 16 * (d_in + 1) * width + coord_bits(d_in, coords, knots)
    if storage != "int8m":
        return storage_bits(siren_params(d_in, width, depth, d_out), depth, d_in, storage, coords, knots)
    first = d_in * width
    bias = depth * width + d_out
    rest = (depth - 1) * width * width + width * d_out
    return 16 * (first + bias) + 8 * rest + 64 * depth + coord_bits(d_in, coords, knots)


def width_for_bits(target, d_in, depth, d_out, storage, coords="bbox", knots=64):
    """Largest width whose stored bits are <= target (0 if none)."""
    w, lo, hi = 0, 1, 1 << 16
    while lo <= hi:
        m = (lo + hi) // 2
        if siren_bits(d_in, m, depth, d_out, storage, coords, knots) <= target:
            w, lo = m, m + 1
        else:
            hi = m - 1
    return w


def make_siren_class(torch):
    nn = torch.nn

    class BatchedSiren(nn.Module):
        """B independent SIRENs as one batched network (weights (B, in, out)); forward x (B, n, d_in) -> (B, n, d_out).
        Init as Sitzmann et al.: first layer U(-1/d_in, 1/d_in), later layers U(-sqrt(6/w)/w0, sqrt(6/w)/w0),
        biases U(-1/sqrt(fan_in), 1/sqrt(fan_in)) (nn.Linear's default)."""

        def __init__(self, B, d_in, width, depth, d_out, w0=30.0, w0_first=30.0, seed=0):
            super().__init__()
            g = torch.Generator().manual_seed(int(seed))
            dims = [d_in] + [width] * depth + [d_out]
            self.w0, self.w0_first, self.depth = float(w0), float(w0_first), int(depth)
            self.W, self.b = nn.ParameterList(), nn.ParameterList()
            for k in range(depth + 1):
                fi, fo = dims[k], dims[k + 1]
                a = 1.0 / fi if k == 0 else math.sqrt(6.0 / fi) / self.w0
                self.W.append(nn.Parameter((torch.rand(B, fi, fo, generator=g) * 2 - 1) * a))
                self.b.append(nn.Parameter((torch.rand(B, 1, fo, generator=g) * 2 - 1) / math.sqrt(fi)))

        def forward(self, x, params=None):
            W, b = (self.W, self.b) if params is None else params
            h = torch.sin(self.w0_first * torch.baddbmm(b[0], x, W[0]))
            for k in range(1, self.depth):
                h = torch.sin(self.w0 * torch.baddbmm(b[k], h, W[k]))
            return torch.baddbmm(b[self.depth], h, W[self.depth])

    return BatchedSiren


def int8_affine(torch, p, ste=False):
    """Per item (dim 0) and tensor: 8-bit affine quantization on [min, max] (256 levels) -> dequantized tensor.
    ste: straight-through (forward quantized, gradient identity)."""
    B = p.shape[0]
    flat = p.reshape(B, -1)
    lo = flat.min(1).values.view(B, *([1] * (p.dim() - 1)))
    hi = flat.max(1).values.view(B, *([1] * (p.dim() - 1)))
    d = (hi - lo).clamp_min(1e-12) / 255.0
    q = torch.round((p - lo) / d).clamp(0, 255) * d + lo
    return p + (q - p).detach() if ste else q


def stored_params(torch, model, storage):
    if storage == "fp32":
        return list(model.W), list(model.b)
    if storage == "fp16":
        return [w.half().float() for w in model.W], [b.half().float() for b in model.b]
    if storage == "int8":
        return [int8_affine(torch, w) for w in model.W], [int8_affine(torch, b) for b in model.b]
    if storage == "int8m":
        return ([model.W[0].half().float()] + [int8_affine(torch, w) for w in model.W[1:]],
                [b.half().float() for b in model.b])
    if storage == "fp16f":
        return ([model.W[0]] + [w.half().float() for w in model.W[1:]], [model.b[0]] + [b.half().float() for b in model.b[1:]])
    raise KeyError(storage)


def norm_coords(pts, coords="bbox", knots=64):
    """Coordinates -> [-1, 1]^d. 'bbox': per-axis affine map of the item's bounding box (COIN). 'quantile' (opt-in):
    per axis the piecewise-linear map through `knots` empirical quantiles of the item's coordinates onto an even grid
    of [-1, 1] (a monotone warp that spreads dense regions; the knots are stored in fp32 and applied to any query
    point at decode time). -> (u (N, d) f32, map parameters)."""
    if coords == "bbox":
        lo, hi = pts.min(0), pts.max(0)
        u = 2.0 * (pts - lo) / np.maximum(hi - lo, 1e-30) - 1.0
        return u.astype(np.float32), dict(lo=lo, hi=hi)
    lev = np.linspace(0.0, 1.0, knots)
    tgt = np.linspace(-1.0, 1.0, knots)
    u = np.empty(pts.shape, np.float64)
    ks = []
    for j in range(pts.shape[1]):
        k = np.quantile(pts[:, j], lev).astype(np.float32).astype(np.float64)   # as stored
        k = np.maximum.accumulate(k + np.arange(knots) * 1e-9 * max(abs(k[-1] - k[0]), 1e-30))
        u[:, j] = np.interp(pts[:, j], k, tgt)
        ks.append(k)
    return u.astype(np.float32), dict(knots=np.stack(ks))


class FieldSet:
    """GPU tensors of a group of items with the same point count: u (B, N, d), y (B, N, F) normalised values,
    x (B, N, F) float64 physical values, fmask (B, F) valid fields, metric weights wm (B, F) = scale_f / mean|x_f|
    (the item's own relative-L1 weights), inverse-transform parameters per field."""

    def __init__(self, torch, dev, items, codec, fields):
        self.n = len(items)
        self.u = torch.from_numpy(np.stack([it["u"] for it in items])).to(dev)
        self.y = torch.from_numpy(np.stack([it["y"] for it in items])).to(dev)
        self.x = torch.from_numpy(np.stack([it["x"] for it in items])).to(dev)
        self.fmask = torch.from_numpy(np.stack([it["valid"] for it in items]).astype(np.float32)).to(dev)
        P = np.array([codec.params(f) for f in fields], np.float64)           # (F, 5): kind, c, center, scale, z0
        self.P = torch.from_numpy(P).to(dev)
        scale = P[:, 3]
        wm = np.stack([scale / np.maximum(np.abs(it["x"]).mean(0), 1e-30) for it in items])
        self.wm = torch.from_numpy(wm.astype(np.float32)).to(dev)
        self.nf = self.fmask.sum(1).clamp_min(1)

    def physical(self, torch, ypred):
        """(B, n, F) normalised -> (B, n, F) float64 physical (transforms.inverse_torch_vec per field)."""
        from ariadne.joint.transforms import inverse_torch_vec
        P = self.P
        B, n, F = ypred.shape
        shp = (1, 1, F)
        return inverse_torch_vec(ypred.double(), P[:, 0].view(shp).expand(B, n, F), P[:, 1].view(shp).expand(B, n, F),
                                 P[:, 2].view(shp).expand(B, n, F), P[:, 3].view(shp).expand(B, n, F),
                                 P[:, 4].view(shp).expand(B, n, F))


def item_loss(torch, kind, pred, y, fs, idx=None):
    """Per-item loss (B,) over a point subset: 'mse' = mean over points of the valid fields' mean squared error in
    normalised units; 'l1m' = the item's relative L1 (the metric): mean over valid fields of scale_f |e_f| / mean|x_f|."""
    e = pred - y
    m = fs.fmask[:, None, :]
    if kind == "mse":
        return ((e * e) * m).sum(-1).mean(1) / fs.nf
    if kind == "l1m":
        return (e.abs() * (fs.wm[:, None, :] * m)).sum(-1).mean(1) / fs.nf
    raise KeyError(kind)


def predict(torch, model, u, params=None, chunk=1 << 17):
    outs = []
    with torch.no_grad():
        for s in range(0, u.shape[1], chunk):
            outs.append(model(u[:, s:s + chunk], params))
    return torch.cat(outs, 1)


def error_sums(torch, fs, ypred):
    """-> abs_err (B, F), abs_true (B, F) float64 sums in physical units (invalid fields: NaN)."""
    xp = fs.physical(torch, ypred)
    err = (xp - fs.x).abs().sum(1)
    tru = fs.x.abs().sum(1)
    bad = fs.fmask == 0
    return err.masked_fill(bad, float("nan")), tru.masked_fill(bad, float("nan"))


def fake_quant_params(torch, model, storage):
    """Straight-through rounding of every tensor to its stored format (forward: stored values, gradient: identity)."""
    q = stored_params(torch, model, storage)
    return ([w + (wq - w).detach() for w, wq in zip(model.W, q[0])],
            [b + (bq - b).detach() for b, bq in zip(model.b, q[1])])


def fit_siren(torch, Siren, fs, arch, steps, lr, loss_kind, batch_points, seed, warmup_frac=0.02, qat_steps=0,
              qat_lr_frac=0.1, storages=("fp32", "fp16", "int8"), w0=30.0, qat_storage=None, keep_weights=False):
    """One fit of a batch of items for `steps` steps (Adam, linear warm-up, cosine decay to 0) -> dict per storage
    (abs_err, abs_true per item and field), wall time of the fit, decode time, final training loss. qat_steps > 0:
    then that many quantization-aware steps (straight-through, lr from qat_lr_frac x lr, cosine) for `qat_storage`,
    scored as '<storage>qat' (the plain storages are scored on the weights before them)."""
    dev = fs.u.device
    B, N, d = fs.u.shape
    F = fs.y.shape[2]
    width, depth = arch
    model = Siren(B, d, width, depth, F, w0=w0, w0_first=w0, seed=seed).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    warm = max(1, int(round(warmup_frac * steps)))
    gen = torch.Generator(device=dev).manual_seed(int(seed) + 1)
    full = batch_points <= 0 or batch_points >= N
    perm, pos = None, N
    sync()
    t0 = time.perf_counter()
    last = None
    for t in range(steps):
        f = min(1.0, (t + 1) / warm) * 0.5 * (1.0 + math.cos(math.pi * t / steps))
        for gp in opt.param_groups:
            gp["lr"] = lr * f
        if full:
            u, y = fs.u, fs.y
        else:
            if pos + batch_points > N:
                perm, pos = torch.randperm(N, device=dev, generator=gen), 0
            idx = perm[pos:pos + batch_points]
            pos += batch_points
            u, y = fs.u[:, idx], fs.y[:, idx]
        loss = item_loss(torch, loss_kind, model(u), y, fs)
        opt.zero_grad(set_to_none=True)
        loss.sum().backward()
        opt.step()
        if t == steps - 1:
            last = loss.detach()
    sync()
    t_fit = time.perf_counter() - t0
    out = dict(t_fit=t_fit, loss=last.cpu().tolist() if last is not None else None)
    if qat_steps and qat_storage:                   # quantization-aware fine-tuning of the stored format
        sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        opt = torch.optim.Adam(model.parameters(), lr=lr * qat_lr_frac)
        sync()
        t1 = time.perf_counter()
        for t in range(qat_steps):
            f = 0.5 * (1.0 + math.cos(math.pi * t / qat_steps))
            for gp in opt.param_groups:
                gp["lr"] = lr * qat_lr_frac * f
            if full:
                u, y = fs.u, fs.y
            else:
                if pos + batch_points > N:
                    perm, pos = torch.randperm(N, device=dev, generator=gen), 0
                idx = perm[pos:pos + batch_points]
                pos += batch_points
                u, y = fs.u[:, idx], fs.y[:, idx]
            params = fake_quant_params(torch, model, qat_storage)
            loss = item_loss(torch, loss_kind, model(u, params), y, fs)
            opt.zero_grad(set_to_none=True)
            loss.sum().backward()
            opt.step()
        sync()
        out["t_qat"] = time.perf_counter() - t1
        Wq, bq = stored_params(torch, model, qat_storage)
        sync()
        t1 = time.perf_counter()
        yp = predict(torch, model, fs.u, (Wq, bq))
        sync()
        t_dec = time.perf_counter() - t1
        e, tr = error_sums(torch, fs, yp)
        out[qat_storage + "qat"] = dict(abs_err=e.cpu().numpy().tolist(), abs_true=tr.cpu().numpy().tolist(),
                                        t_decode=t_dec)
        model.load_state_dict(sd)
    for st in storages:
        params = stored_params(torch, model, st)
        sync()
        t1 = time.perf_counter()
        yp = predict(torch, model, fs.u, params)
        sync()
        t_dec = time.perf_counter() - t1
        e, tr = error_sums(torch, fs, yp)
        out[st] = dict(abs_err=e.cpu().numpy().tolist(), abs_true=tr.cpu().numpy().tolist(), t_decode=t_dec)
    if keep_weights:
        out["_weights"] = ([w.detach().cpu().numpy() for w in model.W], [b.detach().cpu().numpy() for b in model.b])
    return out


def rel_mean(abs_err, abs_true):
    """Mean over valid fields of 100 abs_err / abs_true (one item)."""
    v = [100.0 * e / t for e, t in zip(abs_err, abs_true) if t == t and t > 0]
    return float(np.mean(v)) if v else float("nan")


def cmd_siren(a):
    import torch
    from ariadne.joint.format import default_root
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    Siren = make_siren_class(torch)
    root = a.joint_root or os.environ.get("JOINT_LOCAL") or str(default_root())
    meta = run_meta("siren")
    budgets = [int(x) for x in a.budgets.split(",")]
    log(f"[siren] GPU {meta['gpu']} on {meta['host']}; budgets {budgets}")
    for name in a.datasets.split(","):
        ds, codec, typ = open_dataset(name, root)
        counter = LeafCounter(ds)
        items = items_for(ds, typ, a.split, a)
        rates = (a.rates or MAIN_RATE[typ]).split(",")
        if any(not parse_rung(r)[0].startswith("blk" if ds.kind == "grid" else "n") for r in rates):
            raise SystemExit(f"{name}: rates {rates} do not fit a {ds.kind} dataset (grids: blk<p>, points: n<n_max>)")
        cache = {}
        for i in items:                                           # load once (all rates)
            it = load_item(ds, codec, a.split, i)
            it["u_bbox"], _ = norm_coords(it["pts"], "bbox")
            cache[i] = it
        d_in, F = cache[items[0]]["pts"].shape[1], len(ds.fields)

        def item_view(i, coords, knots):
            it = cache[i]
            key = "u_bbox" if coords == "bbox" else f"u_{coords}{knots}"
            if key not in it:
                it[key], _ = norm_coords(it["pts"], coords, knots)
            return dict(it, u=it[key])
        for rate in rates:
            for cfg in a.configs.split(";"):
                c = parse_cfg(cfg, a)
                tag = a.tag + (f"/{c['name']}" if c["name"] else "")
                f = Path(a.out) / "siren" / tag / name / f"{rate_file(rate)}{'' if a.split == 'test' else '_' + a.split}.jsonl"
                done = done_items(f, key=lambda r: (r["item"], r["steps"], r["rate_storage"]))
                # rate matching per item: the largest width whose stored bits <= Ariadne's bits for that item
                plan = defaultdict(list)
                for i in items:
                    it = cache[i]
                    nv = int(it["valid"].sum())
                    target = counter.bits(a.split, i, rate, nv)
                    for rs in c["rate_storage"]:
                        w = width_for_bits(target, d_in, c["depth"], F, rs, c["coords"], c["knots"])
                        if w < 1:
                            log(f"  {name} {rate} item {i}: budget {target:.0f} bits too small for depth {c['depth']}")
                            continue
                        wref = c["lr_wref"]
                        if wref < 0:                # the item's width at the dataset's main rate (same config)
                            wref = width_for_bits(counter.bits(a.split, i, MAIN_RATE[typ], nv), d_in, c["depth"], F,
                                                  rs, c["coords"], c["knots"])
                        plan[(rs, w, it["pts"].shape[0], wref)].append((i, target))
                for (rs, w, N, wref), lst in sorted(plan.items()):
                    arch = (w, c["depth"])
                    npar = siren_params(d_in, w, c["depth"], F)
                    bits = siren_bits(d_in, w, c["depth"], F, rs, c["coords"], c["knots"])
                    sto = ("fp32", rs, "fp16f") if rs == "fp16" else ("fp32", rs)
                    bits_st = {st: siren_bits(d_in, w, c["depth"], F, st, c["coords"], c["knots"]) for st in sto}
                    lr_eff = c["lr"] * (min(1.0, wref / w) if wref else 1.0)
                    for S in budgets:
                        todo = [(i, tg) for i, tg in lst if (i, S, rs) not in done]
                        G = int(a.group) if a.group else len(todo)
                        for g0 in range(0, len(todo), max(G, 1)):
                            grp = todo[g0:g0 + G]
                            fs = FieldSet(torch, dev, [item_view(i, c["coords"], c["knots"]) for i, _ in grp], codec,
                                          ds.fields)
                            res = fit_siren(torch, Siren, fs, arch, S, lr_eff, c["loss"], c["batch_points"], c["seed"],
                                            qat_steps=int(round(c["qat"] * S)), qat_storage=rs, storages=sto,
                                            w0=c["w0"], qat_lr_frac=c["qat_lr"],
                                            keep_weights=a.save_weights and S == max(budgets))
                            del fs
                            wts = res.pop("_weights", None)
                            if wts is not None:
                                wd = f.parent / "weights"
                                wd.mkdir(parents=True, exist_ok=True)
                                for k, (i, _) in enumerate(grp):
                                    np.savez_compressed(wd / f"{rate_file(rate)}_{rs}_S{S}_item{i}.npz",
                                                        **{f"W{j}": x[k] for j, x in enumerate(wts[0])},
                                                        **{f"b{j}": x[k] for j, x in enumerate(wts[1])},
                                                        width=w, depth=c["depth"], w0=c["w0"], coords=c["coords"])
                            for k, (i, tg) in enumerate(grp):
                                it = cache[i]
                                nv = int(it["valid"].sum())
                                row = dict(dataset=name, item=i, member=it["member"], time=it["time"], split=a.split,
                                           rate=rate, rate_storage=rs, target_bits=tg, steps=S, width=w,
                                           depth=c["depth"], params=npar, bits=bits, points=int(N), n_valid=nv,
                                           bpp=bits / (N * nv), bits_st=bits_st, lr_eff=lr_eff, cfg=c, batch=len(grp),
                                           t_fit=res["t_fit"],
                                           t_fit_per_item=res["t_fit"] / len(grp), t_qat=res.get("t_qat"),
                                           loss=res["loss"][k] if res["loss"] else None, fields=list(ds.fields),
                                           err={s: dict(abs_err=res[s]["abs_err"][k], abs_true=res[s]["abs_true"][k])
                                                for s in res if isinstance(res[s], dict)},
                                           t_decode={s: res[s].get("t_decode") for s in res if isinstance(res[s], dict)},
                                           meta=meta)
                                append_jsonl(f, row)
                            rm = {s: np.mean([rel_mean(res[s]["abs_err"][k], res[s]["abs_true"][k])
                                              for k in range(len(grp))]) for s in res if isinstance(res[s], dict)}
                            log(f"  {name} {rate} {c['name'] or ''} {rs} w{w}x{c['depth']} ({npar} params, "
                                f"{bits / (N * F):.3f} bpp) S={S} x{len(grp)}: "
                                + " | ".join(f"{s} {v:.3f}%" for s, v in rm.items())
                                + f" ({res['t_fit']:.1f} s fit)")
    log("[siren] done")


def parse_cfg(cfg, a):
    """'name:depth=5,lr=1e-3,loss=mse,...' (empty fields: the command-line defaults) -> dict."""
    name, _, kv = cfg.partition(":") if ":" in cfg else ("", "", cfg)
    c = dict(name=name, depth=a.depth, lr=a.lr, loss=a.loss, batch_points=a.batch_points, w0=a.w0, seed=a.seed,
             qat=a.qat, qat_lr=a.qat_lr, rate_storage=a.rate_storage.split(","), coords=a.coords, knots=64,
             lr_wref=0)
    for x in filter(None, kv.split(",")):
        k, v = x.split("=")
        if k == "rate_storage":
            c[k] = v.split("+")
        elif k in ("depth", "batch_points", "seed", "knots", "lr_wref"):
            c[k] = int(v)
        elif k in ("loss", "coords"):
            c[k] = v
        else:
            c[k] = float(v)
    return c


# ──────────────────────────────────────────────────────────────────────────────
# meta-learned INR (COIN++ / functa): shared base network + per-patch latent modulations
# ──────────────────────────────────────────────────────────────────────────────
def make_modsiren_class(torch):
    nn = torch.nn

    class ModSiren(nn.Module):
        """SIREN base network with shift modulations: h_l = sin(w0 (W_l h_{l-1} + b_l + beta_l)), beta = A z + c for the
        latent z (k,) of the point's patch (functa's latent modulations); linear output to all fields."""

        def __init__(self, d_in, width, depth, d_out, k, w0=30.0, alpha0=1e-2):
            super().__init__()
            self.w0, self.depth, self.width, self.k = float(w0), int(depth), int(width), int(k)
            self.layers = nn.ModuleList([nn.Linear(d_in if l == 0 else width, width) for l in range(depth)])
            with torch.no_grad():
                for l, lin in enumerate(self.layers):
                    a_ = 1.0 / d_in if l == 0 else math.sqrt(6.0 / width) / self.w0
                    lin.weight.uniform_(-a_, a_)
            self.out = nn.Linear(width, d_out)
            with torch.no_grad():
                a_ = math.sqrt(6.0 / width) / self.w0
                self.out.weight.uniform_(-a_, a_)
            self.mod = nn.Linear(k, depth * width)
            with torch.no_grad():
                self.mod.weight.normal_(0.0, 1.0 / math.sqrt(k) / self.w0)
                self.mod.bias.zero_()
            self.log_alpha = nn.Parameter(torch.full((k,), math.log(alpha0)))        # Meta-SGD step sizes

        def forward(self, u, z, pid):
            """u (M, d) local coordinates, z (P, k), pid (M,) patch of each point -> (M, F)."""
            beta = self.mod(z).view(z.shape[0], self.depth, self.width)
            h = u
            for l, lin in enumerate(self.layers):
                h = torch.sin(self.w0 * (lin(h) + beta[pid, l]))
            return self.out(h)

    return ModSiren


class Patches:
    """Disjoint patches of a list of items, flat (CSR by patch): u (M, d) local coordinates in [-1, 1]^d, y (M, F)
    normalised values, pid (M,) patch index, start / count per patch, item of each patch, the point index within its
    item (to scatter predictions back). Grids: blocks of p^d cells; point sets: the octree leaves of capacity p
    (patch_cache.build_leaf_cache with the dataset's patch settings: Ariadne's own leaf builder)."""

    def __init__(self, ds, codec, split, items, p, cache=None):
        NS = load_module("nmax_sweep_eval", HERE / "nmax_sweep_eval.py")
        us, ys, pids, src, items_of, counts, rows = [], [], [], [], [], [], []
        self.item_points, self.item_valid, self.item_x, self.item_meta = [], [], [], []
        geo_memo = {}
        P0 = 0
        for k, i in enumerate(items):
            it = load_item(ds, codec, split, i) if cache is None else cache[i]
            pts = it["pts"]
            N = len(pts)
            if ds.kind == "grid":
                G = [int(g) for g in ds.grid_shape]
                key = ("grid", tuple(G), p)
                if key not in geo_memo:
                    idx = np.arange(N).reshape(G)
                    nb = [g // p for g in G]
                    blocks = idx.reshape([x for g in nb for x in (g, p)])
                    perm_axes = list(range(0, 2 * len(G), 2)) + list(range(1, 2 * len(G), 2))
                    blocks = blocks.transpose(perm_axes).reshape(int(np.prod(nb)), p ** len(G))
                    loc = (np.stack(np.meshgrid(*[np.arange(p)] * len(G), indexing="ij"), -1).reshape(-1, len(G))
                           + 0.5) / p * 2 - 1
                    geo_memo[key] = (blocks.reshape(-1), np.full(len(blocks), p ** len(G)),
                                     np.tile(loc, (len(blocks), 1)))
                perm, cnt, u = geo_memo[key]
            else:
                gid = ds._geom_file(split, i)[2]
                key = (split, gid, p)
                if key not in geo_memo:
                    lc = NS.live_leaf_cache(ds, ds.geometry(split, i).points, p)
                    perm = np.asarray(lc.perm, np.int64)
                    cnt = np.asarray(lc.count, np.int64)
                    pid_l = np.repeat(np.arange(len(cnt)), cnt)
                    u = (pts[perm] - np.asarray(lc.center)[pid_l]) / np.asarray(lc.half)[pid_l][:, None]
                    geo_memo[key] = (perm, cnt, u)
                perm, cnt, u = geo_memo[key]
            us.append(np.clip(u, -1, 1).astype(np.float32))
            ys.append(it["y"][perm])
            pids.append(np.repeat(np.arange(len(cnt)), cnt) + P0)
            src.append(perm)
            items_of.append(np.full(len(cnt), k))
            counts.append(cnt)
            rows.append(np.full(N, k))
            P0 += len(cnt)
            self.item_points.append(N)
            self.item_valid.append(it["valid"])
            self.item_x.append(it["x"])
            self.item_meta.append(dict(item=int(i), member=it["member"], time=it["time"]))
        self.u = np.concatenate(us)
        self.y = np.concatenate(ys)
        self.pid = np.concatenate(pids)
        self.src = np.concatenate(src)
        self.patch_item = np.concatenate(items_of)
        self.count = np.concatenate(counts)
        self.start = np.concatenate([[0], np.cumsum(self.count)[:-1]])
        self.point_item = np.concatenate([np.full(len(s), k) for k, s in enumerate(src)])
        self.n_patches = int(len(self.count))
        self.fmask = np.stack([v.astype(np.float32) for v in self.item_valid])
        scale = np.array([codec.params(f)[3] for f in ds.fields], np.float64)      # metric weights (FieldSet.wm)
        self.wm = np.stack([scale / np.maximum(np.abs(x).mean(0), 1e-30) for x in self.item_x]).astype(np.float32)

    def to(self, torch, dev):
        T = dict(u=torch.from_numpy(self.u).to(dev), y=torch.from_numpy(self.y).to(dev),
                 pid=torch.from_numpy(self.pid).to(dev), start=torch.from_numpy(self.start).to(dev),
                 count=torch.from_numpy(self.count).to(dev), patch_item=torch.from_numpy(self.patch_item).to(dev),
                 point_item=torch.from_numpy(self.point_item).to(dev), fmask=torch.from_numpy(self.fmask).to(dev),
                 wm=torch.from_numpy(self.wm).to(dev))
        return T


def patch_loss(torch, kind, pred, y, pid, cnt, fm, wm):
    """Per-patch loss (P,): mean over the patch's points of, over the valid fields, 'mse' the mean squared error in
    normalised units, 'l1m' the mean metric-weighted absolute error (scale_f |e_f| / mean|x_f| of the point's item, as
    the SIREN's 'l1m': summed over an item it is the item's relative L1)."""
    if kind == "mse":
        e = ((pred - y) ** 2 * fm).sum(-1) / fm.sum(-1).clamp_min(1)
    else:
        e = ((pred - y).abs() * wm * fm).sum(-1) / fm.sum(-1).clamp_min(1)
    return torch.zeros(cnt.shape[0], device=e.device, dtype=e.dtype).index_add_(0, pid, e) / cnt.clamp_min(1)


def gather_patches(torch, T, sel):
    """Points of the patches `sel` (P_b,) -> (u, y, local pid, count, fm_point, wm_point)."""
    cnt = T["count"][sel]
    st = T["start"][sel]
    lpid = torch.repeat_interleave(torch.arange(len(sel), device=sel.device), cnt)
    off = torch.arange(int(cnt.sum()), device=sel.device) - torch.repeat_interleave(torch.cumsum(cnt, 0) - cnt, cnt)
    idx = torch.repeat_interleave(st, cnt) + off
    it = T["point_item"][idx]
    return T["u"][idx], T["y"][idx], lpid, cnt, T["fmask"][it], T["wm"][it]


def inner_loop(torch, net, u, y, lpid, cnt, fm, wm, P, a, create_graph):
    """The meta-learned encoding: --inner Meta-SGD steps from z = 0 (per-dimension step sizes exp(log_alpha)); each
    patch's gradient is clipped to norm --inner-clip (0: off) before the step."""
    z = torch.zeros(P, net.k, device=u.device, requires_grad=True)
    alpha = net.log_alpha.exp()
    for _ in range(a.inner):
        loss = patch_loss(torch, a.loss, net(u, z, lpid), y, lpid, cnt, fm, wm).sum()
        g, = torch.autograd.grad(loss, z, create_graph=create_graph)
        if a.inner_clip > 0:
            g = g * (a.inner_clip / g.norm(dim=1, keepdim=True).clamp_min(a.inner_clip))
        z = z - alpha * g
    return z


def ste_quantize(torch, z, b, lohi):
    """Straight-through uniform quantization (quantize_latents' values, identity gradient)."""
    return z + (quantize_latents(torch, z, b, lohi)[0] - z).detach()


def cmd_meta(a):
    import torch
    from ariadne.joint.format import default_root
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ModSiren = make_modsiren_class(torch)
    root = a.joint_root or os.environ.get("JOINT_LOCAL") or str(default_root())
    meta = run_meta("meta")
    name = a.datasets
    ds, codec, typ = open_dataset(name, root)
    F = len(ds.fields)
    calib = list(range(ds.n_items("calib")))
    n_val = max(1, int(round(a.val_frac * len(calib))))
    val_items, train_items = calib[-n_val:], calib[:-n_val]
    t0 = time.time()
    trP = Patches(ds, codec, "calib", train_items, a.patch)
    vaP = Patches(ds, codec, "calib", val_items, a.patch)
    log(f"[meta] {name}: calib {len(train_items)} train / {len(val_items)} val items -> {trP.n_patches} / "
        f"{vaP.n_patches} patches (mean {trP.count.mean():.1f} points), {time.time() - t0:.0f} s; GPU {meta['gpu']}")
    Ttr, Tva = trP.to(torch, dev), vaP.to(torch, dev)
    d_in = trP.u.shape[1]
    test_items = items_for(ds, typ, "test", a) if a.eval_split == "test" else val_items
    for k in [int(x) for x in a.k.split(",")]:
        odir = Path(a.out) / "meta" / a.tag / name / f"k{k}"
        odir.mkdir(parents=True, exist_ok=True)
        mp = odir / "model.pt"
        torch.manual_seed(a.seed)
        net = ModSiren(d_in, a.width, a.depth, F, k, w0=a.w0, alpha0=a.alpha0).to(dev)
        if mp.exists():
            sd = torch.load(mp, map_location=dev, weights_only=False)
            net.load_state_dict(sd["model"])
            log(f"[meta] k{k}: loaded {mp} (step {sd['step']})")
        else:
            opt = torch.optim.Adam(net.parameters(), lr=a.outer_lr)
            gen = torch.Generator(device=dev).manual_seed(a.seed)
            hist, best = [], (float("inf"), None, 0)
            ema, skipped = None, 0
            sync()
            tt = time.perf_counter()
            for step in range(1, a.outer_steps + 1):
                f = min(1.0, step / 500) * 0.5 * (1 + math.cos(math.pi * step / a.outer_steps))
                for gp in opt.param_groups:
                    gp["lr"] = a.outer_lr * max(f, 0.02)
                sel = torch.randint(0, trP.n_patches, (a.batch_patches,), device=dev, generator=gen)
                u, y, lpid, cnt, fm, wm = gather_patches(torch, Ttr, sel)
                z = inner_loop(torch, net, u, y, lpid, cnt, fm, wm, len(sel), a, create_graph=True)
                if a.qnoise:                       # robustness to the latent quantizer: uniform noise of its step
                    with torch.no_grad():
                        dq = (z.max(0).values - z.min(0).values) / ((1 << a.qnoise) - 1)
                    z = z + (torch.rand(z.shape, device=dev, generator=gen) - 0.5) * dq
                loss = patch_loss(torch, a.loss, net(u, z, lpid), y, lpid, cnt, fm, wm).mean()
                opt.zero_grad(set_to_none=True)
                lv = float(loss.detach())
                if not math.isfinite(lv) or (ema is not None and step > 200 and lv > a.spike * ema):
                    skipped += 1                   # a loss spike (inner steps overshooting): no update
                    gn = torch.tensor(float("nan"))
                    if math.isfinite(lv):          # the average keeps tracking (clipped), so it cannot freeze
                        ema = 0.99 * ema + 0.01 * min(lv, a.spike * ema)
                else:
                    ema = lv if ema is None else 0.99 * ema + 0.01 * lv
                    loss.backward()
                    gn = torch.nn.utils.clip_grad_norm_(net.parameters(), a.clip)
                    opt.step()
                if step % a.log_every == 0 or step == a.outer_steps:
                    vl = meta_val(torch, net, Tva, vaP, a)
                    z0 = torch.zeros(len(sel), net.k, device=dev, requires_grad=True)     # inner-gradient scale
                    g0, = torch.autograd.grad(patch_loss(torch, a.loss, net(u, z0, lpid), y, lpid, cnt, fm, wm).sum(), z0)
                    rec = dict(step=step, loss=float(loss.detach()), val_loss=vl, grad_norm=float(gn), skipped=skipped,
                               inner_grad_med=float(g0.norm(dim=1).median()), inner_grad_q90=float(
                                   g0.norm(dim=1).quantile(0.9)),
                               alpha_med=float(net.log_alpha.exp().median()), seconds=time.perf_counter() - tt)
                    hist.append(rec)
                    append_jsonl(odir / "train.jsonl", rec)
                    log(f"[meta] k{k} step {step}: train {rec['loss']:.4g} val {vl:.4g} |g| {float(gn):.3g} "
                        f"inner |g| med {rec['inner_grad_med']:.3g} q90 {rec['inner_grad_q90']:.3g} "
                        f"alpha {rec['alpha_med']:.3g} skipped {skipped} ({rec['seconds']:.0f} s)")
                    if vl < best[0]:
                        best = (vl, {kk: v.detach().clone() for kk, v in net.state_dict().items()}, step)
            sync()
            t_train = time.perf_counter() - tt
            if a.keep == "best" and best[1] is not None:
                net.load_state_dict(best[1])
            torch.save(dict(model=net.state_dict(), step=best[2] if a.keep == "best" else a.outer_steps,
                            t_train=t_train, args=vars(a), n_params=sum(p.numel() for p in net.parameters()),
                            meta=meta), mp)
            log(f"[meta] k{k}: meta-trained {a.outer_steps} steps in {t_train:.0f} s (kept step "
                f"{best[2] if a.keep == 'best' else a.outer_steps}, val {best[0]:.4g})")
        if a.no_eval:
            continue
        meta_eval(torch, net, ds, codec, typ, name, test_items, k, odir, a, meta)
    log("[meta] done")


def meta_val(torch, net, Tva, vaP, a):
    """Mean patch MSE of the validation calib items after the meta-learned inner steps (no extra steps)."""
    tot, n = 0.0, 0
    sel_all = torch.arange(vaP.n_patches, device=Tva["u"].device)
    for s in range(0, vaP.n_patches, a.eval_patches):
        sel = sel_all[s:s + a.eval_patches]
        u, y, lpid, cnt, fm, wm = gather_patches(torch, Tva, sel)
        with torch.enable_grad():
            z = inner_loop(torch, net, u, y, lpid, cnt, fm, wm, len(sel), a, create_graph=False).detach()
        with torch.no_grad():
            tot += float(patch_loss(torch, a.loss, net(u, z, lpid), y, lpid, cnt, fm, wm).sum())
        n += len(sel)
    return tot / max(n, 1)


def encode_item(torch, net, Ti, a, milestones, qb=None, qrange=None):
    """Latents of every patch of one item: the meta-learned inner steps, then Adam on the latents with the best iterate
    per patch kept -> {extra steps: z (P, k)}, {extra steps: seconds since the start}. qb / qrange given: the Adam steps
    see the latents through the b-bit quantizer (straight-through; quantization-aware encoding, the best iterate by
    the quantized loss)."""
    P = int(Ti["count"].shape[0])
    u, y, pid, cnt = Ti["u"], Ti["y"], Ti["pid"], Ti["count"]
    fm, wm = Ti["fmask"][Ti["point_item"]], Ti["wm"][Ti["point_item"]]

    def lossf(z):
        zz = ste_quantize(torch, z, qb, qrange) if qrange is not None else z
        return patch_loss(torch, a.loss, net(u, zz, pid), y, pid, cnt, fm, wm)

    sync()
    t0 = time.perf_counter()
    z = inner_loop(torch, net, u, y, pid, cnt, fm, wm, P, a, create_graph=False).detach()
    out, tim = {}, {}
    if 0 in milestones:
        sync()
        out[0], tim[0] = z.clone(), time.perf_counter() - t0
    top = max(milestones)
    if top > 0:
        z = z.clone().requires_grad_(True)
        opt = torch.optim.Adam([z], lr=a.adam_lr)
        best_l = torch.full((P,), float("inf"), device=u.device)
        best_z = z.detach().clone()
        for s in range(1, top + 1):
            l = lossf(z)
            with torch.no_grad():
                imp = l < best_l
                best_l = torch.where(imp, l.detach(), best_l)
                best_z[imp] = z.detach()[imp]
            opt.zero_grad(set_to_none=True)
            l.sum().backward()
            opt.step()
            if s in milestones:
                with torch.no_grad():                      # the iterate after this step counts too
                    l2 = lossf(z)
                    imp = l2 < best_l
                    bz = best_z.clone()
                    bz[imp] = z.detach()[imp]
                sync()
                out[s], tim[s] = bz, time.perf_counter() - t0
    return out, tim


def to_physical(torch, Pm, y):
    """(M, F) normalised -> physical float64; Pm (F, 5) = FieldCodec.params per field (transforms.inverse_torch_vec)."""
    from ariadne.joint.transforms import inverse_torch_vec
    M, F = y.shape
    col = [Pm[:, j].view(1, F).expand(M, F) for j in range(5)]
    return inverse_torch_vec(y.double(), *col)


def quantize_latents(torch, z, b, lohi=None):
    """Uniform scalar quantization per dimension with 2^b levels on [lo, hi] (values outside clipped; the levels include
    both ends) -> (dequantized, symbols). lohi None: the item's own per-dimension [min, max] (stored with the item)."""
    lo, hi = (z.min(0).values, z.max(0).values) if lohi is None else lohi
    n = (1 << int(b)) - 1
    d = (hi - lo).clamp_min(1e-12) / n
    q = torch.round((z - lo) / d).clamp(0, n)
    return q * d + lo, q.long()


QGRID = (0.0, 1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.02, 0.05)


def fit_latent_ranges(torch, Z, bits, qgrid=QGRID):
    """Z (n, k) calib latents -> {b: (lo (k,), hi (k,))}: per dimension the interval between the empirical quantiles q
    and 1 - q (q in qgrid) with the smallest mean squared quantization error (as rate_distortion.py calib)."""
    q = torch.tensor(qgrid, dtype=torch.float32, device=Z.device)
    cap = (1 << 24) // Z.shape[1]                    # torch.quantile's input limit: a fixed random subset of rows
    if Z.shape[0] > cap:
        Z = Z[torch.randperm(Z.shape[0], generator=torch.Generator().manual_seed(0))[:cap].to(Z.device)]
    los, his = torch.quantile(Z, q, dim=0), torch.quantile(Z, 1 - q, dim=0)        # (Q, k)
    out = {}
    for b in bits:
        mse = torch.stack([((quantize_latents(torch, Z, b, (los[j], his[j]))[0] - Z) ** 2).mean(0)
                           for j in range(len(qgrid))])                              # (Q, k)
        j = mse.argmin(0)
        ar = torch.arange(Z.shape[1], device=Z.device)
        out[int(b)] = (los[j, ar], his[j, ar])
    return out


def calib_ranges(torch, net, ds, codec, items, bits, a):
    """Quantizer ranges per bit depth from the meta-learned latents (inner steps only) of `items` calib items ->
    {b: (lo, hi)}; part of the shared model (no per-item storage), the same for every extra-step count."""
    dev = next(net.parameters()).device
    Zs = []
    for i in items:
        Ti = Patches(ds, codec, "calib", [i], a.patch).to(torch, dev)
        zs, _ = encode_item(torch, net, Ti, a, [0])
        Zs.append(zs[0].detach())
    return fit_latent_ranges(torch, torch.cat(Zs), bits)


def meta_eval(torch, net, ds, codec, typ, name, items, k, odir, a, meta):
    f = odir / f"eval{'' if a.eval_tag == '' else '_' + a.eval_tag}{'' if a.eval_split == 'test' else '_calibval'}.jsonl"
    done = done_items(f)
    milestones = sorted({int(x) for x in a.extra.split(",")})
    bits_list = [int(x) for x in a.bits.split(",")]
    hist = defaultdict(lambda: None)
    dev = next(net.parameters()).device
    rng = None
    if a.ranges == "calib":
        rp = odir / f"ranges{'' if a.eval_tag == '' else '_' + a.eval_tag}.pt"
        if rp.exists():
            rng = torch.load(rp, map_location=dev, weights_only=False)
        else:
            n_cal = ds.n_items("calib")
            cal = select(n_cal, a.range_items)
            t0 = time.time()
            rng = calib_ranges(torch, net, ds, codec, cal, bits_list, a)
            torch.save(rng, rp)
            log(f"  {name} k{k}: quantizer ranges from {len(cal)} calib items ({time.time() - t0:.0f} s)")
    warm = True
    for i in items:
        if i in done and not warm:
            continue
        Pi = Patches(ds, codec, a.eval_split, [i], a.patch)
        Ti = Pi.to(torch, dev)
        qa = dict(qb=a.main_bits, qrange=rng[a.main_bits]) if (a.qaware and rng is not None) else {}
        if warm:                                           # untimed warm-up (kernels, allocator)
            encode_item(torch, net, Ti, a, [0, 1], **qa)
            warm = False
            if i in done:
                continue
        zs, tim = encode_item(torch, net, Ti, a, milestones, **qa)
        N, F = Pi.item_points[0], len(ds.fields)
        valid = Pi.item_valid[0]
        nv = int(valid.sum())
        x = torch.from_numpy(Pi.item_x[0]).to(dev)
        src = torch.from_numpy(Pi.src).to(dev)
        Pm_t = torch.from_numpy(np.array([codec.params(fl) for fl in ds.fields], np.float64)).to(dev)
        res = {}
        for S, z in zs.items():
            for b in [None] + bits_list:
                zq, sym = (z, None) if b is None else quantize_latents(torch, z, b, None if rng is None else rng[b])
                sync()
                t1 = time.perf_counter()
                with torch.no_grad():
                    yp = net(Ti["u"], zq, Ti["pid"])
                sync()
                t_dec = time.perf_counter() - t1
                xp = torch.empty(N, F, dtype=torch.float64, device=dev)
                xp[src] = to_physical(torch, Pm_t, yp)
                err = (xp - x).abs().sum(0).cpu().numpy()
                tru = x.abs().sum(0).cpu().numpy()
                err[~valid], tru[~valid] = np.nan, np.nan
                bits = None if b is None else Pi.n_patches * k * b + (64 * k if rng is None else 0)
                key = f"S{S}_b{b if b is not None else 'f32'}"
                res[key] = dict(S=S, b=b, abs_err=err.tolist(), abs_true=tru.tolist(), bits=bits,
                                bpp=None if bits is None else bits / (N * nv), t_decode=t_dec)
                if sym is not None:
                    h = np.stack([np.bincount(sym[:, j].cpu().numpy(), minlength=1 << b) for j in range(k)])
                    hk = (S, b)
                    hist[hk] = h if hist[hk] is None else hist[hk] + h
        row = dict(dataset=name, item=i, member=Pi.item_meta[0]["member"], time=Pi.item_meta[0]["time"], k=k,
                   patches=Pi.n_patches, points=N, n_valid=nv, fields=list(ds.fields), t_encode=tim, res=res,
                   meta=meta)
        append_jsonl(f, row)
        main = res.get(f"S{milestones[0]}_b{a.main_bits}")
        log(f"  {name} k{k} item {i}: {Pi.n_patches} patches; "
            + " | ".join(f"S{S} {rel_mean(res[f'S{S}_b{a.main_bits}']['abs_err'], res[f'S{S}_b{a.main_bits}']['abs_true']):.3f}% "
                         f"({tim[S]*1e3:.0f} ms)" for S in milestones)
            + (f" @ {main['bpp']:.3f} bpp" if main else ""))
    for (S, b), h in hist.items():
        if h is not None:
            np.save(odir / f"hist_S{S}_b{b}{'' if a.eval_tag == '' else '_' + a.eval_tag}_{len(items)}.npy", h)


# ──────────────────────────────────────────────────────────────────────────────
# report: summary.json, rate-distortion and encoding-time figures, timing table
# ──────────────────────────────────────────────────────────────────────────────
NAMES = {"alc2d_sin": "Allen–Cahn", "well_mhd64": "The Well MHD", "hea2d_lsin": "Heat, L-domain",
         "shift_pump": "SHIFT pump", "drivaerml_vol": "DrivAerML volume",
         "riemann2d": "RiemannCurved", "pdebench_cns2d": "PDEBench CNS", "shear3d": "Cylindrical shear",
         "gaot_naca2412": "NACA 2412 (GAOT)", "awa2d_csin": "Acoustic, disk", "drivaernet": "DrivAerNet++",
         "emmi_wing_vol": "Emmi-Wing volume",
         "zs_ce_rm": "CE-RM (Richtmyer–Meshkov)", "zs_ce_rpui": "CE-RPUI (Riemann, perturbed)",
         "zs_gce_rt": "GCE-RT (Rayleigh–Taylor)", "zs_ce_kh": "CE-KH (Kelvin–Helmholtz)", "zs_ce_rp": "CE-RP (Riemann)",
         "zs_ce_gauss": "CE-Gauss (smooth control)", "gencfd_cloudshock3d": "Cloud–shock (3D)",
         "well_tgc64": "Turbulent gravity cooling", "gencfd_tg3d": "Taylor–Green (3D)", "nasa_crm": "NASA CRM",
         "superwing": "SuperWing", "shift_crash": "SHIFT crash",
         "ieu2d_gauss": "IEU Gauss", "awa2d_layer": "Acoustic, layered", "olbc_sqh_linear": "Elasticity, linear",
         "olbc_sqh_rubber": "Elasticity, rubber", "airfrans": "AirfRANS", "emmi_wing_surf": "Emmi-Wing surface",
         "hiliftaeroml_surf": "HiLiftAeroML surface", "drivaerml_surf": "DrivAerML surface",
         "hiliftaeroml_vol": "HiLiftAeroML volume", "superwing_vol": "SuperWing volume"}
INDIST = ("riemann2d", "pdebench_cns2d", "shear3d", "gaot_naca2412", "awa2d_csin", "drivaernet", "emmi_wing_vol")
# sharp-transition extension (5 Nov 2026, renders/inr_baseline/sharpness.md): unseen 2D sets (held out from Ariadne;
# their registry copy and caches are dynamics_embedding_scope's) and training sets with shocks / collapse / turbulence
SHARP_ZS = ("zs_ce_rm", "zs_ce_rpui", "zs_gce_rt", "zs_ce_kh", "zs_ce_rp", "zs_ce_gauss")
SHARP_TRAIN = ("gencfd_cloudshock3d", "well_tgc64", "gencfd_tg3d", "nasa_crm", "superwing", "shift_crash")
# the rest of the paper's tab:main (5 Nov 2026, user request: SIREN on every tab:main dataset; default rate only)
TABMAIN_REST = ("ieu2d_gauss", "awa2d_layer", "olbc_sqh_linear", "olbc_sqh_rubber", "airfrans", "emmi_wing_surf",
                "hiliftaeroml_surf", "drivaerml_surf", "hiliftaeroml_vol", "superwing_vol")
ZS_REGISTRY = Path("/path/to/scratch/dynamics_embedding_scope/registry_dynemb_zeroshot.yaml")
TYPE_TITLE = {"grid2d": "2D grid", "grid3d": "3D grid", "mesh2d": "2D mesh", "surface3d": "surface",
              "volume3d": "volume"}
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
ARIADNE_TAGS = ("pre", "ft", "pre_sample", "ft_sample")    # <out>/ariadne/<tag>: dataset / per-sample normalization
# (ft_sample_nt, the normalization test's joint arm-C fine-tune on RiemannCurved / PDEBench CNS, stays out of the figures)
STY = {"ari": ("#e34948", "o"), "ari_ft": ("#eb6834", "D"), "ari_s": ("#b0186e", "h"), "ari_sft": ("#e87ba4", "p"), "siren": ("#2a78d6", "s"), "sirenf": ("#2a78d6", "x"),
       "siren8": ("#1baf7a", "^"), "sirenq": ("#008300", "v"), "sirenqf": ("#008300", "x"), "meta": ("#6250d6", "P")}


# 12 Nov 2026 (user): one metric everywhere: the mean over the fields of each field's relative L1 (pooled over
# items and points). True restores the old 3D-grid headline (one sum over the fields), kept for reproduction.
POOL_3D = False
_POOL_FIELDS = False      # report: True while summarizing a 3D grid (tab:main's headline pools over its fields)


def pooled(rows, get):
    """rows -> (the reported relative L1 %, per-field dict, n items); get(row) -> (fields, abs_err, abs_true) or None
    (row skipped). Fields with NaN sums (invalid) are skipped. The reported error is tab:main's headline (eval_joint.py):
    while _POOL_FIELDS (3D grids) one sum over the fields (sum |error| / sum |truth| in physical units), else the mean
    over fields of each field's pooled error; the field mean stays the mean of the per-field dict (user request 6 Nov
    2026: every reported error in tab:main's metric)."""
    E, T, n = defaultdict(float), defaultdict(float), 0
    for r in rows:
        g = get(r)
        if g is None:
            continue
        n += 1
        for f, e, t in zip(*g):
            if e is not None and t is not None and e == e and t == t:
                E[f] += e
                T[f] += t
    per = {f: 100.0 * E[f] / T[f] for f in E if T[f] > 0}
    if not per:
        return None, per, n
    if _POOL_FIELDS:
        return 100.0 * sum(E[f] for f in per) / sum(T[f] for f in per), per, n
    return float(np.mean(list(per.values()))), per, n


def entropy_bits(counts):
    c = np.asarray(counts, np.float64)
    p = c[c > 0] / max(c.sum(), 1.0)
    return float(-(p * np.log2(p)).sum()) if p.size else 0.0


def med(v):
    v = [x for x in v if x is not None]
    return float(np.median(v)) if v else None


def tmean(v):
    """Times are reported as means over the items (since 6 Nov, user: the INR section like the paper's Table 1)."""
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


def job_starts(rows):
    """code_opt_eval rows in file order -> per row, whether it starts a job (the first row, and wherever the item index
    decreases: every job runs its items in ascending order). A job's first item carries its warm-up (eager: 1.5-4x the
    other items' time on the 2D sets), so the optimized tokens' mean times leave those rows out (as Table 1)."""
    out, prev = [], None
    for r in rows:
        out.append(prev is None or r["item"] < prev)
        prev = r["item"]
    return out


def opt_time(secs, starts):
    """The mean per-item time without the job-start rows (all rows if every row starts a job)."""
    v = [t for t, s0 in zip(secs, starts) if not s0]
    return tmean(v if v else secs)


def regime(rate, typ):
    if rate.startswith("blk"):
        return "trained" if rate == MAIN_RATE[typ] else "untrained"
    return "trained" if int(rate[1:]) in (16, 32, 64) else "untrained"


def summarize_ariadne(root, tag, name, typ, items=None):
    out = {}
    d = Path(root) / "ariadne" / tag / name
    for f in (sorted(d.glob("*.jsonl")) if d.exists() else []):
        rate = f.stem
        rows = read_jsonl(f)
        if items is not None:                       # opt-in: only these test items (paired comparisons)
            rows = [r for r in rows if r["item"] in items]
        if not rows:
            continue
        m, per, n = pooled(rows, lambda r: ([x["field"] for x in r["fields"]], [x["abs_err"] for x in r["fields"]],
                                            [x["abs_true"] for x in r["fields"]]))
        bits = sum(r["bits"] for r in rows)
        pf = sum(r["points"] * r["n_valid"] for r in rows)
        H = None
        hs = sorted(d.glob(f"{rate}_codes_*.npz"))
        if hs:
            mo = sum(np.load(h)["morph"] for h in hs)
            am = sum(np.load(h)["amp"] for h in hs)
            H = entropy_bits(mo) + entropy_bits(am)
        tm = [r["timing"] for r in rows]
        # CPU work of a new sample. Encoder side (since 6 Nov, user: "for any Ariadne results, the encode time only"):
        # the leaf tree, the windows (leaf tables, kNN leaf graph), per-sample constants; JointTokenizer.tokens reads
        # nothing else. The PoU pairs are the decoder's: they count only where the encoding decodes (optimized tokens).
        egeo = [t.get("tree", 0) + t.get("windows", 0) + t.get("tree_pairs_other", 0) + t.get("norm", 0) for t in tm]
        geo = [g + t.get("pairs", 0) for g, t in zip(egeo, tm)]
        built = [g for g, t in zip(geo, tm) if not t.get("geometry_reused")]
        ebuilt = [g for g, t in zip(egeo, tm) if not t.get("geometry_reused")]
        pts = [r["points"] for r in rows]
        out[rate] = dict(rate=rate, n_max=int(rate[1:]) if rate.startswith("n") else None, regime=regime(rate, typ),
                         mean_relL1=m, per_field=per, n_items=n, bpp=bits / pf, bits_item=bits / n,
                         points_item=float(np.mean(pts)),
                         tokens_item=float(np.mean([r["tokens_per_field"] * r["n_valid"] for r in rows])),
                         token_entropy=H, bpp_entropy=None if H is None else bits / pf * H / TOKEN_BITS,
                         t_encode=tmean([t["encode"] for t in tm]), t_decode=tmean([t["decode"] for t in tm]),
                         t_prep=tmean([t["prep"] for t in tm]), t_geometry=tmean(ebuilt) if ebuilt else tmean(egeo),
                         t_geometry_full=tmean(built) if built else tmean(geo),
                         t_tree=tmean([t.get("tree") for t in tm if not t.get("geometry_reused")]),
                         t_pairs=tmean([t.get("pairs") for t in tm if not t.get("geometry_reused")]),
                         t_windows=tmean([t.get("windows", 0) for t in tm]), geometry_built_items=len(built),
                         t_decode_per_point=tmean([t["decode"] / p for t, p in zip(tm, pts)]),
                         pairs_per_point=med([t.get("pairs_n", 0) / max(t.get("queries", 1), 1) for t in tm]),
                         gpu=sorted({r["meta"]["gpu"] for r in rows}), ckpt=rows[0]["ckpt"]["path"],
                         live_workers=None)
    return out


def code_opt_gpu(name):
    """GPU of the four-setting table's job for this dataset (first line of its log)."""
    for f in sorted((CODE_OPT.parent / "logs").glob("co_*.out")):
        try:
            head = f.read_text(errors="ignore")[:20000]
        except OSError:
            continue
        if f" {name}" in head or f",{name}" in head or f"={name}" in head:
            return head.splitlines()[0].split(",")[0].strip()
    return None


def summarize_code_opt(name, items, main_bpp, root=None):
    """The four-setting table's per-item records (code_opt_eval.py: the same items, n32 / trained blocks). Datasets
    outside it (the unseen 2D sets): the same recipe run here, <root>/code_opt_pre/a200s (inr_codeopt.sbatch, RTX 4090)."""
    f, gpu = CODE_OPT / f"{name}.jsonl", None
    if not f.exists() and root is not None:
        f, gpu = Path(root) / "code_opt_pre" / "a200s" / f"{name}.jsonl", "NVIDIA GeForce RTX 4090"
    if not f.exists():
        return {}
    rows = [r for r in read_jsonl(f) if r["item"] in set(items)]
    gpu = gpu or code_opt_gpu(name)
    out = {}
    for s in ("quant", "quant_opt", "cont", "cont_opt"):
        m, per, n = pooled(rows, lambda r: ([x["field"] for x in r["records"][s]],
                                            [x["abs_err"] for x in r["records"][s]],
                                            [x["abs_true"] for x in r["records"][s]]))
        sec = []
        for r in rows:
            dd = r["diag"]
            enc = sum(x["seconds"]["encode_decode"] for x in dd)
            extra = (sum(x["seconds"]["quant_opt"] for x in dd) if s == "quant_opt" else
                     sum(x["seconds"]["cont_opt"] for x in dd) if s == "cont_opt" else 0.0)
            sec.append(enc + extra)
        out[s] = dict(mean_relL1=m, per_field=per, n_items=n, t_encode=opt_time(sec, job_starts(rows)), gpu=gpu,
                      bpp=main_bpp if s.startswith("quant") else main_bpp * 288 / TOKEN_BITS)
    return out


def code_opt_retime(root, name, ref):
    """The RTX 4090 re-timing of the optimized tokens (code_opt_eval.py on 2 items, cont_opt skipped: quant_opt anneals
    from the encoder's continuous embedding and never reads it) -> replaces t_encode of ref['quant_opt'] and checks
    that the re-run items reproduce the four-setting table's errors."""
    f = Path(root) / "code_opt_timing" / f"{name}.jsonl"
    if not f.exists() or "quant_opt" not in ref:
        return
    rows = read_jsonl(f)
    sec = [sum(x["seconds"]["encode_decode"] + x["seconds"]["quant_opt"] for x in r["diag"]) for r in rows]
    orig = {r["item"]: r for r in read_jsonl(CODE_OPT / f"{name}.jsonl")}
    dev = []
    for r in rows:
        o = orig.get(r["item"])
        if o:
            dev.append(abs(r["item_mean_relL1"]["quant_opt"] / o["item_mean_relL1"]["quant_opt"] - 1))
    ref["quant_opt"].update(t_encode_original=ref["quant_opt"]["t_encode"], gpu_original=ref["quant_opt"]["gpu"],
                            t_encode=opt_time(sec, job_starts(rows)), gpu="NVIDIA GeForce RTX 4090",
                            retime_items=[r["item"] for r in rows],
                            retime_rel_dev=max(dev) if dev else None)


def summarize_code_opt_ft(root, name):
    """Optimized tokens of the per-dataset fine-tuned model at several budgets (<root>/code_opt_ft/<variant>/<name>.jsonl,
    inr_codeopt.sbatch: code_opt_eval.py, RTX 4090) -> {variant: point}. t_encode = GPU encoder + optimization per item
    (code_opt_retime's convention; the CPU geometry is added where the codecs are compared). quant_relL1 = the same rows'
    encoder tokens, a check against <root>/ariadne/ft."""
    out = {}
    for v, lab in CODE_OPT_FT:
        f = Path(root) / "code_opt_ft" / v / f"{name}.jsonl"
        rows = read_jsonl(f) if f.exists() else []
        if not rows:
            continue
        pts = {s: pooled(rows, lambda r: ([x["field"] for x in r["records"][s]], [x["abs_err"] for x in r["records"][s]],
                                          [x["abs_true"] for x in r["records"][s]])) for s in ("quant", "quant_opt")}
        sec = [sum(x["seconds"]["encode_decode"] + x["seconds"]["quant_opt"] for x in r["diag"]) for r in rows]
        out[v] = dict(variant=v, label=lab, mean_relL1=pts["quant_opt"][0], per_field=pts["quant_opt"][1],
                      n_items=pts["quant_opt"][2], items=sorted(r["item"] for r in rows),
                      t_encode=opt_time(sec, job_starts(rows)),
                      quant_relL1=pts["quant"][0], ckpt=rows[0]["settings"]["ckpt"], settings=rows[0]["settings"])
    return out


def summarize_siren(root, name, items=None):
    """{'<tag>|<rate storage>|<scored storage>': {rate: {steps: point}}} from <root>/siren/**/<name>/<rate>.jsonl
    (test split). Encoding time of a point = the fit (+ its quantization-aware steps for a '...qat' storage).
    items (opt-in): only these test items (paired comparisons)."""
    out = {}
    base = Path(root) / "siren"
    for f in (sorted(base.glob(f"**/{name}/*.jsonl")) if base.exists() else []):
        if f.stem.endswith(("_calib", "_val")):     # hyperparameter choices on calib / val items, not results
            continue
        tag = str(f.parent.parent.relative_to(base))
        grp = defaultdict(list)
        for r in read_jsonl(f):
            if items is None or r["item"] in items:
                grp[(r["rate_storage"], r["rate"], r["steps"])].append(r)
        for (rs, rate, S), rr in grp.items():
            for st in sorted({k for r in rr for k in r["err"]}):
                if st not in (rs, rs + "qat", "fp16f"):
                    continue
                m, per, n = pooled(rr, lambda r: (r["fields"], r["err"][st]["abs_err"], r["err"][st]["abs_true"])
                                   if st in r["err"] else None)
                pf = sum(r["points"] * r["n_valid"] for r in rr)
                qat = st.endswith("qat")
                solo = [r for r in rr if r["batch"] == 1]
                out.setdefault(f"{tag}|{rs}|{st}", {}).setdefault(rate, {})[S] = dict(
                    tag=tag, rate_storage=rs, storage=st, rate=rate, steps=S, mean_relL1=m, per_field=per, n_items=n,
                    bpp=sum((r.get("bits_st") or {}).get(st, r["bits"]) for r in rr) / pf,
                    bits_item=float(np.mean([(r.get("bits_st") or {}).get(st, r["bits"]) for r in rr])),
                    target_bits_item=float(np.mean([r["target_bits"] for r in rr])),
                    width=med([r["width"] for r in rr]), depth=rr[0]["depth"], params=med([r["params"] for r in rr]),
                    t_encode=tmean([r["t_fit"] + ((r.get("t_qat") or 0) if qat else 0) for r in solo]),
                    t_encode_amortized=tmean([(r["t_fit"] + ((r.get("t_qat") or 0) if qat else 0)) / r["batch"]
                                            for r in rr]),
                    batch=med([r["batch"] for r in rr]), solo_items=len(solo),
                    t_decode=tmean([(r["t_decode"].get(st) or 0) / r["batch"] for r in rr]),
                    t_decode_per_point=tmean([(r["t_decode"].get(st) or 0) / r["batch"] / r["points"] for r in rr]),
                    gpu=sorted({r["meta"]["gpu"] for r in rr}), cfg=rr[0]["cfg"])
    return out


def summarize_neurcomp(root, name):
    """Neurcomp (inr_neurcomp.py; <root>/neurcomp/<tag>/<name>/<rate>.jsonl, tag 'paper' = the published recipe, 'long'
    = step-matched) -> {tag: {rate: point}}: per rate the cluster-bit setting with the lowest pooled error on items
    run with every setting of that tag. t_encode = training + k-means per item (mean), all fields."""
    out = {}
    base = Path(root) / "neurcomp"
    for f in (sorted(base.glob(f"*/{name}/*.jsonl")) if base.exists() else []):
        tag, rate = f.parent.parent.name, f.stem
        rows = read_jsonl(f)
        by_b = defaultdict(list)
        for r in rows:
            by_b[r["cluster_bits"]].append(r)
        best = None
        for b, rr in by_b.items():
            m, per, n = pooled(rr, lambda r: ([x["field"] for x in r["fields"]], [x["abs_err"] for x in r["fields"]],
                                              [x["abs_true"] for x in r["fields"]]))
            pf = sum(r["points"] * r["n_fields"] for r in rr)
            p = dict(tag=tag, rate=rate, cluster_bits=b, mean_relL1=m, per_field=per, n_items=n,
                     bpp=sum(r["bits"] for r in rr) / pf, width=med([r["width"] for r in rr]),
                     t_encode=tmean([r["timing"]["encode"] for r in rr]),
                     t_train=tmean([r["timing"]["train"] for r in rr]),
                     t_kmeans=tmean([r["timing"]["compress"] for r in rr]), passes=rr[0].get("passes", 75),
                     gpu=sorted({r["meta"]["gpu"] for r in rr}), items=sorted(r["item"] for r in rr))
            if m is not None and (best is None or m < best["mean_relL1"]):
                best = p
        if best:
            out.setdefault(tag, {})[rate] = best
    return out


def summarize_meta(root, name):
    """{'<tag>|k<k>': {S: {b: point}}} from <root>/meta/<tag>/<name>/k<k>/eval.jsonl (test items)."""
    out = {}
    base = Path(root) / "meta"
    for f in (sorted(base.glob(f"*/{name}/k*/eval.jsonl")) if base.exists() else []):
        tag, k = f.parent.parent.parent.name, int(f.parent.name[1:])
        rows = read_jsonl(f)
        if not rows:
            continue
        ck = meta_ckpt_info(f.parent / "model.pt")
        for key in rows[0]["res"]:
            S, b = rows[0]["res"][key]["S"], rows[0]["res"][key]["b"]
            m, per, n = pooled(rows, lambda r: (r["fields"], r["res"][key]["abs_err"], r["res"][key]["abs_true"]))
            pf = sum(r["points"] * r["n_valid"] for r in rows)
            H = None
            if b is not None:
                hs = sorted(f.parent.glob(f"hist_S{S}_b{b}_[0-9]*.npy"))
                if hs:
                    h = sum(np.load(x) for x in hs)
                    H = float(sum(entropy_bits(row) for row in h))          # bits per patch (sum over dimensions)
            out.setdefault(f"{tag}|k{k}", {}).setdefault(str(S), {})[str(b)] = dict(
                tag=tag, k=k, S=S, b=b, mean_relL1=m, per_field=per, n_items=n,
                bpp=None if b is None else sum(r["res"][key]["bits"] for r in rows) / pf,
                bpp_entropy=None if H is None else sum(r["patches"] for r in rows) * H / pf,
                patches_item=float(np.mean([r["patches"] for r in rows])),
                t_encode=tmean([r["t_encode"][str(S)] for r in rows]),
                t_decode=tmean([r["res"][key]["t_decode"] for r in rows]),
                t_decode_per_point=tmean([r["res"][key]["t_decode"] / r["points"] for r in rows]),
                gpu=sorted({r["meta"]["gpu"] for r in rows}), **ck)
    return out


def meta_ckpt_info(path):
    try:
        import torch
        ck = torch.load(path, map_location="cpu", weights_only=False)
        ar = ck.get("args") or {}
        return dict(base_params=ck.get("n_params"), t_train=ck.get("t_train"), train_step=ck.get("step"),
                    width=ar.get("width"), depth=ar.get("depth"), patch=ar.get("patch"), inner=ar.get("inner"))
    except Exception:                                    # noqa: BLE001
        return {}


def write_json(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    tmp.replace(path)


def cmd_report(a):
    global _REPORT, _POOL_FIELDS
    _REPORT = True                                  # EXCLUDE_ITEMS apply from here on
    from ariadne.joint.registry import load_registry
    reg = load_registry()
    zreg = load_registry(ZS_REGISTRY) if ZS_REGISTRY.exists() else None    # the unseen 2D sets' entries
    render = Path(a.render)
    render.mkdir(parents=True, exist_ok=True)
    summary = dict(created=time.strftime("%Y-%m-%dT%H:%M:%S"), root=str(a.out), siren_tag=a.siren_tag,
                   meta_tag=a.meta_tag,
                   metric="mean_relL1 = tab:main's headline (eval_joint.py): on 3D grids the relative L1 pooled over the "
                          "dynamic fields (one sum |error| / sum |truth| in physical units), elsewhere the mean over fields "
                          "of each field's pooled relative L1; per_field holds every field's own error (since 6 Nov 2026; "
                          "before, the mean over fields on every data type)",
                   datasets={})
    for name in HELDOUT + INDIST + SHARP_ZS + SHARP_TRAIN + TABMAIN_REST:
        e = reg[name] if name in reg.names("all") else (zreg[name] if zreg is not None else None)
        p = Path(a.out) / "ariadne" / "pre" / name / f"{MAIN_RATE[e['type']]}.jsonl" if e else None
        if e is None or not p.exists():               # an extension dataset not run (yet)
            continue
        typ = e["type"]
        _POOL_FIELDS = POOL_3D and typ == "grid3d"
        D = dict(name=NAMES[name], type=typ, main_rate=MAIN_RATE[typ], fields=e["fields"], role=e["role"])
        D["ariadne"] = {k: v for k, v in ((t, summarize_ariadne(a.out, t, name, typ)) for t in ARIADNE_TAGS) if v}
        D["items"] = sorted(r["item"] for r in read_jsonl(p))
        main = D["ariadne"].get("pre", {}).get(MAIN_RATE[typ])
        D["ariadne_opt"] = summarize_code_opt(name, D["items"], main["bpp"], a.out) if main else {}
        code_opt_retime(a.out, name, D["ariadne_opt"])
        D["siren"] = summarize_siren(a.out, name, items=set(D["items"]))   # Ariadne's items (a full-test SIREN
        # run, elasticity rubber's, adds rows for other items: tabmain_inr.json reports it separately)
        merge_timing(D, a)
        D["meta"] = summarize_meta(a.out, name)
        D["ariadne_opt_ft"] = summarize_code_opt_ft(a.out, name)
        D["paired"] = paired_view(a, name, typ, D)
        D["neurcomp"] = summarize_neurcomp(a.out, name)
        summary["datasets"][name] = D
    _POOL_FIELDS = False
    write_json(render / "summary.json", summary)
    for name, D in summary["datasets"].items():
        if D["ariadne"] or D["siren"] or D["meta"]:
            fig_rd([D], render / f"rd_{name}", a, width=3.4)
            fig_enctime([D], render / f"enctime_{name}", a, width=3.4)
    for group, names in (("all", HELDOUT), ("indist", INDIST), ("sharp_zs", SHARP_ZS), ("sharp_train", SHARP_TRAIN),
                         ("tabmain_rest", TABMAIN_REST)):
        Ds = [summary["datasets"][n] for n in names if n in summary["datasets"] and summary["datasets"][n]["ariadne"]]
        if Ds:
            fig_rd(Ds, render / f"rd_{group}", a, width=7.0, ncols=3 if len(Ds) <= 6 else 4)
            fig_enctime(Ds, render / f"enctime_{group}", a, width=7.0, ncols=3 if len(Ds) <= 6 else 4)
    (render / "table_timing.md").write_text(table_timing(summary, a))
    (render / "table_main.md").write_text(table_main(summary, a))
    (render / "table_results.md").write_text(table_results(summary, a))
    (render / "table_ft_siren.md").write_text(table_ft_siren(summary, a))
    (render / "table_mhd256.md").write_text(table_mhd256(a))
    Ps = [D for D in summary["datasets"].values() if D.get("paired")]
    if Ps:                                    # optimized tokens of the fine-tuned model, every codec on their items
        fig_enctime_opt_ft(Ps, render / "enctime_opt_ft", a)
        (render / "table_opt_ft.md").write_text(table_opt_ft(summary, a))
    log(f"[report] -> {render}")


def paired_view(a, name, typ, D):
    """Every codec on the items of the fine-tuned model's optimized-token runs (D['ariadne_opt_ft']; all test items of
    the 2D sets, every 4th / 2nd on the 3D grids / surfaces / volumes): Ariadne pre-trained and fine-tuned (encoder
    tokens), the pre-trained model's optimized tokens (four-setting table), every SIREN variant and budget. Times are
    the full summary's (SIREN: its single-item timing runs; Ariadne: the means over all items). None without runs."""
    vs = D.get("ariadne_opt_ft") or {}
    if not vs:
        return None
    S = set.intersection(*(set(p["items"]) for p in vs.values()))
    mr = D["main_rate"]
    P = dict(items=sorted(S), n_items=len(S), all_items=len(D["items"] or []),
             variant_items={v: p["n_items"] for v, p in vs.items()}, ariadne={}, opt_ft={})
    for tag in ("pre", "ft"):
        sub, full = summarize_ariadne(a.out, tag, name, typ, items=S).get(mr), D["ariadne"].get(tag, {}).get(mr)
        if sub and full:
            sub.update({k: full.get(k) for k in ("t_encode", "t_decode", "t_prep", "t_geometry", "t_geometry_full")})
            P["ariadne"][tag] = sub
    geo = (P["ariadne"].get("ft") or P["ariadne"].get("pre") or {})
    P["t_geometry"] = (geo.get("t_geometry") or 0) + (geo.get("t_prep") or 0)    # tokens: encoder-side CPU work
    P["t_geometry_opt"] = ((geo.get("t_geometry_full") or geo.get("t_geometry") or 0)  # optimizers: + the PoU pairs
                           + (geo.get("t_prep") or 0))
    main = D["ariadne"].get("pre", {}).get(mr)
    P["ariadne_opt"] = summarize_code_opt(name, sorted(S), main["bpp"], a.out) if main else {}
    if P["ariadne_opt"].get("quant_opt") and D["ariadne_opt"].get("quant_opt"):
        P["ariadne_opt"]["quant_opt"].update({k: D["ariadne_opt"]["quant_opt"][k] for k in ("t_encode", "gpu")})
    for v, p in vs.items():                   # the variants' runs restricted to the common items
        if p["n_items"] == len(S):
            P["opt_ft"][v] = dict(p)
        else:
            rows = [r for r in read_jsonl(Path(a.out) / "code_opt_ft" / v / f"{name}.jsonl") if r["item"] in S]
            m, per, n = pooled(rows, lambda r: ([x["field"] for x in r["records"]["quant_opt"]],
                                                [x["abs_err"] for x in r["records"]["quant_opt"]],
                                                [x["abs_true"] for x in r["records"]["quant_opt"]]))
            P["opt_ft"][v] = dict(p, mean_relL1=m, per_field=per, n_items=n, items=sorted(S))
    sir = summarize_siren(a.out, name, items=S)
    for key, rates in sir.items():            # single-item fit times from the full summary (merge_timing)
        for rate, bys in rates.items():
            for st, v in bys.items():
                fv = D["siren"].get(key, {}).get(rate, {}).get(st)
                if fv:
                    v.update({k: fv.get(k) for k in ("t_encode", "t_decode", "t_decode_per_point")})
    P["siren"] = sir
    return P


# ── curve selection ─────────────────────────────────────────────────────────
SIREN_VARIANTS = (   # (config under <siren_tag>/, scored storage, style, label)
    ("fp16", "fp16", "siren", "SIREN (COIN), fp16, bounding-box coordinates"),
    ("fp16", "fp16f", "sirenf", "SIREN, fp16 + fp32 first layer"),
    ("fp16q", "fp16", "sirenq", "SIREN, fp16, quantile-warped coordinates"),
    ("fp16q", "fp16f", "sirenqf", "SIREN, quantile warp, fp16 + fp32 first layer"),
    ("int8m", "int8mqat", "siren8", "SIREN, mixed 8-bit + quantization-aware"),
)


def siren_curve(D, a, cfg, storage):
    """{rate: {steps: point}} of the SIREN config `<siren_tag>/<cfg>` scored with `storage`."""
    rs = "fp16" if storage == "fp16f" else (storage[:-3] if storage.endswith("qat") else storage)
    return D["siren"].get(f"{a.siren_tag}/{cfg}|{rs}|{storage}", {})


def merge_timing(D, a):
    """Items fitted in one batch have no single-item time: take it from the timing runs (<timing_tag>/<cfg>, the same
    configuration fitted alone on a few items)."""
    for key, rates in D["siren"].items():
        tag, rs, st = key.split("|")
        if not tag.startswith(a.siren_tag + "/"):
            continue
        tk = f"{a.timing_tag}/{tag.split('/', 1)[1]}|{rs}|{st}"
        for rate, bys in rates.items():
            for S, v in bys.items():
                if v["t_encode"] is None:
                    tv = D["siren"].get(tk, {}).get(rate, {}).get(S)
                    if tv and tv["t_encode"] is not None:
                        v.update(t_encode=tv["t_encode"], t_decode=tv["t_decode"],
                                 t_decode_per_point=tv["t_decode_per_point"], timing_from=tk,
                                 timing_items=tv["solo_items"])


def best_budget(bys):
    """{steps: point} -> the point of the step budget with the lowest error (longer fits are not always better: on
    MHD 4k steps beat 16k; an encoder that tries its budgets keeps the best)."""
    pts = [v for v in bys.values() if v.get("mean_relL1") is not None]
    return min(pts, key=lambda p: p["mean_relL1"]) if pts else None


def best_steps(curve):
    """Per rate the point of the best step budget -> sorted by bpp."""
    pts = [best_budget(v) for v in curve.values() if v]
    return sorted([p for p in pts if p is not None], key=lambda p: p["bpp"])


def meta_models(D, a):
    """{k: byS} of the meta-INR shown: per latent size the rerun tag (--meta-tag2, where the main run's meta-training
    diverged; JOBS.txt) if it has results, else --meta-tag."""
    out = {}
    for tag in (a.meta_tag, a.meta_tag2):
        for key, byS in D["meta"].items():
            t, k = key.split("|")
            if t == tag:
                out[int(k[1:])] = byS
    return out


def meta_curves(D, a, S=None):
    """Per latent size k (meta_models): the quantized points at extra-step count S (None = the largest) for bit depth
    a.meta_bits -> list sorted by bpp; plus all (k, b) points for the Pareto front."""
    main, allp = [], []
    for k, byS in meta_models(D, a).items():
        s = str(max(int(x) for x in byS)) if S is None else str(S)
        if s not in byS:
            continue
        for b, p in byS[s].items():
            if b == "None" or p["mean_relL1"] is None:
                continue
            allp.append(p)
            if int(b) == a.meta_bits:
                main.append(p)
    return sorted(main, key=lambda p: p["bpp"]), pareto(allp)


def pareto(pts):
    out, best = [], float("inf")
    for p in sorted(pts, key=lambda p: p["bpp"]):
        if p["mean_relL1"] < best:
            out.append(p)
            best = p["mean_relL1"]
    return out


# ── figures ─────────────────────────────────────────────────────────────────
def plt_setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 7, "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
                         "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
                         "ytick.major.size": 2.5, "pdf.fonttype": 42})
    return plt


def style_log_axes(ax, xs, ys, xlabel, ylabel, xfmt=None):
    from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter
    ax.set_xscale("log")
    ax.set_yscale("log")
    ys = [y for y in ys if y]
    xs = [x for x in xs if x]
    lo, hi = min(ys) / 1.4, max(ys) * 1.5
    ax.set_ylim(lo, hi)
    ax.set_xlim(min(xs) / 1.6, max(xs) * 1.6)
    yt = [v for v in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100) if lo <= v <= hi]
    if len(yt) < 3:
        yt = [v for v in (0.01, 0.015, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3, 5, 7, 10,
                          15, 20, 30, 50, 70, 100) if lo <= v <= hi]
    ax.yaxis.set_major_locator(FixedLocator(yt))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5) if xfmt is None else (1,)))
    ax.xaxis.set_major_formatter(FuncFormatter(xfmt or (lambda v, _: f"{v:g}")))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(labelsize=6.3)
    ax.grid(True, which="major", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_xlabel(xlabel, fontsize=6.8)
    ax.set_ylabel(ylabel, fontsize=6.8)


def ari_points(D, tag):
    pts = [p for p in D["ariadne"].get(tag, {}).values() if p["mean_relL1"] is not None]
    return sorted(pts, key=lambda p: p["bpp"])


def fig_rd(Ds, path, a, width=3.4, ncols=1):
    plt = plt_setup()
    from matplotlib.lines import Line2D
    n = len(Ds)
    nrows = -(-n // ncols)
    fig, axs = plt.subplots(nrows, ncols, figsize=(width, 2.35 * nrows + 0.75), squeeze=False)
    present = {}
    for ax, D in zip(axs.ravel(), Ds):
        xs, ys = [], []

        def line(pts, key, lw=1.2, ls="-", label=None, open_untrained=False, ms=3.6, xkey="bpp"):
            pts = [p for p in pts if p.get(xkey) and p.get("mean_relL1")]
            if not pts:
                return
            c, mk = STY[key]
            ax.plot([p[xkey] for p in pts], [p["mean_relL1"] for p in pts], color=c, lw=lw, ls=ls, zorder=3)
            for p in pts:
                op = open_untrained and p.get("regime") == "untrained"
                ax.plot(p[xkey], p["mean_relL1"], marker=mk, ms=ms, color=c, mec=c, mew=0.8, ls="none",
                        mfc="white" if (op or ls != "-") else c, zorder=4)
            xs.extend(p[xkey] for p in pts)
            ys.extend(p["mean_relL1"] for p in pts)
            if label:
                present[label] = (c, mk, lw, ls)

        pre = ari_points(D, "pre")
        line(pre, "ari", lw=1.7, label="Ariadne, pre-trained (open: leaf size not trained)", open_untrained=True)
        line(pre, "ari", lw=0.8, ls=(0, (3, 1.6)), label="Ariadne, pre-trained, entropy-coded", xkey="bpp_entropy",
             ms=2.6)
        line(ari_points(D, "ft"), "ari_ft", lw=1.3, label="Ariadne, fine-tuned per dataset", open_untrained=True)
        line(ari_points(D, "pre_sample"), "ari_s", lw=1.3, label="Ariadne, pre-trained, per-sample normalization",
             open_untrained=True)
        line(ari_points(D, "ft_sample"), "ari_sft", lw=1.3,
             label="Ariadne, per-sample normalization, fine-tuned per dataset", open_untrained=True)
        qo = D.get("ariadne_opt", {}).get("quant_opt")
        if qo and qo["mean_relL1"]:
            ax.plot(qo["bpp"], qo["mean_relL1"], marker="*", ms=8, color=STY["ari"][0], mec="white", mew=0.5,
                    ls="none", zorder=6)
            xs.append(qo["bpp"])
            ys.append(qo["mean_relL1"])
            present["Ariadne, optimized tokens"] = (STY["ari"][0], "*", 0, "none")
        for cfg, st, key, lab in SIREN_VARIANTS:
            line(best_steps(siren_curve(D, a, cfg, st)), key, lw=1.2 if cfg == "fp16" else 1.0, label=lab)
        mm, mp = meta_curves(D, a)
        line(mm, "meta", label=f"meta-learned INR (COIN++), {a.meta_bits}-bit latents")
        line(meta_curves(D, a, S=0)[0], "meta", lw=0.8, ls=(0, (1, 1.2)),
             label=f"meta-learned INR, meta-learned steps only")
        if xs:
            style_log_axes(ax, xs, ys, "bits per point and field", "relative $L^1$ error (%)")
        ax.set_title(f"{D['name']} ({TYPE_TITLE[D['type']]})", fontsize=7.3, color=INK, loc="left")
    for ax in axs.ravel()[n:]:
        ax.axis("off")
    hs = [Line2D([], [], color=c, lw=lw, ls=ls if ls != "none" else "none", marker=mk, ms=7 if mk == "*" else 3.6,
                 mfc="white" if (ls not in ("-", "none")) else c, mec=c if mk != "*" else "white", label=lab)
          for lab, (c, mk, lw, ls) in present.items()]
    fig.legend(handles=hs, loc="lower center", ncol=2 if ncols == 1 else 3, fontsize=5.9, frameon=False,
               handlelength=2.2, columnspacing=1.0, labelspacing=0.3, bbox_to_anchor=(0.5, 0.0))
    nl = -(-len(hs) // (2 if ncols == 1 else 3))
    fig.tight_layout(pad=0.3, w_pad=1.2, h_pad=1.0, rect=(0, (0.18 * nl + 0.1) / (2.35 * nrows + 0.75), 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(f"{path}.{ext}", facecolor="white", bbox_inches="tight", pad_inches=0.02, dpi=250)
    plt.close(fig)


def fmt_time(v, _=None):
    if v >= 3600:
        return f"{v / 3600:g} h"
    if v >= 60:
        return f"{v / 60:g} min"
    if v >= 1:
        return f"{v:g} s"
    return f"{v * 1e3:g} ms"


def fig_enctime(Ds, path, a, width=3.4, ncols=1):
    plt = plt_setup()
    from matplotlib.lines import Line2D
    n = len(Ds)
    nrows = -(-n // ncols)
    fig, axs = plt.subplots(nrows, ncols, figsize=(width, 2.35 * nrows + 0.75), squeeze=False)
    present = {}
    for ax, D in zip(axs.ravel(), Ds):
        xs, ys = [], []
        mr = D["main_rate"]

        def pts_line(pts, key, lw=1.2, ls="-", label=None, labels=None):
            pts = [p for p in pts if p[0] and p[1]]
            if not pts:
                return
            c, mk = STY[key]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=c, lw=lw, ls=ls, marker=mk, ms=3.6, mec=c,
                    mfc=c, zorder=3)
            if labels:
                for p, t in zip(pts, labels):
                    ax.annotate(t, (p[0], p[1]), xytext=(0, 4), textcoords="offset points", ha="center",
                                fontsize=4.8, color=c)
            xs.extend(p[0] for p in pts)
            ys.extend(p[1] for p in pts)
            if label:
                present[label] = (c, mk, lw, ls)

        for tag, key, lab in (("pre", "ari", "Ariadne, pre-trained"), ("ft", "ari_ft", "Ariadne, fine-tuned"),
                              ("pre_sample", "ari_s", "Ariadne, pre-trained, per-sample norm."),
                              ("ft_sample", "ari_sft", "Ariadne, per-sample norm., fine-tuned per dataset")):
            p = D["ariadne"].get(tag, {}).get(mr)
            if not p:
                continue
            c, mk = STY[key]
            full = p["t_encode"] + (p["t_geometry"] or 0) + (p["t_prep"] or 0)
            ax.plot([p["t_encode"], full], [p["mean_relL1"]] * 2, color=c, lw=0.8, zorder=3)
            ax.plot(p["t_encode"], p["mean_relL1"], marker=mk, ms=3.8, color=c, mfc="white", mec=c, ls="none", zorder=4)
            ax.plot(full, p["mean_relL1"], marker=mk, ms=3.8, color=c, mec=c, ls="none", zorder=4)
            xs += [p["t_encode"], full]
            ys.append(p["mean_relL1"])
            present[f"{lab} (open: GPU encoder only)"] = (c, mk, 0.8, "-")
        qo = D.get("ariadne_opt", {}).get("quant_opt")
        if qo and qo["mean_relL1"] and qo["t_encode"]:
            pm = D["ariadne"].get("pre", {}).get(mr) or {}
            tq = qo["t_encode"] + (pm.get("t_geometry_full") or pm.get("t_geometry") or 0) + (pm.get("t_prep") or 0)
            ax.plot(tq, qo["mean_relL1"], marker="*", ms=8, color=STY["ari"][0], mec="white", mew=0.5,
                    ls="none", zorder=6)
            xs.append(tq)
            ys.append(qo["mean_relL1"])
            present["Ariadne, optimized tokens"] = (STY["ari"][0], "*", 0, "none")
        for cfg, st, key, lab in SIREN_VARIANTS:
            cur = siren_curve(D, a, cfg, st).get(mr, {})
            P = sorted(((v["t_encode"], v["mean_relL1"], int(S)) for S, v in cur.items() if v["t_encode"]),
                       key=lambda q: q[2])
            first = (cfg, st) == ("fp16", "fp16")
            pts_line([(t, e) for t, e, _ in P], key, label=lab + (" (labels: fitting steps)" if first else ""),
                     labels=[f"{S:g}" for _, _, S in P] if first else None)
        mm = [p for p in meta_curves(D, a)[0]]
        target = (D["ariadne"].get("pre", {}).get(mr) or {}).get("bpp")
        if mm and target:
            kbest = min(mm, key=lambda p: abs(math.log(p["bpp"] / target)))["k"]
            byS = meta_models(D, a).get(kbest, {})
            P = sorted(((v[str(a.meta_bits)]["t_encode"], v[str(a.meta_bits)]["mean_relL1"], int(S))
                        for S, v in byS.items() if str(a.meta_bits) in v), key=lambda q: q[2])
            pts_line([(t, e) for t, e, _ in P], "meta", label="meta-learned INR, k nearest the rate (labels: extra steps)",
                     labels=[str(S) for _, _, S in P])
            ax.annotate(f"k = {kbest}", (P[-1][0], P[-1][1]), xytext=(4, -6), textcoords="offset points", fontsize=5.2,
                        color=STY["meta"][0])
        if xs:
            style_log_axes(ax, xs, ys, "encoding time per sample", "relative $L^1$ error (%)", xfmt=fmt_time)
            from matplotlib.ticker import FixedLocator
            lo, hi = ax.get_xlim()
            ax.xaxis.set_major_locator(FixedLocator([v for v in (1e-3, 1e-2, 0.1, 1, 10, 60, 600, 3600)
                                                     if lo <= v <= hi]))
        bpp = (D["ariadne"].get("pre", {}).get(mr) or {}).get("bpp")
        ax.set_title(f"{D['name']}" + (f", {bpp:.2f} bits/pt" if bpp else ""), fontsize=7.3, color=INK, loc="left")
    for ax in axs.ravel()[n:]:
        ax.axis("off")
    hs = [Line2D([], [], color=c, lw=lw, ls=ls if ls != "none" else "none", marker=mk, ms=7 if mk == "*" else 3.6,
                 mfc=c, mec=c if mk != "*" else "white", label=lab) for lab, (c, mk, lw, ls) in present.items()]
    fig.legend(handles=hs, loc="lower center", ncol=2 if ncols == 1 else 3, fontsize=5.9, frameon=False,
               handlelength=2.2, columnspacing=1.0, labelspacing=0.3, bbox_to_anchor=(0.5, 0.0))
    nl = -(-len(hs) // (2 if ncols == 1 else 3))
    fig.tight_layout(pad=0.3, w_pad=1.2, h_pad=1.0, rect=(0, (0.18 * nl + 0.1) / (2.35 * nrows + 0.75), 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(f"{path}.{ext}", facecolor="white", bbox_inches="tight", pad_inches=0.02, dpi=250)
    plt.close(fig)


OPT_FT_MARK = {"tokens": ("D", 3.8), "sweep": ("v", 4.2), "sweep3": ("^", 4.2), "a50": ("s", 3.6), "a200s": ("*", 7.5)}
OPT_FT_LABEL = {"tokens": "Ariadne, fine-tuned per dataset (line: best so far)",
                "sweep": "fine-tuned, optimized tokens: 1 sweep", "sweep3": "fine-tuned, optimized tokens: 3 sweeps",
                "a50": "fine-tuned, optimized tokens: 50 annealing steps",
                "a200s": "fine-tuned, optimized tokens: 200 annealing steps + 1 sweep"}


def siren_best(P, a):
    """The SIREN variant with the lowest error at its best step budget on P's items -> (point, label, step curve)."""
    mr, best, lab, cur_b = P["main_rate"], None, "", {}
    for cfg, st, key, l in SIREN_VARIANTS:
        cur = siren_curve(P, a, cfg, st).get(mr, {})
        v = best_budget(cur) if cur else None
        if v is not None and v["mean_relL1"] is not None and (best is None or v["mean_relL1"] < best["mean_relL1"]):
            best, lab, cur_b = dict(v, style=key, label=l), l, cur
    return best, lab, cur_b


def ft_points(P):
    """The fine-tuned model's points on P's items, encoding time incl. the CPU geometry of a new sample (tokens: the
    encoder side; optimized tokens: + the decoder's PoU pairs): (time, error, label) of its encoder tokens and of every
    optimized-token budget, sorted by time."""
    g, out = P["t_geometry"], []
    go = P.get("t_geometry_opt", g)
    ft = P["ariadne"].get("ft")
    if ft:
        out.append((ft["t_encode"] + g, ft["mean_relL1"], "tokens"))
    for v, p in P["opt_ft"].items():
        if p["mean_relL1"] is not None and p["t_encode"]:
            out.append((p["t_encode"] + go, p["mean_relL1"], v))
    return sorted(out)


def fig_enctime_opt_ft(Ds, path, a, ncols=4):
    """Error against encoding time per sample on the items of the fine-tuned model's optimized-token runs: SIREN's best
    variant over its step budgets, Ariadne pre-trained / fine-tuned tokens and their optimized tokens."""
    plt = plt_setup()
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator
    n = len(Ds)
    nrows = -(-n // ncols)
    fig, axs = plt.subplots(nrows, ncols, figsize=(7.0, 2.35 * nrows + 0.75), squeeze=False)
    present = {}
    for ax, D in zip(axs.ravel(), Ds):
        P = dict(D["paired"], main_rate=D["main_rate"])
        xs, ys = [], []
        best, lab, cur = siren_best(P, a)
        if best:
            pts = sorted((v["t_encode"], v["mean_relL1"], int(S)) for S, v in cur.items()
                         if v.get("t_encode") and v.get("mean_relL1"))
            c, mk = STY[best["style"]]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=c, lw=1.2, marker=mk, ms=3.4, zorder=3)
            for t, e, S in pts:
                ax.annotate(f"{S:g}", (t, e), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=4.6,
                            color=c)
            xs += [p[0] for p in pts]
            ys += [p[1] for p in pts]
            present[lab + " (labels: fitting steps)"] = (c, mk, 1.2, "-")
        g = P["t_geometry"]
        go = P.get("t_geometry_opt", g)
        pre, qo = P["ariadne"].get("pre"), (P.get("ariadne_opt") or {}).get("quant_opt")
        if pre:
            c, mk = STY["ari"]
            t0 = pre["t_encode"] + g
            ax.plot(t0, pre["mean_relL1"], marker=mk, ms=3.8, color=c, ls="none", zorder=4)
            xs.append(t0)
            ys.append(pre["mean_relL1"])
            present["Ariadne, pre-trained"] = (c, mk, 0, "none")
            if qo and qo.get("mean_relL1") and qo.get("t_encode"):
                ax.plot([t0, qo["t_encode"] + go], [pre["mean_relL1"], qo["mean_relL1"]], color=c, lw=0.8, ls=":",
                        zorder=3)
                ax.plot(qo["t_encode"] + go, qo["mean_relL1"], marker="*", ms=7, color=c, mec="white", mew=0.4,
                        ls="none", zorder=5)
                xs.append(qo["t_encode"] + go)
                ys.append(qo["mean_relL1"])
                present["Ariadne, pre-trained, optimized tokens (200 + sweep)"] = (c, "*", 0, "none")
        F = ft_points(P)
        if F:
            c = STY["ari_ft"][0]
            front, low = [], float("inf")                 # the best error reached so far, in time order
            for t, e, v in F:
                if e < low:
                    front.append((t, e))
                    low = e
            ax.plot([p[0] for p in front], [p[1] for p in front], color=c, lw=1.2, zorder=4)
            for t, e, v in F:
                mk, sz = OPT_FT_MARK[v]
                ax.plot(t, e, marker=mk, ms=sz, color=c, mec="white" if mk == "*" else c, mew=0.4, ls="none",
                        zorder=5)
                present[OPT_FT_LABEL[v]] = (c, mk, 0, "none")
            xs += [p[0] for p in F]
            ys += [p[1] for p in F]
        if xs:
            style_log_axes(ax, xs, ys, "encoding time per sample", "relative $L^1$ error (%)", xfmt=fmt_time)
            lo, hi = ax.get_xlim()
            ticks = [v for v in (1e-3, 1e-2, 0.1, 1, 10, 60, 600, 3600) if lo <= v <= hi]
            if math.log10(hi / lo) > 3.3:                 # wide axes: decades only (10 s and 1 min collide)
                ticks = [v for v in ticks if v not in (60, 3600)]
            ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.set_title(f"{D['name']} ({P['n_items']} items)", fontsize=7.3, color=INK, loc="left")
    for ax in axs.ravel()[n:]:
        ax.axis("off")
    hs = [Line2D([], [], color=c, lw=lw, ls=ls if ls != "none" else "none", marker=mk, ms=7 if mk == "*" else 3.6,
                 mfc=c, mec=c if mk != "*" else "white", label=lab) for lab, (c, mk, lw, ls) in present.items()]
    fig.legend(handles=hs, loc="lower center", ncol=3, fontsize=5.9, frameon=False, handlelength=2.2,
               columnspacing=1.0, labelspacing=0.3, bbox_to_anchor=(0.5, 0.0))
    nl = -(-len(hs) // 3)
    fig.tight_layout(pad=0.3, w_pad=1.2, h_pad=1.0, rect=(0, (0.18 * nl + 0.1) / (2.35 * nrows + 0.75), 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(f"{path}.{ext}", facecolor="white", bbox_inches="tight", pad_inches=0.02, dpi=250)
    plt.close(fig)


# ── tables ──────────────────────────────────────────────────────────────────
def ms(v):
    if v is None:
        return "--"
    return f"{v:.3g} s" if v >= 1 else f"{v * 1e3:.3g} ms"


def table_timing(summary, a):
    L = ["# Encoding and decoding time per sample at Ariadne's main rate", "",
         "Mean over the evaluated test items (optimized tokens: without each job's first, warm-up item). Ariadne: GPU encoder (`model.tokens`) and decoder (`model.decode_ctx`, "
         "all points), the encoder-side CPU geometry of a new sample (leaf tree + windows; 8 workers; built once for "
         "a fixed mesh / grid), batch preparation; the decoder's CPU PoU pairs in brackets in the decode column (the "
         "optimized tokens pay them while encoding). SIREN: the fit of one item alone (B = 1) at each step budget, "
         "decode = one forward pass over all points. Meta-INR: the meta-learned steps + extra Adam steps on the "
         "latents, decode = one forward pass. GPU: see the column.", ""]
    for name, D in summary["datasets"].items():
        mr = D["main_rate"]
        L += [f"## {D['name']} ({TYPE_TITLE[D['type']]}), rate level {mr}", "",
              "| method | bits / pt | rel. L1 (%) | encode / sample | decode / sample | decode / point | GPU |",
              "|---|---|---|---|---|---|---|"]
        for tag, lab in ARIADNE_LABELS:
            p = D["ariadne"].get(tag, {}).get(mr)
            if p:
                L.append(f"| {lab} | {p['bpp']:.3f} | {p['mean_relL1']:.3f} | {ms(p['t_encode'])} GPU + "
                         f"{ms(p['t_geometry'])} CPU geometry (encoder side) + {ms(p['t_prep'])} prep | "
                         f"{ms(p['t_decode'])} (+ {ms((p.get('t_geometry_full') or 0) - (p['t_geometry'] or 0))} "
                         f"CPU PoU pairs) | "
                         f"{p['t_decode_per_point'] * 1e9:.0f} ns | {', '.join(p['gpu'])} |")
        qo = D.get("ariadne_opt", {}).get("quant_opt")
        if qo:
            pm = D["ariadne"].get("pre", {}).get(mr) or {}
            L.append(f"| Ariadne, optimized tokens (four-setting table) | {qo['bpp']:.3f} | {qo['mean_relL1']:.3f} | "
                     f"{ms(qo['t_encode'])} GPU + {ms(pm.get('t_geometry_full'))} CPU geometry incl. PoU pairs + "
                     f"{ms(pm.get('t_prep'))} prep | as Ariadne | as Ariadne | {qo['gpu']} |")
        for cfg, st, _, lab in SIREN_VARIANTS:
            cur = siren_curve(D, a, cfg, st).get(mr, {})
            for S in sorted(cur, key=int):
                v = cur[S]
                L.append(f"| {lab}, {S} steps (w{v['width']:.0f} x {v['depth']}) | {v['bpp']:.3f} | "
                         f"{v['mean_relL1']:.3f} | {ms(v['t_encode'])} | {ms(v['t_decode'])} | "
                         f"{v['t_decode_per_point'] * 1e9:.0f} ns | {', '.join(v['gpu'])} |")
        mm = meta_curves(D, a)[0]
        target = (D["ariadne"].get("pre", {}).get(mr) or {}).get("bpp")
        if mm and target:
            kb = min(mm, key=lambda p: abs(math.log(p["bpp"] / target)))["k"]
            for S, v in sorted(meta_models(D, a).get(kb, {}).items(), key=lambda q: int(q[0])):
                p = v.get(str(a.meta_bits))
                if p:
                    L.append(f"| meta-INR k {kb}, {a.meta_bits}-bit, {S} extra steps | {p['bpp']:.3f} | "
                             f"{p['mean_relL1']:.3f} | {ms(p['t_encode'])} | {ms(p['t_decode'])} | "
                             f"{p['t_decode_per_point'] * 1e9:.0f} ns | {', '.join(p['gpu'])} |")
        L.append("")
    return "\n".join(L)


def time_to_match(cur, target):
    """Encoding time at which a SIREN step sweep {steps: point} first reaches error <= target (log-log interpolation
    between budgets) -> seconds or None."""
    P = sorted((v["t_encode"], v["mean_relL1"]) for v in cur.values() if v.get("t_encode") and v.get("mean_relL1"))
    if not P or target is None:
        return None
    if P[0][1] <= target:
        return P[0][0]
    for (t0, e0), (t1, e1) in zip(P, P[1:]):
        if e1 <= target < e0:
            f = math.log(e0 / target) / math.log(e0 / e1)
            return math.exp(math.log(t0) + f * math.log(t1 / t0))
    return None


ARIADNE_LABELS = (("pre", "Ariadne, pre-trained"), ("ft", "Ariadne, fine-tuned"),
                  ("pre_sample", "Ariadne, pre-trained, per-sample normalization"),
                  ("ft_sample", "Ariadne, per-sample normalization, fine-tuned per dataset"))


def table_main(summary, a):
    """One row per dataset at Ariadne's main rate: error and encoding time of every codec."""
    L = ["# Headline: error at Ariadne's main rate (n_max 32 / trained blocks) and encoding time per sample", "",
         "Relative L1 (%) in physical units, mean over fields, pooled over the items; in brackets the encoding time per "
         "sample on one RTX 4090 (Ariadne: GPU encoder + encoder-side CPU geometry; optimized tokens: + optimization "
         "and the decoder's PoU pairs; SIREN: the fit alone, B = 1; meta-INR: inner + "
         "extra steps). SIREN rows: the best of the step budgets; 'match' = fitting time at which the best SIREN variant "
         "reaches the pre-trained / fine-tuned Ariadne error (log-log interpolation over its step budgets; '>' = not "
         "reached within them). "
         "* = held out (Ariadne zero-shot); the others are in Ariadne's training mixture.", "",
         "Per-sample normalization: each (item, field) by its own mean / std (normalization test arm C), 64 bits of "
         "side information per field; zero-shot with the pre-trained weights / fine-tuned per dataset with it "
         "(finetune_dataset.py --norm sample, the per-dataset fine-tunes' recipe).", "",
         "| dataset | bits/pt | Ariadne pre-trained | Ariadne fine-tuned | Ariadne per-sample norm. (zero-shot / fine-tuned) "
         "| Ariadne optimized tokens | SIREN fp16 | SIREN best variant | meta-INR (6-bit) | "
         "SIREN time to match pre / fine-tuned |",
         "|---|---|---|---|---|---|---|---|---|---|"]

    def cell(e, t):
        return "--" if e is None else (f"{e:.3g}" + (f" ({ms(t)})" if t else ""))

    for name, D in summary["datasets"].items():
        mr = D["main_rate"]
        pre = D["ariadne"].get("pre", {}).get(mr)
        ft = D["ariadne"].get("ft", {}).get(mr)
        qo = D.get("ariadne_opt", {}).get("quant_opt")
        if not pre:
            continue
        tp = lambda p: (p["t_encode"] + (p["t_geometry"] or 0) + (p["t_prep"] or 0)) if p else None
        sir = siren_curve(D, a, "fp16", "fp16").get(mr, {})
        s_top = best_budget(sir) if sir else None
        best, best_lab, best_cur = None, "", {}
        for cfg, st, _, lab in SIREN_VARIANTS:
            cur = siren_curve(D, a, cfg, st).get(mr, {})
            if cur:
                v = best_budget(cur)
                if v is None:
                    continue
                if v["mean_relL1"] is not None and (best is None or v["mean_relL1"] < best["mean_relL1"]):
                    best, best_lab, best_cur = v, lab.replace("SIREN, ", "").replace("SIREN (COIN), ", ""), cur
        mm = meta_curves(D, a)[0]
        mp = min(mm, key=lambda p: abs(math.log(p["bpp"] / pre["bpp"]))) if mm else None
        m1 = time_to_match(best_cur, pre["mean_relL1"])            # the best variant's step sweep
        m2 = time_to_match(best_cur, ft["mean_relL1"]) if ft else None
        mt = lambda v: ("> " + ms(max(x["t_encode"] for x in best_cur.values() if x.get("t_encode")))
                        if (v is None and any(x.get("t_encode") for x in best_cur.values())) else ms(v))
        meta_cell = "--"
        if mp:
            meta_cell = cell(mp["mean_relL1"], mp["t_encode"]) + f" k {mp['k']}, {mp['bpp']:.2f} b/pt"
        best_cell = (cell(best["mean_relL1"], best["t_encode"]) + " " + best_lab) if best else "--"
        ps, pfs = D["ariadne"].get("pre_sample", {}).get(mr), D["ariadne"].get("ft_sample", {}).get(mr)
        samp = (cell(ps["mean_relL1"], tp(ps)) if ps else "--") + (f" / {cell(pfs['mean_relL1'], tp(pfs))}" if pfs
                                                                   else "")
        L.append(f"| {D['name']}{'*' if D.get('role') == 'heldout' else ''} | {pre['bpp']:.2f} | "
                 f"{cell(pre['mean_relL1'], tp(pre))} | {cell(ft['mean_relL1'], tp(ft)) if ft else '--'} | {samp} | "
                 f"{cell(qo['mean_relL1'], qo['t_encode']) if qo else '--'} | "
                 f"{cell(s_top['mean_relL1'], s_top['t_encode']) if s_top else '--'} | {best_cell} | {meta_cell} | "
                 f"{mt(m1)} / {mt(m2) if ft else '--'} |")
    return "\n".join(L) + "\n"


def table_results(summary, a):
    L = ["# Error against rate per dataset", "", "Relative L1 (%) in physical units, mean over fields, pooled over the "
         "evaluated test items; rate in bits per point and field.", ""]
    for name, D in summary["datasets"].items():
        L += [f"## {D['name']} ({TYPE_TITLE[D['type']]})", "", "| method | setting | bits / pt | rel. L1 (%) |",
              "|---|---|---|---|"]
        for tag, lab in ARIADNE_LABELS:
            for p in ari_points(D, tag):
                L.append(f"| {lab} | {p['rate']}{'' if p['regime'] == 'trained' else ' (not trained)'} | "
                         f"{p['bpp']:.3f} ({p['bpp_entropy']:.3f} entropy-coded) | {p['mean_relL1']:.3f} |"
                         if p.get("bpp_entropy") else f"| {lab} | {p['rate']} | {p['bpp']:.3f} | {p['mean_relL1']:.3f} |")
        for s, lab in (("quant_opt", "optimized tokens"), ("cont", "continuous encoder latents (fp32)"),
                       ("cont_opt", "optimized continuous latents (fp32)")):
            p = D.get("ariadne_opt", {}).get(s)
            if p:
                L.append(f"| Ariadne, {lab} | {D['main_rate']} | {p['bpp']:.3f} | {p['mean_relL1']:.3f} |")
        for cfg, st, _, lab in SIREN_VARIANTS:
            for p in best_steps(siren_curve(D, a, cfg, st)):
                L.append(f"| {lab} | {p['rate']}, {p['steps']} steps, w{p['width']:.0f} x {p['depth']} | "
                         f"{p['bpp']:.3f} | {p['mean_relL1']:.3f} |")
        for k, byS in sorted(meta_models(D, a).items()):
            S = str(max(int(x) for x in byS))
            for b, p in sorted(byS[S].items(), key=lambda q: -1 if q[0] == "None" else int(q[0])):
                if b == "None":
                    continue
                L.append(f"| meta-INR | k {p['k']}, {b}-bit, {S} extra steps | {p['bpp']:.3f}"
                         + (f" ({p['bpp_entropy']:.3f} entropy-coded)" if p.get("bpp_entropy") else "")
                         + f" | {p['mean_relL1']:.3f} |")
        L.append("")
    return "\n".join(L)


def tmin(v):
    return "--" if v is None else (f"{v / 60:.3g} min" if v >= 120 else ms(v))


MHD256 = dict(runs=Path("/path/to/scratch/ariadne/inr_baseline/runs"),
              ariadne=Path(__file__).resolve().parents[2] / "renders/mhd_large/summary.json")


def neurcomp_best(D, rate):
    """Neurcomp's lowest-error point at `rate` over its tags (published recipe / step-matched), among the tags run on
    the most items (a subset diagnostic such as the 4x-step test, tag x4, never stands in for the full run)."""
    pts = [v[rate] for v in (D.get("neurcomp") or {}).values() if rate in v]
    if not pts:
        return None
    n = max(p["n_items"] for p in pts)
    return min((p for p in pts if p["n_items"] == n), key=lambda p: p["mean_relL1"])


def table_ft_siren(summary, a):
    """Per dataset at Ariadne's main rate: the pre-trained and the per-dataset fine-tuned Ariadne (encoder tokens),
    SIREN's best variant at its best step budget and neurcomp (3D grids), each with its encoding time (no optimized
    tokens); runs not complete on the dataset's items are marked."""
    G = {**{n: "held out" for n in HELDOUT}, **{n: "training" for n in INDIST},
         **{n: "unseen 2D, sharp" for n in SHARP_ZS}, **{n: "training, sharp" for n in SHARP_TRAIN},
         **{n: "training" for n in TABMAIN_REST}, "drivaerml_surf": "held out"}
    L = ["# Ariadne pre-trained vs fine-tuned vs SIREN (and neurcomp on the MHD grid)", "",
         "Relative L1 (%) in physical units at Ariadne's main rate (n_max 32 / trained blocks), mean over fields, pooled "
         "over the items; in brackets the encoding time per sample on one RTX 4090 (Ariadne: GPU encoder + the "
         "encoder-side CPU geometry of a new sample, leaf tree + windows; SIREN: the single-item fit of its best step budget; neurcomp: its per-field fits + k-means). "
         "Ariadne fine-tuned = per dataset (10k steps, per-dataset normalization). SIREN = its best variant (named) at "
         "its best step budget, at Ariadne's bits (the widest network whose fp16 file fits them; the fp32-first-layer "
         "variant adds up to 6 % on the 2D sets; its own rate in the column). Neurcomp (Lu et al. 2021, the "
         "authors' code) = the better of its published recipe and a step-matched one, best cluster bits. Bold = lowest "
         "error. Optimized tokens are left out. 'k of N' = a run not yet complete on the N items; '--' = not run; 'n/a' = "
         "not applicable (neurcomp is defined on voxel grids and does not fit the 2D grids' bits). "
         "PDEBench CNS: item 2469 left out (EXCLUDE_ITEMS). The 256^3 MHD snapshot: table_mhd256.md.", "",
         "| dataset | group | items | bits / pt | Ariadne pre-trained | Ariadne fine-tuned | SIREN best | SIREN variant, "
         "bits / pt | neurcomp | lowest |",
         "|---|---|---|---|---|---|---|---|---|---|"]

    def ari(p, N):
        if not p:
            return None, "--"
        t = p["t_encode"] + (p["t_geometry"] or 0) + (p["t_prep"] or 0)
        part = "" if p["n_items"] >= N else f", {p['n_items']} of {N}"
        return (p["mean_relL1"] if not part else None), f"{p['mean_relL1']:#.3g} ({tmin(t)}{part})"

    for name, D in summary["datasets"].items():
        mr, N = D["main_rate"], len(D["items"] or [])
        pre, ft = D["ariadne"].get("pre", {}).get(mr), D["ariadne"].get("ft", {}).get(mr)
        best, lab, _ = siren_best(D, a)
        e_pre, c_pre = ari(pre, N)
        e_ft, c_ft = ari(ft, N)
        if best:
            part = "" if best["n_items"] >= N else f", {best['n_items']} of {N}"
            e_s = None if part else best["mean_relL1"]
            c_s = f"{best['mean_relL1']:#.3g} ({tmin(best['t_encode'])}{part})"
            c_v = f"{lab.replace('SIREN, ', '').replace('SIREN (COIN), ', '')}, {best['bpp']:.2f}"
        else:
            e_s, c_s, c_v = None, "--", "--"
        nc = neurcomp_best(D, mr)
        e_n, c_n = None, ("--" if D["type"] == "grid3d" else "n/a")    # neurcomp is defined on voxel grids, 2D: no fit
        if nc:
            part = "" if nc["n_items"] >= N else f", {nc['n_items']} of {N}"
            e_n = None if part else nc["mean_relL1"]
            c_n = f"{nc['mean_relL1']:#.3g} ({tmin(nc['t_encode'])}{part})"
        E = {"pre-trained": e_pre, "fine-tuned": e_ft, "SIREN": e_s, "neurcomp": e_n}
        need = 4 if nc else 3
        E = {k: v for k, v in E.items() if v is not None}
        nc_running = bool(nc) and e_n is None and len(E) == 3      # only neurcomp unfinished: rank the others
        low = min(E, key=E.get) if (len(E) == need or nc_running) else None
        lab_low = (low + (" (neurcomp running)" if nc_running else "")) if low else ("(pending)" if E else "--")
        bold = lambda c, k: f"**{c.split(' (')[0]}** ({c.split(' (', 1)[1]}" if low == k and "(" in c else c
        L.append(f"| {D['name']} | {G.get(name, '')} | {N} | {pre['bpp']:.2f} | {bold(c_pre, 'pre-trained')} | "
                 f"{bold(c_ft, 'fine-tuned')} | {bold(c_s, 'SIREN')} | {c_v} | {bold(c_n, 'neurcomp')} | {lab_low} |")
    return "\n".join(L) + "\n"


def mhd256_points(a):
    """The 256^3 MHD_256 test snapshot at Ariadne's 2^3-5^3 (and 8^3) block bits, every codec in tab:main's 3D-grid
    metric: the relative L1 pooled over the fields (weights: each field's sum |truth| over the snapshot, from a SIREN
    fit's record, the same for every codec; checked against mhd_large's own pooled 2^3 error) and the mean over fields.
    Ariadne: its tokens at that block size (mhd_large / mhd256_blocks.py) and its 2^3 tokens of the low-passed grid with
    the same token count (mhd_large lowtok; per-field rows from runs/mhd256_ariadne/lowtok*/); SIREN (inr_mhd256.py, its
    best learning rate at the longest budget); neurcomp (inr_neurcomp.py, best cluster bits). None without the runs."""
    R = Path(a.out)
    sir = [r for f in sorted((R / "mhd256").glob("*.jsonl")) for r in read_jsonl(f) if r.get("grid") == 256]
    try:
        A = json.loads(MHD256["ariadne"].read_text())
    except (OSError, ValueError):
        return None
    if not sir:
        return None
    Y = dict(zip(sir[0]["fields"], sir[0]["err"]["fp16f"]["abs_true"]))      # sum |truth| per field, physical units
    pool = lambda rel: sum(rel[f] * Y[f] for f in Y) / sum(Y.values())     # {field: relL1 %} -> pooled over fields
    lt_rows = {}
    for f in sorted((R / "mhd256_ariadne").glob("lowtok*/lowtok.json")):
        lt_rows.update(json.loads(f.read_text())["sizes"])
    lt_mean = {str(k): v for k, v in (A.get("lowtok") or {}).items()}
    tok = {int(k): v for k, v in A["levels"].items()}
    for p in (3, 5):
        f = R / f"mhd256_ariadne/b{p}/summary.json"
        if f.exists():
            tok[p] = json.loads(f.read_text())
    ncs = defaultdict(list)
    for f in sorted((R / "neurcomp").glob("*/well_mhd256/*.jsonl")):
        for r in read_jsonl(f):
            ncs[int(r["rate"][1:])].append(r)
    rows, check = [], None
    for p, n in ((2, None), (3, 172), (4, 128), (5, 104), (8, 64)):
        t = tok.get(p)
        if not t:
            continue
        rel = {f: v["relL1"] for f, v in t["rows"].items()}
        if p == 2 and "pooled_relL1" in t:
            check = dict(mhd_large_pooled=t["pooled_relL1"], recomputed=pool(rel))
        row = dict(block=p, bits_per_cell=t["bits_per_cell"],
                   tokens=dict(pooled=pool(rel), mean=t["mean_relL1"],
                               t_encode=t["seconds"]["geometry"] + t["seconds"]["encode"]))
        if n is None:
            row["lowpass"] = None                          # 2^3: the low-pass route is the grid itself
        elif str(n) in lt_rows:
            v = lt_rows[str(n)]
            sec = v["seconds"]
            row["lowpass"] = dict(grid=n, pooled=pool({f: x["vs_truth"]["relL1"] for f, x in v["rows"].items()}),
                                  mean=v["mean_relL1"], t_encode=sec["lowpass"] + sec["geometry"] + sec["encode"])
        elif str(n) in lt_mean:
            v = lt_mean[str(n)]
            sec = v["seconds"]
            row["lowpass"] = dict(grid=n, pooled=None, mean=v["mean_relL1"],
                                  t_encode=sec["lowpass"] + sec["geometry"] + sec["encode"])
        sp = [r for r in sir if r["block"] == p]
        if sp:
            r = min((q for q in sp if q["steps"] == max(x["steps"] for x in sp)),
                    key=lambda q: q["err"]["fp16f"]["mean_relL1"])
            e = r["err"]["fp16f"]
            row["siren"] = dict(pooled=100 * sum(e["abs_err"]) / sum(e["abs_true"]), mean=e["mean_relL1"],
                                t_encode=r["t_fit"], steps=r["steps"], bpp=e["bpp"])
        if ncs.get(p):
            r = min(ncs[p], key=lambda q: sum(x["abs_err"] for x in q["fields"]) / sum(x["abs_true"] for x in q["fields"]))
            row["neurcomp"] = dict(pooled=100 * sum(x["abs_err"] for x in r["fields"]) /
                                   sum(x["abs_true"] for x in r["fields"]), mean=r["mean_relL1"],
                                   t_encode=r["timing"]["encode"], cluster_bits=r["cluster_bits"], bpp=r["bpp"])
        rows.append(row)
    return dict(rows=rows, weights_check=check)


def table_mhd256(a):
    """The 256^3 MHD snapshot at Ariadne's 2^3-5^3 block bits (one sample, RTX Pro 6000 for every method) in tab:main's
    3D-grid metric (mhd256_points)."""
    M = mhd256_points(a)
    if not M:
        return ""
    L = ["# The 256^3 MHD snapshot at Ariadne's 2^3-5^3 block bits", "",
         "One The Well MHD_256 test snapshot (16.8M cells, 7 fields); relative L1 (%) pooled over the fields, as "
         "tab:main on 3D grids (in brackets the encoding time on one RTX Pro 6000: Ariadne CPU geometry + GPU encoder "
         "(+ the low-pass); SIREN the fit of its best learning rate at 16k steps; neurcomp per-field fits + k-means). "
         "Bits = Ariadne's 23-bit tokens at that block size (3^3 / 5^3: the grid wrapped to 258^3 / 260^3). Low-pass "
         "route = 2^3 tokens of the spectrally low-passed grid with the same token count (renders/mhd_large lowtok). "
         "Bold = lowest. '--' = not run (or, for the 8^3 low-pass route, no per-field record).", "",
         "| block bits (bits / cell, vs fp32) | Ariadne: 2^3 tokens, low-passed grid | Ariadne: tokens at that block "
         "size | SIREN | neurcomp |", "|---|---|---|---|---|"]
    for r in M["rows"]:
        cells, e = {}, {}
        for k in ("lowpass", "tokens", "siren", "neurcomp"):
            v = r.get(k)
            if k == "lowpass" and r["block"] == 2:
                cells[k] = "(the grid itself)"
                e[k] = r["tokens"]["pooled"]
            elif v and v.get("pooled") is not None:
                extra = f"{v['grid']}^3, " if k == "lowpass" else ""
                bits = f", {v['cluster_bits']}-bit" if k == "neurcomp" else ""
                cells[k] = f"{v['pooled']:#.3g} ({extra}{tmin(v['t_encode'])}{bits})"
                e[k] = v["pooled"]
            else:
                cells[k] = "--"
        low = min(e, key=e.get) if e else None
        bold = lambda c, k: (f"**{c.split(' (')[0]}** (" + c.split(" (", 1)[1]) if k == low and " (" in c else c
        L.append(f"| {r['block']}^3 ({r['bits_per_cell']:.2f}, {32 / r['bits_per_cell']:.0f}x) | "
                 f"{bold(cells['lowpass'], 'lowpass')} | {bold(cells['tokens'], 'tokens')} | {bold(cells['siren'], 'siren')} | "
                 f"{bold(cells['neurcomp'], 'neurcomp')} |")
    if M.get("weights_check"):
        w = M["weights_check"]
        L += ["", f"Pooling weights checked: mhd_large's own pooled 2^3 error {w['mhd_large_pooled']:.4f} %, recomputed "
              f"from its per-field errors {w['recomputed']:.4f} %."]
    return "\n".join(L) + "\n"


def table_opt_ft(summary, a):
    """Optimized tokens of the per-dataset fine-tuned model against SIREN, every codec on the same items."""
    L = ["# Optimized tokens of the fine-tuned Ariadne against SIREN (paired items)", "",
         "Relative L1 (%) in physical units at Ariadne's main rate (n_max 32 / trained blocks), mean over fields, pooled "
         "over the items of the fine-tuned model's optimized-token runs: all test items of the 2D sets, every 4th of the "
         "32 on the 3D grids and every 2nd of the 16 on surfaces and volumes; every codec on those items. In brackets the "
         "encoding time per sample on one RTX 4090: Ariadne tokens = GPU encoder + the encoder-side CPU geometry of a "
         "new sample (leaf tree, windows); optimized tokens = GPU encoder + optimization + the CPU geometry including "
         "the decoder's PoU pairs (the optimization decodes); SIREN = the single-item fit. Optimized tokens (code_opt_eval.py, from the encoder's continuous "
         "embedding, the same 23-bit tokens and bits): 1 / 3 sweeps of discrete coordinate descent (top-4 codes x "
         "levels -1, 0, 1 per leaf), 50 soft-to-hard annealing steps, 200 annealing steps + 1 sweep (the four-setting "
         "table's recipe). The pre-trained model's optimized tokens are the four-setting table's (4090 re-timing on the "
         "held-out sets, its own GPU otherwise). 'time to' = the first Ariadne fine-tuned point (tokens or a budget) "
         "at or below SIREN's best error / SIREN's fit time to reach the best fine-tuned optimized error (log-log "
         "interpolation over its budgets; '>' = not reached).", "",
         "| dataset | items | bits/pt | SIREN best | Ariadne pre-trained: tokens / optimized | Ariadne fine-tuned: tokens "
         "| fine-tuned, optimized: 1 sweep / 3 sweeps / 50 anneal / 200 + sweep | best fine-tuned optimized / SIREN "
         "| Ariadne time to SIREN's error | SIREN time to Ariadne's error |",
         "|---|---|---|---|---|---|---|---|---|---|"]

    def cell(e, t):
        return "--" if e is None else f"{e:.3g} ({tmin(t)})"

    wins = dict(pre_opt=0, ft=0, ft_opt=0, ft_opt_time=0, n=0)
    for name, D in summary["datasets"].items():
        if not D.get("paired"):
            continue
        P = dict(D["paired"], main_rate=D["main_rate"])
        g = P["t_geometry"]
        go = P.get("t_geometry_opt", g)
        best, lab, cur = siren_best(P, a)
        pre, ft = P["ariadne"].get("pre"), P["ariadne"].get("ft")
        qo = (P.get("ariadne_opt") or {}).get("quant_opt")
        F = ft_points(P)
        opt = [p for p in F if p[2] != "tokens"]
        bo = min(opt, key=lambda p: p[1]) if opt else None
        vcells = " / ".join(cell(P["opt_ft"][v]["mean_relL1"], P["opt_ft"][v]["t_encode"] + go) if v in P["opt_ft"]
                            else "--" for v, _ in CODE_OPT_FT)
        t_ari = next((t for t, e, _ in F if best and e <= best["mean_relL1"]), None)
        t_sir = time_to_match(cur, bo[1]) if (bo and cur) else None
        tmax_a = max((t for t, _, _ in F), default=None)
        tmax_s = max((v["t_encode"] for v in cur.values() if v.get("t_encode")), default=None)
        if best:
            wins["n"] += 1
            wins["pre_opt"] += bool(qo and qo.get("mean_relL1") is not None and qo["mean_relL1"] < best["mean_relL1"])
            wins["ft"] += bool(ft and ft["mean_relL1"] < best["mean_relL1"])
            wins["ft_opt"] += bool(bo and bo[1] < best["mean_relL1"])
            wins["ft_opt_time"] += bool(t_ari is not None and t_ari <= best["t_encode"])
        short = lab.replace("SIREN, ", "").replace("SIREN (COIN), ", "")
        L.append(f"| {D['name']}{'*' if D.get('role') == 'heldout' else ''} | {P['n_items']} of {P['all_items']} | "
                 f"{pre['bpp']:.2f} | " + (f"{cell(best['mean_relL1'], best['t_encode'])}, {short}" if best else "--")
                 + f" | {cell(pre['mean_relL1'], pre['t_encode'] + g) if pre else '--'} / "
                 f"{cell(qo['mean_relL1'], qo['t_encode'] + go) if qo else '--'} | "
                 f"{cell(ft['mean_relL1'], ft['t_encode'] + g) if ft else '--'} | {vcells} | "
                 f"{(bo[1] / best['mean_relL1']) if (bo and best) else float('nan'):.2f} | "
                 f"{tmin(t_ari) if t_ari is not None else '> ' + tmin(tmax_a)} | "
                 f"{tmin(t_sir) if t_sir is not None else '> ' + tmin(tmax_s)} |")
    L += ["", f"Lower error than SIREN's best, of {wins['n']} datasets: the pre-trained model's optimized tokens "
          f"{wins['pre_opt']}, the fine-tuned model's encoder tokens {wins['ft']}, its optimized tokens (best budget) "
          f"{wins['ft_opt']}; its optimized tokens within SIREN's best-fit time {wins['ft_opt_time']}.", ""]
    return "\n".join(L)


# ──────────────────────────────────────────────────────────────────────────────
# main
# ──────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--datasets", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--joint-root", default=None)
        p.add_argument("--max-items", default="auto")
        p.add_argument("--items", default=None)

    p = sub.add_parser("ariadne")
    common(p)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--tag", required=True, help="pre | ft (directory under <out>/ariadne)")
    p.add_argument("--rates", default=None, help="e.g. n8,n32 / blk2,blk4 (default per type)")
    p.add_argument("--chunk", type=int, default=1 << 18)
    p.add_argument("--live-workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    p.add_argument("--verify-items", type=int, default=2)
    p.add_argument("--no-verify", action="store_true")
    p.add_argument("--norm", default="dataset", choices=["dataset", "sample"],
                   help="sample: per-sample normalization (normalization test arm C) on any data type, 64 bits/field")
    p.add_argument("--floor-frac", type=float, default=0.05, help="--norm sample: scale floor x the dataset scale")
    p.add_argument("--ref-items", type=int, default=64, help="--norm sample: reference items for the asinh decision")
    p.add_argument("--sp-protocol", default=None, choices=["G", "W"],
                   help="opt-in: --ckpt is a Supernode Perceiver (eval_tokenset.py), evaluated with this context "
                        "protocol (the public runs chose W) and timed like Ariadne (encoder half / decoder half)")

    p = sub.add_parser("cnntime")
    common(p)
    p.add_argument("--routes", default="./renders/cnn_matched_public/summary.json",
                   help="cnn_matched_eval.py select output: the CNN route per dataset")
    p.add_argument("--ft-pattern", default="/path/to/work/ariadne/AE/CNN_pub_{m}/best.pt")
    p.add_argument("--ariadne-config",
                   default="/path/to/work/ariadne/AE/Ariadne_public_fields_geo/config.json")

    p = sub.add_parser("siren")
    common(p)
    p.add_argument("--split", default="test")
    p.add_argument("--tag", default="main")
    p.add_argument("--rates", default=None, help="rate levels: n32 / blk4 / blk4*0.25 ... (default: the main rate)")
    p.add_argument("--budgets", default="250,1000,4000,16000")
    p.add_argument("--configs", default="", help="';'-separated 'name:key=value,...' (empty: the defaults)")
    p.add_argument("--depth", type=int, default=5, help="sine layers")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--loss", default="mse", choices=["mse", "l1m"])
    p.add_argument("--w0", type=float, default=30.0)
    p.add_argument("--batch-points", type=int, default=1 << 16, help="points per step (<= 0: all)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--qat", type=float, default=0.0,
                   help="quantization-aware steps for the stored format, as a fraction of the budget (scored as <format>qat)")
    p.add_argument("--qat-lr", type=float, default=0.1, help="quantization-aware steps: lr as a fraction of --lr")
    p.add_argument("--coords", default="bbox", choices=["bbox", "quantile"],
                   help="coordinate map: the item's bounding box (COIN) or the opt-in per-axis quantile warp")
    p.add_argument("--rate-storage", default="fp16", help="storage formats the width is matched for: fp16,int8")
    p.add_argument("--group", type=int, default=0, help="items per batched fit (0: all items of one width)")
    p.add_argument("--save-weights", action="store_true", help="store the fitted fp32 weights at the largest budget")

    p = sub.add_parser("meta")
    common(p)
    p.add_argument("--tag", default="main")
    p.add_argument("--k", default="32", help="latent sizes (one meta-trained model each)")
    p.add_argument("--patch", type=int, required=True, help="grid block edge in cells / point capacity of a leaf")
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--w0", type=float, default=30.0)
    p.add_argument("--alpha0", type=float, default=1e-2)
    p.add_argument("--inner", type=int, default=3)
    p.add_argument("--inner-clip", type=float, default=0.0, help="per-patch norm clip of the inner gradient (0: off)")
    p.add_argument("--loss", default="mse", choices=["mse", "l1m"], help="inner, outer and encoding loss")
    p.add_argument("--qnoise", type=int, default=0,
                   help="meta-train with uniform noise of a b-bit quantizer step on the latents (0: off)")
    p.add_argument("--qaware", action="store_true",
                   help="the extra encoding steps see the latents through the --main-bits quantizer (straight-through)")
    p.add_argument("--outer-steps", type=int, default=20000)
    p.add_argument("--outer-lr", type=float, default=1e-4)
    p.add_argument("--batch-patches", type=int, default=256)
    p.add_argument("--eval-patches", type=int, default=4096)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--spike", type=float, default=10.0, help="skip an outer step whose loss exceeds this x its EMA")
    p.add_argument("--val-frac", type=float, default=0.125)
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--keep", default="best", choices=["best", "last"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--extra", default="0,10,30,100,300", help="Adam steps on the latents after the inner steps")
    p.add_argument("--adam-lr", type=float, default=1e-2)
    p.add_argument("--bits", default="3,4,5,6,8")
    p.add_argument("--main-bits", type=int, default=6)
    p.add_argument("--ranges", default="calib", choices=["calib", "item"],
                   help="quantizer ranges: fitted on calib latents (shared) or the item's min / max (stored, 64 bits/dim)")
    p.add_argument("--range-items", type=int, default=32, help="calib items for the quantizer ranges")
    p.add_argument("--no-eval", action="store_true")
    p.add_argument("--eval-tag", default="")
    p.add_argument("--eval-split", default="test", choices=["test", "calib"],
                   help="calib: evaluate on the held-out validation calib items (pilots)")

    p = sub.add_parser("report")
    p.add_argument("--out", required=True)
    p.add_argument("--render", default="renders/inr_baseline")
    p.add_argument("--siren-tag", default="main", help="the SIREN run shown in the figures (<out>/siren/<tag>)")
    p.add_argument("--timing-tag", default="timing", help="single-item SIREN fits for the batched datasets' times")
    p.add_argument("--meta-tag", default="main")
    p.add_argument("--meta-tag2", default="main2", help="reruns that replace --meta-tag per latent size")
    p.add_argument("--meta-bits", type=int, default=6, help="latent bit depth of the meta-INR curves")
    a = ap.parse_args()
    if a.cmd == "ariadne":
        cmd_ariadne(a)
    elif a.cmd == "cnntime":
        cmd_cnntime(a)
    elif a.cmd == "siren":
        cmd_siren(a)
    elif a.cmd == "meta":
        cmd_meta(a)
    elif a.cmd == "report":
        cmd_report(a)


if __name__ == "__main__":
    main()
