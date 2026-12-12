#!/usr/bin/env python
"""Rate-distortion of Ariadne's latent space (29 Oct 2026): discrete tokens against continuous latents stored in floating
point or uniformly scalar-quantized, across patch sizes. Is it better to keep tokens discrete and use smaller patches,
or to keep latents continuous and use larger patches, at the same bit rate?

Every variant compresses the same latent, the encoder's output before rounding (eval_joint.py --bypass-quant): 8
morphology channels on the unit sphere and 1 amplitude channel in the amplitude quantizer's bounded range. The frozen
decoder decodes each one and eval_joint.py's metric scores it.

  tok          Ariadne's tokens (the standard evaluation): the morphology code of largest cosine among 8,192 and the
               nearest of the 1,024 amplitude levels. 23 bits per token.
  fp32 bf16 fp16 e4m3 e5m2
               the continuous latent cast to the format and back: 288 / 144 / 144 / 72 / 72 bits.
  sq<b>        uniform scalar quantization of every channel with 2^b cells, reconstruction at the cell centres, on a
               fixed range: [-1, 1] for the morphology channels, the span of the 1,024 amplitude levels [-1, 511/512]
               for the amplitude. 9 b bits.
  sqf<b>       the same with per-channel clipping ranges fitted to validation latents (`calib`). 9 b bits.
  sqa<b>       the morphology channels as sqf<b>, the amplitude at its token level. 8 b + 10 bits.
  tokm, toka   diagnostics: the token's morphology code with the continuous amplitude (13 + 32 bits); the continuous
               morphology with the token's amplitude level (256 + 10 bits).
After a lossy format the morphology is projected back onto the unit sphere (no bits: the decoder reads unit vectors).

compute (GPU)  per dataset and n_max, --max-items evenly spaced test items (eval_joint.py --max-items' selection; `auto` =
               the four-setting table's subsets: 32 items for grids and 2D meshes, 16 for surfaces and volumes). Each
               item is evaluated exactly as eval_joint.py evaluates it (the whole item, every field and point, the same
               windows, leaves, precision and metric). Only Evaluator.run is replaced: per batch of windows the encoder
               runs once and every variant's latent is decoded; the item is then replayed once per variant, one
               eval_joint.Acc each, so all variants see the same windows. An n_max the shards do not cache gets its
               leaves and PoU pairs live from nmax_sweep_eval.py's builders, after check_dataset() has shown them
               bit-identical to the stored caches and sidecars. Grids use their fixed blocks (directory `blocks`).
               -> <out>/n<N>/<dataset>.jsonl: one line per item with, per variant and field, eval_joint.py --per-item's
               error sums (resumable); <out>/n<N>/hist/<dataset>/<item>.npz: the symbols' histograms (entropy).
calib (GPU)    the sqf / sqa clipping ranges: the continuous latents of --calib-items evenly spaced validation items per
               dataset at n_max 16, 32 and 64 (grids: their blocks), resampled to --calib-rows latents per dataset; per
               channel and bit depth the interval [lo, hi] between two empirical quantiles (or the fixed range) with
               the smallest mean squared quantization error. -> <out>/sq_ranges.json
report         <out> -> summary.json, tables (markdown, LaTeX) and the figure (see report()).

  python scripts/joint/rate_distortion.py calib --datasets riemann2d,... --out <root>
  python scripts/joint/rate_distortion.py compute --datasets drivaernet --n-max 8,16,32,64,128 --ranges <root>/sq_ranges.json --out <root>
  python scripts/joint/rate_distortion.py report --out <root>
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
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
SQ_BITS = (2, 3, 4, 6, 8)
FP_BITS = {"fp32": 32, "bf16": 16, "fp16": 16, "e4m3": 8, "e5m2": 8}
DEFAULT_VARIANTS = (["tok", "fp32", "bf16", "fp16", "e4m3", "e5m2"] + [f"sq{b}" for b in SQ_BITS]
                    + [f"sqf{b}" for b in SQ_BITS] + [f"sqa{b}" for b in SQ_BITS] + ["tokm", "toka"])
FOUR_SETTING = "/path/to/scratch/ariadne/code_opt/final"      # code_opt_eval.py outputs (FINAL settings)
AUTO_ITEMS = {"grid2d": 32, "grid3d": 32, "mesh2d": 32, "surface3d": 16, "volume3d": 16}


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


def md5_self():
    return hashlib.md5(Path(__file__).read_bytes()).hexdigest()


def select(n_all, max_items):
    """eval_joint.py --max-items: evenly spaced test items (code_opt_eval.select)."""
    if max_items and max_items < n_all:
        return np.unique(np.linspace(0, n_all - 1, max_items).round().astype(int)).tolist()
    return list(range(n_all))


def sq_bits(v):
    """'sq4' / 'sqf4' / 'sqa4' (/ 'sqf4:raw') -> 4."""
    return int(v.split(":")[0].lstrip("sqfa"))


def bits_per_token(v, morph_codes=8192, amp_levels=1024):
    """Stored bits per token (one patch, one field) of variant v (a ':raw' diagnostic: as its base variant)."""
    v = v.split(":")[0]
    bm, ba = math.log2(morph_codes), math.log2(amp_levels)
    if "@" in v:                      # diagnostic: one part in the format, the other in fp32
        f, part = v.split("@")
        return 8 * FP_BITS[f] + 32 if part == "m" else 8 * 32 + FP_BITS[f]
    if v == "tok":
        return bm + ba
    if v in FP_BITS:
        return 9 * FP_BITS[v]
    if v.startswith("sqa"):
        return 8 * sq_bits(v) + ba
    if v.startswith("sq"):
        return 9 * sq_bits(v)
    if v == "tokm":
        return bm + 32
    if v == "toka":
        return 8 * 32 + ba
    raise KeyError(v)


def parse_variants(s):
    v = [x for x in (s.split(",") if s else DEFAULT_VARIANTS) if x]
    if v[0] != "tok":
        raise SystemExit("the variant list must start with tok (the first pass computes, the others replay)")
    for x in v:
        bits_per_token(x)
        if ":" in x and (x != x.split(":")[0] + ":raw" or x.split(":")[0] in ("tok", "tokm", "toka", "fp32")):
            raise SystemExit(f"{x}: only the lossy formats and scalar quantizers take the ':raw' diagnostic")
        if "@" in x and (x.split("@")[0] not in FP_BITS or x.split("@")[1] not in ("m", "a") or ":" in x):
            raise SystemExit(f"{x}: '<format>@m' / '<format>@a' takes a floating-point format (fp32 for the other part)")
    return v


# ──────────────────────────────────────────────────────────────────────────────
# the evaluator: one encode, one decode per variant, replayed into one Acc per variant
# ──────────────────────────────────────────────────────────────────────────────
def build_evaluator(EJ, torch, model, dev, variants, ranges=None, capture=False):
    import torch.nn.functional as F
    from ariadne.joint.mixture import prepare
    from ariadne.joint.windows import collate_windows
    from ariadne.model.mixed_precision import precision_mode, run_fp32

    tok = model.tok
    nm = int(tok.nm)
    with torch.no_grad():                    # every amplitude level exactly (code_opt_eval.py)
        amp_lat = tok.amp_q.indices_to_codes(torch.arange(int(tok.amp_L), device=dev)).float()
        amp_lat = amp_lat.reshape(int(tok.amp_L), -1)[:, 0] * float(tok.amp_scale)
    fixed = torch.tensor([[-1.0, 1.0]] * nm + [[float(amp_lat.min()), float(amp_lat.max())]], device=dev)
    fitted = {}
    if ranges:
        for b, rc in ranges["fitted"].items():
            fitted[int(b)] = torch.tensor(rc, dtype=torch.float32, device=dev)
    fp = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16, "e4m3": torch.float8_e4m3fn,
          "e5m2": torch.float8_e5m2}
    need = {sq_bits(v) for v in variants if v.startswith(("sqf", "sqa"))}
    if need - set(fitted):
        raise SystemExit(f"sqf / sqa variants need fitted ranges for bits {sorted(need - set(fitted))} (--ranges)")

    def fsq_cont(q, z):                      # eval_joint.bypass_quantization, verbatim
        return q.bound(z * q.scale) / (q._levels // 2) / q.scale

    def continuous(zpre):
        def f(zz):
            zm, za = zz[:, :nm], zz[:, nm:]
            mq = tok.morph_q
            m = (F.normalize(zm, dim=-1, eps=1e-6) / mq.scale if hasattr(mq, "embed") else fsq_cont(mq, zm))
            return torch.cat([m * tok.fsq_scale, fsq_cont(tok.amp_q, za) * tok.amp_scale], dim=-1)
        return run_fp32(f, zpre)

    def project(z):
        """Morphology back onto the unit sphere (where the decoder's inputs lie); amplitude unchanged."""
        return torch.cat([F.normalize(z[:, :nm], dim=-1, eps=1e-6), z[:, nm:]], 1)

    def usq(x, lohi, b):
        """Uniform scalar quantizer per column: 2^b equal cells on [lo, hi], values outside clipped, reconstruction at
        the cell centres -> (values, indices (long))."""
        n = 1 << int(b)
        lo, hi = lohi[:, 0], lohi[:, 1]
        d = (hi - lo) / n
        k = torch.floor((x - lo) / d).clamp_(0, n - 1)
        return lo + (k + 0.5) * d, k.long()

    def counts(sym, K):
        """sym (L, C) long in [0, K) -> (C, K) counts (numpy int64)."""
        C = sym.shape[1]
        off = torch.arange(C, device=sym.device) * K
        return torch.bincount((sym + off).reshape(-1), minlength=C * K).view(C, K).cpu().numpy()

    class RDEvaluator(EJ.Evaluator):
        def __init__(self, *args_, **kw):
            super().__init__(*args_, **kw)
            self.variants = list(variants)
            self.nm, self.amp_lat = nm, amp_lat
            self.mode, self.cache, self.ptr = "compute", [], 0
            self.hist, self.diag = {}, []
            self.captured = [] if capture else None

        # ── replay ──────────────────────────────────────────────────────────
        def run(self, windows, collect_tokens=True, agree_key=None):
            sig = [int(w["n_q"]) for w in windows]
            if self.mode != "compute":
                rec = self.cache[self.ptr]
                self.ptr += 1
                if rec["sig"] != sig:
                    raise RuntimeError("replayed windows differ from the computed ones")
                return rec["preds"][self.mode], rec["toks"]
            rec = self.compute(windows)
            rec["sig"] = sig
            self.cache.append(rec)
            return rec["preds"][self.variants[0]], rec["toks"]

        def compute(self, windows):
            L0 = len(windows[0]["leaf_logh"])
            per = max(1, self.max_batch_leaves // max(L0, 1))       # Evaluator.run's batching
            preds = {v: [] for v in self.variants}
            toks = []
            for i in range(0, len(windows), per):
                b = prepare(collate_windows(windows[i:i + per]), self.dev)
                self.batch(b, preds, toks)
            return dict(preds=preds, toks=toks)

        def decode(self, z, b):
            with torch.no_grad(), precision_mode(self._mode(), self.dev):
                out, _ = self.model.decode_ctx(z, b, chunk=self.chunk)       # as Evaluator.run / reconstruct
            return out.float()

        def add_hist(self, v, key, c):
            h = self.hist.setdefault(v, {})
            h[key] = c if key not in h else h[key] + c

        def compress(self, vfull, z_q, z_c, mi, ai):
            """-> the latent the decoder reads for variant vfull; symbol histograms go to self.hist. Opt-in diagnostic:
            '<variant>:raw' skips the projection of the morphology onto the unit sphere."""
            v, raw = vfull.split(":")[0], vfull.endswith(":raw")
            if "@" in v:                     # opt-in diagnostic: only the morphology (m) or the amplitude (a) in fp
                f, part = v.split("@")
                y = z_c.to(fp[f]).float() if fp[f] is not None else z_c
                z = torch.cat([y[:, :nm], z_c[:, nm:]] if part == "m" else [z_c[:, :nm], y[:, nm:]], 1)
                return project(z)
            if raw:
                return self.compress(v, z_q, z_c, mi, ai) if v in ("tok", "tokm", "toka", "fp32") else \
                    self.compress_lossy(v, z_q, z_c, mi, ai, vfull, lambda z: z)
            if v in fp and fp[v] is not None or v.startswith("sq"):
                return self.compress_lossy(v, z_q, z_c, mi, ai, vfull, project)
            if v == "tok":
                self.add_hist(v, "morph", counts(mi[:, None], int(tok.morph_q.codebook_size)))
                self.add_hist(v, "amp", counts(ai[:, None], int(tok.amp_L)))
                return z_q
            if v == "tokm":
                return torch.cat([z_q[:, :nm], z_c[:, nm:]], 1)
            if v == "toka":
                return torch.cat([z_c[:, :nm], z_q[:, nm:]], 1)
            if v == "fp32":
                return z_c
            raise KeyError(vfull)

        def compress_lossy(self, v, z_q, z_c, mi, ai, key, proj):
            """The floating-point casts and scalar quantizers; proj = the morphology projection (or none)."""
            if v in fp:
                y = z_c.to(fp[v])
                if FP_BITS[v] == 16:
                    self.add_hist(key, "pattern", counts(y.view(torch.int16).long() & 0xFFFF, 1 << 16))
                else:
                    self.add_hist(key, "pattern", counts(y.view(torch.uint8).long(), 1 << 8))
                return proj(y.float())
            bq = sq_bits(v)
            if v.startswith("sqa"):
                xm, km = usq(z_c[:, :nm], fitted[bq][:nm], bq)
                self.add_hist(key, "index", counts(km, 1 << bq))
                self.add_hist(key, "amp", counts(ai[:, None], int(tok.amp_L)))
                return proj(torch.cat([xm, z_q[:, nm:]], 1))
            lohi = fitted[bq] if v.startswith("sqf") else fixed
            x, k = usq(z_c, lohi, bq)
            self.add_hist(key, "index", counts(k, 1 << bq))
            return proj(x)

        def batch(self, b, preds, toks):
            t0 = time.time()
            with torch.no_grad(), precision_mode(self._mode(), self.dev):
                tk = self.model.tokens(b, use_ctx=(self.model.phase == "B"))
            z_q, zpre = tk["z"].float(), tk["zpre"].float()
            mi, ai = tk["morph_idx"].long(), tk["amp_idx"].long()
            with torch.no_grad():
                z_c = continuous(zpre).float()
            if self.captured is not None:
                self.captured.append(z_c.cpu().numpy())
            qw, lw = b["q_win"], b["leaf_win"].to(self.dev)
            nwin = int(b["n_win"])
            masks = [qw == w for w in range(nwin)]
            sec = {}
            for v in self.variants:
                t1 = time.time()
                with torch.no_grad():
                    z = self.compress(v, z_q, z_c, mi, ai)
                o64 = self.decode(z, b).double()
                for w in range(nwin):
                    preds[v].append(o64[masks[w]].cpu().numpy())
                sec[v] = time.time() - t1
            for w in range(nwin):
                toks.append((mi[lw == w].cpu().numpy(), ai[lw == w].cpu().numpy()))
            self.diag.append(dict(fields=[m["field"] for m in b["meta"]], leaves=int(z_q.shape[0]),
                                  points=int(b["n_q"]), seconds=round(time.time() - t0, 3),
                                  decode_seconds={k: round(x, 4) for k, x in sec.items()}))

    return RDEvaluator, dict(fixed=fixed.cpu().tolist(), amp_levels=[float(amp_lat.min()), float(amp_lat.max())])


def setup(a):
    import torch
    from ariadne.joint.model import build_from_checkpoint
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model = build_from_checkpoint(ck, dev)
    model.eval()
    precision = ck["config"].get("precision", {}).get("precision", "bf16") if dev.type == "cuda" else "fp32"
    return torch, dev, ck, model, precision


def gpu_name(torch):
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


# ──────────────────────────────────────────────────────────────────────────────
# compute
# ──────────────────────────────────────────────────────────────────────────────
def compute(a):
    from ariadne.joint.format import JointDataset, default_root
    from ariadne.joint.pou_cache import PouCache
    from ariadne.joint.registry import load_registry
    from ariadne.joint.transforms import FieldCodec
    from ariadne.joint.windows import OVERLAP
    EJ = load_module("eval_joint", HERE / "eval_joint.py")
    NS = load_module("nmax_sweep_eval", HERE / "nmax_sweep_eval.py")
    LiveDS, LivePou = NS.make_classes(JointDataset, PouCache)
    LiveDS.workers = int(a.live_workers)
    torch, dev, ck, model, precision = setup(a)
    variants = parse_variants(a.variants)
    ranges = json.loads(Path(a.ranges).read_text()) if a.ranges else None
    Ev, rinfo = build_evaluator(EJ, torch, model, dev, variants, ranges)
    ev = Ev(model, dev, precision, n_max=32, chunk=a.chunk)
    reg = load_registry()
    root = a.joint_root or str(default_root())
    out = Path(a.out)
    rdig = hashlib.md5(json.dumps(ranges["fitted"], sort_keys=True).encode()).hexdigest()[:12] if ranges else None
    settings = dict(variants=variants, ranges_md5=rdig, precision=precision, ckpt=str(Path(a.ckpt).resolve()),
                    step=int(ck["step"]), chunk=a.chunk, projection=True)
    meta = dict(gpu=gpu_name(torch), host=socket.gethostname(), job=os.environ.get("SLURM_JOB_ID"),
                script=f"scripts/joint/rate_distortion.py (md5 {md5_self()})", fixed_ranges=rinfo["fixed"])
    log(f"{a.ckpt} step {ck['step']}; {len(variants)} variants; GPU {meta['gpu']} on {meta['host']}")
    nmaxes = [int(x) for x in a.n_max.split(",")]
    for name in reg.names(a.datasets):
        e = reg[name]
        ds = LiveDS(name, root=root)
        grid = ds.kind == "grid"
        codec = (FieldCodec.from_record(ck["config"]["transforms"][name]) if name in ck["config"].get("transforms", {})
                 else FieldCodec.from_dataset(ds))
        pou = None if grid else LivePou(ds, overlap=OVERLAP, strict=True)
        n_all = ds.n_items("test")
        mx = AUTO_ITEMS[e["type"]] if a.max_items == "auto" else int(a.max_items)
        items = [int(x) for x in a.items.split(",")] if a.items else select(n_all, mx)
        if a.shard:
            sk, sn = (int(x) for x in a.shard.split("/"))
            items = items[sk::sn]
        checked = None
        for n in ([None] if grid else nmaxes):
            sub = out / ("blocks" if grid else f"n{n}")
            (sub / "hist" / name).mkdir(parents=True, exist_ok=True)
            live = (not grid) and n not in NS.stored_nmax(ds, "test", 0)
            if live and checked is None and not a.no_verify:
                r = NS.check_dataset(name, root, a.verify_items, a.live_workers)
                log(f"check {name}: {'OK' if r['ok'] else 'FAILED'} (leaves n{sorted(int(k) for k in r['leaves'])}, "
                    f"pairs n{sorted(int(k) for k in r['pairs'])}, items {r['items']}, {r['seconds']} s) "
                    f"{'; '.join(r['bad'])}")
                if not r["ok"]:
                    raise SystemExit(f"live leaves of {name} do not reproduce the stored caches: aborting")
                checked = {k: r[k] for k in ("items", "seconds")}
            f = sub / f"{name}.jsonl"
            st = dict(settings, n_max=n)
            done = set()
            if f.exists():
                for line in f.read_text().splitlines():
                    r = json.loads(line)
                    if r.get("settings") == st:
                        done.add(int(r["item"]))
            todo = [i for i in items if i not in done]
            log(f"{name} ({e['type']}) {'blocks' if grid else f'n{n}'}{' live' if live else ''}: {len(items)} of "
                f"{n_all} test items, {len(done)} done")
            accs = {v: EJ.Acc(ds.fields, ds.static_fields or [], caps=ev.caps) for v in variants}
            static = {v: set() for v in variants}
            for i in todo:
                t0 = time.time()
                if dev.type == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                ev.mode, ev.cache, ev.ptr, ev.diag, ev.hist = "compute", [], 0, [], {}
                recs = {}
                for v in variants:
                    if v != variants[0]:
                        ev.mode, ev.ptr = v, 0
                    ev.items = []
                    if grid:
                        ev.eval_grid_item(ds, codec, "test", i, accs[v], static[v], e["type"])
                    else:
                        ev.eval_point_item(ds, codec, pou, "test", i, accs[v], n_max=n)
                    recs[v] = [[r[3], r[4], r[5], r[7], r[6], r[8], r[1], r[2]] for r in ev.items]
                ev.items, ev.cache = None, []
                acc0 = accs[variants[0]]
                hist = {f"{v}__{k}": c for v, h in ev.hist.items() for k, c in h.items()}
                np.savez_compressed(sub / "hist" / name / f"{i}.npz", **hist)
                item_rel = {v: float(np.mean([100 * r[2] / max(r[3], 1e-300) for r in recs[v]])) if recs[v] else None
                            for v in variants}
                peak = torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == "cuda" else 0.0
                row = dict(dataset=name, item=i, settings=st, leaves=int(acc0.tokens[-1]), points=int(acc0.points[-1]),
                           records_cols=["field", "n", "abs_err", "abs_true", "sq_err", "sq_true", "time", "member"],
                           records=recs, item_mean_relL1=item_rel, diag=ev.diag, seconds=round(time.time() - t0, 2),
                           peak_gb=round(peak, 2), meta=dict(meta, live_leaves=live, live_check=checked))
                with open(f, "a") as fh:
                    fh.write(json.dumps(row) + "\n")
                show = [v for v in ("tok", "fp32", "fp16", "e4m3", "sqf4", "sq8") if v in item_rel]
                log(f"  {name} {'blocks' if grid else f'n{n}'} item {i}: {row['leaves']} leaves, "
                    + " | ".join(f"{v} {item_rel[v]:.3f}%" for v in show) + f" ({row['seconds']:.0f} s, peak {peak:.1f} GB)")
    log("done")


# ──────────────────────────────────────────────────────────────────────────────
# calib: clipping ranges of the scalar quantizer from validation latents
# ──────────────────────────────────────────────────────────────────────────────
QGRID = (0.0, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2)


def fit_ranges(torch, Z, fixed, bits=SQ_BITS, qgrid=QGRID):
    """Z (N, C) latents -> per bit depth b: [[lo, hi]] * C with the smallest mean squared error of the uniform scalar
    quantizer (2^b cells, centres), over lo / hi from the empirical quantiles in qgrid / 1 - qgrid and the fixed range."""
    X = torch.as_tensor(Z, dtype=torch.float32, device="cuda" if torch.cuda.is_available() else "cpu")
    q = torch.tensor(qgrid, dtype=torch.float32, device=X.device)
    res, mse_out = {}, {}
    for b in bits:
        n = 1 << b
        rc, mc = [], []
        for c in range(X.shape[1]):
            x = X[:, c]
            xs = x if x.numel() <= 8_000_000 else x[torch.randperm(x.numel(), device=x.device)[:8_000_000]]
            los = torch.cat([torch.quantile(xs, q), torch.tensor([fixed[c][0]], device=X.device)])
            his = torch.cat([torch.quantile(xs, 1 - q), torch.tensor([fixed[c][1]], device=X.device)])
            best = (float("inf"), None)
            for lo in los.tolist():
                for hi in his.tolist():
                    if hi <= lo:
                        continue
                    d = (hi - lo) / n
                    k = torch.floor((x - lo) / d).clamp_(0, n - 1)
                    m = float(((lo + (k + 0.5) * d - x) ** 2).mean())
                    if m < best[0]:
                        best = (m, [lo, hi])
            k = torch.floor((x - fixed[c][0]) / ((fixed[c][1] - fixed[c][0]) / n)).clamp_(0, n - 1)
            mf = float(((fixed[c][0] + (k + 0.5) * (fixed[c][1] - fixed[c][0]) / n - x) ** 2).mean())
            rc.append(best[1])
            mc.append(dict(fitted=best[0], fixed=mf))
        res[str(b)], mse_out[str(b)] = rc, mc
    return res, mse_out


def calib(a):
    from ariadne.joint.format import JointDataset, default_root
    from ariadne.joint.pou_cache import PouCache
    from ariadne.joint.registry import load_registry
    from ariadne.joint.transforms import FieldCodec
    from ariadne.joint.windows import OVERLAP
    EJ = load_module("eval_joint", HERE / "eval_joint.py")
    torch, dev, ck, model, precision = setup(a)
    Ev, rinfo = build_evaluator(EJ, torch, model, dev, ["tok"], None, capture=True)
    ev = Ev(model, dev, precision, n_max=32, chunk=a.chunk)
    reg = load_registry()
    root = a.joint_root or str(default_root())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    per_ds, info = [], {}
    for name in reg.names(a.datasets):
        e = reg[name]
        ds = JointDataset(name, root=root)
        grid = ds.kind == "grid"
        codec = (FieldCodec.from_record(ck["config"]["transforms"][name]) if name in ck["config"].get("transforms", {})
                 else FieldCodec.from_dataset(ds))
        pou = None if grid else PouCache(ds, overlap=OVERLAP, strict=True)
        split = "val" if e["role"] == "train" else "calib"         # never the test items
        mx = a.calib_items if e["type"] not in ("surface3d", "volume3d") else max(1, a.calib_items // 4)
        items = select(ds.n_items(split), mx)
        ev.captured = []
        t0 = time.time()
        for n in ([None] if grid else (16, 32, 64)):
            acc = EJ.Acc(ds.fields, ds.static_fields or [], caps=ev.caps)
            for i in items:
                ev.mode, ev.cache, ev.ptr, ev.diag, ev.hist = "compute", [], 0, [], {}
                if grid:
                    ev.eval_grid_item(ds, codec, split, i, acc, set(), e["type"])
                else:
                    ev.eval_point_item(ds, codec, pou, split, i, acc, n_max=n)
                ev.cache = []
        Z = np.concatenate(ev.captured)
        sel = rng.choice(len(Z), size=int(a.calib_rows), replace=len(Z) < int(a.calib_rows))
        per_ds.append(Z[sel])
        qs = np.quantile(Z, [0.0, 0.001, 0.01, 0.5, 0.99, 0.999, 1.0], axis=0)
        info[name] = dict(split=split, items=items, latents=int(len(Z)), n_max=None if grid else [16, 32, 64],
                          quantiles=dict(q=[0.0, 0.001, 0.01, 0.5, 0.99, 0.999, 1.0], values=qs.T.tolist()),
                          seconds=round(time.time() - t0, 1))
        log(f"calib {name} ({split}): {len(items)} items, {len(Z)} latents ({time.time() - t0:.0f} s); amplitude "
            f"0.1/50/99.9 % quantiles {qs[1, -1]:.3f} / {qs[3, -1]:.3f} / {qs[5, -1]:.3f}")
    Zall = np.concatenate(per_ds)
    fitted, mse = fit_ranges(torch, Zall, rinfo["fixed"])
    js = dict(note="uniform scalar quantizer clipping ranges per channel (8 morphology channels, then the amplitude) "
                   "and bit depth: [lo, hi] with the smallest mean squared quantization error on the pooled validation "
                   "latents (the same number of latents from each dataset), searched over pairs of empirical quantiles "
                   f"{list(QGRID)} (lo) / 1 - those (hi) and the fixed range",
              fixed=rinfo["fixed"], amp_levels=rinfo["amp_levels"], fitted=fitted, mse=mse, datasets=info,
              rows_per_dataset=int(a.calib_rows), ckpt=str(Path(a.ckpt).resolve()), step=int(ck["step"]),
              precision=precision, script=f"scripts/joint/rate_distortion.py (md5 {md5_self()})",
              gpu=gpu_name(torch), host=socket.gethostname(), job=os.environ.get("SLURM_JOB_ID"))
    (out / "sq_ranges.json").write_text(json.dumps(js, indent=1) + "\n")
    for b in SQ_BITS:
        log(f"b={b}: " + "  ".join(f"[{lo:+.3f},{hi:+.3f}]" for lo, hi in fitted[str(b)])
            + "  MSE fitted/fixed " + " ".join(f"{m['fitted'] / max(m['fixed'], 1e-30):.2f}" for m in mse[str(b)]))
    log("wrote", out / "sq_ranges.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["compute", "calib", "report", "mainfig"])
    ap.add_argument("--ckpt", default="/path/to/work/ariadne/AE/Ariadne_public_fields_geo/ckpt_final.pt")
    ap.add_argument("--datasets", default="riemann2d,pdebench_cns2d,gaot_naca2412,awa2d_csin,drivaernet,emmi_wing_vol")
    ap.add_argument("--n-max", default="8,16,32,64,128", help="compute: leaf sizes of the point datasets")
    ap.add_argument("--max-items", default="auto", help="compute: evenly spaced test items (auto: 32 grids / 2D meshes, "
                                                        "16 surfaces / volumes, the four-setting table's subsets)")
    ap.add_argument("--items", default="", help="compute: explicit test item ids instead of --max-items")
    ap.add_argument("--shard", default="", help="compute: k/n = every n-th selected item from the k-th")
    ap.add_argument("--variants", default="", help="compute: comma list (default: all; must start with tok)")
    ap.add_argument("--ranges", default="", help="compute: sq_ranges.json of calib (needed by sqf / sqa)")
    ap.add_argument("--calib-items", type=int, default=32, help="calib: validation items per dataset (/4 for surfaces "
                                                                "and volumes)")
    ap.add_argument("--calib-rows", type=int, default=200000, help="calib: latents per dataset in the fit")
    ap.add_argument("--joint-root", default=os.environ.get("JOINT_LOCAL"))
    ap.add_argument("--chunk", type=int, default=1 << 18)
    ap.add_argument("--live-workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    ap.add_argument("--verify-items", type=int, default=2)
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--four-setting", default=FOUR_SETTING, help="report: code_opt_eval.py outputs (reference points)")
    ap.add_argument("--width", type=float, default=6.30, help="report: figure width in inches (16.0 cm)")
    ap.add_argument("--panel-height", type=float, default=5.0, help="mainfig: panel height in cm")
    ap.add_argument("--tables-only", action="store_true", help="report: rewrite summary and tables, not the figures")
    ap.add_argument("--render-dir", default=str(REPO / "renders" / "rate_distortion"), help="report: deliverables")
    ap.add_argument("--projection-diag", default="", help="report: output root of the ':raw' diagnostic run")
    ap.add_argument("--parts-diag", default="", help="report: output root of the '<format>@m/@a' diagnostic run")
    ap.add_argument("--panels", default="riemann2d,gaot_naca2412,drivaernet,emmi_wing_vol",
                    help="report: the main figure's datasets (one panel each)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.mode == "compute":
        compute(a)
    elif a.mode == "calib":
        calib(a)
    elif a.mode == "mainfig":
        main_figure(a)
    else:
        report(a)


# ──────────────────────────────────────────────────────────────────────────────
# report
# ──────────────────────────────────────────────────────────────────────────────
NAMES = {"riemann2d": "RiemannCurved", "pdebench_cns2d": "PDEBench CNS", "gaot_naca2412": "NACA 2412",
         "awa2d_csin": "Acoustic, disk", "drivaernet": "DrivAerNet++", "emmi_wing_vol": "Emmi-Wing volume"}
TYPE_TITLE = {"grid2d": "2D grid", "grid3d": "3D grid", "mesh2d": "2D mesh", "surface3d": "3D surface",
              "volume3d": "3D volume point cloud"}
TRAINED_NMAX = (16, 32, 64)
MAIN = ["tok", "fp32", "bf16", "fp16", "e4m3", "e5m2"] + [f"sqf{b}" for b in SQ_BITS]      # the figure's curves
SQA = ["tok", "fp16", "e4m3"] + [f"sqa{b}" for b in SQ_BITS]          # the companion figure: morphology-only SQ
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SQ_GREY = {2: "#c9c8bf", 3: "#aeada5", 4: "#8f8e88", 6: "#6b6a65", 8: "#3f3e3b"}
SQA_VIOLET = {2: "#cdc7f2", 3: "#a99fe8", 4: "#8579dc", 6: "#6250d6", 8: "#3b2c9e"}
STYLE = {   # colour, marker, marker size: one marker shape per representation (user request, 29 Oct 2026)
    "tok": ("#e34948", "o", 4.6), "fp32": ("#2a78d6", "s", 3.8), "bf16": ("#6250d6", "d", 4.2),
    "fp16": ("#1baf7a", "p", 4.8), "e4m3": ("#eda100", "^", 4.2), "e5m2": ("#eb6834", "v", 4.2),
    **{f"sqf{b}": (SQ_GREY[b], "P", 4.4) for b in SQ_BITS},
    **{f"sqa{b}": (SQA_VIOLET[b], "X", 4.4) for b in SQ_BITS},
}


def legend_label(v):
    if v == "tok":
        return "Ariadne tokens (23 bits)"
    if v == "tok_ent":
        return "tokens, entropy-coded"
    if v.startswith("sqa"):
        return f"SQ {sq_bits(v)}-bit morph. + 10-bit amp. ({bits_per_token(v):.0f} bits)"
    if v.startswith("sq"):
        return f"SQ {sq_bits(v)} bits/channel ({bits_per_token(v):.0f} bits)"
    return f"{label(v)} ({bits_per_token(v):.0f} bits)"


def label(v):
    if v.endswith(":raw"):
        return label(v[:-4]) + ", no projection"
    if "@" in v:
        f, part = v.split("@")
        return label(f) + (" morphology, fp32 amplitude" if part == "m" else " amplitude, fp32 morphology")
    fixed = {"tok": "Ariadne tokens", "tok_ent": "Ariadne tokens, entropy-coded", "fp32": "fp32", "bf16": "bf16",
             "fp16": "fp16", "e4m3": "fp8 e4m3", "e5m2": "fp8 e5m2",
             "tokm": "token morphology + fp32 amplitude", "toka": "fp32 morphology + token amplitude"}
    if v in fixed:
        return fixed[v]
    b = sq_bits(v)
    if v.startswith("sqa"):
        return f"SQ {b}-bit morphology + 10-bit amplitude"
    return f"SQ {b} bits" + (" (fitted range)" if v.startswith("sqf") else " (fixed range)")


def entropy_bits(c):
    c = np.asarray(c, np.float64).ravel()
    p = c[c > 0] / max(c.sum(), 1.0)
    return float(-(p * np.log2(p)).sum()) if p.size else 0.0


def load_rows(f):
    """The rows of the last settings in a compute jsonl, one per item (the last line of an item wins), item order."""
    rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    if not rows:
        return []
    st = rows[-1]["settings"]
    by = {int(r["item"]): r for r in rows if r["settings"] == st}
    return [by[k] for k in sorted(by)]


def summarise(rows, variants):
    """Per variant: relative L1 / L2 pooled per field over the items (eval_joint.Acc), mean and pooled over fields."""
    out = {}
    for v in variants:
        e1, t1, e2, t2 = {}, {}, {}, {}
        for r in rows:
            for f, n, ae, at, se, st, *_ in r["records"][v]:
                e1[f] = e1.get(f, 0.0) + ae
                t1[f] = t1.get(f, 0.0) + at
                e2[f] = e2.get(f, 0.0) + se
                t2[f] = t2.get(f, 0.0) + st
        per = {f: 100.0 * e1[f] / t1[f] for f in e1 if t1[f] > 0}
        per2 = {f: 100.0 * math.sqrt(e2[f] / t2[f]) for f in e2 if t2[f] > 0}
        out[v] = dict(per_field_relL1=per, mean_relL1=float(np.mean(list(per.values()))) if per else None,
                      pooled_relL1=100.0 * sum(e1[f] for f in per) / max(sum(t1[f] for f in per), 1e-300) if per else None,
                      per_field_relL2=per2, mean_relL2=float(np.mean(list(per2.values()))) if per2 else None)
    return out


def entropies(hdir, items, variants):
    """Empirical (plug-in) entropy in bits per token of each variant's stored symbols, from the histograms summed over
    the items (all fields pooled, as eval_joint.py's codebook usage): tokens H(morph) + H(amp); scalar quantizers and
    floating-point formats the sum of the per-channel entropies (bit patterns for the floats); None for fp32."""
    sums = {}
    for i in items:
        p = hdir / f"{i}.npz"
        if not p.exists():
            return {}, f"missing {p}"
        with np.load(p) as z:
            for k in z.files:
                sums[k] = sums[k] + z[k].astype(np.int64) if k in sums else z[k].astype(np.int64)
    ent, parts = {}, {}
    for v in variants:
        if v == "tok" and "tok__morph" in sums:
            hm, ha = entropy_bits(sums["tok__morph"]), entropy_bits(sums["tok__amp"])
            ent[v], parts[v] = hm + ha, dict(morph=hm, amp=ha, morph_used=int((sums["tok__morph"] > 0).sum()),
                                             amp_used=int((sums["tok__amp"] > 0).sum()))
        elif f"{v}__index" in sums:
            hc = [entropy_bits(c) for c in sums[f"{v}__index"]]
            ha = entropy_bits(sums[f"{v}__amp"]) if f"{v}__amp" in sums else None
            ent[v], parts[v] = sum(hc) + (ha or 0.0), dict(channels=hc, amp=ha)
        elif f"{v}__pattern" in sums:
            hc = [entropy_bits(c) for c in sums[f"{v}__pattern"]]
            ent[v], parts[v] = sum(hc), dict(channels=hc)
    return dict(bits=ent, parts=parts), None


def interp_loglog(pts, x):
    """log-log interpolation of (rate, error) points at rate x; None outside their rate range."""
    pts = sorted(pts)
    xs, ys = np.log([p[0] for p in pts]), np.log([p[1] for p in pts])
    lx = math.log(x)
    if lx < xs[0] - 1e-9 or lx > xs[-1] + 1e-9:
        return None
    return float(math.exp(np.interp(lx, xs, ys)))


def reference_points(four, name, items):
    """code_opt_eval.py's four settings on the same items: -> {setting: summary} (or None) and a note."""
    f = Path(four) / f"{name}.jsonl"
    if not f.exists():
        return None, "no four-setting run"
    rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    st = rows[-1]["settings"]
    by = {int(r["item"]): r for r in rows if r["settings"] == st}
    common = [i for i in items if i in by]
    note = "same items" if len(common) == len(items) == len(by) else f"{len(common)} common items of {len(items)} / {len(by)}"
    out = {}
    for m in ("quant", "quant_opt", "cont", "cont_opt"):
        e1, t1 = {}, {}
        for i in common:
            for x in by[i]["records"][m]:
                e1[x["field"]] = e1.get(x["field"], 0.0) + x["abs_err"]
                t1[x["field"]] = t1.get(x["field"], 0.0) + x["abs_true"]
        per = {k: 100.0 * e1[k] / t1[k] for k in e1 if t1[k] > 0}
        out[m] = dict(mean_relL1=float(np.mean(list(per.values()))) if per else None, per_field_relL1=per,
                      n_items=len(common))
    return out, note


def collect(a):
    """<out>/{blocks,n<N>}/<dataset>.jsonl + hist -> summary dict."""
    from ariadne.joint.registry import load_registry
    reg = load_registry()
    root = Path(a.out)
    data = {}
    for sub in sorted(root.glob("*")):
        if not (sub.is_dir() and (sub.name == "blocks" or (sub.name[0] == "n" and sub.name[1:].isdigit()))):
            continue
        n = None if sub.name == "blocks" else int(sub.name[1:])
        for f in sorted(sub.glob("*.jsonl")):
            name = f.stem
            rows = load_rows(f)
            if not rows:
                continue
            e = reg[name]
            d = data.setdefault(name, dict(type=e["type"], role=e["role"], fields=None, items=None, points={},
                                           entropy={}, notes=[]))
            items = [int(r["item"]) for r in rows]
            if d["items"] is None:
                d["items"] = items
            elif d["items"] != items:
                d["notes"].append(f"{sub.name}: items differ from the other leaf sizes ({len(items)} vs {len(d['items'])})")
            variants = rows[-1]["settings"]["variants"]
            S = summarise(rows, variants)
            d["fields"] = sorted({x[0] for x in rows[0]["records"]["tok"]})
            ent, why = entropies(sub / "hist" / name, items, variants)
            if why:
                d["notes"].append(f"{sub.name}: entropy not computed ({why})")
            tpf = float(np.mean([r["leaves"] for r in rows]))
            ppi = float(np.mean([r["points"] for r in rows]))
            regime = "blocks" if n is None else ("trained" if n in TRAINED_NMAX else "untrained")
            for v in variants:
                bpt = bits_per_token(v)
                be = (ent.get("bits") or {}).get(v)
                d["points"].setdefault(v, []).append(dict(
                    n_max=n, regime=regime, n_items=len(rows), tokens_per_field=tpf, points_per_item=ppi,
                    bits_per_token=bpt, bpp=tpf * bpt / ppi, bits_per_token_entropy=be,
                    bpp_entropy=(tpf * be / ppi) if be is not None else None, **S[v]))
            d["entropy"][sub.name] = ent.get("parts", {})
            d["live_leaves"] = d.get("live_leaves", {}) | {sub.name: bool(rows[-1]["meta"].get("live_leaves"))}
            d.setdefault("gpu", set()).add(rows[-1]["meta"]["gpu"])
            d.setdefault("seconds", {})[sub.name] = float(np.sum([r["seconds"] for r in rows]))
    for name, d in data.items():
        for v in d["points"]:
            d["points"][v].sort(key=lambda q: (q["n_max"] is None, q["n_max"] or 0))
        d["gpu"] = sorted(d["gpu"])
        ref_n = None if d["type"].startswith("grid") else 32
        tk = [q for q in d["points"]["tok"] if q["n_max"] == ref_n]
        ref, note = reference_points(a.four_setting, name, d["items"])
        if ref and tk:
            q0 = tk[0]
            fp = [q for q in d["points"].get("fp32", []) if q["n_max"] == ref_n]
            d["reference"] = dict(
                note=note, n_max=ref_n,
                quant_opt=dict(mean_relL1=ref["quant_opt"]["mean_relL1"], bits_per_token=bits_per_token("tok"),
                               bpp=q0["tokens_per_field"] * bits_per_token("tok") / q0["points_per_item"]),
                cont_opt=dict(mean_relL1=ref["cont_opt"]["mean_relL1"], bits_per_token=bits_per_token("fp32"),
                              bpp=q0["tokens_per_field"] * bits_per_token("fp32") / q0["points_per_item"]),
                check=dict(tok=[q0["mean_relL1"], ref["quant"]["mean_relL1"]],
                           fp32=[fp[0]["mean_relL1"], ref["cont"]["mean_relL1"]] if fp else None))
    return data


def isorate(data, variants):
    """Per point dataset and token leaf size: each variant's error at the tokens' rate (log-log interpolation along
    its leaf-size curve; None outside its rates), raw bits and entropy-coded."""
    out = {}
    for name, d in data.items():
        if d["type"].startswith("grid"):
            continue
        rows = []
        for q in d["points"]["tok"]:
            r = dict(n_max=q["n_max"], bpp=q["bpp"], tok=q["mean_relL1"], other={})
            for v in variants:
                if v == "tok" or v not in d["points"]:
                    continue
                pts = [(p["bpp"], p["mean_relL1"]) for p in d["points"][v]]
                r["other"][v] = interp_loglog(pts, q["bpp"])
            if q.get("bpp_entropy"):
                r["bpp_entropy"] = q["bpp_entropy"]
                r["other_entropy"] = {}
                for v in variants:
                    pts = [(p["bpp_entropy"], p["mean_relL1"]) for p in d["points"].get(v, []) if p.get("bpp_entropy")]
                    if v != "tok" and len(pts) >= 2:
                        r["other_entropy"][v] = interp_loglog(pts, q["bpp_entropy"])
            rows.append(r)
        out[name] = rows
    return out


def pareto(data, variants, key="bpp"):
    """Per dataset: the (variant, leaf size) points no other point beats in both rate and error."""
    out = {}
    for name, d in data.items():
        pts = [(q[key], q["mean_relL1"], v, q["n_max"]) for v in variants for q in d["points"].get(v, [])
               if q.get(key) is not None]
        pts.sort()
        front, best = [], float("inf")
        for x, y, v, n in pts:
            if y < best:
                front.append(dict(variant=v, n_max=n, bpp=x, mean_relL1=y))
                best = y
        out[name] = front
    return out


def nlabel(n):
    return "blocks" if n is None else f"n{n}"


def fmt(x, n=3):
    return "--" if x is None else (f"{x:.{n}f}" if abs(x) < 100 else f"{x:.0f}")



SHORT = {"riemann2d": "RiemannCurved", "pdebench_cns2d": "PDEBench CNS", "gaot_naca2412": "NACA 2412",
         "awa2d_csin": "Acoustic, disk", "drivaernet": "DrivAerNet++", "emmi_wing_vol": "Emmi-Wing vol."}


def tex_group(tex, ncol, title):
    tex += [r"\addlinespace", rf"\multicolumn{{{ncol}}}{{@{{}}l}}{{\emph{{{title}}}}} \\"]


def sigfig(x, n=3):
    """x to n significant digits, trailing zeros kept (18.0, 9.00, 4.50, 0.979); '--' for None."""
    if x is None:
        return "--"
    if x == 0:
        return "0"
    r = float(f"{x:.{n}g}")                       # round first: 9.996 -> 10.0, not 10.00
    return f"{r:.{max(0, n - 1 - int(math.floor(math.log10(abs(r)))))}f}"


def sig_range(v, n=2):
    """Range of the values to n significant digits ('1.5--2.3'), one value when both ends print the same."""
    if not v:
        return "--"
    a, b = sigfig(min(v), n), sigfig(max(v), n)
    return a if a == b else f"{a}--{b}"


def write_storage_tex(data, panels, at, outdir):
    """LaTeX storage table for the paper: the figure's datasets as columns; bf16 / fp16 and the two fp8 formats share
    a row (same storage); compression against fp32 values as a range over the datasets."""
    tn = [p for p in panels if p in data]
    nc = 3 + len(tn)

    def comp(bpps):
        v = [32.0 / b for b in bpps if b]
        return sig_range(v, 2) + (r"$\times$" if v else "")

    tex = [r"\begin{tabular}{@{}lr" + "r" * len(tn) + "r@{}}", r"\toprule",
           rf" & & \multicolumn{{{len(tn)}}}{{c}}{{bits per point and field}} & compression \\",
           rf"\cmidrule(lr){{3-{2 + len(tn)}}}",
           r"representation & bits/token & " + " & ".join(SHORT.get(n, n) for n in tn) + r" & vs.\ fp32 \\",
           r"\midrule"]

    def row(lab, bts, bpps):
        tex.append(f"{lab} & {bts} & " + " & ".join(sigfig(b, 3) for b in bpps) + f" & {comp(bpps)} \\\\")
    row("Ariadne tokens", "23", [at(n, "tok", "bpp") for n in tn])
    bt = [x for x in (at(n, "tok", "bits_per_token_entropy") for n in tn) if x]
    if bt:
        row(r"\quad entropy-coded", f"{min(bt):.1f}--{max(bt):.1f}", [at(n, "tok", "bpp_entropy") for n in tn])
    tex_group(tex, nc, "continuous latent, floating point")
    for v, lab in (("fp32", "fp32"), ("fp16", "bf16 / fp16"), ("e4m3", "fp8 (e4m3 / e5m2)")):
        row(lab, f"{bits_per_token(v):.0f}", [at(n, v, "bpp") for n in tn])
    tex_group(tex, nc, "uniform scalar quantization (SQ), every channel")
    for b in SQ_BITS:
        row(f"{b} bits per channel", f"{bits_per_token(f'sqf{b}'):.0f}", [at(n, f"sqf{b}", "bpp") for n in tn])
    tex_group(tex, nc, "SQ of the morphology, amplitude at its 1{,}024 levels")
    for b in SQ_BITS:
        row(f"{b}-bit morphology", f"{bits_per_token(f'sqa{b}'):.0f}", [at(n, f"sqa{b}", "bpp") for n in tn])
    tex += [r"\addlinespace", r"raw data (fp32) & -- & " + " & ".join(sigfig(32.0, 3) for _ in tn) + r" & 1$\times$ \\",
            r"\bottomrule", r"\end{tabular}"]
    (outdir / "table_storage.tex").write_text("\n".join(tex) + "\n")


def write_error_tex(data, panels, at, outdir):
    """LaTeX: relative L1 error at the default patch size (n_max 32 / grid blocks) per representation."""
    tn = [p for p in panels if p in data]
    nc = 2 + len(tn)
    tex = [r"\begin{tabular}{@{}lr" + "r" * len(tn) + "@{}}", r"\toprule",
           rf" & & \multicolumn{{{len(tn)}}}{{c}}{{relative $L^1$ error (\%)}} \\",
           rf"\cmidrule(l){{3-{2 + len(tn)}}}",
           r"representation & bits/token & " + " & ".join(SHORT.get(n, n) for n in tn) + r" \\", r"\midrule"]

    def ref(n, k):
        return ((data[n].get("reference") or {}).get(k) or {}).get("mean_relL1")

    def row(lab, bts, vals):
        tex.append(f"{lab} & {bts} & " + " & ".join(sigfig(x, 3) for x in vals) + r" \\")
    row("Ariadne tokens", "23", [at(n, "tok") for n in tn])
    row(r"\quad optimized", "23", [ref(n, "quant_opt") for n in tn])
    tex_group(tex, nc, "continuous latent, floating point")
    for v in ("fp32", "bf16", "fp16", "e4m3", "e5m2"):
        row(label(v), f"{bits_per_token(v):.0f}", [at(n, v) for n in tn])
    row(r"\quad fp32, optimized", "288", [ref(n, "cont_opt") for n in tn])
    tex_group(tex, nc, "uniform scalar quantization (SQ), every channel")
    for b in SQ_BITS:
        row(f"{b} bits per channel", f"{bits_per_token(f'sqf{b}'):.0f}", [at(n, f"sqf{b}") for n in tn])
    tex_group(tex, nc, "SQ of the morphology, amplitude at its 1{,}024 levels")
    for b in SQ_BITS:
        row(f"{b}-bit morphology", f"{bits_per_token(f'sqa{b}'):.0f}", [at(n, f"sqa{b}") for n in tn])
    tex += [r"\bottomrule", r"\end{tabular}"]
    (outdir / "table_error_default.tex").write_text("\n".join(tex) + "\n")


def write_isorate_tex(rd, panels, outdir):
    """LaTeX: per point dataset (all of them, NAMES order), each representation's error relative to the tokens at the
    tokens' rates (range over the leaf sizes where the rates overlap), and the geometric mean over all those matched
    points of every point dataset. Ratios to 2 significant digits."""
    tn = [n for n in NAMES if n in rd["isorate"]]
    if not tn:
        return
    tex = [r"\begin{tabular}{@{}lr" + "r" * len(tn) + "r@{}}", r"\toprule",
           rf" & & \multicolumn{{{len(tn)}}}{{c}}{{error / token error at the same rate}} & \\",
           rf"\cmidrule(lr){{3-{2 + len(tn)}}}",
           r"representation & bits/token & " + " & ".join(SHORT.get(n, n) for n in tn) + r" & geo.\ mean \\",
           r"\midrule"]
    for v in ["fp32", "bf16", "fp16", "e4m3", "e5m2"] + [f"sqf{b}" for b in SQ_BITS] + [f"sqa{b}" for b in SQ_BITS]:
        per = [[r["other"][v] / r["tok"] for r in rd["isorate"][n] if r["other"].get(v)] for n in tn]
        allr = [x for p in per for x in p]
        if not allr:
            continue
        lab = (f"SQ, {sq_bits(v)} bits per channel" if v.startswith("sqf") else
               f"SQ, {sq_bits(v)}-bit morphology" if v.startswith("sqa") else label(v))
        gm = float(np.exp(np.mean(np.log(allr))))
        tex.append(f"{lab} & {bits_per_token(v):.0f} & " + " & ".join(sig_range(p, 2) for p in per)
                   + f" & {sigfig(gm, 2)} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (outdir / "table_isorate.tex").write_text("\n".join(tex) + "\n")


def write_tables(data, rd, panels, outdir):
    """Markdown + LaTeX: storage per representation, error at the default patch size, long, iso-rate, Pareto."""
    names = [p for p in panels if p in data] + [n for n in data if n not in panels]
    var_all = [v for v in DEFAULT_VARIANTS if any(v in data[n]["points"] for n in names)]
    ref_n = {n: (None if data[n]["type"].startswith("grid") else 32) for n in names}

    def at(n, v, key="mean_relL1"):
        q = [p for p in data[n]["points"].get(v, []) if p["n_max"] == ref_n[n]]
        return q[0][key] if q else None

    # storage (default patch size: n32 / blocks)
    md = ["| representation | bits per token | " + " | ".join(f"{NAMES.get(n, n)} bits/pt (× vs fp32)" for n in names)
          + " |", "|---|---|" + "---|" * len(names)]
    order = (["tok", "tok_ent", "fp32", "bf16", "fp16", "e4m3", "e5m2"] + [f"sqf{b}" for b in SQ_BITS]
             + [f"sq{b}" for b in SQ_BITS] + [f"sqa{b}" for b in SQ_BITS])
    for v in order:
        base = "tok" if v == "tok_ent" else v
        if base not in var_all:
            continue
        key = "bpp_entropy" if v == "tok_ent" else "bpp"
        bpp = [at(n, base, key) for n in names]
        if v == "tok_ent":
            bt = [at(n, "tok", "bits_per_token_entropy") for n in names]
            bts = f"{min(b for b in bt if b):.1f}–{max(b for b in bt if b):.1f}" if any(bt) else "--"
        else:
            bts = f"{bits_per_token(v):.0f}"
        cells = [f"{b:.3g} ({32 / b:.3g}×)" if b else "--" for b in bpp]
        md.append(f"| {label(v)} | {bts} | " + " | ".join(cells) + " |")
    md.append("| fp32 values (the raw data) | -- | " + " | ".join("32 (1×)" for _ in names) + " |")
    (outdir / "table_storage.md").write_text("\n".join(md) + "\n")
    write_storage_tex(data, panels, at, outdir)

    # error at the default patch size, plus the optimized references
    md = ["| representation | bits per token | " + " | ".join(NAMES.get(n, n) for n in names) + " |",
          "|---|---|" + "---|" * len(names)]
    erows = [("tok", None), ("quant_opt", "optimized tokens")] + [(v, None) for v in ["fp32", "bf16", "fp16", "e4m3",
                                                                                      "e5m2"]]
    erows += [("cont_opt", "optimized continuous (fp32)")] + [(f"sqf{b}", None) for b in SQ_BITS]
    erows += [(f"sq{b}", None) for b in SQ_BITS] + [(f"sqa{b}", None) for b in SQ_BITS] + [("tokm", None), ("toka", None)]
    for v, lab in erows:
        if v in ("quant_opt", "cont_opt"):
            vals = [((data[n].get("reference") or {}).get(v) or {}).get("mean_relL1") for n in names]
            bts = "23" if v == "quant_opt" else "288"
        else:
            if v not in var_all:
                continue
            vals = [at(n, v) for n in names]
            bts = f"{bits_per_token(v):.0f}"
        lab = lab or label(v)
        md.append(f"| {lab} | {bts} | " + " | ".join(fmt(x) for x in vals) + " |")
    (outdir / "table_error_default.md").write_text("\n".join(md) + "\n")
    write_error_tex(data, panels, at, outdir)
    write_isorate_tex(rd, panels, outdir)

    # long: every point
    md = ["| dataset | variant | leaves | items | tokens/field | bits/token | bits/pt | entropy bits/token | "
          "entropy bits/pt | rel. L1 mean (%) | rel. L1 pooled (%) | rel. L2 mean (%) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n in names:
        for v in var_all:
            for q in data[n]["points"].get(v, []):
                md.append(f"| {n} | {v} | {nlabel(q['n_max'])} | {q['n_items']} | {q['tokens_per_field']:.0f} | "
                          f"{q['bits_per_token']:.0f} | {q['bpp']:.4g} | {fmt(q['bits_per_token_entropy'], 2)} | "
                          f"{fmt(q['bpp_entropy'], 3)} | {q['mean_relL1']:.4f} | {q['pooled_relL1']:.4f} | "
                          f"{q['mean_relL2']:.4f} |")
    (outdir / "table_long.md").write_text("\n".join(md) + "\n")

    # iso-rate: other formats at the tokens' rates
    iv = [v for v in ["fp32", "bf16", "fp16", "e4m3", "e5m2"] + [f"sqf{b}" for b in SQ_BITS]
          + [f"sqa{b}" for b in SQ_BITS] if v in var_all]
    md = ["Error (rel. L1 %, mean over fields) of each representation at the bit rate of the tokens at each leaf size, "
          "log-log interpolated along that representation's leaf-size curve (n8-n128); -- = the tokens' rate is outside "
          "the representation's range. Ratio = representation / tokens.", ""]
    for n, rows in rd["isorate"].items():
        md += [f"### {NAMES.get(n, n)}", "", "| tokens at | bits/pt | tokens | " + " | ".join(label(v) for v in iv) + " |",
               "|---|---|---|" + "---|" * len(iv)]
        for r in rows:
            cells = [(f"{r['other'][v]:.3f} ({r['other'][v] / r['tok']:.2f}×)" if r["other"].get(v) else "--") for v in iv]
            md.append(f"| {nlabel(r['n_max'])} | {r['bpp']:.3g} | {r['tok']:.3f} | " + " | ".join(cells) + " |")
        md.append("")
    (outdir / "table_isorate.md").write_text("\n".join(md) + "\n")

    # Pareto fronts
    md = ["Points that no other point beats in both rate and error (raw stored bits; then entropy-coded rates). Main "
          "representations only (not the tokm / toka diagnostics).", ""]
    for key, title in (("bpp", "stored bits"), ("bpp_entropy", "entropy-coded")):
        md += [f"### {title}", ""]
        for n, front in rd["pareto"][key].items():
            md.append(f"- **{NAMES.get(n, n)}**: " + "; ".join(
                f"{p['variant']} {nlabel(p['n_max'])} ({p['bpp']:.3g} bits/pt, {p['mean_relL1']:.3f} %)" for p in front))
        md.append("")
    (outdir / "table_pareto.md").write_text("\n".join(md) + "\n")


def figure(data, panels, path, width, ncols=2, curves=MAIN):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 7, "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
                         "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
                         "ytick.major.size": 2.5, "pdf.fonttype": 42})
    panels = [p for p in panels if p in data]
    nrows = -(-len(panels) // ncols)
    fig, axs = plt.subplots(nrows, ncols, figsize=(width, 2.45 * nrows + 0.95), squeeze=False)
    present = set()
    for k, (ax, name) in enumerate(zip(axs.ravel(), panels)):
        d = data[name]
        ys, xs = [], []
        for v in reversed(curves):                               # tokens drawn last (on top)
            if v not in d["points"]:
                continue
            c, mk, ms = STYLE[v]
            pts = sorted(d["points"][v], key=lambda q: q["bpp"])
            tok = v == "tok"
            ax.plot([q["bpp"] for q in pts], [q["mean_relL1"] for q in pts], color=c, lw=1.7 if tok else 0.9,
                    zorder=4 if tok else 2)
            for q in pts:
                ax.plot(q["bpp"], q["mean_relL1"], marker=mk, ms=ms, color=c, mec=c, mew=0.8, ls="none",
                        mfc="white" if q["regime"] == "untrained" else c, zorder=5 if tok else 3)
            present.add(v)
            ys += [q["mean_relL1"] for q in pts]
            xs += [q["bpp"] for q in pts]
            if tok:
                pe = [q for q in pts if q.get("bpp_entropy")]
                if pe:
                    ax.plot([q["bpp_entropy"] for q in pe], [q["mean_relL1"] for q in pe], color=c, lw=1.0,
                            ls=(0, (3, 1.6)), marker=mk, ms=3.0, mfc="white", mec=c, mew=0.7, zorder=4)
                    present.add("tok_ent")
                    xs += [q["bpp_entropy"] for q in pe]
                groups = []                       # leaf sizes whose rates lie within 15 %: one label ("16/8")
                for q in pts:
                    if q["n_max"] is None:
                        continue
                    if groups and q["bpp"] / groups[-1][-1]["bpp"] < 1.15:
                        groups[-1].append(q)
                    else:
                        groups.append([q])
                for g in groups:
                    x = math.exp(np.mean([math.log(q["bpp"]) for q in g]))
                    y = math.exp(np.mean([math.log(q["mean_relL1"]) for q in g]))
                    ax.annotate("/".join(str(q["n_max"]) for q in g), (x, y), xytext=(0, -7.5),
                                textcoords="offset points", ha="center", va="top", fontsize=5.5, color=c, zorder=6)
        ref = d.get("reference")
        if ref:
            for key, v, mk in (("quant_opt", "tok", "*"), ("cont_opt", "fp32", "*")):
                ax.plot(ref[key]["bpp"], ref[key]["mean_relL1"], marker=mk, ms=7.5, color=STYLE[v][0], mec="white",
                        mew=0.5, ls="none", zorder=6)
                ys.append(ref[key]["mean_relL1"])
            present.add("ref")
        ax.axvline(32, color=MUTED, lw=0.7, ls=(0, (1, 1.5)), zorder=1)
        lo, hi = min(ys) / 1.35, max(ys) * 1.6
        ax.text(32, hi / 1.04, "raw data (fp32) ", rotation=90, ha="right", va="top", fontsize=5.8, color=MUTED)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(lo, hi)
        ax.set_xlim(min(xs) / 1.4, max(max(xs) * 1.4, 48))
        yt = [v for v in (0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100) if lo <= v <= hi]
        if len(yt) < 3:
            yt = [v for v in (0.02, 0.03, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1, 1.5, 2, 3, 5, 10, 15, 20, 30, 50, 100)
                  if lo <= v <= hi]
        ax.yaxis.set_major_locator(FixedLocator(yt))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(labelsize=6.5)
        ax.grid(True, which="major", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_title(f"{NAMES.get(name, name)} ({TYPE_TITLE.get(d['type'], d['type'])})", fontsize=7.5, color=INK,
                     loc="left")
        if k // ncols == nrows - 1:
            ax.set_xlabel("bits per point and field", fontsize=7)
        if k % ncols == 0:
            ax.set_ylabel("relative $L^1$ error (%)", fontsize=7)
    for ax in axs.ravel()[len(panels):]:
        ax.axis("off")
    hs = []
    for v in ["tok", "tok_ent"] + curves[1:]:
        if v not in present:
            continue
        base = "tok" if v == "tok_ent" else v
        c, mk, ms = STYLE[base]
        lab = legend_label(v)
        hs.append(Line2D([], [], color=c, lw=1.7 if v == "tok" else (1.0 if v == "tok_ent" else 0.9), marker=mk,
                         ms=ms if v != "tok_ent" else 3.0, mfc="white" if v == "tok_ent" else c, mec=c,
                         ls=(0, (3, 1.6)) if v == "tok_ent" else "-", label=lab))
    if "ref" in present:
        hs.append(Line2D([], [], color=STYLE["tok"][0], marker="*", ms=7.5, mec="white", mew=0.5, ls="none",
                         label="optimized tokens ($n_{\\max}$ 32)"))
        hs.append(Line2D([], [], color=STYLE["fp32"][0], marker="*", ms=7.5, mec="white", mew=0.5, ls="none",
                         label="optimized fp32 latents ($n_{\\max}$ 32)"))
    fig.legend(handles=hs, loc="lower center", ncol=4 if curves is MAIN else 3, fontsize=6.2, frameon=False,
               handlelength=2.4, columnspacing=1.2, labelspacing=0.35, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(pad=0.3, w_pad=1.4, h_pad=1.0, rect=(0, 0.95 / (2.45 * nrows + 0.95), 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(f"{path}.{ext}", facecolor="white", bbox_inches="tight", pad_inches=0.02, dpi=300)
    plt.close(fig)
    log("wrote", f"{path}.pdf")


def projection_table(diag, outdir):
    """Opt-in (report --projection-diag DIR): the ':raw' diagnostic run -> table_projection.md, the error of each lossy
    variant with and without the projection of the morphology onto the unit sphere."""
    md = ["Error (rel. L1 %, mean over fields) of each lossy representation with the morphology projected back onto the "
          "unit sphere before decoding (the default) and without (`:raw`). Same items as the main run.", "",
          "| dataset | leaves | representation | projected | not projected | not / projected |", "|---|---|---|---|---|---|"]
    out = {}
    for sub in sorted(Path(diag).glob("*")):
        for f in sorted(sub.glob("*.jsonl")) if sub.is_dir() else []:
            rows = load_rows(f)
            if not rows:
                continue
            vs = rows[-1]["settings"]["variants"]
            S = summarise(rows, vs)
            for v in vs:
                if v.endswith(":raw") and v[:-4] in S:
                    x, y = S[v[:-4]]["mean_relL1"], S[v]["mean_relL1"]
                    out.setdefault(f.stem, {})[v[:-4]] = dict(projected=x, raw=y, n_items=len(rows), leaves=sub.name)
                    md.append(f"| {NAMES.get(f.stem, f.stem)} | {sub.name} | {label(v[:-4])} | {x:.3f} | {y:.3f} | "
                              f"{y / x:.3f} |")
    (outdir / "table_projection.md").write_text("\n".join(md) + "\n")
    return out


def parts_table(diag, outdir):
    """Opt-in (report --parts-diag DIR): the '<format>@m' / '<format>@a' diagnostic run -> table_fp_parts.md, the error
    with the whole latent, only the morphology, or only the amplitude in each floating-point format (the other part
    in fp32)."""
    md = ["Error (rel. L1 %, mean over fields) with the whole latent in a floating-point format, only the morphology in "
          "it (amplitude fp32), or only the amplitude in it (morphology fp32); n_max 32 / grid blocks, the main run's "
          "items.", "", "| dataset | format | whole latent | morphology only | amplitude only | fp32 | tokens |",
          "|---|---|---|---|---|---|---|"]
    out = {}
    for sub in sorted(Path(diag).glob("*")):
        for f in sorted(sub.glob("*.jsonl")) if sub.is_dir() else []:
            rows = load_rows(f)
            if not rows:
                continue
            vs = rows[-1]["settings"]["variants"]
            S = summarise(rows, vs)
            for fm in [v for v in FP_BITS if v != "fp32" and v in S and f"{v}@m" in S and f"{v}@a" in S]:
                e = {k: S[k]["mean_relL1"] for k in (fm, f"{fm}@m", f"{fm}@a", "fp32", "tok") if k in S}
                out.setdefault(f.stem, {})[fm] = dict(whole=e[fm], morph_only=e[f"{fm}@m"], amp_only=e[f"{fm}@a"],
                                                      fp32=e.get("fp32"), tok=e.get("tok"), n_items=len(rows))
                md.append(f"| {NAMES.get(f.stem, f.stem)} | {label(fm)} | {e[fm]:.3f} | {e[f'{fm}@m']:.3f} | "
                          f"{e[f'{fm}@a']:.3f} | {fmt(e.get('fp32'))} | {fmt(e.get('tok'))} |")
    (outdir / "table_fp_parts.md").write_text("\n".join(md) + "\n")
    return out


MAINFIG_PANELS = [("gaot_naca2412", "NACA 2412 (2D mesh)"), ("drivaernet", "DrivAerNet++ (surface)"),
                  ("emmi_wing_vol", "Emmi-Wing (volume)")]
MAINFIG_CURVES = ["tok", "fp32", "fp16", "e4m3", "sqf8", "sqa4"]
MAINFIG_LABEL = {"tok": "Ariadne tokens (23)", "tok_ent": "tokens, entropy-coded", "fp32": "fp32 (288)",
                 "fp16": "fp16 (144)", "e4m3": "fp8 e4m3 (72)", "sqf8": "SQ, 8 bits/channel (72)",
                 "sqa4": "SQ, 4-bit morph. (42)"}


def main_figure(a):
    """Opt-in (`mainfig`, 29 Oct 2026, paper session): a compact one-row figure for the main text from
    <render-dir>/summary.json -> <render-dir>/rate_distortion_main.{pdf,png}: NACA 2412, DrivAerNet++ and Emmi-Wing
    volume; tokens (+ entropy-coded), fp32, fp16, fp8 e4m3, SQ 8 bits per channel and SQ 4-bit morphology + 10-bit
    amplitude, the optimized references at n_max 32 and the raw-data line. Same markers and colours as report's
    figures; exactly --width wide (fixed margins, no tight bounding box), panels --panel-height tall, all text >= 7 pt.
    Legend: bits per token in brackets."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter
    out = Path(a.render_dir)
    data = json.loads((out / "summary.json").read_text())["datasets"]
    fs = 7.0
    plt.rcParams.update({"font.family": "sans-serif", "font.size": fs, "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
                         "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
                         "ytick.major.size": 2.5, "pdf.fonttype": 42})
    W, ph = float(a.width), float(a.panel_height) / 2.54
    left, right, gap, top, bottom, leg = 0.50, 0.04, 0.30, 0.20, 0.36, 0.40      # inches
    pw = (W - left - right - 2 * gap) / 3
    H = top + ph + bottom + leg
    fig = plt.figure(figsize=(W, H))
    for k, (name, title) in enumerate(MAINFIG_PANELS):
        ax = fig.add_axes([(left + k * (pw + gap)) / W, (bottom + leg) / H, pw / W, ph / H])
        d = data[name]
        ys, xs = [], []
        for v in reversed(MAINFIG_CURVES):
            c, mk, ms = STYLE[v]
            pts = sorted(d["points"][v], key=lambda q: q["bpp"])
            tok = v == "tok"
            ax.plot([q["bpp"] for q in pts], [q["mean_relL1"] for q in pts], color=c, lw=1.7 if tok else 0.9,
                    zorder=4 if tok else 2)
            for q in pts:
                ax.plot(q["bpp"], q["mean_relL1"], marker=mk, ms=ms, color=c, mec=c, mew=0.8, ls="none",
                        mfc="white" if q["regime"] == "untrained" else c, zorder=5 if tok else 3)
            ys += [q["mean_relL1"] for q in pts]
            xs += [q["bpp"] for q in pts]
            if tok:
                pe = [q for q in pts if q.get("bpp_entropy")]
                ax.plot([q["bpp_entropy"] for q in pe], [q["mean_relL1"] for q in pe], color=c, lw=1.0,
                        ls=(0, (3, 1.6)), marker=mk, ms=3.0, mfc="white", mec=c, mew=0.7, zorder=4)
                xs += [q["bpp_entropy"] for q in pe]
                for q in pts:
                    ax.annotate(str(q["n_max"]), (q["bpp"], q["mean_relL1"]), xytext=(-5, -5), textcoords="offset points",
                                ha="right", va="top", fontsize=fs, color=c, zorder=6)    # below-left: empty
        ref = d["reference"]
        for key, v in (("quant_opt", "tok"), ("cont_opt", "fp32")):
            ax.plot(ref[key]["bpp"], ref[key]["mean_relL1"], marker="*", ms=8, color=STYLE[v][0], mec="white",
                    mew=0.5, ls="none", zorder=6)
            ys.append(ref[key]["mean_relL1"])
        lo, hi = min(ys) / 1.5, max(ys) * 1.35
        ax.axvline(32, color=MUTED, lw=0.7, ls=(0, (1, 1.5)), zorder=1)
        ax.text(32 * 1.06, hi / 1.04, "raw fp32", rotation=90, ha="left", va="top", fontsize=fs, color=MUTED)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(lo, hi)
        ax.set_xlim(min(xs) / 1.7, max(max(xs) * 1.3, 48))
        yt = [v for v in (0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50) if lo <= v <= hi]
        if len(yt) < 3:
            yt = [v for v in (0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1, 1.5, 2, 3, 5, 10, 15, 20, 30) if lo <= v <= hi]
        ax.yaxis.set_major_locator(FixedLocator(yt))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.xaxis.set_major_locator(FixedLocator([v for v in (0.5, 1, 2, 5, 10, 20, 50, 100)
                                                 if min(xs) / 1.7 <= v <= max(max(xs) * 1.3, 48)]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_locator(LogLocator(base=10, subs=tuple(range(2, 10))))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(labelsize=fs)
        ax.grid(True, which="major", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_title(title, fontsize=8, color=INK, loc="left", pad=3)
        ax.set_xlabel("bits per point and field", fontsize=fs, labelpad=1.5)
        if k == 0:
            ax.set_ylabel("relative $L^1$ error (%)", fontsize=fs, labelpad=1.5)

    def h(v, ent=False):
        c, mk, ms = STYLE[v]
        return Line2D([], [], color=c, lw=1.7 if v == "tok" and not ent else (1.0 if ent else 0.9), marker=mk,
                      ms=3.0 if ent else ms, mfc="white" if ent else c, mec=c, ls=(0, (3, 1.6)) if ent else "-",
                      label=MAINFIG_LABEL["tok_ent" if ent else v])
    star = [Line2D([], [], color=STYLE[v][0], marker="*", ms=8, mec="white", mew=0.5, ls="none",
                   label=f"optimized {w}") for v, w in (("tok", "tokens"), ("fp32", "fp32"))]
    blank = Line2D([], [], ls="none", label=" ")
    hs = [h("tok"), h("tok", ent=True), h("fp32"), h("fp16"), h("e4m3"), h("sqf8"), h("sqa4"), blank] + star
    fig.legend(handles=hs, loc="lower center", ncol=5, fontsize=fs, frameon=False, handlelength=1.7,
               handletextpad=0.5, columnspacing=1.0, labelspacing=0.3, borderaxespad=0.0,
               bbox_to_anchor=(0.5, 0.02 / H))
    for ext in ("pdf", "png"):
        fig.savefig(out / f"rate_distortion_main.{ext}", facecolor="white", dpi=300)
    fig.canvas.draw()
    leg = fig.legends[0].get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    plt.close(fig)
    log(f"wrote {out / 'rate_distortion_main.pdf'}: {W * 2.54:.1f} x {H * 2.54:.1f} cm, panels {pw * 2.54:.1f} x "
        f"{ph * 2.54:.1f} cm, legend {leg.width * 2.54:.1f} cm wide (x {leg.x0 * 2.54:.2f}-{leg.x1 * 2.54:.2f} cm)")


def report(a):
    import shutil
    outdir = Path(a.render_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    data = collect(a)
    if not data:
        raise SystemExit(f"no compute rows under {a.out}")
    variants = [v for v in DEFAULT_VARIANTS if v not in ("tokm", "toka")]
    rd = dict(isorate=isorate(data, variants),
              pareto=dict(bpp=pareto(data, variants), bpp_entropy=pareto(data, variants, "bpp_entropy")))
    panels = [p for p in a.panels.split(",") if p]
    S = dict(created=time.strftime("%Y-%m-%dT%H:%M:%S"), ckpt=a.ckpt, runs=str(Path(a.out).resolve()),
             script=f"scripts/joint/rate_distortion.py (md5 {md5_self()})",
             variants={v: dict(label=label(v), bits_per_token=bits_per_token(v)) for v in DEFAULT_VARIANTS},
             metric="relative L1 in physical units, pooled per field over the items, mean over the fields (%)",
             rate="bits per point and field = tokens per field x bits per token / points (means over the items); the "
                  "leaf layout and point coordinates are not counted (the same for every variant)",
             datasets=data, **rd)
    for d in data.values():
        d["gpu"] = list(d.get("gpu", []))
    if a.projection_diag:
        S["projection_diagnostic"] = projection_table(a.projection_diag, outdir)
    if a.parts_diag:
        S["fp_parts_diagnostic"] = parts_table(a.parts_diag, outdir)
    (outdir / "summary.json").write_text(json.dumps(S, indent=1) + "\n")
    write_tables(data, rd, panels, outdir)
    if a.tables_only:                                # opt-in: leave the figures as they are
        log("--tables-only: figures not redrawn")
    else:
        figure(data, panels, outdir / "rate_distortion", a.width, ncols=2)
        figure(data, panels, outdir / "rate_distortion_sqa", a.width, ncols=2, curves=SQA)
    allp = [n for n in NAMES if n in data]
    if len(allp) > len(panels) and not a.tables_only:
        figure(data, allp, outdir / "rate_distortion_all", a.width, ncols=2)
        figure(data, allp, outdir / "rate_distortion_sqa_all", a.width, ncols=2, curves=SQA)
    if Path(a.ranges or Path(a.out) / "sq_ranges.json").exists():
        shutil.copy(Path(a.ranges or Path(a.out) / "sq_ranges.json"), outdir / "sq_ranges.json")
    rows_dir = outdir / "rows"
    for f in Path(a.out).glob("*/*.jsonl"):
        (rows_dir / f.parent.name).mkdir(parents=True, exist_ok=True)
        shutil.copy(f, rows_dir / f.parent.name / f.name)
    for name, d in data.items():
        ref = d.get("reference") or {}
        ck = ref.get("check") or {}
        log(f"{name}: " + " | ".join(f"{v} " + ", ".join(f"{nlabel(q['n_max'])} {q['bpp']:.3g}b {q['mean_relL1']:.3f}%"
                                                        for q in d["points"][v]) for v in ("tok", "fp16", "e4m3")
                                     if v in d["points"])
            + (f" | check tok {ck['tok'][0]:.4f} vs {ck['tok'][1]:.4f}" if ck.get("tok") else "")
            + (f", fp32 {ck['fp32'][0]:.4f} vs {ck['fp32'][1]:.4f}" if ck.get("fp32") else "")
            + (f" | notes: {d['notes']}" if d["notes"] else ""))


if __name__ == "__main__":
    main()
