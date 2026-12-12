#!/usr/bin/env python
"""Evaluate a joint (unified) tokenizer checkpoint and write the files of scripts/joint/UNIFIED_EVAL_SCHEMA.md.

  JOINT_LOCAL=$(ARIADNE=$SNAP bash $SNAP/scripts/joint/stage_to_local.sh --datasets all --splits test,calib \
                --pou-strict --pou-n-max 16,24,32,64) || exit 1
  python scripts/joint/eval_joint.py --ckpt $AE/Joint_v1/ckpt_final.pt --datasets all --out renders/joint_eval \
      --allow-final --report
  # check run / smoke (never renders/joint_eval):
  python scripts/joint/eval_joint.py --ckpt .../ckpt_step30000.pt --datasets riemann2d,shear3d,cone2d,nasa_crm,team7_cc \
      --out renders/joint_eval_check/Joint_check_v1/step30000 --max-items 64 [--prior-only] [--token-agreement]

Every item is encoded WHOLE and exactly: every field with its full leaf graph (the encoder context runs on the
whole-item graph, each token goes through the per-patch FSQs) and every point decoded (chunked PoU). Leaves: grids use
their fixed blocks (4x4 / 2^3, the whole field / volume), point datasets n32 phase 0 (the registry's base_div), overlap
0.5, knn 12. Precision: the checkpoint's (bf16 autocast with the fp32 islands). Values: manifest normalisation + the
checkpoint's recorded transform for trained datasets, the same rule for held-out ones (calib statistics; none is
transformed); the metric is computed after the exact inverse, in physical units, against the float32 test shards.

rel-L1 % = 100 sum|pred - true| / sum|true| per field, pooled over the evaluation items and points; mean_relL1 = the mean
over the dynamic fields; pooled_relL1 = one sum over the dynamic fields; static fields (grids with static_fields) are
evaluated once per member and reported in per_field_relL1 only. Invalid (item, field) pairs (valid = 0) are skipped and
counted. prior_eval_set: the same model on the prior per-dataset model's evaluation set (riemann2d, shear3d, tg3d from
renders/results_report/results.json; cone2d / nasa_crm by their joint (member, time, tag) keys, never by position).

Output: <out>/<dataset>.json per dataset (atomic), <out>/_run.json. Writing to renders/joint_eval (the report's unified
section) needs --allow-final: only the final full-run checkpoint goes there.

Opt-in (2 Nov 2026, renders/normalization_test): --transforms-from <json> evaluates the listed datasets with that file's
value-transform records instead of the checkpoint's (e.g. global per-variable constants from
scripts/joint/global_norm_transforms.py); the record used goes into the output as "transforms_from".
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from ariadne.joint.format import JointDataset, default_root, write_json_atomic
from ariadne.joint.metrics import DEFINITIONS as METRIC_DEFINITIONS, SetMetrics
from ariadne.joint.model import bits_per_token, build_from_checkpoint
from ariadne.joint.pou_cache import PouCache, leaves_geometry_cached
from ariadne.joint.registry import load_registry
from ariadne.joint.transforms import FieldCodec
from ariadne.joint.windows import (GRID_BLOCK, KNN, OVERLAP, Grid2DBuilder, PointItem, collate_windows, finish,
                                     grid3d_builder, window_edges)
from ariadne.joint.mixture import prepare
from ariadne.dataloader.pointcloud_patches import canonical
from ariadne.model.mixed_precision import TokenAgreement, precision_mode

REPO = Path(__file__).resolve().parents[2]                    # the code snapshot when run from one
LIVE_REPO = Path(os.environ.get("ARIADNE_LIVE", "."))   # renders/ + the report live here
SCHEMA = "phaedra-joint-eval-v1"
FINAL_DIRS = {(REPO / "renders" / "joint_eval").resolve(), (LIVE_REPO / "renders" / "joint_eval").resolve()}
RESULTS_JSON = LIVE_REPO / "renders" / "results_report" / "results.json"
MORPH_CAP, AMP_CAP = 8640, 1024        # defaults only: Evaluator.caps reads the evaluated model's codebook

# Prior evaluation sets (UNIFIED_EVAL_SCHEMA.md). riemann / shear / tg: (member, time) grids, read from results.json when
# present (numbers ctx.*.members / ctx.*.times), else these copies. cone2d / nasa_crm: joint keys (schema table).
PRIOR_GRID = {
    "riemann2d": ("riemann", [9820, 9832, 9844, 9856, 9868, 9880, 9892, 9904, 9915, 9927, 9939, 9951, 9963, 9975, 9987,
                              9999], [10, 20]),
    "shear3d": ("shear", [3577, 8925, 1634, 485, 4753, 726, 9505, 3650], [0, 2, 4]),
    "tg3d": ("tg", [9820, 9821, 9822, 9823, 9824, 9825, 9826, 9827], [0, 20, 30, 40, 50]),
}
PRIOR_KEYS = {
    "cone2d": [(116, 1, "sample116_step1_global4750"), (118, 12, "sample118_step12_global4843"),
               (120, 24, "sample120_step24_global4937"), (122, 35, "sample122_step35_global5030"),
               (125, 6, "sample125_step6_global5124"), (127, 17, "sample127_step17_global5217"),
               (129, 29, "sample129_step29_global5311"), (131, 40, "sample131_step40_global5404")],
    "nasa_crm": [(105, -1, "test_Sample001"), (111, -1, "test_Sample007"), (117, -1, "test_Sample013"),
                 (123, -1, "test_Sample019"), (130, -1, "test_Sample026"), (136, -1, "test_Sample032"),
                 (142, -1, "test_Sample038"), (148, -1, "test_Sample044")],
}
PRIORS = set(PRIOR_GRID) | set(PRIOR_KEYS)


def sha16(path, block=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(block)
            if not b:
                break
            h.update(b)
    return h.hexdigest()[:16]


def md5_self():
    return hashlib.md5(Path(__file__).read_bytes()).hexdigest()


def prior_grid_sets():
    out = {k: (m, t) for k, (_, m, t) in PRIOR_GRID.items()}
    if RESULTS_JSON.exists():
        try:
            n = json.loads(RESULTS_JSON.read_text())["numbers"]
            for k, (key, _, _) in PRIOR_GRID.items():
                m, t = n.get(f"ctx.{key}.members", {}).get("value"), n.get(f"ctx.{key}.times", {}).get("value")
                if m and t:
                    out[k] = (list(m), list(t))
        except Exception:                                   # noqa: BLE001
            pass
    return out


def entropy_bits(counts):
    c = np.asarray(counts, np.float64)
    p = c[c > 0] / max(c.sum(), 1.0)
    return float(-(p * np.log2(p)).sum()) if p.size else 0.0


class Acc:
    """Metric accumulator over items of one evaluation set."""

    def __init__(self, fields, static_fields, caps=(MORPH_CAP, AMP_CAP)):
        self.fields, self.static_fields = list(fields), list(static_fields)
        self.mcap, self.acap = int(caps[0]), int(caps[1])      # code capacities of the evaluated model
        self.err = {f: 0.0 for f in self.fields + self.static_fields}
        self.tot = {f: 0.0 for f in self.fields + self.static_fields}
        self.t_err, self.t_tot = {}, {}
        self.tokens, self.points = [], []
        self.n_items, self.n_invalid = 0, 0
        self.morph = np.zeros(self.mcap, np.int64)
        self.amp = np.zeros(self.acap, np.int64)
        self.metrics = SetMetrics()                             # rel-L2 and (grids) the log-spectral distance

    def add(self, f, pred, true, time=None, static=False, grid=None):
        self.metrics.add(f, pred, true, grid=grid)
        e = float(np.abs(pred - true).sum())
        t = float(np.abs(true).sum())
        self.err[f] += e
        self.tot[f] += t
        if time is not None and not static:
            self.t_err.setdefault(time, {}).setdefault(f, 0.0)
            self.t_tot.setdefault(time, {}).setdefault(f, 0.0)
            self.t_err[time][f] += e
            self.t_tot[time][f] += t

    def codes(self, mi, ai):
        self.morph += np.bincount(np.asarray(mi, np.int64), minlength=self.mcap)[:self.mcap]
        self.amp += np.bincount(np.asarray(ai, np.int64), minlength=self.acap)[:self.acap]

    def summary(self, typ):
        per = {f: 100.0 * self.err[f] / self.tot[f] for f in self.fields + self.static_fields if self.tot[f] > 0}
        dyn = [f for f in self.fields if f in per]
        mean = float(np.mean([per[f] for f in dyn])) if dyn else None
        pooled = (100.0 * sum(self.err[f] for f in dyn) / max(sum(self.tot[f] for f in dyn), 1e-300)) if dyn else None
        tk, pt = np.asarray(self.tokens, np.float64), np.asarray(self.points, np.float64)
        out = dict(per_field_relL1=per, mean_relL1=mean, pooled_relL1=pooled,
                   tokens_per_field=dict(mean=float(tk.mean()) if tk.size else 0.0, min=float(tk.min()) if tk.size else 0.0,
                                         max=float(tk.max()) if tk.size else 0.0),
                   points_per_item=dict(mean=float(pt.mean()) if pt.size else 0.0, min=float(pt.min()) if pt.size else 0.0,
                                        max=float(pt.max()) if pt.size else 0.0))
        if len(self.t_err) > 1:
            pt_ = {}
            for t in sorted(self.t_err):
                fr = {f: 100.0 * self.t_err[t][f] / self.t_tot[t][f] for f in self.t_err[t] if self.t_tot[t][f] > 0}
                if not fr:
                    continue
                if typ == "grid3d":
                    pt_[str(t)] = 100.0 * sum(self.t_err[t].values()) / max(sum(self.t_tot[t].values()), 1e-300)
                else:
                    pt_[str(t)] = float(np.mean(list(fr.values())))
            out["per_time_relL1"] = pt_
        ms = self.metrics.summary(self.fields, self.static_fields)
        out.update(per_field_relL2=ms["per_field_relL2"], mean_relL2=ms["mean_relL2"], pooled_relL2=ms["pooled_relL2"],
                   per_field_lsd=ms["per_field_lsd"], mean_lsd=ms["mean_lsd"], metric_definitions=METRIC_DEFINITIONS)
        mb, ab = entropy_bits(self.morph), entropy_bits(self.amp)
        out["codebook_usage"] = dict(morph_bits=mb, amp_bits=ab, effective_bits=mb + ab,
                                     capacity_bits=math.log2(self.mcap * self.acap),
                                     morph_codes_used=int((self.morph > 0).sum()), amp_codes_used=int((self.amp > 0).sum()),
                                     morph_capacity=self.mcap, amp_capacity=self.acap, measured_on="eval_set")
        return out


class Evaluator:
    def __init__(self, model, device, precision="bf16", n_max=32, chunk=1 << 18, token_agreement=False,
                 max_batch_leaves=65536):
        self.model, self.dev, self.precision = model, torch.device(device), precision
        self.caps = (int(model.tok.morph_q.codebook_size), int(model.tok.amp_L))   # morph / amplitude code capacities
        self.n_max, self.chunk = int(n_max), int(chunk)
        self.agree = TokenAgreement() if token_agreement else None
        self.max_batch_leaves = int(max_batch_leaves)
        self._grid = {}
        self.items = None          # --per-item: list of per-item, per-field error sums (main eval set only)
        self.gaot = {}             # --per-item: GAOT z-score constants {dataset: {"fields": {f: [mu, sigma]}}}

    def _record(self, ds, i, time_, member, f, xp, xt, static):
        """Per-item, per-field sufficient statistics: every pooled, per-sample and z-scored metric (any group, any
        sigma) can be computed from these afterwards. mu_m = the training mean of the manifest, mu_g = GAOT's mean."""
        if self.items is None or static:
            return
        xp = np.asarray(xp, np.float64); xt = np.asarray(xt, np.float64)
        e = xp - xt
        norm = (ds.manifest.get("norm") or {}).get(f)
        mu_m = float(norm[0]) if norm else 0.0
        sd_m = float(norm[1]) if norm else 1.0
        g = (self.gaot.get(ds.name) or {}).get("fields", {}).get(f)
        mu_g = float(g[0]) if g else np.nan
        sd_g = float(g[1]) if g else np.nan
        dm = xt - mu_m
        dg = (xt - mu_g) if g else None
        self.items.append((int(i), int(time_), int(member), str(f), int(xt.size), float(np.abs(e).sum()),
                           float((e * e).sum()), float(np.abs(xt).sum()), float((xt * xt).sum()), mu_m, sd_m,
                           float(np.abs(dm).sum()), float((dm * dm).sum()), mu_g, sd_g,
                           float(np.abs(dg).sum()) if g else np.nan, float((dg * dg).sum()) if g else np.nan))

    def save_items(self, path):
        cols = ["item", "time", "member", "field", "n", "abs_err", "sq_err", "abs_true", "sq_true", "mu_manifest",
                "sigma_manifest", "abs_dev_manifest", "sq_dev_manifest", "mu_gaot", "sigma_gaot", "abs_dev_gaot",
                "sq_dev_gaot"]
        rec = self.items or []
        arrs = {c: np.asarray([r[k] for r in rec]) for k, c in enumerate(cols)}
        np.savez_compressed(path, **arrs)

    def _mode(self):
        return "bf16" if self.precision == "bf16" else "fp32"

    def run(self, windows, collect_tokens=True, agree_key=None):
        """Model on a list of windows sharing one geometry -> [pred y (Q,) numpy float64], tokens."""
        preds, toks = [], []
        L = len(windows[0]["leaf_logh"])
        per = max(1, self.max_batch_leaves // max(L, 1))
        for i in range(0, len(windows), per):
            b = prepare(collate_windows(windows[i:i + per]), self.dev)
            with precision_mode(self._mode(), self.dev):
                out, tk = self.model.reconstruct(b, chunk=self.chunk)
            if self.agree is not None and agree_key is not None and self.precision == "bf16":
                with precision_mode("fp32", self.dev):
                    tk32 = self.model.tokens(b, use_ctx=(self.model.phase == "B"))
                self.agree.add(agree_key, tk["morph_idx"], tk["amp_idx"], tk32["morph_idx"], tk32["amp_idx"])
            qw = b["q_win"]
            lw = b["leaf_win"]
            o64 = out.double()
            for w in range(int(b["n_win"])):
                preds.append(o64[qw == w].cpu().numpy())
                toks.append((tk["morph_idx"][lw == w].cpu().numpy(), tk["amp_idx"][lw == w].cpu().numpy()))
        return preds, toks

    # ── geometry per item ───────────────────────────────────────────────────
    def grid_builder(self, ds):
        key = (ds.dim, tuple(ds.grid_shape))
        if key not in self._grid:
            if ds.dim == 2:
                self._grid[key] = Grid2DBuilder(ds.grid_shape, GRID_BLOCK[2], OVERLAP, KNN)
            else:
                G = int(ds.grid_shape[0])
                self._grid[key] = grid3d_builder(ds.grid_shape, GRID_BLOCK[3], crop=G, rim=0, overlap=OVERLAP, knn=KNN,
                                                 enc_hops=0)
        return self._grid[key]

    def eval_grid_item(self, ds, codec, split, i, acc, static_done, typ, agree_key=None, keep=None):
        it = ds.item(split, i)
        if hasattr(codec, "for_item"):        # opt-in per-item constants (normalization test arms C / D)
            codec = codec.for_item(it, split)
        self.item_codec = codec               # the item's codec (subclasses, e.g. norm_test_diag.py, read it)
        bld = self.grid_builder(ds)
        x = it["values"]                                          # (F, *grid) physical
        valid = it["valid"]
        ws, fl = [], []
        for fi, f in enumerate(ds.fields):
            if not valid[fi]:
                acc.n_invalid += 1
                continue
            y = codec.forward(f, x[fi])
            ws.append(bld.window(y, dict(ds=ds.name, field=f)) if ds.dim == 2 else bld.window(y, dict(ds=ds.name, field=f)))
            fl.append((f, x[fi], False))
        if "static" in it and ds.static_fields:
            key = (it["member"],)
            if key not in static_done:
                static_done.add(key)
                for si, f in enumerate(ds.static_fields):
                    if not it["static_valid"][si]:
                        continue
                    y = codec.forward(f, it["static"][si])
                    ws.append(bld.window(y, dict(ds=ds.name, field=f)))
                    fl.append((f, it["static"][si], True))
        if not ws:
            return
        geo_carve = bld.gl.carve
        q_gidx = None
        preds, toks = self.run(ws, agree_key=agree_key)
        covers = None
        for (f, xf, static), yp, (mi, ai) in zip(fl, preds, toks):
            # q points = every leaf slot in leaf order: rows of the flat field via the carve
            if q_gidx is None:
                q_gidx = geo_carve[ws[0]["q_leaf"], ws[0]["q_slot"]]
                covers = len(q_gidx) == np.size(xf) and len(np.unique(q_gidx)) == np.size(xf)
            xt = np.asarray(xf, np.float64).ravel()[q_gidx]
            xp = codec.inverse(f, yp)
            grid = None
            if covers:                                    # every cell scored once: the full field for the spectrum
                full = np.empty(np.size(xf), np.float64)
                full[q_gidx] = xp
                grid = (full.reshape(np.shape(xf)), np.asarray(xf, np.float64))
            acc.add(f, xp, xt, time=it["time"], static=static, grid=grid)
            self._record(ds, i, it["time"], it["member"], f, xp, xt, static)
            acc.codes(mi, ai)
            if keep is not None:
                keep.append(dict(item=i, field=f, pred=xp, true=xt, gidx=q_gidx, leaf=np.asarray(ws[0]["q_leaf"]),
                                 time=it["time"], member=it["member"], static=static))
        acc.tokens.append(bld.n_leaves)
        acc.points.append(int(np.prod(ds.grid_shape)))
        acc.n_items += 1

    def eval_point_item(self, ds, codec, pou, split, i, acc, agree_key=None, keep=None, n_max=None):
        if hasattr(codec, "for_item"):
            raise NotImplementedError(f"{ds.name}: per-item value transforms are implemented for grids only")
        n_max = int(n_max or self.n_max)
        item = PointItem(ds, split, i, codec, pou)
        lv = item.leaves(n_max, 0)
        L = len(lv["count"])
        win = np.arange(L, dtype=np.int64)
        in_win = np.ones(L, bool)
        edges = window_edges(lv, win, in_win)
        pos, mask, idx = canonical(item.pts, lv["cells"], n_max, leaves=win)
        geo = leaves_geometry_cached(pos, mask, idx, lv["center"], lv["half"], np.asarray(lv["lc"].depth), lv["count"],
                                     item.pts, OVERLAP, KNN, pairs=lv["ip"], leaf_ids=win, q_leaves=None, edges=edges,
                                     u_on_device=True)
        x = ds.item(split, i)["values"]                          # (N, F) physical (f32 test shard)
        ws, fl = [], []
        for fi, f in enumerate(ds.fields):
            if not item.valid[fi]:
                acc.n_invalid += 1
                continue
            ws.append(finish(geo, idx, item.values[:, fi], item.dim3, dict(ds=ds.name, field=f), extent=item.extent))
            fl.append((f, x[:, fi]))
        if ws:
            preds, toks = self.run(ws, agree_key=agree_key)
            q_gidx = geo["q_gidx"]
            for (f, xf), yp, (mi, ai) in zip(fl, preds, toks):
                xt = np.asarray(xf, np.float64)[q_gidx]
                xp = codec.inverse(f, yp)
                acc.add(f, xp, xt, time=item.time)
                self._record(ds, i, item.time, item.member, f, xp, xt, False)
                acc.codes(mi, ai)
                if keep is not None:
                    keep.append(dict(item=i, field=f, pred=xp, true=xt, gidx=q_gidx, leaf=np.asarray(ws[0]["q_leaf"]),
                                     time=item.time, member=item.member, static=False))
        acc.tokens.append(L)
        acc.points.append(item.n_points)
        acc.n_items += 1


def bypass_quantization():
    """--bypass-quant: the decoder reads the CONTINUOUS latents instead of the quantized ones (diagnostic: the error that
    quantization adds). Morphology: the l2-normalised pre-snap vector of the cosine VQ (or the bounded, unrounded FSQ
    value); amplitude: the bounded, unrounded FSQ value. Token indices are still computed (codebook usage unchanged)."""
    import torch.nn.functional as F
    import ariadne.joint.model as JM
    from ariadne.model.mixed_precision import run_fp32
    from ariadne.model.patch_encoder_context import quantize as quantize_q

    def fsq_cont(q, z):
        return q.bound(z * q.scale) / (q._levels // 2) / q.scale

    def quantize_c(tok, z):
        _, mi, ai = quantize_q(tok, z)
        if getattr(tok, "ibq", None) is not None or not (hasattr(tok.morph_q, "embed") or hasattr(tok.morph_q, "bound")):
            raise SystemExit("--bypass-quant supports the cosine VQ and FSQ morphology quantizers only")

        def f(zz):
            zm, za = zz[:, : tok.nm], zz[:, tok.nm:]
            mq = tok.morph_q
            m = (F.normalize(zm, dim=-1, eps=1e-6) / mq.scale if hasattr(mq, "embed") else fsq_cont(mq, zm))
            return torch.cat([m * tok.fsq_scale, fsq_cont(tok.amp_q, za) * tok.amp_scale], dim=-1)
        return run_fp32(f, z), mi, ai

    JM.quantize = quantize_c


def select_items(ds, split, name, prior_grid):
    """-> dict(prior=[items] or None, prior_desc) for the dataset's prior eval set."""
    mem, tim = ds.meta(split)
    if name in prior_grid:
        M, T = prior_grid[name]
        sel = np.flatnonzero(np.isin(mem, M) & np.isin(tim, T))
        return sel.tolist(), dict(split=split, n_items=int(len(sel)), members=[int(m) for m in M], times=[int(t) for t in T],
                                  items=None, subsample=None)
    if name in PRIOR_KEYS:
        tags = []
        for s in ds.manifest["splits"][split]["shards"]:
            h = ds._file(s["path"])
            tags += [t.decode().rstrip("\x00") for t in h["tag"]]
        tags = np.asarray(tags)
        sel = []
        for m, t, tag in PRIOR_KEYS[name]:
            hit = np.flatnonzero((mem == m) & (tim == t) & (tags == tag))
            if len(hit) != 1:
                raise RuntimeError(f"{name}: prior key ({m}, {t}, {tag}) matches {len(hit)} test items")
            sel.append(int(hit[0]))
        return sel, dict(split=split, n_items=len(sel), members=[int(k[0]) for k in PRIOR_KEYS[name]],
                         times=sorted({int(k[1]) for k in PRIOR_KEYS[name]}), items=sel,
                         subsample="prior per-dataset model's items, selected by joint (member, time, tag) keys")
    return None, None


def evaluate_set(ev, ds, codec, pou, typ, split, items, agree_key=None, keep=None, n_max=None):
    acc = Acc(ds.fields, ds.static_fields or [], caps=ev.caps)
    static_done = set()
    t0 = time.time()
    for k, i in enumerate(items):
        if ds.kind == "grid":
            ev.eval_grid_item(ds, codec, split, int(i), acc, static_done, typ, agree_key=agree_key, keep=keep)
        else:
            ev.eval_point_item(ds, codec, pou, split, int(i), acc, agree_key=agree_key, keep=keep, n_max=n_max)
        if (k + 1) % 50 == 0:
            print(f"   {ds.name}: {k + 1}/{len(items)} items ({time.time() - t0:.0f} s)", flush=True)
    return acc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--datasets", default="all")
    ap.add_argument("--out", required=True)
    ap.add_argument("--joint-root", default=os.environ.get("JOINT_LOCAL"))
    ap.add_argument("--max-items", type=int, default=None, help="evenly spaced subset of the test split (else all)")
    ap.add_argument("--prior-only", action="store_true",
                    help="datasets with a prior: evaluate only the prior set (it is also written as eval_set); others: "
                         "--max-items test items")
    ap.add_argument("--n-max", type=int, default=32)
    ap.add_argument("--no-crm-n24", action="store_true", help="skip nasa_crm's optional prior_eval_set_n24")
    ap.add_argument("--token-agreement", action="store_true", help="bf16 vs full-fp32 token agreement on prior sets")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--precision", default=None, choices=[None, "bf16", "fp32"])
    ap.add_argument("--allow-final", action="store_true", help="required to write into renders/joint_eval")
    ap.add_argument("--report", action="store_true", help="run scripts/joint/results_report.py afterwards")
    ap.add_argument("--chunk", type=int, default=1 << 18, help="PoU pairs per field-decoder chunk")
    ap.add_argument("--exclude-items", default="",
                    help="opt-in (rubber stress filter, 3 Dec 2026): comma list of test item indices left out of the "
                         "main eval set (after --max-items)")
    ap.add_argument("--per-item", action="store_true",
                    help="also write <dataset>_items.npz: per-item, per-field error sums of the main eval set")
    ap.add_argument("--gaot-constants", default=str(Path(__file__).resolve().parent / "gaot_constants.json"),
                    help="GAOT z-score constants for --per-item")
    ap.add_argument("--bypass-quant", action="store_true",
                    help="diagnostic: decode from the continuous (unquantized) latents")
    ap.add_argument("--transforms-from", default=None,
                    help="opt-in: a JSON {'transforms': {dataset: record}} (scripts/joint/global_norm_transforms.py) "
                         "whose records replace the checkpoint's for the datasets it lists (the normalization test)")
    args = ap.parse_args()

    out = Path(args.out)
    if out.resolve() in FINAL_DIRS and not args.allow_final:
        raise SystemExit(f"{out} is the report's unified section: only the final full-run checkpoint goes there "
                         "(pass --allow-final); check-run / smoke evaluations go to renders/joint_eval_check/")
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device if (torch.cuda.is_available() or args.device == "cpu") else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    root = args.joint_root or str(default_root())
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = build_from_checkpoint(ck, dev)
    if args.bypass_quant:
        bypass_quantization()
        print("[eval] --bypass-quant: decoding from the CONTINUOUS latents (diagnostic)", flush=True)
    precision = args.precision or cfg.get("precision", {}).get("precision", "bf16")
    plabel = "bf16-autocast, FSQ + enc-ctx fp32" if precision == "bf16" else "fp32"
    ckinfo = dict(path=str(Path(args.ckpt).resolve()), step=int(ck["step"]), sha256=sha16(args.ckpt),
                  run=Path(cfg["args"]["out"]).name)
    reg = load_registry()
    names = reg.names(args.datasets)
    ev = Evaluator(model, dev, precision, n_max=args.n_max, chunk=args.chunk, token_agreement=args.token_agreement)
    if args.per_item and Path(args.gaot_constants).exists():
        ev.gaot = {k: v for k, v in json.loads(Path(args.gaot_constants).read_text()).items() if not k.startswith("_")}
    pgrid = prior_grid_sets()
    script = f"scripts/joint/eval_joint.py (md5 {md5_self()})"
    trained = set(cfg.get("datasets", []))
    tf_from = json.loads(Path(args.transforms_from).read_text())["transforms"] if args.transforms_from else {}
    if tf_from:
        print(f"[eval] value transforms from {args.transforms_from} for {sorted(set(tf_from) & set(names))}", flush=True)
    print(f"[eval] {args.ckpt} step {ck['step']} phase {model.phase}; {len(names)} datasets -> {out}; precision "
          f"{plabel}; leaves n{args.n_max} / blocks", flush=True)
    for name in names:
        e = reg[name]
        typ, role = e["type"], e["role"]
        ds = JointDataset(name, root=root)
        split = "test"
        codec = (FieldCodec.from_record(tf_from[name]) if name in tf_from else
                 FieldCodec.from_record(cfg["transforms"][name]) if name in cfg.get("transforms", {})
                 else FieldCodec.from_dataset(ds))
        pou = PouCache(ds, overlap=OVERLAP, strict=True) if ds.kind == "points" else None
        n_all = ds.n_items(split)
        prior_items, prior_desc = (select_items(ds, split, name, pgrid) if name in PRIORS else (None, None))
        t0 = time.time()
        if args.prior_only and prior_items is not None:
            items, eval_desc = prior_items, dict(prior_desc)
        else:
            if args.max_items and args.max_items < n_all:
                items = np.unique(np.linspace(0, n_all - 1, args.max_items).round().astype(int)).tolist()
                eval_desc = dict(split=split, n_items=len(items), members="all", times="all", items=items,
                                 subsample=f"{len(items)} evenly spaced of {n_all} test items")
            else:
                items = list(range(n_all))
                eval_desc = dict(split=split, n_items=n_all, members="all", times="all", items=None, subsample=None)
            if args.exclude_items:                # opt-in (rubber stress filter, 3 Dec 2026): drop listed test items
                drop = {int(x) for x in args.exclude_items.split(",") if x.strip()}
                items = [i for i in items if i not in drop]
                eval_desc = dict(eval_desc, n_items=len(items), items=items, excluded_items=sorted(drop),
                                 subsample=(eval_desc.get("subsample") or "all test items") + f" without {sorted(drop)}")
        ev.items = [] if args.per_item else None
        acc = evaluate_set(ev, ds, codec, pou, typ, split, items)
        if args.per_item:
            ev.save_items(out / f"{name}_items.npz")
            ev.items = None                       # prior sets / extra protocols are not recorded
        summ = acc.summary(typ)
        leaf = (dict(setting="block", n_max=None, block=[GRID_BLOCK[ds.dim]] * ds.dim, base_div=None, overlap=OVERLAP,
                     knn=KNN, phase=0) if ds.kind == "grid" else
                dict(setting=f"n{args.n_max}", n_max=args.n_max, block=None,
                     base_div=ds.manifest["patch"]["base_div"], overlap=OVERLAP, knn=KNN, phase=0))
        tpf = summ["tokens_per_field"]["mean"]
        ppi = summ["points_per_item"]["mean"]
        bpt = bits_per_token(cfg["model"]["tok_kw"])
        rec = dict(schema=SCHEMA, dataset=name, type=typ, role=role, zero_shot=(role == "heldout"),
                   checkpoint=ckinfo, precision=plabel, leaf=leaf, fields=list(ds.fields), eval_set=eval_desc,
                   per_field_relL1=summ["per_field_relL1"], mean_relL1=summ["mean_relL1"],
                   pooled_relL1=summ["pooled_relL1"], tokens_per_field=summ["tokens_per_field"],
                   bits_per_token=round(bpt, 4), bits_per_point=(tpf * bpt / ppi) if ppi else None,
                   points_per_item=summ["points_per_item"], n_invalid_pairs=int(acc.n_invalid),
                   codebook_usage=summ["codebook_usage"], created=_dt.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
                   script=script)
        rec.update(per_field_relL2=summ["per_field_relL2"], mean_relL2=summ["mean_relL2"],
                   pooled_relL2=summ["pooled_relL2"], per_field_lsd=summ["per_field_lsd"], mean_lsd=summ["mean_lsd"],
                   metric_definitions=summ["metric_definitions"])
        if "per_time_relL1" in summ:
            rec["per_time_relL1"] = summ["per_time_relL1"]
        notes = []
        if args.bypass_quant:
            rec["quantization"] = "bypassed: continuous latents"
            notes.append("--bypass-quant: decoded from the continuous latents (no quantization)")
        if name in tf_from:
            rec["transforms_from"] = dict(path=str(Path(args.transforms_from).resolve()), record=codec.record())
            notes.append(f"value transforms from {args.transforms_from} (not the checkpoint's records)")
        if ds.static_fields:
            notes.append(f"static fields {ds.static_fields} evaluated once per member, excluded from the means")
        if codec.transformed():
            notes.append(f"trained in transformed space for " + ", ".join(f"{f} [{codec.describe(f)}]" for f in codec.transformed())
                         + "; metric in physical units after the "
                         "exact inverse")
        if role == "train" and name not in trained:
            notes.append("dataset was NOT in this checkpoint's training mixture")
        if prior_items is not None:
            if args.prior_only:
                pacc = acc
                notes.append("prior-only evaluation: eval_set is the prior set")
            else:
                pacc = evaluate_set(ev, ds, codec, pou, typ, split, prior_items, agree_key=name if args.token_agreement else None)
            ps = pacc.summary(typ)
            rec["prior_eval_set"] = dict(eval_set=prior_desc, fields=list(ds.fields), per_field_relL1=ps["per_field_relL1"],
                                         mean_relL1=ps["mean_relL1"], pooled_relL1=ps["pooled_relL1"],
                                         per_field_relL2=ps["per_field_relL2"], mean_relL2=ps["mean_relL2"],
                                         pooled_relL2=ps["pooled_relL2"], per_field_lsd=ps["per_field_lsd"],
                                         mean_lsd=ps["mean_lsd"],
                                         tokens_per_field=ps["tokens_per_field"], points_per_item=ps["points_per_item"])
            if args.token_agreement and args.prior_only:
                evaluate_set(ev, ds, codec, pou, typ, split, prior_items[:2], agree_key=name)
            if name == "nasa_crm" and not args.no_crm_n24:
                try:
                    a24 = evaluate_set(ev, ds, codec, pou, typ, split, prior_items, n_max=24)
                    s24 = a24.summary(typ)
                    rec["prior_eval_set_n24"] = dict(eval_set=prior_desc, fields=list(ds.fields),
                                                     per_field_relL1=s24["per_field_relL1"], mean_relL1=s24["mean_relL1"],
                                                     pooled_relL1=s24["pooled_relL1"], tokens_per_field=s24["tokens_per_field"],
                                                     points_per_item=s24["points_per_item"],
                                                     leaf=dict(leaf, setting="n24", n_max=24))
                except Exception as ex:                               # noqa: BLE001  (n24 sidecars not staged)
                    notes.append(f"prior_eval_set_n24 skipped ({type(ex).__name__}: {ex})")
        if ev.agree is not None:
            rec["token_agreement_bf16_vs_fp32"] = ev.agree.summary().get(name)
        rec["notes"] = "; ".join(notes)
        write_json_atomic(out / f"{name}.json", rec)
        hl = rec["pooled_relL1"] if typ == "grid3d" else rec["mean_relL1"]
        pr = rec.get("prior_eval_set", {})
        print(f"[eval] {name:18s} {typ:9s} {len(items)} items: headline {hl:.3f}% (mean {rec['mean_relL1']:.3f}, pooled "
              f"{rec['pooled_relL1']:.3f}) " + (f"| prior set mean {pr['mean_relL1']:.3f} pooled {pr['pooled_relL1']:.3f} "
                                                 if pr else "")
              + f"| {tpf:.0f} tokens/field, {rec['bits_per_point']:.3f} bits/pt | morph {summ['codebook_usage']['morph_bits']:.2f} "
              f"amp {summ['codebook_usage']['amp_bits']:.2f} bits | {time.time() - t0:.0f} s", flush=True)
    write_json_atomic(out / "_run.json", dict(checkpoint=ckinfo, precision=plabel,
                                              created=_dt.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
                                              notes=f"datasets {names}; training mixture {sorted(trained)}; leaves n{args.n_max} "
                                                    f"(points) / blocks (grids); {'prior-only; ' if args.prior_only else ''}"
                                                    f"max_items {args.max_items}; script {script}"))
    if args.report:
        subprocess.run([sys.executable, str(LIVE_REPO / "scripts/joint/results_report.py")], check=False, cwd=str(LIVE_REPO))
    print("[eval] done", flush=True)


if __name__ == "__main__":
    main()
