#!/usr/bin/env python
"""Token affine action (renders/token_affine_action, 3 Nov 2026): how Ariadne's tokens transform when a field is
renormalized, y -> a y + b, in MODEL space (after the value codec, so only the tokenizer acts). Measurement only.

Per test item and field, the field y (model units, the checkpoint's codec) is encoded and decoded under a list of
input maps. Every map is an affine pair (A, B) per (item, field): the encoder sees A y + B, and the decoded values are
mapped back to y units, y_hat = (out - B) / A. The maps:

  base          A = 1, B = 0 (the evaluation as eval_joint.py runs it)
  near          a = 1.001, b = 0.001: the noise reference for hard code assignments
  m:a,b         model-space renormalization, a in {0.5, 2, 10} x b in {-1, 0, 1}, plus (1, +-1), (0.1, 0), (0.01, 0)
  p:al,be       physical renormalization x -> al x + be s_f (s_f = the field's codec scale), for fields whose codec
                is linear (kind none): in model units a = al, b = (al - 1) c_f / s_f + be; skipped when it coincides
                with a model-space map (|c_f / s_f| < 1e-3)
  ps            per-sample normalization in model space: (y - mu) / max(sd, 0.05) with the item-field's own mean / std
  ps:a,b        the same per-sample normalization applied to a y + b (exact invariance by construction, up to rounding
                and the 0.05 floor)

Per window the script keeps, for every leaf (patch): the pre-quantization code zpre (8 morph + 1 amplitude), the morph
code index and amplitude level, the true patch mean / log-std of the encoder input, the token-only stat heads (m0, s0)
and the context decoder's heads (m, s), all in the encoder-input units; and per window the error sums of y_hat against
y, against the base reconstruction and (ps:a,b) against the ps reconstruction (normalizer sum |y - mean(y)|), plus
rel-L1 in physical units.
A codebook scan gives the token's own mean / log-std readout per amplitude level (median over the 8,192 codes).

  python scripts/joint/token_affine_action.py --ckpt $AE/Ariadne_public_fields_geo/ckpt_final.pt \\
      --datasets riemann2d,ieu2d_gauss,pdebench_cns2d,awa2d_csin,superwing --items 16 --out <dir>/collect_bf16
"""
from __future__ import annotations

import argparse
import datetime as _dt
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from ariadne.dataloader.pointcloud_patches import canonical                      # noqa: E402
from ariadne.joint.format import JointDataset, default_root, write_json_atomic   # noqa: E402
from ariadne.joint.mixture import prepare                                         # noqa: E402
from ariadne.joint.model import build_from_checkpoint                             # noqa: E402
from ariadne.joint.pou_cache import PouCache, leaves_geometry_cached              # noqa: E402
from ariadne.joint.registry import load_registry                                  # noqa: E402
from ariadne.joint.transforms import FieldCodec                                   # noqa: E402
from ariadne.joint.windows import KNN, OVERLAP, PointItem, collate_windows, finish, window_edges   # noqa: E402
from ariadne.model.mixed_precision import precision_mode, run_fp32                # noqa: E402

MODEL_MAPS = [(1.0, -1.0), (1.0, 1.0)] + [(a, b) for a in (0.5, 2.0, 10.0) for b in (-1.0, 0.0, 1.0)] + \
             [(0.1, 0.0), (0.01, 0.0)]
PHYS_MAPS = [(al, be) for al in (0.5, 2.0, 10.0) for be in (-1.0, 0.0, 1.0)]
PS_MAPS = [(10.0, 1.0), (0.5, -1.0), (2.0, 0.0)]
PS_FLOOR = 0.05                       # per-sample scale floor in model units (arm C's 0.05 sigma_A)
NEAR = (1.001, 0.001)


def load_module(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def select(n_all, k):
    if k and k < n_all:
        return np.unique(np.linspace(0, n_all - 1, k).round().astype(int)).tolist()
    return list(range(n_all))


def maps_for(y, rec):
    """-> [(tag, A, B)] for one (item, field): y the field in model units (float32), rec its codec record."""
    out = [("base", 1.0, 0.0), ("near", *NEAR)]
    out += [(f"m:{a:g},{b:g}", a, b) for a, b in MODEL_MAPS]
    if rec["kind"] == "none":
        cs = float(rec["center"]) / float(rec["scale"])
        if abs(cs) >= 1e-3:
            out += [(f"p:{al:g},{be:g}", al, (al - 1.0) * cs + be) for al, be in PHYS_MAPS]
    y64 = np.asarray(y, np.float64)
    mu, sd = float(y64.mean()), float(y64.std())
    s = max(sd, PS_FLOOR)
    out.append(("ps", 1.0 / s, -mu / s))
    for a, b in PS_MAPS:                     # per-sample normalization of a y + b: ((a y + b) - (a mu + b)) / max(a sd, f)
        s2 = max(a * sd, PS_FLOOR)
        out.append((f"ps:{a:g},{b:g}", a / s2, (b - (a * mu + b)) / s2))
    return out, mu, sd


def apply(y, tag, A, B, mu, sd):
    """Encoder input for map (A, B) in float32. The ps:a,b maps first form a y + b in float32 and then normalize it
    with its own statistics, as a user would, so rounding is part of the test."""
    y = np.asarray(y, np.float32)
    if tag.startswith("ps:"):
        a, b = (float(v) for v in tag[3:].split(","))
        yt = (np.float32(a) * y + np.float32(b)).astype(np.float32)
        t64 = yt.astype(np.float64)
        s2 = max(float(t64.std()), PS_FLOOR)
        return ((t64 - t64.mean()) / s2).astype(np.float32)
    return (np.float64(A) * y.astype(np.float64) + np.float64(B)).astype(np.float32)


class Collector:
    def __init__(self, model, dev, precision, n_max=32, chunk=1 << 18, max_batch_leaves=65536, no_messages=False):
        self.model, self.dev, self.precision, self.no_messages = model, dev, precision, bool(no_messages)
        self.n_max, self.chunk, self.max_batch_leaves = int(n_max), int(chunk), int(max_batch_leaves)
        self.leaves = {}                     # (ds, field, tag) -> {key: [arrays]}
        self.sums = {}                       # (ds, field, tag) -> {key: float}
        self._grid = {}

    def _mode(self):
        return "bf16" if self.precision == "bf16" else "fp32"

    @torch.no_grad()
    def run(self, windows):
        """-> per window: dict of per-leaf arrays + the decoded values at the query points."""
        model = self.model
        res = []
        L = len(windows[0]["leaf_logh"])
        per = max(1, self.max_batch_leaves // max(L, 1))
        for i in range(0, len(windows), per):
            b = prepare(collate_windows(windows[i:i + per]), self.dev)
            with precision_mode(self._mode(), self.dev):
                tk = model.tokens(b, use_ctx=True, grad=False, no_messages=self.no_messages)
                z = tk["z"]
                m0, s0 = model.stat_heads(z)
                c, m, s, s_raw = model.dec.leaf_context_dim(z, m0, s0, b["leaf_logh"], b["leaf_logn"], b["leaf_dim3"],
                                                            b["e_src"], b["e_dst"], b["e_rel"], b["e_logr"],
                                                            use_mixer=True)
                out = model.dec.point_values(c, m, s, b["p_pt"], b["p_leaf"], b["p_u"], b["p_own"], int(b["n_q"]),
                                             chunk=self.chunk).float()
            lw, qw = b["leaf_win"].to(out.device), b["q_win"].to(out.device)
            for w in range(int(b["n_win"])):
                sel = lw == w
                d = {k: v[sel].detach().float().cpu().numpy() for k, v in
                     (("zpre", tk["zpre"]), ("mu", tk["mean"]), ("sig", tk["logstd"]), ("m0", m0), ("s0", s0),
                      ("m", m), ("s", s), ("s_raw", s_raw))}
                d["morph"] = tk["morph_idx"][sel].cpu().numpy().astype(np.int32)
                d["amp"] = tk["amp_idx"][sel].cpu().numpy().astype(np.int32)
                d["out"] = out[qw == w].double().cpu().numpy()
                res.append(d)
        return res

    def grid_builder(self, ds):
        EJ = sys.modules["eval_joint"]
        key = (ds.dim, tuple(ds.grid_shape))
        if key not in self._grid:
            if ds.dim != 2:
                raise SystemExit("token_affine_action: 2D grids and point sets only")
            self._grid[key] = EJ.Grid2DBuilder(ds.grid_shape, EJ.GRID_BLOCK[2], OVERLAP, KNN)
        return self._grid[key]

    def item(self, ds, codec, pou, i):
        """Every (valid field, map) window of one test item -> self.leaves / self.sums."""
        recs = codec.records
        if ds.kind == "grid":
            it = ds.item("test", i)
            bld = self.grid_builder(ds)
            fields = [(fi, f, codec.forward(f, it["values"][fi]).ravel(), it["values"][fi].ravel())
                      for fi, f in enumerate(ds.fields) if it["valid"][fi]]
            mk = lambda yin, f: bld.window(yin.reshape(ds.grid_shape), dict(ds=ds.name, field=f))   # noqa: E731
            gidx = None
        else:
            item = PointItem(ds, "test", i, codec, pou)
            lv = item.leaves(self.n_max, 0)
            L = len(lv["count"])
            win = np.arange(L, dtype=np.int64)
            edges = window_edges(lv, win, np.ones(L, bool))
            pos, mask, idx = canonical(item.pts, lv["cells"], self.n_max, leaves=win)
            geo = leaves_geometry_cached(pos, mask, idx, lv["center"], lv["half"], np.asarray(lv["lc"].depth),
                                         lv["count"], item.pts, OVERLAP, KNN, pairs=lv["ip"], leaf_ids=win,
                                         q_leaves=None, edges=edges, u_on_device=True)
            x = ds.item("test", i)["values"]
            fields = [(fi, f, item.values[:, fi], x[:, fi]) for fi, f in enumerate(ds.fields) if item.valid[fi]]
            mk = lambda yin, f: finish(geo, idx, yin, item.dim3, dict(ds=ds.name, field=f), extent=item.extent)  # noqa: E731
            gidx = geo["q_gidx"]
        for fi, f, y, xphys in fields:
            maps, mu, sd = maps_for(y, recs[f])
            ws = [mk(apply(y, tag, A, B, mu, sd), f) for tag, A, B in maps]
            if gidx is None:
                gidx = bld.gl.carve[ws[0]["q_leaf"], ws[0]["q_slot"]]
            res = self.run(ws)
            yq = np.asarray(y, np.float64)[gidx]
            xq = np.asarray(xphys, np.float64)[gidx]
            norm = float(np.abs(yq - yq.mean()).sum())
            base_hat = ps_hat = None
            for (tag, A, B), d in zip(maps, res):
                yhat = (d.pop("out") - B) / A
                if tag == "base":
                    base_hat = yhat
                if tag == "ps":
                    ps_hat = yhat
                key = (ds.name, f, tag)
                st = self.leaves.setdefault(key, {})
                for k, v in d.items():
                    st.setdefault(k, []).append(v)
                st.setdefault("item", []).append(np.full(len(d["mu"]), i, np.int32))
                sm = self.sums.setdefault(key, dict(err=0.0, gap=0.0, gap_ps=0.0, norm=0.0, perr=0.0, pabs=0.0,
                                                    n_win=0, A=[], B=[]))
                sm["err"] += float(np.abs(yhat - yq).sum())
                sm["gap"] += float(np.abs(yhat - base_hat).sum())
                if tag.startswith("ps:"):                 # against the per-sample normalized base (exactness check)
                    sm["gap_ps"] += float(np.abs(yhat - ps_hat).sum())
                sm["norm"] += norm
                xh = codec.inverse(f, yhat)
                sm["perr"] += float(np.abs(xh - xq).sum())
                sm["pabs"] += float(np.abs(xq).sum())
                sm["n_win"] += 1
                sm["A"].append(float(A)); sm["B"].append(float(B))


@torch.no_grad()
def level_readout(model, dev, chunk=1 << 20):
    """Token-only stat heads over every (morph code, amplitude level): per level the median / p5 / p95 over codes."""
    tok = model.tok
    A = int(tok.amp_L)
    amp_lat = (tok.amp_q.indices_to_codes(torch.arange(A, device=dev)).float().reshape(A, -1)[:, 0]
               * float(tok.amp_scale))
    E = tok.morph_q.embed.float() * (float(tok.fsq_scale) / float(tok.morph_q.scale))   # = quantize()'s morph latent
    K = int(E.shape[0])
    m0 = torch.empty(K * A)
    s0 = torch.empty(K * A)
    kk = torch.arange(K, device=dev).repeat_interleave(A)
    aa = torch.arange(A, device=dev).repeat(K)
    for i in range(0, K * A, chunk):
        z = torch.cat([E[kk[i:i + chunk]], amp_lat[aa[i:i + chunk]][:, None]], -1)
        m0[i:i + chunk] = run_fp32(tok.head_m, z)[:, 0].cpu()
        s0[i:i + chunk] = run_fp32(tok.head_s, z)[:, 0].cpu()
    m0, s0 = m0.view(K, A).numpy(), s0.view(K, A).numpy()
    q = lambda x, p: np.percentile(x, p, axis=0).tolist()      # noqa: E731
    return dict(m0_median=q(m0, 50), m0_p5=q(m0, 5), m0_p95=q(m0, 95), s0_median=q(s0, 50), s0_p5=q(s0, 5),
                s0_p95=q(s0, 95), s0_min=float(s0.min()), s0_max=float(s0.max()), m0_min=float(m0.min()),
                m0_max=float(m0.max()), s0_code_median=np.median(s0, 1).tolist(),
                amp_lat=amp_lat.cpu().numpy().tolist())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--datasets", required=True)
    ap.add_argument("--out", required=True, help="output prefix: <out>.json + <out>_leaves.npz")
    ap.add_argument("--items", type=int, default=16, help="evenly spaced test items per dataset")
    ap.add_argument("--joint-root", default=os.environ.get("JOINT_LOCAL"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--precision", default=None, choices=[None, "bf16", "fp32"])
    ap.add_argument("--no-messages", action="store_true",
                    help="diagnostic: encoder context without inter-patch messages (tokens off-distribution; only the "
                         "token comparisons are meaningful)")
    args = ap.parse_args()

    load_module("eval_joint", HERE / "eval_joint.py")
    dev = torch.device(args.device if (torch.cuda.is_available() or args.device == "cpu") else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    root = args.joint_root or str(default_root())
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = build_from_checkpoint(ck, dev)
    if model.phase != "B" or not hasattr(model.tok.morph_q, "embed"):
        raise SystemExit("phase-B checkpoints with a cosine-VQ morph codebook only")
    precision = args.precision or cfg.get("precision", {}).get("precision", "bf16")
    reg = load_registry()
    col = Collector(model, dev, precision, no_messages=args.no_messages)
    t_all = time.time()
    meta = dict(created=_dt.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"), checkpoint=str(Path(args.ckpt).resolve()),
                step=int(ck["step"]), precision=precision, std_floor=float(model.tok.std_floor),
                amp_levels=int(model.tok.amp_L), morph_codes=int(model.tok.morph_q.codebook_size),
                ps_floor=PS_FLOOR, near=list(NEAR), no_messages=bool(args.no_messages),
                script="scripts/joint/token_affine_action.py", datasets={})
    for name in reg.names(args.datasets):
        ds = JointDataset(name, root=root)
        codec = (FieldCodec.from_record(cfg["transforms"][name]) if name in cfg.get("transforms", {})
                 else FieldCodec.from_dataset(ds))
        pou = PouCache(ds, overlap=OVERLAP, strict=True) if ds.kind == "points" else None
        items = select(ds.n_items("test"), args.items)
        t0 = time.time()
        for k, i in enumerate(items):
            col.item(ds, codec, pou, int(i))
        meta["datasets"][name] = dict(type=reg[name]["type"], items=items, fields=list(ds.fields),
                                      records={f: codec.records[f] for f in ds.fields}, seconds=time.time() - t0)
        print(f"[affine] {name}: {len(items)} items in {time.time() - t0:.0f} s", flush=True)
    t0 = time.time()
    meta["level_readout"] = level_readout(model, dev)
    meta["embed"] = model.tok.morph_q.embed.float().cpu().numpy().tolist()
    meta["sums"] = {"/".join(k): v for k, v in col.sums.items()}
    meta["seconds"] = time.time() - t_all
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    keep = {}
    for (name, f, tag), st in col.leaves.items():
        for k, v in st.items():
            keep[f"{name}/{f}/{tag}/{k}"] = np.concatenate(v)
    np.savez_compressed(str(out) + "_leaves.npz", **keep)
    write_json_atomic(Path(str(out) + ".json"), meta)
    print(f"[affine] -> {out}.json / _leaves.npz ({meta['seconds']:.0f} s; scan {time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
