#!/usr/bin/env python
"""Normalization test diagnostics (renders/normalization_test, 2 Nov 2026): how well Ariadne's tokens carry the
per-patch statistics, under the per-dataset standardization (arm A) and under global per-variable constants (arm B,
scripts/joint/global_norm_transforms.py, passed with --transforms-from for the unmodified checkpoint).

The encoder normalizes every patch (leaf) by its own mean mu and std (sqrt(var + std_floor^2), std_floor 1e-4 in the
model's y units) and does not transmit them: the decoder reads m, s (log-std) off the quantized token (+ the leaf
graph context in the decoder mixer) and outputs m + exp(s) * shape. Per test item exactly as eval_joint.py evaluates it
(Evaluator.eval_grid_item / eval_point_item: whole item, every field, the same windows, precision and metric; only
Evaluator.run is replaced: the same tokens -> stat heads -> context decode, plus bookkeeping), per (dataset, field):

  ranges      percentiles of the true patch mean mu and log-std sigma in the arm's y units; the share of leaves whose
              std is floor-dominated (var < floor^2, i.e. sigma < log(sqrt(2) floor))
  errors      decoded patch statistics vs the true ones:
                mean_err_pct      100 sum_leaves n |T^-1(m) - T^-1(mu)| / sum_points |x|     (physical, like rel-L1)
                std_err_pct       100 sum_leaves n |e^s - e^sigma| (dx/dy at mu) / sum_points |x|
                logstd_mae        mean |s - sigma| (nats; all leaves and non-floor leaves)
              for m, s = the context decoder's heads (what the decoder uses), m0, s0 = the tokenizer's heads on the
              token alone (no context), and the reconstruction's own block mean / log-std (rec)
  amplitude   usage of the 1,024 amplitude levels: levels used, entropy, share at the 8 outermost levels on each side,
              percentiles of the level, Spearman correlation of the level with mu and with sigma; morph codes used
  clamp       share of leaves whose decoder log-std hits S_CLAMP (-12, 6)
  rel-L1      the field's relative L1 on these items (eval_joint's Acc; a cross-check of the full evaluation)

Codebook scan (--scan): the tokenizer's stat heads m0, s0 on ALL 8,192 x 1,024 tokens -> the patch statistics a token
can express on its own (range, per amplitude level), and per (dataset, field) the number of tokens whose (m0, s0) lie
inside the field's 1-99 % box of (mu, sigma): the resolution left for that field's statistics.

  python scripts/joint/norm_test_diag.py --ckpt $AE/Ariadne_public_fields_geo/ckpt_final.pt \\
      --datasets riemann2d,pdebench_cns2d,well_tgc64 [--transforms-from transforms_B.json] --max-items 512 \\
      --max-items-3d 64 --scan --out <dir>/diag.json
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from ariadne.joint.format import JointDataset, default_root, write_json_atomic   # noqa: E402
from ariadne.joint.mixture import prepare                                         # noqa: E402
from ariadne.joint.model import S_CLAMP, build_from_checkpoint                    # noqa: E402
from ariadne.joint.pou_cache import PouCache                                      # noqa: E402
from ariadne.joint.registry import load_registry                                  # noqa: E402
from ariadne.joint.transforms import FieldCodec                                   # noqa: E402
from ariadne.joint.windows import OVERLAP, collate_windows                        # noqa: E402
from ariadne.model.mixed_precision import precision_mode, run_fp32                # noqa: E402

PCT = [0.0, 0.1, 1.0, 5.0, 25.0, 50.0, 75.0, 95.0, 99.0, 99.9, 100.0]
OUTER = 8                                    # amplitude levels counted as "outer" on each side


def load_module(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def select(n_all, max_items):
    """eval_joint.py --max-items: evenly spaced test items."""
    if max_items and max_items < n_all:
        return np.unique(np.linspace(0, n_all - 1, max_items).round().astype(int)).tolist()
    return list(range(n_all))


def entropy_bits(idx, size):
    c = np.bincount(np.asarray(idx, np.int64), minlength=size).astype(np.float64)
    p = c[c > 0] / max(c.sum(), 1.0)
    return float(-(p * np.log2(p)).sum()) if p.size else 0.0, int((c > 0).sum())


def spearman(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.size < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    ra = np.argsort(np.argsort(a, kind="stable"), kind="stable").astype(np.float64)
    rb = np.argsort(np.argsort(b, kind="stable"), kind="stable").astype(np.float64)
    return float(np.corrcoef(ra, rb)[0, 1])


def pct(x):
    x = np.asarray(x, np.float64)
    return {f"p{q:g}": float(v) for q, v in zip(PCT, np.percentile(x, PCT))} if x.size else {}


def make_evaluator(EJ):
    class DiagEvaluator(EJ.Evaluator):
        """eval_joint.Evaluator whose run() also records, per window (= one field of one item), the per-leaf true
        and decoded patch statistics. Decoding = JointTokenizer.reconstruct (phase B), the same operations."""

        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.store = {}                    # (dataset, field) -> {key: [arrays]}
            self.checked = False

        @torch.no_grad()
        def run(self, windows, collect_tokens=True, agree_key=None):
            model = self.model
            if model.phase != "B":
                raise SystemExit("norm_test_diag: phase-B checkpoints only")
            preds, toks = [], []
            L = len(windows[0]["leaf_logh"])
            per = max(1, self.max_batch_leaves // max(L, 1))
            for i in range(0, len(windows), per):
                b = prepare(collate_windows(windows[i:i + per]), self.dev)
                with precision_mode(self._mode(), self.dev):
                    tk = model.tokens(b, use_ctx=True, grad=False)
                    z = tk["z"]
                    m0, s0 = model.stat_heads(z)
                    c, m, s, s_raw = model.dec.leaf_context_dim(z, m0, s0, b["leaf_logh"], b["leaf_logn"],
                                                                b["leaf_dim3"], b["e_src"], b["e_dst"], b["e_rel"],
                                                                b["e_logr"], use_mixer=True)
                    out = model.dec.point_values(c, m, s, b["p_pt"], b["p_leaf"], b["p_u"], b["p_own"], int(b["n_q"]),
                                                 chunk=self.chunk).float()
                if not self.checked:          # the token latent is (unit code, amplitude level): the scan's z
                    zz = torch.cat([model.tok.morph_q.embed[tk["morph_idx"]], self.amp_lat[tk["amp_idx"]][:, None]], -1)
                    self.z_check = float((zz - z).abs().max())
                    self.checked = True
                Lb = int(b["leaf_win"].shape[0])
                qw, ql = b["q_win"].long(), b["q_leaf"].long()
                ones = torch.ones_like(out, dtype=torch.float64)
                cnt_q = torch.zeros(Lb, dtype=torch.float64, device=out.device).index_add_(0, ql, ones)
                s1 = torch.zeros(Lb, dtype=torch.float64, device=out.device).index_add_(0, ql, out.double())
                rmean = s1 / cnt_q.clamp_min(1.0)
                d2 = (out.double() - rmean[ql]) ** 2
                s2 = torch.zeros(Lb, dtype=torch.float64, device=out.device).index_add_(0, ql, d2)
                floor = float(model.tok.std_floor)
                rlog = 0.5 * torch.log(s2 / cnt_q.clamp_min(1.0) + floor ** 2)
                lw = b["leaf_win"].to(out.device)
                o64 = out.double()
                cnt = b["leaf_mask"].sum(1)
                for w in range(int(b["n_win"])):
                    sel = lw == w
                    pm = qw == w
                    preds.append(o64[pm].cpu().numpy())
                    toks.append((tk["morph_idx"][sel].cpu().numpy(), tk["amp_idx"][sel].cpu().numpy()))
                    meta = b["meta"][w]
                    st = self.store.setdefault((meta["ds"], meta["field"]), {})
                    for k, v in (("mu", tk["mean"]), ("sig", tk["logstd"]), ("m", m), ("s", s), ("s_raw", s_raw),
                                 ("m0", m0), ("s0", s0), ("mrec", rmean), ("srec", rlog), ("cnt", cnt),
                                 ("amp", tk["amp_idx"]), ("morph", tk["morph_idx"])):
                        st.setdefault(k, []).append(v[sel].detach().cpu().numpy())
                    # the window's value transform (per item for arms C / D): kind code, c, center, scale per leaf
                    nl = int(sel.sum())
                    for k, v in zip(("p_kind", "p_c", "p_center", "p_scale"), self.item_codec.params(meta["field"])):
                        st.setdefault(k, []).append(np.full(nl, v, np.float64))
            return preds, toks

    return DiagEvaluator


def summarize(st, codec, f, sum_abs_x, floor, amp_L, morph_K):
    """Per-field summary. Every leaf carries its window's transform (p_kind / p_c / p_center / p_scale), so arms with
    per-item constants (C, D) convert exactly; with dataset constants (A, B) these arrays are constant."""
    cat = {k: np.concatenate(v) for k, v in st.items()}
    mu, sig, cnt = cat["mu"].astype(np.float64), cat["sig"].astype(np.float64), cat["cnt"].astype(np.float64)
    pk, pc, pce, psc = cat["p_kind"], cat["p_c"], cat["p_center"], cat["p_scale"]
    if not np.isin(pk, (0.0, 1.0)).all():
        raise SystemExit(f"{codec.dataset}/{f}: only the none / asinh transforms are handled")
    asinh = pk == 1.0

    def X(y):                                    # model units -> physical, per leaf (transforms.inverse_torch_vec)
        y = np.asarray(y, np.float64)
        return pce + psc * np.where(asinh, pc * np.sinh(y / pc), y)

    dxdy = psc * np.where(asinh, np.cosh(mu / pc), 1.0)
    r = codec.records[f]
    xmu = X(mu)
    nonfloor = sig >= math.log(math.sqrt(2.0) * floor)
    mean_abs_x = float(sum_abs_x / max(cnt.sum(), 1.0))
    per_item = bool(np.ptp(psc) > 0 or np.ptp(pce) > 0)
    out = dict(kind=r["kind"], c=r["c"], center=float(np.median(pce)) if per_item else r["center"],
               scale=float(np.median(psc)) if per_item else r["scale"], per_item_constants=per_item,
               n_leaves=int(mu.size), n_points=int(cnt.sum()), mean_abs_x=mean_abs_x,
               step_1pct=float(np.median(0.01 * mean_abs_x / dxdy)),
               ranges=dict(mu=pct(mu), logstd=pct(sig), mu_phys=pct(xmu)),
               floor_frac=float((~nonfloor).mean()))
    errs = {}
    for tag, mk, sk in (("dec", "m", "s"), ("tok", "m0", "s0"), ("rec", "mrec", "srec")):
        mm, ss = cat[mk].astype(np.float64), cat[sk].astype(np.float64)
        dmean = np.abs(X(mm) - xmu)
        dstd = np.abs(np.exp(ss) - np.exp(sig)) * dxdy
        e = dict(mean_err_pct=float(100.0 * (cnt * dmean).sum() / max(sum_abs_x, 1e-300)),
                 std_err_pct=float(100.0 * (cnt * dstd).sum() / max(sum_abs_x, 1e-300)),
                 logstd_mae=float(np.abs(ss - sig).mean()),
                 logstd_mae_nonfloor=float(np.abs(ss - sig)[nonfloor].mean()) if nonfloor.any() else None,
                 logstd_bias=float((ss - sig).mean()),
                 mean_bias_y=float((mm - mu).mean()), mean_mae_y=float(np.abs(mm - mu).mean()))
        errs[tag] = e
    out["errors"] = errs
    s_raw = cat["s_raw"].astype(np.float64)
    out["clamp_frac"] = dict(low=float((s_raw < S_CLAMP[0]).mean()), high=float((s_raw > S_CLAMP[1]).mean()))
    amp, morph = cat["amp"].astype(np.int64), cat["morph"].astype(np.int64)
    ab, au = entropy_bits(amp, amp_L)
    mb, mu_ = entropy_bits(morph, morph_K)
    out["amplitude"] = dict(levels_used=au, entropy_bits=ab, outer_frac=float(((amp < OUTER) | (amp >= amp_L - OUTER)).mean()),
                            min=int(amp.min()), max=int(amp.max()), pct=pct(amp),
                            spearman_mu=spearman(amp, mu), spearman_logstd=spearman(amp, sig),
                            hist=np.bincount(amp, minlength=amp_L).tolist())
    out["morph"] = dict(codes_used=mu_, entropy_bits=mb)
    out["tokens_used"] = int(np.unique(morph * amp_L + amp).size)
    return out, cat


@torch.no_grad()
def codebook_scan(model, amp_lat, dev, chunk=1 << 20):
    """m0, s0 of the tokenizer's stat heads on every (morph code, amplitude level) token."""
    E = model.tok.morph_q.embed.float()                       # (K, d) unit codes = the token's morph latent
    K, A = int(E.shape[0]), int(amp_lat.shape[0])
    m0 = torch.empty(K * A, dtype=torch.float32)
    s0 = torch.empty(K * A, dtype=torch.float32)
    kk = torch.arange(K, device=dev).repeat_interleave(A)
    aa = torch.arange(A, device=dev).repeat(K)
    for i in range(0, K * A, chunk):
        z = torch.cat([E[kk[i:i + chunk]], amp_lat[aa[i:i + chunk]][:, None]], -1)
        a, b = run_fp32(model.tok.head_m, z)[:, 0], run_fp32(model.tok.head_s, z)[:, 0]
        m0[i:i + chunk], s0[i:i + chunk] = a.cpu(), b.cpu()
    return m0.view(K, A).numpy(), s0.view(K, A).numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--datasets", required=True)
    ap.add_argument("--out", required=True, help="output JSON (a sibling <stem>_leaves.npz holds a leaf subsample)")
    ap.add_argument("--transforms-from", default=None, help="value-transform records replacing the checkpoint's")
    ap.add_argument("--arm", default=None, help="label stored in the output")
    ap.add_argument("--max-items", type=int, default=512, help="evenly spaced test items (2D / point datasets)")
    ap.add_argument("--max-items-3d", type=int, default=64, help="evenly spaced test items (3D grids)")
    ap.add_argument("--scan", action="store_true", help="also scan the stat heads over the whole codebook")
    ap.add_argument("--keep-leaves", type=int, default=100000, help="leaves per (dataset, field) kept in the npz")
    ap.add_argument("--joint-root", default=os.environ.get("JOINT_LOCAL"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--precision", default=None, choices=[None, "bf16", "fp32"])
    args = ap.parse_args()

    EJ = load_module("eval_joint", HERE / "eval_joint.py")
    dev = torch.device(args.device if (torch.cuda.is_available() or args.device == "cpu") else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    root = args.joint_root or str(default_root())
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = build_from_checkpoint(ck, dev)
    precision = args.precision or cfg.get("precision", {}).get("precision", "bf16")
    tf_from = json.loads(Path(args.transforms_from).read_text())["transforms"] if args.transforms_from else {}
    reg = load_registry()
    names = reg.names(args.datasets)
    tok = model.tok
    amp_lat = (tok.amp_q.indices_to_codes(torch.arange(int(tok.amp_L), device=dev)).float()
               .reshape(int(tok.amp_L), -1)[:, 0] * float(tok.amp_scale))
    Ev = make_evaluator(EJ)
    ev = Ev(model, dev, precision, n_max=32)
    ev.amp_lat = amp_lat
    t_all = time.time()
    res = dict(created=_dt.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"), checkpoint=str(Path(args.ckpt).resolve()),
               step=int(ck["step"]), arm=args.arm, transforms_from=args.transforms_from, precision=precision,
               std_floor=float(tok.std_floor), s_clamp=list(S_CLAMP), amp_levels=int(tok.amp_L),
               morph_codes=int(tok.morph_q.codebook_size), datasets={}, script="scripts/joint/norm_test_diag.py")
    keep = {}
    rng = np.random.default_rng(0)
    for name in names:
        ds = JointDataset(name, root=root)
        typ = reg[name]["type"]
        codec = (FieldCodec.from_record(tf_from[name]) if name in tf_from else
                 FieldCodec.from_record(cfg["transforms"][name]) if name in cfg.get("transforms", {})
                 else FieldCodec.from_dataset(ds))
        pou = PouCache(ds, overlap=OVERLAP, strict=True) if ds.kind == "points" else None
        n_all = ds.n_items("test")
        items = select(n_all, args.max_items_3d if typ == "grid3d" else args.max_items)
        ev.store = {}
        t0 = time.time()
        acc = EJ.evaluate_set(ev, ds, codec, pou, typ, "test", items)
        summ = acc.summary(typ)
        dsr = dict(type=typ, n_items=len(items), n_test=n_all, items=items if len(items) < n_all else None,
                   relL1=summ["per_field_relL1"], mean_relL1=summ["mean_relL1"], pooled_relL1=summ["pooled_relL1"],
                   record=codec.record(), fields={})
        for f in ds.fields:
            st = ev.store.get((name, f))
            if not st:
                continue
            fs, cat = summarize(st, codec, f, acc.tot[f], float(tok.std_floor), int(tok.amp_L),
                                int(tok.morph_q.codebook_size))
            fs["relL1"] = summ["per_field_relL1"].get(f)
            dsr["fields"][f] = fs
            n = cat["mu"].size
            sel = np.sort(rng.choice(n, size=min(n, args.keep_leaves), replace=False))
            for k in ("mu", "sig", "m", "s", "m0", "s0", "mrec", "srec", "amp", "morph"):
                keep[f"{name}/{f}/{k}"] = cat[k][sel].astype(np.int32 if k in ("amp", "morph") else np.float32)
            e = fs["errors"]["dec"]
            print(f"[diag] {name:15s} {f:12s} relL1 {fs['relL1']:.3f}% | mean err {e['mean_err_pct']:.3f}% std err "
                  f"{e['std_err_pct']:.3f}% logstd MAE {e['logstd_mae']:.3f} | mu p1..p99 [{fs['ranges']['mu']['p1']:.4g}, "
                  f"{fs['ranges']['mu']['p99']:.4g}] logstd [{fs['ranges']['logstd']['p1']:.3g}, "
                  f"{fs['ranges']['logstd']['p99']:.3g}] floor {100 * fs['floor_frac']:.1f}% | amp levels "
                  f"{fs['amplitude']['levels_used']} ({fs['amplitude']['entropy_bits']:.2f} b, outer "
                  f"{100 * fs['amplitude']['outer_frac']:.2f}%) rho(amp,mu) {fs['amplitude']['spearman_mu']} "
                  f"rho(amp,logstd) {fs['amplitude']['spearman_logstd']}", flush=True)
        dsr["seconds"] = time.time() - t0
        res["datasets"][name] = dsr
    res["z_check_max_abs"] = getattr(ev, "z_check", None)
    if args.scan:
        t0 = time.time()
        m0, s0 = codebook_scan(model, amp_lat, dev)
        sc = dict(m0=pct(m0), s0=pct(s0),
                  per_level=dict(m0_median=np.median(m0, 0).tolist(), m0_min=m0.min(0).tolist(), m0_max=m0.max(0).tolist(),
                                 s0_median=np.median(s0, 0).tolist(), s0_min=s0.min(0).tolist(), s0_max=s0.max(0).tolist()),
                  boxes={})
        for name, dsr in res["datasets"].items():
            for f, fs in dsr["fields"].items():
                rm, rs = fs["ranges"]["mu"], fs["ranges"]["logstd"]
                inb = (m0 >= rm["p1"]) & (m0 <= rm["p99"]) & (s0 >= rs["p1"]) & (s0 <= rs["p99"])
                inm = (m0 >= rm["p1"]) & (m0 <= rm["p99"])
                sc["boxes"][f"{name}/{f}"] = dict(tokens_in_box=int(inb.sum()), frac_in_box=float(inb.mean()),
                                                  tokens_in_mu_band=int(inm.sum()),
                                                  levels_in_box=int(inb.any(0).sum()), codes_in_box=int(inb.any(1).sum()))
        sc["seconds"] = time.time() - t0
        res["scan"] = sc
    res["seconds"] = time.time() - t_all
    out = Path(args.out)
    write_json_atomic(out, res)
    np.savez_compressed(out.with_name(out.stem + "_leaves.npz"), **keep)
    print(f"[diag] -> {out} ({res['seconds']:.0f} s; latent check max |dz| {res['z_check_max_abs']})", flush=True)


if __name__ == "__main__":
    main()
