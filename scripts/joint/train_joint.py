#!/usr/bin/env python
"""Train the UNIFIED patch-graph tokenizer (one set of weights for 2D/3D grids, 2D meshes, 3D surfaces, 3D volumes).

Design: scripts/joint/JOINT_TRAINER_DESIGN.md. Model: ariadne/joint/model.py (JointTokenizer = per-patch GNN encoder
+ 2-hop encoder context + morph/amp FSQ (23.08 bits, one token per leaf per field) + context decoder). Windows:
ariadne/joint/windows.py. Mixture / streams: ariadne/joint/mixture.py. Transforms: ariadne/joint/transforms.py.

  JOINT_LOCAL=$(ARIADNE=$SNAP bash $SNAP/scripts/joint/stage_to_local.sh --datasets <sel> --splits train,val \
                --pou-strict --pou-n-max 16,32,64) || exit 1
  export JOINT_POU_STRICT=1
  python scripts/joint/train_joint.py --datasets <sel> --joint-root $JOINT_LOCAL --out $AE/Joint_<run> \
      [--steps 200000] [--stop-at 30000] [--phase-a-steps 10000] [--resume auto]

Schedule (section 2.4 / 6). One optimizer step = one micro-batch per data type (sequential forward / backward, loss
x 1/n_types, gradient accumulation), global clip 1.0, AdamW (wd 0.01).
  phase A  steps [0, S_A): patch-local tokenizer: L1 of the LOCAL decoder over all valid points of every window leaf
           + 0.1 aux (|head_m(z) - mean| + |head_s(z) - logstd|), no encoder context, no context decoder.
  switch   at S_A: context decoder warm-started from the local decoder (function-preserving), local decoder frozen;
           the encoder context (zero-init output) starts training; ckpt_step{S_A}.pt holds the phase-A model.
  phase B  L1 of the context decoder on the scored points + 0.1 aux on the scored leaves' own tokens.
  Losses are window means; a micro-batch's loss is the SUM of its window losses divided by a per-type constant, the
  running mean of the number of windows per micro-batch of that type over the previous micro-batches (checkpointed):
  unbiased per window by Wald's identity, so each dataset / 3D crop placement gets the loss weight of its sampling
  probability (a batch-local window mean would not: small windows get paired, 1/2 each). The mixture is applied by
  sampling only.
  lr: tokenizer 1e-3 (1k warm-up, cosine to 1e-4 at S_A, then cosine to 0 at --steps); context decoder 5e-4 and encoder
  context 1e-4 (1k warm-up from S_A, cosine to 0). --stop-at truncates the run at that step on the SAME schedule.

Precision: bf16 autocast; fp32 islands (encoder head + FSQs, the whole encoder-context layer, stat heads, PoU blend,
index_add_ reductions); TF32 OFF so the islands are true fp32.

Logs (stdout + <out>/metrics.jsonl): every --log-every steps per type loss / aux / points / windows / n_max / gradient
share / codebook entropy / decoder-s clamp share / peak memory, per dataset EMA + max window loss, totals (steps/s, data
wait per stream, lr per group); every --collapse-every steps the encoder-context spread/offset per type; validation every
--val-every steps (per dataset MAE in y, local-decoder MAE, rel-L1 in physical units per field; per type codebook usage
and spread/offset); every --msg-every steps the messages-removed test. Checkpoints: ckpt_last.pt every --ckpt-every,
ckpt_step{N}.pt every --keep-every and at S_A, ckpt_final.pt at the end; --resume auto continues from ckpt_last.pt.

Opt-in geometry stream (22 Oct 2026; --geo-datasets): the level-set geometry route of train_levelset_ft.py as one more
type per step (one window per micro-batch from levelset_ft_data.AsStream; loss / (n_types + 1) like a type, x
--geo-loss-weight). Field = the signed distance coded per leaf on the k^3 lattice: the distance to the source mesh for
--geo-mesh-datasets (shape corpus; leaves from vertices + fill with --geo-dense), to the grid's own quads for
--geo-grid-datasets (SuperWing), else the field built from the points (normals cache --geo-normals). Phase A: the local
decoder's L1 on the carriers, as the field types; phase B: train_levelset_ft.mb_loss (context-decoder L1 + aux + VQ
commitment + --geo-zero-weight x the zero-level term + --geo-grad x the gradient term). Validation (phase B): the
signed decode of --geo-val-items at n_max 32 (train_levelset_ft.validate).

Opt-in ablations of the public-data ablation study (26 Oct 2026; defaults unchanged): --no-quant trains without
quantization (continuous latents, joint/continuous.py; a fresh model only); --enc-ctx-no-edges / --dec-no-edges remove the
messages between leaves from the encoder context / the decoder's token mixer (same parameters; set on the built model and
recorded in its config, so they also apply to a run branched from another run's phase-A checkpoint with --resume);
--phase-a-only never switches to phase B (the patch-local tokenizer trains to the end, the local decoder at the
tokenizer's lr).

Opt-in queryable-field arms (7 Nov 2026, renders/queryable_field; defaults unchanged): --pe-gate nyquist band-limits
every in-leaf FourierPE (encoder point / edge features, local and context decoder fields) per leaf to its point
spacing (a fresh model; the flag is recorded in tok_kw); --grid-offset P gives a training grid window a random
leaf-frame offset (U[-0.5, 0.5)^d cells, own RNG: the data order is the control's) with probability P;
--grid-superres P makes a training grid window a super-resolution window with probability P (the encoder sees the
stride-2 subsample in the training frame, the decoder is scored at the fine points, midpoints included).

Opt-in value transforms from a file (2 Nov 2026, renders/normalization_test; default unchanged): --transforms-from
<json> uses that file's per-dataset records (e.g. one (center, scale) per physical variable from
scripts/joint/global_norm_transforms.py) instead of the --transform-spec / --init-from ones; they are recorded in the
checkpoint like any other records, so resumes and eval_joint.py use them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import socket
import sys
import time
from pathlib import Path

import numpy as np
import torch

from ariadne.joint.mixture import (DEFAULT_WORKERS, POINT_TYPES, TYPES, StreamConfig, TypeLoader, TypeStream,
                                     WindowNorm, build_sources, exclude_table, mixture_table, prepare, refresh_table,
                                     registry_train_exclude, sample_weights, val_windows)
from ariadne.joint.model import DEC_KW, ENC_CTX_KW, S_CLAMP, TOK_KW, JointTokenizer, n_params
from ariadne.joint.registry import load_registry
from ariadne.joint.transforms import FieldCodec, TransformSpec, inverse_torch_vec, manifest_md5, summary_lines
from ariadne.joint.windows import collate_windows
from ariadne.model.mixed_precision import autocast as mp_autocast
from ariadne.model.mixed_precision import policy as mp_policy

LOG2 = math.log(2.0)


# ──────────────────────────────────────────────────────────────────────────────
# small helpers
# ──────────────────────────────────────────────────────────────────────────────
def load_script(name):
    """A sibling script of scripts/joint as a module (opt-in geometry stream)."""
    import importlib.util
    if name in sys.modules:
        return sys.modules[name]
    here = Path(__file__).resolve().parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    spec = importlib.util.spec_from_file_location(name, here / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def geometry_loss(model, b, phase, aux_w, zero_w, tan_w, grad_w, LSFT):
    """Opt-in geometry micro-batch (one window) -> (loss, stats). Phase A: the field types' local-decoder loss on the
    carriers; phase B: the level-set fine-tune's loss (train_levelset_ft.mb_loss)."""
    if phase == "A":
        loss, d = micro_batch_loss(model, b, "A", aux_w)
        return loss, dict(field=float(d["l_w"].mean()), aux=float(d["a_w"].mean()), geo_d2=0.0, geo_d1=0.0, grad=0.0,
                          n_q=int(b["n_q"]), n_leaves=int(b["leaf_mask"].shape[0]), morph=d["morph"], meta=b["meta"][0])
    return LSFT.mb_loss(model, b, aux_w, zero_w, tan_w, grad_w)


def scatter_sum(v, idx, n):
    return torch.zeros(n, device=v.device, dtype=v.dtype).index_add_(0, idx, v)


def scatter_mean(v, idx, n):
    s = scatter_sum(v, idx, n)
    c = scatter_sum(torch.ones_like(v), idx, n)
    return s / c.clamp_min(1.0)


def entropy_bits(idx, size):
    if idx.numel() == 0:
        return 0.0, 0
    c = torch.bincount(idx.reshape(-1).long(), minlength=size).double()
    p = c[c > 0] / c.sum()
    return float(-(p * p.log()).sum() / LOG2), int((c > 0).sum())


def parse_kv(s, cast=float):
    out = {}
    for tok in str(s).split(","):
        if tok.strip():
            k, v = tok.split("=") if "=" in tok else tok.split(":")
            out[k.strip()] = cast(v)
    return out


def scaled_model_kw(mult):
    """(tok_kw, enc_ctx_kw, dec_kw) overrides for --width-mult: the encoder-context width, the context decoder's mixer,
    point-decoder width and context vector, and the local decoder width (the phase-B warm start needs it equal to the
    context decoder's). The patch encoder and the quantizer stay at their defaults."""
    if mult == 1.0:
        return None, None, None
    w = lambda v: int(round(v * mult))       # noqa: E731
    return (dict(dec_width=w(TOK_KW["dec_width"])), dict(d=w(ENC_CTX_KW["d"])),
            dict(mix_d=w(DEC_KW["mix_d"]), dec_width=w(DEC_KW["dec_width"]), ctx_dim=w(DEC_KW["ctx_dim"])))


def model_kw(args):
    """(tok_kw, enc_ctx_kw, dec_kw) for a fresh model: --width-mult plus the codebook (--fsq-levels: morph FSQ levels,
    one per latent channel, so the token width z_dim = len(levels) + 1; --amp-levels: amplitude levels)."""
    tk, ek, dk = (dict(x or {}) for x in scaled_model_kw(args.width_mult))
    if args.fsq_levels:
        lv = [int(x) for x in args.fsq_levels.split(",")]
        if len(lv) < 1 or min(lv) < 2:
            raise SystemExit(f"--fsq-levels {args.fsq_levels!r}: need at least one level count >= 2")
        tk["fsq_L"] = lv
        dk["z_dim"] = len(lv) + 1
    if args.amp_levels:
        tk["amp_L"] = int(args.amp_levels)
    if args.no_patch_norm:              # ablation: no per-patch normalisation in the encoder, no m + exp(s) in the decoders
        tk["patch_norm"] = False
        dk["patch_norm"] = False
    if args.overlap is not None:        # partition-of-unity overlap of the context decoder (0 = own patch only)
        dk["overlap"] = float(args.overlap)
    if args.no_quant:                   # ablation: continuous latents (joint/continuous.py)
        tk["continuous"] = True
    if args.pe_gate:                    # opt-in band-limited in-leaf FourierPE (renders/queryable_field)
        tk["pe_gate"] = args.pe_gate
    if args.enc_width:                  # opt-in wider per-patch (intra-patch) encoder (renders/queryable_field, CRM)
        tk["d"] = int(args.enc_width)
    if args.morph_vq:
        if args.fsq_levels:
            raise SystemExit("--morph-vq and --fsq-levels are mutually exclusive")
        tk["vq"] = dict(num_codes=int(args.morph_vq), dim=int(args.morph_vq_dim), decay=float(args.vq_decay),
                        beta=float(args.vq_beta), dead=float(args.vq_dead))
        dk["z_dim"] = int(args.morph_vq_dim) + 1
    if args.morph_ibq:
        if args.fsq_levels or args.morph_vq:
            raise SystemExit("--morph-ibq excludes --fsq-levels and --morph-vq")
        tk["ibq"] = dict(num_codes=int(args.morph_ibq), dim=int(args.morph_ibq_dim), beta=float(args.ibq_beta),
                         entropy_weight=float(args.ibq_entropy_weight),
                         entropy_temperature=float(args.ibq_entropy_temperature), cosine=bool(args.ibq_cosine))
        dk["z_dim"] = int(args.morph_ibq_dim) + 1
    return tk or None, ek or None, dk or None


def apply_ablation(model, args):
    """Opt-in ablations that keep the parameters, set on the BUILT model (fresh, resumed, or branched from another run's
    checkpoint) and recorded in its config (model.config()), so resumes and evaluations rebuild them. Checks that a
    --no-quant run resumes a continuous checkpoint and that --phase-a-only does not resume a phase-B one."""
    if args.no_quant and not model.tok_kw.get("continuous"):
        raise SystemExit("--no-quant: the model was built with quantization (resume / --init-from a quantized run?)")
    if args.phase_a_only and model.phase == "B":
        raise SystemExit("--phase-a-only: the checkpoint is already in phase B")
    if (args.pe_gate or None) != (model.tok_kw.get("pe_gate") or None):
        raise SystemExit(f"--pe-gate {args.pe_gate!r} but the model was built with pe_gate "
                         f"{model.tok_kw.get('pe_gate')!r} (a fresh model only; resumes must repeat the flag)")
    if args.enc_ctx_no_edges:           # the inter-patch encoder without messages: tokens see their own patch only
        model.enc_ctx.no_edges = True
        model.enc_ctx_kw["no_edges"] = True
    if args.dec_no_edges:               # the decoder's token mixer without messages (PoU blend kept)
        model.dec.no_edges = True
        model.dec_kw["no_edges"] = True


def lr_factors(step, a):
    """(tokenizer lr, context-decoder lr, encoder-context lr) at optimizer step `step` (0-based)."""
    W, SA, H = a.warmup, a.phase_a_steps, a.steps
    if step < W:
        tok = a.lr_tok * (step + 1) / W
    elif step < SA:
        t = (step - W) / max(1, SA - W)
        tok = a.lr_tok_min + 0.5 * (a.lr_tok - a.lr_tok_min) * (1 + math.cos(math.pi * t))
    else:
        t = (step - SA) / max(1, H - SA)
        tok = 0.5 * a.lr_tok_min * (1 + math.cos(math.pi * min(t, 1.0)))
    if step < SA:
        return tok, 0.0, 0.0
    t = step - SA
    if t < W:
        f = (t + 1) / W
    else:
        f = 0.5 * (1 + math.cos(math.pi * min(1.0, (t - W) / max(1, H - SA - W))))
    return tok, a.lr_dec * f, a.lr_ctx * f


def spread_offset(delta):
    """Encoder-context collapse metric (scripts/diag_encctx_window_gap.py): spread = mean over dims of the std over
    leaves of delta = f' - f, offset = mean over dims of |mean over leaves|."""
    d = delta.double()
    if d.shape[0] < 2:
        return 0.0, 0.0
    return float(d.std(0).mean()), float(d.mean(0).abs().mean())


class JsonLog:
    def __init__(self, path):
        self.path = Path(path)

    def write(self, rec):
        with open(self.path, "a") as f:
            f.write(json.dumps(rec, default=float) + "\n")


def save_atomic(obj, path):
    path = Path(path)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    torch.save(obj, tmp)
    os.replace(tmp, path)


# ──────────────────────────────────────────────────────────────────────────────
# forward of one micro-batch
# ──────────────────────────────────────────────────────────────────────────────
def micro_batch_loss(model, b, phase, aux_w, denom=None):
    """-> (loss, dict of detached pieces). Phase A: local decoder over every valid point of every window leaf; phase B:
    context decoder on the scored points. Window means (l_w + aux_w a_w), summed over the micro-batch's windows and
    divided by `denom` (the trainer passes the type's running mean windows per micro-batch); denom=None -> the
    micro-batch's own window mean (probes / tests)."""
    nw = int(b["n_win"])
    lw = b["leaf_win"]
    tk = model.tokens(b, use_ctx=(phase == "B"), grad=True)
    if phase == "A":
        rec, m0, s0 = model.decode_local(tk["z"], b["leaf_pos"], gate=model.leaf_gate(b))
        mk = b["leaf_mask"].float()
        err_leaf = ((rec - b["leaf_val"]).abs() * mk).sum(1)
        l_w = scatter_sum(err_leaf, lw, nw) / scatter_sum(mk.sum(1), lw, nw).clamp_min(1.0)
        aux_leaf = (m0 - tk["mean"]).abs() + (s0 - tk["logstd"]).abs()
        a_w = scatter_mean(aux_leaf, lw, nw)
        s_raw, sel = None, torch.ones_like(b["leaf_scored"])
    else:
        m0, s0 = model.stat_heads(tk["z"])
        out, s_raw = model.decode_ctx(tk["z"], b, m0, s0)
        l_w = scatter_mean((out - b["q_val"]).abs(), b["q_win"], nw)
        sel = b["leaf_scored"]
        aux_leaf = (m0 - tk["mean"]).abs() + (s0 - tk["logstd"]).abs()
        a_w = scatter_mean(aux_leaf[sel], lw[sel], nw)
    per_win = l_w + aux_w * a_w
    loss = per_win.mean() if denom is None else per_win.sum() / float(denom)
    pop = getattr(model.tok.morph_q, "pop_commit", None)      # learned codebook: its commitment loss (beta included)
    commit = pop() if pop is not None else None
    if commit is not None:
        loss = loss + commit
    return loss, dict(l_w=l_w.detach(), a_w=a_w.detach(), commit=None if commit is None else float(commit.detach()),
                      morph=tk["morph_idx"][sel].detach(),
                      amp=tk["amp_idx"][sel].detach(), s_raw=None if s_raw is None else s_raw[sel].detach(),
                      delta=(tk["fc"] - tk["f"]).detach() if phase == "B" else None)


# ──────────────────────────────────────────────────────────────────────────────
# validation
# ──────────────────────────────────────────────────────────────────────────────
def point_params(b, codecs, dev):
    """Per scored point (kind code, c, center, scale, z0) tensors from the windows' (dataset, field), or from the
    window's own constants (meta["norm"]: opt-in per-item value transforms, joint/item_norm.py)."""
    rows = [m["norm"] if "norm" in m else codecs[m["ds"]].params(m["field"]) for m in b["meta"]]
    P = torch.tensor(rows, dtype=torch.float64, device=dev)          # (n_win, 5)
    pp = P[b["q_win"]]
    return pp[:, 0], pp[:, 1], pp[:, 2], pp[:, 3], pp[:, 4]


@torch.no_grad()
def validate(model, val_sets, types_of, codecs, dev, precision, msg_test=False):
    """val_sets {dataset: [CPU batches]} -> dict(per_dataset, per_type)."""
    was = model.training
    model.eval()
    phase = model.phase
    per_ds, per_type = {}, {}
    for name, batches in val_sets.items():
        typ = types_of[name]
        acc = dict(e_ctx=0.0, e_loc=0.0, n=0, e_nomsg=0.0, changed=0, n_leaves=0, fields={})
        T = per_type.setdefault(typ, dict(morph=[], amp=[], spread=[], offset=[]))
        for bc in batches:
            b = prepare(bc, dev)
            with mp_autocast(precision, dev):
                tk = model.tokens(b, use_ctx=(phase == "B"))
                rec, _, _ = model.decode_local(tk["z"], b["leaf_pos"], gate=model.leaf_gate(b))
                loc = rec[b["q_leaf"], b["q_slot"]]
                ctx = model.decode_ctx(tk["z"], b)[0] if phase == "B" else loc
                if msg_test and phase == "B":
                    tk0 = model.tokens(b, use_ctx=True, no_messages=True)
                    ctx0 = model.decode_ctx(tk0["z"], b)[0]
            q = b["q_val"]
            acc["e_ctx"] += float((ctx - q).abs().sum())
            acc["e_loc"] += float((loc - q).abs().sum())
            acc["n"] += int(q.numel())
            sel = b["leaf_scored"]
            T["morph"].append(tk["morph_idx"][sel].cpu()); T["amp"].append(tk["amp_idx"][sel].cpu())
            if phase == "B":
                for w in range(int(b["n_win"])):
                    lm = b["leaf_win"] == w
                    sp, of = spread_offset((tk["fc"] - tk["f"])[lm])
                    T["spread"].append(sp); T["offset"].append(of)
                if msg_test:
                    acc["e_nomsg"] += float((ctx0 - q).abs().sum())
                    ch = (tk0["morph_idx"][sel] != tk["morph_idx"][sel]) | (tk0["amp_idx"][sel] != tk["amp_idx"][sel])
                    acc["changed"] += int(ch.sum()); acc["n_leaves"] += int(sel.sum())
            ia, c, ce, sc, z0 = point_params(b, codecs, dev)
            xp = inverse_torch_vec(ctx, ia, c, ce, sc, z0)
            xt = inverse_torch_vec(q, ia, c, ce, sc, z0)
            for w, m in enumerate(b["meta"]):
                pm = b["q_win"] == w
                fa = acc["fields"].setdefault(m["field"], [0.0, 0.0])
                fa[0] += float((xp[pm] - xt[pm]).abs().sum()); fa[1] += float(xt[pm].abs().sum())
        rel = {f: 100.0 * e / max(t, 1e-300) for f, (e, t) in acc["fields"].items()}
        pooled = 100.0 * sum(e for e, _ in acc["fields"].values()) / max(sum(t for _, t in acc["fields"].values()), 1e-300)
        rec_ = dict(type=typ, mae_ctx=acc["e_ctx"] / max(acc["n"], 1), mae_local=acc["e_loc"] / max(acc["n"], 1),
                    relL1_phys=rel, relL1_mean=float(np.mean(list(rel.values()))) if rel else None,
                    relL1_pooled=pooled, n_points=acc["n"])
        if msg_test and phase == "B":
            rec_["mae_nomsg"] = acc["e_nomsg"] / max(acc["n"], 1)
            rec_["nomsg_rise_pct"] = 100.0 * (rec_["mae_nomsg"] / max(rec_["mae_ctx"], 1e-30) - 1.0)
            rec_["codes_changed_pct"] = 100.0 * acc["changed"] / max(acc["n_leaves"], 1)
        per_ds[name] = rec_
    for typ, T in per_type.items():
        mo, am = torch.cat(T["morph"]), torch.cat(T["amp"])
        mb, mu = entropy_bits(mo, int(model.tok.morph_q.codebook_size))
        ab, au = entropy_bits(am, int(model.tok.amp_L))
        T.update(morph_bits=mb, amp_bits=ab, morph_codes_used=mu, amp_codes_used=au)
        if T["spread"]:
            sp, of = float(np.mean(T["spread"])), float(np.mean(T["offset"]))
            T.update(spread=sp, offset=of, spread_over_offset=sp / max(of, 1e-30))
        else:
            T.update(spread=None, offset=None, spread_over_offset=None)
        del T["morph"], T["amp"]
    model.train(was)
    return dict(per_dataset=per_ds, per_type=per_type)


def type_mean(per_ds, types_of, key):
    out = {}
    for n, r in per_ds.items():
        if r.get(key) is not None:
            out.setdefault(types_of[n], []).append(r[key])
    return {t: float(np.mean(v)) for t, v in out.items()}


# ──────────────────────────────────────────────────────────────────────────────
# main
# ──────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", default="role:train", help="registry selector (role:train = the 19-dataset full run)")
    ap.add_argument("--joint-root", default=os.environ.get("JOINT_LOCAL"), help="staged root (default $JOINT_LOCAL)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=200000, help="schedule horizon")
    ap.add_argument("--stop-at", type=int, default=None, help="truncate the run at this step (same schedule)")
    ap.add_argument("--phase-a-steps", type=int, default=10000)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--lr-tok", type=float, default=1e-3)
    ap.add_argument("--lr-tok-min", type=float, default=1e-4)
    ap.add_argument("--lr-dec", type=float, default=5e-4)
    ap.add_argument("--lr-ctx", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--aux-weight", type=float, default=0.1)
    ap.add_argument("--min-scored", type=int, default=24000)
    ap.add_argument("--max-encoded", type=int, default=160000)
    ap.add_argument("--win-points", type=int, default=48000)
    ap.add_argument("--win-points-volume", type=int, default=64000)
    ap.add_argument("--nmax-probs", default="16:0.25,32:0.5,64:0.25")
    ap.add_argument("--pool-items", type=int, default=3)
    ap.add_argument("--refresh-every", type=int, default=256, help="max windows per loaded point item")
    ap.add_argument("--refresh-min", type=int, default=8, help="min windows per loaded point item")
    ap.add_argument("--refresh-k", type=float, default=4.0,
                    help="windows per loaded point item per window-sized share of the item (per-dataset constant)")
    ap.add_argument("--workers", default=",".join(f"{k}={v}" for k, v in DEFAULT_WORKERS.items()))
    ap.add_argument("--val-windows", type=int, default=8)
    ap.add_argument("--val-batch", type=int, default=2, help="validation windows per forward")
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--msg-every", type=int, default=10000)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--collapse-every", type=int, default=500)
    ap.add_argument("--ckpt-every", type=int, default=2000)
    ap.add_argument("--keep-every", type=int, default=10000)
    ap.add_argument("--resume", default="auto", help="auto (ckpt_last.pt if present) | none | <path>")
    ap.add_argument("--max-wall-hours", type=float, default=None, help="save and exit cleanly after this wall time")
    ap.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--transform-spec", default=None,
                    help="per-field value transforms (ariadne/joint/transforms.py), e.g. 'rule=asinh:32' or "
                         "'rule=asinh:32,shift_crash/effective_plastic_strain=log1p:1'; default: the legacy rule "
                         "(asinh c=8 on fields with stats-split |z|max > 100). Ignored on resume (checkpoint records).")
    ap.add_argument("--transforms-from", default=None,
                    help="opt-in: a JSON {'transforms': {dataset: record}} (e.g. scripts/joint/global_norm_transforms.py, "
                         "the normalization test) whose per-dataset records replace the --transform-spec / --init-from "
                         "ones; it must cover every trained dataset. Ignored on resume (checkpoint records)")
    ap.add_argument("--train-exclude", choices=["registry", "none"], default="registry",
                    help="registry: never draw the registry's train_exclude members (train split only; e.g. the 19 "
                         "SEQ stress outliers); none: draw every train item. On resume the checkpoint's setting wins "
                         "(checkpoints without a record: none)")
    ap.add_argument("--width-mult", type=float, default=1.0,
                    help="capacity: scale the encoder-context width, the context decoder (mixer, point decoder, context "
                         "vector) and the local decoder width (the phase-B warm start copies it) by this factor; the patch "
                         "encoder and the quantizer are unchanged. Ignored on resume and with --init-from (their config)")
    ap.add_argument("--fsq-levels", default=None,
                    help="morph codebook: comma-separated FSQ levels, e.g. 8,8,8,4,4 (8,192 codes, 13 bits); default "
                         "5,4,4,3,3,3,2,2 (8,640). Ignored on resume and with --init-from")
    ap.add_argument("--no-patch-norm", action="store_true",
                    help="ablation: the encoder sees the raw (per-field normalised) values without patch statistics, and "
                         "the decoders output the shape network directly (combine with --aux-weight 0). Ignored on resume "
                         "and with --init-from")
    ap.add_argument("--overlap", type=float, default=None,
                    help="partition-of-unity overlap of the context decoder (default 0.5; 0 = each point decoded by its "
                         "own patch only). Ignored on resume and with --init-from")
    ap.add_argument("--amp-levels", type=int, default=None,
                    help="amplitude codebook size (default 1024). Ignored on resume and with --init-from")
    ap.add_argument("--morph-vq", type=int, default=None,
                    help="learned morph codebook with this many codes (ariadne/joint/vq.py: cosine VQ, EMA updates, "
                         "dead-code restarts) instead of the morph FSQ. Ignored on resume and with --init-from")
    ap.add_argument("--morph-vq-dim", type=int, default=8, help="code dimension of --morph-vq (token width = dim + 1)")
    ap.add_argument("--morph-ibq", type=int, default=None,
                    help="IBQ morphology codebook with this many codes (ariadne/joint/ibq.py) instead of the morph FSQ")
    ap.add_argument("--morph-ibq-dim", type=int, default=8, help="code dimension of --morph-ibq (token width = dim + 1)")
    ap.add_argument("--ibq-beta", type=float, default=0.25, help="--morph-ibq commitment weight (paper Eq. 12)")
    ap.add_argument("--ibq-entropy-weight", type=float, default=0.05, help="--morph-ibq entropy-loss weight")
    ap.add_argument("--ibq-entropy-temperature", type=float, default=0.01, help="--morph-ibq entropy-loss temperature")
    ap.add_argument("--ibq-cosine", action="store_true", help="--morph-ibq: cosine logits on l2-normalised codes")
    ap.add_argument("--vq-beta", type=float, default=0.25, help="--morph-vq commitment-loss weight")
    ap.add_argument("--vq-decay", type=float, default=0.99, help="--morph-vq EMA decay (per micro-batch)")
    ap.add_argument("--vq-dead", type=float, default=0.01,
                    help="--morph-vq: restart codes whose EMA assignment count per micro-batch falls below this")
    ap.add_argument("--compose", choices=["kink", "gate"], default=None,
                    help="opt-in with --init-from: composed context-decoder output (ContextDecoder.enable_compose, "
                         "warm-started so the model is unchanged at step 0); kink = A + max(0, P) + min(0, Q), gate = "
                         "A + [Q > 0] P (smoothed by --compose-tau)")
    ap.add_argument("--compose-tau", type=float, default=0.01, help="--compose smoothing scale (z-scored units)")
    ap.add_argument("--compose-tau-end", type=float, default=None,
                    help="--compose: anneal tau geometrically from --compose-tau to this over --steps (the saved "
                         "config records this end value for evaluation); default: constant tau")
    ap.add_argument("--init-from", default=None,
                    help="start from a trained checkpoint's weights (architecture, phase and transform records from it) "
                         "with a fresh optimizer and schedule, e.g. a single-dataset fine-tune with --phase-a-steps 0. "
                         "Ignored when resuming")
    ap.add_argument("--no-quant", action="store_true",
                    help="ablation: train WITHOUT quantization (continuous latents: the l2-normalised morphology and the "
                         "unrounded amplitude, the latent eval_joint --bypass-quant decodes; ariadne/joint/continuous.py). "
                         "A fresh model only")
    ap.add_argument("--enc-ctx-no-edges", action="store_true",
                    help="ablation: the inter-patch encoder (encoder context) without messages between leaves: same "
                         "parameters, each token sees its own patch only")
    ap.add_argument("--dec-no-edges", action="store_true",
                    help="ablation: the decoder's token mixer without messages between leaves: same parameters, the "
                         "context vector depends on the leaf's own token only (the PoU blend is kept)")
    ap.add_argument("--pe-gate", choices=["nyquist"], default=None,
                    help="opt-in (renders/queryable_field): band-limit every in-leaf FourierPE (encoder points + edges, "
                         "both decoders' fields) per leaf to its point spacing (patch_gnn_ae.nyquist_gate); fresh model")
    ap.add_argument("--grid-offset", type=float, default=0.0,
                    help="opt-in (renders/queryable_field): probability that a training grid window gets a random "
                         "leaf-frame offset U[-0.5, 0.5)^d cells (windows.shift_geometry); 0 = aligned (Ariadne)")
    ap.add_argument("--grid-superres", type=float, default=0.0,
                    help="opt-in (renders/queryable_field): probability that a training grid window is a "
                         "super-resolution window (encode the stride-2 subsample in the training frame, score the fine "
                         "points incl. the midpoints; windows.superres_window); 0 = off (Ariadne)")
    ap.add_argument("--enc-width", type=int, default=None,
                    help="opt-in (renders/queryable_field): width d of the per-patch encoder (default 64, TOK_KW; "
                         "--width-mult never scales it); a fresh model")
    ap.add_argument("--grad-pair-budget", type=int, default=None,
                    help="opt-in: encoder chunk budget in point pairs with gradients (default ENC_GRAD_PAIR_BUDGET = "
                         "2^20; lower it for a wide --enc-width); recorded in the model config")
    ap.add_argument("--pair-budget", type=int, default=None,
                    help="opt-in: encoder chunk budget in point pairs without gradients (default ENC_PAIR_BUDGET = "
                         "2^22; validation and evaluation); recorded in the model config")
    ap.add_argument("--phase-a-only", action="store_true",
                    help="ablation: never switch to phase B; the patch-local tokenizer (encoder + local decoder, no encoder "
                         "context, no context decoder) trains to --stop-at, the local decoder at the tokenizer's lr")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--geo-datasets", default="",
                    help="opt-in level-set geometry stream: name:weight list (e.g. abc:1.5,thingi10k:1,gso:0.5,"
                         "superwing:1,drivaernet:1); the datasets must be in the registry and staged under --joint-root")
    ap.add_argument("--geo-normals", default=os.environ.get("GEO_NORMALS_LOCAL"),
                    help="geometry: source-normal cache root (heightfield_normals_cache.py; $GEO_NORMALS_LOCAL)")
    ap.add_argument("--geo-mesh-root", default=os.environ.get("GEO_MESH_LOCAL"),
                    help="geometry: <root>/<dataset>/<member>.npz source meshes ($GEO_MESH_LOCAL)")
    ap.add_argument("--geo-mesh-datasets", default="abc,thingi10k,gso", help="geometry: datasets with the mesh target")
    ap.add_argument("--geo-grid-datasets", default="superwing",
                    help="geometry: structured-grid datasets whose target is the distance to the grid's quads")
    ap.add_argument("--geo-dense", default="vfill:128:0.75",
                    help="geometry, mesh datasets: leaves from a point set of the mesh, mode:level[+level]:p ('' = off)")
    ap.add_argument("--geo-grad", type=float, default=0.3, help="geometry: gradient-loss weight (0 = off)")
    ap.add_argument("--geo-grad-sites", type=int, default=2000)
    ap.add_argument("--geo-grad-step", type=float, default=0.1, help="geometry: gradient stencil step (spacings)")
    ap.add_argument("--geo-zero-weight", type=float, default=1.0, help="geometry: zero-level (Newton step) term weight")
    ap.add_argument("--geo-tan-weight", type=float, default=0.25)
    ap.add_argument("--geo-pair", default="1000,0.3", help="geometry: two-surface weight alpha,sigma (mesh targets)")
    ap.add_argument("--geo-thin-p", type=float, default=0.5, help="geometry: density-thinning probability")
    ap.add_argument("--geo-sym-p", type=float, default=0.5, help="geometry: cube-symmetry probability (not rotated)")
    ap.add_argument("--geo-rot-datasets", default="abc,thingi10k,gso", help="geometry: datasets randomly rotated")
    ap.add_argument("--geo-carriers", default=None, choices=["surf80", "surf36", "latsurf"],
                    help="geometry: surface-following encoder carriers (default: the 3x3x3 lattice)")
    ap.add_argument("--geo-nmax", default="16,32,64")
    ap.add_argument("--geo-max-leaves", type=int, default=3000)
    ap.add_argument("--geo-per-visit", type=int, default=12)
    ap.add_argument("--geo-workers", type=int, default=10)
    ap.add_argument("--geo-loss-weight", type=float, default=1.0, help="geometry: weight of its type loss")
    ap.add_argument("--geo-val-items", default="abc:0,thingi10k:0,gso:0,superwing:0,drivaernet:0")
    ap.add_argument("--geo-val-every", type=int, default=10000, help="geometry validation interval (and at the end)")
    ap.add_argument("--probe-worst", action="store_true",
                    help="smoke: before training (phase A) and after the switch (phase B), one forced worst-case "
                         "micro-batch per type (n64, packed to --max-encoded; 3D grids at a domain corner) -> peak memory")
    args = ap.parse_args()

    if not args.joint_root:
        raise SystemExit("--joint-root (or $JOINT_LOCAL) is required: stage the data first (stage_to_local.sh)")
    stop = min(args.stop_at or args.steps, args.steps)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device if (torch.cuda.is_available() or args.device == "cpu") else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False           # fp32 islands must be true fp32
    torch.backends.cudnn.allow_tf32 = False
    workers = {t: int(v) for t, v in parse_kv(args.workers, int).items()}
    nmax_probs = {int(k): float(v) for k, v in parse_kv(args.nmax_probs).items()}
    say = lambda *a: print(*a, flush=True)                  # noqa: E731

    # ── resume? ──────────────────────────────────────────────────────────────
    ck = None
    if args.resume not in ("none", "", None):
        p = out / "ckpt_last.pt" if args.resume == "auto" else Path(args.resume)
        if p.exists():
            ck = torch.load(p, map_location="cpu", weights_only=False)
            say(f"[joint] resuming from {p} (step {ck['step']}, phase {ck['phase']}, resume #{ck.get('resume_count', 0) + 1})")
        elif args.resume != "auto":
            raise SystemExit(f"--resume {p}: not found")
    ck0 = None
    if ck is None and args.init_from:
        ck0 = torch.load(args.init_from, map_location="cpu", weights_only=False)
        say(f"[joint] initialising from {args.init_from} (step {ck0['step']}, phase {ck0['phase']}); fresh optimizer "
            f"and schedule")
    resume_count = (ck.get("resume_count", 0) + 1) if ck else 0
    seed = args.seed
    torch.manual_seed(seed + 1000 * resume_count); np.random.seed(seed + 1000 * resume_count)
    random.seed(seed + 1000 * resume_count)

    reg = load_registry()
    names = reg.names(args.datasets)
    bad = [n for n in names if reg[n]["role"] != "train"]
    if bad:
        raise SystemExit(f"held-out datasets can never be trained on: {bad}")
    types_of = {n: reg[n]["type"] for n in names}
    cfg_s = StreamConfig(min_scored=args.min_scored, max_encoded=args.max_encoded, win_points=args.win_points,
                         win_points_volume=args.win_points_volume, nmax_probs=nmax_probs, pool_items=args.pool_items,
                         refresh_every=args.refresh_every, refresh_min=args.refresh_min, refresh_k=args.refresh_k,
                         grid_offset=args.grid_offset, grid_superres=args.grid_superres)
    codecs = None
    spec = TransformSpec.parse(args.transform_spec)
    if ck is not None:
        codecs = {n: FieldCodec.from_record(r) for n, r in ck["config"]["transforms"].items()}
        ts = ck["config"].get("transform_spec")
        spec = TransformSpec.parse(ts.get("text") if ts else None)
        if args.transform_spec is not None and TransformSpec.parse(args.transform_spec).canonical() != spec.canonical():
            say(f"[joint] WARNING: --transform-spec {args.transform_spec!r} ignored on resume; the checkpoint's "
                f"records are used ({spec.canonical() if not spec.is_legacy else 'legacy rule'})")
        excl = {n: list(v) for n, v in (ck["config"].get("train_exclude_members") or {}).items()}
        if ck["config"].get("train_exclude_members") is None and args.train_exclude == "registry":
            say("[joint] NOTE: checkpoint has no train_exclude record (older run): resuming WITHOUT exclusions")
    else:
        excl = registry_train_exclude(reg, names) if args.train_exclude == "registry" else {}
        if ck0 is not None:      # keep the initial model's value transforms for the datasets it was trained on
            codecs = {n: FieldCodec.from_record(r) for n, r in ck0["config"]["transforms"].items() if n in names}
            ts = ck0["config"].get("transform_spec")
            spec = TransformSpec.parse(ts.get("text") if ts else None)
            missing = [n for n in names if n not in codecs]
            if missing:
                raise SystemExit(f"--init-from: the checkpoint has no transform records for {missing}")
        if args.transforms_from:  # opt-in: these records replace the default / --init-from ones
            tsrc = json.loads(Path(args.transforms_from).read_text())
            missing = [n for n in names if n not in tsrc["transforms"]]
            if missing:
                raise SystemExit(f"--transforms-from {args.transforms_from}: no transform records for {missing}")
            codecs = {n: FieldCodec.from_record(tsrc["transforms"][n]) for n in names}
            ts = tsrc.get("transform_spec")
            spec = TransformSpec.parse(ts.get("text") if ts else None)
            say(f"[joint] value transforms from {args.transforms_from} ({tsrc.get('kind', '?')}, md5 "
                f"{hashlib.md5(Path(args.transforms_from).read_bytes()).hexdigest()[:16]})")
    if ck is not None and args.transforms_from:
        say(f"[joint] WARNING: --transforms-from {args.transforms_from} ignored on resume; the checkpoint's records are used")
    t0 = time.time()
    train_src = build_sources(names, reg, args.joint_root, "train", cfg_s, codecs=codecs, strict=True, log=say,
                              exclude=excl, spec=spec)
    codecs = {s.name: s.codec for srcs in train_src.values() for s in srcs}
    say(f"[joint] transform spec: {'legacy rule (asinh c=8, |z|max > 100)' if spec.is_legacy else spec.canonical()}")
    for line in summary_lines(codecs):
        say(f"[joint] transform: {line}")
    for n, v in exclude_table(train_src).items():
        say(f"[joint] train_exclude {n}: {len(v['items_removed'])} train items removed (members {v['members_removed']}; "
            f"{v['components_removed']} components; listed {len(v['members'])} members)")
    val_src = build_sources(names, reg, args.joint_root, "val", cfg_s, codecs=codecs, strict=True, log=None)
    for srcs in train_src.values():
        for s in srcs:
            if s.kind == "grid" and s.dim == 3 and s.builder.check_info:
                ci = s.builder.check_info
                say(f"[joint] {s.name}: crop {ci['crop']}^3 rim {ci['rim']} exact for {ci['enc_hops']} encoder hops: "
                    f"scored {ci['scored_leaves_per_window_mean']:.0f} leaves/window (min {ci['scored_leaves_per_window_min']}, "
                    f"max {ci['scored_leaves_per_window_max']}), dropped {100 * ci['dropped_frac']:.3f}% of the rim set, "
                    f"inexact after the filter {ci['bad_after_filter']}")
                break
    say(f"[joint] sources built in {time.time() - t0:.0f} s")

    # fixed validation windows
    t0 = time.time()
    val_sets = {}
    for srcs in val_src.values():
        for s in srcs:
            ws = val_windows(s, args.val_windows, seed=12345, n_max=32)
            val_sets[s.name] = [collate_windows(ws[i:i + args.val_batch]) for i in range(0, len(ws), args.val_batch)]
    say(f"[joint] validation: {args.val_windows} windows x {len(val_sets)} datasets "
        f"({sum(int(b['n_q']) for v in val_sets.values() for b in v):,} scored points, {time.time() - t0:.0f} s)")

    # ── model / optimizer ───────────────────────────────────────────────────
    if ck is not None:           # resume: exactly the checkpoint's architecture
        model = JointTokenizer.from_config(ck["config"]["model"]).to(dev)
    elif ck0 is not None:
        model = JointTokenizer.from_config(ck0["config"]["model"]).to(dev)
        model.load_state_dict(ck0["model"])
        model.phase = ck0["phase"]
        if model.phase == "B":
            model.freeze_local_decoder()
        if args.compose:                 # opt-in; the saved config (dec_kw) rebuilds it on resume / evaluation
            if model.dec_kw.get("compose"):
                raise SystemExit("--init-from already has a composed decoder")
            model.dec.enable_compose(args.compose, args.compose_tau)
            model.dec_kw.update(compose=args.compose, compose_tau=args.compose_tau_end or args.compose_tau)
            say(f"[joint] composed decoder output: {args.compose} (tau {args.compose_tau:g}), warm-started")
    elif args.compose and ck is None:
        raise SystemExit("--compose needs --init-from (it warm-starts a trained decoder)")
    else:
        bk = {k: int(v) for k, v in (("grad_pair_budget", args.grad_pair_budget), ("pair_budget", args.pair_budget)) if v}
        model = JointTokenizer(*model_kw(args), **bk).to(dev)
    groups = model.param_groups()
    gnames = ["tok", "tok_dec", "dec", "enc_ctx"]
    opt = torch.optim.AdamW([{"params": groups[g], "lr": 0.0, "name": g} for g in gnames],
                            weight_decay=args.weight_decay, betas=(0.9, 0.999))
    start = 0
    ema, emax = {}, {}
    wnorm = WindowNorm()     # per type: loss denominator = running mean windows per micro-batch (previous batches)
    exposure = {}            # dataset -> [windows, scored points] trained on (cumulative; per-dataset exposure)
    if ck is not None:
        model.load_state_dict(ck["model"])
        model.phase = ck["phase"]
        if model.phase == "B":
            model.freeze_local_decoder()
        opt.load_state_dict(ck["opt"])
        start = int(ck["step"])
        ema = dict(ck.get("ema", {}))
        wnorm = WindowNorm(ck.get("win_stat", {}))
        exposure = {n: list(v) for n, v in ck.get("exposure", {}).items()}
    apply_ablation(model, args)
    abl = [k for k, on in (("continuous latents (no quantization)", model.tok_kw.get("continuous")),
                           ("band-limited in-leaf FourierPE (pe_gate nyquist)", model.tok_kw.get("pe_gate")),
                           (f"grid leaf-frame offsets (p {args.grid_offset:g})", args.grid_offset > 0),
                           (f"grid super-resolution windows (p {args.grid_superres:g})", args.grid_superres > 0),
                           (f"per-patch encoder width {model.tok_kw.get('d')}", model.tok_kw.get("d") != TOK_KW["d"]),
                           ("encoder context without messages", model.enc_ctx_kw.get("no_edges")),
                           ("decoder mixer without messages", model.dec_kw.get("no_edges")),
                           ("phase A only", args.phase_a_only)) if on]
    if abl:
        say(f"[joint] ABLATION: {', '.join(abl)}")
    cfg = dict(args=vars(args), model=model.config(), n_params=dict(total=n_params(model), tokenizer=n_params(model.tok),
               encoder=n_params(model.tok.enc), local_decoder=n_params(model.tok.dec), enc_ctx=n_params(model.enc_ctx),
               dec=n_params(model.dec)),
               datasets=names, types=types_of, mixture=mixture_table(train_src, reg), pool_refresh=refresh_table(train_src),
               loss_norm="sum of window losses / running mean windows per micro-batch (per type; Wald-unbiased)",
               transforms={n: cd.record() for n, cd in codecs.items()},
               transform_spec=spec.to_dict(),
               train_exclude_members=excl, train_exclude=exclude_table(train_src),
               manifests={s.name: dict(md5=manifest_md5(s.ds), norm=s.ds.manifest["norm"], root=str(s.ds.dir))
                          for srcs in train_src.values() for s in srcs},
               leaves=dict(grid_block={"2": 4, "3": 2}, crop3d=cfg_s.crop3d, rim3d=cfg_s.rim3d, enc_hops=cfg_s.enc_hops,
                           nmax_probs=nmax_probs, overlap=cfg_s.overlap, knn=cfg_s.knn, win_points=cfg_s.win_points,
                           win_points_volume=cfg_s.win_points_volume, eval_leaf="n32 (points), block (grids)",
                           log_h="relative to the item extent (grid domain = 1)"),
               precision=dict(mp_policy(args.precision), enc_ctx="fp32 (autocast off, whole layer)", tf32=False,
                              label="bf16-autocast, FSQ + enc-ctx fp32" if args.precision == "bf16" else "fp32"),
               code_snapshot=os.environ.get("JOINT_CODE_SNAPSHOT", str(Path(__file__).resolve().parents[2])),
               job_id=os.environ.get("SLURM_JOB_ID"), host=socket.gethostname(), joint_root=str(args.joint_root))
    (out / "config.json").write_text(json.dumps(cfg, indent=1, default=str))
    say(f"[joint] model {n_params(model):,} params (encoder {n_params(model.tok.enc):,}, local decoder "
        f"{n_params(model.tok.dec):,}, enc-ctx {n_params(model.enc_ctx):,}, context decoder {n_params(model.dec):,}); "
        f"{cfg['model']['bits_per_token']:.4f} bits/token; device {dev}; precision {cfg['precision']['label']}; TF32 off")
    say(f"[joint] schedule: horizon {args.steps}, phase A {args.phase_a_steps} steps, stop at {stop}; start {start}")

    # ── streams ─────────────────────────────────────────────────────────────
    active = [t for t in TYPES if train_src[t]]
    streams = {t: TypeStream(t, train_src[t], cfg_s, seed=seed, resume_count=resume_count,
                            weights=sample_weights(train_src[t], reg)) for t in active}
    loaders = {t: TypeLoader(streams[t], workers.get(t, 2), dev) for t in active}
    say(f"[joint] streams: " + ", ".join(f"{t} ({len(train_src[t])} datasets, {workers.get(t, 2)} workers)" for t in active))
    geo = None
    if args.geo_datasets:                # opt-in level-set geometry stream (one more type per step)
        LSFT = load_script("train_levelset_ft")
        SDm, GDm = LSFT.SD, LSFT.GD
        gds = [(t.split(":")[0], float(t.split(":")[1]) if ":" in t else 1.0) for t in args.geo_datasets.split(",") if t]
        bad = [n for n, _ in gds if n not in reg.datasets]
        if bad:
            raise SystemExit(f"--geo-datasets not in the registry: {bad}")
        if not args.geo_normals:
            raise SystemExit("--geo-datasets needs --geo-normals ($GEO_NORMALS_LOCAL)")
        lst = lambda x: [v for v in x.split(",") if v]              # noqa: E731
        mesh_ds = [n for n in lst(args.geo_mesh_datasets) if n in dict(gds)]
        if mesh_ds and not args.geo_mesh_root:
            raise SystemExit(f"--geo-mesh-datasets {mesh_ds} need --geo-mesh-root ($GEO_MESH_LOCAL)")
        dense = None
        if args.geo_dense:
            dm, dl, dp = args.geo_dense.split(":")
            dense = (dm, [int(v) for v in dl.split("+")], float(dp))
        kwg = dict(max_leaves=args.geo_max_leaves, logh_aug=1.0)
        if args.geo_pair:
            kwg["pair"] = tuple(float(v) for v in args.geo_pair.split(","))
        if args.geo_grad:
            kwg["grad"] = (args.geo_grad_sites, args.geo_grad_step)
        gstream = SDm.AsStream(gds, args.joint_root, args.geo_normals, "train", seed=seed + 7919 * (resume_count + 1),
                               nmax=[int(v) for v in args.geo_nmax.split(",")], k=3, per_visit=args.geo_per_visit,
                               kw=kwg, kind="signed", nearest_side=True, field_k=2,
                               thin=dict(p=args.geo_thin_p, max_log2=9.0) if args.geo_thin_p else None,
                               sym_p=args.geo_sym_p, rot_p=1.0, rot_datasets=lst(args.geo_rot_datasets),
                               mesh_root=args.geo_mesh_root if mesh_ds else None, mesh_signed=True,
                               carriers=args.geo_carriers, dense=dense, mesh_datasets=mesh_ds,
                               grid_mesh_datasets=[n for n in lst(args.geo_grid_datasets) if n in dict(gds)])
        normals = SDm.LC.NormalsCache(args.geo_normals)
        gval = []
        for t in lst(args.geo_val_items):
            n, i = t.split(":")
            gval.append(LSFT.ValItem(args.joint_root, normals, n, int(i), GDm.base_div_of(n, reg), nearest_side=True,
                                     field_k=2))
        geo = dict(LSFT=LSFT, loader=GDm.GeoLoader(gstream, args.geo_workers, dev), val=gval, coder=None,
                   acc=dict(field=[], aux=[], geo_d2=[], geo_d1=[], grad=[]), wait0=0.0, peak=0.0)
        cfg["geometry"] = dict(datasets=gds, mesh_datasets=mesh_ds, dense=dense, kw={k: list(v) if isinstance(v, tuple)
                               else v for k, v in kwg.items()}, val_items=lst(args.geo_val_items))
        (out / "config.json").write_text(json.dumps(cfg, indent=1, default=str))
        say(f"[joint] geometry stream: {gds}; mesh target {mesh_ds} (dense {dense}); grid target "
            f"{[n for n in lst(args.geo_grid_datasets) if n in dict(gds)]}; others: the field built from the points; "
            f"grad x{args.geo_grad:g}, zero-level x{args.geo_zero_weight:g}, carriers {args.geo_carriers or 'lattice'}, "
            f"{args.geo_workers} workers, type-loss weight {args.geo_loss_weight:g}")
    n_terms = len(active) + (1 if geo is not None else 0)
    jl = JsonLog(out / "metrics.jsonl")

    def set_lr(step):
        if args.compose and args.compose_tau_end:            # opt-in tau annealing of the composed decoder output
            model.dec.compose_tau = args.compose_tau * (args.compose_tau_end / args.compose_tau) ** min(1.0, step / args.steps)
        lt, ld, lc = lr_factors(step, args)
        if args.phase_a_only:               # ablation: the local decoder keeps the tokenizer's lr; no phase-B modules
            ld = lc = 0.0
        for g in opt.param_groups:
            g["lr"] = {"tok": lt, "tok_dec": lt if (step < args.phase_a_steps or args.phase_a_only) else 0.0, "dec": ld,
                       "enc_ctx": lc}[g["name"]]
        return lt, ld, lc

    trainable = lambda: [p for p in model.parameters() if p.requires_grad]   # noqa: E731

    def save(tag, step):
        ckd = dict(model=model.state_dict(), opt=opt.state_dict(), step=step, phase=model.phase, config=cfg,
                   resume_count=resume_count, ema=ema, win_stat=wnorm.state(), exposure=exposure,
                   saved=time.strftime("%Y-%m-%dT%H:%M:%S"),
                   rng=dict(torch=torch.get_rng_state(), numpy=np.random.get_state(), python=random.getstate(),
                            cuda=torch.cuda.get_rng_state_all() if dev.type == "cuda" else None))
        save_atomic(ckd, out / tag)

    def run_val(step, msg=False):
        tv = time.time()
        r = validate(model, val_sets, types_of, codecs, dev, args.precision, msg_test=msg)
        for n, v in r["per_dataset"].items():
            fl = " ".join(f"{f} {x:.3f}" for f, x in v["relL1_phys"].items())
            say(f"[val {step:6d}] {v['type']:9s} {n:18s} MAE_y ctx {v['mae_ctx']:.5f} local {v['mae_local']:.5f} | "
                f"relL1% mean {v['relL1_mean']:.3f} pooled {v['relL1_pooled']:.3f} | {fl}"
                + (f" | no-msg MAE {v['mae_nomsg']:.5f} (+{v['nomsg_rise_pct']:.1f}%), codes changed "
                   f"{v['codes_changed_pct']:.1f}%" if "mae_nomsg" in v else ""))
        for t, v in r["per_type"].items():
            so = v["spread_over_offset"]
            say(f"[val {step:6d}] {t:9s} codebook morph {v['morph_bits']:.2f} bits ({v['morph_codes_used']} codes) amp "
                f"{v['amp_bits']:.2f} bits ({v['amp_codes_used']}) | enc-ctx spread/offset "
                + ("n/a" if so is None else f"{so:.3g} (spread {v['spread']:.2e}, offset {v['offset']:.2e})"))
        jl.write(dict(kind="val", step=step, phase=model.phase, time=time.time(), val_s=time.time() - tv, **r))
        if (geo is not None and geo["val"] and model.phase == "B"                # opt-in geometry: signed decode, n32
                and (step % args.geo_val_every == 0 or step == stop)):
            tg = time.time()
            if geo["coder"] is None:
                geo["coder"] = geo["LSFT"].TG.MemCoder(model, dev, chunk_q=4_000_000)
            rg = geo["LSFT"].validate(model, geo["coder"], geo["val"], 3, "signed", carriers=args.geo_carriers)
            for k, v in rg.items():
                say(f"[val {step:6d}] geometry  {k:18s} As32 acc {v['acc']:.3f} p99 {v['acc_p99']:.2f} comp "
                    f"{v['comp']:.3f} missed {100 * v['missed']:.2f}% spur {100 * v['spur']:.2f}% relL1 {v['relL1']:.1f}%")
            gm = float(np.exp(np.mean([np.log(max(v["acc"], 1e-9)) for v in rg.values()])))
            say(f"[val {step:6d}] geometry  geo-mean accuracy As32 {gm:.3f} ({time.time() - tg:.0f} s)")
            jl.write(dict(kind="val_geometry", step=step, items=rg, geo_mean=gm, val_s=time.time() - tg))
        return r

    # ── worst-case probe (smoke) ────────────────────────────────────────────
    probe_peaks = {}

    def probe(phase):
        if dev.type != "cuda":
            return
        rngp = np.random.default_rng([seed, 99])
        for t in active:
            st = TypeStream(t, train_src[t], cfg_s, seed=seed + 7)
            st._pools = {}
            if t in POINT_TYPES:
                bc = st.micro_batch(rngp, n_max=64, min_scored=10 ** 12)
            elif t == "grid3d" and any(s.dim == 3 and not s.builder.whole for s in train_src[t]):
                s = next(s for s in train_src[t] if not s.builder.whole)
                ws, enc = [], 0
                while True:
                    w = s.grid_window(rngp, origin=(0, 0, 0))
                    if ws and enc + w["_meta"]["n_enc_points"] > args.max_encoded:
                        break
                    w["_meta"]["dsi"] = 0
                    ws.append(w); enc += w["_meta"]["n_enc_points"]
                bc = collate_windows(ws)
            else:
                bc = st.micro_batch(rngp, min_scored=10 ** 12)
            b = prepare(bc, dev)
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            with mp_autocast(args.precision, dev):
                loss, _ = micro_batch_loss(model, b, phase, args.aux_weight)
            loss.backward()
            torch.cuda.synchronize()
            pk = torch.cuda.max_memory_allocated() / 2 ** 30
            opt.zero_grad(set_to_none=True)
            probe_peaks[f"{t}_{phase}"] = pk
            say(f"[probe {phase}] {t:9s} worst-case micro-batch: {int(b['n_win'])} windows, "
                f"{int(b['leaf_mask'].sum()):,} encoded points ({b['leaf_mask'].shape[0]:,} leaves x {b['leaf_mask'].shape[1]} "
                f"slots), {int(b['n_q']):,} scored, n_max {bc.get('n_max')}: peak {pk:.2f} GB")
            del b, bc, loss
        jl.write(dict(kind="probe", phase=phase, peaks_gb=dict(probe_peaks)))

    if args.probe_worst and model.phase == "A" and start < args.phase_a_steps:
        probe("A")

    # ── training loop ───────────────────────────────────────────────────────
    model.train()
    if start == 0:
        run_val(0)
    t_start = time.time()
    t_log, s_log = time.time(), start
    wait0 = {t: 0.0 for t in active}
    peak_type = {t: 0.0 for t in active}
    peak_run = {t: 0.0 for t in active}
    col_flags = {t: 0 for t in active}
    stats_acc = {t: dict(loss=[], aux=[], capped=[], nwin=[]) for t in active}
    step = start
    while step < stop:
        if step >= args.phase_a_steps and model.phase == "A" and not args.phase_a_only:
            model.switch_to_phase_b()
            say(f"[joint] step {step}: PHASE B -- context decoder warm-started from the local decoder (mixer columns 0), "
                f"local decoder frozen, encoder context (zero-init output) training at lr {args.lr_ctx:g}")
            if args.probe_worst:
                probe("B")
            run_val(step)
        phase = model.phase
        lt, ld, lc = set_lr(step)
        log_now = (step + 1) % args.log_every == 0 or step == start
        col_now = phase == "B" and (step + 1) % args.collapse_every == 0
        info = {}
        gprev = None
        gnorm_t = {}
        for t in active:
            b = loaders[t].sample()
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            if log_now:
                gprev = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1)
                                   for p in trainable()]).clone()
            nwin = int(b["n_win"])
            denom = wnorm.denom(t, nwin)                 # previous micro-batches only (the first: its own N)
            with mp_autocast(args.precision, dev):
                loss, d = micro_batch_loss(model, b, phase, args.aux_weight, denom=denom)
            wnorm.update(t, nwin)
            (loss / n_terms).backward()
            if log_now:
                gnow = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in trainable()])
                gnorm_t[t] = float((gnow - gprev).norm())
            if dev.type == "cuda":
                pk = torch.cuda.max_memory_allocated() / 2 ** 30
                peak_type[t] = max(peak_type[t], pk); peak_run[t] = max(peak_run[t], pk)
            lwl = d["l_w"].tolist()
            for m, lv in zip(b["meta"], lwl):
                ema[m["ds"]] = lv if m["ds"] not in ema else 0.98 * ema[m["ds"]] + 0.02 * lv
                emax[m["ds"]] = max(emax.get(m["ds"], 0.0), lv)
                ex = exposure.setdefault(m["ds"], [0, 0])
                ex[0] += 1; ex[1] += int(m["n_scored"])
            lval = float(loss.detach())
            if not math.isfinite(lval):
                raise SystemExit(f"[joint] non-finite loss at step {step} type {t}: {lval}")
            wmean = float((d["l_w"] + args.aux_weight * d["a_w"]).mean())   # logged: window mean (comparable)
            stats_acc[t]["loss"].append(wmean); stats_acc[t]["aux"].append(float(d["a_w"].mean()))
            stats_acc[t]["capped"].append(bool(b.get("capped", False))); stats_acc[t]["nwin"].append(nwin)
            if log_now:
                mb, mu = entropy_bits(d["morph"], int(model.tok.morph_q.codebook_size))
                ab, au = entropy_bits(d["amp"], int(model.tok.amp_L))
                ms = [m for m in b["meta"]]
                info[t] = dict(loss=wmean, loss_weighted=lval, loss_denom=denom, aux=float(d["a_w"].mean()),
                               windows=int(b["n_win"]),
                               n_max=b.get("n_max"), scored=int(b["n_q"]), enc_points=int(b["leaf_mask"].sum()),
                               enc_leaves=int(b["leaf_mask"].shape[0]),
                               scored_leaf_frac=sum(m["n_scored_leaves"] for m in ms) / max(1, sum(m["n_enc_leaves"] for m in ms)),
                               morph_bits=mb, morph_codes=mu, amp_bits=ab, amp_codes=au, vq_commit=d.get("commit"),
                               s_clamp_frac=(None if d["s_raw"] is None else
                                             float(((d["s_raw"] >= S_CLAMP[1]) | (d["s_raw"] <= S_CLAMP[0])).float().mean())),
                               datasets=sorted({m["ds"] for m in ms}))
            if col_now and d["delta"] is not None:
                sp, of = spread_offset(d["delta"])
                ratio = sp / max(of, 1e-30)
                big = float(d["delta"].abs().max()) > 1e-6
                col_flags[t] = col_flags[t] + 1 if (big and ratio < 0.01) else 0
                jl.write(dict(kind="collapse", step=step + 1, type=t, spread=sp, offset=of, ratio=ratio))
                say(f"[collapse {step + 1:6d}] {t:9s} enc-ctx spread {sp:.3e} offset {of:.3e} spread/offset {ratio:.3g}"
                    + ("  ENCCTX_COLLAPSE?" if col_flags[t] >= 3 else ""))
            del b, loss, d
        if geo is not None:                  # opt-in geometry: one level-set window per step
            b = geo["loader"].sample()
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            if log_now:
                gprev = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1)
                                   for p in trainable()]).clone()
            with mp_autocast(args.precision, dev):
                loss, d = geometry_loss(model, b, phase, args.aux_weight, args.geo_zero_weight, args.geo_tan_weight,
                                        args.geo_grad, geo["LSFT"])
            lval = float(loss.detach())
            if not math.isfinite(lval):
                raise SystemExit(f"[joint] non-finite geometry loss at step {step}: {lval} ({d.get('meta')})")
            (loss * args.geo_loss_weight / n_terms).backward()
            if log_now:
                gnow = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in trainable()])
                gnorm_t["geometry"] = float((gnow - gprev).norm())
            if dev.type == "cuda":
                geo["peak"] = max(geo["peak"], torch.cuda.max_memory_allocated() / 2 ** 30)
            for k in geo["acc"]:
                geo["acc"][k].append(float(d.get(k, 0.0)))
            mds = d["meta"]["ds"] if isinstance(d.get("meta"), dict) else None
            if mds:
                ema["geo:" + mds] = d["field"] if "geo:" + mds not in ema else 0.98 * ema["geo:" + mds] + 0.02 * d["field"]
            del b, loss, d
        gn = torch.nn.utils.clip_grad_norm_(trainable(), args.clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if log_now:
            el = time.time() - t_log
            sps = (step - s_log) / max(el, 1e-9)
            waits = {t: loaders[t].wait - wait0[t] for t in active}
            tot = sum(gnorm_t.values()) or 1.0
            for t in active:
                i = info[t]
                i["grad_share"] = gnorm_t.get(t, 0.0) / tot
                i["peak_gb"] = peak_type[t]
                i["capped_frac"] = float(np.mean(stats_acc[t]["capped"])) if stats_acc[t]["capped"] else 0.0
                i["windows_mean"] = float(np.mean(stats_acc[t]["nwin"])) if stats_acc[t]["nwin"] else None
                say(f"[step {step:6d} {phase}] {t:9s} loss {i['loss']:.5f} aux {i['aux']:.4f} | {i['windows']} win "
                    f"n_max {i['n_max']} | scored {i['scored']:,} enc {i['enc_points']:,} pts / {i['enc_leaves']:,} leaves "
                    f"(scored {100 * i['scored_leaf_frac']:.0f}%) | grad share {100 * i['grad_share']:.0f}% | codes morph "
                    f"{i['morph_bits']:.2f} b ({i['morph_codes']}) amp {i['amp_bits']:.2f} b ({i['amp_codes']})"
                    + ("" if i["s_clamp_frac"] is None else f" | s@clamp {100 * i['s_clamp_frac']:.3f}%")
                    + f" | peak {i['peak_gb']:.2f} GB | wait {100 * waits[t] / max(el, 1e-9):.1f}%"
                    + f" | loss denom {i['loss_denom']:.3f} (win/mb {i['windows_mean']:.2f}"
                    + (f", capped {100 * i['capped_frac']:.1f}%)" if i["capped_frac"] else ")"))
            if geo is not None:
                ga = {k: float(np.mean(v)) if v else 0.0 for k, v in geo["acc"].items()}
                gw = geo["loader"].wait - geo["wait0"]
                ga.update(grad_share=gnorm_t.get("geometry", 0.0) / tot, peak_gb=geo["peak"], wait=gw / max(el, 1e-9))
                say(f"[step {step:6d} {phase}] geometry  field {ga['field']:.5f} aux {ga['aux']:.4f} zero-level "
                    f"{ga['geo_d2']:.4f}/{ga['geo_d1']:.4f} grad {ga['grad']:.4f} | grad share {100 * ga['grad_share']:.0f}% "
                    f"| peak {ga['peak_gb']:.2f} GB | wait {100 * ga['wait']:.1f}%")
                jl.write(dict(kind="train_geometry", step=step, phase=phase, **ga))
                geo["acc"] = {k: [] for k in geo["acc"]}
                geo["wait0"], geo["peak"] = geo["loader"].wait, 0.0
            if hasattr(model.tok.morph_q, "active_codes"):
                say(f"[vq   {step:6d}] active codes {model.tok.morph_q.active_codes():,} of "
                    f"{model.tok.morph_q.num_codes:,} | restarts so far {int(model.tok.morph_q.n_restarts):,} | commit "
                    + " ".join(f"{t} {info[t]['vq_commit']:.4f}" for t in active if info[t].get("vq_commit") is not None))
            say(f"[step {step:6d} {phase}] total loss {sum(np.mean(stats_acc[t]['loss']) for t in active) / len(active):.5f} "
                f"| gn {float(gn):.3f} | lr tok {lt:.2e} dec {ld:.2e} ctx {lc:.2e} | {sps:.2f} it/s | data wait "
                f"{100 * sum(waits.values()) / max(el, 1e-9):.1f}% | peak {max(peak_type.values()):.2f} GB | ema "
                + " ".join(f"{n} {ema[n]:.4f}/max {emax.get(n, 0):.3f}" for n in sorted(ema)))
            jl.write(dict(kind="train", step=step, phase=phase, time=time.time(), it_s=sps, grad_norm=float(gn),
                          lr=dict(tok=lt, dec=ld, ctx=lc), data_wait={t: waits[t] / max(el, 1e-9) for t in active},
                          data_wait_total=sum(waits.values()) / max(el, 1e-9),
                          loss_mean={t: float(np.mean(stats_acc[t]["loss"])) for t in active},
                          aux_mean={t: float(np.mean(stats_acc[t]["aux"])) for t in active},
                          types=info, ema=dict(ema), window_loss_max=dict(emax),
                          loss_denom={t: wnorm.mean(t) for t in active},
                          exposure={n: dict(windows=v[0], scored_points=v[1]) for n, v in exposure.items()},
                          peak_gb=dict(peak_type), peak_gb_run=dict(peak_run)))
            t_log, s_log = time.time(), step
            wait0 = {t: loaders[t].wait for t in active}
            peak_type = {t: 0.0 for t in active}
            stats_acc = {t: dict(loss=[], aux=[], capped=[], nwin=[]) for t in active}
            emax = {}
        if step % args.val_every == 0 or step == stop:
            run_val(step, msg=(model.phase == "B" and (step % args.msg_every == 0 or step == stop)))
        if step == args.phase_a_steps:
            save(f"ckpt_step{step}.pt", step)
            say(f"[joint] saved ckpt_step{step}.pt (the phase-A tokenizer)")
        if step % args.ckpt_every == 0 or step == stop:
            save("ckpt_last.pt", step)
            say(f"[joint] saved ckpt_last.pt at step {step}")
        if step % args.keep_every == 0 and step != args.phase_a_steps:
            save(f"ckpt_step{step}.pt", step)
        if args.max_wall_hours and (time.time() - t_start) / 3600 > args.max_wall_hours and step < stop:
            save("ckpt_last.pt", step)
            say(f"[joint] wall-time limit: saved ckpt_last.pt at step {step}; resubmit with --resume auto")
            break
    if step >= stop:
        save("ckpt_final.pt", step)
        say(f"[joint] done: step {step} -> {out / 'ckpt_final.pt'}")
    summ = dict(kind="summary", step=step, peak_gb_run=peak_run, probe_peaks_gb=probe_peaks,
                data_wait_total_s={t: loaders[t].wait for t in active}, wall_s=time.time() - t_start,
                loss_denom={t: wnorm.mean(t) for t in active},
                exposure={n: dict(windows=v[0], scored_points=v[1]) for n, v in exposure.items()})
    jl.write(summ)
    say("[joint] SUMMARY " + json.dumps(summ, default=float))
    sys.stdout.flush()
    # persistent DataLoader workers: skip the slow interpreter shutdown. Exit 3 if stopped before --stop-at (wall-time
    # limit) so that an afterok-chained eval does not start on a missing final checkpoint.
    os._exit(0 if step >= stop else 3)


if __name__ == "__main__":
    main()
