#!/usr/bin/env python
"""Whole-volume / whole-item evaluation of CONTEXT decoders trained on 3D data (train_context_decoder.py --source
shear | tg | nasa_crm), on exactly the reference sets of the tokenizer evaluations:

  shear     IEU_3D_CylindricalShearFlowLowRes 64^3, 2^3 leaves -> 32^3 = 32,768 tokens/field x 23.08 bits; the 8
            first test members of data_3d_ieu_shear.yaml's split ([3577, 8925, 1634, 485, 4753, 726, 9505, 3650]) x
            t {0, 2, 4} x {u, v, w}. References (tok_eval_15275562.out, scripts/eval_patch_gnn_ae.py): patch-local
            PatchTok_shear_p2_learned 6.56 %, conv 2x (quant) 3.84 %.
  tg        IEU_3D_TaylorGreenN32T50 32^3, 2^3 leaves -> 16^3 = 4,096 tokens/field x 17.61 bits; members 9820-9827 x
            t {0, 20, 30, 40, 50} x {u, v, w}. References: PatchTok_tg_p2_learned 16.88 %, conv tg16 (quant) 10.85 %.
  nasa_crm  NASA-CRM surface clouds, octree leaves n_max 24 / base_div 32 (~49k tokens/item), the 8 test items of
            scripts/eval_tok_pointclouds.py (linspace(0, 43, 8)). Reference: PatchTok_nasa_crm 4.617 % (Cp).

Rows (relative L1 in physical units, sum|err| / sum|truth|, per field and POOLED over the fields, as
eval_patch_gnn_ae.py's "all" row for the grids; for the single-field CRM the two coincide):
  patch-local tokenizer   the ORIGINAL tokenizer (the context checkpoints' --init-tok), computed exactly as the
                          reference evals do (grids: eval_patch_gnn_ae carve + one tok() call per <= 48,828 leaves;
                          CRM: reconstruct_item's padded 8192-leaf chunks), so it must reproduce the references.
  context <label>         each --ckpt: tokens from its own encoder with the same chunking (a frozen-encoder model's
                          tokens are therefore bit-identical to the reference tokens; checked and printed), mixer on
                          the WHOLE leaf graph, PoU decode of every point.
                          ENCODER-SIDE CONTEXT checkpoints (config enc_ctx_kw, patch_encoder_context.EncCtxTokenizer):
                          WHOLE-VOLUME encoding -- per-patch encoder features in the same tok() chunks as the reference
                          (so at zero init the tokens are the init model's bit for bit), K hops of kNN message passing
                          on the whole-volume leaf graph, then the head and the two FSQs row by row (quantization per
                          patch; checked: shuffled / single-row quantization gives the same codes). One token per leaf
                          and the tokenizer's FSQ levels, so tokens/field and bits are unchanged (checked and printed);
                          the training path (EncCtxTokenizer.tokens, 16384-leaf chunks) is compared on the first volume.
                          enc_ctx_kw.no_edges (the capacity control, --enc-ctx-no-edges): the same path, messages off.
  conv (quant)            grids: the conv Phaedra tokenizer through eval_patch_gnn_ae.load_conv / conv_recon (computed
                          here, not quoted), same members / times / normalisation.
Seam metrics (grids, physical units, per axis a, field mean): with 2^3 leaves EVERY voxel is a corner voxel of its
leaf, so there is no edge-vs-interior split of voxels; the analogue is on adjacent-voxel differences, which either
cross a leaf face (i odd -> i + 1) or stay inside a leaf:
  J_a    mean|d_rec - d_true| across faces / the same inside leaves       (~1 = no seam)
  S_a    mean|d_rec| / mean|d_true| across faces                          (step across faces / true step; 1 = ideal)
  Si_a   the same inside leaves
  G_a    mean|d_rec - d_true| / mean|d_true| over all differences          (gradient error)
The conv tokenizer (2x down/upsampling) is scored on the same 2^3 block grid.
CRM seam metrics as eval_context_decoder.py's Cone: error on points within one nearest-neighbour spacing of their
leaf's box face / elsewhere (seam ratio), and the nearest-neighbour difference error across / inside leaves (jump
ratio), plus |d_rec| / |d_true| across leaves.
Also: PoU candidate statistics at the evaluated points (overlap 1.0 with 2^3 leaves: blend active, 8 candidates per
interior voxel; 0.5: 1), a continuity check (decode along lines in x, y, z through leaf faces; CRM: across random
leaf faces), and renders (CRM: surface truth | local | context | |err|; grids: see --quadlook in the sbatch, which
uses render_quadlook_gnn.py with the column kind below).

  python scripts/eval_context_decoder_3d.py --source shear --ckpt frozen=$AE/CtxDec_shear_p2_ov10/ckpt.pt \
      ft=$AE/CtxDec_shear_p2_ov10_ftenc/ckpt.pt --out renders/context_decoder/CtxDec_shear_p2
Column kind for scripts/render_quadlook_gnn.py:  LABEL::ctxdec3d::CKPT

Precision (ariadne/model/mixed_precision.py; recorded in the JSON / txt as "precision"):
  --precision bf16 (default)  GNN rows under autocast bfloat16 with the fp32 quantizer (encoder head + FSQs, stat heads,
                              PoU blend in fp32). The conv row (conv_recon: always bf16 autocast) then gets ITS
                              quantization (quant_conv + both FSQs) in fp32 too (runtime wrapper conv_fp32_quantizer), so
                              the comparison is like for like; --conv-both adds the conv row with the plain-bf16 quantizer
                              (= the historical reference conv numbers).
  --precision fp32            the original setting: GNN rows fp32 (TF32 off); conv row plain bf16 as in the references.
                              Reproduces the references above.
  --quant-bf16                ABLATION: bf16 with the fp32 islands OFF (plain autocast, the speed benchmark's bf16).
  --token-agreement           also tokenize every field at fp32, bf16 (fp32 quantizer) and plain bf16 per context model
                              and report the share of tokens identical to fp32 (whatever the run's own precision).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ariadne.dataloader.pointcloud_patches import build_cells, canonical, field_stats, make_source   # noqa: E402
from ariadne.dataloader.region_patches import collate, leaves_geometry, pou_pairs, to_device, with_values  # noqa: E402
from ariadne.dataloader.region_patches_3d import volume_geometry                                      # noqa: E402
from ariadne.dataloader.region_streams_3d import GRID3D_CONFIGS, Grid3DData                          # noqa: E402
from ariadne.model.patch_context_decoder import load_context_model, load_tokenizer                  # noqa: E402
from ariadne.model.mixed_precision import (PRECISIONS, TokenAgreement, add_agreement,                 # noqa: E402
                                             conv_fp32_quantizer, policy as mp_policy, precision_mode, run_fp32,
                                             run_mode, token_modes)

AE = "/path/to/home/ariadne/AE"
_C = _ROOT / "ariadne" / "configs"
CONV = {"shear": (str(_C / "model_ae_phaedra_3d_2x_ieushear.yaml"), f"{AE}/Phaedra_IEUShear_2x/checkpoints/ariadne_IEUShear_2x_79750"),
        "tg": (str(_C / "model_ae_phaedra_3d_tg_16cubed.yaml"), f"{AE}/Phaedra_TG_16cubed/checkpoints/ariadne_TG_16cubed_79750")}
TIMES = {"shear": [0, 2, 4], "tg": [0, 20, 30, 40, 50]}
REF = {"shear": {"local": 6.56, "conv": 3.84, "digits": 2, "log": "tok_eval_15275562.out"},
       "tg": {"local": 16.88, "conv": 10.85, "digits": 2, "log": "tok_eval_15275562.out"},
       "nasa_crm": {"local": 4.617, "digits": 3, "log": "tok_pc_eval (eval_tok_pointclouds.py)"}}
M_LOC = "patch-local tokenizer (reference)"
M_CONV = "conv (quant)"
M_CONV_PLAIN = "conv (quant, plain bf16)"
GNN_CHUNK = max(1, int(2e8 // (2 ** 6 * 64)))          # eval_patch_gnn_ae.gnn_recon's leaf chunk at p = 2
CRM_CHUNK = 8192                                      # pointcloud_patches.reconstruct_item's default chunk


class Acc:
    def __init__(self):
        self.s = {}

    def add(self, key, num, den=1.0):
        a = self.s.setdefault(key, [0.0, 0.0])
        a[0] += float(num); a[1] += float(den)

    def get(self, key):
        a = self.s[key]
        return a[0] / max(a[1], 1e-300)

    def has(self, key):
        return key in self.s


def rel_table(acc, meths, fields):
    """{method: {field: %, 'pooled': %, 'mean': %}}: pooled = sum over fields of sum|err| / sum|truth|."""
    out = {}
    for m in meths:
        if not acc.has(("relL1", m, fields[0])):
            continue
        row = {f: 100 * acc.get(("relL1", m, f)) for f in fields}
        num = sum(acc.s[("relL1", m, f)][0] for f in fields)
        den = sum(acc.s[("relL1", m, f)][1] for f in fields)
        row["pooled"] = 100 * num / den
        row["mean"] = float(np.mean([row[f] for f in fields]))
        out[m] = row
    return out


def print_rel(title, tab, fields, digits, lines):
    w = 44
    lines.append(f"\n== {title}  (rel-L1 %, physical units; pooled = over all fields; mean = average of fields)")
    lines.append(f"{'method':{w}s}" + "".join(f"{f:>10s}" for f in fields) + f"{'pooled':>10s}{'mean':>10s}")
    for m, row in tab.items():
        lines.append(f"{m:{w}s}" + "".join(f"{row[f]:10.{digits + 1}f}" for f in fields)
                     + f"{row['pooled']:10.{digits + 1}f}{row['mean']:10.{digits + 1}f}")


# ──────────────────────────────────────────────────────────────────────────────
# models
# ──────────────────────────────────────────────────────────────────────────────
def load_ctx(spec, dev, path=None):
    """spec = 'LABEL=PATH' (or LABEL with path given)."""
    label, path = (spec, path) if path is not None else spec.split("=", 1)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = load_context_model(path, dev)
    a = ck["config"]["args"]
    info = dict(label=label, path=path, step=ck.get("step"), overlap=float(model.dec.overlap), knn=int(a["knn"]),
                finetune=bool(a.get("finetune_encoder")), init_tok=a["init_tok"], source=a["source"],
                grid3d=a.get("grid3d"), n_max=a.get("n_max"), base_div=a.get("base_div"), val=ck.get("val"),
                enc_ctx=ck["config"].get("enc_ctx_kw"), init_ctx=ck["config"].get("init_ctx"),
                window_check=ck["config"].get("window_check"))
    return label, model, info


def same_weights(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    return sa.keys() == sb.keys() and all(torch.equal(sa[k].cpu(), sb[k].cpu()) for k in sa)


def pou_stats(geo, ov):
    cnt = np.bincount(geo["p_pt"], minlength=int(geo["n_q"]))
    u = geo["p_u"].astype(np.float64)
    w = (np.clip(1.0 - (u / (1.0 + ov)) ** 2, 0.0, None) ** 2).prod(1)
    tot = np.bincount(geo["p_pt"], weights=w, minlength=int(geo["n_q"]))
    own = np.bincount(geo["p_pt"], weights=w * geo["p_own"], minlength=int(geo["n_q"]))
    share = 1.0 - own / np.maximum(tot, 1e-300)
    hist = dict(zip(*[a.tolist() for a in np.unique(cnt, return_counts=True)]))
    return dict(cand_mean=float(cnt.mean()), cand_hist={int(k): int(v) for k, v in hist.items()},
                nonown_share_mean=float(share.mean()), nonown_share_max=float(share.max()),
                frac_blended=float((share > 0).mean()))


# ──────────────────────────────────────────────────────────────────────────────
# 3D grids
# ──────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def tok_carve(tok, vn, dev, p=2):
    """eval_patch_gnn_ae.gnn_recon's exact computation, also returning the tokens:
    -> (recon z (D,H,W), latent (L,C), morph_idx, amp_idx) in carve order (= grid_leaves_3d order)."""
    from scripts.eval_patch_gnn_ae import assemble, carve
    from ariadne.dataloader.synthetic_fields import grid_cell_centers
    patches, grid = carve(vn, p)
    pos0 = grid_cell_centers(p, device=dev)
    out = np.empty_like(patches)
    lat, mi, ai = [], [], []
    for s in range(0, patches.shape[0], GNN_CHUNK):
        v = torch.from_numpy(patches[s:s + GNN_CHUNK]).to(dev)
        pos = pos0.unsqueeze(0).expand(v.shape[0], -1, -1)
        rec, enc, _ = tok(pos, v, torch.ones_like(v, dtype=torch.bool))
        out[s:s + GNN_CHUNK] = rec.float().cpu().numpy()
        lat.append(enc["latent"]); mi.append(enc["morph_idx"]); ai.append(enc["amp_idx"])
    return assemble(out, grid, p), torch.cat(lat), torch.cat(mi), torch.cat(ai)


@torch.no_grad()
def encctx_carve(model, vn, b, dev, p=2):
    """Whole-volume tokens of an ENCODER-CONTEXT model (patch_encoder_context.EncCtxTokenizer): the per-patch encoder
    features of the carve in EXACTLY tok_carve's tok() chunks (tok_features + head == tok.encode bit for bit), K hops of
    kNN message passing on the whole-volume leaf graph b (GridGeo: the graph the decoder uses), the tokenizer's head,
    then the two FSQs row by row. -> (latent (L,C), morph_idx, amp_idx, pre-quantization code (L,C)), carve order."""
    from scripts.eval_patch_gnn_ae import carve
    from ariadne.dataloader.synthetic_fields import grid_cell_centers
    from ariadne.model.patch_encoder_context import pre_quant, quantize, tok_features
    patches, _ = carve(vn, p)
    if patches.shape[0] != b["leaf_logh"].shape[0]:
        raise ValueError(f"{patches.shape[0]} patches vs {b['leaf_logh'].shape[0]} graph leaves")
    pos0 = grid_cell_centers(p, device=dev)
    fs = []
    for s in range(0, patches.shape[0], GNN_CHUNK):
        v = torch.from_numpy(patches[s:s + GNN_CHUNK]).to(dev)
        pos = pos0.unsqueeze(0).expand(v.shape[0], -1, -1)
        fs.append(tok_features(model.tok, pos, v, torch.ones_like(v, dtype=torch.bool)))
    f = model.enc_ctx(torch.cat(fs), b["leaf_logh"], b["leaf_logn"], b["e_src"], b["e_dst"], b["e_rel"], b["e_logr"])
    pre = pre_quant(model.tok, f)                  # the encoder head: fp32 under bf16 autocast (== tok.enc.head in fp32)
    lat, mi, ai = quantize(model.tok, pre)
    return lat, mi, ai, pre


def is_encctx(model):
    return getattr(model, "enc_ctx", None) is not None


@torch.no_grad()
def ctx_tokens(model, vn, dev, b):
    """-> (latent, morph_idx, amp_idx) of a context model on a whole z-scored volume: tok_carve (leaf-local tokens)
    or, with encoder-side context, encctx_carve on the whole-volume graph b."""
    if is_encctx(model):
        return encctx_carve(model, vn, b, dev)[:3]
    return tok_carve(model.tok, vn, dev)[1:]


@torch.no_grad()
def perpatch_quant_check(tok, pre, n_rows=256):
    """Quantization is per patch: the FSQ codes of a row do not depend on the other rows (same codes for the rows
    in shuffled order and for n_rows rows quantized one at a time)."""
    from ariadne.model.patch_encoder_context import quantize
    lat, mi, ai = quantize(tok, pre)
    perm = torch.randperm(pre.shape[0], generator=torch.Generator().manual_seed(0)).to(pre.device)
    l2, m2, a2 = quantize(tok, pre[perm])
    same_perm = torch.equal(m2, mi[perm]) and torch.equal(a2, ai[perm]) and torch.equal(l2, lat[perm])
    same_rows = True
    for i in perm[:n_rows].tolist():
        l1, m1, a1 = quantize(tok, pre[i:i + 1])
        same_rows &= bool(torch.equal(m1, mi[i:i + 1]) and torch.equal(a1, ai[i:i + 1]) and torch.equal(l1, lat[i:i + 1]))
    return bool(same_perm), bool(same_rows)


class GridGeo:
    """Whole-volume geometry per (overlap, knn) on the device (values are never needed by decode)."""

    def __init__(self, data, dev, workers=4):
        self.data, self.dev, self.workers, self.c = data, dev, workers, {}

    def get(self, ov, knn):
        key = (float(ov), int(knn))
        if key not in self.c:
            t0 = time.time()
            gl, geo = volume_geometry(self.data.shape, 2, self.data.dx, ov, knn, workers=self.workers)
            b = to_device(collate([with_values(geo, gl.carve, np.zeros(int(np.prod(self.data.shape)), np.float32))]),
                          self.dev)
            self.c[key] = (gl, geo, b, pou_stats(geo, ov))
            print(f"[geo] overlap {ov} knn {knn}: {len(gl.centers):,} leaves, {len(geo['e_src']):,} edges, "
                  f"{len(geo['p_pt']):,} PoU pairs ({time.time() - t0:.0f} s)", flush=True)
        return self.c[key]


def grid_seams(acc, meth, f, rec, truth, p=2):
    for a in range(3):
        dr, dt = np.diff(rec, axis=a), np.diff(truth, axis=a)
        e = np.abs(dr - dt)
        cross = (np.arange(rec.shape[a] - 1) % p) == p - 1
        sl = [slice(None)] * 3; sw = [slice(None)] * 3
        sl[a] = cross; sw[a] = ~cross
        sl, sw = tuple(sl), tuple(sw)
        ax = "xyz"[a]
        acc.add(("J_x", meth, f, ax), e[sl].sum(), e[sl].size)
        acc.add(("J_w", meth, f, ax), e[sw].sum(), e[sw].size)
        acc.add(("S_x", meth, f, ax), np.abs(dr[sl]).sum(), np.abs(dt[sl]).sum())
        acc.add(("S_w", meth, f, ax), np.abs(dr[sw]).sum(), np.abs(dt[sw]).sum())
        acc.add(("G", meth, f, ax), e.sum(), np.abs(dt).sum())


def seam_table(acc, meths, fields):
    out = {}
    for m in meths:
        if not acc.has(("G", m, fields[0], "x")):
            continue
        r = {}
        for ax in "xyz":
            vals = {k: [] for k in ("J", "S", "Si", "G")}
            for f in fields:
                vals["J"].append(acc.get(("J_x", m, f, ax)) / acc.get(("J_w", m, f, ax)))
                vals["S"].append(acc.get(("S_x", m, f, ax)))
                vals["Si"].append(acc.get(("S_w", m, f, ax)))
                vals["G"].append(acc.get(("G", m, f, ax)))
            r[ax] = {k: float(np.mean(v)) for k, v in vals.items()}
        out[m] = r
    return out


def print_seams(tab, lines):
    w = 44
    lines.append("\n== seam metrics per axis (field mean; J = |d err| across faces / inside leaves, ~1 = seamless; S / Si = "
                 "|d_rec| / |d_true| across faces / inside leaves; G = gradient error)")
    lines.append(f"{'method':{w}s}" + "".join(f"{k + '_' + a:>8s}" for k in ("J", "S", "Si", "G") for a in "xyz"))
    for m, r in tab.items():
        lines.append(f"{m:{w}s}" + "".join(f"{r[a][k]:8.3f}" for k in ("J", "S", "Si", "G") for a in "xyz"))


@torch.no_grad()
def grid_continuity(label, model, gg, knn, z, vn_f, raw_f, mu, sd, tok, out, member, t, f):
    """Decode along lines in x, y, z through leaf faces (voxel coords, off-grid transverse position); jump at the
    faces (+/- 1e-6 voxel) of the context decode, of its own-leaf term alone and of the local decoder."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = gg.data
    ov = model.dec.overlap
    gl, geo, b, _ = gg.get(ov, knn)
    G, p, dx = data.G, 2, data.dx
    n_l = G // p
    m0, s0 = run_fp32(model.tok.head_m, z)[:, 0], run_fp32(model.tok.head_s, z)[:, 0]     # as ContextTokenizer.decode
    c, m, s = model.dec.leaf_context(z, m0, s0, b["leaf_logh"], b["leaf_logn"], b["e_src"], b["e_dst"], b["e_rel"],
                                     b["e_logr"])
    base = np.array([G / 2 - 1.6, G / 2 - 11.7 if G > 32 else G / 2 - 4.7, G / 2 + 1.7])
    fig, axs = plt.subplots(3, 1, figsize=(11, 9))
    res = {}
    for a, name in enumerate("xyz"):
        x0 = float(np.floor(base[a])) - 7.0
        xs = np.linspace(x0, x0 + 10.0, 2001)[:-1]
        xb = np.arange(np.ceil(x0 / p) * p, x0 + 10.0, p)
        eps = 1e-6
        tq = np.concatenate([xs, xb - eps, xb + eps])
        qv = np.repeat(base[None], len(tq), 0); qv[:, a] = tq
        bidx = np.floor(qv / p).astype(np.int64)
        own = (bidx[:, 0] * n_l + bidx[:, 1]) * n_l + bidx[:, 2]
        pp, pl_, pu, po = pou_pairs(qv * dx, gl.centers, gl.halves, gl.levels, ov, own=own)
        tp = {k: torch.from_numpy(v).to(z.device) for k, v in (("p_pt", pp), ("p_leaf", pl_), ("p_u", pu), ("p_own", po))}
        v = model.dec.point_values(c, m, s, tp["p_pt"], tp["p_leaf"], tp["p_u"], tp["p_own"], len(tq)).float().cpu().numpy()
        sel = tp["p_own"]
        vo = model.dec.point_values(c, m, s, tp["p_pt"][sel], tp["p_leaf"][sel], tp["p_u"][sel], sel[sel],
                                    len(tq)).float().cpu().numpy()
        lo = tok.decode({"latent": z[tp["p_leaf"][sel]]}, tp["p_u"][sel][:, None, :])[0][:, 0].float().cpu().numpy()
        v, vo, lo = v * sd + mu, vo * sd + mu, lo * sd + mu
        n, nb = len(xs), len(xb)
        jc, jo, jl = (np.abs(x[n + nb:] - x[n:n + nb]) for x in (v, vo, lo))
        res[name] = dict(jump_context_max=float(jc.max()), jump_ownleaf_max=float(jo.max()), jump_local_max=float(jl.max()),
                         max_step_context=float(np.abs(np.diff(v[:n])).max()), cand_per_point=len(pp) / len(tq))
        ax = axs[a]
        idx = [int(np.floor(q)) for q in base]
        vox = np.arange(int(x0), int(x0) + 10)
        tv = []
        for x in vox:
            ii = list(idx); ii[a] = x
            tv.append(raw_f[tuple(ii)])
        ax.plot(vox + 0.5, tv, "ko", ms=5, label="truth at voxel centres (nearest voxel row)")
        ax.plot(xs, lo[:n], "-", color="tab:red", lw=1.1, label="local decoder (own leaf)")
        ax.plot(xs, vo[:n], "--", color="tab:orange", lw=1.0, label="context model, own-leaf term only")
        ax.plot(xs, v[:n], "-", color="tab:blue", lw=1.6, label=f"context decoder, PoU (overlap {ov})")
        for x in xb:
            ax.axvline(x, color="0.6", ls=":", lw=1)
        ax.set_ylabel(f"{f} along {name}")
        ax.set_title(f"line along {name}: jump at faces: context {jc.max():.1e}, own-leaf term {jo.max():.3f}, local "
                     f"{jl.max():.3f}", fontsize=9)
        if a == 0:
            ax.legend(fontsize=7)
    axs[-1].set_xlabel("voxel coordinate; dotted = 2^3 leaf faces")
    fig.suptitle(f"{data.source} member {member} t={t} {f}: context decoder '{label}' along lines through leaf faces", fontsize=10)
    fig.tight_layout(); fig.savefig(out / f"continuity_{label}.png", dpi=120); plt.close(fig)
    return res


@torch.no_grad()
def token_checks(lab, model, info, tok, vn, z, gl, geo, b, dev):
    """Tokens per field, bits, FSQ levels vs the reference tokenizer; for encoder-context models also the per-patch
    quantization check and the training path (EncCtxTokenizer.tokens on the same whole-volume graph with values)."""
    mt = model.tok
    ti = dict(encctx=is_encctx(model), tokens_per_field=int(z.shape[0]), ref_tokens_per_field=int(np.prod(vn.shape)) // 8,
              bits=float(mt.bits_per_site), ref_bits=float(tok.bits_per_site), fsq_L=list(mt.fsq_L), amp_L=int(mt.amp_L),
              levels_same=bool(list(mt.fsq_L) == list(tok.fsq_L) and int(mt.amp_L) == int(tok.amp_L)))
    ti["unchanged"] = bool(ti["levels_same"] and ti["tokens_per_field"] == ti["ref_tokens_per_field"]
                           and abs(ti["bits"] - ti["ref_bits"]) < 1e-9)
    if ti["encctx"]:
        _, mi, ai, pre = encctx_carve(model, vn, b, dev)
        ti["perpatch_shuffled"], ti["perpatch_rows"] = perpatch_quant_check(mt, pre)
        lv = torch.from_numpy(with_values(geo, gl.carve, np.asarray(vn, np.float32).ravel())["leaf_val"]).to(dev)
        was = model.training
        model.eval()
        zt, mt_, at_ = model.tokens(b["leaf_pos"], lv, b["leaf_mask"], graph=b)
        f = model.features(b["leaf_pos"], lv, b["leaf_mask"], False, model.pair_budget)
        from ariadne.model.patch_encoder_context import pre_quant
        pre_t = pre_quant(mt, model.enc_ctx(f, b["leaf_logh"], b["leaf_logn"], b["e_src"], b["e_dst"], b["e_rel"],
                                            b["e_logr"]))
        model.train(was)
        ti["train_path_differ"] = int(((mt_ != mi) | (at_ != ai)).sum())
        ti["train_path_dpre"] = float((pre_t - pre).abs().max())
    return ti


def eval_grid(args, ctxs, dev, out, lines):
    src = args.source
    data = Grid3DData(src)
    fields = data.fields
    for lab, _, info in ctxs:
        g = info["grid3d"] or {}
        if info["source"] != src or abs(float(g.get("dx", -1)) - data.dx) > 1e-12 or int(g.get("p", 0)) != 2:
            raise SystemExit(f"{lab}: trained on source {info['source']} frame {g.get('dx')} p {g.get('p')}, not {src} "
                             f"dx {data.dx} p 2")
        st = {f: tuple(v) for f, v in (g.get("stats") or {}).items()}
        if st and any(abs(st[f][0] - data.stats[f][0]) > 0 or abs(st[f][1] - data.stats[f][1]) > 0 for f in fields):
            raise SystemExit(f"{lab}: trained with stats {st}, eval uses {data.stats}")
    init = {info["init_tok"] for _, _, info in ctxs}
    tok_path = args.tok or (init.pop() if len(init) == 1 else None)
    if tok_path is None:
        raise SystemExit(f"context checkpoints name different tokenizers {init}; pass --tok")
    tok = load_tokenizer(tok_path, dev)
    bits = float(tok.bits_per_site)
    members = [int(m) for m in data.members["test"][:args.n_test]]
    times = args.times or TIMES[src]
    conv = None
    if not args.no_conv:
        from scripts.eval_patch_gnn_ae import conv_recon, load_conv
        cfg, ckp = args.conv.split("=", 1) if args.conv else CONV[src]
        task, cm = load_conv(cfg, ckp, dev)
        conv = (task, cm, conv_recon, cfg, ckp)
    frozen = {lab: same_weights(m.tok, tok) for lab, m, _ in ctxs}
    gg = GridGeo(data, dev, args.workers)
    mode = run_mode(args)
    conv_plain = bool(conv and args.conv_both and mode == "bf16")
    meths = ([M_LOC] + [f"context {lab}" for lab, _, _ in ctxs] + ([M_CONV] if conv else [])
             + ([M_CONV_PLAIN] if conv_plain else []))
    agree = TokenAgreement()
    lines.append(f"[{src}] {Path(data.path).name} {data.shape}, 2^3 leaves -> {(data.G // 2) ** 3:,} tokens/field x "
                 f"{bits:.2f} bits; test members {members} x t {times} x {fields}")
    lines.append(f"   tokenizer (reference row + frozen tokens): {tok_path}")
    for lab, m, info in ctxs:
        lines.append(f"   context '{lab}': {info['path']} (step {info['step']}, overlap {info['overlap']}, knn {info['knn']}, "
                     f"encoder {'FINE-TUNED' if info['finetune'] else 'frozen'}; tokenizer weights == reference: "
                     f"{frozen[lab]})")
        if info.get("init_ctx"):
            lines.append(f"      continued from {info['init_ctx']['path']} (step {info['init_ctx']['step']})")
        if info.get("enc_ctx") and info["enc_ctx"].get("no_edges"):
            wc = info.get("window_check") or {}
            lines.append(f"      CAPACITY CONTROL for encoder context: the same {info['enc_ctx']['n_layers']}-layer encoder-context "
                         f"module (d {info['enc_ctx']['d']}) with NO messages between patches (empty edge lists: a per-patch "
                         f"residual MLP before the head, tokens per patch); trained on the encctx run's windows (crop "
                         f"{wc.get('crop')} / rim {wc.get('rim')}, filter for {wc.get('enc_hops')} hops)")
        elif info.get("enc_ctx"):
            wc = info.get("window_check") or {}
            lines.append(f"      ENCODER-SIDE CONTEXT: {info['enc_ctx']['n_layers']} hops of kNN message passing before the "
                         f"per-patch FSQs (d {info['enc_ctx']['d']}); trained on crop {wc.get('crop')} / rim {wc.get('rim')} "
                         f"windows exact for {wc.get('enc_hops')} hops ({wc.get('dropped')} of {wc.get('rim_scored')} rim-set "
                         f"leaves dropped over all placements); evaluated with WHOLE-VOLUME encoding")
        elif (info.get("window_check") or {}).get("enc_hops"):
            wc = info["window_check"]
            lines.append(f"      control: no encoder context, trained on the SAME windows (crop {wc['crop']} / rim {wc['rim']}, "
                         f"filter for {wc['enc_hops']} encoder hops)")
    if conv:
        lines.append(f"   conv: {conv[3]} = {conv[4]}")
        lines.append(f"   precision {mode}: GNN rows " + {"fp32": "fp32 (no autocast)", "bf16": "bf16 autocast + fp32 quantizer",
                                                          "bf16_plain": "bf16 autocast, plain (ablation)"}[mode]
                     + "; conv row '" + M_CONV + "' " + {"fp32": "bf16 autocast, plain quantizer (as the references)",
                                                          "bf16": "bf16 autocast + fp32 quantizer (quant_conv + FSQs)",
                                                          "bf16_plain": "bf16 autocast, plain quantizer"}[mode]
                     + (f"; '{M_CONV_PLAIN}' bf16 autocast, plain quantizer" if conv_plain else ""))
    print("\n".join(lines), flush=True)
    acc, tok_same, t0 = Acc(), {lab: [0, 0] for lab, _, _ in ctxs}, time.time()
    tok_info = {}
    recon_keep, ref_check = {}, None
    import h5py
    with h5py.File(data.path, "r") as h:
        for mem in members:
            for t in times:
                for f in fields:
                    raw = h[f][mem, t].astype(np.float32)
                    vn = data.norm(f, raw)
                    mu, sd = data.stats[f]
                    rn_loc, z0, mi0, ai0 = tok_carve(tok, vn, dev)
                    if ref_check is None:                      # identical to eval_patch_gnn_ae.gnn_recon
                        from scripts.eval_patch_gnn_ae import gnn_recon
                        ref_check = float(np.abs(gnn_recon(tok, vn, 2, dev) - rn_loc).max())
                    recs = {M_LOC: rn_loc}
                    for lab, model, info in ctxs:
                        gl, geo, b, _ = gg.get(info["overlap"], info["knn"])
                        if args.token_agreement:
                            fn = ((lambda: tok_carve(tok, vn, dev)[1:]) if frozen[lab] and not is_encctx(model) else
                                  (lambda: ctx_tokens(model, vn, dev, b)))
                            add_agreement(agree, token_modes(fn, dev), prefix=f"{lab}: ")
                        if frozen[lab] and not is_encctx(model):
                            z = z0
                        else:
                            z, mi, ai = ctx_tokens(model, vn, dev, b)
                            tok_same[lab][0] += int(((mi != mi0) | (ai != ai0)).sum())
                        tok_same[lab][1] += len(z0)
                        if lab not in tok_info:
                            tok_info[lab] = token_checks(lab, model, info, tok, vn, z, gl, geo, b, dev)
                        r = model.decode(z, b, chunk=args.pair_chunk).float().cpu().numpy()
                        rz = np.empty(int(np.prod(data.shape)), np.float32); rz[geo["q_gidx"]] = r
                        recs[f"context {lab}"] = rz.reshape(data.shape)
                    if conv:
                        with (conv_fp32_quantizer(conv[1]) if mode == "bf16" else contextlib.nullcontext()):
                            recs[M_CONV] = conv[2](conv[0], conv[1], vn, dev, continuous=False)
                        if conv_plain:
                            with precision_mode("bf16_plain", dev):
                                recs[M_CONV_PLAIN] = conv[2](conv[0], conv[1], vn, dev, continuous=False)
                    for meth, rn in recs.items():
                        rec = rn * sd + mu
                        acc.add(("relL1", meth, f), np.abs(rec - raw).sum(), np.abs(raw).sum())
                        acc.add(("relL1_t", meth, t), np.abs(rec - raw).sum(), np.abs(raw).sum())
                        grid_seams(acc, meth, f, rec.astype(np.float64), raw.astype(np.float64))
                    if mem == members[0] and t == times[-1]:
                        recon_keep[f] = (raw, vn, {k: v * sd + mu for k, v in recs.items()}, z0)
            print(f"  member {mem} done ({time.time() - t0:.0f} s)", flush=True)
    tab = rel_table(acc, meths, fields)
    print_rel(f"{src}: {len(members)} test members x t {times} x {fields}", tab, fields, REF[src]["digits"], lines)
    lines.append(f"   per time (pooled over fields): " + "; ".join(
        f"{m.split(' (')[0]}: " + " ".join(f"t{t} {100 * acc.get(('relL1_t', m, t)):.2f}" for t in times) for m in meths))
    ref = REF[src]
    got_loc = round(tab[M_LOC]["pooled"], ref["digits"])
    cref = M_CONV_PLAIN if conv_plain else M_CONV
    lines.append(f"   reference ({ref['log']}): patch-local {ref['local']:.{ref['digits']}f} -> reproduced "
                 f"{got_loc:.{ref['digits']}f}: {'YES' if abs(got_loc - ref['local']) < 1e-9 else 'NO'}"
                 + (f"; conv {ref['conv']:.2f} -> {tab[cref]['pooled']:.2f}: "
                    f"{'YES' if abs(round(tab[cref]['pooled'], 2) - ref['conv']) < 1e-9 else 'NO'}" if conv and cref in tab else "")
                 + ("" if mode == "fp32" else f"   (precision {mode}: the patch-local reference was computed in fp32, so a "
                                              "mismatch is expected)"))
    lines.append(f"   reference row == eval_patch_gnn_ae.gnn_recon on the first volume: max|diff| {ref_check:.1e} (z units)")
    if agree.s:
        lines += agree.lines()
    for lab, (nd, nt) in tok_same.items():
        enc = dict((l_, i_) for l_, _, i_ in ctxs)[lab]["enc_ctx"]
        lines.append(f"   '{lab}' tokens vs the reference tokenizer's: {nd:,} of {nt:,} leaves differ"
                     + (" (encoder-context module with messages OFF: per-patch tokens)" if enc and enc.get("no_edges") else
                        f" (ENCODER CONTEXT, {enc['n_layers']} hops: whole-volume tokens)" if enc else
                        " (frozen encoder: the reference tokens themselves)" if frozen[lab] else " (fine-tuned encoder)"))
    lines.append("\n== tokens / bits per field and quantization (first volume)")
    for lab, ti in tok_info.items():
        lines.append(f"   {lab:14s} {ti['tokens_per_field']:,} tokens/field (reference {ti['ref_tokens_per_field']:,}), "
                     f"{ti['bits']:.2f} bits/token (reference {ti['ref_bits']:.2f}), FSQ levels {ti['fsq_L']} x {ti['amp_L']} "
                     f"== reference: {ti['levels_same']}; unchanged: {ti['unchanged']}"
                     + (f"; per-patch quantization (shuffled rows / single rows give the same codes): "
                        f"{ti['perpatch_shuffled']} / {ti['perpatch_rows']}; training-path tokens (EncCtxTokenizer.tokens) "
                        f"vs eval path: {ti['train_path_differ']} of {ti['tokens_per_field']:,} differ, max|d pre-quant| "
                        f"{ti['train_path_dpre']:.1e}" if ti["encctx"] else ""))
    seam = seam_table(acc, meths, fields)
    print_seams(seam, lines)
    lines.append("   (2^3 leaves: every voxel touches a leaf face, so a voxel edge-vs-interior error split does not exist; "
                 "J is its difference-based analogue)")
    # PoU statistics per overlap
    lines.append("\n== PoU at the voxel centres (the evaluated points)")
    for (ov, kn), (_, _, _, ps) in gg.c.items():
        lines.append(f"   overlap {ov}: candidates/voxel {ps['cand_mean']:.3f} {ps['cand_hist']}; non-own weight share mean "
                     f"{ps['nonown_share_mean']:.3f} (max {ps['nonown_share_max']:.3f}); voxels with an active blend "
                     f"{100 * ps['frac_blended']:.1f}%")
    # continuity
    cont = {}
    f0 = fields[0]
    raw, vn, _, z0 = recon_keep[f0]
    mu, sd = data.stats[f0]
    lines.append(f"\n== continuity ({f0}, member {members[0]} t={times[-1]}): jump at leaf faces (+/- 1e-6 voxel), physical units")
    for lab, model, info in ctxs:
        z = z0 if (frozen[lab] and not is_encctx(model)) else ctx_tokens(model, vn, dev, gg.get(info["overlap"], info["knn"])[2])[0]
        cont[lab] = grid_continuity(lab, model, gg, info["knn"], z, vn, raw, mu, sd, tok, out, members[0], times[-1], f0)
        for ax, r in cont[lab].items():
            lines.append(f"   {lab:14s} along {ax}: context {r['jump_context_max']:.2e}  own-leaf term {r['jump_ownleaf_max']:.3e}  "
                         f"local {r['jump_local_max']:.3e}  (largest context step between samples 0.005 vox apart "
                         f"{r['max_step_context']:.4f}; {r['cand_per_point']:.2f} candidates/point)")
    np.savez_compressed(out / f"recons_{src}_m{members[0]}_t{times[-1]}.npz",
                        truth=np.stack([recon_keep[f][0] for f in fields]),
                        rec=np.stack([np.stack([recon_keep[f][2][m] for f in fields]) for m in meths]),
                        labels=np.array(meths))
    return dict(table=tab, seams=seam, members=members, times=times, fields=fields, tokenizer=tok_path, bits=bits,
                per_time={m: {int(t): 100 * acc.get(("relL1_t", m, t)) for t in times} for m in meths},
                pou={f"{ov}": ps for (ov, _), (_, _, _, ps) in gg.c.items()}, continuity=cont,
                tokens_differ={lab: v for lab, v in tok_same.items()}, frozen=frozen, ref_check=ref_check,
                token_checks=tok_info, token_agreement=agree.summary() or None,
                ctx=[info for _, _, info in ctxs])


# ──────────────────────────────────────────────────────────────────────────────
# NASA-CRM
# ──────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def crm_tokens(tok, pos, mask, z, idx, dev):
    """reconstruct_item's exact chunked forward: -> (rz local (N,), latent, morph_idx, amp_idx)."""
    L = len(pos)
    rz = np.empty(len(z), np.float32)
    lat, mi, ai = [], [], []
    for s in range(0, L, CRM_CHUNK):
        P, M, I = pos[s:s + CRM_CHUNK], mask[s:s + CRM_CHUNK], idx[s:s + CRM_CHUNK]
        V = np.where(M, z[np.maximum(I, 0)], 0.0).astype(np.float32)
        rec, enc, _ = tok(torch.from_numpy(P).to(dev), torch.from_numpy(V).to(dev), torch.from_numpy(M).to(dev))
        rz[I[M]] = rec.detach().float().cpu().numpy()[M]
        lat.append(enc["latent"]); mi.append(enc["morph_idx"]); ai.append(enc["amp_idx"])
    return rz, torch.cat(lat), torch.cat(mi), torch.cat(ai)


@torch.no_grad()
def crm_continuity(model, z, b, cells, rng, n_faces=400):
    """Random faces between octree leaves of the item: decode just inside the own leaf and just inside the face
    neighbour (gaps 1e-3 h and 1e-7 h); jump of the context decode vs the local decoder's."""
    cen, hal, lev = cells.center, cells.half, cells.depth.astype(np.int64)
    from scipy.spatial import cKDTree
    tree = cKDTree(cen)
    hmax = float(hal.max())
    m0, s0 = run_fp32(model.tok.head_m, z)[:, 0], run_fp32(model.tok.head_s, z)[:, 0]     # as ContextTokenizer.decode
    c, m, s = model.dec.leaf_context(z, m0, s0, b["leaf_logh"], b["leaf_logn"], b["e_src"], b["e_dst"], b["e_rel"], b["e_logr"])
    jc = {1e-3: [], 1e-7: []}; jl = []; ndiff = 0; tries = 0
    while len(jl) < n_faces and tries < 50 * n_faces:
        tries += 1
        j = int(rng.integers(len(cen))); a = int(rng.integers(3)); sg = float(rng.choice([-1.0, 1.0]))
        x0 = cen[j] + rng.uniform(-0.8, 0.8, 3) * hal[j]
        x0[a] = cen[j][a] + sg * hal[j]
        outp = x0.copy(); outp[a] += sg * 1e-7 * hal[j]
        near = tree.query_ball_point(outp, r=hmax * 1.0001, p=np.inf)
        k = [q for q in near if q != j and np.all(np.abs(outp - cen[q]) <= hal[q])]
        if not k:
            continue
        k = int(k[0]); ndiff += int(lev[k] != lev[j])
        for dlt in (1e-3, 1e-7):
            q = np.stack([x0 - sg * dlt * hal[j] * np.eye(3)[a], x0 + sg * dlt * hal[j] * np.eye(3)[a]])
            pp, pl, pu, po = pou_pairs(q, cen, hal, lev, model.dec.overlap, own=np.array([j, k]))
            tp = {kk: torch.from_numpy(v).to(z.device) for kk, v in (("p_pt", pp), ("p_leaf", pl), ("p_u", pu), ("p_own", po))}
            v = model.dec.point_values(c, m, s, tp["p_pt"], tp["p_leaf"], tp["p_u"], tp["p_own"], 2).float().cpu().numpy()
            jc[dlt].append(abs(v[1] - v[0]))
            if dlt == 1e-7:
                sel = tp["p_own"]
                lo = model.tok.decode({"latent": z[tp["p_leaf"][sel]]}, tp["p_u"][sel][:, None, :])[0][:, 0].float().cpu().numpy()
                jl.append(abs(lo[1] - lo[0]))
    return dict(n_faces=len(jl), n_diff_depth=ndiff, jump_context_max_1e3=float(np.max(jc[1e-3])),
                jump_context_max_1e7=float(np.max(jc[1e-7])), jump_local_median=float(np.median(jl)),
                jump_local_max=float(np.max(jl)))


def eval_crm(args, ctxs, dev, out, lines):
    src = make_source("nasa_crm")
    fields = list(src.fields)
    stats = field_stats(src, fields=fields)
    items = np.linspace(0, src.n_items("test") - 1, args.n_test).round().astype(int)
    nm = {(info["n_max"], info["base_div"]) for _, _, info in ctxs}
    if len(nm) != 1:
        raise SystemExit(f"context checkpoints use different leaves {nm}")
    n_max, base_div = nm.pop()
    from ariadne.dataloader.pointcloud_patches import RECOMMENDED
    rec_ = RECOMMENDED["nasa_crm"]
    if (int(n_max), float(base_div)) != (int(rec_["n_max"]), float(rec_["base_div"])):
        raise SystemExit(f"checkpoint leaves n_max {n_max} base_div {base_div} != eval_tok_pointclouds' {rec_}")
    init = {info["init_tok"] for _, _, info in ctxs}
    tok_path = args.tok or (init.pop() if len(init) == 1 else None)
    tok = load_tokenizer(tok_path, dev)
    bits = float(tok.bits_per_site)
    frozen = {lab: same_weights(m.tok, tok) for lab, m, _ in ctxs}
    meths = [M_LOC] + [f"context {lab}" for lab, _, _ in ctxs]
    lines.append(f"[nasa_crm] {len(items)} test items {items.tolist()}, leaves n_max {n_max} base_div {base_div:g}, "
                 f"{bits:.2f} bits/token; tokenizer {tok_path}")
    for lab, m, info in ctxs:
        lines.append(f"   context '{lab}': {info['path']} (step {info['step']}, overlap {info['overlap']}, knn {info['knn']}, "
                     f"encoder {'FINE-TUNED' if info['finetune'] else 'frozen'}; tokenizer weights == reference: {frozen[lab]})")
    print("\n".join(lines), flush=True)
    acc, keep, n_pts, n_tok, t0 = Acc(), None, 0, 0, time.time()
    agree = TokenAgreement()
    tok_same = {lab: [0, 0] for lab, _, _ in ctxs}
    pous, cont = {}, {}
    from scipy.spatial import cKDTree
    for k, i in enumerate(items):
        pts, vals = src.load_all("test", int(i), fields)
        P = np.asarray(pts, np.float64)
        cells = build_cells(pts, n_max, base_div)
        pos, mask, idx = canonical(pts, cells, n_max)
        geos = {}
        for lab, model, info in ctxs:
            key = (info["overlap"], info["knn"])
            if key not in geos:
                geo = leaves_geometry(pos, mask, idx, cells.center, cells.half, cells.depth, cells.count, P, key[0],
                                      key[1], workers=args.workers)
                geos[key] = (geo, to_device(collate([with_values(geo, idx, np.zeros(len(P), np.float32))]), dev))
                pous.setdefault(key, []).append(pou_stats(geo, key[0]))
        geo0 = next(iter(geos.values()))[0]
        qg = geo0["q_gidx"]
        own = np.empty(len(P), np.int64); own[qg] = geo0["q_leaf"]
        dnn, inn = cKDTree(P).query(P, k=2)
        dnn, inn = dnn[:, 1], inn[:, 1]
        dface = cells.half[own] - np.abs(P - cells.center[own]).max(1)
        near = dface < dnn
        cross = own[inn] != own
        n_pts += len(P); n_tok += len(cells)
        for f in fields:
            mu, sd = stats[f]
            v = vals[f]
            z = ((v.astype(np.float64) - mu) / sd).astype(np.float32)
            vt = v.astype(np.float64)
            rz_loc, z0, mi0, ai0 = crm_tokens(tok, pos, mask, z, idx, dev)
            res = {M_LOC: rz_loc}
            zs = {}
            for lab, model, info in ctxs:
                if args.token_agreement:
                    mt_ = tok if frozen[lab] else model.tok
                    add_agreement(agree, token_modes(lambda: crm_tokens(mt_, pos, mask, z, idx, dev)[1:], dev),
                                  prefix=f"{lab}: ")
                if frozen[lab]:
                    zl = z0
                else:
                    _, zl, mi, ai = crm_tokens(model.tok, pos, mask, z, idx, dev)
                    tok_same[lab][0] += int(((mi != mi0) | (ai != ai0)).sum())
                tok_same[lab][1] += len(z0)
                geo, b = geos[(info["overlap"], info["knn"])]
                r = model.decode(zl, b, chunk=args.pair_chunk).float().cpu().numpy()
                rz = np.empty(len(P), np.float32); rz[geo["q_gidx"]] = r
                res[f"context {lab}"] = rz; zs[lab] = (zl, b)
            for meth, rzm in res.items():
                rec = (v.astype(np.float64) + sd * (rzm.astype(np.float64) - z.astype(np.float64))).astype(np.float32)
                e = np.abs(rec.astype(np.float64) - vt)
                acc.add(("relL1", meth, f), e.sum(), np.abs(vt).sum())
                acc.add(("e_edge", meth, f), e[near].sum(), near.sum())
                acc.add(("e_in", meth, f), e[~near].sum(), (~near).sum())
                r64 = rec.astype(np.float64)
                dr, dt = r64[inn] - r64, vt[inn] - vt
                acc.add(("j_x", meth, f), np.abs(dr - dt)[cross].sum(), cross.sum())
                acc.add(("j_w", meth, f), np.abs(dr - dt)[~cross].sum(), (~cross).sum())
                acc.add(("d_x", meth, f), np.abs(dr)[cross].sum(), np.abs(dt)[cross].sum())
                if k == len(items) - 1 and f == fields[0]:
                    keep = keep or {"pts": P, "truth": vt}
                    keep[meth] = rec.astype(np.float64)
            if k == 0 and f == fields[0]:
                for lab, model, info in ctxs:
                    cont[lab] = crm_continuity(model, zs[lab][0], zs[lab][1], cells, np.random.default_rng(0))
        print(f"[nasa_crm] item {i}: {len(P):,} points, {len(cells):,} leaves, "
              + ", ".join(f"ov {kk[0]}: {len(g['p_pt']) / g['n_q']:.2f} PoU cand/pt" for kk, (g, _) in geos.items())
              + f", {100 * near.mean():.0f}% boundary points ({time.time() - t0:.0f} s)", flush=True)
    tab = rel_table(acc, meths, fields)
    print_rel(f"nasa_crm: {len(items)} test items, {n_pts / len(items):,.0f} points/item, {n_tok / len(items):,.0f} tokens/item, "
              f"{bits * n_tok / n_pts:.2f} bits/point", tab, fields, REF["nasa_crm"]["digits"], lines)
    got = round(tab[M_LOC]["pooled"], 3)
    mode = run_mode(args)
    lines.append(f"   reference ({REF['nasa_crm']['log']}): patch-local {REF['nasa_crm']['local']:.3f} -> reproduced {got:.3f}: "
                 f"{'YES' if abs(got - REF['nasa_crm']['local']) < 1e-9 else 'NO'}"
                 + ("" if mode == "fp32" else f"   (precision {mode}: the reference was computed in fp32, so a mismatch is "
                                              "expected)"))
    if agree.s:
        lines += agree.lines()
    for lab, (nd, nt) in tok_same.items():
        lines.append(f"   '{lab}' tokens vs the reference tokenizer's: {nd:,} of {nt:,} leaves differ"
                     + (" (frozen encoder: the reference tokens themselves)" if frozen[lab] else " (fine-tuned encoder)"))
    seam = {}
    lines.append("\n== nasa_crm seam metrics (field mean): seam ratio = err near a leaf face / elsewhere; jump ratio = nn-difference "
                 "error across / inside leaves; |d_rec|/|d_true| across leaves")
    for m in meths:
        s = dict(seam_ratio=np.mean([acc.get(("e_edge", m, f)) / acc.get(("e_in", m, f)) for f in fields]),
                 jump_ratio=np.mean([acc.get(("j_x", m, f)) / acc.get(("j_w", m, f)) for f in fields]),
                 step_ratio=np.mean([acc.get(("d_x", m, f)) for f in fields]))
        seam[m] = {kk: float(vv) for kk, vv in s.items()}
        lines.append(f"   {m:44s} seam {s['seam_ratio']:.3f}  jump {s['jump_ratio']:.3f}  |d_rec|/|d_true| x-leaf {s['step_ratio']:.3f}")
    lines.append("\n== PoU candidates per point (whole items)")
    for kk, ps in pous.items():
        lines.append(f"   overlap {kk[0]}: {np.mean([p['cand_mean'] for p in ps]):.3f} candidates/point, non-own weight share "
                     f"{np.mean([p['nonown_share_mean'] for p in ps]):.3f}, points with an active blend "
                     f"{100 * np.mean([p['frac_blended'] for p in ps]):.1f}%")
    lines.append(f"\n== continuity across random leaf faces of item {items[0]} (z units)")
    for lab, r in cont.items():
        lines.append(f"   {lab}: {r['n_faces']} faces ({r['n_diff_depth']} between different depths): context jump max at gap "
                     f"1e-3 h {r['jump_context_max_1e3']:.2e}, at 1e-7 h {r['jump_context_max_1e7']:.2e}; local decoder jump "
                     f"median {r['jump_local_median']:.3e}, max {r['jump_local_max']:.3e}")
    render_crm(keep, meths, out, items[-1])
    return dict(table=tab, seams=seam, items=items.tolist(), tokens_per_item=n_tok / len(items),
                points_per_item=n_pts / len(items), bits_per_point=bits * n_tok / n_pts, n_max=n_max, base_div=base_div,
                tokenizer=tok_path, continuity=cont, tokens_differ=tok_same, frozen=frozen,
                token_agreement=agree.summary() or None, ctx=[info for _, _, info in ctxs])


def render_crm(keep, meths, out, item):
    import pyvista as pv
    pv.OFF_SCREEN = True
    pv.global_theme.background = "white"; pv.global_theme.font.color = "black"
    pts, v = keep["pts"], keep["truth"]
    rel = lambda r: 100 * np.abs(r - v).sum() / np.abs(v).sum()
    short = lambda m: "local" if m == M_LOC else m
    cols = [(f"truth (Cp), {len(pts):,} pts", v, False)]
    cols += [(f"{short(m)} {rel(keep[m]):.3f}%", keep[m], False) for m in meths]
    cols += [(f"|err| {short(m)}", np.abs(keep[m] - v), True) for m in meths]
    clim = tuple(float(x) for x in np.percentile(v, [1, 99]))
    emax = float(np.percentile(np.abs(keep[M_LOC] - v), 99))
    views = ["iso", "top"]
    pl = pv.Plotter(off_screen=True, shape=(len(views), len(cols)), window_size=(460 * len(cols), 460 * len(views)),
                    border=False)
    cloud = pv.PolyData(pts.astype(np.float32))
    for r_, view in enumerate(views):
        for c_, (title, arr, err) in enumerate(cols):
            pl.subplot(r_, c_)
            cc = cloud.copy(); cc["f"] = arr.astype(np.float32)
            pl.add_mesh(cc, scalars="f", cmap="magma" if err else "RdBu_r", clim=(0, emax) if err else clim, point_size=2.0,
                        show_scalar_bar=(r_ == 0 and c_ in (0, len(meths) + 1)),
                        scalar_bar_args=dict(title="|err|" if err else "Cp", vertical=True, position_x=0.85))
            if r_ == 0:
                pl.add_text(title, position="upper_edge", font_size=9)
            (pl.view_isometric if view == "iso" else pl.view_xy)()
            pl.camera.zoom(1.3)
    pl.screenshot(str(out / f"crm_context_item{item}.png")); pl.close()


# ──────────────────────────────────────────────────────────────────────────────
# render_quadlook_gnn.py column:  LABEL::ctxdec3d::CKPT
# ──────────────────────────────────────────────────────────────────────────────
def make_column(parts, dev):
    """A trained 3D-grid context model on the whole volume, in its training frame (checkpoint args.grid3d):
    fn(vn (D,H,W) z-scored, (x - mean)/(std + 1e-6) as render_quadlook_gnn) -> z-scored reconstruction."""
    label, model, info = load_ctx(parts[0], dev, path=parts[2])
    g = info["grid3d"]
    if not g:
        raise ValueError(f"{parts[2]} is not a 3D-grid context checkpoint")
    geos = {}

    def fn(vn):
        shape = tuple(vn.shape)
        if abs(1.0 / shape[0] - float(g["dx"])) > 1e-12:
            raise ValueError(f"volume {shape} does not match the training frame dx {g['dx']}")
        if shape not in geos:
            gl, geo = volume_geometry(shape, 2, float(g["dx"]), info["overlap"], info["knn"], workers=4)
            geos[shape] = (gl, geo, to_device(collate([with_values(geo, gl.carve, np.zeros(vn.size, np.float32))]), dev))
        gl, geo, b = geos[shape]
        with torch.no_grad():
            z = ctx_tokens(model, np.asarray(vn, np.float32), dev, b)[0]     # encoder context: whole-volume tokens
            r = model.decode(z, b, chunk=262144).float().cpu().numpy()
        out = np.empty(vn.size, np.float32); out[geo["q_gidx"]] = r
        return out.reshape(shape)
    return fn, (lambda shape: int(np.prod(shape)) // 8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["shear", "tg", "nasa_crm"], required=True)
    ap.add_argument("--ckpt", nargs="+", required=True, help="LABEL=PATH to train_context_decoder.py checkpoints")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tok", default=None, help="reference tokenizer (default: the checkpoints' --init-tok)")
    ap.add_argument("--n-test", type=int, default=8)
    ap.add_argument("--times", type=int, nargs="+", default=None)
    ap.add_argument("--conv", default=None, help="CONFIG=CKPT (default: the reference conv tokenizer of the source)")
    ap.add_argument("--no-conv", action="store_true")
    ap.add_argument("--pair-chunk", type=int, default=262144)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--precision", choices=PRECISIONS, default="bf16",
                    help="bf16 (default): autocast bfloat16 with the fp32 quantizer; fp32: the original setting")
    ap.add_argument("--quant-bf16", action="store_true",
                    help="ABLATION with --precision bf16: fp32 islands off (plain autocast, the speed benchmark's bf16)")
    ap.add_argument("--token-agreement", action="store_true",
                    help="also tokenize every field at fp32 / bf16 (fp32 quantizer) / plain bf16: tokens identical to fp32")
    ap.add_argument("--conv-both", action="store_true",
                    help="at bf16: also the conv row with its quantizer under plain autocast (the reference setting)")
    args = ap.parse_args()
    if args.quant_bf16 and args.precision != "bf16":
        raise SystemExit("--quant-bf16 needs --precision bf16")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False            # the reference evals ran with the torch defaults
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    ctxs = [load_ctx(s, dev) for s in args.ckpt]
    mode = run_mode(args)
    prec = dict(mp_policy(args.precision), mode=mode, quant_bf16=bool(args.quant_bf16), token_agreement=args.token_agreement)
    if mode == "bf16_plain":
        prec["islands"] = False
    lines = [f"[precision] {json.dumps(prec)}"]
    with torch.no_grad(), precision_mode(mode, dev):
        if args.source in GRID3D_CONFIGS:
            res = eval_grid(args, ctxs, dev, out, lines)
        else:
            res = eval_crm(args, ctxs, dev, out, lines)
    res["precision"] = prec
    txt = "\n".join(lines)
    print("\n" + txt, flush=True)
    tag = "_".join(lab for lab, _, _ in ctxs)
    (out / f"eval3d_{args.source}_{tag}.txt").write_text(txt + "\n")
    (out / f"eval3d_{args.source}_{tag}.json").write_text(json.dumps(res, indent=1, default=float))
    print("wrote", out)


if __name__ == "__main__":
    main()
