"""Warm-start checkpoints with a DIFFERENT morphology codebook from a trained joint checkpoint (user request 5 Oct 2026:
Ariadne_v2q, binary FSQ 20 bits, stopped at step 188k; continue as A = FSQ [8,8,8,4,4], B = binary 13 bits,
C = v1's FSQ [5,4,4,3,3,3,2,2], all with the same amplitude FSQ 1024 and the same 4x-wide model).

Only the layers that write or read the token change shape: the encoder head's output rows, and the token columns of the
tokenizer stat heads, the local decoder, the decoder mixer's node input and the context decoder's field and heads.
Everything else is copied. The new token is built from k of the old binary channels plus the amplitude channel:

  * channel ranking: on the fixed validation windows of train_joint.py (8 per training dataset, seed 12345, n_max 32),
    each old morph channel in turn is replaced by its validation mean and the relative rise of the context-decoder
    MAE_y is averaged over the datasets; the k most important channels are kept, the most important ones going to the
    new channels with the most levels.
  * kept channel i -> new channel j with L_j levels. FSQ (fsq_quant.FSQ) maps a pre-quantisation value v to
    round(tanh(v + shift_L) half_L - offset_L) / (L // 2), shift_L = tan(offset_L / half_L): an L = 2 channel takes
    the values {-1, 0} and switches at v = -shift_2; an L-level channel spans [-1, v_max(L)] and is centred at
    v = -shift_L, where v = fsq_scale * (head output). Encoder head: row copied, bias + (shift_2 - shift_L) / fsq_scale,
    so the old switching point lands on the new channel's centre (unchanged for L = 2). Readers: column scaled by a = 1 / (1 + v_max) and the bias + (a - 1) W_col,
    so the new channel's extreme levels read as the old {-1, 0} (an exact copy for L = 2).
  * dropped channel i: its mean contribution W_col * mean_i is folded into the reader's bias.
  * amplitude channel (same 1,024-level FSQ): row and columns copied exactly.
Check: keeping all 20 binary channels through the same code must reproduce the source model's validation MAE exactly.

Writes <out>/init_<name>.pt (train_joint.py --init-from format: model, config with the new model config, phase B, the
source step, and a 'requant' record) and <out>/requant_report.json.
  python scripts/joint/requant_init.py --ckpt $SCRATCH/ariadne/ckpt_snapshots/Ariadne_v2q_step188000.pt \
      --out $SCRATCH/ariadne/ckpt_snapshots/requant_v2q188 --variants A=8,8,8,4,4 B=2x13 C=5,4,4,3,3,3,2,2
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from ariadne.joint.format import default_root
from ariadne.joint.mixture import StreamConfig, build_sources, prepare, val_windows
from ariadne.joint.model import JointTokenizer, bits_per_token
from ariadne.joint.registry import load_registry
from ariadne.joint.transforms import FieldCodec, TransformSpec
from ariadne.joint.windows import collate_windows
from ariadne.model.mixed_precision import autocast as mp_autocast

EPS = 1e-3                     # fsq_quant.FSQ.bound's eps
READERS = ("tok.head_m.0.weight", "tok.head_s.0.weight", "tok.dec.lat.weight", "tok.dec.film.weight",
           "dec.mixer.embed.0.weight", "dec.field.lat.weight", "dec.field.film.weight", "dec.head_m.0.weight",
           "dec.head_s.0.weight")          # Linear layers whose input starts with the token z (columns 0 .. z_dim-1)
WRITER = "tok.enc.head.2"                 # the encoder head's last Linear: output = pre-quantisation code (z_dim rows)


def fsq_consts(L):
    """(shift, v_max) of one FSQ channel with L levels (fsq_quant.FSQ.bound / quantize)."""
    half = (L - 1) * (1 - EPS) / 2
    off = 0.5 if L % 2 == 0 else 0.0
    vmax = (math.floor(half - off + 0.5) if L > 1 else 0) / (L // 2)    # largest rounded level / half width
    return math.tan(off / half), vmax


def parse_variant(text):
    """name=levels -> (name, levels, None); name=vq:KxD (learned cosine codebook, K codes of dimension D) ->
    (name, None, dict(num_codes=K, dim=D))."""
    name, lv = text.split("=")
    if lv.startswith("vq:"):
        K, D = lv[3:].split("x")
        return name, None, dict(num_codes=int(K), dim=int(D))
    if "x" in lv:
        L, n = lv.split("x")
        levels = [int(L)] * int(n)
    else:
        levels = [int(x) for x in lv.split(",")]
    return name, levels, None


def sha16(path, block=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()[:16]


@torch.no_grad()
def val_mae(model, val_sets, dev, precision, z_edit=None):
    """Context-decoder MAE_y per dataset (mean over windows of the window mean |pred - y|) on the validation batches;
    z_edit(z) -> z' modifies the quantised tokens before decoding (stat heads included)."""
    out = {}
    for name, batches in val_sets.items():
        tot, nw = 0.0, 0
        for bc in batches:
            b = prepare(bc, dev)
            with mp_autocast(precision, dev):
                tk = model.tokens(b, use_ctx=True)
                z = tk["z"] if z_edit is None else z_edit(tk["z"])
                pred, _ = model.decode_ctx(z, b, chunk=1 << 18)
            e = (pred.double() - b["q_val"].double()).abs()
            n = int(b["n_win"])
            s = torch.zeros(n, dtype=torch.float64, device=e.device).index_add_(0, b["q_win"], e)
            c = torch.zeros(n, dtype=torch.float64, device=e.device).index_add_(0, b["q_win"], torch.ones_like(e))
            tot += float((s / c.clamp_min(1)).sum())
            nw += n
        out[name] = tot / max(nw, 1)
    return out


@torch.no_grad()
def token_stats(model, val_sets, dev, precision, nm):
    """Per dataset: mean of each token channel over the validation leaves -> {dataset: (nm + 1,) array}."""
    out = {}
    for name, batches in val_sets.items():
        acc, n = None, 0
        for bc in batches:
            b = prepare(bc, dev)
            with mp_autocast(precision, dev):
                z = model.tokens(b, use_ctx=True)["z"].double()
            acc = z.sum(0) if acc is None else acc + z.sum(0)
            n += z.shape[0]
        out[name] = (acc / max(n, 1)).cpu().numpy()
    return out


@torch.no_grad()
def seed_codebook(model, val_sets, dev, precision, dim, say):
    """Data-dependent initialisation of a learned codebook (what CosineVQ does on its first training call), from the
    pre-quantisation codes of the validation windows: num_codes random normalised encoder outputs plus a little noise."""
    vq = model.tok.morph_q
    zs = []
    for batches in val_sets.values():
        for bc in batches:
            b = prepare(bc, dev)
            with mp_autocast(precision, dev):
                zs.append(model.tokens(b, use_ctx=True)["zpre"][:, :dim].float())
    zn = torch.nn.functional.normalize(torch.cat(zs), dim=-1, eps=1e-6)
    init = vq._seed(zn, vq.num_codes)
    vq.embed.copy_(init); vq.ema_sum.copy_(init); vq.ema_count.fill_(1.0); vq.initted.fill_(True)
    used = int(torch.unique(vq.assign(zn)).numel())
    say(f"[requant] learned codebook seeded from {zn.shape[0]:,} validation codes; {used:,} of {vq.num_codes:,} codes "
        f"are nearest to at least one of them")


def remap(old, levels, keep, zmean, gain=1.0, vq=None):
    """New JointTokenizer with morph FSQ `levels` from `old` (binary morph FSQ): new channel j <- old channel keep[j].
    gain: the multi-level channels' pre-quantisation code is gain * (old code - old switching point) + new centre, so
    that a gain > 1 puts more tokens on the extreme levels (read as the old {-1, 0}); binary channels are copied.
    vq = dict(num_codes, dim): a learned cosine codebook (joint/vq.py) instead of the FSQ. Its dim input channels start
    as old channels keep[j] with the old switching point at 0 (the sign boundary of the normalised code); readers map a
    component +-1/sqrt(dim) to the old {-1, 0}. The codebook itself is left uninitialised (seed it from data)."""
    tk_old = old.tok_kw
    if any(int(L) != 2 for L in tk_old["fsq_L"]) or tk_old.get("vq"):
        raise SystemExit("requant_init.py expects a source checkpoint with a binary morph FSQ")
    nm_o = len(tk_old["fsq_L"])
    nm_n = int(vq["dim"]) if vq else len(levels)
    if len(keep) != nm_n or len(set(keep)) != nm_n or not all(0 <= i < nm_o for i in keep):
        raise ValueError(f"keep {keep} does not select {nm_n} distinct channels of {nm_o}")
    if vq:
        tok_kw = dict(tk_old, fsq_L=[2] * nm_n, vq=dict(num_codes=int(vq["num_codes"]), dim=nm_n,
                                                        decay=float(vq.get("decay", 0.99)), beta=float(vq.get("beta", 0.25)),
                                                        dead=float(vq.get("dead", 0.01))))
    else:
        tok_kw = dict(tk_old, fsq_L=[int(L) for L in levels])
    dec_kw = dict(old.dec_kw, z_dim=nm_n + 1)
    new = JointTokenizer(tok_kw, copy.deepcopy(old.enc_ctx_kw), dec_kw, old.pair_budget, old.grad_pair_budget)
    so = {k: v.detach().cpu() for k, v in old.state_dict().items()}
    sn = new.state_dict()
    shift2, _ = fsq_consts(2)
    if vq:      # (shift, lo, hi) per channel: centre at 0, components of a unit code about +-1/sqrt(dim)
        cvq = 1.0 / math.sqrt(nm_n)
        chans = [(0.0, -cvq, cvq)] * nm_n
        levels = [0] * nm_n                                                       # "not binary" for the writer gain
    else:
        chans = [(sh, -1.0, vm) for sh, vm in (fsq_consts(int(L)) for L in levels)]
    consts = [(sh, hi) for sh, _, hi in chans]
    lo = torch.tensor([c[1] for c in chans], dtype=torch.float64)
    hi = torch.tensor([c[2] for c in chans], dtype=torch.float64)
    a = 1.0 / (hi - lo)                    # reader map x_old = a x_new + b: lo -> -1, hi -> 0
    bmap = -hi * a
    dropped = [i for i in range(nm_o) if i not in keep]
    mean = torch.as_tensor(zmean, dtype=torch.float64)
    done = set()
    for k, v in sn.items():
        if k in done:                  # a reader's bias, already adjusted with its weight (never overwrite it)
            continue
        if vq and k.startswith("tok.morph_q."):     # the learned codebook's buffers: fresh (seeded from data later)
            continue
        w = so[k]
        if w.shape == v.shape:
            sn[k] = w.clone()
            continue
        if k in READERS:
            W = w.double()
            cols = torch.cat([W[:, keep] * a[None, :], W[:, nm_o:]], dim=1)          # kept (scaled), amp, the rest
            fold = W[:, keep] @ bmap + W[:, dropped] @ mean[dropped]
            sn[k] = cols.to(v.dtype)
            bk = k[:-len("weight")] + "bias"
            sn[bk] = (so[bk].double() + fold).to(sn[bk].dtype)
            done.update((k, bk))
        elif k == WRITER + ".weight":
            g = torch.tensor([1.0 if int(L) == 2 else float(gain) for L in levels], dtype=torch.float64)
            sn[k] = torch.cat([w[keep].double() * g[:, None], w[nm_o:].double()], dim=0).to(v.dtype)
            b = so[WRITER + ".bias"].double()
            # FSQ.__call__ bounds fsq_scale * z, so a shift of the bound's input is divided by fsq_scale here:
            # new bound input = g (v - v_t) + c_L with v_t = -shift_2, c_L = -shift_L
            dv = torch.tensor([(gj * shift2 - s) / float(tk_old["fsq_scale"]) for gj, (s, _) in zip(g.tolist(), consts)],
                              dtype=torch.float64)
            nb = torch.cat([b[keep] * g + dv, b[nm_o:]])
            sn[WRITER + ".bias"] = nb.to(v.dtype)
            done.update((k, WRITER + ".bias"))
        elif k not in done:
            raise RuntimeError(f"unhandled shape change {k}: {tuple(w.shape)} -> {tuple(v.shape)}")
    missing = {k for k in set(sn) - set(so) if not (vq and k.startswith("tok.morph_q."))}
    if missing:
        raise RuntimeError(f"parameters without a source: {sorted(missing)}")
    # algebra check of every reader (a Linear): on random binary tokens, the new layer on the mapped token (kept
    # channels at the new extreme levels, amplitude and the non-token inputs unchanged) must equal the old layer on the
    # old token with the dropped channels at their fold value
    g = torch.Generator().manual_seed(0)
    bits = torch.randint(0, 2, (256, nm_o), generator=g).double() - 1.0             # old binary latents {-1, 0}
    for k in READERS:
        Wo, bo = so[k].double(), so[k[:-len("weight")] + "bias"].double()
        Wn, bn = sn[k].double(), sn[k[:-len("weight")] + "bias"].double()
        rest = torch.randn(256, Wo.shape[1] - nm_o, generator=g, dtype=torch.float64)  # amplitude + non-token inputs
        xo = torch.cat([bits, rest], 1)
        xo[:, dropped] = mean[dropped]
        kept = bits[:, keep]
        xn = torch.cat([torch.where(kept < -0.5, lo[None, :].expand_as(kept), hi[None, :].expand_as(kept)), rest], 1)
        err = float((xn @ Wn.T + bn - (xo @ Wo.T + bo)).abs().max())
        scale = float((xo @ Wo.T + bo).abs().max()) + 1e-12
        if err > 1e-6 * scale:
            raise RuntimeError(f"reader algebra check failed for {k}: max error {err:.3e} (scale {scale:.3e})")
    new.load_state_dict(sn)
    new.phase = "B"
    new.freeze_local_decoder()
    return new


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variants", nargs="+", required=True, help="name=levels (comma list or LxN), e.g. B=2x13")
    ap.add_argument("--gains", default="1", help="comma list of gains tried for variants with multi-level channels; "
                    "one init_<name>_g<gain>.pt each, and init_<name>.pt = the gain with the lowest init MAE")
    ap.add_argument("--joint-root", default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    precision = "bf16" if dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] >= 8 else "fp32"
    say = lambda *x: print(*x, flush=True)                 # noqa: E731

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    old = JointTokenizer.from_config(cfg["model"])
    old.load_state_dict(ck["model"])
    old.phase = ck["phase"]
    old.freeze_local_decoder()
    old = old.to(dev).eval()
    nm_o = len(old.tok_kw["fsq_L"])
    say(f"[requant] {args.ckpt} step {ck['step']} phase {ck['phase']}: morph FSQ {old.tok_kw['fsq_L']} "
        f"({bits_per_token(old.tok_kw):.2f} bits/token); device {dev}, precision {precision}")

    # the trainer's fixed validation windows (train_joint.py: val split, 8 windows / dataset, seed 12345, n_max 32)
    a = cfg["args"]
    reg = load_registry()
    names = reg.names(a["datasets"])
    nmax_probs = {int(k): float(v) for k, v in (t.split(":") for t in a["nmax_probs"].split(","))}
    cfg_s = StreamConfig(min_scored=a["min_scored"], max_encoded=a["max_encoded"], win_points=a["win_points"],
                         win_points_volume=a["win_points_volume"], nmax_probs=nmax_probs, pool_items=a["pool_items"],
                         refresh_every=a["refresh_every"], refresh_min=a["refresh_min"], refresh_k=a["refresh_k"])
    codecs = {n: FieldCodec.from_record(r) for n, r in cfg["transforms"].items() if n in names}
    ts = cfg.get("transform_spec")
    spec = TransformSpec.parse(ts.get("text") if ts else None)
    t0 = time.time()
    root = args.joint_root or str(default_root())
    val_src = build_sources(names, reg, root, "val", cfg_s, codecs=codecs, strict=True, log=None, spec=spec)
    val_sets = {}
    for srcs in val_src.values():
        for s in srcs:
            ws = val_windows(s, a["val_windows"], seed=12345, n_max=32)
            val_sets[s.name] = [collate_windows(ws[i:i + a["val_batch"]]) for i in range(0, len(ws), a["val_batch"])]
    say(f"[requant] validation windows for {len(val_sets)} datasets in {time.time() - t0:.0f} s (root {root})")

    t0 = time.time()
    base = val_mae(old, val_sets, dev, precision)
    say(f"[requant] source MAE_y (mean over datasets) {np.mean(list(base.values())):.5f} ({time.time() - t0:.0f} s)")
    cache = out / "ranking.json"
    key = dict(path=str(Path(args.ckpt).resolve()), step=int(ck["step"]), precision=precision)
    cached = json.loads(cache.read_text()) if cache.exists() else None
    if cached is not None and cached.get("key") != key:
        cached = None
    if cached is not None:
        zmean, rise = np.asarray(cached["zmean"]), np.asarray(cached["rise"])
        say(f"[requant] channel ranking reused from {cache}")
    else:
        st = token_stats(old, val_sets, dev, precision, nm_o)
        zmean = np.mean(np.stack(list(st.values())), axis=0)      # datasets weighted equally
        rise = None
    p1 = 1.0 + zmean[:nm_o]                                        # binary levels {-1, 0}: P(level 1) = 1 + mean
    say("[requant] P(bit = 1) per channel: " + " ".join(f"{p:.2f}" for p in p1))

    # channel importance: relative MAE rise when the channel is held at its mean
    todo = range(nm_o) if rise is None else []
    rise = np.zeros((nm_o, len(base))) if rise is None else rise
    for i in todo:
        t1 = time.time()

        def edit(z, i=i):
            z = z.clone()
            z[:, i] = float(zmean[i])
            return z
        m = val_mae(old, val_sets, dev, precision, z_edit=edit)
        rise[i] = [m[n] / base[n] - 1.0 for n in base]
        say(f"[requant] channel {i:2d}: P(1) {p1[i]:.2f}, MAE rise mean {100 * rise[i].mean():6.2f} % "
            f"(max {100 * rise[i].max():6.2f} % on {list(base)[int(rise[i].argmax())]}) [{time.time() - t1:.0f} s]")
    if cached is None:
        cache.write_text(json.dumps(dict(key=key, zmean=zmean.tolist(), rise=rise.tolist(), datasets=list(base))))
    score = rise.mean(1)
    order = [int(i) for i in np.argsort(-score)]
    say(f"[requant] channels by importance: {order}")

    report = dict(source=dict(path=str(Path(args.ckpt).resolve()), sha256=sha16(args.ckpt), step=int(ck["step"]),
                              fsq_L=old.tok_kw["fsq_L"], bits_per_token=bits_per_token(old.tok_kw)),
                  precision=precision, val_windows=a["val_windows"], datasets=list(base),
                  source_mae=base, source_mae_mean=float(np.mean(list(base.values()))),
                  p_bit1=p1.tolist(), token_mean=zmean.tolist(), rise_pct={i: (100 * rise[i]).tolist() for i in range(nm_o)},
                  importance_pct=(100 * score).tolist(), order=order, variants={})

    # identity check: all channels kept through the same remap code
    ident = remap(old, [2] * nm_o, list(range(nm_o)), zmean).to(dev).eval()
    mi = val_mae(ident, val_sets, dev, precision)
    dev_max = max(abs(mi[n] - base[n]) / base[n] for n in base)
    say(f"[requant] identity remap: max relative MAE change {dev_max:.2e}")
    if dev_max > 1e-4:
        raise SystemExit("identity remap does not reproduce the source model")
    report["identity_max_rel_change"] = dev_max
    del ident

    for text in args.variants:
        name, levels, vq = parse_variant(text)
        if vq:
            k = int(vq["dim"])
            keep = order[:k]                          # the k most important old channels feed the learned codebook
            gains = [1.0]
            desc = f"learned codebook {vq['num_codes']:,} x {k}"
        else:
            k = len(levels)
            # the most important channels to the new channels with the most levels (stable within equal levels)
            slots = sorted(range(k), key=lambda j: -levels[j])
            keep = [0] * k
            for rank, j in enumerate(slots):
                keep[j] = order[rank]
            gains = [float(g) for g in args.gains.split(",")] if any(int(L) > 2 for L in levels) else [1.0]
            desc = f"FSQ {levels}"
        cands = {}
        for gain in gains:
            new = remap(old, levels, keep, zmean, gain=gain, vq=vq).to(dev).eval()
            if vq:
                seed_codebook(new, val_sets, dev, precision, k, say)
            m = val_mae(new, val_sets, dev, precision)
            mm = float(np.mean(list(m.values())))
            say(f"[requant] {name}: {desc} ({new.tok.morph_q.codebook_size:,} codes, "
                f"{bits_per_token(new.tok_kw):.2f} bits/token), old channels {keep}, gain {gain:g}: init MAE_y {mm:.5f} "
                f"(source {report['source_mae_mean']:.5f}, x{mm / report['source_mae_mean']:.2f})")
            ncfg = copy.deepcopy(cfg)
            ncfg["model"] = new.config()
            rec = dict(source=report["source"], levels=levels, vq=vq, keep_old_channels=keep, importance_order=order,
                       gain=gain, codebook_size=int(new.tok.morph_q.codebook_size),
                       bits_per_token=bits_per_token(new.tok_kw), init_mae=m, init_mae_mean=mm,
                       method="requant_init.py (see its docstring)")
            ncfg["requant"] = rec
            blob = dict(model={k_: v.detach().cpu() for k_, v in new.state_dict().items()}, config=ncfg, phase="B",
                        step=int(ck["step"]), requant=rec)
            path = out / (f"init_{name}_g{gain:g}.pt" if len(gains) > 1 else f"init_{name}.pt")
            torch.save(blob, path)
            rec["path"] = str(path)
            cands[gain] = (mm, blob, rec)
            del new
        best = min(cands, key=lambda g_: cands[g_][0])
        if len(gains) > 1:
            torch.save(cands[best][1], out / f"init_{name}.pt")
            say(f"[requant] {name}: init_{name}.pt = gain {best:g} (lowest init MAE)")
        report["variants"][name] = dict(chosen_gain=best, candidates={f"{g_:g}": c[2] for g_, c in cands.items()})
    (out / "requant_report.json").write_text(json.dumps(report, indent=1, default=float))
    say(f"[requant] wrote {out / 'requant_report.json'}")


if __name__ == "__main__":
    main()
