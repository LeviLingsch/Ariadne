"""Mixed precision for the patch-graph (GNN) tokenizer / context decoder: bf16 autocast with an FP32 QUANTIZER.

Decision (29 Sep 2026): the joint tokenizer trains and runs under torch.autocast(bfloat16), with the quantization in
fp32. Applied at the GNN call sites (patch_gnn_ae.py, patch_context_decoder.py, patch_encoder_context.py); the shared
building_blocks/quantizers/fsq_quant.py (used by the conv 3D training) is NOT touched.

What runs in fp32 under autocast, and why
-----------------------------------------
  quantizer island   the encoder HEAD (PatchEncoder.head, the small MLP 2d+2 -> d -> 9 that produces the
                     pre-quantization code) and both FSQs (morphology, amplitude): autocast OFF, inputs cast to fp32,
                     fp32 latents out. The head is part of the island on purpose: casting only the FSQ input would not
                     change the tokens, because the head's last Linear has already rounded the code to bf16 (8
                     significant bits) and FSQ.bound() promotes to fp32 anyway (its shift is an fp32 buffer). That
                     rounding is what moves tokens: the amplitude FSQ has 1024 levels over ~511 tanh(0.1 z), so one bf16
                     ulp of z is up to ~1 level for |z| of a few. The head is ~(2d+2) d + 9 d MACs per leaf, negligible
                     next to the per-leaf GNN (dense n x n messages). The straight-through gradient passes as before
                     (the casts are differentiable).
  amplitude heads    the stat heads that read the quantized code (tokenizer head_m / head_s: local decode and the
                     mixer's node features; context-decoder head_m / head_s) run in fp32, and f = m + exp(s) * shape is
                     formed in fp32. The amplitude code k / 512 needs 10 significant bits (bf16 keeps 8), and a bf16
                     head output rounds the patch mean to ~0.4 % (|m| ~ 2 z units -> ~0.008) and exp(s) to ~0.4 %.
  reductions         every index_add_ (the mixer's message mean, the degree count, the PoU numerator / denominator)
                     accumulates in at least fp32 (buffer and source cast up). Under autocast the original code raised a
                     dtype mismatch (fp32 LayerNorm output + bf16 messages; fp32 PoU weights x bf16 values) or would have
                     summed in bf16.
  left to autocast   the per-leaf GNN body, the encoder-context and decoder token mixers, the FiLM point field (this is
                     where the time goes) -- with autocast's own fp32 ops (layer_norm, softmax, exp, pow, prod, sum).

fp32 mode (no autocast active) is the original code op for op: every helper below is the identity when autocast is off,
and the added dtype promotions resolve to fp32 (checked bitwise against the pre-change modules; scripts/selftest_bf16.py
checks the invariants on CPU).

fp32_islands(False) switches the quantizer island and the amplitude heads OFF (plain autocast everywhere except the
fp32-accumulating reductions, i.e. the speed benchmark's "bf16"). It is an ablation for the verification only.

conv_fp32_quantizer(model) is the same policy as a RUNTIME wrapper for the conv Phaedra tokenizers (2D Phaedra_AE_FSQ,
3D Phaedra_AE_3D): quant_conv (their pre-quantization projection) and both FSQs in fp32, without editing their code.
"""
from __future__ import annotations

import contextlib

import torch

PRECISIONS = ("fp32", "bf16")
_STATE = {"islands": True}
_DEV_TYPES = ("cuda", "cpu")


def autocast(precision: str, device):
    """The autocast context of a --precision value: bf16 -> torch.autocast(device, bfloat16); fp32 -> nothing."""
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}, got {precision!r}")
    if precision == "fp32":
        return contextlib.nullcontext()
    dt = device.type if isinstance(device, torch.device) else torch.device(device).type
    return torch.autocast(dt, dtype=torch.bfloat16)


def islands_on() -> bool:
    return _STATE["islands"]


@contextlib.contextmanager
def fp32_islands(enabled: bool = True):
    """Within the block the fp32 islands are on (default) / off (ablation: plain autocast). Restored on exit."""
    old = _STATE["islands"]
    _STATE["islands"] = bool(enabled)
    try:
        yield
    finally:
        _STATE["islands"] = old


def _autocast_devices():
    return [d for d in _DEV_TYPES if torch.is_autocast_enabled(d)]


def run_fp32(fn, *xs):
    """fn(*xs) with autocast OFF and floating inputs cast to fp32 -- when autocast is active and the islands are on.
    Otherwise exactly fn(*xs) (fp32 mode: the original computation)."""
    devs = _autocast_devices() if _STATE["islands"] else []
    if not devs:
        return fn(*xs)
    with contextlib.ExitStack() as st:
        for d in devs:
            st.enter_context(torch.autocast(d, enabled=False))
        return fn(*(x.float() if torch.is_tensor(x) and x.is_floating_point() else x for x in xs))


def acc_dtype(*ts):
    """Accumulation dtype of a reduction over tensors ts: their promoted dtype, at least fp32 (fp32 stays fp32,
    fp64 stays fp64, bf16 / fp16 -> fp32)."""
    dt = torch.float32
    for t in ts:
        dt = torch.promote_types(dt, t.dtype)
    return dt


def policy(precision: str) -> dict:
    """What a run did, for checkpoint configs and eval outputs."""
    if precision == "fp32":
        return dict(precision="fp32", autocast=None, note="no autocast (fp32 / TF32 as set by the script)")
    return dict(precision="bf16", autocast="bfloat16", quantizer="fp32 (encoder head + both FSQs, autocast off)",
                amplitude_heads="fp32 (stat heads on the quantized code; m + exp(s) shape in fp32)",
                reductions="index_add_ accumulates in fp32", islands=_STATE["islands"])


# ──────────────────────────────────────────────────────────────────────────────
# verification helpers (eval scripts: --token-agreement, --quant-bf16)
# ──────────────────────────────────────────────────────────────────────────────
MODES = ("fp32", "bf16", "bf16_plain")      # bf16 = with the fp32 islands; bf16_plain = the ablation (islands off)


@contextlib.contextmanager
def precision_mode(mode: str, device):
    """Set the precision ABSOLUTELY inside the block (whatever the caller's autocast state): fp32 = autocast off,
    bf16 = autocast bfloat16 + fp32 islands, bf16_plain = autocast bfloat16, islands off."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    dt = device.type if isinstance(device, torch.device) else torch.device(device).type
    with contextlib.ExitStack() as st:
        if mode == "fp32":
            for d in _autocast_devices():
                st.enter_context(torch.autocast(d, enabled=False))
        else:
            st.enter_context(torch.autocast(dt, dtype=torch.bfloat16))
            st.enter_context(fp32_islands(mode == "bf16"))
        yield


def run_mode(args) -> str:
    """The MODES entry of an eval run's flags (--precision, --quant-bf16). A namespace without .precision (an external
    caller of an eval function, e.g. scripts/zeroshot_slice2d.py -> eval_context_decoder.eval_riemann, which runs it
    outside precision_mode, i.e. in the caller's own -- fp32 -- setting) counts as fp32."""
    if getattr(args, "precision", "fp32") == "fp32":
        return "fp32"
    return "bf16_plain" if getattr(args, "quant_bf16", False) else "bf16"


class TokenAgreement:
    """Share of leaves whose FSQ indices equal the reference's (fp32): morph, amp, both; mean |amp level change|."""

    def __init__(self):
        self.s = {}

    def add(self, key, mi, ai, mi_ref, ai_ref):
        mi, ai, mr, ar = (t.reshape(-1).long() for t in (mi, ai, mi_ref, ai_ref))
        d = self.s.setdefault(key, dict(n=0, morph=0, amp=0, both=0, damp=0.0))
        sm, sa = mi == mr, ai == ar
        d["n"] += int(mi.numel()); d["morph"] += int(sm.sum()); d["amp"] += int(sa.sum())
        d["both"] += int((sm & sa).sum()); d["damp"] += float((ai - ar).abs().sum())

    def summary(self):
        return {k: dict(n=d["n"], morph_pct=100.0 * d["morph"] / max(d["n"], 1), amp_pct=100.0 * d["amp"] / max(d["n"], 1),
                        both_pct=100.0 * d["both"] / max(d["n"], 1), amp_abs_dlevel_mean=d["damp"] / max(d["n"], 1))
                for k, d in self.s.items()}

    def lines(self, label=""):
        return [f"   {label}{k}: tokens identical to fp32 {v['both_pct']:.2f}% (morph {v['morph_pct']:.2f}%, amp "
                f"{v['amp_pct']:.2f}%, mean |d amp level| {v['amp_abs_dlevel_mean']:.3f}) over {v['n']:,} leaves"
                for k, v in self.summary().items()]


def token_modes(fn, device, modes=MODES):
    """{mode: fn()} with fn run under each precision mode (fn returns (latent, morph_idx, amp_idx))."""
    out = {}
    for m in modes:
        with precision_mode(m, device):
            out[m] = fn()
    return out


def add_agreement(agree: TokenAgreement, toks: dict, prefix: str = ""):
    """toks = token_modes(...): agreement of every non-fp32 mode with the fp32 tokens."""
    _, m0, a0 = toks["fp32"]
    for k, (_, mi, ai) in toks.items():
        if k != "fp32":
            agree.add(prefix + k, mi, ai, m0, a0)


# ──────────────────────────────────────────────────────────────────────────────
# conv Phaedra tokenizers: runtime wrapper (no edit of fsq_quant.py or the models)
# ──────────────────────────────────────────────────────────────────────────────
_FP32_CLASSES = {}


def _fp32_class(cls):
    """cls with __call__ run through run_fp32 (idempotent: an already wrapped class is returned as is)."""
    if getattr(cls, "_fp32_quantizer", False):
        return cls
    if cls not in _FP32_CLASSES:
        def __call__(self, z, _base=cls):
            return run_fp32(lambda t: _base.__call__(self, t), z)
        _FP32_CLASSES[cls] = type(cls.__name__ + "FP32", (cls,), {"__call__": __call__, "_fp32_quantizer": True,
                                                                   "__module__": cls.__module__})
    return _FP32_CLASSES[cls]


@contextlib.contextmanager
def conv_fp32_quantizer(model, names=("quantizer", "approximate_continuous"), proj="quant_conv"):
    """Within the block, under autocast, the conv tokenizer's quantization runs in fp32: model.<proj> (the
    pre-quantization projection, a small conv on the encoder output) and the FSQs model.<names>. Outside autocast (or
    with fp32_islands(False)) nothing changes. FSQ defines __call__ itself, so the quantizers are switched to an fp32
    subclass for the duration of the block; quant_conv gets an instance-level forward. Everything is restored on exit."""
    undo = []
    qc = getattr(model, proj, None) if proj else None
    if qc is not None:
        had = "forward" in qc.__dict__
        prev = qc.__dict__.get("forward")
        orig = qc.forward
        qc.forward = lambda x, _f=orig: run_fp32(_f, x)
        undo.append(lambda: setattr(qc, "forward", prev) if had else qc.__dict__.pop("forward", None))
    for n in names:
        q = getattr(model, n, None)
        if q is None:
            continue
        cls = q.__class__
        q.__class__ = _fp32_class(cls)
        undo.append(lambda q=q, cls=cls: setattr(q, "__class__", cls))
    try:
        yield model
    finally:
        for u in reversed(undo):
            u()
