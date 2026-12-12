#!/usr/bin/env python
"""Attribute reconstruction error between QUANTIZATION and everything else.

FSQ's quantize() is round_ste(bound(z)) / half_width. Dropping ONLY the rounding
leaves bounding, scaling and both projections intact, so the result is the exact
"infinite codebook" ceiling of this architecture: same encoder, same decoder,
same latent geometry, continuous codes.

Four conditions isolate where the error lives:
    both_q      morph + amp quantized      (as trained -- the baseline)
    morph_cont  morph continuous, amp quantized
    amp_cont    morph quantized, amp continuous
    both_cont   both continuous            (the ceiling)

If both_cont is close to both_q, the quantizer is NOT the binding constraint and a
larger codebook cannot help much -- the limit is the encoder/decoder or the 16^3
token grid. If both_cont is far below both_q, capacity is genuinely binding and the
gap is the maximum a bigger codebook could recover.
"""
from __future__ import annotations

import argparse
import types
from pathlib import Path

import h5py
import numpy as np
import torch
from accelerate import Accelerator
from omegaconf import OmegaConf

from ariadne.systems import SYSTEM_REGISTRY

import importlib.util as _ilu
import sys as _sys
_spec = _ilu.spec_from_file_location("_tok", Path(__file__).with_name("tokenize_dataset.py"))
_tok = _ilu.module_from_spec(_spec)
_sys.modules["_tok"] = _tok
_spec.loader.exec_module(_tok)
load_checkpoint = _tok.load_checkpoint

try:
    from torch.nn.attention import SDPBackend, sdpa_kernel
    _sdpa = lambda: sdpa_kernel(
        [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.MATH])
except ImportError:
    import contextlib
    _sdpa = contextlib.nullcontext


def _no_round_quantize(self, z):
    """quantize() with round_ste removed -- continuous codes, everything else identical."""
    half_width = self._levels // 2
    return self.bound(z) / half_width


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="ariadne/configs/model_ae_phaedra_3d_tg_16cubed.yaml")
    ap.add_argument("--checkpoint", default="/path/to/home/ariadne/AE/"
                                            "Phaedra_TG_16cubed/checkpoints/ariadne_TG_16cubed_79750")
    ap.add_argument("--data", default="ariadne/configs/data_3d_taylorgreen.yaml")
    ap.add_argument("--member", type=int, default=9820)
    ap.add_argument("--times", type=int, nargs="+", default=[0, 10, 20, 30, 40, 50])
    ap.add_argument("--fields", nargs="+", default=["u"])
    args = ap.parse_args()

    data_cfg = OmegaConf.load(args.data)
    cfg = OmegaConf.load(args.config)
    acc = Accelerator()
    device = acc.device
    task = SYSTEM_REGISTRY[cfg.get("system_class", "FSQAE3DSystem")](cfg)
    task.prepare_model(acc)
    load_checkpoint(task, Path(args.checkpoint), acc)
    task.eval()
    model = acc.unwrap_model(task.model)

    qm_orig = model.quantizer.quantize
    qa_orig = model.approximate_continuous.quantize

    def set_mode(morph_q: bool, amp_q: bool):
        model.quantizer.quantize = (
            qm_orig if morph_q else types.MethodType(_no_round_quantize, model.quantizer))
        model.approximate_continuous.quantize = (
            qa_orig if amp_q else types.MethodType(_no_round_quantize, model.approximate_continuous))

    MODES = [("both_q", True, True), ("morph_cont", False, True),
             ("amp_cont", True, False), ("both_cont", False, False)]

    print(f"member {args.member}, fields {args.fields}, checkpoint {Path(args.checkpoint).name}")
    print(f"{'t':>4} " + " ".join(f"{m:>11s}" for m, _, _ in MODES) + "   quant_cost  share%")
    with h5py.File(str(data_cfg.path), "r", swmr=True) as h, \
         torch.no_grad(), task.ema.average_parameters():
        for t in args.times:
            errs = {}
            for name, mq, aq in MODES:
                set_mode(mq, aq)
                num = den = 0.0
                for f in args.fields:
                    mean = float(data_cfg.means[f]); std = float(data_cfg.stds[f])
                    raw = h[f][args.member, t].astype(np.float32)
                    x = torch.from_numpy((raw - mean) / (std + 1e-6))[None, None].to(device)
                    with torch.autocast("cuda", torch.bfloat16, enabled=device.type == "cuda"), _sdpa():
                        rec = model(x)[0]
                    rec = rec[0, 0].float().cpu().numpy() * std + mean
                    num += np.abs(rec - raw).sum(); den += np.abs(raw).sum()
                errs[name] = 100.0 * num / den
            gap = errs["both_q"] - errs["both_cont"]
            share = 100.0 * gap / errs["both_q"] if errs["both_q"] > 0 else 0.0
            print(f"{t:4d} " + " ".join(f"{errs[m]:10.2f}%" for m, _, _ in MODES)
                  + f"   {gap:9.2f}pp {share:6.1f}%")
    set_mode(True, True)


if __name__ == "__main__":
    main()
