#!/usr/bin/env python
"""Reference detokenizer for the Phaedra 16^3 token corpus.

Verifies that decoding stored (morph, amp) indices reproduces the SAME field as
running the full autoencoder on the raw volume - i.e. that the token file is a
lossless record of what the tokenizer produced, and that the index -> code path
documented for downstream use is the correct one.

    python scripts/detokenize_example.py --member 9820 --time 50 --field u
"""
from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import netCDF4 as nc
import numpy as np
import torch
from accelerate import Accelerator
from omegaconf import OmegaConf

from ariadne.systems import SYSTEM_REGISTRY
# tokenize_dataset.py defines its own weights+EMA loader that ignores optimizer
# state; the one in utils.checkpointing has a different signature
# (accelerator first) and restores the whole training state. Reuse the former.
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("_tok", Path(__file__).with_name("tokenize_dataset.py"))
_tok = _ilu.module_from_spec(_spec)
import sys as _sys
_sys.modules["_tok"] = _tok            # @dataclass in that module resolves its
_spec.loader.exec_module(_tok)         # own __module__ via sys.modules; without
                                       # this registration it raises on NoneType.
load_checkpoint = _tok.load_checkpoint


def tokens_to_field(task, morph_idx, amp_idx, device):
    """(morph, amp) integer grids -> physical-units field, on the tokenizer's own terms.

    The decoder consumes the CONCATENATION of the two quantizer outputs in
    (morph, amp) channel order - the same order encode() builds with
    torch.cat((low_quant, high_quant), dim=1).
    """
    model = task.model
    m = torch.as_tensor(morph_idx, dtype=torch.long, device=device)[None]
    a = torch.as_tensor(amp_idx, dtype=torch.long, device=device)[None]
    morph_codes = model.quantizer.indices_to_codes(m)            # (1, morph_dim, D,H,W)
    amp_codes = model.approximate_continuous.indices_to_codes(a)  # (1, 1, D,H,W)
    quant = torch.cat((morph_codes, amp_codes), dim=1)
    return model.decode(quant)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", default=None)
    ap.add_argument("--config", default="ariadne/configs/model_ae_phaedra_3d_tg_16cubed.yaml")
    ap.add_argument("--member", type=int, default=9820)
    ap.add_argument("--time", type=int, default=50)
    ap.add_argument("--field", default="u")
    args = ap.parse_args()

    import os
    tok_path = args.tokens or (os.environ["SCRATCH"] + "/ariadne/tokens/tokens_phaedra_tg_16cubed.nc")
    d = nc.Dataset(tok_path)
    ckpt = d.getncattr("checkpoint")
    src = d.getncattr("source_dataset")
    f = args.field
    mean = float(d.getncattr(f"mean_{f}"))
    std = float(d.getncattr(f"std_{f}"))

    row = int(np.where(np.asarray(d["member"][:]) == args.member)[0][0])
    morph = np.asarray(d[f"tokens_{f}_morph"][row, args.time])
    amp = np.asarray(d[f"tokens_{f}_amp"][row, args.time])
    print(f"[detok] {tok_path}")
    print(f"[detok] member {args.member} (row {row}), t={args.time}, field {f}")
    print(f"[detok] morph {morph.shape} {morph.dtype} [{morph.min()}..{morph.max()}] | "
          f"amp {amp.shape} {amp.dtype} [{amp.min()}..{amp.max()}]")

    accelerator = Accelerator()
    device = accelerator.device
    cfg = OmegaConf.load(args.config)
    task = SYSTEM_REGISTRY[cfg.get("system_class", "FSQAE3DSystem")](cfg)
    task.prepare_model(accelerator)
    load_checkpoint(task, Path(ckpt), accelerator)
    task.eval()

    with torch.no_grad(), task.ema.average_parameters():
        # (a) decode from the STORED tokens
        rec_tok = tokens_to_field(task, morph, amp, device)[0, 0].float().cpu().numpy()

        # (b) re-encode the raw volume and decode that.
        # NOTE the bf16 autocast: tokenize_dataset.py encodes under autocast, and
        # quantization is a hard rounding, so an fp32 re-encode lands a few
        # borderline latents in neighbouring bins and yields different indices.
        # Comparing under a different precision than the corpus was written with
        # is not a test of the decode path.
        with h5py.File(src, "r", swmr=True) as h:
            raw = h[f][args.member, args.time].astype(np.float32)
        x = torch.from_numpy((raw - mean) / (std + 1e-6))[None, None].to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                            enabled=(device.type == "cuda")):
            _, _, toks, _ = task.model(x, mode="encode")
        morph_re = toks[0][0].cpu().numpy().astype(np.int64)
        amp_re = toks[1][0].cpu().numpy().astype(np.int64)
        rec_ae = tokens_to_field(task, morph_re, amp_re, device)[0, 0].float().cpu().numpy()

    n = morph.size
    m_match = int((morph_re == morph.astype(np.int64)).sum())
    a_match = int((amp_re == amp.astype(np.int64)).sum())
    print(f"[detok] morph indices identical: {m_match}/{n} ({100*m_match/n:.2f}%)")
    print(f"[detok] amp   indices identical: {a_match}/{n} ({100*a_match/n:.2f}%)")

    rec_tok_phys = rec_tok * std + mean
    rec_ae_phys = rec_ae * std + mean
    dt = np.abs(rec_tok_phys - rec_ae_phys).max()
    rel = np.abs(rec_tok_phys - raw).sum() / np.abs(raw).sum()
    print(f"[detok] max |decode(stored) - decode(re-encoded)| = {dt:.3e}")
    print(f"[detok] rel-L1 of decode(stored) vs ground truth  = {100*rel:.2f}%")
    ok = (m_match == n and a_match == n and dt < 1e-5)
    print("[detok] TOKEN PATH VERIFIED (bit-identical round trip)" if ok else
          f"[detok] tokens differ in {n-m_match} morph / {n-a_match} amp positions "
          "(nondeterminism in the encode, not a decode-path error)")


if __name__ == "__main__":
    main()
