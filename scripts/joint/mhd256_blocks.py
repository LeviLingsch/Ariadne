#!/usr/bin/env python
"""Ariadne on the 256^3 MHD_256 test snapshot at block sizes that do not divide 256 (3^3, 5^3; user request 5 Nov 2026,
renders/inr_baseline). The snapshot is periodic, so each field is wrapped (np.pad mode 'wrap') to the next multiple of
the block, tokenized with mhd_large.py's exact core-and-halo windows (tokenize_domain, the same checkpoint and
calibration constants), and scored on the original 256^3 cells only (mhd_large.metrics, mean over the 7 fields). Every
token of the padded grid is counted: bits per original cell and field = 23 x tokens / 256^3. -> <out>/summary.json
(mhd_large's summary fields; seconds: geometry = CPU leaf tree / pairs / windows, encode, decode).

  python scripts/joint/mhd256_blocks.py --data $RAW/MHD_256_test_Ma_2_Ms_2_t090.h5 --codec $MHD/run/codec.json \
      --block 3 --frame h64 --core 86 --out $R/runs/mhd256_ariadne/b3
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CKPT = "/path/to/work/ariadne/AE/Ariadne_public_fields_geo/ckpt_final.pt"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--codec", required=True)
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--block", type=int, required=True)
    ap.add_argument("--frame", default="h64", help="mhd_large.frame_of: G or h<k> (leaf half-size 1 / k)")
    ap.add_argument("--core", type=int, default=64, help="tile core edge in leaves (>= leaves per axis: one window)")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    ap.add_argument("--chunk", type=int, default=1 << 18)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import importlib.util
    import sys
    spec = importlib.util.spec_from_file_location("mhd_large", HERE / "mhd_large.py")
    ML = importlib.util.module_from_spec(spec)
    sys.modules["mhd_large"] = ML
    spec.loader.exec_module(ML)
    import torch
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    x, meta = ML.read_snapshot(a.data)
    codec, crec = ML.load_codec(a.codec)
    cp = crec.get("calib_provenance") or {}
    if all(cp.get(k) == meta.get(k) for k in ("source_url", "trajectory", "time_index")):
        raise ValueError("the codec was calibrated on the evaluated snapshot")
    G, p = int(x[ML.FIELDS[0]].shape[0]), int(a.block)
    Gp = -(-G // p) * p
    xp = {f: (np.pad(v, [(0, Gp - G)] * 3, mode="wrap") if Gp > G else v) for f, v in x.items()}
    R = ML.Runner(a.ckpt, chunk=a.chunk)
    frame = ML.frame_of(a.frame, p)
    ML.log(f"{a.data}: {G}^3 wrapped to {Gp}^3 for {p}^3 blocks; frame dx = 1 / {frame} (leaf half-size "
           f"{p / (2 * frame):.5f}); core {a.core}; GPU {R.gpu}")
    if R.dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    rec, toks, tm, peak, T, _ = ML.tokenize_domain(R, xp, codec, p, a.core, ML.FIELDS, frame=frame, workers=a.workers,
                                                   logp=f"[{p}^3] ")
    rows = {}
    for f in ML.FIELDS:
        rows[f] = ML.metrics(rec[f][:G, :G, :G], x[f])
        mi, ai = toks[f]
        rows[f].update(tokens=int(mi.size), entropy_morph=ML.entropy_bits(mi, R.model.tok.morph_q.codebook_size),
                       entropy_amp=ML.entropy_bits(ai, int(R.model.tok.amp_L)))
        ML.log(f"  {f:17s} relL1 {rows[f]['relL1']:.3f}%")
    tokens = int(T.n ** 3)
    bits = 23.0 * tokens / G ** 3
    summ = dict(data=str(a.data), data_provenance=meta, codec=str(a.codec), ckpt=R.ckpt, step=R.step, gpu=R.gpu,
                precision=R.mode, block=p, grid=G, padded_grid=Gp, pad="periodic wrap", frame=frame,
                frame_token=a.frame, leaf_half_size=p / (2 * frame), core=T.core, tiling=T.summary(),
                fields=ML.FIELDS, tokens_per_field=tokens, bits_per_token=23.0, bits_per_cell=bits,
                compression_vs_fp32=32.0 / bits, rows=rows,
                mean_relL1=float(np.mean([rows[f]["relL1"] for f in ML.FIELDS])),
                seconds=dict(**tm, encoding=tm["geometry"] + tm["encode"], total=time.time() - t_all),
                peak_gpu_gb=peak, host=os.uname().nodename, job=os.environ.get("SLURM_JOB_ID"))
    (out / "summary.json").write_text(json.dumps(summ, indent=1) + "\n")
    ML.log(f"[{p}^3] mean relL1 {summ['mean_relL1']:.3f}% at {bits:.3f} bits/cell ({32 / bits:.1f}x), encoding "
           f"{summ['seconds']['encoding']:.0f} s (geometry {tm['geometry']:.0f} s, encode {tm['encode']:.0f} s), "
           f"peak {peak:.1f} GB -> {out}")


if __name__ == "__main__":
    main()
