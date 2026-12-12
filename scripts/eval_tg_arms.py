#!/usr/bin/env python
"""Multi-member, per-timestep evaluation of Taylor-Green tokenizer arms.

Two things the training-time validation metric cannot tell you:

* It averages over ALL timesteps. The band-loss arms are designed to trade a
  little early-time accuracy for late-time accuracy, so a uniform average over
  51 timesteps -- most of them easy -- cancels much of the effect.
* It uses ~20 samples, so its run-to-run scatter (sigma ~ 0.9 pp) is comparable
  to the effect being measured.

This evaluates every model on the SAME samples and reports PAIRED differences.
Pairing removes the sample-to-sample variance that dominates the unpaired
comparison, which is what makes a modest effect measurable at all.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import h5py, numpy as np, torch
from accelerate import Accelerator
from omegaconf import OmegaConf
from ariadne.systems import SYSTEM_REGISTRY
from ariadne.dataloader.dataloader import _split_members_contiguous, _split_members
import importlib.util as I, sys
sp = I.spec_from_file_location("_tok", Path(__file__).with_name("tokenize_dataset.py"))
_t = I.module_from_spec(sp); sys.modules["_tok"] = _t; sp.loader.exec_module(_t)
try:
    from torch.nn.attention import SDPBackend, sdpa_kernel
    _s = lambda: sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.MATH])
except ImportError:
    import contextlib; _s = contextlib.nullcontext

def bands_for_grid(n: int):
    """Dyadic shells to Nyquist. A 64^3 field has five, a 32^3 field four; a
    hardcoded 32^3 list silently reports nothing above k=16 on 64^3 data."""
    out, lo = [], 1.0
    while lo < n / 2:
        hi = min(lo * 2, n / 2)
        out.append((lo, hi)); lo = hi
    return out


BANDS = bands_for_grid(32)   # replaced from the data in main()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="ariadne/configs/data_3d_taylorgreen.yaml")
    ap.add_argument("--models", nargs="+", required=True, help="NAME=CONFIG=CKPT")
    ap.add_argument("--times", type=int, nargs="+", default=[0, 10, 20, 30, 40, 50])
    ap.add_argument("--n-members", type=int, default=60)
    ap.add_argument("--fields", nargs="+", default=["u", "v", "w"])
    args = ap.parse_args()

    dcfg = OmegaConf.load(args.data)
    with h5py.File(str(dcfg.path), "r", swmr=True) as h:
        n_mem = h[args.fields[0]].shape[0]
    if str(getattr(dcfg, "split_mode", "random")).lower() == "contiguous":
        _, _, test_m = _split_members_contiguous(n_mem, int(dcfg.n_train_members))
    else:
        _, _, test_m = _split_members(n_mem, float(dcfg.val_frac), float(dcfg.test_frac),
                                      int(getattr(dcfg, "seed", 0)))
    members = list(test_m[:args.n_members])
    print(f"[eval] {len(members)} held-out members x {len(args.times)} timesteps "
          f"x {len(args.fields)} fields = {len(members)*len(args.times)*len(args.fields)} samples/model")

    models = []
    for spec in args.models:
        name, cp, ck = spec.split("=", 2)
        cfg = OmegaConf.load(cp); acc = Accelerator()
        task = SYSTEM_REGISTRY[cfg.get("system_class", "FSQAE3DSystem")](cfg)
        task.prepare_model(acc); _t.load_checkpoint(task, Path(ck), acc); task.eval()
        models.append((name, task, acc.unwrap_model(task.model), acc.device))
        print(f"[load] {name}")

    global BANDS
    with h5py.File(str(dcfg.path), "r", swmr=True) as _h:
        N = int(_h[args.fields[0]].shape[-1])
    BANDS = bands_for_grid(N)
    print(f"[bands] grid {N}^3 -> {[f'k{int(a)}-{int(b)}' for a, b in BANDS]}")
    k = np.fft.fftfreq(N) * N
    KZ, KY, KX = np.meshgrid(k, k, k, indexing="ij")
    kbin = np.rint(np.sqrt(KX**2 + KY**2 + KZ**2)).astype(int)
    bmask = {b: (kbin >= b[0]) & (kbin < b[1]) for b in BANDS}

    names = [m[0] for m in models]
    # per-model, per-time lists of per-sample metrics
    L1 = {n: {t: [] for t in args.times} for n in names}
    COH = {n: {t: {b: [] for b in BANDS} for t in args.times} for n in names}

    with h5py.File(str(dcfg.path), "r", swmr=True) as h:
        for mi in members:
            for t in args.times:
                for f in args.fields:
                    mu, sd = float(dcfg.means[f]), float(dcfg.stds[f])
                    raw = h[f][mi, t].astype(np.float32)
                    den = np.abs(raw).sum()
                    Fr = np.fft.fftn(raw)
                    for name, task, model, dev in models:
                        x = torch.from_numpy((raw - mu) / (sd + 1e-6))[None, None].to(dev)
                        with torch.no_grad(), task.ema.average_parameters(), \
                             torch.autocast("cuda", torch.bfloat16, enabled=dev.type == "cuda"), _s():
                            rec = model(x)[0]
                        rec = rec[0, 0].float().cpu().numpy() * sd + mu
                        L1[name][t].append(100 * np.abs(rec - raw).sum() / den)
                        Fc = np.fft.fftn(rec)
                        for b in BANDS:
                            a, c = Fr[bmask[b]], Fc[bmask[b]]
                            COH[name][t][b].append(
                                np.abs((a * np.conj(c)).sum()) /
                                (np.sqrt((np.abs(a)**2).sum()) * np.sqrt((np.abs(c)**2).sum()) + 1e-30))

    ref = names[0]
    print(f"\n{'='*84}\nrel-L1 %% by timestep   (mean +/- SEM over samples; paired diff vs {ref})\n{'='*84}")
    hdr = f"{'t':>4}" + "".join(f"{n:>16}" for n in names) + "".join(f"{'d('+n+')':>18}" for n in names[1:])
    print(hdr)
    for t in args.times:
        base = np.array(L1[ref][t])
        row = f"{t:4d}"
        for n in names:
            a = np.array(L1[n][t]); row += f"{a.mean():11.2f}+-{a.std()/np.sqrt(len(a)):4.2f}"
        for n in names[1:]:
            d = np.array(L1[n][t]) - base
            sem = d.std(ddof=1) / np.sqrt(len(d))
            sig = abs(d.mean()) / sem if sem > 0 else 0
            row += f"{d.mean():+11.2f}({sig:4.1f}s)"
        print(row)

    print(f"\n{'='*84}\ntop-band (k11-16) coherence   (mean; paired diff vs {ref})\n{'='*84}")
    print(f"{'t':>4}" + "".join(f"{n:>16}" for n in names) + "".join(f"{'d('+n+')':>18}" for n in names[1:]))
    B = BANDS[-1]
    for t in args.times:
        base = np.array(COH[ref][t][B]); row = f"{t:4d}"
        for n in names:
            a = np.array(COH[n][t][B]); row += f"{a.mean():16.4f}"
        for n in names[1:]:
            d = np.array(COH[n][t][B]) - base
            sem = d.std(ddof=1) / np.sqrt(len(d))
            row += f"{d.mean():+11.4f}({abs(d.mean())/sem if sem>0 else 0:4.1f}s)"
        print(row)

    print(f"\n{'='*84}\npooled over all timesteps\n{'='*84}")
    for n in names:
        allv = np.concatenate([np.array(L1[n][t]) for t in args.times])
        print(f"  {n:>10}  rel-L1 {allv.mean():6.2f} +/- {allv.std()/np.sqrt(len(allv)):.2f}  (n={len(allv)})")
    for n in names[1:]:
        d = np.concatenate([np.array(L1[n][t]) - np.array(L1[ref][t]) for t in args.times])
        sem = d.std(ddof=1) / np.sqrt(len(d))
        print(f"  paired d({n} - {ref}) = {d.mean():+.3f} +/- {sem:.3f}  "
              f"({abs(d.mean())/sem:.1f} sigma)")


if __name__ == "__main__":
    main()
