#!/usr/bin/env python
"""Neurcomp (Lu, Jiang, Levine & Berger, "Compressive Neural Representations of Volumetric Scalar Fields", Computer
Graphics Forum 40(3), 2021) on Ariadne's 3D grids at Ariadne's bits (renders/inr_baseline, user request 5 Nov 2026).

The authors' code (github.com/matthewberger/neurcomp, commit c10f324, unmodified, --neurcomp) supplies the network
(siren.FieldNet: a sine first layer, 7 residual sine blocks of 2 layers, a linear output; 8 layers of width k),
compute_num_neurons, the volume dataset (data.VolumeDataset: voxel positions, normalization), the k-means weight coder
(net_coder.SirenEncoder / SirenDecoder) and the grid evaluation (utils.field_from_net). Its train.py training loop is
transcribed one-to-one here so one process fits every field of every item (train.py loads the volume per process): the
volume min / max mapped to [-1, 1], 1,024 x 16 random voxels per step, MSE, Adam (0.9, 0.999), learning rate x 0.2
every 20 passes, stop at pass 75 (train.py's counters), learning rate from the paper's rule (1e-4 at <= 800k weights,
linear to 2e-5 at 5M).

One network per scalar field, as neurcomp compresses scalar volumes. Rate: per field, the widest network whose
compressed file (net_coder's exact layout: header, fp32 first / last layer and biases, 2^b fp32 centers + b-bit
indices per hidden matrix) plus the field's min / max (2 fp32) fits Ariadne's bits for that field (23 bits x tokens
per field). --cluster-bits: one run per value (the paper's 9; fewer centers fit small volumes); the report keeps the
best. Metric: relative L1 per field in physical units on every grid cell. -> <out>/neurcomp/<tag>/<dataset>/<rate>.jsonl.
--passes / --pass-decay (opt-in): the 75 passes are sized for the paper's 255^3-512^3 volumes; on a 64^3 volume they are
~1,200 steps, so a step-matched variant (250 passes, ~4k steps as SIREN's best on well_mhd64) runs too (--tag long).

2D grids (opt-in, 9 Nov 2026, user: fill Table 1's NeurComp column): the authors' network takes --d_in 2 and
--n_layers as options. At Ariadne's 2D rate (1,024 tokens x 23 bits = 23,552 bits per field) the default 8 layers with
9-bit clusters cannot fit (the 14 hidden layers' codebooks alone, 14 x 512 x 32 bits, exceed the budget), so --n-layers
and --cluster-bits take lists and every combination that fits is fitted (one row per item and setting; the report keeps
the best setting). The 2D field is sampled and evaluated as data.VolumeDataset / utils.field_from_net do in 3D (cell
positions on [-1, 1] per axis, scaled by the extent, the field's min / max mapped to [-1, 1]); the decoder is the
authors' net_coder.SirenDecoder with its one hard-coded line `self.d_in = 3` removed, so the header's d_in is used
(net_coder.SirenEncoder.encode(..., d_in=2) writes it). --split val / calib: hyperparameter choice on non-test items.

  python scripts/joint/inr_neurcomp.py --datasets well_mhd64 --rates blk2,blk4 --cluster-bits 4,6,9 --out $R/runs
  python scripts/joint/inr_neurcomp.py --datasets riemann2d --rates blk4 --n-layers 3,5,8 --cluster-bits 2,3,4 \
      --passes 16000 --pass-decay 4267 --split val --max-items 2 --tag grid2d_val --out $R/runs
  python scripts/joint/inr_neurcomp.py --mhd256 <test.h5> --rates b2,b3,b4,b5 --cluster-bits 9 --out $R/runs
"""
from __future__ import annotations

import argparse
import json
import math
import os
import socket
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
NEURCOMP = "/path/to/scratch/ariadne/inr_baseline/neurcomp"
TOKEN_BITS = 23
N_LAYERS = 8


def load(name, path):
    import importlib.util
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def file_bits(k, b, n_layers=N_LAYERS, d_in=3):
    """Bits of net_coder.SirenEncoder's file for width k, b cluster bits (+ the field's min / max, 2 fp32)."""
    header = 8 * (4 + 4 * n_layers + 1)
    first = 32 * (d_in * k + k)
    mids = 2 * (n_layers - 1)                                  # hidden k x k matrices (2 per residual block)
    mid = mids * (32 * 2 ** b + 8 * math.ceil(b * k * k / 8) + (32 if b % 8 else 0) + 32 * k)
    last = 32 * (k + 1)
    return header + first + mid + last + 64


def width_for(target, b, n_layers=N_LAYERS, d_in=3):
    k = 0
    while file_bits(k + 1, b, n_layers, d_in) <= target:
        k += 1
    return k if k >= 2 else 0


def lr_rule(n_params):
    """The paper: 1e-4 at ~800k weights, linearly down to 2e-5 at ~5M."""
    f = (n_params - 8e5) / (5e6 - 8e5)
    return float(np.clip(1e-4 + f * (2e-5 - 1e-4), 2e-5, 1e-4))


def fit_field(NC, vol, k, b, dev, tmp, seed, passes=75, pass_decay=20, n_layers=N_LAYERS, lr_fixed=None):
    """One scalar volume (G^3 float; opt-in 2D: a G0 x G1 field) -> (reconstruction in physical units, stored bits,
    timings, n_params, lr)."""
    if vol.ndim == 2:
        return fit_field_2d(NC, vol, k, b, dev, tmp, seed, passes, pass_decay, n_layers, lr_fixed)
    import torch as th
    th.manual_seed(seed)
    volume = th.from_numpy(vol.astype(np.float32))
    raw_min, raw_max = th.min(volume), th.max(volume)
    if not raw_max > raw_min:                                  # constant field: min / max alone
        return np.full(vol.shape, float(raw_min)), 64, dict(train=0.0, compress=0.0, decode=0.0), 0, 0.0
    vnorm = 2.0 * ((volume - raw_min) / (raw_max - raw_min) - 0.5)
    opt = SimpleNamespace(d_in=3, d_out=1, n_layers=n_layers, w0=30, is_residual=True, layers=[k] * n_layers)
    assert NC["siren"].compute_num_neurons(opt, NC["siren_size"](k, n_layers) + 1) == k   # train.py's width for this size
    net = NC["siren"].FieldNet(opt).to(dev)
    n_params = sum(p.numel() for p in net.parameters())
    lr = lr_rule(n_params)
    optimizer = th.optim.Adam(net.parameters(), lr=lr, betas=(0.9, 0.999))
    criterion = th.nn.MSELoss()
    ds = NC["data"].VolumeDataset(vnorm, 16)
    tiling = ds.full_tiling.to(dev)
    v = vnorm.to(dev)
    min_bb, max_bb, scales = ds.min_bb.to(dev), ds.max_bb.to(dev), ds.scales.to(dev)
    vol_res = int(np.prod(vol.shape))
    G = th.tensor(vol.shape, device=dev)
    n_seen, per_step = 0, 1024 * 16
    gen = th.Generator(device=dev).manual_seed(seed)
    if dev.type == "cuda":
        th.cuda.synchronize()
    t0 = time.perf_counter()
    while True:                                                # train.py's loop (batches of 1,024 items x 16 voxels)
        idx = th.randint(ds.actual_voxels, (per_step,), device=dev, generator=gen)
        raw = tiling[idx]
        pos = scales.unsqueeze(0) * (2.0 * ((raw - min_bb) / (max_bb - min_bb)) - 1.0)
        ijk = raw.round().long()
        field = v[ijk[:, 0], ijk[:, 1], ijk[:, 2]]             # trilinear_f_interpolation at voxel positions
        net.zero_grad()
        loss = criterion(net(pos).squeeze(-1), field)
        n_prior = int(n_seen / vol_res)
        n_seen += per_step
        loss.backward()
        optimizer.step()
        n_cur = int(n_seen / vol_res)
        if n_prior != n_cur and (n_cur + 1) % pass_decay == 0:
            for g in optimizer.param_groups:
                g["lr"] *= 0.2
        if (n_cur + 1) == passes:
            break
    if dev.type == "cuda":
        th.cuda.synchronize()
    t_train = time.perf_counter() - t0
    net = net.cpu().eval()
    t0 = time.perf_counter()
    fn = Path(tmp) / f"field_{os.getpid()}.bin"
    NC["coder"].SirenEncoder(net, dict(n_layers=n_layers, layers=[k] * n_layers, is_residual=True)).encode(str(fn), b)
    t_comp = time.perf_counter() - t0
    bits = 8 * fn.stat().st_size + 64
    t0 = time.perf_counter()
    dec = NC["coder"].SirenDecoder().decode(str(fn)).to(dev).eval()
    rec = NC["utils"].field_from_net(ds, dec, dev.type == "cuda").numpy().astype(np.float64)
    t_dec = time.perf_counter() - t0
    fn.unlink()
    phys = (rec / 2.0 + 0.5) * float(raw_max - raw_min) + float(raw_min)
    return phys, bits, dict(train=t_train, compress=t_comp, decode=t_dec), n_params, lr


def fit_field_2d(NC, field2d, k, b, dev, tmp, seed, passes, pass_decay, n_layers, lr_fixed=None):
    """fit_field on a 2D grid (opt-in): train.py's loop with data.VolumeDataset's sampling in 2D (cell positions on
    [-1, 1] per axis times the extent scales, the field's min / max mapped to [-1, 1], 1,024 x 16 random cells per step,
    MSE, Adam, lr x 0.2 every pass_decay passes); the authors' FieldNet with d_in = 2, their k-means coder, and their
    decoder without its hard-coded d_in = 3 (NC['coder2d'])."""
    import torch as th
    th.manual_seed(seed)
    f = th.from_numpy(field2d.astype(np.float32))
    raw_min, raw_max = th.min(f), th.max(f)
    if not raw_max > raw_min:
        return np.full(field2d.shape, float(raw_min)), 64, dict(train=0.0, compress=0.0, decode=0.0), 0, 0.0
    fnorm = 2.0 * ((f - raw_min) / (raw_max - raw_min) - 0.5)
    opt = SimpleNamespace(d_in=2, d_out=1, n_layers=n_layers, w0=30, is_residual=True, layers=[k] * n_layers)
    # (no train.py width-rule check here: the width is set directly from the bit budget, and the rule's rounding
    # differs from it at the smallest 2D widths, e.g. 8 layers of 12)
    net = NC["siren"].FieldNet(opt).to(dev)
    n_params = sum(p.numel() for p in net.parameters())
    lr = lr_rule(n_params) if lr_fixed is None else float(lr_fixed)    # opt-in --lr: the rule is for >= 800k weights
    optimizer = th.optim.Adam(net.parameters(), lr=lr, betas=(0.9, 0.999))
    criterion = th.nn.MSELoss()
    G0, G1 = field2d.shape
    ii, jj = th.meshgrid(th.arange(G0, dtype=th.float32), th.arange(G1, dtype=th.float32), indexing="ij")
    tiling = th.stack([ii.reshape(-1), jj.reshape(-1)], 1).to(dev)            # VolumeDataset.full_tiling in 2D
    min_bb = th.zeros(2, device=dev)
    max_bb = th.tensor([G0 - 1.0, G1 - 1.0], device=dev)
    scales = (max_bb - min_bb) / th.max(max_bb - min_bb)                       # VolumeDataset.scales
    v = fnorm.to(dev)
    pos_all = scales.unsqueeze(0) * (2.0 * ((tiling - min_bb) / (max_bb - min_bb)) - 1.0)
    vol_res = G0 * G1
    n_seen, per_step = 0, 1024 * 16
    gen = th.Generator(device=dev).manual_seed(seed)
    if dev.type == "cuda":
        th.cuda.synchronize()
    t0 = time.perf_counter()
    while True:                                                # train.py's loop, as fit_field
        idx = th.randint(vol_res, (per_step,), device=dev, generator=gen)
        ij = tiling[idx].long()
        net.zero_grad()
        loss = criterion(net(pos_all[idx]).squeeze(-1), v[ij[:, 0], ij[:, 1]])
        n_prior = int(n_seen / vol_res)
        n_seen += per_step
        loss.backward()
        optimizer.step()
        n_cur = int(n_seen / vol_res)
        if n_prior != n_cur and (n_cur + 1) % pass_decay == 0:
            for g in optimizer.param_groups:
                g["lr"] *= 0.2
        if (n_cur + 1) == passes:
            break
    if dev.type == "cuda":
        th.cuda.synchronize()
    t_train = time.perf_counter() - t0
    net = net.cpu().eval()
    t0 = time.perf_counter()
    fn = Path(tmp) / f"field_{os.getpid()}.bin"
    NC["coder"].SirenEncoder(net, dict(n_layers=n_layers, layers=[k] * n_layers, is_residual=True)).encode(
        str(fn), b, d_in=2)
    t_comp = time.perf_counter() - t0
    bits = 8 * fn.stat().st_size + 64
    t0 = time.perf_counter()
    dec = NC["coder2d"].SirenDecoder().decode(str(fn)).to(dev).eval()
    with th.no_grad():
        rec = dec(pos_all).squeeze(-1).reshape(G0, G1).cpu().numpy().astype(np.float64)
    t_dec = time.perf_counter() - t0
    fn.unlink()
    phys = (rec / 2.0 + 0.5) * float(raw_max - raw_min) + float(raw_min)
    return phys, bits, dict(train=t_train, compress=t_comp, decode=t_dec), n_params, lr


def load_coder_2d(path):
    """The authors' net_coder with the decoder's one hard-coded line `self.d_in = 3` removed (the header's d_in is used,
    as the encoder writes it); everything else unchanged."""
    import importlib.util
    src = Path(path).read_text()
    line = "        self.d_in = 3\n"
    assert src.count(line) == 1, "net_coder.py changed: the d_in override is not where it was"
    spec = importlib.util.spec_from_loader("net_coder_2d", loader=None)
    mod = importlib.util.module_from_spec(spec)
    exec(compile(src.replace(line, "        pass  # (2D: the header's d_in)\n"), str(path) + " [d_in from header]",
                 "exec"), mod.__dict__)
    sys.modules["net_coder_2d"] = mod
    return mod


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", default="", help="registered 3D grid datasets (test items, AUTO_ITEMS)")
    ap.add_argument("--mhd256", default="", help="the 256^3 MHD_256 test snapshot (.h5)")
    ap.add_argument("--rates", required=True, help="blk2,blk4 (registered grids) / b2,b3,b4,b5 (MHD_256)")
    ap.add_argument("--cluster-bits", default="9")
    ap.add_argument("--items", default=None)
    ap.add_argument("--max-items", default="auto")
    ap.add_argument("--joint-root", default=None)
    ap.add_argument("--neurcomp", default=NEURCOMP)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--passes", type=int, default=75, help="passes over the volume (the paper's 75)")
    ap.add_argument("--pass-decay", type=int, default=20, help="learning rate x 0.2 every n passes (the paper's 20)")
    ap.add_argument("--tag", default="paper", help="<out>/neurcomp/<tag>: the published recipe or a variant")
    ap.add_argument("--n-layers", default=str(N_LAYERS), help="network depths to fit (the paper's 8; opt-in list)")
    ap.add_argument("--split", default="test", help="opt-in: val / calib items for hyperparameter choices")
    ap.add_argument("--lr", default="rule", help="opt-in (2D): learning rates to fit, 'rule' = the paper's rule")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch as th
    sys.path.insert(0, a.neurcomp)
    NC = dict(siren=load("siren", Path(a.neurcomp) / "siren.py"), data=load("data", Path(a.neurcomp) / "data.py"),
              coder=load("net_coder", Path(a.neurcomp) / "net_coder.py"),
              utils=load("utils", Path(a.neurcomp) / "utils.py"))
    NC["siren_size"] = lambda k, n=N_LAYERS, d=3: sum(p.numel() for p in NC["siren"].FieldNet(SimpleNamespace(
        d_in=d, d_out=1, n_layers=n, w0=30, is_residual=True, layers=[k] * n)).parameters())
    NC["coder2d"] = load_coder_2d(Path(a.neurcomp) / "net_coder.py")
    IB = load("inr_baseline", HERE / "inr_baseline.py")
    dev = th.device("cuda")
    tmp = os.environ.get("TMPDIR", "/tmp")
    jobs = []                                                  # (dataset, item id, {field: G^3 volume})
    if a.datasets:
        for name in a.datasets.split(","):
            ds, codec, typ = IB.open_dataset(name, a.joint_root or os.environ.get("JOINT_LOCAL"))
            assert typ in ("grid3d", "grid2d"), f"{name}: neurcomp compresses grids (2D opt-in)"
            ns = SimpleNamespace(items=a.items, max_items=a.max_items)
            for i in IB.items_for(ds, typ, a.split, ns):
                it = IB.load_item(ds, codec, a.split, i)
                G = [int(g) for g in ds.grid_shape]
                jobs.append((name, i, {f: it["x"][:, j].reshape(G) for j, f in enumerate(ds.fields) if it["valid"][j]}))
    if a.mhd256:
        ML = load("mhd_large", HERE / "mhd_large.py")
        x, _ = ML.read_snapshot(a.mhd256)
        jobs.append(("well_mhd256", 0, {f: x[f].astype(np.float64) for f in ML.FIELDS}))
    for name, i, vols in jobs:
        shape = next(iter(vols.values())).shape
        d_in = len(shape)
        for rate in a.rates.split(","):
            p = int(rate.replace("blk", "").replace("b", ""))
            tokens = int(np.prod([-(-g // p) for g in shape]))   # wrapped grid for 3^3 / 5^3 (mhd256_blocks.py)
            target = TOKEN_BITS * tokens
            f_out = Path(a.out) / "neurcomp" / a.tag / name / f"{rate}.jsonl"
            done = ({(r["item"], r["cluster_bits"], r.get("n_layers", N_LAYERS), r.get("lr_setting", "rule"))
                     for r in IB.read_jsonl(f_out)} if f_out.exists() else set())
            for n_layers, b, lr_set in ((int(nl), int(s), l) for nl in a.n_layers.split(",")
                                        for s in a.cluster_bits.split(",") for l in a.lr.split(",")):
                if (i, b, n_layers, lr_set) in done:
                    continue
                k = width_for(target, b, n_layers, d_in)
                if k == 0:
                    IB.log(f"[neurcomp] {name} {rate} {n_layers} layers b{b}: no width fits {target} bits")
                    continue
                rows, T, bits = [], dict(train=0.0, compress=0.0, decode=0.0), 0
                for f, vol in vols.items():
                    rec, nb, tm, n_params, lr = fit_field(NC, vol, k, b, dev, tmp, a.seed, a.passes, a.pass_decay,
                                                          n_layers, None if lr_set == "rule" else float(lr_set))
                    assert nb <= target, (nb, target)
                    rows.append(dict(field=f, abs_err=float(np.abs(rec - vol).sum()), abs_true=float(np.abs(vol).sum()),
                                     bits=nb))
                    bits += nb
                    for key in T:
                        T[key] += tm[key]
                row = dict(dataset=name, item=i, split=a.split, rate=rate, cluster_bits=b, width=k, n_layers=n_layers,
                           d_in=d_in, lr_setting=lr_set, params=n_params,
                           tag=a.tag, passes=a.passes, pass_decay=a.pass_decay,
                           lr=lr, target_bits_field=target, bits=bits, points=int(vol.size), n_fields=len(vols),
                           bpp=bits / (vol.size * len(vols)), fields=rows,
                           mean_relL1=float(np.mean([100 * r["abs_err"] / r["abs_true"] for r in rows])),
                           timing=dict(T, encode=T["train"] + T["compress"]),
                           meta=dict(gpu=IB.gpu_name(), host=socket.gethostname(), job=os.environ.get("SLURM_JOB_ID"),
                                     created=time.strftime("%Y-%m-%dT%H:%M:%S"), neurcomp="c10f324"))
                IB.append_jsonl(f_out, row)
                IB.log(f"[neurcomp] {name} item {i} {rate} {n_layers}L b{b} w{k} lr {lr:g}: {row['mean_relL1']:.3f}% at "
                       f"{row['bpp']:.3f} "
                       f"bits/pt (train {T['train']:.0f} s, k-means {T['compress']:.0f} s)")


if __name__ == "__main__":
    main()
