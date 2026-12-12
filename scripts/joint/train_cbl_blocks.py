#!/usr/bin/env python
"""Fine-tune a joint field checkpoint on the dry 3D convective boundary layer with larger 3D grid blocks (25 Oct 2026):
can 4^3-cell blocks (a 32^3 token grid per field on the 128^3 data, 89x fewer bits than float32) represent the CBL
accurately once trained for them? (zero-shot: scripts/joint/cbl_patch_test.py)

Data: lab-data synthetic/ATM-CBL_3D_dry.nc (PyCLES, Sullivan & Patton 2011; 10,000 samples x 25 times, u / v / w /
temperature on 128^3). --n-snap random (sample < --train-below, time in --times) snapshots are copied ONCE to node-local
disk (--local, a float32 memmap); the test samples of cbl_patch_test.py (9990 / 9993 / 9996) and the validation
samples (>= --train-below) are never trained on. Values z-scored per field with cbl_patch_test.py's statistics (same
snapshots), so its eval reads the fine-tuned model in the same units.
Model: what phase B trains (tokenizer encoder + heads, encoder context, context decoder; the local decoder stays
frozen), the joint trainer's loss (train_joint.micro_batch_loss, phase B: context-decoder L1 on the scored cells +
aux + VQ commitment). Windows: windows.grid3d_builder crops of --crop blocks with a --rim-block rim (exact scored
leaves for 2 encoder hops), --windows-per-step per step (random snapshot, field and origin). AdamW, warm-up then cosine.
Validation every --val-every steps: whole-domain decode of --val snapshots, relative L1 and anomaly relative L1.
Opt-in (26 Oct 2026, public-data fine-tune): --data reads another file of the same layout (the public GenCFD Zenodo
trajectories = members 0-9), --train-samples stages every (sample, time in --times) of the listed samples instead of
--n-snap random ones below --train-below, --keep-best also saves ckpt_best.pt at the lowest validation anomaly error
(mean over fields), --max-minutes ends training early (ckpt_final.pt then holds the step reached).

Opt-in (7 Nov 2026, Table 1's CBL row): --frame-grid F lays the leaves out with dx = 1/F instead of the domain's 1/G
(cbl_frame.py's leaf-size frame; F = 64 gives 2^3 leaves the training h = 1/64, as the paper's zero-shot 2^3 numbers).
Ariadne reads positions only relative to h, so a training crop is built by an F^3 builder on a block-aligned F^3
sub-cube that contains it (crop origins uniform over the whole G^3 grid), and validation decodes the whole G^3 domain
with volume_geometry(dx = 1/F). Without the flag nothing changes.

  python scripts/joint/train_cbl_blocks.py --out $AE/Ariadne_cbl_b4 --local $TMPDIR/cbl.npy
"""
from __future__ import annotations

import argparse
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
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
DATA = "/path/to/raw_data/synthetic/ATM-CBL_3D_dry.nc"
FIELDS = ["u", "v", "w", "temperature"]


def load_module(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def stats(f, stat_samples, times):
    """cbl_patch_test.py's z-score statistics (the same snapshots)."""
    mu, sd = {}, {}
    for fld in FIELDS:
        xs = np.stack([np.asarray(f[fld][s, t], np.float64) for s in stat_samples for t in times])
        mu[fld], sd[fld] = float(xs.mean()), float(xs.std())
    return mu, sd


def stage(f, path, n_snap, train_below, times, mu, sd, seed, samples=None):
    """n_snap random (sample, time) snapshots, z-scored, -> float32 memmap (n_snap, 4, G, G, G) on node-local disk.
    samples (opt-in): every (sample, time) of these samples instead (a random n_snap of them if there are more)."""
    rng = np.random.default_rng(seed)
    if samples is not None:
        pick = [(int(s), int(t)) for s in samples for t in times]
        if n_snap < len(pick):
            pick = [pick[i] for i in sorted(rng.choice(len(pick), n_snap, replace=False))]
        n_snap = len(pick)
    else:
        pick = sorted({(int(rng.integers(train_below)), int(rng.choice(times))) for _ in range(4 * n_snap)})
        pick = [pick[i] for i in sorted(rng.choice(len(pick), n_snap, replace=False))]
    G = f["u"].shape[2]
    mm = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(n_snap, len(FIELDS), G, G, G))
    t0 = time.time()
    for k, (s, t) in enumerate(pick):
        for j, fld in enumerate(FIELDS):
            mm[k, j] = (np.asarray(f[fld][s, t], np.float64) - mu[fld]) / sd[fld]
        if (k + 1) % 200 == 0:
            say(f"staged {k + 1}/{n_snap} snapshots ({time.time() - t0:.0f} s)")
    mm.flush()
    return pick


class Windows(torch.utils.data.IterableDataset):
    """Endless micro-batches of `per` random crops (snapshot, field, origin) from the staged memmap."""

    def __init__(self, path, p, crop, rim, per, seed, frame=None):
        super().__init__()
        self.path, self.p, self.crop, self.rim, self.per, self.seed = path, p, crop, rim, per, seed
        self.frame = frame

    def __iter__(self):
        from ariadne.joint.windows import KNN, OVERLAP, collate_windows, grid3d_builder
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.seed, wi.id if wi else 0])
        mm = np.load(self.path, mmap_mode="r")
        G = mm.shape[2]
        F = self.frame or G
        bld = grid3d_builder((F, F, F), self.p, crop=self.crop, rim=self.rim, overlap=OVERLAP, knn=KNN, enc_hops=2)
        nG, nF = G // self.p, F // self.p                          # blocks per side: grid, frame sub-cube
        while True:
            ws = []
            for _ in range(self.per):
                k, j = int(rng.integers(len(mm))), int(rng.integers(len(FIELDS)))
                if F == G:
                    w = bld.window(np.asarray(mm[k, j]), dict(ds="cbl3d", field=FIELDS[j]), rng=rng)
                else:                                              # opt-in frame: crop inside an F^3 sub-cube
                    O = rng.integers(0, nG - self.crop + 1, size=3)            # crop origin in the G^3 grid (blocks)
                    S = np.minimum(O, nG - nF)                                 # sub-cube origin (blocks)
                    a0 = S * self.p
                    sub = np.asarray(mm[k, j, a0[0]:a0[0] + F, a0[1]:a0[1] + F, a0[2]:a0[2] + F])
                    w = bld.window(sub, dict(ds="cbl3d", field=FIELDS[j], frame=F), origin=O - S)
                ws.append(w)
            yield collate_windows(ws)


@torch.no_grad()
def validate(model, dev, f, snaps, p, mu, sd, frame=None):
    from ariadne.joint.mixture import prepare
    from ariadne.joint.windows import KNN, OVERLAP, collate_windows, grid3d_builder
    from ariadne.model.mixed_precision import precision_mode
    was = model.training
    model.eval()
    G = f["u"].shape[2]
    if frame and frame != G:                  # opt-in frame: whole domain, leaves with dx = 1/frame (cbl_frame.py)
        from ariadne.dataloader.region_patches_3d import volume_geometry
        from ariadne.joint.windows import Grid3DBuilder
        bld = Grid3DBuilder((G, G, G), p, crop=G, rim=0, overlap=OVERLAP, knn=KNN, enc_hops=0)
        bld.gl, bld.geo = volume_geometry((G, G, G), p, 1.0 / frame, OVERLAP, KNN)
    else:
        bld = grid3d_builder((G, G, G), p, crop=G, rim=0, overlap=OVERLAP, knn=KNN, enc_hops=0)
    out = {fld: [] for fld in FIELDS}
    for s, t in snaps:
        for fld in FIELDS:
            x = np.asarray(f[fld][s, t], np.float64)
            w = bld.window(((x - mu[fld]) / sd[fld]).astype(np.float32), dict(ds="cbl3d", field=fld))
            b = prepare(collate_windows([w]), dev)
            with precision_mode("bf16", dev):
                y, _ = model.reconstruct(b, chunk=1 << 18)
            q = bld.gl.carve[w["q_leaf"], w["q_slot"]]
            xt = x.ravel()[q]
            xp = mu[fld] + sd[fld] * y.double().cpu().numpy()
            out[fld].append((float(100 * np.abs(xp - xt).sum() / np.abs(xt).sum()),
                             float(100 * np.abs(xp - xt).sum() / np.abs(xt - xt.mean()).sum())))
    model.train(was)
    return {fld: dict(relL1=float(np.mean([v[0] for v in r])), anomaly=float(np.mean([v[1] for v in r])))
            for fld, r in out.items()}


def main():
    import h5py
    from ariadne.joint.mixture import prepare
    from ariadne.joint.model import build_from_checkpoint
    from ariadne.model.mixed_precision import autocast as mp_autocast
    TJ = load_module("train_joint", HERE / "train_joint.py")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", default="/path/to/work/ariadne/AE/Ariadne_v2q_F_vq8192/ckpt_final.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--local", default=os.path.join(os.environ.get("TMPDIR", "/tmp"), "cbl.npy"))
    ap.add_argument("--block", type=int, default=4, help="3D grid block edge in cells")
    ap.add_argument("--crop", type=int, default=16, help="training crop edge in blocks")
    ap.add_argument("--rim", type=int, default=3, help="crop rim in blocks (not scored)")
    ap.add_argument("--windows-per-step", type=int, default=2)
    ap.add_argument("--n-snap", type=int, default=1200, help="training snapshots staged")
    ap.add_argument("--train-below", type=int, default=9000, help="training samples: indices below this")
    ap.add_argument("--times", default="6,8,10,12,14,16,18,20,22,24", help="time indices drawn for training")
    ap.add_argument("--stat-samples", default="100,2000,4000,6000,8000", help="as cbl_patch_test.py")
    ap.add_argument("--stat-times", default="12,24", help="as cbl_patch_test.py")
    ap.add_argument("--val", default="9100:12,9100:24,9400:12,9400:24", help="validation snapshots sample:time")
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--lr-tok", type=float, default=1e-4)
    ap.add_argument("--lr-dec", type=float, default=1.25e-4)
    ap.add_argument("--lr-ctx", type=float, default=2.5e-5)
    ap.add_argument("--aux-weight", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default=DATA, help="netCDF of the same layout (opt-in; default the lab copy)")
    ap.add_argument("--train-samples", default=None,
                    help="opt-in: comma list of training samples (every time in --times); overrides --train-below")
    ap.add_argument("--keep-best", action="store_true", help="also save ckpt_best.pt at the best validation")
    ap.add_argument("--max-minutes", type=float, default=None, help="end training after this many minutes")
    ap.add_argument("--frame-grid", type=int, default=None,
                    help="opt-in: leaves laid out with dx = 1/F (64: 2^3 leaves get the training h = 1/64)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(a.seed)
    f = h5py.File(a.data, "r")
    mu, sd = stats(f, [int(x) for x in a.stat_samples.split(",")], [int(x) for x in a.stat_times.split(",")])
    say("stats", {k: (round(mu[k], 4), round(sd[k], 4)) for k in FIELDS})
    t0 = time.time()
    pick = stage(f, a.local, a.n_snap, a.train_below, [int(x) for x in a.times.split(",")], mu, sd, a.seed,
                 samples=[int(x) for x in a.train_samples.split(",")] if a.train_samples else None)
    say(f"staged {len(pick)} snapshots to {a.local} in {time.time() - t0:.0f} s")
    ck0 = torch.load(a.init, map_location="cpu", weights_only=False)
    model = build_from_checkpoint(ck0, dev)
    model.train()
    groups = model.param_groups()
    lr = dict(tok=a.lr_tok, tok_dec=0.0, dec=a.lr_dec, enc_ctx=a.lr_ctx)
    opt = torch.optim.AdamW([{"params": groups[g], "lr": 0.0, "name": g} for g in lr], weight_decay=0.01)
    trainable = [p for p in model.parameters() if p.requires_grad]
    cfg = dict(ck0["config"], cbl=dict(args=vars(a), mu=mu, sd=sd, snapshots=pick, init=a.init,
                                       note="CBL fine-tune with 3D grid blocks of --block cells (train_cbl_blocks.py)"))
    (out / "config.json").write_text(json.dumps(dict(args=vars(a), mu=mu, sd=sd, init=a.init, n_snap=len(pick)), indent=1))
    loader = iter(torch.utils.data.DataLoader(Windows(a.local, a.block, a.crop, a.rim, a.windows_per_step, a.seed,
                                                      frame=a.frame_grid),
                                              batch_size=None, num_workers=a.workers, persistent_workers=True,
                                              prefetch_factor=4))
    val = [tuple(int(v) for v in s.split(":")) for s in a.val.split(",")]
    jl = open(out / "metrics.jsonl", "a")
    best = dict(score=float("inf"), step=None)

    def save(path, step):
        torch.save(dict(model=model.state_dict(), step=step, phase=model.phase, config=cfg,
                        saved=time.strftime("%Y-%m-%dT%H:%M:%S")), path)

    def run_val(step):
        tv = time.time()
        r = validate(model, dev, f, val, a.block, mu, sd, frame=a.frame_grid)
        say(f"[val {step:6d}] " + " | ".join(f"{k} {v['relL1']:.3f}% (anomaly {v['anomaly']:.2f}%)" for k, v in r.items())
            + f" ({time.time() - tv:.0f} s)")
        jl.write(json.dumps(dict(kind="val", step=step, **r)) + "\n"); jl.flush()
        score = float(np.mean([v["anomaly"] for v in r.values()]))
        if a.keep_best and step > 0 and score < best["score"]:
            best.update(score=score, step=step)
            save(out / "ckpt_best.pt", step)
            say(f"[val {step:6d}] best so far (mean anomaly {score:.3f}%): ckpt_best.pt")

    run_val(0)
    t_log, wait, acc = time.time(), 0.0, []
    t_train, last = time.time(), 0
    for step in range(a.steps):
        if a.max_minutes and (time.time() - t_train) / 60 > a.max_minutes:
            say(f"--max-minutes {a.max_minutes} reached after {step} steps: stopping")
            if last % a.val_every:
                run_val(last)
                save(out / "ckpt_last.pt", last)
            break
        fac = (step + 1) / a.warmup if step < a.warmup else 0.5 * (1 + math.cos(math.pi * (step - a.warmup) /
                                                                                  max(1, a.steps - a.warmup)))
        for g in opt.param_groups:
            g["lr"] = lr[g["name"]] * fac
        tw = time.time()
        b = prepare(next(loader), dev)
        wait += time.time() - tw
        with mp_autocast("bf16", dev):
            loss, d = TJ.micro_batch_loss(model, b, "B", a.aux_weight)
        if not math.isfinite(float(loss)):
            raise SystemExit(f"non-finite loss at step {step}")
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(trainable, a.clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        acc.append((float(d["l_w"].mean()), float(d["a_w"].mean()), float(gn)))
        s = last = step + 1
        if s % a.log_every == 0 or s == 1:
            el = time.time() - t_log
            m = np.mean(acc, 0)
            say(f"[step {s:6d}] loss {m[0]:.5f} aux {m[1]:.4f} gn {m[2]:.3f} | lr x{fac:.3f} | "
                f"{(a.log_every if s > 1 else 1) / el:.2f} it/s | wait {100 * wait / el:.0f}% | peak "
                f"{(torch.cuda.max_memory_allocated() if dev.type == 'cuda' else 0) / 2 ** 30:.1f} GB")
            jl.write(json.dumps(dict(kind="train", step=s, loss=m[0], aux=m[1], gn=m[2])) + "\n"); jl.flush()
            t_log, wait, acc = time.time(), 0.0, []
        if s % a.val_every == 0 or s == a.steps:
            run_val(s)
            save(out / "ckpt_last.pt", s)
    save(out / "ckpt_final.pt", last)
    if best["step"] is not None:
        (out / "best.json").write_text(json.dumps(best))
    say(f"done -> {out / 'ckpt_final.pt'} (step {last})")
    jl.close()
    os._exit(0)


if __name__ == "__main__":
    main()
