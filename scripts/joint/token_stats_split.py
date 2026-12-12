#!/usr/bin/env python
"""Which part of Ariadne's token carries a patch's level and scale? (review of 8 Nov 2026, Sec. 3.1)

The method says the patch mean mu_P goes into the amplitude level and the log standard deviation log sigma_P into the
morphology code, but the statistics heads of the decoder read the whole token z_P = [e_k, a_P]. Two measurements per
dataset, on the encoder's tokens of evenly spaced test items (every field, the standard evaluation's leaves):

  encoder side   cross-fitted R^2 of mu_P and of log sigma_P given the amplitude level alone and given the morphology
                 code alone: the leaves of half of the items fit one mean per level / code (unseen ones: the half's
                 global mean), the other half is predicted, and the two halves swap; R^2 = 1 - SSE / SSE(global mean).
  decoder side   total-effect (Sobol) indices of the statistics heads m0, s0 = MLP(z_P) (Jansen's estimator): the
                 amplitude part of z replaced by that of a random leaf of the same dataset (the morphology kept), and
                 vice versa; S_T = mean((f(z) - f(z'))^2) / (2 Var f). S_T(amplitude -> m0) near 1 and S_T(code -> m0)
                 near 0 would mean that m0 reads the amplitude alone.

Leaves with fewer than two points (sigma = eps) are left out of the log sigma statistics. Nothing is trained or changed.

  compute (GPU): python scripts/joint/token_stats_split.py compute --datasets all --max-items 8 --out <dir>
  report       : python scripts/joint/token_stats_split.py report --out <dir>   -> <dir>/summary.json, table.md
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_module(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def select(n_all, max_items):
    """eval_joint.py --max-items: evenly spaced test items."""
    if max_items and max_items < n_all:
        return np.unique(np.linspace(0, n_all - 1, max_items).round().astype(int)).tolist()
    return list(range(n_all))


def compute(a):
    import torch
    from ariadne.joint.format import JointDataset, default_root
    from ariadne.joint.mixture import prepare
    from ariadne.joint.model import build_from_checkpoint
    from ariadne.joint.pou_cache import PouCache
    from ariadne.joint.registry import load_registry
    from ariadne.joint.transforms import FieldCodec
    from ariadne.joint.windows import OVERLAP, collate_windows
    from ariadne.model.mixed_precision import precision_mode
    EJ = load_module("eval_joint", HERE / "eval_joint.py")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = build_from_checkpoint(ck, dev)
    model.eval()
    precision = cfg.get("precision", {}).get("precision", "bf16") if dev.type == "cuda" else "fp32"
    nm = int(model.tok.nm)

    class Ev(EJ.Evaluator):
        """Encodes only: records every leaf's token and statistics; the predictions are zeros (not scored)."""
        rec, cur = None, None

        def run(self, windows, collect_tokens=True, agree_key=None):
            preds, toks = [], []
            L = len(windows[0]["leaf_logh"])
            per = max(1, self.max_batch_leaves // max(L, 1))
            for i in range(0, len(windows), per):
                b = prepare(collate_windows(windows[i:i + per]), self.dev)
                with torch.no_grad(), precision_mode(self._mode(), self.dev):
                    tk = self.model.tokens(b, use_ctx=(self.model.phase == "B"))
                n_leaf = int(tk["z"].shape[0])
                cnt = b["leaf_mask"].reshape(n_leaf, -1).sum(1)
                self.rec.append(dict(
                    z=tk["z"].float().cpu().numpy(), mean=tk["mean"].float().reshape(n_leaf).cpu().numpy(),
                    logstd=tk["logstd"].float().reshape(n_leaf).cpu().numpy(),
                    mi=tk["morph_idx"].reshape(n_leaf).cpu().numpy(), ai=tk["amp_idx"].reshape(n_leaf).cpu().numpy(),
                    n=cnt.cpu().numpy(), item=np.full(n_leaf, self.cur, np.int64)))
                qw, lw = b["q_win"], b["leaf_win"]
                for w in range(int(b["n_win"])):
                    preds.append(np.zeros(int((qw == w).sum())))
                    toks.append((tk["morph_idx"][lw == w].cpu().numpy(), tk["amp_idx"][lw == w].cpu().numpy()))
            return preds, toks

    ev = Ev(model, dev, precision, n_max=a.n_max)
    reg = load_registry()
    root = a.joint_root or str(default_root())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(0)
    for name in reg.names(a.datasets):
        f = out / f"{name}.npz"
        if f.exists():
            log(f"{name}: done")
            continue
        e = reg[name]
        ds = JointDataset(name, root=root)
        codec = (FieldCodec.from_record(cfg["transforms"][name]) if name in cfg.get("transforms", {})
                 else FieldCodec.from_dataset(ds))
        pou = PouCache(ds, overlap=OVERLAP, strict=True) if ds.kind == "points" else None
        items = select(ds.n_items("test"), a.max_items)
        ev.rec, ev.codec = [], codec
        acc = EJ.Acc(ds.fields, ds.static_fields or [], caps=ev.caps)
        static = set()
        t0 = time.time()
        for i in items:
            ev.cur = int(i)
            if ds.kind == "grid":
                ev.eval_grid_item(ds, codec, "test", int(i), acc, static, e["type"])
            else:
                ev.eval_point_item(ds, codec, pou, "test", int(i), acc, n_max=a.n_max)
        R = {k: np.concatenate([r[k] for r in ev.rec]) for k in ev.rec[0]}
        z = torch.from_numpy(R["z"]).to(dev)
        L = z.shape[0]
        pa = torch.randperm(L, generator=g).to(dev)
        pk = torch.randperm(L, generator=g).to(dev)
        z_a = torch.cat([z[:, :nm], z[pa, nm:]], 1)               # amplitude of a random leaf, morphology kept
        z_k = torch.cat([z[pk, :nm], z[:, nm:]], 1)               # morphology of a random leaf, amplitude kept
        with torch.no_grad():
            for key, zz in (("", z), ("_a", z_a), ("_k", z_k)):
                m0, s0 = model.stat_heads(zz)
                R["m0" + key], R["s0" + key] = m0.float().cpu().numpy(), s0.float().cpu().numpy()
        R.pop("z")
        np.savez_compressed(f, **R, dataset=name, type=e["type"], role=e["role"], items=np.asarray(items))
        log(f"{name} ({e['type']}): {len(items)} items, {L} leaves in {time.time() - t0:.0f} s")


def r2_given(y, grp, item):
    """Cross-fitted R^2 of y given the group label (two halves by item rank)."""
    u = np.unique(item)
    half = np.isin(item, u[::2])
    sse = sst = 0.0
    for fit, ev in ((half, ~half), (~half, half)):
        if not ev.any() or not fit.any():
            continue
        mu = float(y[fit].mean())
        keys, inv = np.unique(grp[fit], return_inverse=True)
        s = np.bincount(inv, weights=y[fit]); c = np.bincount(inv)
        table = dict(zip(keys.tolist(), (s / c).tolist()))
        pred = np.asarray([table.get(k, mu) for k in grp[ev].tolist()])
        sse += float(((y[ev] - pred) ** 2).sum())
        sst += float(((y[ev] - mu) ** 2).sum())
    return 1.0 - sse / sst if sst > 0 else float("nan")


def total_effect(f, f_swap):
    v = float(f.var())
    return float(((f - f_swap) ** 2).mean() / (2 * v)) if v > 0 else float("nan")


def report(a):
    out = Path(a.out)
    rows = []
    for f in sorted(out.glob("*.npz")):
        z = np.load(f, allow_pickle=True)
        ok = z["n"] >= 2
        r = dict(dataset=str(z["dataset"]), type=str(z["type"]), role=str(z["role"]), leaves=int(len(z["n"])),
                 r2_mean_amp=r2_given(z["mean"], z["ai"], z["item"]),
                 r2_mean_code=r2_given(z["mean"], z["mi"], z["item"]),
                 r2_logstd_amp=r2_given(z["logstd"][ok], z["ai"][ok], z["item"][ok]),
                 r2_logstd_code=r2_given(z["logstd"][ok], z["mi"][ok], z["item"][ok]),
                 st_m0_amp=total_effect(z["m0"], z["m0_a"]), st_m0_code=total_effect(z["m0"], z["m0_k"]),
                 st_s0_amp=total_effect(z["s0"][ok], z["s0_a"][ok]),
                 st_s0_code=total_effect(z["s0"][ok], z["s0_k"][ok]),
                 corr_m0_mean=float(np.corrcoef(z["m0"], z["mean"])[0, 1]),
                 corr_s0_logstd=float(np.corrcoef(z["s0"][ok], z["logstd"][ok])[0, 1]))
        rows.append(r)
    keys = [k for k in rows[0] if k.startswith(("r2_", "st_", "corr_"))]
    med = {k: float(np.median([r[k] for r in rows])) for k in keys}
    rng = {k: [float(np.min([r[k] for r in rows])), float(np.max([r[k] for r in rows]))] for k in keys}
    (out / "summary.json").write_text(json.dumps(dict(rows=rows, median=med, range=rng), indent=1))
    hdr = ["dataset", "type", "leaves"] + keys
    lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for r in rows:
        lines.append("| " + " | ".join([r["dataset"], r["type"], str(r["leaves"])] + [f"{r[k]:.3f}" for k in keys])
                     + " |")
    lines.append("| median | | | " + " | ".join(f"{med[k]:.3f}" for k in keys) + " |")
    (out / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["compute", "report"])
    ap.add_argument("--ckpt", default="/path/to/work/ariadne/AE/Ariadne_public_fields_geo/ckpt_final.pt")
    ap.add_argument("--datasets", default="all")
    ap.add_argument("--max-items", type=int, default=8)
    ap.add_argument("--n-max", type=int, default=32)
    ap.add_argument("--joint-root", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    compute(a) if a.mode == "compute" else report(a)


if __name__ == "__main__":
    main()
