#!/usr/bin/env python
"""The report's CNN baselines at MATCHED tokens, bits and training data, on all 24 datasets (13 Oct 2026).

Replaces the two earlier CNN comparisons (the 64-item table with mixed routes, and grid_route_matched.py) by one rule:
  CNNs   the native 2D Phaedra (p2d) and conv Phaedra 2x / 4x (conv2x, conv4x), each fine-tuned on Ariadne's grid
         training data by scripts/joint/finetune_cnn.py (best validation checkpoint, EMA weights); 23.08 bits per
         token (morph FSQ 8,640 codes + amplitude 1,024) against Ariadne's 23.00.
  values both tokenizers see Ariadne's transformed values y (its FieldCodec: per-field affine + asinh where Ariadne
         uses it); errors are computed after the inverse, in physical units, on every point of every test item.
  tokens equal to Ariadne's on every item:
           2D grids    p2d directly (4x4 pixels per token: 1,024 at 128^2)
           3D grids    conv2x directly (2^3 voxels per token: 32,768 at 64^3, 4,096 at 32^3)
           2D meshes   one grid over the bounding box with 16 L pixels (L = Ariadne's tokens of the item, n_max 32),
                       sides multiples of 4 at the box's aspect, cut into near-equal tiles of at most 128^2 (the size
                       p2d was trained at); field interpolated linearly on a Delaunay triangulation of the nodes
                       (nearest outside the hull), reconstruction bilinearly back to the nodes
           surfaces /  a voxel grid over the bounding box with 8 L voxels (conv2x) or 64 L (conv4x), filled by inverse-
           volumes     distance weighting of the 8 nearest points, reconstruction trilinearly back; conv2x or conv4x
                       chosen per data type on validation (geometric mean over the type's training datasets)
         Every interpolated route also records its interpolation-only floor (the same round trip without the CNN).
  metrics eval_joint.Acc: rel-L1 / rel-L2 pooled per field over items and points, mean over dynamic fields; LSD on grids.

  python scripts/joint/cnn_matched_eval.py run --dataset cone2d --split test --joint-root $JOINT_LOCAL \
      --out renders/cnn_matched [--max-items 32]
  python scripts/joint/cnn_matched_eval.py select --out renders/cnn_matched       # val -> conv2x / conv4x per type

Public-data redo (26 Oct 2026, opt-in flags; defaults unchanged): --ft-pattern points at the public CNNs
($AE/CNN_pub_{m}/best.pt), --ariadne-config at the final Ariadne run's config.json (FieldCodec records) and, for
select, --ariadne-eval at its full test-set evaluation. A checkpoint trained from scratch (init 'scratch') is loaded into
the bare architecture, so no base weights are read.
  python scripts/joint/cnn_matched_eval.py run --dataset airfrans --split test --joint-root $JOINT_LOCAL \
      --out renders/cnn_matched_public --ft-pattern $AE/CNN_pub_{m}/best.pt \
      --ariadne-config $AE/Ariadne_public_fields_geo/config.json
  python scripts/joint/cnn_matched_eval.py select --out renders/cnn_matched_public \
      --ariadne-eval renders/joint_eval_public/Ariadne_public_fields_geo
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

AE = Path("/path/to/work/ariadne/AE")
FT = {"p2d": AE / "CNN_ft_p2d" / "best.pt", "conv2x": AE / "CNN_ft_conv2x" / "best.pt",
      "conv4x": AE / "CNN_ft_conv4x" / "best.pt"}
DOWN = {"conv2x": 2, "conv4x": 4}
BITS = math.log2(8640) + math.log2(1024)
ARIADNE_EVAL = REPO / "renders" / "joint_eval_Ariadne_v2q_F_vq8192"
TILE = 128


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


GR = None


def gr():
    global GR
    if GR is None:
        GR = load_module("grid_route_matched", REPO / "scripts" / "joint" / "grid_route_matched.py")
    return GR


class CNNs:
    """The fine-tuned CNNs (EMA weights), loaded lazily; recon(name, y (B, *grid)) -> (B, *grid) in y space."""

    def __init__(self, dev, ft=FT):
        self.dev, self.ft, self.m = dev, ft, {}

    def get(self, name):
        if name not in self.m:
            ck = torch.load(self.ft[name], map_location="cpu", weights_only=False)
            if ck.get("init") == "scratch":                  # the bare architecture: no base weights are read
                FTM = load_module("finetune_cnn", REPO / "scripts" / "joint" / "finetune_cnn.py")
                model = FTM.build_scratch(name, self.dev)
            elif name == "p2d":
                P = load_module("phaedra2d_baseline", REPO / "scripts" / "phaedra2d_baseline.py")
                model = P.load_phaedra2d(self.dev).model
            else:
                key = {"conv2x": "conv2x_ceu", "conv4x": "conv4x_ceu"}[name]
                _, model = gr().Models(self.dev).conv(key)
            model.load_state_dict(ck["model"])
            model.eval()
            log(f"[cnn] {name}: fine-tuned weights {self.ft[name]} (init {ck.get('init', 'base')}, step {ck['step']}, "
                f"val geo {ck['geo']:.4f})")
            self.m[name] = dict(model=model, step=int(ck["step"]), path=str(self.ft[name]), init=ck.get("init", "base"))
        return self.m[name]["model"]

    @torch.no_grad()
    def recon(self, name, y, bs=None):
        model = self.get(name)
        y = np.asarray(y, np.float32)
        bs = bs or (16 if y.ndim == 3 else 2)
        out = []
        for i in range(0, len(y), bs):
            x = torch.from_numpy(np.ascontiguousarray(y[i:i + bs]))[:, None].to(self.dev)
            with torch.autocast("cuda", torch.bfloat16, enabled=self.dev.type == "cuda"):
                r = model(x)[0]
            out.append(r.float().cpu().numpy()[:, 0])
        return np.concatenate(out).astype(np.float64)


def mesh_grid_shape(L, ax, ay):
    """(nx, ny) multiples of 4 with nx * ny / 16 as close as possible to L at the aspect ax / ay."""
    A = 16.0 * L
    r = max(ax, 1e-12) / max(ay, 1e-12)
    best = None
    ny0 = math.sqrt(A / r)
    for ny in range(max(4, 4 * int(ny0 / 4) - 8), 4 * int(ny0 / 4) + 12, 4):
        nx = max(4, 4 * round(A / ny / 4))
        score = 4.0 * abs(math.log(nx * ny / A)) + abs(math.log((nx / ny) / r))
        if best is None or score < best[0]:
            best = (score, nx, ny)
    return best[1], best[2]


def tile_cuts(n):
    """Cut n (a multiple of 4) into ceil(n / TILE) near-equal pieces, each a multiple of 4 and <= TILE."""
    k = -(-n // TILE)
    u = n // 4
    base, rem = divmod(u, k)
    sizes = [4 * (base + (1 if j < rem else 0)) for j in range(k)]
    return np.concatenate([[0], np.cumsum(sizes)])


def p2d_tiled(cnn, Y):
    """Y (nx, ny, C) in y space -> reconstruction, each tile (<= 128^2) tokenized on its own."""
    nx, ny, C = Y.shape
    cx, cy = tile_cuts(nx), tile_cuts(ny)
    R = np.empty_like(Y, dtype=np.float64)
    groups = {}
    for a in range(len(cx) - 1):
        for b in range(len(cy) - 1):
            sl = (slice(cx[a], cx[a + 1]), slice(cy[b], cy[b + 1]))
            groups.setdefault((cx[a + 1] - cx[a], cy[b + 1] - cy[b]), []).append(sl)
    for shp, sls in groups.items():                       # batch tiles of one shape
        stack = np.stack([Y[sl][..., c] for sl in sls for c in range(C)])
        rec = cnn.recon("p2d", stack)
        k = 0
        for sl in sls:
            for c in range(C):
                R[sl + (c,)] = rec[k]
                k += 1
    return R


def ariadne_codec(name, ds, config=None):
    from ariadne.joint.transforms import FieldCodec
    cfg = json.loads(Path(config or AE / "Ariadne_v2q_F_vq8192" / "config.json").read_text())
    rec = cfg.get("transforms", {}).get(name)
    return FieldCodec.from_record(rec) if rec else FieldCodec.from_dataset(ds)


def run_dataset(args):
    from ariadne.joint.format import JointDataset
    from ariadne.joint.registry import load_registry
    EJ = load_module("eval_joint", REPO / "scripts" / "joint" / "eval_joint.py")
    G = gr()
    reg = load_registry()
    e = reg[args.dataset]
    typ, name, split = e["type"], args.dataset, args.split
    ds = JointDataset(name, root=args.joint_root)
    codec = ariadne_codec(name, ds, args.ariadne_config)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ft = {m: Path(args.ft_pattern.format(m=m)) for m in FT} if args.ft_pattern else FT
    cnn = CNNs(dev, ft)
    n_all = ds.n_items(split)
    items = G.evenly_spaced(n_all, args.max_items)
    if args.exclude_items:                    # opt-in (rubber stress filter, 3 Dec 2026): drop listed items
        drop = {int(x) for x in args.exclude_items.split(",") if x.strip()}
        items = [i for i in items if i not in drop]
    fields = list(ds.fields)
    if typ == "grid2d":
        keys = ["p2d"]
    elif typ == "grid3d":
        keys = ["conv2x"]
    elif typ == "mesh2d":
        keys = ["p2d", "interp"]
    else:
        keys = ["conv2x", "conv4x", "interp", "interp_4x"]
    accs = {k: EJ.Acc(fields, [], caps=(8640, 1024)) for k in keys}
    tok = {k: [] for k in keys}
    cache = OrderedDict()
    log(f"[cnn] {name} ({typ}, {e['role']}) {split}: {len(items)} of {n_all} items; routes {keys}")
    t0 = time.time()
    for n_done, i in enumerate(items):
        it = ds.item(split, i)
        x, valid = it["values"], np.asarray(it["valid"], bool)
        fi = [k for k in range(len(fields)) if valid[k]]
        if not fi:
            continue
        fl = [fields[k] for k in fi]
        recs, tokens = {}, {}
        if ds.kind == "grid":
            xg = np.stack([np.asarray(x[k], np.float64) for k in fi])                 # (C, *grid) physical
            y = np.stack([codec.forward(f, xg[j], np.float64) for j, f in enumerate(fl)])
            c = keys[0]
            ry = cnn.recon(c, y)
            recs[c] = np.stack([codec.inverse(f, ry[j]) for j, f in enumerate(fl)])
            tokens[c] = int(np.prod([s // (4 if c == "p2d" else 2) for s in xg.shape[1:]]))
            for j, f in enumerate(fl):
                accs[c].add(f, recs[c][j].ravel(), xg[j].ravel(), time=it["time"], grid=(recs[c][j], xg[j]))
            accs[c].tokens.append(tokens[c]); accs[c].points.append(int(xg[0].size)); accs[c].n_items += 1
            tok[c].append((tokens[c], tokens[c]))
        else:
            g = ds.geometry(split, i)
            pts = np.asarray(g.points, np.float64)
            L = int(len(ds.cache(split, i, 32, 0).count))
            xv = np.stack([np.asarray(x[:, k], np.float64) for k in fi], 1)            # (N, C) physical
            if typ == "mesh2d":
                p2 = pts[:, :2]
                nx, ny = mesh_grid_shape(L, np.ptp(p2[:, 0]), np.ptp(p2[:, 1]))
                key = (int(g.gid), nx, ny)
                if key not in cache:
                    cache[key] = G.Tri2D(p2, nx, ny)
                    while len(cache) > 4:
                        cache.popitem(last=False)
                tr = cache[key]
                Gp = tr.to_grid(xv)                                                     # (nx, ny, C) physical
                Y = np.stack([codec.forward(f, Gp[..., j], np.float64) for j, f in enumerate(fl)], -1)
                RY = p2d_tiled(cnn, Y)
                R = np.stack([codec.inverse(f, RY[..., j]) for j, f in enumerate(fl)], -1)
                recs["p2d"] = G.grid_to_points([tr.xs, tr.ys], R, p2)
                recs["interp"] = G.grid_to_points([tr.xs, tr.ys], Gp, p2)
                tokens["p2d"] = tokens["interp"] = nx * ny // 16
            else:
                ext = pts.max(0) - pts.min(0)
                for c in ("conv2x", "conv4x"):
                    m = DOWN[c]
                    dims = G.voxel_dims(ext, (m ** 3) * L, m)
                    key = (int(g.gid), tuple(dims))
                    if key not in cache:
                        cache[key] = G.IDW3D(pts, dims)
                        while len(cache) > 4:
                            cache.popitem(last=False)
                    idw = cache[key]
                    Gp = idw.to_grid(xv)
                    Y = np.stack([codec.forward(f, Gp[..., j], np.float64) for j, f in enumerate(fl)])   # (C, *dims)
                    RY = cnn.recon(c, Y, bs=1)
                    R = np.stack([codec.inverse(f, RY[j]) for j, f in enumerate(fl)], -1)
                    recs[c] = G.grid_to_points(idw.axes, R, pts)
                    tokens[c] = int(np.prod([d // m for d in dims]))
                    fk = "interp" if m == 2 else "interp_4x"
                    recs[fk] = G.grid_to_points(idw.axes, Gp, pts)
                    tokens[fk] = tokens[c]
            for c in recs:
                for j, f in enumerate(fl):
                    accs[c].add(f, recs[c][:, j], xv[:, j], time=it["time"])
                accs[c].tokens.append(tokens[c]); accs[c].points.append(len(pts)); accs[c].n_items += 1
                tok[c].append((tokens[c], L))
        if (n_done + 1) % 50 == 0 or n_done + 1 == len(items):
            msg = " | ".join(f"{c} {a.summary(typ).get('mean_relL1', float('nan')):.3f}" for c, a in accs.items())
            log(f"   {name} {split}: {n_done + 1}/{len(items)} items ({time.time() - t0:.0f} s) mean rel-L1 % {msg}")
    res = dict(schema="cnn-matched-v1", dataset=name, type=typ, role=e["role"], split=split, n_items=len(items),
               n_split=n_all, items=items if args.max_items else None, bits_per_token=BITS,
               values="Ariadne's FieldCodec (checkpoint records; legacy rule for held-out datasets)",
               ariadne_config=str(args.ariadne_config or AE / "Ariadne_v2q_F_vq8192" / "config.json"),
               cnn={k: dict(path=v["path"], step=v["step"], init=v["init"]) for k, v in cnn.m.items()},
               wall_s=time.time() - t0,
               routes={})
    for c, a in accs.items():
        s = a.summary(typ)
        s.pop("codebook_usage", None)
        r = np.array([t / l for t, l in tok[c]], np.float64) if tok[c] else np.array([np.nan])
        s["tokens_ratio_mean"], s["tokens_ratio_min"], s["tokens_ratio_max"] = (float(r.mean()), float(r.min()),
                                                                                  float(r.max()))
        s["bits_per_token"] = None if c.startswith("interp") else BITS
        res["routes"][c] = s
    out = Path(args.out) / split
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(res, indent=1))
    log(f"[cnn] {name} {split} done in {time.time() - t0:.0f} s -> {out / (name + '.json')}")


def select(args):
    """conv2x vs conv4x per point data type on validation, then the summary rows (test) next to Ariadne."""
    from ariadne.joint.registry import load_registry
    reg = load_registry()
    out = Path(args.out)
    choice = {}
    for typ in ("surface3d", "volume3d"):
        names = [n for n in reg.names("all") if reg[n]["type"] == typ and reg[n]["role"] == "train"]
        gm = {}
        for c in ("conv2x", "conv4x"):
            v = []
            for n in names:
                f = out / "val" / f"{n}.json"
                if f.exists():
                    v.append(json.loads(f.read_text())["routes"][c]["mean_relL1"])
            gm[c] = float(np.exp(np.mean(np.log(v)))) if v else float("nan")
        choice[typ] = dict(route=min(gm, key=gm.get), val_geomean=gm, datasets=names)
    rows = []
    for n in reg.names("all"):
        e = reg[n]
        f = out / "test" / f"{n}.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text())
        typ = e["type"]
        c = {"grid2d": "p2d", "grid3d": "conv2x", "mesh2d": "p2d"}.get(typ) or choice[typ]["route"]
        fl = {"mesh2d": "interp"}.get(typ) or ({"conv2x": "interp", "conv4x": "interp_4x"}.get(c)
                                                if typ in ("surface3d", "volume3d") else None)
        rt = r["routes"][c]
        a = json.loads((Path(args.ariadne_eval or ARIADNE_EVAL) / f"{n}.json").read_text())
        rows.append(dict(dataset=n, type=typ, role=e["role"], route=c, n_items=r["n_items"],
                         relL1=rt["mean_relL1"], relL2=rt.get("mean_relL2"), lsd=rt.get("mean_lsd"),
                         interp_relL1=r["routes"][fl]["mean_relL1"] if fl else None,
                         tokens_ratio=rt["tokens_ratio_mean"], tokens_ratio_min=rt["tokens_ratio_min"],
                         tokens_ratio_max=rt["tokens_ratio_max"],
                         ariadne_relL1=a.get("mean_relL1"), ariadne_relL2=a.get("mean_relL2"),
                         ariadne_lsd=a.get("mean_lsd"), ariadne_tokens=(a.get("tokens_per_field") or {}).get("mean"),
                         cnn_trained_on_dataset=(typ in ("grid2d", "grid3d") and e["role"] == "train")))
    s = dict(choice=choice, rows=rows, ariadne_eval=str(args.ariadne_eval or ARIADNE_EVAL))
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    wins = sum(1 for r in rows if r["ariadne_relL1"] is not None and r["ariadne_relL1"] < r["relL1"])
    log(f"[cnn] summary: {len(rows)} datasets, Ariadne lower rel-L1 on {wins}; choice {json.dumps(choice)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["run", "select"])
    ap.add_argument("--dataset")
    ap.add_argument("--split", default="test")
    ap.add_argument("--joint-root", default=os.environ.get("JOINT_LOCAL"))
    ap.add_argument("--out", default=str(REPO / "renders" / "cnn_matched"))
    ap.add_argument("--max-items", type=int, default=None)
    ap.add_argument("--exclude-items", default="", help="opt-in: comma list of item indices left out (after --max-items)")
    ap.add_argument("--ft-pattern", default=None, help="checkpoint path with {m} for p2d / conv2x / conv4x "
                    "(default: $AE/CNN_ft_{m}/best.pt)")
    ap.add_argument("--ariadne-config", default=None, help="config.json with Ariadne's FieldCodec records (default: "
                    "the run F checkpoint's)")
    ap.add_argument("--ariadne-eval", default=None, help="select: Ariadne's per-dataset test JSONs (default: "
                    "renders/joint_eval_Ariadne_v2q_F_vq8192)")
    args = ap.parse_args()
    if args.mode == "run":
        run_dataset(args)
    else:
        select(args)


if __name__ == "__main__":
    main()
