#!/usr/bin/env python
"""Grid route at MATCHED TOKENS on all 24 joint datasets: interpolate to a 2D / 3D grid whose token count equals
Ariadne's, tokenize with an existing conv Phaedra, interpolate back (BASELINE_DESIGN.md section 7). No training.

Routes (token count per item and field = Ariadne's: n32 leaves of the item's patch cache, or the grid blocks):
  grid2d 128^2   native 2D Phaedra AE_FSQ_4x4 directly (1,024 tokens)                         candidate p2d
  grid3d         conv Phaedra 2x directly at 64^3 (32,768 tokens) / 32^3 (4,096)             conv2x_shear, conv2x_ceu
  mesh2d         points -> T = max(1, round(L / 1024)) tiles of 128^2 over the bounding box (nx x ny chosen for the
                 token count first, square pixels second; node grid as phaedra2d_baseline._scatter_to_grid: linear
                 barycentric, nearest fill outside the hull) -> native 2D Phaedra per tile -> bilinear back      p2d_tiles
  surface3d /    points -> voxel grid over the bounding box with ~8 L voxels (2x models, even sides) or ~64 L voxels
  volume3d       (4x model, sides multiple of 4), filled by inverse-distance weighting of the 8 nearest points
                 -> conv Phaedra -> trilinear back                      conv2x_shear, conv2x_ceu (8 L), conv4x_ceu (64 L)
Every route also records the interpolation-only floor (the same round trip without the tokenizer) under "interp".

Normalisation: as the report's CNN route (ariadne_figures.CNNRunner.item): per field z-score with the dataset's
manifest statistics (riemann2d: CRP_STATS_TOKENIZE), no heavy-tail transform. Metric: eval_joint.Acc (rel-L1 /
rel-L2 pooled per field over items and points in physical units, mean over dynamic fields, LSD on grids), on every
point of every item of the split, f32 shards. Static fields are not evaluated (they are excluded from the means).

  python scripts/joint/grid_route_matched.py run --dataset cone2d --split test --joint-root $JOINT_LOCAL \
      --out renders/grid_route_matched [--max-items 32] [--candidates ...]
  python scripts/joint/grid_route_matched.py select --out renders/grid_route_matched      # val -> per-type choice
Output: <out>/<split>/<dataset>.json (per candidate: the Acc summary + tokens / bits per point; interp floor) and
<out>/<split>/<dataset>_items.npz (per item and field (err, tot) sums per candidate, for any item subset).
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
LIVE_REPO = Path(os.environ.get("ARIADNE_LIVE", "."))
AE = Path("/path/to/work/ariadne/AE")
CONV = {
    "conv2x_shear": dict(config="ariadne/configs/model_ae_phaedra_3d_2x_ieushear.yaml", down=2,
                         ckpt=AE / "Phaedra_IEUShear_2x/checkpoints/ariadne_IEUShear_2x_79750",
                         name="conv Phaedra 2x (IEU shear fine-tune)"),
    "conv2x_ceu": dict(config="ariadne/configs/model_ae_phaedra_3d_2x.yaml", down=2,
                       ckpt=AE / "Phaedra_2x/checkpoints/ariadne_2x_79750", name="conv Phaedra 2x (CurvedRiemann)"),
    "conv4x_ceu": dict(config="ariadne/configs/model_ae_phaedra_3d_4x.yaml", down=4,
                       ckpt=AE / "Phaedra_4x/checkpoints/ariadne_4x_19750", name="conv Phaedra 4x (CurvedRiemann)"),
}
BITS = math.log2(8640) + math.log2(1024)          # morph FSQ [5,4,4,3,3,3,2,2] (8,640 codes) + amplitude 1,024: all routes
CANDIDATES = {"grid2d": ["p2d"], "mesh2d": ["p2d_tiles"], "grid3d": ["conv2x_shear", "conv2x_ceu"],
              "surface3d": ["conv2x_shear", "conv2x_ceu", "conv4x_ceu"],
              "volume3d": ["conv2x_shear", "conv2x_ceu", "conv4x_ceu"]}
N_IDW = 8


def log(*a):
    print(*a, flush=True)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def evenly_spaced(n, k):
    if k is None or k >= n:
        return list(range(n))
    return sorted(set(np.linspace(0, n - 1, k).round().astype(int).tolist()))


# ──────────────────────────────────────────────────────────────────────────────
# geometry helpers
# ──────────────────────────────────────────────────────────────────────────────
def tile_layout(T, ax, ay):
    """(nx, ny) tiles of 128^2 for a target of T tiles over a box ax x ay: token count first, square pixels second."""
    best = None
    for nx in range(1, T + 1):
        for ny in {max(1, math.floor(T / nx)), max(1, math.ceil(T / nx))}:
            score = 4.0 * abs(math.log(nx * ny / T)) + abs(math.log((ax / nx) / max(ay / ny, 1e-300)))
            if best is None or score < best[0]:
                best = (score, nx, ny)
    return best[1], best[2]


def voxel_dims(ext, V, m):
    """Even (multiple of m) voxel counts per axis, near-isotropic voxels, product as close as possible to V."""
    ext = np.maximum(np.asarray(ext, np.float64), 1e-6 * float(np.max(ext)))
    v = (np.prod(ext) / V) ** (1.0 / 3.0)
    best = None
    for _ in range(60):
        n = np.maximum(m, m * np.round(ext / (v * m))).astype(int)
        r = n.prod() / V
        if best is None or abs(math.log(r)) < abs(math.log(best.prod() / V)):
            best = n
        if abs(math.log(r)) < 0.01:
            break
        v *= r ** (1.0 / 3.0)
    return [int(x) for x in best]


class Tri2D:
    """Linear barycentric interpolation of scattered 2D points onto a fixed node grid, nearest fill outside the hull;
    duplicate points merged (values averaged), as phaedra2d_baseline._scatter_to_grid. Weights cached per geometry."""

    def __init__(self, pts, nx_pix, ny_pix):
        from scipy.spatial import Delaunay, cKDTree
        self.uniq, inv = np.unique(pts, axis=0, return_inverse=True)
        self.inv = inv.reshape(-1)
        self.cnt = np.bincount(self.inv, minlength=len(self.uniq)).astype(np.float64)
        lo, hi = pts.min(0), pts.max(0)
        self.xs, self.ys = np.linspace(lo[0], hi[0], nx_pix), np.linspace(lo[1], hi[1], ny_pix)
        X, Y = np.meshgrid(self.xs, self.ys, indexing="ij")
        q = np.stack([X.ravel(), Y.ravel()], 1)
        tri = Delaunay(self.uniq)
        s = tri.find_simplex(q)
        Tm = tri.transform[np.maximum(s, 0)]
        b = np.einsum("nij,nj->ni", Tm[:, :2], q - Tm[:, 2])
        self.w = np.concatenate([b, 1.0 - b.sum(1, keepdims=True)], 1)
        self.v = tri.simplices[np.maximum(s, 0)]
        self.out = np.flatnonzero(s < 0)
        self.near = cKDTree(self.uniq).query(q[self.out])[1] if self.out.size else None
        self.shape = (nx_pix, ny_pix)

    def to_grid(self, vals):
        u = np.stack([np.bincount(self.inv, weights=vals[:, c], minlength=len(self.uniq)) / self.cnt
                      for c in range(vals.shape[1])], 1)
        G = np.einsum("nk,nkc->nc", self.w, u[self.v])
        if self.out.size:
            G[self.out] = u[self.near]
        return G.reshape(*self.shape, -1)


class IDW3D:
    """Inverse-distance weighting (8 nearest points) onto a cell-centred voxel grid over the bounding box."""

    def __init__(self, pts, dims):
        from scipy.spatial import cKDTree
        lo, hi = pts.min(0), pts.max(0)
        ext = np.maximum(hi - lo, 1e-9 * float(np.max(hi - lo)))
        self.axes = [lo[a] + (np.arange(dims[a]) + 0.5) * ext[a] / dims[a] for a in range(3)]
        X, Y, Z = np.meshgrid(*self.axes, indexing="ij")
        q = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
        d, self.idx = cKDTree(pts).query(q, k=N_IDW, workers=-1)
        w = 1.0 / (d + 1e-9 * float(np.max(ext))) ** 2
        self.w = w / w.sum(1, keepdims=True)
        self.dims = tuple(int(x) for x in dims)

    def to_grid(self, vals):
        return np.einsum("nk,nkc->nc", self.w, vals[self.idx]).reshape(*self.dims, -1)


def grid_to_points(axes, G, pts):
    """(Multi)linear interpolation of node / cell values G (*dims, C) at pts, clamped into the axes' range."""
    from scipy.interpolate import RegularGridInterpolator
    p = np.stack([np.clip(pts[:, a], axes[a][0], axes[a][-1]) for a in range(len(axes))], 1)
    out = np.empty((len(pts), G.shape[-1]))
    for c in range(G.shape[-1]):
        out[:, c] = RegularGridInterpolator(tuple(axes), G[..., c], method="linear", bounds_error=False,
                                            fill_value=None)(p)
    return out


# ──────────────────────────────────────────────────────────────────────────────
# models
# ──────────────────────────────────────────────────────────────────────────────
class Models:
    def __init__(self, dev):
        self.dev = dev
        self.P = load_module("phaedra2d_baseline", REPO / "scripts" / "phaedra2d_baseline.py")
        self.EPG = None
        self._p2d, self._conv = None, {}

    def p2d(self):
        if self._p2d is None:
            self._p2d = self.P.load_phaedra2d(self.dev)
        return self._p2d

    def conv(self, key):
        if key not in self._conv:
            if self.EPG is None:
                self.EPG = load_module("eval_patch_gnn_ae", REPO / "scripts" / "eval_patch_gnn_ae.py")
            c = CONV[key]
            self._conv[key] = self.EPG.load_conv(str(REPO / c["config"]), str(c["ckpt"]), self.dev)
            log(f"[route] loaded {c['name']} from {c['ckpt']}")
        return self._conv[key]

    def p2d_tiles(self, Gn, nx, ny):
        """Gn (128 nx, 128 ny, C) normalised -> reconstruction, each 128^2 tile tokenized on its own."""
        X, Y, C = Gn.shape
        t = Gn.reshape(nx, 128, ny, 128, C).transpose(0, 2, 4, 1, 3).reshape(-1, 128, 128)
        R = np.asarray(self.P.reconstruct2d(self.p2d(), t.astype(np.float32), quantized=True), np.float64)
        return R.reshape(nx, ny, C, 128, 128).transpose(0, 3, 1, 4, 2).reshape(X, Y, C)

    def conv_volume(self, key, vn):
        task, model = self.conv(key)
        return np.asarray(self.EPG.conv_recon(task, model, np.ascontiguousarray(vn, np.float32), self.dev,
                                              continuous=False), np.float64)


# ──────────────────────────────────────────────────────────────────────────────
# one dataset
# ──────────────────────────────────────────────────────────────────────────────
def run_dataset(args):
    from ariadne.joint.format import JointDataset
    from ariadne.joint.registry import load_registry
    EJ = load_module("eval_joint", REPO / "scripts" / "joint" / "eval_joint.py")
    reg = load_registry()
    e = reg[args.dataset]
    typ, name, split = e["type"], args.dataset, args.split
    ds = JointDataset(name, root=args.joint_root)
    cands = args.candidates.split(",") if args.candidates else CANDIDATES[typ]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    M = Models(dev)
    n_all = ds.n_items(split)
    items = evenly_spaced(n_all, args.max_items)
    fields = list(ds.fields)
    st = {f: (M.P.CRP_STATS_TOKENIZE[f] if name == "riemann2d" else tuple(float(v) for v in ds.norm[f])) for f in fields}
    keys = list(cands)
    if typ in ("mesh2d", "surface3d", "volume3d"):
        keys += ["interp"] + sorted({f"interp_{CONV[c]['down']}x" for c in cands if c in CONV and CONV[c]["down"] != 2})
    accs = {k: EJ.Acc(fields, [], caps=(8640, 1024)) for k in keys}
    per_item = {k: np.full((len(items), len(fields), 2), np.nan) for k in keys}
    tok_rec = {k: [] for k in keys}
    geo_cache = OrderedDict()
    log(f"[route] {name} ({typ}, {e['role']}) {split}: {len(items)} of {n_all} items; candidates {cands}; device {dev}")
    t0 = time.time()
    for n_done, i in enumerate(items):
        it = ds.item(split, i)
        x, valid = it["values"], np.asarray(it["valid"], bool)
        fi = [k for k in range(len(fields)) if valid[k]]
        if not fi:
            continue
        fl = [fields[k] for k in fi]
        mean = np.array([st[f][0] for f in fl]); std = np.array([st[f][1] for f in fl])
        recs, tokens = {}, {}
        if ds.kind == "grid":
            xg = np.stack([np.asarray(x[k], np.float64) for k in fi])          # (C, *grid)
            for c in cands:
                if c == "p2d":
                    xn = np.stack([M.P.normalise(xg[j], st[f]) for j, f in enumerate(fl)]).astype(np.float32)
                    R = np.asarray(M.P.reconstruct2d(M.p2d(), xn, quantized=True), np.float64)
                    recs[c] = np.stack([M.P.denormalise(R[j], st[f]) for j, f in enumerate(fl)])
                    tokens[c] = (xg.shape[1] // 4) * (xg.shape[2] // 4)
                else:
                    r = []
                    for j, f in enumerate(fl):
                        vn = (xg[j] - st[f][0]) / st[f][1]
                        r.append(M.conv_volume(c, vn) * st[f][1] + st[f][0])
                    recs[c] = np.stack(r)
                    tokens[c] = int(np.prod([s // CONV[c]["down"] for s in xg.shape[1:]]))
            for c in recs:
                for j, f in enumerate(fl):
                    accs[c].add(f, recs[c][j].ravel(), xg[j].ravel(), time=it["time"], grid=(recs[c][j], xg[j]))
                    per_item[c][n_done, fi[j]] = (np.abs(recs[c][j] - xg[j]).sum(), np.abs(xg[j]).sum())
                accs[c].tokens.append(tokens[c]); accs[c].points.append(int(xg[0].size)); accs[c].n_items += 1
                tok_rec[c].append(tokens[c])
        else:
            g = ds.geometry(split, i)
            pts = np.asarray(g.points, np.float64)
            L = int(len(ds.cache(split, i, 32, 0).count))                       # Ariadne's tokens per field
            xv = np.stack([np.asarray(x[:, k], np.float64) for k in fi], 1)      # (N, C) physical
            if typ == "mesh2d":
                p2 = pts[:, :2]
                ax, ay = np.ptp(p2[:, 0]), np.ptp(p2[:, 1])
                nx, ny = tile_layout(max(1, round(L / 1024)), ax, ay)
                key = (int(g.gid), nx, ny)
                if key not in geo_cache:
                    geo_cache[key] = Tri2D(p2, 128 * nx, 128 * ny)
                    while len(geo_cache) > 4:
                        geo_cache.popitem(last=False)
                tr = geo_cache[key]
                G = tr.to_grid(xv)
                Gn = (G - mean) / (std + M.P.NORM_EPS)
                R = M.p2d_tiles(Gn, nx, ny) * std + mean
                recs["p2d_tiles"] = grid_to_points([tr.xs, tr.ys], R, p2)
                recs["interp"] = grid_to_points([tr.xs, tr.ys], G, p2)
                tokens["p2d_tiles"] = tokens["interp"] = 1024 * nx * ny
            else:
                ext = pts.max(0) - pts.min(0)
                for c in cands:
                    m = CONV[c]["down"]
                    dims = voxel_dims(ext, (m ** 3) * L, m)
                    key = (int(g.gid), tuple(dims))
                    if key not in geo_cache:
                        geo_cache[key] = IDW3D(pts, dims)
                        while len(geo_cache) > 4:
                            geo_cache.popitem(last=False)
                    idw = geo_cache[key]
                    G = idw.to_grid(xv)
                    R = np.stack([M.conv_volume(c, (G[..., j] - mean[j]) / std[j]) * std[j] + mean[j]
                                  for j in range(len(fl))], -1)
                    recs[c] = grid_to_points(idw.axes, R, pts)
                    tokens[c] = int(np.prod([d // m for d in dims]))
                    fk = "interp" if m == 2 else f"interp_{m}x"    # floor of each grid (8 L / 64 L voxels)
                    if fk not in recs:
                        recs[fk] = grid_to_points(idw.axes, G, pts)
                        tokens[fk] = tokens[c]
            for c in recs:
                for j, f in enumerate(fl):
                    accs[c].add(f, recs[c][:, j], xv[:, j], time=it["time"])
                    per_item[c][n_done, fi[j]] = (np.abs(recs[c][:, j] - xv[:, j]).sum(), np.abs(xv[:, j]).sum())
                accs[c].tokens.append(tokens[c]); accs[c].points.append(len(pts)); accs[c].n_items += 1
                tok_rec[c].append((tokens[c], L))
        if (n_done + 1) % 50 == 0 or n_done + 1 == len(items):
            msg = " | ".join(f"{c} {100 * sum(a.err.values()) / max(sum(a.tot.values()), 1e-300):.3f}"
                             for c, a in accs.items())
            log(f"   {name} {split}: {n_done + 1}/{len(items)} items ({time.time() - t0:.0f} s) pooled rel-L1 % {msg}")
    out_dir = Path(args.out) / split
    out_dir.mkdir(parents=True, exist_ok=True)
    res = dict(schema="grid-route-matched-v1", dataset=name, type=typ, role=e["role"], zero_shot=e["role"] != "train",
               split=split, n_items=len(items), n_split=n_all, items=items if args.max_items else None,
               normalisation="manifest z-score per field (riemann2d: CRP_STATS_TOKENIZE), no heavy-tail transform",
               bits_per_token=BITS, wall_s=time.time() - t0, candidates={})
    for c, a in accs.items():
        s = a.summary(typ)
        s.pop("codebook_usage", None)
        tk, pt = s["tokens_per_field"]["mean"], s["points_per_item"]["mean"]
        floor = c.startswith("interp")
        s["bits_per_token"] = None if floor else BITS
        s["bits_per_point"] = tk * BITS / pt if not floor and pt else None
        if tok_rec[c] and isinstance(tok_rec[c][0], tuple):
            r = np.array([t / l for t, l in tok_rec[c]], np.float64)
            s["tokens_vs_ariadne"] = dict(mean_ratio=float(r.mean()), min_ratio=float(r.min()), max_ratio=float(r.max()))
        else:
            s["tokens_vs_ariadne"] = dict(mean_ratio=1.0, min_ratio=1.0, max_ratio=1.0, note="grid blocks: identical")
        s["route"] = c
        s["model"] = (CONV[c]["name"] if c in CONV else "native 2D Phaedra AE_FSQ_4x4" if c.startswith("p2d")
                      else "interpolation only (no tokenizer)" + (" on the 64 L grid of the 4x model" if c == "interp_4x" else ""))
        res["candidates"][c] = s
    tmp = out_dir / f".{name}.json.tmp"
    tmp.write_text(json.dumps(res, indent=1, default=float))
    os.replace(tmp, out_dir / f"{name}.json")
    np.savez_compressed(out_dir / f"{name}_items.npz", items=np.asarray(items), fields=np.asarray(fields),
                        **{c: v for c, v in per_item.items()})
    log(f"[route] {name} {split}: wrote {out_dir / (name + '.json')} after {time.time() - t0:.0f} s")
    for c, s in res["candidates"].items():
        log(f"   {c:14s} mean rel-L1 {s['mean_relL1']:.3f}% pooled {s['pooled_relL1']:.3f}% rel-L2 {s['mean_relL2']:.3f}% "
            f"tokens/field {s['tokens_per_field']['mean']:.0f} (x{s['tokens_vs_ariadne']['mean_ratio']:.3f} Ariadne)")


# ──────────────────────────────────────────────────────────────────────────────
# selection on validation + summary
# ──────────────────────────────────────────────────────────────────────────────
def select(args):
    from ariadne.joint.registry import load_registry
    reg = load_registry()
    root = Path(args.out)
    choice = {}
    for typ, cands in CANDIDATES.items():
        if len(cands) == 1:
            choice[typ] = dict(candidate=cands[0], rule="only candidate")
            continue
        names = [n for n in reg.names("role:train") if reg[n]["type"] == typ]
        score = {}
        for c in cands:
            v = []
            for n in names:
                p = root / "val" / f"{n}.json"
                if p.exists():
                    r = json.loads(p.read_text())["candidates"].get(c)
                    if r and r.get("mean_relL1"):
                        v.append(r["mean_relL1"])
            score[c] = float(np.exp(np.mean(np.log(v)))) if len(v) == len(names) else None
        ok = {c: s for c, s in score.items() if s is not None}
        if not ok:
            raise SystemExit(f"{typ}: validation results missing for {names}")
        best = min(ok, key=ok.get)
        choice[typ] = dict(candidate=best, rule="lowest geometric mean of validation mean rel-L1 over the type's "
                           "training datasets", val_geomean=score, datasets=names)
    # per dataset: the candidate with the lowest validation mean rel-L1 of THAT dataset (training datasets have a val
    # split); held-out datasets (no val split) use their type's choice above. Favours the reference, never sees test.
    per_ds = {}
    for n in reg.names("all"):
        typ = reg[n]["type"]
        p = root / "val" / f"{n}.json"
        if len(CANDIDATES[typ]) > 1 and p.exists():
            r = json.loads(p.read_text())["candidates"]
            v = {c: r[c]["mean_relL1"] for c in CANDIDATES[typ] if c in r and r[c].get("mean_relL1") is not None}
            per_ds[n] = dict(candidate=min(v, key=v.get), rule="lowest validation mean rel-L1 of this dataset", val=v)
        else:
            per_ds[n] = dict(candidate=choice[typ]["candidate"], rule=choice[typ]["rule"] if len(CANDIDATES[typ]) > 1
                             else "only candidate")
    (root / "selection.json").write_text(json.dumps(dict(per_type=choice, per_dataset=per_ds), indent=1))
    rows = []
    for n in reg.names("all"):
        typ = reg[n]["type"]
        p = root / "test" / f"{n}.json"
        aj = LIVE_REPO / "renders" / "joint_eval_Ariadne_v2q_F_vq8192" / f"{n}.json"
        if not p.exists():
            rows.append(dict(dataset=n, type=typ, missing=True))
            continue
        r = json.loads(p.read_text())
        c = per_ds[n]["candidate"]
        s = r["candidates"][c]
        a = json.loads(aj.read_text()) if aj.exists() else {}
        rows.append(dict(dataset=n, type=typ, role=reg[n]["role"], route=c, n_items=r["n_items"],
                         relL1=s["mean_relL1"], relL2=s["mean_relL2"], lsd=s.get("mean_lsd"),
                         interp_relL1=r["candidates"].get("interp_4x" if c == "conv4x_ceu" else "interp", {}).get("mean_relL1"),
                         tokens=s["tokens_per_field"]["mean"], tokens_ratio=s["tokens_vs_ariadne"]["mean_ratio"],
                         bits_per_point=s["bits_per_point"],
                         ariadne_relL1=a.get("mean_relL1"), ariadne_relL2=a.get("mean_relL2"),
                         ariadne_tokens=(a.get("tokens_per_field") or {}).get("mean")))
    (root / "summary.json").write_text(json.dumps(dict(selection=dict(per_type=choice, per_dataset=per_ds), rows=rows),
                                                  indent=1, default=float))
    lines = ["| dataset | type | route | items | grid route rel-L1 % | interp-only % | Ariadne rel-L1 % | tokens (x Ariadne) |",
             "|---|---|---|---|---|---|---|---|"]
    f = lambda v: "–" if v is None else f"{v:.3f}"          # noqa: E731
    for r in rows:
        if r.get("missing"):
            lines.append(f"| {r['dataset']} | {r['type']} | missing | | | | | |")
            continue
        lines.append(f"| {r['dataset']} | {r['type']} | {r['route']} | {r['n_items']} | {f(r['relL1'])} | "
                     f"{f(r['interp_relL1'])} | {f(r['ariadne_relL1'])} | {r['tokens']:.0f} (x{r['tokens_ratio']:.2f}) |")
    (root / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--dataset", required=True)
    r.add_argument("--split", default="test")
    r.add_argument("--joint-root", default=os.environ.get("JOINT_LOCAL"))
    r.add_argument("--out", default=str(LIVE_REPO / "renders" / "grid_route_matched"))
    r.add_argument("--max-items", type=int, default=None, help="evenly spaced subset (default: the whole split)")
    r.add_argument("--candidates", default=None)
    s = sub.add_parser("select")
    s.add_argument("--out", default=str(LIVE_REPO / "renders" / "grid_route_matched"))
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    run_dataset(a) if a.cmd == "run" else select(a)


if __name__ == "__main__":
    main()
