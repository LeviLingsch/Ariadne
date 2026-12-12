#!/usr/bin/env python
"""A per-item SIREN (COIN-style INR) signed-distance baseline for Ariadne's level-set geometry route (5 Nov 2026).

Question: could a SIREN fitted to each item's signed distance replace Ariadne's level-set tokens, with everything else
identical? Ariadne's geometry route (geometry_rd_public.py, token_search.py eval): the octree leaves of the stored points
(n_max 64 / 32 / 16, + 8 on the shapes and SuperWing), one 23-bit token per leaf coding f / ell on 3x3x3 carriers, the
decoder's field marched per leaf (levelset_codec.decode_signed: a node lattice of about one spacing per leaf, marching-
cubes vertices, two Newton steps), thinned to one sample per spacing voxel (levelset_geometry.thin), scored against the
true surface (geometry_rd_public.score = levelset_mesh_eval.mesh_scores + acc_all / acc_p95). Rate = (octree bits + 23
bits per leaf) / stored points. Here ONLY the payload changes:

arm A (main)  the same items (geometry_rd_public.select_items / load_item: seeded test items, the corpus shapes randomly
              rotated), the same leaf tree (build_patch_cache with token_search's key, checked against the Ariadne row's
              leaves / bits_total), the same field Ariadne's encoder saw (token_search.evaluate: the source mesh's signed
              distance on the shapes, the grid surface on SuperWing (--cfd-target grid), the side-aware 2-neighbour
              tangent-plane field of the stored points on DrivAerNet++ / NASA CRM), the same decode_signed settings, thin
              and score. The tokens are replaced by ONE SIREN per item and leaf size whose stored bits are <= Ariadne's
              token bits there (23 x leaves); the octree bits are shared, so the totals are equal or lower.
arm B (opt.)  no tree: the weights get ALL of Ariadne's bits (tree + tokens), decoded on a global lattice of the same
              spacing over the stored points' bounding box (pseudo-leaves of `--blk` spacings, the same decode_signed);
              shows what the tree buys (zero sets far from the points are decoded too).

SIREN (inr_baseline.py's: make_siren_class, Sitzmann init; w0 per config (the pilot's best: 15); Adam, 2 % linear warm-up
+ cosine decay to 0, lr x min(1, lr_wref / width) as inr_baseline's lr_wref):
  input   u = 2 (y - lo) / extent - 1 in the item's frame (lo, extent: the 4 floats nobody is charged for);
  output  target 'band': f / s clipped to +-T spacings (a truncated SDF; decoded as s x output), or 'ell': f / ell (the
          sigma Ariadne's carriers carry; decoded as ell(y) x output, ell = geometry_codec.length_scale from the tree);
  loss    metric-matched L1 (the accuracy metric is a distance in spacings): mean of w |pred - target| x scale / s,
          w = 1 / (1 + |f| / s) (token_search's 'near' objective weight; 'uniform': 1), scale = s or ell;
  samples (fixed pool per item and leaf size, half of every batch each) volume: uniform in the leaf boxes expanded by
          1.25 (the Newton stencil reaches 0.25 h outside), per leaf in proportion to its decode lattice's nodes;
          surface band: surface samples (the shapes: the source mesh's samples mesh.Sc as token_search's objective;
          CFD: the stored points) inside a leaf box, moved along the normal by N(0, (0.1 | 0.5 | 2) s);
  storage 'fp16f': fp16 weights with the first layer (weights + bias) in fp32 (memory ariadne-inr-baseline: fp16 rounding
          of w0 W costs up to 2x after long fits); bits = 16 x params + 16 x 4 x width + HEADER_BITS (width, depth,
          target); width = the largest that fits (inr_baseline.siren_bits without its coordinate box).

fit (GPU)  per item: [--repro: the exact field and the ENCODER tokens (token_search.search_field, no search) through the
           same decode + score, compared with the Ariadne rows of rd_table.json's ariadne_dirs]; per leaf size the arm-A
           (or arm-B) SIREN for every config x step budget -> <out>/rows/<dataset>_<item>.json (baselines() row format:
           method "SIREN-SDF", bits, bits_per_point, metrics; + n_max, config, width, params, fit_s, ...; resumable per
           row) and <out>/repro/<dataset>_<item>.json.
report     rows + rd_table.json (Ariadne encoder / optimised tokens per item; the strongest classical codec and G-PCC
           octree at Ariadne's rate, which is the SIREN's rate up to its unused bits) -> <render>/siren_sdf_table.md,
           siren_sdf.json, siren_sdf.png / .pdf.

  JOINT_REGISTRY=ariadne/joint/registry_new_shapes.yaml python scripts/joint/inr_sdf_baseline.py fit \\
      --runs abc:=298 --nmax 32 --repro --out $SCRATCH/ariadne/inr_sdf/pilot \\
      --configs 'b5:target=band,depth=5,steps=2000+8000;e5:target=ell,depth=5,steps=2000+8000'
  python scripts/joint/inr_sdf_baseline.py report --out $SCRATCH/ariadne/inr_sdf/main --render renders/geometry_rd_public
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import socket
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))


def load_module(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


GR = load_module("geometry_rd_public", HERE / "geometry_rd_public.py")
INR = load_module("inr_baseline", HERE / "inr_baseline.py")
log = GR.log
METHOD = "SIREN-SDF"
TOKEN_BITS = 23
HEADER_BITS = 16             # width (8 bits), depth (4), target / storage (4); the frame lo / extent is shared
RD_TABLE = "/path/to/scratch/ariadne/inr_sdf/rd_table_20261105.json"   # frozen copy of renders/geometry_rd_public/
#                                       rd_table.json (md5 29cff06a..., 5 Nov 16:30; the learned-codec session rewrites it)
CKPT = "/path/to/work/ariadne/AE/Ariadne_public_fields_geo/ckpt_final.pt"
SURF_SIGMAS = (0.1, 0.5, 2.0)          # surface-band offsets along the normal, N(0, sigma s), equal shares
METRICS = ("acc", "stray", "comp", "missed", "thin", "n_samples")


def fmt(v, k=4, mul=1.0):
    return "-" if v is None else f"{mul * v:.{k}f}"


# ── items, tree, field ─────────────────────────────────────────────────────────────────────────────────────────────────
def items(runs, seed):
    from ariadne.joint.format import JointDataset
    for spec in runs.split(","):
        name, sel = spec.split(":", 1)
        for i in GR.select_items(JointDataset(name), name, sel, seed):
            yield name, int(i)


def load(name, i, reg, a):
    """geometry_rd_public.load_item + the field token_search.evaluate codes: the source mesh's signed distance on the
    shapes (it.field = mesh), the grid surface on SuperWing (--cfd-target grid), else the stored points' field."""
    ds, it, mesh, pp, shape, info = GR.load_item(name, i, reg, a.seed, a.meshes)
    if shape or info["truth"] == "grid quads":
        it.field = mesh
        info["field"] = "source mesh signed distance" if shape else "grid surface"
    else:
        info["field"] = "stored points, side-aware tangent planes (k 2)"
    return ds, it, mesh, pp, shape, info


def tree(it, name, i, nm, pp):
    """token_search.evaluate's leaf tree for n_max nm -> (lc, center, half, depth, own, two, tree bits)."""
    from ariadne.joint.patch_cache import build_patch_cache
    LS = sys.modules["levelset_geometry"]
    bd, md, kn = pp
    lc = build_patch_cache(it.P, (nm,), bd, md, kn, key=f"eval_{name}_{i}")[(nm, 0)]
    center, half, own, two = LS.leaf_info(lc, it.N, len(it.P), 70.0)
    tb, _, _ = LS.GC.octree_bits_leaves(np.asarray(lc.center), np.asarray(lc.half), it.lo, it.ext, bd)
    return lc, center, half, np.asarray(lc.depth), own, two, float(tb)


def lattice_m(half, sbar, cap=24, grid=1.0):
    """decode_signed's lattice cells per leaf axis (levelset_codec._lattice)."""
    return np.clip(np.ceil(2 * half / (grid * sbar)).astype(np.int64), 2, cap)


def global_blocks(P, sbar, blk):
    """Arm B: pseudo-leaves tiling the stored points' bounding box (cubes of 2 h = blk spacings; decode_signed's
    lattice spacing <= s inside each), so the same decoder runs on a global lattice -> (center, half)."""
    lo, hi = P.min(0), P.max(0)
    h = 0.5 * blk * sbar
    n = np.maximum(np.ceil((hi - lo) / (2 * h)).astype(np.int64), 1)
    g = [lo[d] + h + 2 * h * np.arange(n[d]) - 0.5 * (2 * h * n[d] - (hi[d] - lo[d])) for d in range(3)]
    C = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3)
    return C, np.full(len(C), h)


# ── training samples ───────────────────────────────────────────────────────────────────────────────────────────────────
def samples(it, mesh, shape, center, half, depth, n_vol, n_surf, seed, need_ell):
    """Fixed sample pools of one item and leaf set -> dict(vol=(Y, own, f, ell), surf=(Y, own, f, ell)), timings."""
    LS = sys.modules["levelset_geometry"]
    SC = load_module("surface_carriers", HERE / "surface_carriers.py")
    rng = np.random.default_rng([seed, 7])
    s = it.sbar
    t0 = time.time()
    m = lattice_m(half, s)
    p = (m + 1.0) ** 3
    cnt = rng.multinomial(n_vol, p / p.sum())
    own_v = np.repeat(np.arange(len(center)), cnt)
    Yv = center[own_v] + half[own_v, None] * rng.uniform(-1.25, 1.25, (n_vol, 3))
    S, SN = (mesh.Sc, mesh.fn[mesh.Scf]) if shape else (it.P, it.N)
    own_S = SC.own_box(S, center, half)
    S, SN, own_S = S[own_S >= 0], SN[own_S >= 0], own_S[own_S >= 0]
    j = rng.integers(0, len(S), n_surf)
    sig = np.asarray(SURF_SIGMAS)[rng.integers(0, len(SURF_SIGMAS), n_surf)]
    Ys = S[j] + (rng.standard_normal(n_surf) * sig * s)[:, None] * SN[j]
    own_s = own_S[j]
    out = {}
    for k, Y, own in (("vol", Yv, own_v), ("surf", Ys, own_s)):
        f = it.field(Y)[0]
        ell = LS.GC.length_scale(Y, own, center, half, depth) if need_ell else None
        out[k] = (Y, own, f, ell)
    return out, dict(n_vol=int(n_vol), n_surf=int(n_surf), surf_pool=int(len(S)), sample_s=time.time() - t0)


# ── SIREN ──────────────────────────────────────────────────────────────────────────────────────────────────────────────
def weight_bits(width, depth, storage="fp16f"):
    """Stored bits of one SIREN (3 -> width^depth -> 1): inr_baseline.siren_bits without its coordinate box (the item's
    frame is shared, as for Ariadne and the codecs) + HEADER_BITS."""
    return INR.siren_bits(3, width, depth, 1, storage) - INR.coord_bits(3, "bbox") + HEADER_BITS


def width_for(budget, depth, storage="fp16f"):
    w = 0
    while weight_bits(w + 1, depth, storage) <= budget:
        w += 1
    return w


def parse_configs(spec):
    """'name:target=band,depth=5,steps=2000+8000,...;...' -> list of dicts (defaults below)."""
    out = []
    for c in filter(None, spec.split(";")):
        name, _, kv = c.partition(":")
        d = dict(name=name, target="band", T=4.0, depth=5, w0=30.0, lr=1e-3, steps=[8000], batch=32768,
                 weight="near", storage="fp16f", seed=0, vfrac=0.5, w0f=0.0, lr_wref=0, alt_depth=0, alt_below=0,
                 alt_wref=-1)
        for x in filter(None, kv.split(",")):
            k, v = x.split("=")
            if k == "steps":
                d[k] = [int(s) for s in v.split("+")]
            elif k in ("depth", "batch", "seed", "lr_wref", "alt_depth", "alt_below", "alt_wref"):
                d[k] = int(v)
            elif k in ("target", "weight", "storage"):
                d[k] = v
            else:
                d[k] = float(v)
        out.append(d)
    return out


def to_u(Y, lo, ext):
    return (2.0 * (np.asarray(Y, np.float64) - lo) / ext - 1.0).astype(np.float32)


def pools(torch, dev, pool, cfg, it):
    """GPU tensors (u, target, loss weight x scale / s) of the two pools."""
    s = it.sbar
    out = []
    for k in ("vol", "surf"):
        Y, own, f, ell = pool[k]
        if cfg["target"] == "band":
            t, sc = np.clip(f / s, -cfg["T"], cfg["T"]), np.ones(len(f))
        elif cfg["target"] == "ell":
            t, sc = f / ell, ell / s
        else:
            raise KeyError(cfg["target"])
        w = 1.0 / (1.0 + np.abs(f) / s) if cfg["weight"] == "near" else np.ones(len(f))
        out.append(tuple(torch.from_numpy(np.ascontiguousarray(x, np.float32)).to(dev)
                         for x in (to_u(Y, it.lo, it.ext), t, w * sc, w)))
    return out


def lr_eff(cfg, width):
    """inr_baseline's width rule: lr x min(1, lr_wref / width) (lr_wref 0: off). Wide SIRENs at lr 1e-3 can collapse to a
    constant output (NASA CRM, width 116: output ~0 everywhere; lr 3e-4 fits)."""
    return cfg["lr"] * (min(1.0, cfg["lr_wref"] / width) if cfg.get("lr_wref") else 1.0)


def fit(torch, Siren, P2, width, cfg, steps, dev, trace=0):
    """One SIREN, Adam, warm-up + cosine; each batch a share vfrac (default 1/2) from the volume pool, the rest from
    the surface band -> (model, fit s, final loss). trace > 0: log the loss (mean of the last 100 steps) that often."""
    model = Siren(1, 3, width, cfg["depth"], 1, w0=cfg["w0"], w0_first=cfg.get("w0f") or cfg["w0"],
                  seed=cfg["seed"]).to(dev)
    lr = lr_eff(cfg, width)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    warm = max(1, int(round(0.02 * steps)))
    gen = torch.Generator(device=dev).manual_seed(int(cfg["seed"]) + 1)
    nb = (int(round(cfg["batch"] * cfg.get("vfrac", 0.5))), cfg["batch"] - int(round(cfg["batch"] * cfg.get("vfrac", 0.5))))
    torch.cuda.synchronize() if dev.type == "cuda" else None
    t0 = time.perf_counter()
    last, run = None, []
    for t in range(steps):
        fct = min(1.0, (t + 1) / warm) * 0.5 * (1.0 + math.cos(math.pi * t / steps))
        for gp in opt.param_groups:
            gp["lr"] = lr * fct
        us, ts, ws, wn = [], [], [], []
        for (u, tg, wsc, w), hb in zip(P2, nb):
            if hb <= 0:
                continue
            idx = torch.randint(0, len(u), (hb,), device=dev, generator=gen)
            us.append(u[idx]); ts.append(tg[idx]); ws.append(wsc[idx]); wn.append(w[idx])
        u, tg, wsc, w = (torch.cat(x) for x in (us, ts, ws, wn))
        pred = model(u[None])[0, :, 0]
        loss = (wsc * (pred - tg).abs()).sum() / w.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if t == steps - 1:
            last = float(loss.detach())
        if trace:
            run.append(loss.detach())
            if (t + 1) % trace == 0 or t == steps - 1:
                with torch.no_grad():
                    po = model(P2[0][0][None, :65536])[0, :, 0]
                log(f"      step {t + 1}: loss {float(torch.stack(run[-100:]).mean()):.4f}, lr {lr * fct:.2e}; "
                    f"output on volume samples mean {float(po.mean()):+.3f} std {float(po.std()):.3f}")
    torch.cuda.synchronize() if dev.type == "cuda" else None
    return model, time.perf_counter() - t0, last


def pool_loss(torch, model, params, P2, vfrac, chunk=1 << 20):
    """The training objective over the WHOLE pools with the stored weights (vfrac x volume + (1 - vfrac) x surface):
    the encoder-side criterion for choosing between candidate nets (it knows its target, never the true surface)."""
    tot = 0.0
    with torch.no_grad():
        for (u, tg, wsc, w), share in zip(P2, (vfrac, 1.0 - vfrac)):
            num = 0.0
            for a in range(0, len(u), chunk):
                pred = model(u[a:a + chunk][None], params)[0, :, 0]
                num += float((wsc[a:a + chunk] * (pred - tg[a:a + chunk]).abs()).sum())
            tot += share * num / float(w.sum())
    return tot


class SirenField:
    """decode_signed's field function of a fitted SIREN with its STORED weights: f(y) = output x (s | ell(y, own))."""

    def __init__(self, torch, model, params, cfg, it, center, half, depth, dev, chunk=1 << 21):
        self.torch, self.model, self.params, self.cfg, self.it = torch, model, params, cfg, it
        self.center, self.half, self.depth, self.dev, self.chunk = center, half, depth, dev, chunk
        self.n_eval = 0

    def __call__(self, Y, own):
        torch = self.torch
        out = np.empty(len(Y))
        with torch.no_grad():
            for a in range(0, len(Y), self.chunk):
                u = torch.from_numpy(to_u(Y[a:a + self.chunk], self.it.lo, self.it.ext)).to(self.dev)
                out[a:a + len(u)] = self.model(u[None], self.params)[0, :, 0].double().cpu().numpy()
        self.n_eval += len(Y)
        if self.cfg["target"] == "ell":
            return out * sys.modules["levelset_geometry"].GC.length_scale(Y, own, self.center, self.half, self.depth)
        return out * self.it.sbar


def decode_score(fn, center, half, it, mesh, two_pt):
    """Ariadne's eval: decode_signed (default settings, as token_search.evaluate) -> thin -> geometry_rd_public.score."""
    LC = sys.modules["levelset_codec"]
    LS = sys.modules["levelset_geometry"]
    t0 = time.time()
    X, dinfo = LC.decode_signed(fn, center, half, it.sbar)
    X = LS.thin(X, it.lo, it.sbar)
    t1 = time.time()
    sc = GR.score(mesh, np.asarray(X, np.float64), it.P, it.sbar, two_pt)
    return sc, dict(decode_s=t1 - t0, score_s=time.time() - t1, vertices=dinfo.get("vertices"),
                    refined=dinfo.get("refined")), X


# ── reproduction ───────────────────────────────────────────────────────────────────────────────────────────────────────
def reproduce(it, lc, center, half, mesh, two_pt, ts, coder, ar_row):
    """The exact field and Ariadne's ENCODER tokens (token_search.search_field without search: topk 1, 0 sweeps; its
    'encoder' field is Fixed(z0), the eval's encoder row) through decode_score -> rows + differences to the Ariadne row."""
    LC = sys.modules["levelset_codec"]
    TS = load_module("token_search", HERE / "token_search.py")
    out = {}
    fld = LC.AsField(it, lc, "signed", 3, None)
    sc, tm, _ = decode_score(fld, fld.center, fld.half, it, mesh, two_pt)
    out["exact"] = dict(sc, **tm)
    if coder is not None:
        t0 = time.time()
        _, f0, info = TS.search_field(it, lc, coder, ts, None, topk=1, sweeps=0, n_surf=16, offsets=(0.25, 1.0),
                                      amp_steps=(0,))
        sc, tm, _ = decode_score(f0, f0.center, f0.half, it, mesh, two_pt)
        out["encoder"] = dict(sc, **tm, encode_s=time.time() - t0 - tm["decode_s"] - tm["score_s"])
        diff = {}
        for k in METRICS:
            a_, b_ = out["encoder"].get(k), ar_row.get(k)
            if a_ is not None and b_ is not None:
                diff[k] = dict(here=a_, rd_table=b_, rel=(a_ - b_) / b_ if b_ else (0.0 if a_ == b_ else None))
        out["encoder_vs_rd_table"] = diff
    return out


# ── fit ────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def gpu_meta(torch):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return dev, dict(host=socket.gethostname(), device=torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
                     torch=torch.__version__, script_md5=hashlib.md5(Path(__file__).read_bytes()).hexdigest())


def cmd_fit(a):
    import torch
    from ariadne.joint.registry import load_registry
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    load_module("levelset_codec", HERE / "levelset_codec.py")          # also loads levelset_geometry (+ geometry_codec)
    dev, meta = gpu_meta(torch)
    Siren = INR.make_siren_class(torch)
    cfgs = parse_configs(a.configs)
    rd = json.loads(Path(a.rd_table).read_text())
    ar = GR.ariadne_rows(rd["ariadne_dirs"])
    reg = load_registry()
    out = Path(a.out)
    (out / "rows").mkdir(parents=True, exist_ok=True)
    coder = ts = None
    if a.repro and a.ckpt:
        GC = sys.modules["levelset_geometry"].GC
        TS = load_module("token_search", HERE / "token_search.py")
        coder = GC.Coder(a.ckpt, str(dev))
        ts = TS.TokenSearch(coder, exact_levels=True)
        log(f"Ariadne {a.ckpt} (step {coder.step}) for the reproduction check")
    log(f"[fit] {meta['device']} on {meta['host']}; arm {a.arm}; configs " + "; ".join(
        f"{c['name']} {c['target']} d{c['depth']} w0 {c['w0']:g} lr {c['lr']:g} steps {c['steps']}" for c in cfgs))
    for name, i in items(a.runs, a.seed):
        f = out / "rows" / f"{name}_{i}.json"
        js = json.loads(f.read_text()) if f.exists() else None
        done = {(r["n_max"], r["config"], r["steps"], r.get("arm", "A")) for r in (js or {}).get("rows", [])}
        nms = [int(x) for x in a.nmax.split(",")]
        nms = [nm for nm in nms if (name, i, nm, "encoder") in ar]
        todo = [(nm, c, S) for nm in nms for c in cfgs for S in c["steps"] if (nm, c["name"], S, a.arm) not in done]
        rp = out / "repro" / f"{name}_{i}.json"
        if not todo and (not a.repro or rp.exists()):
            continue
        t_item = time.time()
        ds, it, mesh, pp, shape, info = load(name, i, reg, a)
        N, s = len(it.P), it.sbar
        if js is None:
            js = dict(dataset=name, item=int(i), n_points=int(N), sbar=float(s),
                      native_depth=int(round(np.log2(it.ext / s))), shape=shape, rows=[], **info)
        js["meta"] = meta
        log(f"{name} {i}: {N:,} pts, s {s:.4g}, field: {info['field']} ({time.time() - t_item:.0f} s to load)")
        for nm in nms:
            r_enc, r_opt = ar[(name, i, nm, "encoder")], ar.get((name, i, nm, "optimised"))
            lc, center, half, depth, own, two, tb = tree(it, name, i, nm, pp)
            L = len(center)
            if L != r_enc["leaves"] or abs(tb + TOKEN_BITS * L - r_enc["bits_total"]) > 0.5 or \
                    r_enc["n_points"] != N or abs(r_enc["sbar"] - s) > 1e-6 * s:
                raise SystemExit(f"{name} {i} n{nm}: tree ({L} leaves, {tb + TOKEN_BITS * L:.0f} bits, {N} pts) differs "
                                 f"from the Ariadne row ({r_enc['leaves']}, {r_enc['bits_total']:.0f}, "
                                 f"{r_enc['n_points']})")
            two_pt = two[own]
            if a.repro and nm == a.repro_nmax and not rp.exists():
                rp.parent.mkdir(parents=True, exist_ok=True)
                res = reproduce(it, lc, center, half, mesh, two_pt, ts, coder, r_enc)
                res.update(dataset=name, item=int(i), n_max=nm, ariadne_encoder=r_enc, ariadne_optimised=r_opt,
                           meta=meta)
                rp.write_text(json.dumps(res, indent=1, default=float))
                e, x = res.get("encoder", {}), res["exact"]
                log(f"  repro n{nm}: exact acc {fmt(x['acc'])} comp {fmt(x['comp'], 3)} missed "
                    f"{fmt(x['missed'], 2, 100)}% | encoder here / rd_table: acc {fmt(e.get('acc'))} / "
                    f"{fmt(r_enc['acc'])}, stray {fmt(e.get('stray'), 2, 100)}% / {fmt(r_enc['stray'], 2, 100)}%, comp "
                    f"{fmt(e.get('comp'), 3)} / {fmt(r_enc['comp'], 3)}, missed {fmt(e.get('missed'), 2, 100)}% / "
                    f"{fmt(r_enc['missed'], 2, 100)}%, samples {e.get('n_samples')} / {r_enc.get('n_samples')}")
            todo_nm = [(c, S) for (n_, c, S) in todo if n_ == nm]
            if not todo_nm:
                continue
            if a.arm == "B":                          # no tree: all of Ariadne's bits, a global lattice
                budget = float(r_enc["bits_total"])
                dcen, dhalf = global_blocks(it.P, s, a.blk)
                ddepth = np.zeros(len(dcen), np.int64)
            else:
                budget = float(TOKEN_BITS * L)
                dcen, dhalf, ddepth = center, half, depth
            n_nodes = float(((lattice_m(dhalf, s) + 1.0) ** 3).sum())
            n_vol = int(np.clip(a.vol_per_node * n_nodes, a.min_pool, a.max_pool))
            need_ell = any(c["target"] == "ell" for c, _ in todo_nm)
            pool, pinfo = samples(it, mesh, shape, dcen, dhalf, ddepth, n_vol, n_vol, a.seed, need_ell)
            log(f"  n{nm} arm {a.arm}: {L} leaves, budget {budget:.0f} bits; {len(dcen)} decode boxes, "
                f"{n_nodes:,.0f} lattice nodes; pools {n_vol:,} + {n_vol:,} ({pinfo['sample_s']:.0f} s)")
            for c in cfgs:
                Ss = [S for (cc, S) in todo_nm if cc is c]
                if not Ss:
                    continue
                w = width_for(budget, c["depth"], c["storage"])
                if w < 1:
                    log(f"  n{nm} {c['name']}: budget {budget:.0f} bits too small for depth {c['depth']}")
                    continue
                P2 = pools(torch, dev, pool, c, it)
                st = []
                for k_, (u_, t_, ws_, w_) in zip(("vol", "surf"), P2):
                    sat = float((t_.abs() >= c["T"] - 1e-6).float().mean()) if c["target"] == "band" else float("nan")
                    st.append(f"{k_}: target mean {float(t_.mean()):+.3f} |.| {float(t_.abs().mean()):.3f}, "
                              f"saturated {100 * sat:.1f}%, negative {100 * float((t_ < 0).float().mean()):.1f}%, "
                              f"non-finite {int((~torch.isfinite(t_)).sum())}, u in [{float(u_.min()):.3f}, "
                              f"{float(u_.max()):.3f}], weight mean {float(w_.mean()):.3f}")
                log(f"    {c['name']} pools: " + " | ".join(st))
                # candidate nets, chosen per item by the pool loss (encoder side): the config's; small budgets
                # (width < alt_below) also the alt_depth net; wide nets whose lr the width rule lowers also alt_wref's lr
                cands = [(c["depth"], w, c["lr_wref"])]
                if c.get("alt_depth") and w < c.get("alt_below", 0):
                    wa = width_for(budget, c["alt_depth"], c["storage"])
                    if wa >= 1:
                        cands.append((c["alt_depth"], wa, c["lr_wref"]))
                if c.get("alt_wref", -1) >= 0 and lr_eff(dict(c, lr_wref=c["alt_wref"]), w) != lr_eff(c, w):
                    cands.append((c["depth"], w, c["alt_wref"]))
                for S in Ss:
                    res = []
                    for dep, wd, wref in cands:
                        cd = dict(c, depth=dep, lr_wref=wref)
                        model, t_fit, loss = fit(torch, Siren, P2, wd, cd, S, dev, trace=a.trace)
                        params = INR.stored_params(torch, model, c["storage"])
                        pl = pool_loss(torch, model, params, P2, c.get("vfrac", 0.5))
                        fn = SirenField(torch, model, params, cd, it, dcen, dhalf, ddepth, dev)
                        sc, tm, _ = decode_score(fn, dcen, dhalf, it, mesh, two_pt)
                        res.append((pl, dep, wd, t_fit, loss, sc, tm, int(fn.n_eval), wref))
                        del model, params, fn
                    best = min(range(len(res)), key=lambda j: res[j][0])     # encoder-side choice: the pool loss
                    t_all = float(sum(r_[3] for r_ in res))
                    for j, (pl, dep, wd, t_fit, loss, sc, tm, nev, wref) in enumerate(res):
                        wb = weight_bits(wd, dep, c["storage"])
                        bits = (tb if a.arm == "A" else 0.0) + wb
                        cname = c["name"] if j == best else f"{c['name']}_c{j}"
                        row = dict(method=METHOD if j == best else f"{METHOD} (not selected)", bits=float(bits),
                                   bits_per_point=float(bits / N), **sc,
                                   arm=a.arm, n_max=nm, config=cname, cfg=c, steps=S, width=wd, depth=dep,
                                   params=INR.siren_params(3, wd, dep, 1), weight_bits=float(wb),
                                   budget_bits=budget, tree_bits=float(tb if a.arm == "A" else 0.0), leaves=L,
                                   ariadne_bits=float(r_enc["bits_total"]),
                                   ariadne_bits_per_point=float(r_enc["bits_per_point"]),
                                   lr_wref=wref, lr_eff=lr_eff(dict(c, lr_wref=wref), wd),
                                   fit_s=t_all if j == best else t_fit, fit_s_single=t_fit, pool_loss=pl,
                                   candidates=[dict(depth=r_[1], width=r_[2], lr_wref=r_[8], pool_loss=r_[0],
                                                    acc=r_[5]["acc"]) for r_ in res],
                                   sample_s=pinfo["sample_s"], loss=loss, n_vol=pinfo["n_vol"],
                                   n_surf=pinfo["n_surf"], decode_boxes=len(dcen), lattice_nodes=n_nodes,
                                   field_evals=nev, **tm)
                        if a.arm == "B":
                            row["blk"] = a.blk
                        js["rows"] = [r for r in js["rows"] if (r["n_max"], r["config"], r["steps"], r.get("arm", "A"))
                                      != (nm, cname, S, a.arm)] + [row]
                        log(f"  n{nm} {a.arm} {cname:8s} S{S:6d} w{wd}x{dep} ({row['params']} p, "
                            f"{row['bits_per_point']:.3f} vs {r_enc['bits_per_point']:.3f} b/pt) acc {fmt(sc['acc'])} "
                            f"stray {fmt(sc['stray'], 2, 100)}% comp {fmt(sc['comp'], 3)} missed "
                            f"{fmt(sc['missed'], 2, 100)}% | Ariadne enc {fmt(r_enc['acc'])} opt "
                            f"{fmt((r_opt or {}).get('acc'))} | {sc['n_samples']:,} samples | fit {t_fit:.1f} s, "
                            f"decode {tm['decode_s']:.1f} s, loss {fmt(loss)}, pool loss {pl:.4f}, lr "
                            f"{lr_eff(dict(c, lr_wref=wref), wd):.1e}")
                    f.write_text(json.dumps(js, indent=1, default=float))
                del P2
                torch.cuda.empty_cache() if dev.type == "cuda" else None
        js["seconds"] = js.get("seconds", 0.0) + time.time() - t_item
        f.write_text(json.dumps(js, indent=1, default=float))
        log(f"{name} {i}: done in {time.time() - t_item:.0f} s")
    log("[fit] done")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["fit", "report"])
    ap.add_argument("--runs", default="abc:24,thingi10k:24,gso:24")
    ap.add_argument("--nmax", default="64,32,16,8")
    ap.add_argument("--configs", default="main:target=band,depth=5,steps=8000")
    ap.add_argument("--arm", choices=["A", "B"], default="A")
    ap.add_argument("--blk", type=float, default=16.0, help="arm B: pseudo-leaf size in spacings")
    ap.add_argument("--vol-per-node", type=float, default=4.0, help="volume samples per decode lattice node")
    ap.add_argument("--min-pool", type=int, default=262_144)
    ap.add_argument("--max-pool", type=int, default=4_194_304)
    ap.add_argument("--trace", type=int, default=0, help="fit: log the training loss every this many steps")
    ap.add_argument("--repro", action="store_true", help="fit: also the exact field + encoder tokens (reproduction)")
    ap.add_argument("--repro-nmax", type=int, default=32)
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--rd-table", default=RD_TABLE)
    ap.add_argument("--acc-all", action="store_true", help="report, opt-in (12 Nov 2026, the paper): acc = mean "
                    "distance over every decoded vertex (acc_all), with an rd_table from report --acc-all")
    ap.add_argument("--meshes", default="/path/to/scratch/ariadne/shapes/meshes")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="/path/to/scratch/ariadne/inr_sdf/main",
                    help="fit: the output dir; report: comma list of fit output dirs")
    ap.add_argument("--render", default=str(REPO / "renders" / "geometry_rd_public"))
    ap.add_argument("--report-config", default="", help="report: the config whose rows are the method")
    ap.add_argument("--report-steps", type=int, default=0, help="report: its step budget (default: the largest)")
    ap.add_argument("--fast-steps", type=int, default=20000, help="report: the short budget shown as a time point")
    ap.add_argument("--pilot", action="store_true", help="report: the per-config pilot table only (<out>/pilot_table.md)")
    a = ap.parse_args()
    if a.mode == "fit":
        cmd_fit(a)
    else:
        cmd_report(a)


# ── report ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
def gm(v):
    v = [x for x in v if x is not None and x > 0 and np.isfinite(x)]
    return float(np.exp(np.mean(np.log(v)))) if v else None


def mean(v):
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


def load_rows(dirs):
    """{(dataset, item): item json} from <dir>/rows of every dir (later dirs add / override rows)."""
    out = {}
    for d in [x for x in dirs.split(",") if x]:
        for f in sorted((Path(d) / "rows").glob("*.json")):
            js = json.loads(f.read_text())
            key = (js["dataset"], int(js["item"]))
            if key in out:
                keep = {(r["n_max"], r["config"], r["steps"], r.get("arm", "A")) for r in js["rows"]}
                js["rows"] = [r for r in out[key]["rows"] if (r["n_max"], r["config"], r["steps"], r.get("arm", "A"))
                              not in keep] + js["rows"]
            out[key] = js
    return out


def pick(rows, cfg, arm, steps=None):
    """The method row of a config (its largest step budget unless `steps`) per n_max."""
    out = {}
    for r in rows:
        if r["config"] != cfg or r.get("arm", "A") != arm or (steps and r["steps"] != steps):
            continue
        if r["n_max"] not in out or r["steps"] > out[r["n_max"]]["steps"]:
            out[r["n_max"]] = r
    return out


def pilot_table(R, per, ar, out):
    """Every (item, config, steps) row next to Ariadne's encoder / optimised tokens -> <out>/pilot_table.md + a summary
    over the items per (config, steps): geometric mean of SIREN / Ariadne accuracy."""
    md = ["| item | n_max | config | steps | width x depth (params) | bits/pt (Ariadne) | acc | / enc | / opt | stray | "
          "missed (enc / opt) | comp (enc / opt) | fit s |", "|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    agg = {}
    for (ds, i), js in sorted(R.items()):
        for r in sorted(js["rows"], key=lambda r: (r["n_max"], r["config"], r["steps"])):
            e, o = per.get((ds, i, r["n_max"], "encoder")), per.get((ds, i, r["n_max"], "optimised"))
            if e is None:
                continue
            re_ = None if r["acc"] is None else r["acc"] / e["acc"]
            ro = None if r["acc"] is None else r["acc"] / o["acc"]
            agg.setdefault((r.get("arm", "A"), r["config"], r["steps"]), []).append((re_, ro, r["missed"], r["fit_s"],
                                                                                    ds))
            md.append(f"| {GR.NAME[ds]} {i} | {r['n_max']} | {r['config']}{'' if r.get('arm', 'A') == 'A' else ' (B)'} | "
                      f"{r['steps']} | {r['width']} x {r['depth']} ({r['params']}) | {r['bits_per_point']:.3f} "
                      f"({e['bits_per_point']:.3f}) | {fmt(r['acc'])} | {fmt(re_, 2)} | {fmt(ro, 2)} | "
                      f"{fmt(r['stray'], 2, 100)}% | {fmt(r['missed'], 2, 100)}% ({fmt(e['missed'], 2, 100)}% / "
                      f"{fmt(o['missed'], 2, 100)}%) | {fmt(r['comp'], 3)} ({fmt(e['comp'], 3)} / {fmt(o['comp'], 3)}) | "
                      f"{r['fit_s']:.1f} |")
    md += ["", "Over the items (geometric means of SIREN / Ariadne accuracy; items with no decoded sample within 3 s "
           "count as missing):", "",
           "| arm | config | steps | items | SIREN / encoder | SIREN / optimised | missed (mean) | fit s (mean) | per item "
           "SIREN / encoder |", "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for (arm, c, S), v in sorted(agg.items(), key=lambda kv: (kv[0][0], gm([x[0] for x in kv[1]]) or 9)):
        md.append(f"| {arm} | {c} | {S} | {len(v)} | {fmt(gm([x[0] for x in v]), 2)} | {fmt(gm([x[1] for x in v]), 2)} | "
                  f"{fmt(mean([x[2] for x in v]), 2, 100)}% | {mean([x[3] for x in v]):.1f} | "
                  + ", ".join(f"{GR.NAME[x[4]]} {fmt(x[0], 2)}" for x in v) + " |")
    txt = "\n".join(md) + "\n"
    (Path(out) / "pilot_table.md").write_text(txt)
    print(txt)


def cmd_report(a):
    rd = json.loads(Path(a.rd_table).read_text())
    per = {(r["dataset"], int(r["item"]), int(r["n_max"]), r["kind"]): r for r in rd["per_item"]}
    ar = GR.ariadne_rows(rd["ariadne_dirs"])
    R = load_rows(a.out)
    if a.acc_all:          # opt-in (12 Nov 2026, the paper): SIREN's acc over every decoded vertex; pass an rd_table
        for js in R.values():                          # written with geometry_rd_public.py report --acc-all
            GR.acc_all_as_acc(js["rows"])
        if rd.get("acc_metric") != "acc_all":
            raise SystemExit("--acc-all: --rd-table must come from geometry_rd_public.py report --acc-all")
    if a.pilot:
        pilot_table(R, per, ar, a.out.split(",")[0])
        return
    if not a.report_config:
        raise SystemExit("report: --report-config <config> (the method's config)")
    render = Path(a.render)
    render.mkdir(parents=True, exist_ok=True)
    recs = []
    for (ds, i), js in sorted(R.items()):
        for arm in ("A", "B"):
            for nm, r in pick(js["rows"], a.report_config, arm, a.report_steps or None).items():
                e, o = per.get((ds, i, nm, "encoder")), per.get((ds, i, nm, "optimised"))
                if e is None or o is None:
                    continue
                q = ar[(ds, i, nm, "optimised")]
                r20 = pick(js["rows"], a.report_config, arm, a.fast_steps).get(nm) if a.fast_steps else None
                cand = r.get("candidates") or []
                gp = {k: min([x for x in (e.get(f"{m}|{k}") for m in GR.BASE[:3]) if x is not None], default=None)
                      for k in ("acc", "comp", "missed")}      # G-PCC's best mode (octree / + MLS / trisoup), Table 1
                rec = dict(lr_wref=r.get("lr_wref"), n_candidates=len(cand) or 1,
                           depth_alt=bool(len(cand) > 1 and any(x["depth"] != cand[0]["depth"] for x in cand)),
                           lr_alt=bool(len(cand) > 1 and any(x.get("lr_wref") != cand[0].get("lr_wref") for x in cand)),
                           fast_acc=(r20 or {}).get("acc"), fast_missed=(r20 or {}).get("missed"),
                           fast_fit_s=(r20 or {}).get("fit_s"), fast_steps=(r20 or {}).get("steps"),
                           **{f"gpcc|{k}": v for k, v in gp.items()},dataset=ds, item=i, n_max=nm, arm=arm, bits_per_point=r["bits_per_point"],
                           ariadne_bits_per_point=e["bits_per_point"], width=r["width"], depth=r["depth"],
                           params=r["params"], weight_bits=r["weight_bits"], budget_bits=r["budget_bits"],
                           fit_s=r["fit_s"], sample_s=r["sample_s"], decode_s=r["decode_s"], steps=r["steps"],
                           device=js.get("meta", {}).get("device"), opt_search_s=q.get("search_s"),
                           **{k: r[k] for k in ("acc", "stray", "comp", "missed", "thin", "n_samples", "acc_all")},
                           **{f"enc|{k}": e[k] for k in ("acc", "stray", "comp", "missed")},
                           **{f"opt|{k}": o[k] for k in ("acc", "stray", "comp", "missed")},
                           **{f"codec|{k}": e.get(f"best|{k}") for k in ("acc", "comp", "missed")})
                recs.append(rec)
    if not recs:
        raise SystemExit(f"report: no rows of config {a.report_config}")
    summ = {}
    for arm in ("A", "B"):
        for ds in GR.ORDER:
            for nm in sorted({r["n_max"] for r in recs if r["dataset"] == ds and r["arm"] == arm}, reverse=True):
                v = [r for r in recs if r["dataset"] == ds and r["n_max"] == nm and r["arm"] == arm]
                ok = [r for r in v if r["acc"] is not None]
                s = dict(items=len(v), empty=len(v) - len(ok),
                         bits_per_point=mean([r["bits_per_point"] for r in v]),
                         ariadne_bits_per_point=mean([r["ariadne_bits_per_point"] for r in v]),
                         params_median=float(np.median([r["params"] for r in v])),
                         width_median=float(np.median([r["width"] for r in v])),
                         fit_s_median=float(np.median([r["fit_s"] for r in v])),
                         fit_s_mean=mean([r["fit_s"] for r in v]),
                         sample_s_median=float(np.median([r["sample_s"] for r in v])),
                         opt_search_s_median=float(np.median([r["opt_search_s"] for r in v if r["opt_search_s"]]))
                         if any(r["opt_search_s"] for r in v) else None)
                for k in ("acc", "stray", "comp", "missed"):
                    s[k] = mean([r[k] for r in v])
                    for p_ in ("enc", "opt"):
                        s[f"{p_}|{k}"] = mean([r[f"{p_}|{k}"] for r in v])
                for p_ in ("enc", "opt"):           # ratio SIREN / Ariadne (> 1: Ariadne more accurate), wins
                    s[f"ratio_{p_}"] = gm([r["acc"] / r[f"{p_}|acc"] for r in ok])
                    s[f"wins_{p_}"] = float(np.mean([r["acc"] is None or r[f"{p_}|acc"] < r["acc"] for r in v]))
                c = [r for r in ok if r["codec|acc"] is not None]
                s["codec|acc"] = mean([r["codec|acc"] for r in c])
                s["codec_items"] = len(c)
                s["ratio_codec"] = gm([r["codec|acc"] / r["acc"] for r in c])     # > 1: SIREN more accurate
                s["wins_vs_codec"] = float(np.mean([r["acc"] < r["codec|acc"] for r in c])) if c else None
                s["codec|missed"] = mean([r["codec|missed"] for r in v])
                s["codec|comp"] = mean([r["codec|comp"] for r in v])
                g = [r for r in ok if r["gpcc|acc"] is not None]
                s["gpcc|acc"] = mean([r["gpcc|acc"] for r in g])
                s["gpcc_items"] = len(g)
                s["ratio_gpcc"] = gm([r["gpcc|acc"] / r["acc"] for r in g])        # > 1: SIREN more accurate
                s["wins_vs_gpcc"] = float(np.mean([r["acc"] < r["gpcc|acc"] for r in g])) if g else None
                f_ = [r for r in v if r["fast_acc"] is not None]                     # the short budget (time point)
                s["fast_steps"] = f_[0]["fast_steps"] if f_ else None
                s["fast_items"] = len(f_)
                for p_ in ("enc", "opt"):
                    s[f"fast_ratio_{p_}"] = gm([r["fast_acc"] / r[f"{p_}|acc"] for r in f_])
                s["fast_fit_s_median"] = float(np.median([r["fast_fit_s"] for r in f_])) if f_ else None
                for dev_ in ("4090", "3090"):                  # fit times differ ~2.3x between the GPU types
                    fd = [r["fit_s"] for r in v if r["device"] and dev_ in r["device"]]
                    s[f"fit_s_{dev_}"] = float(np.median(fd)) if fd else None
                    s[f"fit_n_{dev_}"] = len(fd)
                s["depth_alt_tried"] = int(sum(r["depth_alt"] for r in v))
                s["depth3_chosen"] = int(sum(r["depth"] != 5 for r in v))
                s["lr_alt_tried"] = int(sum(r["lr_alt"] for r in v))
                s["plain_lr_chosen"] = int(sum(r["lr_alt"] and r["lr_wref"] == 0 for r in v))
                summ[(arm, ds, nm)] = s
    res = dict(config=a.report_config, steps=a.report_steps or "largest", rows_dirs=a.out.split(","),
               rd_table=str(a.rd_table), header_bits=HEADER_BITS, acc_metric="acc_all" if a.acc_all else "acc",
               summary={f"{k[0]}|{k[1]}|{k[2]}": v for k, v in summ.items()}, per_item=recs)
    (render / "siren_sdf.json").write_text(json.dumps(res, indent=1))
    write_report_tables(render, summ, recs)
    report_figure(render, summ, recs)
    log(f"wrote {render}/siren_sdf_table.md, siren_sdf.json, siren_sdf.png / .pdf")


def write_report_tables(render, summ, recs):
    f2 = lambda v: fmt(v, 2)                                                       # noqa: E731
    pc = lambda v: fmt(v, 1, 100) + ("%" if v is not None else "")              # noqa: E731
    md = ["# SIREN-SDF vs Ariadne's level-set tokens at equal bits (inr_sdf_baseline.py)", "",
          "Ratio = geometric mean over items of SIREN accuracy error / Ariadne's (> 1: Ariadne more accurate); wins = "
          "share of items where Ariadne is more accurate (an item where the SIREN decodes no sample within 3 s counts "
          "as an Ariadne win and is left out of the ratio: 'empty'). Strongest codec = the best of G-PCC octree / + MLS "
          "/ trisoup / Draco per item at Ariadne's rate (rd_table.json), i.e. at the SIREN's rate or slightly above "
          "(the SIREN uses <= Ariadne's bits); codec / SIREN > 1: the SIREN is more accurate.", ""]
    for arm, title in (("A", "Arm A: the same leaf tree, SIREN weights <= Ariadne's token bits"),
                       ("B", "Arm B: no tree, SIREN weights = all of Ariadne's bits, a global lattice")):
        ks = [k for k in summ if k[0] == arm]
        if not ks:
            continue
        md += [f"## {title}", "", "### Accuracy (mean accuracy error in spacings; ratios = geometric means over items)", "",
               "| set | n_max | items | bits/pt SIREN (Ariadne) | params (median) | acc SIREN | acc Ariadne enc / opt "
               "| SIREN / enc (Ariadne wins) | SIREN / opt (Ariadne wins) | empty | G-PCC acc | G-PCC / SIREN (SIREN wins) | "
               "strongest codec / SIREN |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for ds in GR.ORDER:
            for (_, d, nm) in sorted([k for k in ks if k[1] == ds], key=lambda k: -k[2]):
                s = summ[(arm, d, nm)]
                md.append(f"| {GR.NAME[ds]} | {nm} | {s['items']} | {s['bits_per_point']:.2f} "
                          f"({s['ariadne_bits_per_point']:.2f}) | {s['params_median']:.0f} | {fmt(s['acc'])} | "
                          f"{fmt(s['enc|acc'])} / {fmt(s['opt|acc'])} | {f2(s['ratio_enc'])} ({pc(s['wins_enc'])}) | "
                          f"{f2(s['ratio_opt'])} ({pc(s['wins_opt'])}) | {s['empty']} | {fmt(s['gpcc|acc'])}"
                          f"{'' if s['gpcc_items'] == s['items'] else ' (%d it)' % s['gpcc_items']} | "
                          f"{f2(s['ratio_gpcc'])} ({pc(s['wins_vs_gpcc'])}) | {f2(s['ratio_codec'])} |")
        md += ["", "### Surface coverage", "",
               "| set | n_max | missed SIREN / Ariadne enc / opt / strongest codec | completeness SIREN / enc / opt / "
               "codec | stray SIREN / enc / opt |", "|---|---:|---:|---:|---:|"]
        for ds in GR.ORDER:
            for (_, d, nm) in sorted([k for k in ks if k[1] == ds], key=lambda k: -k[2]):
                s = summ[(arm, d, nm)]
                md.append(f"| {GR.NAME[ds]} | {nm} | {pc(s['missed'])} / {pc(s['enc|missed'])} / {pc(s['opt|missed'])} / "
                          f"{pc(s['codec|missed'])} | {fmt(s['comp'], 3)} / {fmt(s['enc|comp'], 3)} / "
                          f"{fmt(s['opt|comp'], 3)} / {fmt(s['codec|comp'], 3)} | {pc(s['stray'])} / "
                          f"{pc(s['enc|stray'])} / {pc(s['opt|stray'])} |")
        md += ["", "### Encoding time (per item; SIREN = all candidate fits, GPU; samples = building the target pools, "
               "CPU) and the candidate choice", "",
               "| set | n_max | SIREN fit s, median: RTX 4090 (items) / RTX 3090 (items) | + samples s | short budget: steps, "
               "fit s (all GPUs), SIREN / enc, SIREN / opt | Ariadne opt search s (median) | depth-3 tried / chosen | "
               "plain lr tried / chosen |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for ds in GR.ORDER:
            for (_, d, nm) in sorted([k for k in ks if k[1] == ds], key=lambda k: -k[2]):
                s = summ[(arm, d, nm)]
                fast = (f"{s['fast_steps']}, {fmt(s['fast_fit_s_median'], 0)}, {f2(s['fast_ratio_enc'])}, "
                        f"{f2(s['fast_ratio_opt'])}" if s["fast_items"] else "–")
                md.append(f"| {GR.NAME[ds]} | {nm} | {fmt(s['fit_s_4090'], 0)} ({s['fit_n_4090']}) / "
                          f"{fmt(s['fit_s_3090'], 0)} ({s['fit_n_3090']}) | {s['sample_s_median']:.0f} | {fast} | "
                          f"{fmt(s['opt_search_s_median'], 0)} | {s['depth_alt_tried']} / {s['depth3_chosen']} | "
                          f"{s['lr_alt_tried']} / {s['plain_lr_chosen']} |")
        md.append("")
    devs = sorted({r["device"] for r in recs if r["device"]})
    md.append(f"SIREN fits ran on: {', '.join(devs)}. Ariadne's optimised-token search times are the rd_table rows' "
              "(RTX 4090 / 3090 / Pro 6000 / A100).")
    (render / "siren_sdf_table.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def report_figure(render, summ, recs):
    """Accuracy and missed surface vs bits per point, per set (means over the items at each leaf size): Ariadne's
    encoder / optimised tokens, the SIREN (arm A; arm B dotted), the strongest classical codec at Ariadne's rate."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # reference palette slots 1-2 in fixed order (blue = Ariadne as in geometry_rd.png, orange = the SIREN); the
    # classical codecs as context in neutral grey; markers and line styles carry identity as well
    BLUE, ORANGE, GREY, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#8a8986", "#0b0b0b", "#52514e", "#e4e3df"
    dss = [d for d in GR.ORDER if any(k[1] == d for k in summ)]
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    keys = (("acc", "accuracy error (spacings)", True), ("missed", "missed surface (%)", False),
            ("ratio", "SIREN / Ariadne optimised,\nper item (> 1: Ariadne better)", True))
    fig, axs = plt.subplots(len(keys), len(dss), figsize=(2.6 * len(dss), 2.3 * len(keys)), squeeze=False,
                            constrained_layout=True)
    for c, ds in enumerate(dss):
        for r_, (k, lab, logy) in enumerate(keys):
            ax = axs[r_, c]
            sc = 100.0 if k == "missed" else 1.0
            if k == "ratio":                                 # per item, at Ariadne's rate of that item and leaf size
                v = [r for r in recs if r["dataset"] == ds and r["arm"] == "A" and r["acc"] is not None]
                ax.axhline(1.0, color=MUTED, lw=1.0, ls="--", zorder=1)
                ax.scatter([r["ariadne_bits_per_point"] for r in v], [r["acc"] / r["opt|acc"] for r in v], s=14,
                           color=ORANGE, alpha=0.75, edgecolor="white", linewidth=0.5, zorder=3,
                           label="SIREN-SDF / Ariadne optimised (one item, one leaf size)")
                vb = [r for r in recs if r["dataset"] == ds and r["arm"] == "B" and r["acc"] is not None]
                if vb:
                    ax.scatter([r["ariadne_bits_per_point"] for r in vb], [r["acc"] / r["opt|acc"] for r in vb], s=14,
                               facecolor="white", edgecolor=ORANGE, linewidth=0.8, zorder=3,
                               label="no tree / Ariadne optimised")
                n_bad = sum(r["acc"] is None for r in recs if r["dataset"] == ds and r["arm"] == "A")
                if n_bad:
                    ax.text(0.02, 0.97, f"{n_bad} with no surface", transform=ax.transAxes, fontsize=6.5, va="top",
                            color=MUTED)
            nmsA = sorted([nm for (arm, d, nm) in summ if arm == "A" and d == ds], reverse=True)
            nmsB = sorted([nm for (arm, d, nm) in summ if arm == "B" and d == ds], reverse=True)
            S = lambda arm, nm: summ[(arm, ds, nm)]                                  # noqa: E731
            series = [("codec", GREY, "-", "D", GREY, "strongest classical codec at Ariadne's rate", nmsA,
                       lambda s: (s["ariadne_bits_per_point"], s[f"codec|{k}"])),
                      ("enc", BLUE, "--", "o", "white", "Ariadne, encoder tokens", nmsA,
                       lambda s: (s["ariadne_bits_per_point"], s[f"enc|{k}"])),
                      ("opt", BLUE, "-", "o", BLUE, "Ariadne, optimised tokens", nmsA,
                       lambda s: (s["ariadne_bits_per_point"], s[f"opt|{k}"])),
                      ("A", ORANGE, "-", "s", ORANGE, "SIREN-SDF (same tree)", nmsA,
                       lambda s: (s["bits_per_point"], s[k])),
                      ("B", ORANGE, ":", "s", "white", "SIREN-SDF, no tree (all bits)", nmsB,
                       lambda s: (s["bits_per_point"], s[k]))]
            for key, col, ls, mk, mfc, name, nms, get in (series if k != "ratio" else []):
                pts = [get(S("B" if key == "B" else "A", nm)) for nm in nms]
                pts = [(x, y) for x, y in pts if y is not None]
                if not pts:
                    continue
                x, y = np.array(pts).T
                ax.plot(x, sc * y, color=col, ls=ls, lw=2.0 if key in ("opt", "A") else 1.5, marker=mk,
                        ms=6 if key != "codec" else 4.5, mfc=mfc, mew=1.5, label=name,
                        zorder=5 if key in ("opt", "A") else 3)
                if key == "A" and k == "acc":
                    for nm, (xx, yy) in zip(nms, pts):
                        ax.annotate(f"n{nm}", (xx, sc * yy), textcoords="offset points", xytext=(0, 6), ha="center",
                                    fontsize=6.5, color=MUTED)
            ax.set_xscale("log")
            if logy:
                ax.set_yscale("log")
                ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
                ax.yaxis.set_minor_formatter(NullFormatter())
            ax.set_xlim(0.8, 14)
            if k == "ratio":
                ys = [r["acc"] / r["opt|acc"] for r in recs if r["dataset"] == ds and r["acc"] is not None]
                if ys:
                    ax.set_ylim(min(0.5, 0.8 * min(ys)), max(2.0, 1.25 * max(ys)))
            ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.grid(True, which="major", color=GRID, lw=0.6)
            ax.tick_params(labelsize=7, colors=MUTED)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if r_ == 0:
                n_it = summ[("A", ds, nmsA[0])]["items"] if nmsA else 0
                ax.set_title(f"{GR.NAME[ds]}{' (held out)' if ds == 'nasa_crm' else ''}\n{n_it} items", fontsize=8.5,
                             color=INK)
            if r_ == len(keys) - 1:
                ax.set_xlabel("bits per stored point", fontsize=7.5, color=MUTED)
            if c == 0:
                ax.set_ylabel(lab, fontsize=7.5, color=MUTED)
    h, l_ = [], []
    for ax in axs.flat:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l_:
                h.append(hh)
                l_.append(ll)
    fig.legend(h, l_, loc="outside lower center", ncol=min(3, len(l_)), fontsize=7.5, frameon=False)
    for ext in ("png", "pdf"):
        fig.savefig(render / f"siren_sdf.{ext}", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
