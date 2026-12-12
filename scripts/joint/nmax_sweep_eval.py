#!/usr/bin/env python
"""Ariadne's error against the leaf size n_max on the point datasets (2D meshes, 3D surfaces, volume point clouds): the
error-vs-token-budget curve and, per dataset, the smallest budget below an error tolerance (26 Oct 2026).

eval (GPU)   scripts/joint/eval_joint.py itself -- its main(), Evaluator, items, precision and metric, unchanged -- at one
             --n-max, with one opt-in addition: an n_max the shards do not cache gets its leaves and PoU pairs from the
             pipeline's own builders, run live: patch_cache.build_leaf_cache on the stored float32 points with the
             dataset's manifest patch settings (base_div, max_depth, knn; phase 0 = the deterministic tiling), as the
             shard writer builds its caches, and pou_cache.live_item_pairs, the search the PoU sidecars store. A cached
             n_max reads the shard caches and the sidecars exactly as eval_joint.py does (strict). Before a dataset is
             evaluated with live leaves, check() rebuilds every CACHED n_max of --verify-items test items and requires
             bit-identical leaf arrays and PoU pairs (a mismatch aborts). Each record gets a `sweep` entry (stored or
             live leaves, the check, GPU, timings). --skip-done skips datasets whose <out>/<dataset>.json exists.
check (CPU)  only that proof, for any datasets.
report       <root>/n<N>/<dataset>.json -> tables (markdown, LaTeX, JSON), figures of the error against tokens per item
             and bits per point, and per dataset the smallest budget with error below each tolerance.
paper        (opt-in, 27 Oct 2026) <root>/summary.json -> <root>/paper/: nmax_types.tex (per data type, geometric means
             over its datasets of bits per point and of the error at each n_max) and error_vs_bpp_textwidth.pdf (the
             error-vs-bits figure at the paper's text width; one colour per body in the surface and volume panels).

  python scripts/joint/nmax_sweep_eval.py eval --ckpt $CK --datasets awa2d_csin,... --n-max 24 --out <root>/n24 \\
      --per-item --no-crm-n24 [--live-workers 8] [--skip-done]
  python scripts/joint/nmax_sweep_eval.py check --datasets drivaerml_vol --verify-items 1
  python scripts/joint/nmax_sweep_eval.py report --root renders/nmax_sweep_public
  python scripts/joint/nmax_sweep_eval.py paper --root renders/nmax_sweep_public
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import socket
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
LRU = 8                     # live leaf caches / pair sets kept per dataset (fixed meshes: one geometry for every item)
OVERLAP = 0.5               # PoU overlap of the evaluation (windows.OVERLAP)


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


def md5_self():
    return hashlib.md5(Path(__file__).read_bytes()).hexdigest()


def stored_nmax(ds, split, i, phase=0):
    """n_max values whose leaf cache the shard stores for item i (phase `phase`)."""
    g, _, _ = ds._geom_file(split, i)
    return sorted(int(k[len("cache/n"):].split("_")[0]) for k in g.gattrs
                  if k.startswith("cache/n") and k.endswith(f"_p{int(phase)}"))


def patch_params(ds, n_max):
    """(base_div, max_depth, knn) of the dataset's shard caches for this n_max (manifest patch settings)."""
    from ariadne.joint.patch_cache import base_div_for
    p = ds.manifest["patch"]
    return base_div_for(p["base_div"], n_max), int(p["max_depth"]), int(p["knn"])


def live_leaf_cache(ds, points, n_max):
    from ariadne.joint.patch_cache import build_leaf_cache
    bd, md, knn = patch_params(ds, n_max)
    lc = build_leaf_cache(np.asarray(points), int(n_max), bd, md, knn, offset=None, phase=0)
    lc.check(len(points))
    return lc


def make_classes(JointDataset, PouCache):
    """JointDataset / PouCache subclasses that build an uncached n_max live (phase 0 only); cached ones unchanged."""
    from ariadne.joint.pou_cache import live_item_pairs

    class LiveLeafDataset(JointDataset):
        instances = {}
        workers = 1

        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.live_nmax = set()
            self._lc, self._ip = OrderedDict(), OrderedDict()
            self.n_built = self.n_pairs_built = 0
            self.t_leaves = self.t_pairs = 0.0
            LiveLeafDataset.instances[self.name] = self

        def has_stored(self, split, i, n_max, phase=0):
            g, _, _ = self._geom_file(split, i)
            return f"cache/n{int(n_max)}_p{int(phase)}" in g.gattrs

        def _memo(self, d, key, make):
            if key in d:
                d.move_to_end(key)
                return d[key]
            v = make()
            d[key] = v
            while len(d) > LRU:
                d.popitem(last=False)
            return v

        def cache(self, split, i, n_max, phase=0):
            if self.has_stored(split, i, n_max, phase):
                return super().cache(split, i, n_max, phase)
            if int(phase) != 0:
                raise KeyError(f"{self.name}: live leaves only for phase 0 (asked n{n_max} phase {phase})")
            self.live_nmax.add(int(n_max))
            gid = self._geom_file(split, i)[2]

            def make():
                t0 = time.time()
                lc = live_leaf_cache(self, self.geometry(split, i).points, n_max)
                self.t_leaves += time.time() - t0
                self.n_built += 1
                return lc
            return self._memo(self._lc, (split, int(gid), int(n_max)), make)

        def live_pairs(self, split, i, n_max, lc, points, overlap):
            gid = self._geom_file(split, i)[2]

            def make():
                t0 = time.time()
                ip = live_item_pairs(points, lc, overlap, workers=self.workers)
                self.t_pairs += time.time() - t0
                self.n_pairs_built += 1
                return ip
            return self._memo(self._ip, (split, int(gid), int(n_max)), make)

    class LivePouCache(PouCache):
        def pairs(self, split, i, n_max, phase=0, lc=None, points=None, workers=1):
            ds = self.ds
            if isinstance(ds, LiveLeafDataset) and not ds.has_stored(split, i, n_max, phase):
                lc = lc if lc is not None else ds.cache(split, i, n_max, phase)
                pts = points if points is not None else ds.geometry(split, i).points
                ip = ds.live_pairs(split, i, n_max, lc, pts, self.overlap)
                self.stats[ip.source] += 1
                return ip
            return super().pairs(split, i, n_max, phase, lc=lc, points=points, workers=workers)

    return LiveLeafDataset, LivePouCache


# ──────────────────────────────────────────────────────────────────────────────
# check: the live builders reproduce the stored caches and sidecars
# ──────────────────────────────────────────────────────────────────────────────
def check_dataset(name, root, n_items=2, workers=1, split="test", pou_nmax=32):
    """Every cached n_max of n_items evenly spaced items rebuilt live (all LeafCache arrays and attributes equal), and
    the live PoU pairs of one cached n_max (pou_nmax if cached) equal to the sidecar's. -> dict(ok, ...)."""
    from ariadne.joint.format import JointDataset
    from ariadne.joint.patch_cache import CACHE_ARRAYS
    from ariadne.joint.pou_cache import PouCache, live_item_pairs
    ds = JointDataset(name, root=root)
    if ds.kind != "points":
        return dict(ok=True, skipped="grid dataset")
    pou = PouCache(ds, overlap=OVERLAP, strict=True)
    N = ds.n_items(split)
    items = np.unique(np.linspace(0, N - 1, max(1, int(n_items))).round().astype(int)).tolist()
    rec = dict(ok=True, split=split, items=items, leaves={}, pairs={}, bad=[])
    t0 = time.time()
    for i in items:
        pts = ds.geometry(split, i).points
        cached = stored_nmax(ds, split, i)
        for n in cached:
            st = ds.cache(split, i, n, 0)
            lv = live_leaf_cache(ds, pts, n)
            diff = [a for a in CACHE_ARRAYS if not np.array_equal(getattr(st, a), getattr(lv, a))]
            if not np.array_equal(np.asarray(st.offset, np.float64), np.asarray(lv.offset, np.float64), equal_nan=True):
                diff.append("offset")
            for a in ("n_max", "phase", "base_div", "max_depth", "knn"):
                if getattr(st, a) != getattr(lv, a):
                    diff.append(a)
            rec["leaves"].setdefault(str(n), []).append(dict(item=i, leaves=st.n_leaves, points=st.n_points,
                                                             same=not diff, diff=diff))
            if diff:
                rec["ok"] = False
                rec["bad"].append(f"item {i} n{n} leaves: {diff}")
        n = pou_nmax if pou_nmax in cached else cached[len(cached) // 2]
        st = ds.cache(split, i, n, 0)
        a = pou.get(split, i, n, 0, lc=st)
        t1 = time.time()
        b = live_item_pairs(pts, st, OVERLAP, workers=workers)
        same = (a is not None and np.array_equal(a.ptr, b.ptr) and np.array_equal(a.leaf, b.leaf)
                and np.array_equal(a.own, b.own))
        rec["pairs"].setdefault(str(n), []).append(dict(item=i, pairs=int(b.n_pairs), same=bool(same),
                                                        live_seconds=round(time.time() - t1, 2)))
        if not same:
            rec["ok"] = False
            rec["bad"].append(f"item {i} n{n} PoU pairs differ from the sidecar")
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


def cmd_check(a):
    from ariadne.joint.registry import load_registry
    from ariadne.joint.format import default_root
    reg = load_registry()
    root = a.joint_root or str(default_root())
    bad = 0
    for name in reg.names(a.datasets):
        if reg[name]["kind"] != "points":
            continue
        r = check_dataset(name, root, a.verify_items, a.live_workers)
        bad += not r["ok"]
        log(f"[check] {name:18s} {'OK ' if r['ok'] else 'BAD'} items {r['items']} n_max "
            f"{sorted(int(k) for k in r['leaves'])} leaves identical, PoU pairs identical at "
            f"{sorted(int(k) for k in r['pairs'])} ({r['seconds']} s) {'; '.join(r['bad'])}")
    if bad:
        raise SystemExit(f"[check] {bad} datasets FAILED")


# ──────────────────────────────────────────────────────────────────────────────
# eval: eval_joint.main() with live leaves for uncached n_max
# ──────────────────────────────────────────────────────────────────────────────
def gpu_name():
    try:
        import torch
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:                                   # noqa: BLE001
        return "unknown"


def cmd_eval(a, rest):
    from ariadne.joint.format import JointDataset, default_root
    from ariadne.joint.registry import load_registry
    EJ = load_module("eval_joint", HERE / "eval_joint.py")
    LiveDS, LivePou = make_classes(EJ.JointDataset, EJ.PouCache)
    LiveDS.workers = int(a.live_workers)
    reg = load_registry()
    root = a.joint_root or os.environ.get("JOINT_LOCAL") or str(default_root())
    out = Path(a.out)
    names = reg.names(a.datasets)
    if a.skip_done:
        done = [n for n in names if (out / f"{n}.json").exists()]
        if done:
            log(f"[sweep] --skip-done: {len(done)} datasets already evaluated: {done}")
        names = [n for n in names if n not in done]
        if not names:
            log("[sweep] nothing left to evaluate")
            return
    n_max = int(a.n_max)
    checks = {}
    for name in names:                                  # prove the live path before using it
        if reg[name]["kind"] != "points":
            continue
        ds = JointDataset(name, root=root)
        if n_max in stored_nmax(ds, "test", 0):
            checks[name] = dict(live=False)
            continue
        if a.no_verify:
            checks[name] = dict(live=True, verified=False)
            continue
        r = check_dataset(name, root, a.verify_items, a.live_workers)
        log(f"[sweep] check {name}: {'OK' if r['ok'] else 'FAILED'} (leaves n{sorted(int(k) for k in r['leaves'])}, "
            f"pairs n{sorted(int(k) for k in r['pairs'])}, items {r['items']}, {r['seconds']} s) {'; '.join(r['bad'])}")
        if not r["ok"]:
            raise SystemExit(f"[sweep] live leaves of {name} do not reproduce the stored caches: aborting")
        checks[name] = dict(live=True, verified=True, check=r)
    gpu, host, job = gpu_name(), socket.gethostname(), os.environ.get("SLURM_JOB_ID")
    wrapper = f"scripts/joint/nmax_sweep_eval.py (md5 {md5_self()})"
    orig_write = EJ.write_json_atomic

    def write(path, rec):
        p = Path(path)
        if isinstance(rec, dict) and rec.get("schema") == EJ.SCHEMA and rec.get("dataset") in LiveDS.instances:
            ds = LiveDS.instances[rec["dataset"]]
            live = n_max in ds.live_nmax
            sw = dict(n_max=n_max, leaves="live" if live else "stored", gpu=gpu, host=host, job=job, wrapper=wrapper)
            if live:
                c = checks.get(rec["dataset"], {})
                sw.update(live_geometries=ds.n_built, live_leaf_seconds=round(ds.t_leaves, 1),
                          live_pair_sets=ds.n_pairs_built, live_pair_seconds=round(ds.t_pairs, 1),
                          live_workers=LiveDS.workers, verified=c.get("verified", False))
                if c.get("check"):
                    sw["check"] = {k: c["check"][k] for k in ("items", "leaves", "pairs", "seconds")}
                note = (f"n{n_max} leaves built live (patch_cache.build_leaf_cache, manifest patch settings, phase 0) "
                        f"and PoU pairs by the live search (pou_cache.live_item_pairs)"
                        + ("; the live builders reproduce the stored caches and sidecars bit for bit "
                           f"(checked on test items {c['check']['items']})" if c.get("verified") else ""))
                rec["notes"] = (rec.get("notes") + "; " if rec.get("notes") else "") + note
                rec.setdefault("leaf", {})["cache"] = "live"
            elif isinstance(rec.get("leaf"), dict) and rec["leaf"].get("n_max") is not None:
                rec["leaf"]["cache"] = "stored"
            rec["sweep"] = sw
        elif p.name == "_run.json" and isinstance(rec, dict):
            rec = dict(rec, sweep=dict(n_max=n_max, gpu=gpu, host=host, job=job, wrapper=wrapper,
                                       datasets=names, live={k: v.get("live") for k, v in checks.items()}))
            with open(p.with_name("_sweep_runs.jsonl"), "a") as f:
                f.write(json.dumps(rec) + "\n")
        return orig_write(path, rec)

    EJ.write_json_atomic = write
    EJ.JointDataset = LiveDS
    EJ.PouCache = LivePou
    log(f"[sweep] n{n_max}: {len(names)} datasets, live leaves for "
        f"{sorted(k for k, v in checks.items() if v.get('live'))}; GPU {gpu} on {host}")
    sys.argv = ([str(HERE / "eval_joint.py"), "--ckpt", a.ckpt, "--datasets", ",".join(names), "--n-max", str(n_max),
                 "--out", str(out)] + (["--joint-root", root] if root else []) + list(rest))
    EJ.main()
    for name, ds in LiveDS.instances.items():
        if ds.live_nmax:
            log(f"[sweep] {name}: {ds.n_built} live leaf caches ({ds.t_leaves:.0f} s), {ds.n_pairs_built} live pair "
                f"sets ({ds.t_pairs:.0f} s)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval", help="eval_joint.py at one n_max (other options are passed to eval_joint.py)")
    e.add_argument("--ckpt", required=True)
    e.add_argument("--datasets", required=True)
    e.add_argument("--n-max", type=int, required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--joint-root", default=None)
    e.add_argument("--live-workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    e.add_argument("--verify-items", type=int, default=2)
    e.add_argument("--no-verify", action="store_true")
    e.add_argument("--skip-done", action="store_true")
    c = sub.add_parser("check", help="live builders vs the stored caches / sidecars")
    c.add_argument("--datasets", required=True)
    c.add_argument("--joint-root", default=None)
    c.add_argument("--verify-items", type=int, default=2)
    c.add_argument("--live-workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    r = sub.add_parser("report", help="tables and figures from <root>/n<N>/")
    r.add_argument("--root", default="renders/nmax_sweep_public")
    r.add_argument("--tolerances", default="1,2,5")
    r.add_argument("--official", default="renders/joint_eval_public/Ariadne_public_fields_geo",
                   help="the official n32 evaluation (cross-check of the sweep's n32 numbers)")
    pp = sub.add_parser("paper", help="compact table + text-width figure for the paper from <root>/summary.json")
    pp.add_argument("--root", default="renders/nmax_sweep_public")
    pp.add_argument("--width", type=float, default=6.30, help="figure width in inches (A4, 2.5 cm margins: 16.0 cm)")
    a, rest = ap.parse_known_args()
    if a.cmd == "eval":
        cmd_eval(a, rest)
    elif rest:
        ap.error(f"unrecognized arguments: {' '.join(rest)}")
    elif a.cmd == "check":
        cmd_check(a)
    elif a.cmd == "paper":
        cmd_paper(a)
    else:
        cmd_report(a)


# ──────────────────────────────────────────────────────────────────────────────
# report: error against the token budget, smallest budget below each tolerance
# ──────────────────────────────────────────────────────────────────────────────
TYPES = ("mesh2d", "surface3d", "volume3d")
TYPE_TITLE = {"mesh2d": "2D meshes and point clouds", "surface3d": "3D surfaces", "volume3d": "3D volume point clouds"}
TRAINED_NMAX = (16, 32, 64)            # leaf sizes of the final run's training (nmax_probs 16:0.25, 32:0.5, 64:0.25)
NAMES = {   # as scripts/joint/latent_settings_figure.py NAMES
    "awa2d_csin": "Acoustic, disk", "hea2d_lsin": "Heat, L-domain", "gaot_naca2412": "NACA 2412 (GAOT)",
    "olbc_sqh_linear": "Elasticity, linear", "olbc_sqh_rubber": "Elasticity, rubber", "airfrans": "AirfRANS",
    "nasa_crm": "NASA CRM", "drivaernet": "DrivAerNet++", "superwing": "SuperWing",
    "emmi_wing_surf": "Emmi-Wing surface", "hiliftaeroml_surf": "HiLiftAeroML surface", "shift_crash": "SHIFT crash",
    "shift_pump": "SHIFT pump", "drivaerml_surf": "DrivAerML surface",
    "emmi_wing_vol": "Emmi-Wing volume", "hiliftaeroml_vol": "HiLiftAeroML volume", "superwing_vol": "SuperWing volume",
    "drivaerml_vol": "DrivAerML volume",
}
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]  # categorical order
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"


def load_sweep(root):
    """{(dataset, n_max): eval record} from <root>/n<N>/<dataset>.json."""
    recs = {}
    for d in sorted(Path(root).glob("n*")):
        if not (d.is_dir() and d.name[1:].isdigit()):
            continue
        for f in sorted(d.glob("*.json")):
            if not f.name.startswith("_"):
                r = json.loads(f.read_text())
                if r.get("schema") == "phaedra-joint-eval-v1":
                    recs[(r["dataset"], int(d.name[1:]))] = r
    return recs


def item_stats(path):
    """Per-item relative L1 (mean over the item's valid fields, %) from eval_joint --per-item sums: median, p90."""
    z = np.load(path)
    per = {}
    for i, e, t in zip(z["item"], z["abs_err"], z["abs_true"]):
        if t > 0:
            per.setdefault(int(i), []).append(100.0 * float(e) / float(t))
    v = np.array([np.mean(x) for x in per.values()], np.float64)
    return dict(n_items=int(v.size), median=float(np.median(v)), p90=float(np.percentile(v, 90))) if v.size else None


def sweep_point(r, n_max, npz):
    tpf, nf = float(r["tokens_per_field"]["mean"]), len(r["fields"])
    sw = r.get("sweep") or {}
    return dict(n_max=n_max, tokens=tpf, tokens_item=tpf * nf, bpp=float(r["bits_per_point"]),
                bpp_item=float(r["bits_per_point"]) * nf, points=float(r["points_per_item"]["mean"]),
                mean_relL1=r["mean_relL1"], pooled_relL1=r["pooled_relL1"], mean_relL2=r["mean_relL2"],
                per_field_relL1=r["per_field_relL1"], items=int(r["eval_set"]["n_items"]),
                leaves=sw.get("leaves") or (r.get("leaf") or {}).get("cache", "stored"),
                regime="trained" if n_max in TRAINED_NMAX else ("interpolated" if TRAINED_NMAX[0] < n_max <
                                                               TRAINED_NMAX[-1] else "extrapolated"),
                morph_bits=r["codebook_usage"]["morph_bits"], amp_bits=r["codebook_usage"]["amp_bits"],
                gpu=sw.get("gpu"), per_item=item_stats(npz) if npz.exists() else None)


def smallest_budget(pts, eps, key="mean_relL1"):
    """Smallest measured budget (tokens per item and field) with error <= eps, and the log-log interpolated budget
    between it and the next-smaller measured budget (whose error is > eps). kind: 'measured' | 'bound' (even the
    smallest budget tested meets eps) | 'not_reached' (no budget tested meets eps)."""
    p = sorted(pts, key=lambda q: (q["tokens"], q[key]))
    ok = [q for q in p if q[key] <= eps]
    if not ok:
        b = min(p, key=lambda q: q[key])
        return dict(kind="not_reached", best=b[key], best_n_max=b["n_max"], best_tokens=b["tokens"], best_bpp=b["bpp"])
    f = ok[0]
    j = p.index(f)
    same = sorted(q["n_max"] for q in p if abs(q["tokens"] - f["tokens"]) < 0.5)   # identical leaves at several n_max
    out = dict(kind="bound" if j == 0 else "measured", n_max=f["n_max"], tokens=f["tokens"], bpp=f["bpp"], err=f[key],
               same_budget_n_max=same)
    if j > 0 and p[j - 1]["tokens"] < f["tokens"]:
        g = p[j - 1]
        lt = float(np.interp(np.log(eps), [np.log(f[key]), np.log(g[key])], [np.log(f["tokens"]), np.log(g["tokens"])]))
        out.update(tokens_interp=float(np.exp(lt)), bpp_interp=f["bpp"] * float(np.exp(lt)) / f["tokens"],
                   bracket=[g["n_max"], f["n_max"]])
    return out


def fmt_err(x):
    return "--" if x is None else (f"{x:.3f}" if x < 1 else (f"{x:.2f}" if x < 10 else f"{x:.1f}"))


def fmt_int(x, tex=False):
    s = f"{x:,.0f}"
    return s.replace(",", "{,}") if tex else s


def budget_cell(b, tex=False):
    if b["kind"] == "not_reached":
        return (f"-- (best {fmt_err(b['best'])}" + (r"\%" if tex else "%") + f" at n{b['best_n_max']})")
    le = (r"$\le$ " if tex else "<= ") if b["kind"] == "bound" else ""
    s = f"{le}{fmt_int(b['tokens'], tex)} (" + "/".join(f"n{n}" for n in b.get("same_budget_n_max") or [b["n_max"]]) + ")"
    if b.get("tokens_interp"):
        s += (r" $\approx$" if tex else " ~") + f"{fmt_int(b['tokens_interp'], tex)}"
    return s


def report_figure(data, names, out, xkey, xlabel, tols, fname):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 8.5, "axes.edgecolor": AXIS,
                         "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})
    fig, axs = plt.subplots(1, len(TYPES), figsize=(4.0 * len(TYPES), 3.4), dpi=200, squeeze=False)
    for ax, typ in zip(axs[0], TYPES):
        dss = [d for d in data if data[d]["type"] == typ]
        ymin, ymax = [], []
        for k, d in enumerate(dss):
            pts = sorted(data[d]["points"], key=lambda q: q[xkey])
            c = SERIES[k % len(SERIES)]
            held = data[d]["role"] == "heldout"
            x = [q[xkey] for q in pts]
            y = [q["mean_relL1"] for q in pts]
            ax.plot(x, y, color=c, lw=1.4, ls=(0, (4, 2)) if held else "-", zorder=2)
            for q in pts:
                ax.plot(q[xkey], q["mean_relL1"], marker="o", ms=4.6, color=c, mec=c, zorder=3,
                        mfc=c if q["regime"] == "trained" else "white", mew=1.2)
            ymin.append(min(y))
            ymax.append(max(y))
        lo, hi = min(ymin) / 1.6, max(ymax) * 1.6
        for t in tols:
            if lo < t < hi:
                ax.axhline(t, color=MUTED, lw=0.8, ls=":", zorder=1)
                ax.text(1.0, t, f" {t:g}%", transform=ax.get_yaxis_transform(), va="center", ha="left",
                        color=MUTED, fontsize=7.5)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(lo, hi)
        ax.yaxis.set_major_locator(FixedLocator([v for v in (0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100)
                                                 if lo <= v <= hi]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        ax.xaxis.set_major_formatter(FuncFormatter(
            lambda v, _: (f"{v / 1000:g}k" if v >= 1000 else f"{v:g}") if xkey == "tokens" else f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(True, which="major", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_title(TYPE_TITLE[typ], fontsize=9.5, color=INK, loc="left")
        ax.set_xlabel(xlabel)
        if typ == TYPES[0]:
            ax.set_ylabel("relative L1 error (%), mean over fields")
        hs = [Line2D([], [], color=SERIES[k % len(SERIES)], lw=1.4, ls=(0, (4, 2)) if data[d]["role"] == "heldout"
                     else "-", marker="o", ms=4, label=names.get(d, d) + (" (held out)" if data[d]["role"] == "heldout"
                                                                         else "")) for k, d in enumerate(dss)]
        ax.legend(handles=hs, fontsize=6.8, frameon=False, loc="upper left", bbox_to_anchor=(0.0, -0.17), ncol=2,
                  handlelength=2.2, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 0.985, 1))
    fig.text(0.01, -0.01, "Markers from left to right: n_max = " + ", ".join(
        str(n) for n in sorted({q["n_max"] for v in data.values() for q in v["points"]}, reverse=True))
        + " points per patch (one 23-bit token per patch and field); filled = leaf sizes seen in training "
        "(16, 32, 64), open = interpolated or extrapolated leaf sizes; dashed = held-out dataset.",
        fontsize=7, color=INK2, va="top")
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{fname}.{ext}", facecolor="white", bbox_inches="tight")
    plt.close(fig)


def cmd_report(a):
    from ariadne.joint.registry import load_registry
    reg = load_registry()
    root = Path(a.root)
    tols = [float(t) for t in a.tolerances.split(",")]
    recs = load_sweep(root)
    if not recs:
        raise SystemExit(f"no sweep records under {root}")
    nms = sorted({n for _, n in recs})
    order = [d for t in TYPES for d in reg.names(f"type:{t}")]
    data = {}
    for d in order:
        pts = [sweep_point(recs[(d, n)], n, root / f"n{n}" / f"{d}_items.npz") for n in nms if (d, n) in recs]
        if pts:
            data[d] = dict(type=reg[d]["type"], role=reg[d]["role"], fields=list(recs[(d, pts[0]["n_max"])]["fields"]),
                           points=pts, budget={f"{t:g}": smallest_budget(pts, t) for t in tols},
                           budget_pooled={f"{t:g}": smallest_budget(pts, t, "pooled_relL1") for t in tols})
    # cross-check: the sweep's n32 against the official n32 test evaluation
    off = Path(a.official)
    check = {}
    for d in data:
        f = off / f"{d}.json"
        p32 = [q for q in data[d]["points"] if q["n_max"] == 32]
        if f.exists() and p32:
            o = json.loads(f.read_text())
            check[d] = dict(official=o["mean_relL1"], sweep=p32[0]["mean_relL1"],
                            rel_diff=abs(p32[0]["mean_relL1"] - o["mean_relL1"]) / o["mean_relL1"],
                            tokens_official=o["tokens_per_field"]["mean"], tokens_sweep=p32[0]["tokens"])
    # rate-distortion slope (error ~ tokens^slope over the trained leaf sizes) and error ratios against n32
    for d, v in data.items():
        by = {q["n_max"]: q for q in v["points"]}
        fit = [q for q in v["points"] if TRAINED_NMAX[0] <= q["n_max"] <= TRAINED_NMAX[-1]]
        v["slope_16_64"] = (float(np.polyfit(np.log([q["tokens"] for q in fit]), np.log([q["mean_relL1"] for q in fit]),
                                             1)[0]) if len({round(q["tokens"]) for q in fit}) >= 2 else None)
        v["ratio_vs_n32"] = ({str(n): by[n]["mean_relL1"] / by[32]["mean_relL1"] for n in sorted(by)} if 32 in by else {})
        v["tokens_vs_n32"] = ({str(n): by[n]["tokens"] / by[32]["tokens"] for n in sorted(by)} if 32 in by else {})
    by_type = {}
    for typ in TYPES:
        dss = [d for d in data if data[d]["type"] == typ]
        by_type[typ] = {str(n): float(np.exp(np.mean(np.log([data[d]["ratio_vs_n32"][str(n)] for d in dss
                                                             if str(n) in data[d]["ratio_vs_n32"]]))))
                        for n in nms if any(str(n) in data[d]["ratio_vs_n32"] for d in dss)}
    sl = ["| dataset | slope d log(error) / d log(tokens), n16-n64 | " + " | ".join(
        f"n{n}: error / n32 (tokens / n32)" for n in nms if n != 32) + " |", "|---|---|" + "---|" * (len(nms) - 1)]
    for d, v in data.items():
        sl.append(f"| {NAMES.get(d, d)} | " + (f"{v['slope_16_64']:.2f}" if v["slope_16_64"] is not None else "--")
                  + " | " + " | ".join(f"{v['ratio_vs_n32'][str(n)]:.2f} ({v['tokens_vs_n32'][str(n)]:.2f})"
                                       if str(n) in v["ratio_vs_n32"] else "--" for n in nms if n != 32) + " |")
    for typ, r in by_type.items():
        sl.append(f"| **{TYPE_TITLE[typ]}, geo-mean** | | " + " | ".join(
            f"{r[str(n)]:.2f}" if str(n) in r else "--" for n in nms if n != 32) + " |")
    (root / "table_scaling.md").write_text("\n".join(sl) + "\n")
    missing = [(d, n) for d in order for n in nms if (d, n) not in recs]
    summary = dict(created=time.strftime("%Y-%m-%dT%H:%M:%S"), root=str(root), n_max=nms, tolerances=tols,
                   trained_n_max=list(TRAINED_NMAX), metric="mean_relL1 = relative L1 (%) per field pooled over the "
                   "test items, averaged over the dataset's fields (eval_joint headline for point datasets)",
                   budget_unit="tokens per item and field (one 23-bit token per leaf and field); bpp = bits per point "
                   "and field", missing=missing, n32_check=check, ratio_vs_n32_by_type=by_type, datasets=data)
    (root / "summary.json").write_text(json.dumps(summary, indent=1))
    # long table
    md = ["| dataset | type | n_max | tokens / item / field | bits / point / field | mean rel-L1 % | pooled rel-L1 % "
          "| mean rel-L2 % | leaves | items |", "|---|---|---|---|---|---|---|---|---|---|"]
    for d, v in data.items():
        for q in v["points"]:
            md.append(f"| {NAMES.get(d, d)} | {v['type']} | {q['n_max']}{'' if q['regime'] == 'trained' else '*'} | "
                      f"{fmt_int(q['tokens'])} | {q['bpp']:.3f} | {fmt_err(q['mean_relL1'])} | "
                      f"{fmt_err(q['pooled_relL1'])} | {fmt_err(q['mean_relL2'])} | {q['leaves']} | {q['items']} |")
    (root / "table_long.md").write_text("\n".join(md) + "\n\n* n_max outside the training leaf sizes 16 / 32 / 64.\n")
    # error and token matrices
    head = "| dataset | " + " | ".join(f"n{n}" for n in nms) + " |"
    sep = "|---|" + "---|" * len(nms)
    err_md, tok_md, bud_md = [head, sep], [head, sep], [
        "| dataset | " + " | ".join(f"error <= {t:g}%: tokens / item / field (n_max) ~interpolated" for t in tols) + " |",
        "|---|" + "---|" * len(tols)]
    tex_err, tex_tok, tex_bud = [], [], []
    for typ in TYPES:
        dss = [d for d in data if data[d]["type"] == typ]
        if not dss:
            continue
        for lst, ncol in ((tex_err, len(nms)), (tex_tok, len(nms)), (tex_bud, len(tols))):
            lst.append(rf"\multicolumn{{{ncol + 1}}}{{l}}{{\emph{{{TYPE_TITLE[typ]}}}}} \\")
        for d in dss:
            by = {q["n_max"]: q for q in data[d]["points"]}
            nm = NAMES.get(d, d) + (" (held out)" if data[d]["role"] == "heldout" else "")
            ce = [fmt_err(by[n]["mean_relL1"]) if n in by else "--" for n in nms]
            ct = [fmt_int(by[n]["tokens"]) if n in by else "--" for n in nms]
            err_md.append(f"| {nm} | " + " | ".join(ce) + " |")
            tok_md.append(f"| {nm} | " + " | ".join(ct) + " |")
            bud_md.append(f"| {nm} | " + " | ".join(budget_cell(data[d]["budget"][f"{t:g}"]) for t in tols) + " |")
            tex_err.append(nm.replace("--", "-") + " & " + " & ".join(ce) + r" \\")
            tex_tok.append(nm + " & " + " & ".join(fmt_int(by[n]["tokens"], True) if n in by else "--" for n in nms)
                           + r" \\")
            tex_bud.append(nm + " & " + " & ".join(budget_cell(data[d]["budget"][f"{t:g}"], True) for t in tols)
                           + r" \\")
        for lst in (tex_err, tex_tok, tex_bud):
            lst.append(r"\midrule")
    for lst in (tex_err, tex_tok, tex_bud):
        if lst and lst[-1] == r"\midrule":
            lst.pop()
    (root / "table_relL1.md").write_text("\n".join(err_md) + "\n")
    (root / "table_tokens.md").write_text("\n".join(tok_md) + "\n")
    (root / "table_budget.md").write_text("\n".join(bud_md) + "\n")
    bp = [bud_md[0].replace("error <=", "pooled error <="), bud_md[1]] + [
        f"| {NAMES.get(d, d)}{' (held out)' if v['role'] == 'heldout' else ''} | "
        + " | ".join(budget_cell(v["budget_pooled"][f"{t:g}"]) for t in tols) + " |" for d, v in data.items()]
    (root / "table_budget_pooled.md").write_text("\n".join(bp) + "\n")
    cols = " & ".join(rf"$n_{{\max}}{{=}}{n}" + ("" if n in TRAINED_NMAX else "^{*}") + "$" for n in nms)
    tex = [r"% generated by scripts/joint/nmax_sweep_eval.py report", r"\begin{tabular}{l" + "r" * len(nms) + "}",
           r"\toprule", "Dataset & " + cols + r" \\", r"\midrule"] + tex_err + [r"\bottomrule", r"\end{tabular}"]
    (root / "table_relL1.tex").write_text("\n".join(tex) + "\n")
    tex = [r"% generated by scripts/joint/nmax_sweep_eval.py report", r"\begin{tabular}{l" + "r" * len(nms) + "}",
           r"\toprule", "Dataset & " + cols + r" \\", r"\midrule"] + tex_tok + [r"\bottomrule", r"\end{tabular}"]
    (root / "table_tokens.tex").write_text("\n".join(tex) + "\n")
    tex = [r"% generated by scripts/joint/nmax_sweep_eval.py report", r"\begin{tabular}{l" + "l" * len(tols) + "}",
           r"\toprule", "Dataset & " + " & ".join(rf"error $\le {t:g}\%$" for t in tols) + r" \\", r"\midrule"] \
        + tex_bud + [r"\bottomrule", r"\end{tabular}"]
    (root / "table_budget.tex").write_text("\n".join(tex) + "\n")
    report_figure(data, NAMES, root, "tokens", "tokens per item and field", tols, "error_vs_tokens")
    report_figure(data, NAMES, root, "bpp", "bits per point and field (23 bits per token)", tols, "error_vs_bpp")
    log(f"[report] {len(data)} datasets x n_max {nms} -> {root} (missing {len(missing)}: {missing[:6]})")
    if check:
        worst = max(check, key=lambda d: check[d]["rel_diff"])
        log(f"[report] n32 vs the official evaluation: worst |rel diff| {check[worst]['rel_diff']:.2e} ({worst}), "
            f"tokens equal: {all(abs(c['tokens_official'] - c['tokens_sweep']) < 1e-6 for c in check.values())}")



# ──────────────────────────────────────────────────────────────────────────────
# paper: compact table and text-width figure (opt-in, 27 Oct 2026)
# ──────────────────────────────────────────────────────────────────────────────
PAPER_NAMES = {   # legend names in the paper's style; the panel gives surface / volume
    "awa2d_csin": "Acoustic, disk", "hea2d_lsin": "Heat, L-domain", "gaot_naca2412": "NACA 2412",
    "olbc_sqh_linear": "Elasticity, linear", "olbc_sqh_rubber": "Elasticity, rubber", "airfrans": "AirfRANS",
    "nasa_crm": "NASA CRM", "drivaernet": "DrivAerNet++", "superwing": "SuperWing", "emmi_wing_surf": "Emmi-Wing",
    "hiliftaeroml_surf": "HiLiftAeroML", "drivaerml_surf": "DrivAerML", "shift_crash": "SHIFT crash",
    "shift_pump": "SHIFT pump", "emmi_wing_vol": "Emmi-Wing", "hiliftaeroml_vol": "HiLiftAeroML",
    "superwing_vol": "SuperWing", "drivaerml_vol": "DrivAerML",
}
PAPER_COLOUR = {  # SERIES index per dataset: a body keeps its colour in the surface and the volume panel
    "awa2d_csin": 0, "hea2d_lsin": 1, "gaot_naca2412": 2, "olbc_sqh_linear": 3, "olbc_sqh_rubber": 4, "airfrans": 5,
    "nasa_crm": 0, "drivaernet": 1, "superwing": 2, "emmi_wing_surf": 3, "hiliftaeroml_surf": 4, "drivaerml_surf": 5,
    "shift_crash": 6, "shift_pump": 7, "emmi_wing_vol": 3, "hiliftaeroml_vol": 4, "superwing_vol": 2, "drivaerml_vol": 5,
}


def gmean(v):
    return float(np.exp(np.mean(np.log(np.asarray(v, np.float64)))))


def sig(x, n=2):
    """x to n significant digits, plain decimal."""
    if x == 0:
        return "0"
    d = max(0, n - 1 - int(np.floor(np.log10(abs(x)))))
    return f"{x:.{d}f}"


def cmd_paper(a):
    root = Path(a.root)
    S = json.loads((root / "summary.json").read_text())
    data = S["datasets"]
    nms = sorted({q["n_max"] for v in data.values() for q in v["points"]})
    out = root / "paper"
    out.mkdir(parents=True, exist_ok=True)
    groups = [(TYPE_TITLE[t], [d for d in data if data[d]["type"] == t]) for t in TYPES]
    groups.append(("all point data", list(data)))
    rows = {}
    for title, dss in groups:
        pt = {d: {q["n_max"]: q for q in data[d]["points"]} for d in dss}
        if any(n not in pt[d] for d in dss for n in nms):
            raise SystemExit(f"{title}: not every dataset has every n_max")
        rows[title] = dict(n=len(dss), bpp=[gmean([pt[d][n]["bpp"] for d in dss]) for n in nms],
                           err=[gmean([pt[d][n]["mean_relL1"] for d in dss]) for n in nms])
    head = " & ".join(rf"\textbf{{{n}}}" if n in TRAINED_NMAX else str(n) for n in nms)
    tex = [r"\begin{tabular}{@{}lr" + "r" * len(nms) + "@{}}", r"\toprule",
           rf" & & \multicolumn{{{len(nms)}}}{{c}}{{$n_{{\max}}$ (points per patch)}} \\",
           rf"\cmidrule(l){{3-{2 + len(nms)}}}", rf"data type (datasets) & & {head} \\", r"\midrule"]
    md = ["| data type | datasets | | " + " | ".join(f"**{n}**" if n in TRAINED_NMAX else str(n) for n in nms) + " |",
          "|---|---|---|" + "---|" * len(nms)]
    for i, (title, _) in enumerate(groups):
        R = rows[title]
        if i == len(groups) - 1:
            tex.append(r"\midrule")
        elif i:
            tex.append(r"\addlinespace")
        tex.append(f"{title} ({R['n']}) & bits per point & " + " & ".join(sig(x) for x in R["bpp"]) + r" \\")
        tex.append(r" & rel.\ $L^1$ (\%) & " + " & ".join(sig(x, 3) for x in R["err"]) + r" \\")
        md.append(f"| {title} | {R['n']} | bits per point | " + " | ".join(sig(x) for x in R["bpp"]) + " |")
        md.append("| | | rel. L1 (%) | " + " | ".join(sig(x, 3) for x in R["err"]) + " |")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (out / "nmax_types.tex").write_text("\n".join(tex) + "\n")
    (out / "nmax_types.md").write_text("\n".join(md) + "\n")
    (out / "nmax_types.json").write_text(json.dumps(dict(n_max=nms, trained=list(TRAINED_NMAX), groups=rows,
                                                         note="geometric means over the datasets of each type"),
                                                    indent=1) + "\n")
    print("\n".join(md))
    paper_figure(data, out, a.width)


def paper_figure(data, out, width):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 7, "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
                         "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
                         "ytick.major.size": 2.5, "pdf.fonttype": 42})
    fig, axs = plt.subplots(1, len(TYPES), figsize=(width, 3.7), squeeze=False)
    for ax, typ in zip(axs[0], TYPES):
        dss = [d for d in data if data[d]["type"] == typ]
        ys = []
        for d in dss:
            pts = sorted(data[d]["points"], key=lambda q: q["bpp"])
            c = SERIES[PAPER_COLOUR.get(d, 0) % len(SERIES)]
            held = data[d]["role"] == "heldout"
            ax.plot([q["bpp"] for q in pts], [q["mean_relL1"] for q in pts], color=c, lw=1.0,
                    ls=(0, (3.5, 1.8)) if held else "-", zorder=2)
            for q in pts:
                ax.plot(q["bpp"], q["mean_relL1"], marker="o", ms=3.0, color=c, mec=c, mew=0.8, zorder=3,
                        mfc=c if q["regime"] == "trained" else "white")
            ys += [q["mean_relL1"] for q in pts]
        lo, hi = min(ys) / 1.5, max(ys) * 1.5
        for t in (1, 2, 5):
            if lo < t < hi:
                ax.axhline(t, color=MUTED, lw=0.6, ls=":", zorder=1)
                ax.text(1.0, t, f" {t:g}%", transform=ax.get_yaxis_transform(), va="center", ha="left",
                        color=MUTED, fontsize=6)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(lo, hi)
        ax.yaxis.set_major_locator(FixedLocator([v for v in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50) if lo <= v <= hi]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(labelsize=6.5)
        ax.grid(True, which="major", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_title(TYPE_TITLE[typ], fontsize=7.5, color=INK, loc="left")
        ax.set_xlabel("bits per point and field", fontsize=7)
        if typ == TYPES[0]:
            ax.set_ylabel("relative $L^1$ error (%)", fontsize=7)
        hs = [Line2D([], [], color=SERIES[PAPER_COLOUR.get(d, 0) % len(SERIES)], lw=1.0, marker="o", ms=2.8,
                     ls=(0, (3.5, 1.8)) if data[d]["role"] == "heldout" else "-",
                     label=PAPER_NAMES.get(d, d) + (" (held out)" if data[d]["role"] == "heldout" else ""))
              for d in dss]
        ax.legend(handles=hs, fontsize=6, frameon=False, loc="upper left", bbox_to_anchor=(-0.02, -0.27), ncol=1,
                  handlelength=2.4, labelspacing=0.25, borderaxespad=0.0)
    fig.tight_layout(pad=0.3, w_pad=1.6)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"error_vs_bpp_textwidth.{ext}", facecolor="white", bbox_inches="tight",
                    pad_inches=0.02, dpi=300)
    plt.close(fig)
    log("wrote", out / "error_vs_bpp_textwidth.pdf")


if __name__ == "__main__":
    main()
