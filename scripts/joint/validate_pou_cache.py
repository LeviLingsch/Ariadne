#!/usr/bin/env python
"""Validate the cached PoU pairs (ariadne/joint/pou_cache.py) against the live search on real items.

For each case (dataset root, split, items, n_max, phases) it builds the sidecars of the files holding those items into
a private validation root (never into the shard directories), then checks, per item / n_max / phase:
  1. pairs:   cached ItemPairs == live region_patches.pou_pairs, exact set equality per point (and same order)
  2. batch:   leaves_geometry_cached(...) == region_patches.leaves_geometry(...), every array bit-identical
              (p_pt, p_leaf, p_u, p_own, kNN edges, queries); u / own recomputed on the GPU (float64) == CPU
  3. window:  a 256-leaf window (ConeRegionStream geometry) from the whole-item cache == live search on the window
  4. needs:   context_needs_cached == region_patches.context_needs
  5. time:    live search vs cached load per item; sidecar bytes per point
and, for the cases with a trained context decoder (Cone n16: CtxDec_cone; NASA-CRM n24: CtxDec_nasa_crm_ftenc), the
context decode with cached pairs vs live pairs: same tokens, max |diff| on the GPU (plus the live-vs-live GPU
floor: index_add_ is atomic) and on the CPU (deterministic: must be 0). Finally a stale-key test on a copied shard.

  python scripts/joint/validate_pou_cache.py --out $SCRATCH/ariadne/pou_validate [--cases cone,crm,...]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scipy.spatial import cKDTree  # noqa: E402

from ariadne.dataloader.region_patches import (collate, context_needs, leaves_geometry, to_device,  # noqa: E402
                                                 with_values)
from ariadne.joint.format import DatasetWriter, JointDataset, finalize  # noqa: E402
from ariadne.joint.pou_cache import (PouCache, build_sidecar, context_needs_cached, fill_pou_on_device,  # noqa: E402
                                       leaves_geometry_cached, live_item_pairs, make_pool, own_leaf, sidecar_path,
                                       sidecar_status)

SCRATCH = Path(os.environ.get("SCRATCH", "/path/to/scratch"))
JOINT = SCRATCH / "ariadne" / "joint_cache"
JTEST = SCRATCH / "ariadne" / "joint_test"
AE = Path("/path/to/home/ariadne/AE")
OV = 0.5


def log(*a):
    print(*a, flush=True)


def eq(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return bool(a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b))


def compare_geo(g1, g2, keys=None):
    keys = keys or sorted(set(g1) | set(g2))
    return {k: eq(g1[k], g2[k]) for k in keys if k in g1 and k in g2}


# ──────────────────────────────────────────────────────────────────────────────
# NASA-CRM mini dataset (the full shards are not written yet): one shared geometry, 2 test items, n16/n24, 2 phases
# ──────────────────────────────────────────────────────────────────────────────
def make_crm_mini(root, n_items=2):
    from ariadne.dataloader.pointcloud_patches import make_source
    d = Path(root) / "nasa_crm"
    if (d / "_COMPLETE").exists():
        return
    if d.exists():
        shutil.rmtree(d)
    src = make_source("nasa_crm")
    fields = list(src.fields)
    w = DatasetWriter("nasa_crm", "points", fields, 3, root=root, n_max=(16, 24), base_div=32.0, n_phases_shared=2,
                      stats_split="test")
    t0 = time.time()
    for i in range(n_items):
        pts, vals = src.load_all("test", i, fields)
        gid = w.add_geometry(pts, key="fixed")
        w.add_point_item("test", gid, {f: vals[f] for f in fields}, member=i, time=-1, tag=f"test{i}")
    w.close()
    finalize("nasa_crm", root=root)
    log(f"[crm-mini] wrote {n_items} test items (shared geometry, n16/n24 x 2 phases) in {time.time() - t0:.0f} s")


# ──────────────────────────────────────────────────────────────────────────────
# checks
# ──────────────────────────────────────────────────────────────────────────────
def check_item(ds, pou, split, i, n, ph, dev, rng, window=256):
    import torch
    r = dict(split=split, item=int(i), n_max=int(n), phase=int(ph))
    pts = np.asarray(ds.geometry(split, i).points, np.float64)
    lc = ds.cache(split, i, n, ph)
    r.update(n_points=len(pts), n_leaves=lc.n_leaves)
    # 1. pairs
    t0 = time.perf_counter()
    ipc = pou.get(split, i, n, ph, lc=lc)
    r["t_cached_load_s"] = time.perf_counter() - t0
    if ipc is None:
        r["error"] = f"no valid sidecar: {pou.status(split, i, n)}"
        return r
    t0 = time.perf_counter()
    ipl = live_item_pairs(pts, lc, OV)
    r["t_live_search_s"] = time.perf_counter() - t0
    r["pairs_per_point"] = ipl.n_pairs / len(pts)
    r["pairs_equal"] = eq(ipc.ptr, ipl.ptr) and eq(ipc.leaf, ipl.leaf) and eq(ipc.own, ipl.own)
    cl, cc = np.split(ipc.leaf, ipc.ptr[1:-1]), None
    # explicit per-point set equality on a sample of points (the array equality above already implies it)
    ks = rng.choice(len(pts), size=min(2000, len(pts)), replace=False)
    ll = np.split(ipl.leaf, ipl.ptr[1:-1])
    r["set_equal_sampled"] = all(set(cl[k].tolist()) == set(ll[k].tolist()) for k in ks)
    del cl, ll, cc
    # 2. whole-item batch dict
    pos, mask, idx = lc.canonical(pts)
    t0 = time.perf_counter()
    gl = leaves_geometry(pos, mask, idx, lc.center, lc.half, lc.depth, lc.count, pts, OV, lc.knn)
    r["t_live_leaves_geometry_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    ipc2 = pou.get(split, i, n, ph, lc=lc)
    gc = leaves_geometry_cached(pos, mask, idx, lc.center, lc.half, lc.depth, lc.count, pts, OV, lc.knn, pairs=ipc2,
                                edges=lc.edges())
    r["t_cached_leaves_geometry_s"] = time.perf_counter() - t0
    cmp = compare_geo(gl, gc)
    r["batch_equal"] = all(cmp.values())
    r["batch_diff_keys"] = [k for k, v in cmp.items() if not v]
    # u / own on the device
    gd = leaves_geometry_cached(pos, mask, idx, lc.center, lc.half, lc.depth, lc.count, pts, OV, lc.knn, pairs=ipc2,
                                edges=lc.edges(), u_on_device=True)
    z0 = np.zeros(len(pts), np.float32)
    bd = fill_pou_on_device(to_device(collate([with_values(gd, idx, z0)]), dev))
    r["gpu_u_equal"] = eq(bd["p_u"].cpu().numpy(), gl["p_u"]) and eq(bd["p_own"].cpu().numpy(), gl["p_own"])
    torch.cuda.synchronize() if dev.type == "cuda" else None
    # 3. window
    W = min(window, lc.n_leaves)
    j0 = int(rng.integers(lc.n_leaves))
    d, win = cKDTree(lc.center).query(lc.center[j0], k=W)
    win = np.atleast_1d(win).astype(np.int64)
    d = np.atleast_1d(d)
    inner = np.flatnonzero(d <= 0.7 * d.max())
    wp, wm, wi = lc.canonical(pts, leaves=win)
    wl = leaves_geometry(wp, wm, wi, lc.center[win], lc.half[win], lc.depth[win], lc.count[win], pts, OV, lc.knn,
                         q_leaves=inner)
    wc = leaves_geometry_cached(wp, wm, wi, lc.center[win], lc.half[win], lc.depth[win], lc.count[win], pts, OV,
                                lc.knn, pairs=ipc2, leaf_ids=win, q_leaves=inner)
    wcmp = compare_geo(wl, wc)
    wl_all = leaves_geometry(wp, wm, wi, lc.center[win], lc.half[win], lc.depth[win], lc.count[win], pts, OV, lc.knn)
    wc_all = leaves_geometry_cached(wp, wm, wi, lc.center[win], lc.half[win], lc.depth[win], lc.count[win], pts, OV,
                                    lc.knn, pairs=ipc2, leaf_ids=win)
    r["window_equal"] = all(wcmp.values()) and all(compare_geo(wl_all, wc_all).values())
    # 4. context needs
    own = own_leaf(lc)
    t0 = time.perf_counter()
    pl, nl = context_needs(pts, own, lc.center, lc.half, lc.depth, OV, lc.knn)
    r["t_live_context_needs_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    pc, nc = context_needs_cached(ipc2, lc)
    r["t_cached_context_needs_s"] = time.perf_counter() - t0
    r["needs_equal"] = eq(np.asarray(pl, np.int64), np.asarray(pc, np.int64)) and eq(np.asarray(nl, np.int64),
                                                                                       np.asarray(nc, np.int64))
    r["_geo"] = (gl, gc, gd, idx, pts)
    return r


def decode_check(model, geos, z, dev, chunk=1 << 20, cpu_model=None):
    """Context decode with live vs cached (CPU u) vs cached (GPU u) pairs; tokens from each batch."""
    import torch
    gl, gc, gd, idx, _ = geos
    bl = to_device(collate([with_values(gl, idx, z)]), dev)
    bc = to_device(collate([with_values(gc, idx, z)]), dev)
    bd = fill_pou_on_device(to_device(collate([with_values(gd, idx, z)]), dev))
    out = {}
    with torch.no_grad():
        tl = model.tokens(bl["leaf_pos"], bl["leaf_val"], bl["leaf_mask"], graph=bl)
        tc = model.tokens(bc["leaf_pos"], bc["leaf_val"], bc["leaf_mask"], graph=bc)
        out["tokens_equal"] = bool(torch.equal(tl[1], tc[1]) and torch.equal(tl[2], tc[2]) and torch.equal(tl[0], tc[0]))
        rl = model.decode(tl[0], bl, chunk=chunk)
        rl2 = model.decode(tl[0], bl, chunk=chunk)
        rc = model.decode(tc[0], bc, chunk=chunk)
        rd = model.decode(tc[0], bd, chunk=chunk)
    out["gpu_maxabs_cached_vs_live"] = float((rc - rl).abs().max())
    out["gpu_maxabs_gpu_u_vs_live"] = float((rd - rl).abs().max())
    out["gpu_maxabs_live_vs_live"] = float((rl2 - rl).abs().max())
    out["gpu_bitwise_cached_eq_live"] = bool(torch.equal(rc, rl))
    if cpu_model is not None:
        cpu = torch.device("cpu")
        blc, bcc = to_device(bl, cpu), to_device(bc, cpu)
        with torch.no_grad():
            zc = tl[0].cpu()
            a = cpu_model.decode(zc, blc, chunk=chunk)
            b = cpu_model.decode(zc, bcc, chunk=chunk)
        out["cpu_maxabs_cached_vs_live"] = float((a - b).abs().max())
        out["cpu_bitwise_equal"] = bool(torch.equal(a, b))
    return out, rl.float().cpu().numpy()


def stale_test(out_root):
    """Copy a small shard, build its sidecar, rewrite the copy (new `created`, same size) -> stale -> live fallback."""
    import h5py
    src_ds = JTEST / "vtkhdf_15586849" / "team24"
    root = Path(out_root) / "stale_root"
    if root.exists():
        shutil.rmtree(root)
    shutil.copytree(src_ds, root / "team24")
    ds = JointDataset("team24", root=root)
    g, _, _ = ds._geom_file("test", 0)
    path = Path(g.path)
    res = {}
    rec = build_sidecar(path, 16, OV, dataset_dir=ds.dir)
    res["fresh"] = sidecar_status(path, 16, OV)
    pou = PouCache(ds, OV)
    res["fresh_source"] = pou.pairs("test", 0, 16).source
    size0 = path.stat().st_size
    with h5py.File(path, "r+") as f:
        c = f.attrs["created"]
        f.attrs["created"] = "1999-01-01T00:00:00" if c != "1999-01-01T00:00:00" else "1999-01-01T00:00:01"
    res["same_size_after_rewrite"] = path.stat().st_size == size0
    res["after_rewrite"] = sidecar_status(path, 16, OV)
    ds2 = JointDataset("team24", root=root)
    with warnings.catch_warnings(record=True) as wlist:
        warnings.simplefilter("always")
        pou2 = PouCache(ds2, OV)
        ip = pou2.pairs("test", 0, 16)
    res["after_rewrite_source"] = ip.source
    res["warned"] = [str(w.message)[:160] for w in wlist]
    # rebuild -> valid again
    rec2 = build_sidecar(path, 16, OV, dataset_dir=ds.dir)
    res["rebuilt"] = (not rec2["skipped"], sidecar_status(path, 16, OV))
    res["skip_when_valid"] = build_sidecar(path, 16, OV, dataset_dir=ds.dir)["skipped"]
    res["build_rec"] = {k: rec[k] for k in ("bytes", "n_points", "build_s")}
    shutil.rmtree(root)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(SCRATCH / "ariadne" / "pou_validate"))
    ap.add_argument("--cases", default="cone,cone_train,awa,crash,team24,seq,crm,stale")
    ap.add_argument("--procs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    ap.add_argument("--no-decode", action="store_true")
    a = ap.parse_args()
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(max(1, a.procs))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    cone_root = JOINT if (JOINT / "cone2d" / "_COMPLETE").exists() else JTEST / "vtkhdf_15583533"
    cases = {
        "cone": dict(ds="cone2d", root=cone_root, split="test", items="spread3", n_max=[16, 32, 64], phases=[0],
                     model="cone"),
        "cone_train": dict(ds="cone2d", root=cone_root, split="train", items="spread2", n_max=[16], phases=[0]),
        "awa": dict(ds="awa2d_csin", root=JOINT, split="test", items=[0], n_max=[16, 32, 64], phases=[0, 3, 7]),
        "crash": dict(ds="shift_crash", root=JTEST / "vtkhdf_15583488", split="test", items=[0], n_max=[16, 32, 64],
                      phases=[0]),
        "team24": dict(ds="team24", root=JTEST / "vtkhdf_15586849", split="test", items=[0], n_max=[8, 16, 32, 64],
                       phases=[0]),
        "seq": dict(ds="seq2d_squarecloud", root=JTEST / "vtkhdf_15583531", split="test", items=[0], n_max=[16, 32, 64],
                    phases=[0]),
        "crm": dict(ds="nasa_crm", root=out / "data", split="test", items=[0], n_max=[24, 16], phases=[0, 1],
                    model="crm"),
    }
    want = [c for c in a.cases.split(",") if c]
    if "crm" in want:
        make_crm_mini(out / "data")
    pool = make_pool(a.procs)
    report = dict(cone_root=str(cone_root), device=str(dev), cases={})
    models = {}
    for cname in [c for c in want if c in cases]:
        c = cases[cname]
        ds = JointDataset(c["ds"], root=c["root"])
        n_it = ds.n_items(c["split"])
        items = c["items"]
        if isinstance(items, str):
            k = int(items[len("spread"):])
            items = np.linspace(0, n_it - 1, k).round().astype(int).tolist()
        sroot = out / f"sc_{cname}"
        # build the sidecars of the files holding these items
        files = sorted({ds._geom_file(c["split"], i)[0].path for i in items})
        brec = []
        for fpath in files:
            for n in c["n_max"]:
                rec = build_sidecar(fpath, n, OV, pool=pool, dataset_dir=ds.dir, sidecar_dataset_dir=sroot / c["ds"])
                brec.append(rec)
                log(f"[{cname}] sidecar {rec['file']} n{n}: {'skipped' if rec['skipped'] else 'built'} "
                    f"{rec.get('bytes', 0) / 1e6:.2f} MB, {rec.get('n_geoms')} geoms, {rec.get('n_points')} pts, "
                    f"geom search mean {rec.get('geom_search_s_mean', float('nan')):.2f} s")
        pou = PouCache(ds, OV, sidecar_root=sroot)
        crep = dict(dataset=c["ds"], root=str(c["root"]), split=c["split"], items=items, builds=brec, checks=[])
        for i in items:
            for n in c["n_max"]:
                for ph in c["phases"]:
                    r = check_item(ds, pou, c["split"], i, n, ph, dev, rng)
                    geos = r.pop("_geo", None)
                    # decode
                    if geos is not None and not a.no_decode and c.get("model") and \
                            ((c["model"] == "cone" and n == 16) or (c["model"] == "crm" and n == 24)):
                        from ariadne.model.patch_context_decoder import load_context_model
                        mk = c["model"]
                        if mk not in models:
                            path = AE / ("CtxDec_cone" if mk == "cone" else "CtxDec_nasa_crm_ftenc") / "ckpt.pt"
                            models[mk] = (load_context_model(str(path), dev), load_context_model(str(path), torch.device("cpu")),
                                          str(path))
                        model, cmodel, mpath = models[mk]
                        it = ds.item(c["split"], i)
                        vals = it["values"]
                        from ariadne.dataloader.pointcloud_patches import field_stats, make_source
                        if mk == "crm":
                            st = field_stats(make_source("nasa_crm"), fields=list(ds.fields))
                        else:
                            st = {f: ds.norm[f] for f in ds.fields}
                        dec = {}
                        num = den = 0.0
                        for fi, f in enumerate(ds.fields[:2] if mk == "cone" else ds.fields):
                            mu, sd = float(st[f][0]), float(st[f][1])
                            v = vals[:, fi].astype(np.float64)
                            z = ((v - mu) / sd).astype(np.float32)
                            dres, rz_live = decode_check(model, geos, z, dev, cpu_model=cmodel)
                            rz = np.empty(len(v)); rz[geos[0]["q_gidx"]] = rz_live
                            rec_ = v + sd * (rz - z.astype(np.float64))
                            dres["relL1_live_pct"] = float(100 * np.abs(rec_ - v).sum() / np.abs(v).sum())
                            dec[f] = dres
                        r["decode"] = dict(model=mpath, per_field=dec)
                    crep["checks"].append(r)
                    flags = {k: r.get(k) for k in ("pairs_equal", "set_equal_sampled", "batch_equal", "gpu_u_equal",
                                                   "window_equal", "needs_equal")}
                    log(f"[{cname}] {c['split']}[{i}] n{n} p{ph}: {r.get('n_points')} pts, {r.get('n_leaves')} leaves, "
                        f"{r.get('pairs_per_point', float('nan')):.2f} pairs/pt; {flags}; live search "
                        f"{r.get('t_live_search_s', float('nan')):.3f} s vs cached {r.get('t_cached_load_s', float('nan')):.3f} s"
                        + (f"; ERROR {r['error']}" if "error" in r else ""))
                    if "decode" in r:
                        for f, d in r["decode"]["per_field"].items():
                            log(f"      decode {f}: {d}")
        report["cases"][cname] = crep
        (out / "report.json").write_text(json.dumps(report, indent=1, default=str))
    if pool is not None:
        pool.close()
    if "stale" in want:
        report["stale_test"] = stale_test(out)
        log(f"[stale] {report['stale_test']}")
    # summary
    allc = [r for c in report["cases"].values() for r in c["checks"]]
    keys = ("pairs_equal", "set_equal_sampled", "batch_equal", "gpu_u_equal", "window_equal", "needs_equal")
    report["summary"] = {k: f"{sum(bool(r.get(k)) for r in allc)}/{len(allc)}" for k in keys}
    report["summary"]["errors"] = [f"{c}:{r.get('item')}:{r.get('n_max')}" for c, cr in report["cases"].items()
                                   for r in cr["checks"] if "error" in r]
    (out / "report.json").write_text(json.dumps(report, indent=1, default=str))
    log(json.dumps(report["summary"], indent=1))


if __name__ == "__main__":
    main()
