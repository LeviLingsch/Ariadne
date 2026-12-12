"""Unit tests of the joint-tokenizer data pipeline on small REAL data (CPU, a few minutes):

  1. registry: loads, validates, and reproduces the existing splits exactly (Riemann, shear, TG, CurvedRiemann, Cone)
  2. patch cache on a real CEU_2D_Cone item: identical to build_cells / canonical / knn_edges, CSR, khop, bytes/pt
  3. points shard round trip: local + shared geometry, f16_affine (train) and f32 (test), caches, stats, finalize
  4. grid shard round trip: RiemannCurved (4 fields) and AWA_2D_Layer (static c), f16 and f32
  5. float16 precision on real items (Cone, Riemann, NASA-CRM, shear) vs the tokenizer's ~1% error scale
  6. end to end: run.py convert (reference converters, --limit-units) -> finalize -> stage_to_local.sh -> read

  python scripts/joint/test_joint_format.py [--out DIR] [--skip-e2e]
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import yaml

P3 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(P3))

from ariadne.dataloader.dataloader import _split_members, _split_members_contiguous  # noqa: E402
from ariadne.dataloader.pointcloud_patches import (RIEMANN_MEMBER_RANGES, ConeSource, NASACRMSource,  # noqa: E402
                                                     build_cells, canonical)
from ariadne.dataloader.region_patches import knn_edges  # noqa: E402
from ariadne.joint.format import (DatasetWriter, JointDataset, decode_fields, encode_fields, finalize,  # noqa: E402
                                    stage_files)
from ariadne.joint.patch_cache import build_patch_cache  # noqa: E402
from ariadne.joint.registry import REGISTRY_PATH, load_registry, resolve_split  # noqa: E402

RES = {}


def ok(name, cond, msg=""):
    RES[name] = bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {msg}", flush=True)
    return cond


# ──────────────────────────────────────────────────────────────────────────────
def test_registry(reg):
    e = reg["riemann2d"]
    sp = resolve_split(e)
    ok("split.riemann", all(np.array_equal(sp[s], np.arange(*RIEMANN_MEMBER_RANGES[s])) for s in sp))
    tr, va, te = _split_members(10000, 0.04, 0.04, 0)
    sp = resolve_split(reg["shear3d"])
    ok("split.shear", np.array_equal(sp["train"], np.sort(tr)) and np.array_equal(sp["val"], np.sort(va))
       and np.array_equal(sp["test"], np.sort(te)) and list(te[:2]) == [3577, 8925],
       f"(test perm starts {list(te[:2])}; region_streams_3d docstring: [3577, 8925, ...])")
    tr, va, te = _split_members_contiguous(10000, 9640)
    sp = resolve_split(reg["tg3d"])
    ok("split.tg", np.array_equal(sp["train"], tr) and np.array_equal(sp["test"], te) and len(sp["val"]) == 180)
    tr, va, te = _split_members(5000, 0.04, 0.04, 0)
    sp = resolve_split(reg["curvedriemann3d"])
    ok("split.curvedriemann", np.array_equal(sp["test"], np.sort(te)) and len(sp["test"]) == 200)
    cone = ConeSource()
    sp = resolve_split(reg["cone2d"], ids=np.arange(len(cone.sample_offsets) - 1))
    ok("split.cone", all(np.array_equal(np.sort(cone.samples[s]), sp[s]) for s in ("train", "val", "test")))
    sp = resolve_split(reg["ewa3d_seismic"])
    ok("split.ewa_last_n", sp["test"][0] == 4760 and sp["val"][0] == 4640 and len(sp["train"]) == 4640)
    sp = resolve_split(reg["alc2d_sin"])
    ok("split.alc_heldout", sp["test"][0] == 14760 and len(sp["calib"]) == 64 and sp["calib"].max() < 14640)
    ids = np.arange(5186)
    sp = resolve_split(reg["shift_crash"], ids=ids)
    ok("split.crash_exclude", not np.isin([657, 658, 686], np.concatenate(list(sp.values()))).any()
       and len(sp["test"]) == 40)
    return cone


# ──────────────────────────────────────────────────────────────────────────────
def test_patch_cache(cone):
    t0 = time.time()
    pts, vals = cone.load_all("train", 0)
    print(f"  cone {cone.describe('train', 0)}: {len(pts)} dedup points, read {time.time() - t0:.1f}s")
    t0 = time.time()
    caches = build_patch_cache(pts.astype(np.float32), (16, 32, 64), base_div=80, n_phases=2, key="cone|test")
    tb = time.time() - t0
    good = True
    nbytes = 0
    for (n, ph), c in caches.items():
        off = None if ph == 0 else c.offset
        ref = build_cells(pts.astype(np.float32), n, 80, 12, offset=off)
        cells = c.to_cells()
        same = all(np.array_equal(getattr(cells, a), getattr(ref, a)) for a in ("idx", "start", "count", "center",
                                                                                 "half", "depth"))
        src, dst, rel, logr = knn_edges(ref.center, ref.half, 12)
        s2, d2, r2, l2 = c.edges()
        same_e = (np.array_equal(src, s2) and np.array_equal(dst, d2) and np.array_equal(rel, r2)
                  and np.array_equal(logr, l2))
        p1, m1, i1 = canonical(pts, ref, n)
        p2, m2, i2 = c.canonical(pts)
        same_c = np.array_equal(p1, p2) and np.array_equal(m1, m2) and np.array_equal(i1, i2)
        c.check(len(pts))
        good &= same and same_e and same_c
        nbytes += c.nbytes
        print(f"  n{n} p{ph}: L={c.n_leaves} E={c.n_edges} deg={c.n_edges / c.n_leaves:.1f} pts/leaf="
              f"{len(pts) / c.n_leaves:.1f} bytes/pt={c.nbytes / len(pts):.1f} leaves={same} edges={same_e} canon={same_c}")
    c = caches[(16, 0)]
    k1 = c.khop([0], 1)
    ok("cache.equal_build_cells_knn_canonical", good, f"(build {tb:.1f}s for 3 sizes x 2 phases)")
    ok("cache.khop", set(k1.tolist()) == {0} | set(c.in_neighbors(0).tolist()))
    per_pt = sum(caches[(n, 0)].nbytes for n in (16, 32, 64)) / len(pts)
    print(f"  patch cache (n16+n32+n64, one phase): {per_pt:.1f} bytes/point")
    RES["cone_bytes_per_point_cache"] = per_pt
    return pts, vals


# ──────────────────────────────────────────────────────────────────────────────
def test_points_roundtrip(root, reg, pts, vals):
    e = reg["cone2d"]
    fields = e["fields"]
    w = DatasetWriter("cone_t", "points", fields, 2, root=root, n_max=(16, 32, 64), base_div=80, n_phases_shared=2,
                      shard_gb=0.001)
    g_local = w.add_geometry(pts)
    x = np.stack([vals[f] for f in fields], 1)
    w.add_point_item("train", g_local, x, member=0, time=1, tag="a")
    w.add_point_item("test", g_local, vals, member=0, time=1, valid=[1, 1, 0, 1], tag="b")
    g_sh = w.add_geometry(pts[:5000], key="fixed")
    g_sh2 = w.add_geometry(pts[:5000], key="fixed")
    x2 = x[:5000] * 2.0
    w.add_point_item("train", g_sh, x2, member=1, time=3)
    w.add_point_item("val", g_sh, x2, member=2, time=3)
    w.close()
    man = finalize("cone_t", root=root, entry=e)
    ds = JointDataset("cone_t", root=root)
    ok("points.counts", ds.n_items("train") == 2 and ds.n_items("test") == 1 and ds.n_items("val") == 1
       and g_sh == g_sh2 and len(man["splits"]["train"]["shards"]) == 2)
    it = ds.item("test", 0)
    ok("points.f32_exact", np.array_equal(it["values"], x.astype(np.float32))
       and list(it["valid"]) == [True, True, False, True] and it["tag"] == "b")
    it = ds.item("train", 0)
    bound = 2.0 ** -11 * np.abs(x - x.mean(0)) + 6e-8 * x.std(0) + 1e-12
    ok("points.f16_bound", (np.abs(it["values"].astype(np.float64) - x) <= bound * 1.01 + 1e-6 * np.abs(x)).all())
    geo = ds.geometry("train", 0)
    ok("points.geometry", np.array_equal(geo.points, pts.astype(np.float32)))
    ref = build_patch_cache(pts.astype(np.float32), (16, 32, 64), 80, n_phases=1, key="x")
    same = True
    for n in (16, 32, 64):
        c = ds.cache("train", 0, n)
        r = ref[(n, 0)]
        same &= all(np.array_equal(getattr(c, a), getattr(r, a)) for a in ("perm", "count", "center", "half", "depth",
                                                                          "edge_ptr", "edge_src"))
    ok("points.cache_roundtrip_local", same)
    c = ds.cache("train", 1, 16, phase=1)                   # shared geometry, phase 1
    r = build_patch_cache(pts[:5000].astype(np.float32), (16,), 80, n_phases=2, key="fixed")[(16, 1)]
    ok("points.cache_roundtrip_shared_phase1", np.array_equal(c.perm, r.perm) and np.array_equal(c.edge_src, r.edge_src)
       and np.allclose(c.offset, r.offset) and ds.n_phases("train", 1) == 2 and ds.n_phases("train", 0) == 1)
    v1 = ds.item("train", 1)["valid"]
    ok("points.auto_invalid_constant", bool(v1[0]) == bool(x2[:, 0].max() > x2[:, 0].min()),
       f"(p of the shared-geometry item constant: {not v1[0]})")
    allv = np.concatenate([x[:, 0]] + ([x2[:, 0]] if v1[0] else []))
    st = man["stats"]["p"]
    ok("points.stats", np.isclose(st["mean"], allv.mean()) and np.isclose(st["std"], allv.std())
       and st["n"] == len(allv) and st["n_invalid_items"] == int(not v1[0]),
       f"(p mean {st['mean']:.5f}, std {st['std']:.5f})")
    z = ds.normalize(ds.item("train", 0)["values"])
    ok("points.normalize", abs(float(z[:, 0].mean()) - (x[:, 0].mean() - st["mean"]) / st["std"]) < 1e-3)
    ok("points.stage_files", len(stage_files("cone_t", ["train", "val"], root)) == 2 + 1 + 3)


# ──────────────────────────────────────────────────────────────────────────────
def test_grid_roundtrip(root, reg):
    e = reg["riemann2d"]
    with h5py.File(e["source"], "r") as h:
        X = np.stack([np.stack([h[f][9760, t] for f in e["fields"]]) for t in range(3)]).astype(np.float32)
    w = DatasetWriter("grid_t", "grid", e["fields"], 2, root=root, grid_shape=[128, 128])
    for t in range(3):
        w.add_grid_item("train", X[t], member=9760, time=t)
        w.add_grid_item("test", X[t], member=9760, time=t)
    w.close()
    finalize("grid_t", root=root, entry=e)
    ds = JointDataset("grid_t", root=root)
    ok("grid.f32_exact", all(np.array_equal(ds.item("test", t)["values"], X[t]) for t in range(3)))
    err = max(float(np.abs(ds.item("train", t)["values"] - X[t]).max() /
                    np.abs(X[t] - X[t].reshape(4, -1).mean(1)[:, None, None]).max()) for t in range(3))
    ok("grid.f16_bound", err <= 2.0 ** -11 * 1.01, f"(max err / max |x - mean| = {err:.2e})")
    ok("grid.norm_reference", tuple(ds.norm["rho"]) == (0.548238, 0.322666))
    ea = reg["awa2d_layer"]
    with h5py.File(ea["source"], "r") as h:
        U = np.stack([h["u"][10272, t] for t in (0, 5)])[:, None].astype(np.float32)
        C = h["c"][10272][None].astype(np.float32)
    w = DatasetWriter("awa_t", "grid", ["u"], 2, root=root, grid_shape=[128, 128], static_fields=["c"])
    for k, t in enumerate((0, 5)):
        w.add_grid_item("train", U[k], member=10272, time=t, static=C)
    w.close()
    man = finalize("awa_t", root=root, entry=ea)
    ds = JointDataset("awa_t", root=root)
    it0, it1 = ds.item("train", 0), ds.item("train", 1)
    h = ds.locate("train", 0)[0]
    ok("grid.static", h["static"].shape[0] == 1 and np.allclose(it0["static"], C, rtol=1e-3)
       and np.array_equal(it0["static"], it1["static"]) and man["stats"]["c"]["n"] == C.size)


# ──────────────────────────────────────────────────────────────────────────────
def f16_errors(xf):
    """xf (F, M) -> per field (relL2, relL1, max|err|/std, rms err/std) of the f16_affine round trip."""
    enc, off, sc = encode_fields(xf, "f16_affine")
    y = decode_fields(enc, off, sc).astype(np.float64)
    x = np.asarray(xf, np.float64)
    d = y - x
    sd = x.std(1) + 1e-30
    return np.stack([np.sqrt((d ** 2).sum(1) / ((x ** 2).sum(1) + 1e-30)), np.abs(d).sum(1) / (np.abs(x).sum(1) + 1e-30),
                     np.abs(d).max(1) / sd, np.sqrt((d ** 2).mean(1)) / sd], 1)


def test_precision(reg, cone_vals):
    rows = {}
    x = np.stack([cone_vals[f] for f in reg["cone2d"]["fields"]])
    rows["cone2d"] = (reg["cone2d"]["fields"], f16_errors(x))
    e = reg["riemann2d"]
    with h5py.File(e["source"], "r") as h:
        X = np.stack([h[f][9760] for f in e["fields"]])          # (F, 21, 128, 128)
    rows["riemann2d (21 t)"] = (e["fields"], np.max([f16_errors(X[:, t].reshape(4, -1)) for t in range(21)], 0))
    crm = NASACRMSource(fields=reg["nasa_crm"]["fields"])
    _, v = crm.load_all("test", 0)
    rows["nasa_crm"] = (reg["nasa_crm"]["fields"], f16_errors(np.stack([v[f] for f in reg["nasa_crm"]["fields"]])))
    e = reg["shear3d"]
    with h5py.File(e["source"], "r") as h:
        X = np.stack([h[f][3577] for f in e["fields"]])           # (3, 5, 64, 64, 64)
    rows["shear3d (5 t)"] = (e["fields"], np.max([f16_errors(X[:, t].reshape(3, -1)) for t in range(5)], 0))
    worst = 0.0
    print("  float16 (f16_affine) round trip, per field: relL2 | relL1 | max|err|/std | rms err/std")
    for name, (fields, err) in rows.items():
        for f, r in zip(fields, err):
            print(f"    {name:18s} {f:20s} {r[0]:.2e} | {r[1]:.2e} | {r[2]:.2e} | {r[3]:.2e}")
            worst = max(worst, r[0], r[1])
    RES["f16_worst_rel_err"] = worst
    ok("precision.f16_below_1e-3", worst < 1e-3, f"(worst relL1/relL2 {worst:.2e} vs tokenizer ~1e-2)")


# ──────────────────────────────────────────────────────────────────────────────
def test_e2e(out, reg):
    raw = yaml.safe_load(open(REGISTRY_PATH))
    t = copy.deepcopy(raw)
    t["datasets"]["riemann2d"]["converter"] = "ariadne.joint.converters._reference:GridNCReference"
    t["datasets"]["cone2d"]["converter"] = "ariadne.joint.converters._reference:ConeReference"
    t["datasets"]["cone2d"]["jobs"]["copy_source"] = False          # never copy 101 GB in a test
    regp = out / "registry_test.yaml"
    regp.write_text(yaml.safe_dump(t, sort_keys=False))
    root = out / "e2e_root"
    env = dict(os.environ, PYTHONPATH=f"{P3}:{os.environ.get('PYTHONPATH', '')}", TMPDIR="")
    run = [sys.executable, "-m", "ariadne.joint.run"]
    for ds, lim in (("riemann2d", 2), ("cone2d", 2)):
        for cmd in (["convert", "--dataset", ds, "--task", "0", "--n-tasks", "4", "--limit-units", str(lim)],
                    ["finalize", "--dataset", ds, "--allow-missing"]):
            r = subprocess.run(run + cmd + ["--registry", str(regp), "--root", str(root)], env=env,
                               capture_output=True, text=True)
            if r.returncode:
                print(r.stdout, r.stderr)
            ok(f"e2e.{ds}.{cmd[0]}", r.returncode == 0)
    dest = out / "e2e_local"
    if dest.exists():
        shutil.rmtree(dest)
    r = subprocess.run(["bash", str(P3 / "scripts/joint/stage_to_local.sh"), "--datasets", "riemann2d,cone2d",
                        "--splits", "train,val", "--root", str(root), "--dest", str(dest)],
                       env=dict(env, JOINT_REGISTRY=str(regp)), capture_output=True, text=True)
    print("  " + r.stderr.strip().replace("\n", "\n  "))
    ok("e2e.stage", r.returncode == 0 and r.stdout.strip().splitlines()[-1] == str(dest))
    r2 = subprocess.run(["bash", str(P3 / "scripts/joint/stage_to_local.sh"), "--datasets", "riemann2d,cone2d",
                         "--splits", "train,val", "--root", str(root), "--dest", str(dest)],
                        env=dict(env, JOINT_REGISTRY=str(regp)), capture_output=True, text=True)
    ok("e2e.stage_idempotent", r2.returncode == 0 and "already staged" in r2.stderr)
    a, b = JointDataset("riemann2d", root=root), JointDataset("riemann2d", root=dest)
    ok("e2e.read_local", a.n_items("train") == b.n_items("train") > 0
       and np.array_equal(a.item("train", 0)["values"], b.item("train", 0)["values"]))
    c = JointDataset("cone2d", root=dest)
    lc = c.cache("train", 0, 32)
    geo = c.geometry("train", 0)
    lc.check(len(geo.points))
    m = json.loads((root / "cone2d" / "manifest.json").read_text())
    ok("e2e.cone_manifest", m["splits"]["train"]["n_items"] == 2 and m["source"]["kind"] == "file"
       and len(m["source"]["header_md5"]) == 32, f"(cone train items {m['splits']['train']['n_items']})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.environ.get("JOINT_TEST_OUT", "/tmp/joint_test"))
    ap.add_argument("--skip-e2e", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    reg = load_registry()
    t0 = time.time()
    cone = test_registry(reg)
    pts, vals = test_patch_cache(cone)
    test_points_roundtrip(out / "root", reg, pts, vals)
    test_grid_roundtrip(out / "root", reg)
    test_precision(reg, vals)
    if not a.skip_e2e:
        test_e2e(out, reg)
    fails = [k for k, v in RES.items() if v is False]
    print(json.dumps({k: v for k, v in RES.items()}, indent=1, default=float))
    print(f"{len(fails)} failures in {time.time() - t0:.0f}s: {fails}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
