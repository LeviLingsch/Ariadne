#!/usr/bin/env python
"""A learned point-cloud geometry codec (SparsePCGC, Wang et al., TPAMI 2022, published pretrained weights) next to
G-PCC and Draco in the geometry rate-distortion study (geometry_rd_public.py; 5 Nov 2026).

Same items, rotations, voxelisation and metric as geometry_rd_public.py baselines:
  export  (this env)   the items of geometry_rd_public.select_items / load_item (seeded test items, the corpus shapes
                       randomly rotated), each voxelised at depths D = D0 + rel with geometry_rd_public.voxels
                       (D0 = round(log2(extent / s))) -> <inp>/<dataset>_<item>.npz (Q<D> int32, D0, n_points, lo, ext)
  (code)  (venv_me)    sparsepcgc_code.py, `python -I`: encode + decode every depth x mode -> <coded>/<dataset>_<item>.npz
  score   (this env)   decoded voxel centres lo + (Q + 1/2) * extent / 2^D scored with geometry_rd_public.score against
                       the item's true surface (mesh_field / cfd_truth), like the G-PCC octree rows; plus the decoder-side
                       MLS projection of geometry_rd_public.mls (as G-PCC + MLS, no bits)
                       -> <out>/<dataset>_<item>.json, rows with method "SparsePCGC" / "SparsePCGC + MLS" in the
                       baselines() row format (+ mode, rel, depth, enc_s, dec_s, base_ok)
geometry_rd_public.py report --learned <out> then reads each method off its own operational curve at Ariadne's rate.

  JOINT_REGISTRY=ariadne/joint/registry_new_shapes.yaml python scripts/joint/learned_pcc_baseline.py export \\
      --runs abc:24,thingi10k:24,gso:24 --inp $TMPDIR/inp
  $L/venv_me/bin/python -I scripts/joint/sparsepcgc_code.py --root $L/ext/SparsePCGC --ckpts $L/weights_sparsepcgc/ckpts \\
      --inp $TMPDIR/inp --out $L/coded
  python scripts/joint/learned_pcc_baseline.py score --runs abc:24,thingi10k:24,gso:24 --coded $L/coded --out $L/rows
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


def load_module(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


GR = load_module("geometry_rd_public", HERE / "geometry_rd_public.py")
log = GR.log


def items(runs, seed):
    from ariadne.joint.format import JointDataset
    for spec in runs.split(","):
        name, sel = spec.split(":", 1)
        for i in GR.select_items(JointDataset(name), name, sel, seed):
            yield name, int(i)


def export(a):
    from ariadne.joint.registry import load_registry
    reg = load_registry()
    inp = Path(a.inp)
    inp.mkdir(parents=True, exist_ok=True)
    rels = [int(x) for x in a.rel.split(",") if x]
    for name, i in items(a.runs, a.seed):
        f = inp / f"{name}_{i}.npz"
        if f.exists():
            continue
        t0 = time.time()
        _, it, _, _, _, info = GR.load_item(name, i, reg, a.seed, a.meshes)
        P, s = it.P, it.sbar
        lo, ext = P.min(0), it.ext
        D0 = int(round(np.log2(ext / s)))
        Q = {}
        for k in rels:
            D = D0 + k
            if 1 <= D <= 20:
                Q[f"Q{D}"] = GR.voxels(P, lo, ext, D)[0].astype(np.int32)
        np.savez(f, D0=D0, n_points=len(P), lo=lo, ext=ext, sbar=s, **Q)
        log(f"export {name} {i}: {len(P):,} pts, D0 {D0}, voxels "
            + " ".join(f"{k[1:]}:{len(v):,}" for k, v in Q.items()) + f" ({time.time() - t0:.0f} s)")


def score(a):
    from ariadne.joint.patch_cache import build_patch_cache
    from ariadne.joint.registry import load_registry
    LS = load_module("levelset_geometry", HERE / "levelset_geometry.py")
    reg = load_registry()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, i in items(a.runs, a.seed):
        f, g = out / f"{name}_{i}.json", Path(a.coded) / f"{name}_{i}.npz"
        if f.exists() or not g.exists():
            if not g.exists():
                log(f"{name} {i}: not coded yet ({g})")
            continue
        t0 = time.time()
        z = np.load(g)
        meta = json.loads(str(z["meta"]))
        ds, it, mesh, (bd, md, kn), shape, info = GR.load_item(name, i, reg, a.seed, a.meshes)
        P, N, s = it.P, len(it.P), it.sbar
        lo, ext = P.min(0), it.ext
        D0 = int(round(np.log2(ext / s)))
        if D0 != meta["D0"] or N != meta["n_points"]:
            raise SystemExit(f"{name} {i}: coded item (D0 {meta['D0']}, {meta['n_points']} pts) differs from the item "
                             f"(D0 {D0}, {N} pts)")
        lc = build_patch_cache(P, (32,), bd, md, kn, key=f"rd_{name}_{i}")[(32, 0)]
        _, _, own, two = LS.leaf_info(lc, it.N, N, 70.0)
        two_pt = two[own]
        rows = []
        for r in meta["rows"]:
            Qd = z[f"D{r['setting']}"]
            cell = ext / (1 << r["depth"])
            X = lo + (Qd.astype(np.float64) + 0.5) * cell
            kw = dict(setting=r["setting"], mode=r["mode"], rel=r["rel"], depth=r["depth"], rho=r.get("rho", 1.0),
                      base_ok=r["base_ok"],
                      enc_s=r["enc_s"], dec_s=r["dec_s"], voxels_in=r["voxels_in"], voxels_out=r["voxels_out"],
                      base_voxels=r["base_voxels"])
            q = None
            for method, Y in ((a.name, X), (f"{a.name} + MLS", GR.mls(X) if len(X) >= 4 else None)):
                if Y is None:
                    continue
                t1 = time.time()
                row = dict(method=method, bits=float(r["bits"]), bits_per_point=float(r["bits"] / N), **kw,
                           **GR.score(mesh, np.asarray(Y, np.float64), P, s, two_pt))
                row["score_s"] = time.time() - t1
                rows.append(row)
                q = q or row
            log(f"  {name} {i} {r['setting']:12s} {q['bits_per_point']:7.2f} b/pt | acc "
                f"{q['acc'] if q['acc'] is None else round(q['acc'], 4)} stray {100 * q['stray']:.2f}% "
                f"comp {q['comp']:.3f} missed {100 * q['missed']:.2f}% | {q['n_samples']:,} pts")
        res = dict(dataset=name, item=int(i), n_points=int(N), sbar=float(s), native_depth=D0, shape=shape, rows=rows,
                   seconds=time.time() - t0, codec="SparsePCGC (NJUVISION/SparsePCGC, pretrained dense / dense_1stage "
                   "/ dense_slne)", device=meta["device"], torch=meta["torch"], implementation=meta.get("codec"),
                   max_mem_gb=meta["max_mem_gb"], **info)
        f.write_text(json.dumps(res, indent=1))
        log(f"{name} {i}: {N:,} pts, D0 {D0}, {len(rows)} rows, {time.time() - t0:.0f} s")
    log("done")


MODE_SCALES = {"lossless": 0, "sr1": 1, "sr2": 2, "sr3": 3, "ae": 1, "ae_sr1": 2, "ae_sr2": 3}


def container_bits(Qd_lossless, depth, base_depth, min_num=32):
    """Bits of SparsePCGC's container (not payload) for a lossless base coded at base_depth: the outer count + one
    32-bit length per stream (BasicCoder.pack_bitstream) and, per coded scale, the 8-group count + 8 lengths
    (UpSampler8Stage.pack_bitstream: 36 bytes). The scales follow from the voxel set (max-pool until <= 32 voxels);
    the set at base_depth is the decoded lossless set at depth floor-divided (voxel cells nest)."""
    x = np.unique(np.asarray(Qd_lossless, np.int64) >> (depth - base_depth), axis=0)
    n = 0
    while len(x) > min_num:
        x = np.unique(x >> 1, axis=0)
        n += 1
    return 8 * (4 + 4 * (n + 1)) + 8 * 36 * n


def augment(a):
    """Sensitivity rows (idempotent): "<method> (payload)" = the same decoded set and metrics, bits without the
    container fields (container_bits), i.e. what a lean container would cost (the AE stream's 16-byte header, the
    raw <= 32 coarsest voxels and the 32-bit voxel counts stay)."""
    for f in sorted(Path(a.out).glob("*.json")):
        js = json.loads(f.read_text())
        z = np.load(Path(a.coded) / f"{f.stem}.npz")
        rows = [r for r in js["rows"] if not r["method"].endswith("(payload)")]
        extra, memo = [], {}
        for r in rows:
            sub = MODE_SCALES[r["mode"]]
            key = (r["rel"], sub)
            if key not in memo:
                memo[key] = container_bits(z[f"Dlossless@{r['rel']:+d}"], r["depth"], r["depth"] - sub)
            cb = memo[key]
            q = dict(r, method=f"{r['method']} (payload)", container_bits=cb, bits=r["bits"] - cb,
                     bits_per_point=(r["bits"] - cb) / js["n_points"])
            extra.append(q)
        js["rows"] = rows + extra
        f.write_text(json.dumps(js, indent=1))
        log(f"{f.stem}: {len(extra)} payload rows")


def times(a):
    """Per item: the codec's encode / decode time at Ariadne's n_max 32 encoder-token rate (rd_table.json), i.e. of the
    cheapest setting on the codec's Chamfer front at or above that rate (geometry_rd_public examples' rule); G-PCC
    octree's (TMC13 encode + decode wall time incl. file I/O, CPU) by the same rule for context -> <out>/../times_<name>.json
    + a markdown table on stdout."""
    rd = json.loads(Path(a.rd_table).read_text())
    ar = {(r["dataset"], r["item"]): r["bits_per_point"] for r in rd["per_item"]
          if r["n_max"] == 32 and r["kind"] == "encoder"}

    def pick(rows, x):
        front = list({id(r): r for _, r in GR.op_curve(rows)}.values())
        above = [r for r in front if r["bits_per_point"] >= x]
        return min(above, key=lambda r: r["bits_per_point"]) if above else max(front, key=lambda r: r["bits_per_point"])
    res = []
    for f in sorted(Path(a.out).glob("*.json")):
        js = json.loads(f.read_text())
        key = (js["dataset"], js["item"])
        if key not in ar:
            continue
        sp = [r for r in js["rows"] if r["method"] == a.name]
        r = pick(sp, ar[key])
        b = json.loads((Path(a.baselines) / f"{f.stem}.json").read_text())
        g = pick([q for q in b["rows"] if q["method"] == "G-PCC octree"], ar[key])
        res.append(dict(dataset=key[0], item=key[1], n_points=js["n_points"], device=js["device"],
                        ariadne_bpp=ar[key], setting=r["setting"], bpp=r["bits_per_point"], enc_s=r["enc_s"],
                        dec_s=r["dec_s"], sweep_s=float(sum(q["enc_s"] + q["dec_s"] for q in sp)),
                        gpcc_setting=g["depth"], gpcc_bpp=g["bits_per_point"], gpcc_code_s=g["code_s"]))
    Path(a.out).parent.joinpath(f"times_{a.name}.json").write_text(json.dumps(res, indent=1))
    print("| dataset | items | points (mean) | GPU | SparsePCGC encode (s) | decode (s) | settings swept, enc + dec (s) "
          "| G-PCC octree enc + dec (s, CPU) |\n|---|---:|---:|---|---:|---:|---:|---:|")
    for ds in GR.ORDER:
        s = [r for r in res if r["dataset"] == ds]
        if not s:
            continue
        med = lambda k: float(np.median([r[k] for r in s]))                     # noqa: E731
        devs = sorted({r["device"].replace("NVIDIA ", "").replace("GeForce ", "") for r in s})
        print(f"| {GR.NAME[ds]} | {len(s)} | {np.mean([r['n_points'] for r in s]):,.0f} | {', '.join(devs)} | "
              f"{med('enc_s'):.2f} | {med('dec_s'):.2f} | {med('sweep_s'):.0f} | {med('gpcc_code_s'):.2f} |")


def lossless(a):
    """The domain-shift check: SparsePCGC's lossless coder vs G-PCC octree (both lossless for the SAME voxel set) per
    depth relative to D0; --coded may list several dirs (pretrained, fine-tuned) -> markdown on stdout"""
    dirs = [d for d in a.coded.split(",") if d]
    acc = {}
    for j, d in enumerate(dirs):
        for f in sorted(Path(d).glob("*.npz")):
            ds = f.stem.rsplit("_", 1)[0]
            meta = json.loads(str(np.load(f)["meta"]))
            b = json.loads((Path(a.baselines) / f"{f.stem}.json").read_text())
            g = {r["rel"]: r["bits"] for r in b["rows"] if r["method"] == "G-PCC octree"}
            for r in meta["rows"]:
                if r["mode"] == "lossless" and r["rel"] in g:
                    acc.setdefault((ds, r["rel"]), [[] for _ in dirs])[j].append(
                        (r["bits"] / g[r["rel"]], g[r["rel"]] / r["voxels_in"], r["voxels_in"] / meta["n_points"]))
    print("| dataset | depth | voxels / point | G-PCC bits / voxel | " + " | ".join(
        f"SparsePCGC{'' if j == 0 else ' (' + Path(d).name + ')'} / G-PCC bits" for j, d in enumerate(dirs)) + " |")
    print("|---|---:|---:|---:|" + "---:|" * len(dirs))
    for ds in GR.ORDER:
        for k in sorted({kk for (d_, kk) in acc if d_ == ds}):
            v = acc[(ds, k)]
            base = np.array(v[0])
            cells = [f"{np.exp(np.log(np.array(x)[:, 0]).mean()):.2f} ({len(x)})" if x else "–" for x in v]
            print(f"| {GR.NAME[ds]} | D0{k:+d} | {base[:, 2].mean():.2f} | {base[:, 1].mean():.2f} | " + " | ".join(cells)
                  + " |")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["export", "score", "augment", "times", "lossless"])
    ap.add_argument("--rd-table", default=str(REPO / "renders" / "geometry_rd_public" / "rd_table.json"))
    ap.add_argument("--baselines", default="/path/to/scratch/ariadne/geometry_rd_public/baselines")
    ap.add_argument("--runs", default="abc:24,thingi10k:24,gso:24")
    ap.add_argument("--rel", default="-4,-3,-2,-1,0,1,2", help="export: voxelisation depths relative to D0")
    ap.add_argument("--meshes", default="/path/to/scratch/ariadne/shapes/meshes")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--inp", default="", help="export: output dir of the voxelised items")
    ap.add_argument("--coded", default="/path/to/scratch/ariadne/learned_pcc/coded")
    ap.add_argument("--out", default="/path/to/scratch/ariadne/learned_pcc/rows")
    ap.add_argument("--name", default="SparsePCGC", help="score: the method name (fine-tuned weights: SparsePCGC-ft)")
    a = ap.parse_args()
    {"export": export, "score": score, "augment": augment, "times": times, "lossless": lossless}[a.mode](a)


if __name__ == "__main__":
    main()
