#!/usr/bin/env python
"""Standard point-cloud codecs on the items of scripts/joint/geometry_codec.py, scored with the same metrics.

  Draco   Google Draco point-cloud coding (DracoPy, compression level 10): positions quantised to q bits over the
          bounding box, kd-tree coded; keeps every point.
  G-PCC   MPEG G-PCC reference software TMC13 (v23): the points voxelised at depth D (cell size extent / 2^D, duplicates
          merged), then (a) octree coding, lossless for the voxelised cloud, or (b) trisoup coding (triangle soups in
          nodes of 2^t voxels, lossy), decoded points mapped to voxel centres.
Also writes the rows "Bg<b>" / "Bglitg<b>": route B with its coarse sites coded by G-PCC's octree (the same voxelised cloud
at depth b) instead of the uncompressed octree count, plus its tokens.

  python scripts/joint/geometry_codec_baselines.py --dir $SCRATCH/ariadne/geometry_codec --run nasa_crm_22
Needs: DracoPy on PYTHONPATH ($SCRATCH/ariadne/tools/pylib) and tmc3 ($SCRATCH/ariadne/tools/mpeg-pcc-tmc13).
Output: <dir>/<run>_codecs.json (rows in geometry_codec.py's schema).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TOOLS = Path(os.environ.get("SCRATCH", "/path/to/scratch")) / "ariadne" / "tools"
TMC3 = TOOLS / "mpeg-pcc-tmc13" / "build" / "tmc3" / "tmc3"
sys.path.insert(0, str(TOOLS / "pylib"))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def write_ply(path, Q):
    with open(path, "w") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(Q)}\nproperty float x\nproperty float y\n"
                f"property float z\nend_header\n")
        np.savetxt(f, Q, fmt="%d")


def read_ply(path):
    with open(path, "rb") as f:
        n, hdr = 0, 0
        while True:
            line = f.readline().decode("ascii", "replace").strip()
            hdr += 1
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            if line == "end_header":
                break
        data = np.loadtxt(f, max_rows=n, ndmin=2)
    return data[:, :3]


def gpcc(Q, trisoup=0, tmp=None):
    """Integer voxel coordinates -> (bytes, decoded integer coordinates)."""
    with tempfile.TemporaryDirectory(dir=tmp) as td:
        src, bit, dec = Path(td) / "in.ply", Path(td) / "out.bin", Path(td) / "dec.ply"
        write_ply(src, Q)
        enc = [str(TMC3), "--mode=0", f"--uncompressedDataPath={src}", f"--compressedStreamPath={bit}",
               "--disableAttributeCoding=1", "--mergeDuplicatedPoints=1", "--srcUnitLength=1", "--inputScale=1",
               f"--trisoupNodeSizeLog2={int(trisoup)}"]
        r = subprocess.run(enc, capture_output=True, text=True)
        if r.returncode != 0 or not bit.exists():
            raise RuntimeError(f"tmc3 encode failed: {r.stdout[-800:]} {r.stderr[-800:]}")
        r = subprocess.run([str(TMC3), "--mode=1", f"--compressedStreamPath={bit}", f"--reconstructedDataPath={dec}",
                            "--outputBinaryPly=0"], capture_output=True, text=True)
        if r.returncode != 0 or not dec.exists():
            raise RuntimeError(f"tmc3 decode failed: {r.stdout[-800:]} {r.stderr[-800:]}")
        return bit.stat().st_size, read_ply(dec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--run", required=True, help="<dataset>_<item> of geometry_codec.py")
    ap.add_argument("--draco-bits", default="8,9,10,11,12,13,14,16")
    ap.add_argument("--gpcc-depth", default="7,8,9,10,11,12,13,14")
    ap.add_argument("--trisoup", default="10:2,10:3,11:2,11:3,12:3,12:4")
    ap.add_argument("--normals", choices=["pca", "source"], default=None,
                    help="accuracy-metric normals (geometry_codec.py --normals); default: the run's own "
                         "(metric_normals in <run>.json, pca for older runs); a mismatch with the run is refused")
    ap.add_argument("--reuse", default=None,
                    help="optional: a directory whose <run>_codecs.json already holds the Draco / G-PCC rows of the same "
                         "item (same truth: point count and extent checked); they are copied instead of re-coded and "
                         "only the Bg rows of --dir's run are recomputed")
    a = ap.parse_args()
    GC = load_module("geometry_codec", HERE / "geometry_codec.py")
    import DracoPy
    d = Path(a.dir)
    js = json.loads((d / f"{a.run}.json").read_text())
    tz = np.load(d / f"{a.run}_truth.npz")
    P = tz["P"].astype(np.float64)
    N, ext = len(P), float(js["extent"])
    lo = P.min(0)
    run_normals = js.get("metric_normals", "pca")
    normals = a.normals or run_normals
    if normals != run_normals:
        raise SystemExit(f"--normals {normals}: the run {a.run} was scored with {run_normals} normals (its Bg rows "
                         f"would mix metrics)")
    surf = GC.Surface(P, metric_normals=GC.source_normals(js["dataset"], int(js["item"]), P)[0]
                      if normals == "source" else None)
    rows = []

    def record(X, bits, info):
        d1, d2 = surf.errors(X)
        comp = surf.completeness(X)
        info.update(bits_per_point=float(bits / N), side_bits=float(bits), token_bits=0.0, decoded_points=int(len(X)),
                    accuracy_D2=GC.stats(d2, surf.sbar, ext), accuracy_D1=GC.stats(d1, surf.sbar, ext),
                    completeness_D1=GC.stats(comp, surf.sbar, ext))
        rows.append(info)
        print(f"{time.strftime('%H:%M:%S')}   {info['tag']:12s} {bits / N:7.2f} bits/pt | D2 mean "
              f"{info['accuracy_D2']['mean']:.3f} p99 {info['accuracy_D2']['p99']:.3f} | completeness "
              f"{info['completeness_D1']['mean']:.3f} | {len(X):,} pts", flush=True)

    reuse = None
    if a.reuse and (Path(a.reuse) / f"{a.run}_codecs.json").exists():
        reuse = json.loads((Path(a.reuse) / f"{a.run}_codecs.json").read_text())
        if reuse["n_points"] != N or abs(reuse["extent"] - ext) > 1e-9 * ext:
            raise SystemExit(f"--reuse {a.reuse}: a different item ({reuse['n_points']} points, extent {reuse['extent']})")
        if reuse.get("metric_normals", "pca") != normals:
            raise SystemExit(f"--reuse {a.reuse}: its rows were scored with {reuse.get('metric_normals', 'pca')} normals")
        rows += [r for r in reuse["rows"] if r["route"] in ("Draco", "G-PCC octree", "G-PCC trisoup")]
        print(f"reusing {len(rows)} Draco / G-PCC rows from {a.reuse}", flush=True)
    for q in ([] if reuse else [int(x) for x in a.draco_bits.split(",") if x]):
        buf = DracoPy.encode(P.astype(np.float32), quantization_bits=q, compression_level=10)
        X = np.asarray(DracoPy.decode(buf).points, np.float64)
        record(X, 8 * len(buf), dict(route="Draco", tag=f"D{q}", quantization_bits=q))
    gp = {r["depth"]: r["side_bits"] for r in rows if r["route"] == "G-PCC octree"}
    for D in ([] if reuse else [int(x) for x in a.gpcc_depth.split(",") if x]):
        cell = ext / (1 << D)
        Q = np.unique(np.clip(np.floor((P - lo) / cell).astype(np.int64), 0, (1 << D) - 1), axis=0)
        nbytes, Qd = gpcc(Q)
        Qd = np.unique(np.rint(Qd).astype(np.int64), axis=0)
        lossless = len(Qd) == len(Q) and bool((Qd == Q[np.lexsort(Q.T[::-1])]).all()) if len(Qd) == len(Q) else False
        gp[D] = 8 * nbytes
        record(lo + (Qd + 0.5) * cell, 8 * nbytes, dict(route="G-PCC octree", tag=f"G{D}", depth=D, lossless=lossless))
    for spec in ([] if reuse else [x for x in a.trisoup.split(",") if x]):
        D, t = (int(v) for v in spec.split(":"))
        cell = ext / (1 << D)
        Q = np.unique(np.clip(np.floor((P - lo) / cell).astype(np.int64), 0, (1 << D) - 1), axis=0)
        try:
            nbytes, Qd = gpcc(Q, trisoup=t)
        except RuntimeError as ex:
            print(f"   trisoup {spec} failed: {str(ex)[:300]}", flush=True)
            continue
        record(lo + (Qd + 0.5) * cell, 8 * nbytes, dict(route="G-PCC trisoup", tag=f"T{D}.{t}", depth=D, node_log2=t))
    # route B with its coarse sites coded by G-PCC (same voxelised cloud as G<b>): errors of B, side bits of G<b>
    for r in js["rows"]:
        tag = r["tag"]
        if (tag.startswith("B") and not tag.endswith("x")) and r.get("coarse_bits") in gp:
            b = r["coarse_bits"]
            g = dict(r)
            pre = next(x for x in ("Bnlit", "Blit", "Bn", "B") if tag.startswith(x))
            suffix = tag[len(pre) + len(str(b)):]                   # "" or "n<leaf size>" (geometry_codec --b-nmax)
            g.update(tag=pre + "g" + str(b) + suffix, route=r["route"] + " (G-PCC side)",
                     side_bits=float(gp[b]), bits_per_point=float((gp[b] + r["token_bits"]) / N),
                     side_bits_per_point=float(gp[b] / N))
            rows.append(g)
            print(f"   {g['tag']:12s} {g['bits_per_point']:7.2f} bits/pt (G-PCC side {gp[b] / N:.2f} + tokens "
                  f"{r['token_bits'] / N:.2f}) | D2 mean {g['accuracy_D2']['mean']:.3f}", flush=True)
    out = dict(run=a.run, n_points=N, sbar=surf.sbar, extent=ext, rows=rows, tmc3=str(TMC3),
               draco=f"DracoPy {getattr(DracoPy, '__version__', '?')}, compression_level 10",
               reused_from=None if reuse is None else str(Path(a.reuse) / f"{a.run}_codecs.json"),
               metric_normals=normals)
    (d / f"{a.run}_codecs.json").write_text(json.dumps(out, indent=1))
    print("wrote", d / f"{a.run}_codecs.json", flush=True)


if __name__ == "__main__":
    main()
