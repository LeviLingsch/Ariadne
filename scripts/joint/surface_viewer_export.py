#!/usr/bin/env python
"""Export mesh_models_render.py decode outputs (with --store-closest) for the browser surface viewer (22 Oct 2026).

Per item and label, the decoded zero-level surface is simplified by vertex clustering (vtkQuadricClustering) to about
--target triangles; every kept vertex takes the error and the offset from the truth of its nearest ORIGINAL vertex, so
colours and the amplification show the decoded surface's own error, not the simplified one's. The true surface is
simplified the same way (error 0). One gzipped binary per surface + manifest.json:
  'ARV1', nV u32, nF u32, lo f32x3, ext f32, s f32 | pos u16 (nV, 3) over the box lo + [0, ext] | offset i16 (nV, 3) in
  1e-3 spacings | error u16 (nV) in 1e-3 spacings | pad to 4 | faces u32 (nF, 3)

  python scripts/joint/surface_viewer_export.py --src <render_cfd_recipe> --items drivaernet:76,superwing:507 --out <dir>
"""
from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np

TITLES = {
    "truth": "True surface",
    "exact_cfd": "Exact field, built from the points",
    "exact_cfd_tri": "Exact field, distance to the triangulated surface",
    "cfd_prev": "Previous CFD model (trained on SuperWing + DrivAerNet)",
    "corpus_signed": "Previous shape-corpus model (24k steps)",
    "recipe_points": "New recipe, point field",
    "recipe_surface": "New recipe, triangulated-surface field",
    "exact_mesh_signed": "Exact field, signed distance to the mesh",
    "recipe_mesh": "New recipe (vertex + fill leaves, gradient 0.3, 96k)",
    "recipe_latsurf": "Run B: new recipe + lattice and surface carriers",
    "recipe_latsurf_points": "Run B (lattice + surface carriers), point field",
}
NAMES = {"drivaernet": "DrivAerNet++", "superwing": "SuperWing", "nasa_crm": "NASA CRM", "abc": "ABC", "thingi10k": "Thingi10K",
         "gso": "GSO"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def cluster(V, F, target):
    """vtkQuadricClustering to about `target` triangles -> (V, F)."""
    import pyvista as pv
    import vtk
    lo, hi = V.min(0), V.max(0)
    ext = hi - lo
    area = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1).sum()
    cell = np.sqrt(2.0 * area / target)
    div = np.maximum(1, np.ceil(ext / cell)).astype(int)
    m = pv.PolyData(V.astype(np.float64), np.hstack([np.full((len(F), 1), 3), F]).ravel())
    qc = vtk.vtkQuadricClustering()
    qc.SetInputData(m)
    qc.SetNumberOfDivisions(*[int(x) for x in div])
    qc.AutoAdjustNumberOfDivisionsOff()
    qc.Update()
    out = pv.wrap(qc.GetOutput()).triangulate()
    return np.asarray(out.points, np.float64), np.asarray(out.faces).reshape(-1, 4)[:, 1:].astype(np.int64)


def pack(path, V, F, off, err, lo, ext, s, b64=False):
    q = np.clip(np.round((V - lo) / ext * 65535), 0, 65535).astype("<u2")
    o = np.clip(np.round(off / s * 1000), -32767, 32767).astype("<i2")
    e = np.clip(np.round(err * 1000), 0, 65535).astype("<u2")
    head = b"ARV1" + np.array([len(V), len(F)], "<u4").tobytes() + np.array([*lo, ext, s], "<f4").tobytes()
    body = q.tobytes() + o.tobytes() + e.tobytes()
    body += b"\0" * ((-(len(head) + len(body))) % 4)
    data = gzip.compress(head + body + F.astype("<u4").tobytes(), 6)
    if b64:                                   # artifacts serve text, not raw binary
        import base64
        path.write_text(base64.b64encode(data).decode("ascii"))
    else:
        path.write_bytes(data)


def main():
    from scipy.spatial import cKDTree
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--items", default="drivaernet:76,superwing:507")
    ap.add_argument("--labels", default="exact_cfd,exact_cfd_tri,exact_mesh_signed,cfd_prev,corpus_signed,recipe_points,"
                                        "recipe_surface,recipe_mesh,recipe_latsurf_points,recipe_latsurf")
    ap.add_argument("--target", type=int, default=250_000, help="triangles per simplified surface")
    ap.add_argument("--b64", action="store_true", help="write base64 text (<name>.b64.txt) instead of binary")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ext_ = ".b64.txt" if a.b64 else ".bin"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mf = out / "manifest.json"
    manifest = json.loads(mf.read_text()) if mf.exists() else dict(items=[])
    for spec in a.items.split(","):
        stem = spec.replace(":", "_")
        z = np.load(Path(a.src) / f"{stem}.npz")
        meta = json.loads(str(z["meta"]))
        s = float(meta.get("metric_sbar") or z["sbar"])
        mV, mF = z["mesh_V"].astype(np.float64), z["mesh_F"].astype(np.int64)
        lo = mV.min(0) - 2 * s
        ext = float((mV.max(0) - lo).max() + 2 * s)
        entries = []
        t0 = time.time()
        V, F = cluster(mV, mF, a.target) if len(mF) > a.target else (mV, mF)
        pack(out / f"{stem}_truth{ext_}", V, F, np.zeros_like(V), np.zeros(len(V)), lo, ext, s, a.b64)
        entries.append(dict(key="truth", title=TITLES["truth"], file=f"{stem}_truth{ext_}", nV=len(V), nF=len(F)))
        log(f"{stem} truth: {len(mF):,} -> {len(F):,} triangles ({time.time() - t0:.0f} s)")
        for lab in [x for x in a.labels.split(",") if x in meta["labels"]]:
            t0 = time.time()
            V0, F0 = z[f"{lab}_V"].astype(np.float64), z[f"{lab}_F"].astype(np.int64)
            off0 = V0 - z[f"{lab}_cV"].astype(np.float64)
            d0 = z[f"{lab}_dV"].astype(np.float64)
            V, F = cluster(V0, F0, a.target) if len(F0) > a.target else (V0, F0)
            _, j = cKDTree(V0).query(V, workers=-1)
            pack(out / f"{stem}_{lab}{ext_}", V, F, off0[j], d0[j], lo, ext, s, a.b64)
            m = meta[lab]
            entries.append(dict(key=lab, title=TITLES.get(lab, lab), file=f"{stem}_{lab}{ext_}", nV=len(V), nF=len(F),
                                acc=m["acc"], missed=m["missed"], samples=m["n"]))
            log(f"{stem} {lab}: {len(F0):,} -> {len(F):,} triangles ({time.time() - t0:.0f} s)")
        ds = meta["dataset"]
        kbit = float(meta[meta["labels"][0]]["bits"]) * meta["n_points"] / 1000
        keys = [e["key"] for e in entries]
        defaults = (["cfd_prev", "recipe_points"] if "cfd_prev" in keys else ["corpus_signed", "recipe_mesh"])
        item = dict(id=stem, name=f"{NAMES.get(ds, ds)} {meta['item']}", tag=meta["tag"], n_points=meta["n_points"],
                    leaves=meta["leaves"], nmax=meta["nmax"], kbit=kbit, surfaces=entries,
                    defaults=[k for k in defaults if k in keys] or keys[1:3],
                    leaf_note=("leaves from the mesh's vertices + fill" if meta.get("dense_mode") == "vfill" and
                               meta.get("dense_level") else "leaves from the stored points"))
        manifest["items"] = [x for x in manifest["items"] if x["id"] != stem] + [item]
        mf.write_text(json.dumps(manifest, indent=1))
    log("done")


if __name__ == "__main__":
    main()
