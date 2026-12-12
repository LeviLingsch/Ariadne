"""Design groups of SHIFT-SUV (16 Oct 2026): which files of the four campaigns are the SAME car geometry.

Why (measured 16 Oct 2026): run k is the same Latin-hypercube design in full-estate, full-fastback and qrtr-estate for
~95 % of the runs (fingerprint distance ~1e-5 m). In qrtr-fastback this holds for runs 1-99 only; its runs 100-999 differ
from run k elsewhere by a small systematic change (median 3 mm, mostly +1.9 mm half-width around the front wheel
arches, -0.7 mm front underbody; Cd still correlates 0.92 with full-fastback), far below the ~30 mm between different
designs. And every campaign holds one cluster of 7-15 runs with ONE identical shape (44 files, all four campaigns). A
split grouped by the run number alone would put that shape into several splits.

Fingerprint (per file, full-scale metres; qrtr coordinates x 4, which reproduces the full-scale surface to ~1e-5 m):
the FRONT window x in [X0, X1) of the surface (estate and fastback share it), cut into N_SLABS x-slabs; per slab
max z, min z and max |y|; plus the overall min x. Two files are LINKED when the Chebyshev distance of their
fingerprints is < --tau (same shape) or, unless --no-run-links, when they carry the same run number (same design, or
qrtr-fastback's close variant of it); design groups = connected components (union-find) over all 3,992 files, so a group
is one run across the campaigns, and the runs of the repeated shape merge into one group. design id = the smallest
member id (100000 * variant + run) of the component.

  python scripts/joint/shift_suv_designs.py build --procs 16      # reads every surface (~30 MB each), ~5 min in a job
      -> ariadne/joint/index/shift_suv/design_groups.json.gz  (+ fingerprints.npz next to it)
  python scripts/joint/shift_suv_designs.py build --from-fingerprints   # regroup from the saved fingerprints.npz
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np

P3 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(P3))

from ariadne.joint.converters.h5_schema import INDEX_DIR, SUV_DIR, SUV_RE, VARIANT_STRIDE  # noqa: E402
from ariadne.joint.registry import load_registry  # noqa: E402

X0, SLAB, N_SLABS = -0.86, 0.6 * 4.632 / 24, 12          # front window [-0.86, 0.53) m at full scale
TAU = 1e-3


def fingerprint(path):
    with h5py.File(path, "r") as h:
        p = np.stack([h[f"geometry/surface_points_{c}"][()] for c in "xyz"], 1).astype(np.float64)
    if "Luminary-SHIFT-SUV-qrtr" in str(path):
        p *= 4.0
    edges = X0 + SLAB * np.arange(N_SLABS + 1)
    f = p[(p[:, 0] >= edges[0]) & (p[:, 0] < edges[-1])]
    s = np.clip(np.searchsorted(edges, f[:, 0], side="right") - 1, 0, N_SLABS - 1)
    out = np.full((3, N_SLABS), np.nan)
    for k in range(N_SLABS):
        m = s == k
        if m.any():
            out[:, k] = f[m, 2].max(), f[m, 2].min(), np.abs(f[m, 1]).max()
    return np.concatenate([out.ravel(), [p[:, 0].min()]])


def components(F, tau, extra_pairs=()):
    from scipy.spatial import cKDTree
    pairs = cKDTree(F).query_pairs(tau, p=np.inf, output_type="ndarray")
    parent = np.arange(len(F))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, j in list(pairs) + list(extra_pairs):
        a, b = find(i), find(j)
        if a != b:
            parent[max(a, b)] = min(a, b)
    return np.array([find(i) for i in range(len(F))]), pairs


def build(a):
    reg = load_registry()
    e = reg[a.dataset]
    src = Path(e["source"])
    var = {int(k): str(v) for k, v in e["variants"].items()}
    code_of = {d: k for k, d in var.items()}
    files, member = [], []
    for c, d in sorted(var.items()):
        for x in sorted(n for n in os.listdir(src / d) if n.endswith(".h5")):
            m = SUV_RE.fullmatch(x)
            if not m or d != SUV_DIR.format(scale=m.group(1), body=m.group(2)):
                raise ValueError(f"unexpected file {d}/{x}")
            files.append(f"{d}/{x}")
            member.append(VARIANT_STRIDE * code_of[d] + int(m.group(3)))
    t0 = time.time()
    fp = INDEX_DIR / "shift_suv" / "fingerprints.npz"
    if a.from_fingerprints:
        z = np.load(fp)
        if z["files"].tolist() != files:
            raise ValueError(f"{fp} does not match the source listing: rebuild without --from-fingerprints")
        F = z["F"]
    else:
        with ProcessPoolExecutor(a.procs) as ex:
            F = np.array(list(ex.map(fingerprint, [str(src / f) for f in files], chunksize=8)))
    if not np.isfinite(F).all():
        raise ValueError(f"non-finite fingerprint (empty slab) in {int((~np.isfinite(F).all(1)).sum())} files")
    member = np.array(member, np.int64)

    def ids_of(root):
        design = {}
        for r in np.unique(root):
            idx = np.flatnonzero(root == r)
            design.update({int(i): int(member[idx].min()) for i in idx})
        return np.array([design[i] for i in range(len(files))], np.int64)
    geo_root, pairs = components(F, a.tau)
    geo_id = ids_of(geo_root)
    run_pairs = []
    if not a.no_run_links:
        by_run = collections.defaultdict(list)
        for i, m in enumerate(member.tolist()):
            by_run[m % VARIANT_STRIDE].append(i)
        run_pairs = [(v[0], j) for v in by_run.values() for j in v[1:]]
    root, _ = components(F, a.tau, run_pairs)
    did = ids_of(root)
    # diagnostics: distance gap, component sizes and campaign mix, same-campaign merges
    from scipy.spatial import cKDTree
    d2, _ = cKDTree(F).query(F, k=2, p=np.inf)
    d_nn = d2[:, 1]
    sizes = collections.Counter(collections.Counter(did.tolist()).values())
    geo_sizes = collections.Counter(collections.Counter(geo_id.tolist()).values())
    camp = member // VARIANT_STRIDE
    multi = {}
    for g in np.unique(geo_id):
        idx = np.flatnonzero(geo_id == g)
        cc = collections.Counter(camp[idx].tolist())
        if max(cc.values()) > 1:
            multi[int(g)] = dict(n=int(len(idx)), per_variant={var[k]: v for k, v in sorted(cc.items())},
                                 runs=sorted(int(m % VARIANT_STRIDE) for m in member[idx]))
    run = member % VARIANT_STRIDE
    same_run = {f"{var[c]}": int(sum(1 for i in np.flatnonzero(camp == c)
                                     if (geo_id[(run == run[i]) & (camp == 1)] == geo_id[i]).any()))
                for c in var if c != 1}
    rec = dict(source=str(src), dataset=a.dataset, created=time.strftime("%Y-%m-%dT%H:%M:%S"),
               seconds=round(time.time() - t0, 1), host=os.uname().nodename,
               method=dict(window_x=[X0, X0 + SLAB * N_SLABS], n_slabs=N_SLABS, features="per slab max z, min z, "
                           "max |y| + min x; qrtr x 4", metric="chebyshev (m, full scale)", tau=a.tau,
                           run_links=not a.no_run_links, script="scripts/joint/shift_suv_designs.py"),
               n_files=len(files), n_designs=int(len(np.unique(did))), n_pairs_below_tau=int(len(pairs)),
               component_sizes={int(k): int(v) for k, v in sorted(sizes.items())},
               n_shape_groups=int(len(np.unique(geo_id))),
               shape_group_sizes={int(k): int(v) for k, v in sorted(geo_sizes.items())},
               nn_distance_quantiles={str(q): float(np.quantile(d_nn, q)) for q in (0.01, 0.05, 0.1, 0.5, 0.9, 0.99)},
               nn_distance_in_gap=dict(between_tau_and_5tau=int(((d_nn >= a.tau) & (d_nn < 5 * a.tau)).sum()),
                                       below_tau=int((d_nn < a.tau).sum())),
               files_sharing_SHAPE_with_full_estate_same_run=same_run,
               shape_groups_with_repeated_variant=multi,
               largest_groups={int(g): int(c) for g, c in collections.Counter(did.tolist()).most_common(5)},
               groups={f: int(g) for f, g in zip(files, did)},
               shape_groups={f: int(g) for f, g in zip(files, geo_id)})
    p = INDEX_DIR / "shift_suv" / "design_groups.json.gz"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.tmp{os.getpid()}")
    with gzip.open(tmp, "wt") as f:
        json.dump(rec, f)
    os.replace(tmp, p)
    if not a.from_fingerprints:
        np.savez(fp, files=np.array(files), member=member, F=F)
    print(json.dumps({k: v for k, v in rec.items() if k not in ("groups", "shape_groups",
                                                                "shape_groups_with_repeated_variant")}, indent=1))
    print(f"shape groups with a repeated variant: {len(multi)}; largest:",
          sorted(multi.items(), key=lambda kv: -kv[1]["n"])[:5])


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("build")
    s.add_argument("--dataset", default="shift_suv_surf")
    s.add_argument("--tau", type=float, default=TAU)
    s.add_argument("--procs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    s.add_argument("--from-fingerprints", action="store_true", help="reuse index/shift_suv/fingerprints.npz")
    s.add_argument("--no-run-links", action="store_true", help="link files by shape only")
    a = p.parse_args()
    build(a)


if __name__ == "__main__":
    sys.exit(main())
