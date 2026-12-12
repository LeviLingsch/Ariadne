#!/usr/bin/env python
"""Ariadne on one very large public MHD snapshot (3 Nov 2026): The Well MHD_256 (256^3 isothermal compressible MHD
turbulence, Burkhart et al. 2020; 4x the resolution per axis of the held-out well_mhd64, whose 64^3 fields are its
anti-aliased low-pass) tokenized zero-shot with the general Ariadne checkpoint at several block sizes (2^3 cells per
token as trained, 4^3, 8^3) and reconstructed. Fields (as well_mhd64): density, magnetic_field_x/y/z, velocity_x/y/z.

Data. MHD_256 is not on Hugging Face (polymathic-ai hosts MHD_64 only). The Well serves it from Flatiron's HTTP server
(the_well/utils/registry.yaml): one file per (split, Ma, Ms), 1 trajectory x 100 times, contiguous float32 (47 GB per
test file). `download` reads the file's HDF5 metadata over HTTP byte ranges (h5py on a range-request file object) and
fetches only the bytes of one (trajectory, time): 448 MiB per snapshot, written to a local HDF5 with its provenance.

Normalization. well_mhd64's recipe (registry: mean / std, density mean / std winsorized at its 0.1 / 99.9 % quantiles;
the legacy asinh rule, |z|max > 100) on a CALIBRATION snapshot: The Well's validation trajectory of the same (Ma, Ms)
at the same time index -- never the evaluated test snapshot. `calib` writes the FieldCodec records.

Exact core-and-halo windows. A 256^3 grid at 2^3 blocks has 128^3 = 2.1M leaves per field, too many for one window.
The domain is cut into cores of --core^3 leaves; each core is encoded and decoded in a window = the hull of the
dependency boxes of its leaves, so that every core cell gets exactly the value of a whole-domain (one item, frame
dx = 1 / G) evaluation, up to bf16 arithmetic:
  * a decoded cell of leaf l reads the decoder contexts of its PoU candidates (inside the 3^3 leaf neighbourhood of l
    for overlap < 1); a context reads the tokens of its 4-hop ball of the kNN leaf graph (decoder mixer, 4 layers);
    a token reads the inputs of its 2-hop ball (encoder context, 2 layers): 6 hops in all. A window holding the
    6-hop ball of every such leaf also holds the whole-domain in-edges of every leaf of their 5-hop balls (knn_edges
    keeps ties, so a leaf whose domain neighbours are all in the window gets the same neighbour set there), hence
    the exact computation. Boxes: region_streams_3d.token_dependency_boxes (hulls propagate exactly), plus the 3^3
    neighbourhood and the 1-hop kNN neighbours as the needs (conservative).
  * the lattice graph is translation invariant away from the faces: kNN reaches 1 leaf per hop in the interior,
    2 along a domain edge (ties at distance 2), so the offsets are computed once on a (2 M + 1)^3 lattice
    (M = REACH_M, larger than any reach) and mapped to the big lattice by the distance to each face, capped at M.
    The interior halo is 7 leaves; tiles on a domain edge get up to 14 along it.
Windows share their geometry over the 7 fields. Every core token is stored (morph 13 bits + amplitude 10 bits), and
--verify-decode re-decodes chosen fields from the STORED tokens only (latents rebuilt from the indices), which must
reproduce the reconstruction: the tokens alone are the compressed snapshot.

Frame (--frame). The model's only absolute-scale input is log h, the leaf half-size relative to the item (grid domain =
unit cube). The default is the domain frame (dx = 1 / G); 'h<k>' feeds the leaves as half-size 1 / k (h64 = the 3D
training grids: 64^3 at 2^3 blocks). selftest sweeps it on the calibration snapshot; on MHD_256 h64 halves the 2^3
error against the domain frame (h = 1/256), while at 4^3 / 8^3 it matters <= 3 % (renders/mhd_large/README.md).

Metrics per field (physical units, all cells): rel-L1 % = 100 sum|pred - true| / sum|true| (eval_joint.py); anomaly
rel-L1 = the same over sum|true - mean(true)|; rel-L2. Spectra: shell-summed energy 1/2 |u_hat|^2 of velocity and
magnetic field (and density), of the reconstruction and of the error, and the per-shell coherence
Re<u_rec_hat . u_true_hat*> / sqrt(E_rec E_true) (periodic box, integer shells round(|k|)).

Opt-in comparisons: codeopt = the paper's four latent settings (code_opt_eval's CodeOptEvaluator) on a sub-volume;
lowtok = the same bits as larger blocks spent on a Fourier low-passed grid at 2^3 blocks; ref64 = Ariadne's result on
the 64^3 copy (well_mhd64) from the paper's per-item evaluation.

  python scripts/joint/mhd_large.py download --split test --params Ma_2_Ms_2 --time 90 --out-dir $RAW   # login node
  python scripts/joint/mhd_large.py download --split valid --params Ma_2_Ms_2 --time 90 --out-dir $RAW
  python scripts/joint/mhd_large.py calib --data $RAW/MHD_256_valid_Ma_2_Ms_2_t090.h5 --out $R/codec.json
  python scripts/joint/mhd_large.py plan --grid 256 --block 2 --core 64            # CPU: windows + reach check
  python scripts/joint/mhd_large.py selftest --data <calib.h5> --codec $R/codec.json --out $R/selftest --sub 128   # GPU
  python scripts/joint/mhd_large.py compute --data <test.h5> --codec $R/codec.json --block 2 --core 64 --frame h64 \
      --verify-decode all --out $R/b2_h64f                                                                      # GPU
  python scripts/joint/mhd_large.py lowtok --data <test.h5> --codec $R/codec.json --frame h64 --out $R/lowtok   # GPU
  python scripts/joint/mhd_large.py codeopt --data <test.h5> --codec $R/codec.json --block 4 --sub 128 --frame h128 \
      --out $R/codeopt_b4                                                                                       # GPU
  python scripts/joint/mhd_large.py ref64 --time 90 --out $R/well_mhd64_m95_t90.json
  python scripts/joint/mhd_large.py report --runs $R/b2_h64f,$R/b4_h128f,$R/b8_h128f --fig renders/mhd_large [--alt-runs
      ... --selftest $R/selftest --lowtok $R/lowtok --codeopt $R/codeopt_b4 --ref64 <json>]
Jobs: scripts/joint/mhd_large.sbatch (one step per job; renders/mhd_large/README.md lists the steps).
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import hashlib
import itertools
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
BASE = "https://sdsc-users.flatironinstitute.org/~polymathic/data/the_well"
FIELDS = ["density", "magnetic_field_x", "magnetic_field_y", "magnetic_field_z", "velocity_x", "velocity_y",
          "velocity_z"]                                    # well_mhd64's order (registry.yaml)
VECTORS = {"velocity": ["velocity_x", "velocity_y", "velocity_z"],
           "magnetic_field": ["magnetic_field_x", "magnetic_field_y", "magnetic_field_z"]}
STATS_RULE = {"density": "clipped"}                        # registry well_mhd64: stats {norm: standard, density: clipped}
ENC_HOPS_MODEL, MIX_HOPS_MODEL = 2, 4                      # the checkpoint's enc_ctx n_layers / dec mix_layers (checked)
REACH_M = 20                                               # > the largest dependency reach (14 along a domain edge)
DS_NAME = "well_mhd256"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_module(name, path):
    import importlib.util
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ──────────────────────────────────────────────────────────────────────────────
# download: HDF5 over HTTP byte ranges
# ──────────────────────────────────────────────────────────────────────────────
class HTTPRangeFile:
    """Read-only, seekable file object over HTTP byte-range requests (stdlib only) with an LRU block cache, so that
    h5py can open a remote HDF5 file and read only its metadata and the bytes asked for."""

    def __init__(self, url, block=1 << 18, max_blocks=256, retries=6):
        self.url, self.block, self.max_blocks, self.retries = url, int(block), int(max_blocks), int(retries)
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=120) as r:
            self.size = int(r.headers["Content-Length"])
            self.etag, self.last_modified = r.headers.get("ETag"), r.headers.get("Last-Modified")
            if (r.headers.get("Accept-Ranges") or "").lower() != "bytes":
                raise IOError(f"{url}: the server does not announce byte ranges")
        self.pos, self.cache, self.n_requests, self.n_bytes = 0, collections.OrderedDict(), 0, 0

    def get(self, lo, n):
        """n bytes at offset lo, one request (uncached), retried with back-off."""
        for k in range(self.retries):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={lo}-{lo + n - 1}"})
                with urllib.request.urlopen(req, timeout=600) as r:
                    if r.status != 206:
                        raise IOError(f"HTTP {r.status} for a range request")
                    d = r.read()
                if len(d) != n:
                    raise IOError(f"short read: {len(d)} of {n} bytes")
                self.n_requests += 1
                self.n_bytes += n
                return d
            except Exception:
                if k == self.retries - 1:
                    raise
                time.sleep(2 ** k)

    def _block(self, b):
        if b in self.cache:
            self.cache.move_to_end(b)
            return self.cache[b]
        lo = b * self.block
        d = self.get(lo, min(self.size, lo + self.block) - lo)
        self.cache[b] = d
        if len(self.cache) > self.max_blocks:
            self.cache.popitem(last=False)
        return d

    def read(self, n=-1):
        n = self.size - self.pos if n is None or n < 0 else min(n, self.size - self.pos)
        if n <= 0:
            return b""
        if n > 4 * self.block:
            d = self.get(self.pos, n)
        else:
            out, p, end = [], self.pos, self.pos + n
            while p < end:
                b = p // self.block
                blk = self._block(b)
                o = p - b * self.block
                take = min(end - p, len(blk) - o)
                out.append(blk[o:o + take])
                p += take
            d = b"".join(out)
        self.pos += len(d)
        return d

    def readinto(self, buf):
        d = self.read(len(buf))
        buf[:len(d)] = d
        return len(d)

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def tell(self):
        return self.pos

    def seekable(self):
        return True

    def readable(self):
        return True

    def close(self):
        self.cache.clear()

    @property
    def closed(self):
        return False


def fetch(fh, lo, n, part=16 << 20, threads=8):
    """n bytes at offset lo in parallel range requests of `part` bytes."""
    out = bytearray(n)
    parts = [(o, min(part, n - o)) for o in range(0, n, part)]

    def one(p):
        o, m = p
        out[o:o + m] = fh.get(lo + o, m)

    with cf.ThreadPoolExecutor(threads) as ex:
        list(ex.map(one, parts))
    return bytes(out)


def snapshot_name(split, params, t):
    return f"MHD_256_{split}_{params}_t{t:03d}"


def download(a):
    import h5py
    url = f"{BASE}/datasets/MHD_256/data/{a.split}/MHD_{a.params}.hdf5"
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = snapshot_name(a.split, a.params, a.time)
    dst = out_dir / f"{name}.h5"
    if dst.exists() and not a.force:
        log(f"{dst} exists (--force to fetch again)")
        return
    fh = HTTPRangeFile(url)
    log(f"{url}: {fh.size / 1e9:.2f} GB, ETag {fh.etag}, Last-Modified {fh.last_modified}")
    h = h5py.File(fh, "r")
    attrs = {k: (v.item() if hasattr(v, "item") and np.ndim(v) == 0 else
                 [str(x) for x in np.atleast_1d(v)]) for k, v in h.attrs.items()}
    n_t = int(h["dimensions/time"].shape[0])
    if not 0 <= a.time < n_t:
        raise ValueError(f"--time {a.time} not in [0, {n_t})")
    tval = float(h["dimensions/time"][a.time])
    bcs = {g: str(h[f"boundary_conditions/{g}"].attrs.get("bc_type")) for g in h["boundary_conditions"]}
    fields, prov, t0 = {}, {}, time.time()
    for group, var in (("t0_fields", "density"), ("t1_fields", "magnetic_field"), ("t1_fields", "velocity")):
        ds = h[f"{group}/{var}"]
        if ds.chunks is not None or ds.compression is not None or ds.dtype != np.dtype("<f4"):
            raise ValueError(f"{group}/{var}: expected contiguous, uncompressed little-endian float32 "
                             f"(chunks {ds.chunks}, compression {ds.compression}, dtype {ds.dtype})")
        shp = ds.shape                                     # (n_traj, n_t, X, Y, Z[, 3])
        if not 0 <= a.traj < shp[0]:
            raise ValueError(f"--traj {a.traj} not in [0, {shp[0]})")
        per_t = int(np.prod(shp[2:])) * 4
        off = int(ds.id.get_offset()) + (a.traj * shp[1] + a.time) * per_t
        t1 = time.time()
        raw = fetch(fh, off, per_t, threads=a.threads)
        arr = np.frombuffer(raw, "<f4").reshape(shp[2:])
        probe = ds[a.traj, a.time, 3, 5, :7]               # through h5py's own addressing: offsets must agree
        if not np.array_equal(np.asarray(probe), arr[3, 5, :7]):
            raise RuntimeError(f"{group}/{var}: byte-range read disagrees with h5py")
        prov[var] = dict(dataset=f"{group}/{var}", shape=list(shp), offset=off, nbytes=per_t,
                         sha256=hashlib.sha256(raw).hexdigest(), seconds=round(time.time() - t1, 1))
        log(f"  {var}: {per_t / 2 ** 20:.0f} MiB in {time.time() - t1:.0f} s")
        if arr.ndim == 3:
            fields[var] = arr
        else:
            for c, ax in enumerate("xyz"):
                fields[f"{var}_{ax}"] = arr[..., c]
    tmp = dst.with_suffix(".h5.part")
    with h5py.File(tmp, "w") as f:
        for fld in FIELDS:
            f.create_dataset(fld, data=np.ascontiguousarray(fields[fld], np.float32))
        meta = dict(source_url=url, etag=fh.etag, last_modified=fh.last_modified, content_length=fh.size,
                    split=a.split, params=a.params, trajectory=a.traj, time_index=a.time, time=tval,
                    file_attrs=attrs, boundary_conditions=bcs, axes="(x, y, z) as stored by The Well",
                    downloaded=time.strftime("%Y-%m-%dT%H:%M:%S"), seconds=round(time.time() - t0, 1),
                    http_requests=fh.n_requests, http_bytes=fh.n_bytes, raw=prov)
        f.attrs["provenance"] = json.dumps(meta)
    os.replace(tmp, dst)
    (out_dir / f"{name}.json").write_text(json.dumps(meta, indent=1) + "\n")
    log(f"wrote {dst} ({dst.stat().st_size / 2 ** 20:.0f} MiB) in {time.time() - t0:.0f} s, "
        f"{fh.n_bytes / 2 ** 20:.0f} MiB over HTTP")


def read_snapshot(path, fields=FIELDS, sub=0):
    import h5py
    with h5py.File(path, "r") as f:
        cut = (slice(0, sub),) * 3 if sub else (slice(None),) * 3
        x = {fld: np.asarray(f[fld][cut], np.float32) for fld in fields}
        meta = json.loads(f.attrs["provenance"])
    return x, meta


# ──────────────────────────────────────────────────────────────────────────────
# calib: per-field affine constants from the calibration snapshot
# ──────────────────────────────────────────────────────────────────────────────
def field_stats(v, rule):
    """(center, scale, summary) in float64: 'standard' mean / std; 'clipped' mean / std after winsorizing to the
    0.1 / 99.9 % quantiles (format.FieldStats' rule, here with exact quantiles of the whole snapshot)."""
    v = np.asarray(v, np.float64).ravel()
    s = dict(n=int(v.size), mean=float(v.mean()), std=float(v.std()), min=float(v.min()), max=float(v.max()))
    if rule == "clipped":
        lo, hi = np.quantile(v, [0.001, 0.999])
        c = np.clip(v, lo, hi)
        s["clipped"] = dict(lo=float(lo), hi=float(hi), mean=float(c.mean()), std=float(c.std()))
        return s["clipped"]["mean"], s["clipped"]["std"], s
    if rule != "standard":
        raise ValueError(rule)
    return s["mean"], s["std"], s


def calib(a):
    from ariadne.joint.transforms import ASINH_C, THRESHOLD
    x, meta = read_snapshot(a.data)
    recs, summ = {}, {}
    for fld in FIELDS:
        rule = STATS_RULE.get(fld, "standard")
        c, s, st = field_stats(x[fld], rule)
        zm = float(max(abs(st["max"] - c), abs(st["min"] - c)) / s)
        kind = "asinh" if zm > THRESHOLD else "none"       # the legacy rule eval_joint applies to held-out sets
        recs[fld] = dict(kind=kind, c=float(ASINH_C) if kind == "asinh" else None, center=float(c), scale=float(s),
                         zmax=zm, stats_split="calib", threshold=float(THRESHOLD), rule=rule)
        summ[fld] = st
        log(f"{fld:17s} {rule:8s} center {c:+.5f} scale {s:.5f} |z|max {zm:.1f} -> {kind}")
    rec = dict(dataset=DS_NAME, fields=recs, calib_snapshot=str(a.data), calib_provenance=meta, stats=summ,
               note="per-field affine constants from the calibration snapshot (The Well's validation trajectory of "
                    "the same Ma / Ms, same time index), well_mhd64's recipe")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rec, indent=1) + "\n")
    log("wrote", a.out)


def load_codec(path):
    from ariadne.joint.transforms import FieldCodec
    rec = json.loads(Path(path).read_text())
    return FieldCodec(rec["fields"], dataset=rec["dataset"]), rec


# ──────────────────────────────────────────────────────────────────────────────
# exact core-and-halo windows
# ──────────────────────────────────────────────────────────────────────────────
def reach_tables(p, M=REACH_M, hops=ENC_HOPS_MODEL + MIX_HOPS_MODEL, overlap=0.5, knn=12, n=None):
    """Dependency offsets of every leaf of an n^3 lattice (default (2 M + 1)^3): (off_lo, off_hi) (n, n, n, 3) int64,
    leaf l's window must span [l - off_lo, l + off_hi] (inclusive, leaf units) for its cells to decode exactly.
    D(l) = hull over x in N(l) of box(ball_hops(x)), N(l) = the 3^3 neighbourhood of l and its 1-hop kNN neighbours
    (every PoU candidate for overlap < 1: the expanded box (1 + overlap) h never reaches past the adjacent leaves)."""
    from ariadne.dataloader.region_patches import knn_edges
    from ariadne.dataloader.region_patches_3d import grid_leaves_3d
    from ariadne.dataloader.region_streams_3d import token_dependency_boxes
    if overlap >= 1.0:
        raise ValueError("the 3^3 neighbourhood covers the PoU candidates only for overlap < 1")
    n = int(n or 2 * M + 1)
    gl = grid_leaves_3d(n, n, n, p, 1.0 / (n * p))
    co = np.stack([gl.bi, gl.bj, gl.bk], 1).astype(np.int64)
    src, dst, _, _ = knn_edges(gl.centers, gl.halves, knn)
    L = len(co)
    lo, hi = token_dependency_boxes(co, src, dst, np.arange(L + 1), np.arange(L), hops)
    lo3, hi3 = lo.reshape(n, n, n, 3), hi.reshape(n, n, n, 3)
    big = 1 << 40
    plo = np.pad(lo3, ((1, 1), (1, 1), (1, 1), (0, 0)), constant_values=big)
    phi = np.pad(hi3, ((1, 1), (1, 1), (1, 1), (0, 0)), constant_values=-big)
    dlo, dhi = lo3.copy(), hi3.copy()
    for di, dj, dk in itertools.product(range(3), repeat=3):
        dlo = np.minimum(dlo, plo[di:di + n, dj:dj + n, dk:dk + n])
        dhi = np.maximum(dhi, phi[di:di + n, dj:dj + n, dk:dk + n])
    dlo, dhi = dlo.reshape(L, 3), dhi.reshape(L, 3)
    np.minimum.at(dlo, dst, lo[src])
    np.maximum.at(dhi, dst, hi[src])
    return (co - dlo).reshape(n, n, n, 3), (dhi - co).reshape(n, n, n, 3)


def small_index(i, n_big, M):
    """Big-lattice index -> reach-table index with the same distance to each face, capped at M."""
    i = np.asarray(i, np.int64)
    return np.where(i < M, i, np.where(i > n_big - 1 - M, 2 * M + 1 - (n_big - i), M))


class Tiler:
    """Cores of `core`^3 leaves over an n^3 leaf lattice (n = G / p), each with its exact window (module docstring)."""

    def __init__(self, G, p, core, M=REACH_M, overlap=0.5, knn=12, hops=ENC_HOPS_MODEL + MIX_HOPS_MODEL):
        if G % p:
            raise ValueError(f"grid {G} not divisible into {p}^3 blocks")
        self.G, self.p, self.n = int(G), int(p), int(G) // int(p)
        self.core = min(int(core), self.n)
        self.M = int(M)
        if self.n >= 2 * self.M + 1:
            self.off_lo, self.off_hi = reach_tables(p, self.M, hops, overlap, knn)
            self.map = lambda i: small_index(i, self.n, self.M)
        else:                                              # small lattice: the tables of the lattice itself
            self.off_lo, self.off_hi = reach_tables(p, self.M, hops, overlap, knn, n=self.n)
            self.map = lambda i: np.asarray(i, np.int64)
        st = list(range(0, self.n, self.core))
        self.ranges = [(s, min(s + self.core, self.n)) for s in st]
        self.tiles = []
        for rx, ry, rz in itertools.product(self.ranges, repeat=3):
            ii, jj, kk = (a.ravel() for a in np.meshgrid(*[np.arange(*r) for r in (rx, ry, rz)], indexing="ij"))
            si, sj, sk = self.map(ii), self.map(jj), self.map(kk)
            idx = np.stack([ii, jj, kk], 1)
            lo = (idx - self.off_lo[si, sj, sk]).min(0)
            hi = (idx + self.off_hi[si, sj, sk]).max(0) + 1
            lo, hi = np.maximum(lo, 0), np.minimum(hi, self.n)
            self.tiles.append(dict(core=[list(rx), list(ry), list(rz)],
                                   win=[[int(lo[d]), int(hi[d])] for d in range(3)]))
        self.reach = dict(interior_lo=self.off_lo[self.M, self.M, self.M].tolist() if self.n >= 2 * self.M + 1 else None,
                          interior_hi=self.off_hi[self.M, self.M, self.M].tolist() if self.n >= 2 * self.M + 1 else None,
                          max_lo=self.off_lo.max(axis=(0, 1, 2)).tolist(), max_hi=self.off_hi.max(axis=(0, 1, 2)).tolist())

    def summary(self):
        core_leaves = sum(np.prod([b - a for a, b in t["core"]]) for t in self.tiles)
        win_leaves = [int(np.prod([b - a for a, b in t["win"]])) for t in self.tiles]
        return dict(G=self.G, p=self.p, n=self.n, core=self.core, tiles=len(self.tiles), leaves=int(core_leaves),
                    window_leaves_max=max(win_leaves), window_leaves_sum=int(sum(win_leaves)),
                    overhead=float(sum(win_leaves) / core_leaves), reach=self.reach,
                    shapes=sorted({tuple(b - a for a, b in t["win"]) for t in self.tiles}).__len__())


def plan(a):
    T = Tiler(a.grid, a.block, a.core)
    s = T.summary()
    log(json.dumps(s))
    if a.check_m:                                          # the tables must not change with a larger lattice
        lo2, hi2 = reach_tables(a.block, a.check_m)
        M, M2 = T.M, a.check_m
        for i, j, k in itertools.product(range(2 * M + 1), repeat=3):
            m = [x if x < M else (x + 2 * (M2 - M) if x > M else M2) for x in (i, j, k)]
            if not (np.array_equal(T.off_lo[i, j, k], lo2[m[0], m[1], m[2]])
                    and np.array_equal(T.off_hi[i, j, k], hi2[m[0], m[1], m[2]])):
                raise RuntimeError(f"reach tables differ between M={M} and M={M2} at {(i, j, k)}")
        log(f"reach tables identical for M = {M} and M = {M2}")
    for t in T.tiles[:min(len(T.tiles), a.show)]:
        log(t)


class Window:
    """One tile's window geometry (shared by all fields): leaves_geometry of the window's leaves, query points = the
    core's cells; the window's own frame is the domain's (dx = 1 / G), leaf coordinates local to the window."""

    def __init__(self, tile, p, G, overlap=0.5, knn=12, workers=8):
        from ariadne.dataloader.region_patches import leaves_geometry
        from ariadne.dataloader.region_patches_3d import grid_leaves_3d, patch_positions_3d
        t0 = time.time()
        self.p = int(p)
        self.win = [tuple(w) for w in tile["win"]]
        self.core = [tuple(c) for c in tile["core"]]
        nw = [b - a for a, b in self.win]
        self.nw = nw
        gl = grid_leaves_3d(nw[0], nw[1], nw[2], p, 1.0 / G)
        L = len(gl.centers)
        loc = np.stack([gl.bi, gl.bj, gl.bk], 1)
        glob = loc + np.asarray([a for a, _ in self.win])
        inc = np.ones(L, bool)
        for d, (a, b) in enumerate(self.core):
            inc &= (glob[:, d] >= a) & (glob[:, d] < b)
        q = np.flatnonzero(inc)
        pos = np.broadcast_to(patch_positions_3d(p), (L, p ** 3, 3))
        self.geo = leaves_geometry(pos, np.ones((L, p ** 3), bool), gl.carve, gl.centers, gl.halves, gl.levels,
                                   gl.counts, gl.points, overlap, knn, q_leaves=q, workers=workers)
        self.carve = gl.carve
        self.L, self.n_core = L, len(q)
        self.glob_leaf = glob                                # (L, 3) global leaf coordinates
        self.core_local = q                                  # window leaf ids of the core leaves
        vox = np.unravel_index(self.geo["q_gidx"], tuple(x * p for x in nw))
        self.q_vox = tuple(v + a * p for v, (a, _) in zip(vox, self.win))   # global voxel coords of the query cells
        self.vox_slices = tuple(slice(a * p, b * p) for a, b in self.win)
        self.seconds = time.time() - t0


def window_batch(win, y, dev, name):
    from ariadne.joint.mixture import prepare
    from ariadne.joint.windows import collate_windows, finish
    w = finish(win.geo, win.carve, np.ascontiguousarray(y, np.float32).ravel(), 1.0, dict(ds=DS_NAME, field=name))
    return prepare(collate_windows([w]), dev)


def token_latents(model, mi, ai):
    """Stored indices -> the quantized latent z (L, 9) exactly as quantize() builds it: morph code / VQ scale * fsq
    scale (CosineVQ: unit codes / scale; FSQ: indices_to_codes), amplitude level * amp_scale."""
    import torch
    tok = model.tok
    mq = tok.morph_q
    if hasattr(mq, "embed"):
        m = mq.embed[mi].float() / float(mq.scale)
    else:
        m = mq.indices_to_codes(mi).float().reshape(len(mi), -1)
    amp = tok.amp_q.indices_to_codes(ai).float().reshape(len(ai), -1)[:, 0]
    return torch.cat([m * float(tok.fsq_scale), (amp * float(tok.amp_scale))[:, None]], dim=1)


class Runner:
    def __init__(self, ckpt, dev_name=None, chunk=1 << 18):
        import torch
        from ariadne.joint.model import build_from_checkpoint
        self.torch = torch
        self.dev = torch.device(dev_name or ("cuda" if torch.cuda.is_available() else "cpu"))
        torch.backends.cuda.matmul.allow_tf32 = False          # as eval_joint.py: the fp32 islands stay fp32
        torch.backends.cudnn.allow_tf32 = False
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        cfg = ck["config"]["model"]
        if (int(cfg["enc_ctx_kw"]["n_layers"]), int(cfg["dec_kw"]["mix_layers"])) != (ENC_HOPS_MODEL, MIX_HOPS_MODEL):
            raise ValueError("the window halos assume 2 encoder-context and 4 decoder-mixer hops")
        self.model = build_from_checkpoint(ck, self.dev)
        if self.model.phase != "B":
            raise ValueError("expected a phase-B checkpoint (encoder context + context decoder)")
        prec = ck["config"].get("precision", {}).get("precision", "bf16")
        self.mode = "bf16" if (prec == "bf16" and self.dev.type == "cuda") else "fp32"
        self.chunk = int(chunk)
        self.step, self.ckpt = int(ck["step"]), str(Path(ckpt).resolve())
        self.gpu = torch.cuda.get_device_name(0) if self.dev.type == "cuda" else "cpu"

    def sync(self):
        if self.dev.type == "cuda":
            self.torch.cuda.synchronize()

    def encode_decode(self, b):
        """-> (pred y (Q,) float64 numpy, morph_idx (L,), amp_idx (L,), seconds encode, seconds decode); the body of
        JointTokenizer.reconstruct (phase B), split for the timings."""
        from ariadne.model.mixed_precision import precision_mode
        torch = self.torch
        self.sync()
        t0 = time.time()
        with torch.no_grad(), precision_mode(self.mode, self.dev):
            tk = self.model.tokens(b, use_ctx=True)
        self.sync()
        t1 = time.time()
        with torch.no_grad(), precision_mode(self.mode, self.dev):
            out, _ = self.model.decode_ctx(tk["z"], b, chunk=self.chunk)
        self.sync()
        t2 = time.time()
        return (out.double().cpu().numpy(), tk["morph_idx"].cpu().numpy(), tk["amp_idx"].cpu().numpy(), tk["z"],
                t1 - t0, t2 - t1)

    def decode_tokens(self, b, mi, ai):
        """Decode a window from stored token indices only."""
        from ariadne.model.mixed_precision import precision_mode
        torch = self.torch
        z = token_latents(self.model, torch.as_tensor(mi, device=self.dev).long(),
                          torch.as_tensor(ai, device=self.dev).long())
        self.sync()
        t0 = time.time()
        with torch.no_grad(), precision_mode(self.mode, self.dev):
            out, _ = self.model.decode_ctx(z, b, chunk=self.chunk)
        self.sync()
        return out.double().cpu().numpy(), z, time.time() - t0


def tokenize_domain(R, x, codec, p, core, fields, frame=None, workers=8, verify=(), logp=""):
    """x {field: (G, G, G) physical} -> reconstructions {field: (G, G, G) float32}, tokens {field: (mi, ai) (n,n,n)},
    timings, peak GPU memory, the Tiler, stored-token decode checks. Every core cell decoded once (asserted).
    frame: the domain size G of the coordinate frame (dx = 1 / frame; default G: the domain is one item)."""
    G = int(next(iter(x.values())).shape[0])
    frame = int(frame or G)
    T = Tiler(G, p, core)
    n = T.n
    rec = {f: np.full((G, G, G), np.nan, np.float32) for f in fields}
    toks = {f: (np.full((n, n, n), -1, np.int16), np.full((n, n, n), -1, np.int16)) for f in fields}
    tm = dict(geometry=0.0, encode=0.0, decode=0.0, io=0.0, verify_decode=0.0)
    peak, ver, kept = 0.0, [], []
    t_main = time.time()
    for it, tile in enumerate(T.tiles):
        win = Window(tile, p, frame, workers=workers)
        tm["geometry"] += win.seconds
        if verify:
            kept.append(win)                               # reused by the stored-token decode below
        ci = win.core_local
        cg = win.glob_leaf[ci]
        for f in fields:
            t0 = time.time()
            y = codec.forward(f, x[f][win.vox_slices])
            b = window_batch(win, y, R.dev, f)
            tm["io"] += time.time() - t0
            if R.dev.type == "cuda":
                R.torch.cuda.reset_peak_memory_stats()
            yp, mi, ai, z, te, td = R.encode_decode(b)
            tm["encode"] += te
            tm["decode"] += td
            if R.dev.type == "cuda":
                peak = max(peak, R.torch.cuda.max_memory_allocated() / 2 ** 30)
            xp = codec.inverse(f, yp)
            rec[f][win.q_vox] = xp.astype(np.float32)
            toks[f][0][cg[:, 0], cg[:, 1], cg[:, 2]] = mi[ci]
            toks[f][1][cg[:, 0], cg[:, 1], cg[:, 2]] = ai[ci]
            del b, z
        log(f"{logp}tile {it + 1}/{len(T.tiles)} core {tile['core']} window {tile['win']} ({win.L:,} leaves, "
            f"{win.n_core:,} core): geometry {win.seconds:.0f} s, encode {tm['encode']:.0f} s, decode "
            f"{tm['decode']:.0f} s so far, peak {peak:.1f} GB")
        del win
    tm["wall_main"] = time.time() - t_main                 # tiling + geometry + encode + decode of every field
    for f in fields:
        if np.isnan(rec[f]).any() or (toks[f][0] < 0).any():
            raise RuntimeError(f"{f}: cells or tokens not covered by the tiling (bug)")
    t_ver = time.time()
    if verify:                                             # decode chosen fields from the stored tokens only
        for it, win in enumerate(kept):
            gl = win.glob_leaf
            for f in verify:
                b = window_batch(win, np.zeros([m * p for m in win.nw], np.float32), R.dev, f)   # no values: tokens only
                mi = toks[f][0][gl[:, 0], gl[:, 1], gl[:, 2]]
                ai = toks[f][1][gl[:, 0], gl[:, 1], gl[:, 2]]
                yd, _, sec = R.decode_tokens(b, mi, ai)
                tm["verify_decode"] += sec
                xd = codec.inverse(f, yd)
                xr = rec[f][win.q_vox].astype(np.float64)
                ver.append(dict(tile=it, field=f, max_abs=float(np.abs(xd - xr).max()),
                                rel_l1=float(np.abs(xd - xr).sum() / np.abs(xr).sum()),
                                frac_differ=float((xd.astype(np.float32) != xr.astype(np.float32)).mean())))
        kept.clear()
    tm["wall_verify"] = time.time() - t_ver
    return rec, toks, tm, peak, T, ver


# ──────────────────────────────────────────────────────────────────────────────
# metrics + spectra
# ──────────────────────────────────────────────────────────────────────────────
def metrics(xp, xt):
    xp = np.asarray(xp, np.float64).ravel()
    xt = np.asarray(xt, np.float64).ravel()
    e = np.abs(xp - xt)
    return dict(relL1=float(100 * e.sum() / np.abs(xt).sum()),
                relL1_anomaly=float(100 * e.sum() / np.abs(xt - xt.mean()).sum()),
                relL2=float(100 * np.sqrt(((xp - xt) ** 2).sum() / (xt ** 2).sum())),
                maxabs=float(e.max()), mean_true=float(xt.mean()), std_true=float(xt.std()))


def entropy_bits(idx, n_codes):
    c = np.bincount(np.asarray(idx, np.int64).ravel(), minlength=n_codes).astype(np.float64)
    q = c[c > 0] / c.sum()
    return float(-(q * np.log2(q)).sum())


def spectra(comps_true, comps_pred, dev=None):
    """Shell spectra of a scalar (1 component) or vector field on a periodic cube: E(k) = sum over round(|k|) = k of
    1/2 |u_hat|^2 (u_hat = rfftn / N^3, rfft half-space weights), for the truth, the reconstruction and the error;
    coherence(k) = sum Re(u_rec_hat . conj(u_true_hat)) / sqrt(E_rec E_true) (all with the same weights)."""
    import torch
    dev = dev or torch.device("cpu")
    N = comps_true[0].shape[0]
    k1 = torch.fft.fftfreq(N, d=1.0 / N, device=dev)
    kz = torch.fft.rfftfreq(N, d=1.0 / N, device=dev)
    kk = torch.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + kz[None, None, :] ** 2)
    shell = torch.round(kk).long().ravel()
    wt = torch.full((N // 2 + 1,), 2.0, device=dev)
    wt[0] = 1.0
    if N % 2 == 0:
        wt[-1] = 1.0
    wt = wt[None, None, :].expand(N, N, N // 2 + 1).reshape(-1).double()
    nb = int(shell.max()) + 1
    acc = {k: torch.zeros(nb, dtype=torch.float64, device=dev) for k in ("true", "pred", "err", "cross")}
    for a, b in zip(comps_true, comps_pred):
        ta = torch.as_tensor(np.asarray(a, np.float32), device=dev)
        tb = torch.as_tensor(np.asarray(b, np.float32), device=dev)
        fa = torch.fft.rfftn(ta.double()) / N ** 3
        fb = torch.fft.rfftn(tb.double()) / N ** 3
        fe = fb - fa
        for k, v in (("true", fa.abs() ** 2), ("pred", fb.abs() ** 2), ("err", fe.abs() ** 2),
                     ("cross", (fb * fa.conj()).real)):
            acc[k] += torch.bincount(shell, weights=(0.5 * v.reshape(-1) * wt), minlength=nb)
        del ta, tb, fa, fb, fe
    out = {k: v.cpu().numpy() for k, v in acc.items()}
    out["coherence"] = out["cross"] / np.sqrt(np.maximum(out["true"] * out["pred"], 1e-300))
    out["k"] = np.arange(nb)
    return out


def all_spectra(x, rec, dev=None):
    sp = {}
    for name, comps in (("velocity", VECTORS["velocity"]), ("magnetic_field", VECTORS["magnetic_field"]),
                        ("density", ["density"])):
        sp[name] = spectra([x[c] for c in comps],
                           [rec[c] for c in comps] if rec is not None else [x[c] for c in comps], dev)
    return sp


# ──────────────────────────────────────────────────────────────────────────────
# compute (GPU): one block size on the whole snapshot
# ──────────────────────────────────────────────────────────────────────────────
def compute(a):
    import torch
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists() and not a.force:
        log(f"{out}/summary.json exists (--force to recompute)")
        return
    t_all = time.time()
    t0 = time.time()
    x, meta = read_snapshot(a.data, sub=a.sub)
    t_read = time.time() - t0
    codec, crec = load_codec(a.codec)
    cp = crec.get("calib_provenance") or {}
    if all(cp.get(k) == meta.get(k) for k in ("source_url", "trajectory", "time_index")):
        raise ValueError("the codec was calibrated on the evaluated snapshot")
    R = Runner(a.ckpt, chunk=a.chunk)
    G = int(x[FIELDS[0]].shape[0])
    p = int(a.block)
    log(f"{a.data} ({G}^3, {meta['split']} {meta['params']} t={meta['time_index']}); {R.ckpt} step {R.step}; "
        f"{p}^3 blocks; GPU {R.gpu}; precision {R.mode}")
    verify = (list(FIELDS) if a.verify_decode == "all" else [f for f in a.verify_decode.split(",") if f]
              if a.verify_decode else [])
    if R.dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    frame = frame_of(a.frame, p) if a.frame else G
    log(f"frame: dx = 1 / {frame} (leaf half-size 1 / {2 * frame // p})")
    rec, toks, tm, peak, T, ver = tokenize_domain(R, x, codec, p, a.core, FIELDS, frame=frame, workers=a.workers,
                                                  verify=verify, logp=f"[{p}^3] ")
    wall_tok = time.time() - t1
    rows = {}
    for f in FIELDS:
        rows[f] = metrics(rec[f], x[f])
        mi, ai = toks[f]
        rows[f].update(tokens=int(mi.size), entropy_morph=entropy_bits(mi, R.model.tok.morph_q.codebook_size),
                       entropy_amp=entropy_bits(ai, int(R.model.tok.amp_L)),
                       codes_morph=int(len(np.unique(mi))), codes_amp=int(len(np.unique(ai))))
        log(f"  {f:17s} relL1 {rows[f]['relL1']:.3f}%  anomaly {rows[f]['relL1_anomaly']:.2f}%  relL2 "
            f"{rows[f]['relL2']:.2f}%  H(morph)+H(amp) {rows[f]['entropy_morph'] + rows[f]['entropy_amp']:.2f} bits")
    t2 = time.time()
    dev = R.dev
    sp = all_spectra(x, rec, dev)
    t_spec = time.time() - t2
    n_cells = G ** 3
    bits = 23.0 / p ** 3
    summ = dict(data=str(a.data), data_provenance=meta, codec=str(a.codec), ckpt=R.ckpt, step=R.step, gpu=R.gpu,
                precision=R.mode, block=p, grid=G, frame=frame, leaf_half_size=p / (2 * frame), core=T.core,
                tiling=T.summary(), fields=FIELDS,
                tokens_per_field=int(T.n ** 3), bits_per_token=23.0, bits_per_cell=bits,
                compression_vs_fp32=32.0 / bits, rows=rows,
                mean_relL1=float(np.mean([rows[f]["relL1"] for f in FIELDS])),
                mean_relL1_anomaly=float(np.mean([rows[f]["relL1_anomaly"] for f in FIELDS])),
                pooled_relL1=float(100 * sum(np.abs(rec[f].astype(np.float64) - x[f]).sum() for f in FIELDS)
                                   / sum(np.abs(x[f].astype(np.float64)).sum() for f in FIELDS)),
                seconds=dict(read=t_read, tokenize_wall=tm["wall_main"], with_verify_wall=wall_tok, spectra=t_spec,
                             **tm),
                cells=n_cells, values=n_cells * len(FIELDS),
                values_per_second=dict(wall=n_cells * len(FIELDS) / tm["wall_main"],
                                       gpu=n_cells * len(FIELDS) / max(tm["encode"] + tm["decode"], 1e-9),
                                       encode=n_cells * len(FIELDS) / max(tm["encode"], 1e-9),
                                       decode=n_cells * len(FIELDS) / max(tm["decode"], 1e-9)),
                cells_per_second_all_fields=dict(wall=n_cells / tm["wall_main"],
                                                 gpu=n_cells / max(tm["encode"] + tm["decode"], 1e-9)),
                peak_gpu_gb=peak, verify_decode=ver,
                verify_decode_max_abs=max([v["max_abs"] for v in ver], default=None),
                host=os.uname().nodename, job=os.environ.get("SLURM_JOB_ID"))
    np.savez_compressed(out / "spectra.npz", **{f"{k}_{q}": v for k, d in sp.items() for q, v in d.items()})
    np.savez_compressed(out / "tokens.npz", **{f"{f}_morph": toks[f][0] for f in FIELDS},
                        **{f"{f}_amp": toks[f][1] for f in FIELDS})
    rdir = out / "recon"
    rdir.mkdir(exist_ok=True)
    for f in FIELDS:
        np.save(rdir / f"{f}.npy", rec[f])
    summ["seconds"]["total"] = time.time() - t_all
    (out / "summary.json").write_text(json.dumps(summ, indent=1) + "\n")
    log(f"[{p}^3] mean relL1 {summ['mean_relL1']:.3f}%, tokenize + reconstruct {tm['wall_main'] / 60:.1f} min wall "
        f"({summ['values_per_second']['wall'] / 1e6:.2f} M values/s, {summ['cells_per_second_all_fields']['wall'] / 1e6:.3f}"
        f" M cells/s with all {len(FIELDS)} fields), peak {peak:.1f} GB; wrote {out}")


# ──────────────────────────────────────────────────────────────────────────────
# selftest (GPU): tiled == whole domain, stored tokens decode, frame sensitivity -- on the CALIBRATION snapshot
# ──────────────────────────────────────────────────────────────────────────────
def frame_of(token, p):
    """Frame G (dx = 1 / G) from an int, or 'h<k>' = the frame giving p^3 leaves the half-size h = 1 / k
    (G = k p / 2; h64 = 2^3 blocks on a 64^3 grid, the training grids' leaf size)."""
    token = str(token)
    if token.startswith("h"):
        k = int(token[1:])
        if (k * p) % 2:
            raise ValueError(f"frame {token} with {p}^3 blocks: k p must be even")
        return k * p // 2
    return int(token)


def selftest(a):
    """On the first --sub^3 cells of the CALIBRATION snapshot, per block size: the sub-volume as ONE window (frames
    --frames: dx = 1 / G, the main run's G = --main-frame first) and the same sub-volume tiled (core:halo windows,
    frame --main-frame): tiled vs whole (cells, tokens), latents rebuilt from token indices vs the encoder's, and the
    stored-token decode. Rows -> <out>/selftest.jsonl."""
    import torch
    from types import SimpleNamespace
    from ariadne.dataloader.region_patches_3d import volume_geometry
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fields = [f for f in a.fields.split(",") if f]
    x, meta = read_snapshot(a.data, fields=fields, sub=a.sub)
    codec, _ = load_codec(a.codec)
    R = Runner(a.ckpt, chunk=a.chunk)
    S = int(a.sub)
    fr = out / "selftest.jsonl"

    def emit(r):
        with open(fr, "a") as fh:
            fh.write(json.dumps(r) + "\n")

    for p, core in [(int(b), int(c)) for b, c in (s_.split(":") for s_ in a.cases.split(","))]:
        n = S // p
        whole = {}
        frames = [frame_of(g, p) for g in a.frames.split(",")]
        frames = [a.main_frame] + sorted({g for g in frames if g != a.main_frame})
        for G_frame in frames:
            t0 = time.time()
            gl, geo = volume_geometry((S, S, S), p, 1.0 / G_frame, 0.5, 12, workers=a.workers)
            tg = time.time() - t0
            win = SimpleNamespace(geo=geo, carve=gl.carve)
            q = np.unravel_index(geo["q_gidx"], (S, S, S))
            lc = np.stack([gl.bi, gl.bj, gl.bk], 1)
            for f in fields:
                b = window_batch(win, codec.forward(f, x[f]), R.dev, f)
                if R.dev.type == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                yp, mi, ai, z, te, td = R.encode_decode(b)
                peak = torch.cuda.max_memory_allocated() / 2 ** 30 if R.dev.type == "cuda" else 0.0
                xw = np.empty((S, S, S), np.float64)
                xw[q] = codec.inverse(f, yp)
                zt = token_latents(R.model, torch.as_tensor(mi, device=R.dev).long(),
                                   torch.as_tensor(ai, device=R.dev).long())
                r = dict(case="whole", block=p, sub=S, frame=G_frame, field=f, leaves=int(n ** 3), points=int(S ** 3),
                         **metrics(xw, x[f]), geometry_s=tg, encode_s=te, decode_s=td, peak_gb=peak,
                         latent_from_tokens_maxdiff=float((zt - z).abs().max()), gpu=R.gpu)
                emit(r)
                log(f"whole {p}^3 frame 1/{G_frame} {f}: relL1 {r['relL1']:.3f}% (geometry {tg:.0f} s, encode {te:.1f} s, "
                    f"decode {td:.1f} s, peak {peak:.1f} GB; latents from tokens max diff "
                    f"{r['latent_from_tokens_maxdiff']:.1e})")
                if G_frame == a.main_frame:
                    whole[f] = (xw, mi, ai, lc)
                del b, z, zt
            del geo, gl, win
        rec, toks, tm, peak, T, ver = tokenize_domain(R, {f: x[f] for f in fields}, codec, p, core, fields,
                                                      frame=a.main_frame, workers=a.workers, verify=fields,
                                                      logp=f"[selftest {p}^3] ")
        for f in fields:
            xw, mi, ai, lc = whole[f]
            d = np.abs(rec[f].astype(np.float64) - xw)
            vf = [v for v in ver if v["field"] == f]
            r = dict(case="tiled", block=p, sub=S, core=core, frame=a.main_frame, field=f, tiling=T.summary(),
                     **metrics(rec[f], x[f]), tiled_vs_whole_maxabs=float(d.max()),
                     tiled_vs_whole_relL1=float(100 * d.sum() / np.abs(xw).sum()),
                     tiled_vs_whole_frac_differ=float((rec[f] != xw.astype(np.float32)).mean()),
                     token_agreement_morph=float((toks[f][0][lc[:, 0], lc[:, 1], lc[:, 2]] == mi).mean()),
                     token_agreement_amp=float((toks[f][1][lc[:, 0], lc[:, 1], lc[:, 2]] == ai).mean()),
                     verify_decode_max_abs=max(v["max_abs"] for v in vf),
                     verify_decode_frac_differ=max(v["frac_differ"] for v in vf),
                     seconds=tm, peak_gb=peak, gpu=R.gpu)
            emit(r)
            log(f"tiled {p}^3 core {core} ({len(T.tiles)} tiles, overhead {r['tiling']['overhead']:.2f}) {f}: relL1 "
                f"{r['relL1']:.3f}%; vs whole: max |d| {r['tiled_vs_whole_maxabs']:.2e}, rel {r['tiled_vs_whole_relL1']:.1e}%, "
                f"cells differing {100 * r['tiled_vs_whole_frac_differ']:.3f}%, tokens agree "
                f"{100 * r['token_agreement_morph']:.3f}% / {100 * r['token_agreement_amp']:.3f}%; stored-token decode "
                f"max |d| {r['verify_decode_max_abs']:.1e}")
    log("done")


def ref64(a):
    """Ariadne's per-field relative L1 on the 64^3 copy of the snapshot from the paper's per-item evaluation
    (eval_joint --per-item: <dataset>_items.npz) -> --out json. The Well's MHD_64 is MHD_256 after an ideal low-pass;
    well_mhd64 test member 95 at time 90 is the test trajectory with Ma 2, Ms 2 (checked: 1-2 % rel-L1 from this
    snapshot's low-pass, 81-163 % from another trajectory, 36 % from the neighbouring times)."""
    z = np.load(a.items, allow_pickle=True)
    s_ = (z["member"] == a.member) & (z["time"] == a.time)
    per = {}
    for f in FIELDS:
        q = s_ & (z["field"] == f)
        if not q.any():
            raise ValueError(f"no rows for member {a.member}, time {a.time}, field {f} in {a.items}")
        per[f] = dict(relL1=float(100 * z["abs_err"][q].sum() / z["abs_true"][q].sum()))
    rec = dict(member=a.member, time=a.time, source=str(a.items), per_field=per,
               mean_relL1=float(np.mean([v["relL1"] for v in per.values()])))
    Path(a.out).write_text(json.dumps(rec, indent=1) + "\n")
    log(f"64^3 copy: mean relL1 {rec['mean_relL1']:.3f}% -> {a.out}")


# ──────────────────────────────────────────────────────────────────────────────
# lowtok (GPU, opt-in): the same bits spent on a low-passed grid at 2^3 blocks
# ──────────────────────────────────────────────────────────────────────────────
def spectral_resample(x, n):
    """Periodic field (G, G, G) -> (n, n, n) by Fourier resampling along each axis (scipy.signal.resample: truncation
    for n < G -- the ideal low-pass sampled every G / n cells, as The Well made MHD_64 from MHD_256 -- or zero padding
    for n > G, the Nyquist mode split as usual, so that down- and upsampling are consistent)."""
    from scipy.signal import resample
    y = np.asarray(x, np.float64)
    if y.shape[0] == n:
        return y
    for ax in range(3):
        y = resample(y, n, axis=ax)
    return y


def lowtok(a):
    """For each --sizes n: the snapshot low-passed to n^3 (spectral_resample), tokenized at 2^3 blocks (frame --frame,
    exact windows as compute), reconstructed, and spectrally interpolated back to G^3: the same token count as
    (G / n) * 2 blocks on the full grid (n = 128: as 4^3, n = 64: as 8^3). Errors against the full-resolution truth,
    and of the low-pass alone."""
    import torch
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    x, meta = read_snapshot(a.data)
    codec, _ = load_codec(a.codec)
    R = Runner(a.ckpt, chunk=a.chunk)
    G = int(x[FIELDS[0]].shape[0])
    p = 2
    frame = frame_of(a.frame, p) if a.frame else None
    res = {}
    for n in [int(v) for v in a.sizes.split(",")]:
        t0 = time.time()
        xl = {f: spectral_resample(x[f], n).astype(np.float32) for f in FIELDS}
        t_lp = time.time() - t0
        if R.dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        rec, toks, tm, peak, T, _ = tokenize_domain(R, xl, codec, p, a.core, FIELDS, frame=frame or n,
                                                    workers=a.workers, logp=f"[lowtok {n}^3] ")
        rows = {}
        for f in FIELDS:
            up = spectral_resample(rec[f], G)
            lp = spectral_resample(xl[f], G)
            rows[f] = dict(vs_truth=metrics(up, x[f]), lowpass_only=metrics(lp, x[f]),
                           vs_lowpassed=metrics(rec[f], xl[f]))
            log(f"  {n}^3 {f:17s} relL1 vs 256^3 truth {rows[f]['vs_truth']['relL1']:.3f}% (low-pass alone "
                f"{rows[f]['lowpass_only']['relL1']:.3f}%, vs the low-passed field {rows[f]['vs_lowpassed']['relL1']:.3f}%)")
        tokens = int(T.n ** 3)
        res[str(n)] = dict(grid=n, block=p, frame=frame or n, leaf_half_size=p / (2 * (frame or n)),
                           tokens_per_field=tokens, bits_per_cell=23.0 * tokens / G ** 3,
                           compression_vs_fp32=32.0 * G ** 3 / (23.0 * tokens), rows=rows,
                           mean_relL1=float(np.mean([rows[f]["vs_truth"]["relL1"] for f in FIELDS])),
                           mean_relL1_lowpass_only=float(np.mean([rows[f]["lowpass_only"]["relL1"] for f in FIELDS])),
                           mean_relL1_vs_lowpassed=float(np.mean([rows[f]["vs_lowpassed"]["relL1"] for f in FIELDS])),
                           seconds=dict(lowpass=t_lp, **tm), peak_gpu_gb=peak, tiling=T.summary())
        log(f"[lowtok {n}^3] {tokens:,} tokens per field ({res[str(n)]['compression_vs_fp32']:.0f}x): mean relL1 vs truth "
            f"{res[str(n)]['mean_relL1']:.3f}% (low-pass alone {res[str(n)]['mean_relL1_lowpass_only']:.3f}%)")
    rec_ = dict(data=str(a.data), data_provenance=meta, ckpt=R.ckpt, gpu=R.gpu, sizes=res)
    (out / "lowtok.json").write_text(json.dumps(rec_, indent=1) + "\n")
    log("wrote", out / "lowtok.json")


# ──────────────────────────────────────────────────────────────────────────────
# codeopt (GPU, opt-in): the paper's four latent settings on a sub-volume
# ──────────────────────────────────────────────────────────────────────────────
CO_MODES = ("quant", "quant_opt", "cont", "cont_opt")


def codeopt(a):
    """code_opt_eval.build_evaluator's CodeOptEvaluator, unchanged, with the four-setting table's FINAL settings
    (cbl_code_opt.py's defaults): quant (encoder tokens), quant_opt (tokens re-chosen by the decoded error), cont
    (continuous encoder embedding), cont_opt (continuous embedding optimised through the frozen decoder), on the first
    --sub^3 cells of the snapshot taken as their own domain (one whole window per field; the optimisation needs the
    whole graph of a window, so it is not tiled). Objective = relative L1 in physical units per field."""
    import torch
    from types import SimpleNamespace
    from ariadne.dataloader.region_patches_3d import volume_geometry
    from ariadne.joint.model import build_from_checkpoint
    from ariadne.joint.windows import finish
    EJ = load_module("eval_joint", HERE / "eval_joint.py")
    TS = load_module("token_search", HERE / "token_search.py")
    CO = load_module("code_opt_eval", HERE / "code_opt_eval.py")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model = build_from_checkpoint(ck, dev)
    precision = ck["config"].get("precision", {}).get("precision", "bf16") if dev.type == "cuda" else "fp32"
    Ev, _ = CO.build_evaluator(EJ, TS, torch, model, dev, a)
    ev = Ev(model, dev, precision, n_max=32, chunk=a.chunk)
    S, p = int(a.sub), int(a.block)
    fields = [f for f in a.co_fields.split(",") if f] or list(FIELDS)      # opt-in subset (parallel jobs per field)
    x, meta = read_snapshot(a.data, fields=fields, sub=S)
    codec, _ = load_codec(a.codec)
    ev.codec = codec
    frame = frame_of(a.frame, p) if a.frame else S
    gl, geo = volume_geometry((S, S, S), p, 1.0 / frame, 0.5, 12, workers=a.workers)
    wins = [finish(geo, gl.carve, codec.forward(f, x[f]).ravel(), 1.0, dict(ds=DS_NAME, field=f)) for f in fields]
    q = gl.carve[wins[0]["q_leaf"], wins[0]["q_slot"]]
    settings = {k: getattr(a, k) for k in ("steps", "warmup", "lr_m", "lr_a", "qopt", "topk", "amp_steps", "sweeps",
                                           "anneal_steps", "anneal_k", "kappa", "anneal_lr_m", "anneal_lr_a",
                                           "anneal_every", "anneal_from", "opt_max_leaves")}
    log(f"codeopt: {S}^3 sub-volume, {p}^3 blocks, {len(gl.centers):,} tokens per field, frame dx = 1 / {frame}; "
        f"settings {settings}")
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    ev.mode, ev.cache, ev.ptr, ev.diag = "compute", [], 0, []
    res = ev.compute(wins)
    secs = time.time() - t0
    rows, keep = {}, {}
    k = S // 2
    for j, f in enumerate(fields):
        xt = x[f].ravel()[q]
        rows[f] = {}
        for m in CO_MODES:
            xp = codec.inverse(f, res["preds"][m][j])
            rows[f][m] = metrics(xp, xt)
            full = np.empty(x[f].size, np.float64)
            full[q] = xp
            keep[f"{m}_{f}"] = full.reshape(x[f].shape)[:, :, k].astype(np.float32)
        keep[f"true_{f}"] = x[f][:, :, k]
        log(f"  {f:17s} relL1: " + " | ".join(f"{m} {rows[f][m]['relL1']:.3f}%" for m in CO_MODES))
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == "cuda" else 0.0
    mean = {m: float(np.mean([rows[f][m]["relL1"] for f in fields])) for m in CO_MODES}
    rec = dict(data=str(a.data), sub=S, block=p, frame=frame, leaf_half_size=p / (2 * frame), fields=fields,
               settings=settings,
               ckpt=str(Path(a.ckpt).resolve()), step=int(ck["step"]), rows=rows, mean_relL1=mean, seconds=secs,
               peak_gb=peak, gpu=torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
               diag=[{kk: v for kk, v in d.items() if kk in ("fields", "leaves", "points", "seconds")} for d in ev.diag])
    (out / "codeopt.json").write_text(json.dumps(rec, indent=1) + "\n")
    np.savez_compressed(out / "codeopt_slices.npz", z_index=k, **keep)
    log(f"codeopt mean relL1: " + ", ".join(f"{m} {mean[m]:.3f}%" for m in CO_MODES) + f"; {secs / 60:.0f} min, "
        f"peak {peak:.1f} GB")


# ──────────────────────────────────────────────────────────────────────────────
# report (CPU): README tables + figures
# ──────────────────────────────────────────────────────────────────────────────
LABEL = {"density": r"$\rho$", "magnetic_field_x": "$B_x$", "magnetic_field_y": "$B_y$", "magnetic_field_z": "$B_z$",
         "velocity_x": "$v_x$", "velocity_y": "$v_y$", "velocity_z": "$v_z$"}


def lowpass_baseline(x, m):
    """Ideal low-pass to a (G/m)^3 grid of values (spectral_resample down, as The Well made MHD_64 from MHD_256) and
    band-limited interpolation back to G^3: the reference for 'fewer values'."""
    G = x.shape[0]
    return spectral_resample(spectral_resample(x, G // m), G)


def report(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = [Path(d) for d in a.runs.split(",") if d]
    S = [json.loads((d / "summary.json").read_text()) for d in runs]
    S = sorted(zip(S, runs), key=lambda t: t[0]["block"])
    fig_dir = Path(a.fig)
    fig_dir.mkdir(parents=True, exist_ok=True)
    md0 = S[0][0]["data_provenance"]                      # the jobs read node-local copies: find the raw file by name
    data = a.data or str(Path(a.out_dir) / f"{snapshot_name(md0['split'], md0['params'], md0['time_index'])}.h5")
    x, meta = read_snapshot(data)
    if meta.get("raw") != md0.get("raw"):
        raise ValueError(f"{data} is not the snapshot the runs evaluated")
    G = int(x[FIELDS[0]].shape[0])
    recs = {s["block"]: {f: np.load(d / "recon" / f"{f}.npy") for f in FIELDS} for s, d in S}
    blocks = [s["block"] for s, _ in S]
    # ── baselines: ideal low-pass at m^3 fewer values (fp32 / fp16) ──
    base = {}
    if not a.no_baseline:
        for m in (2, 4, 8):
            rows = {}
            for f in FIELDS:
                rows[f] = metrics(lowpass_baseline(x[f], m), x[f])
            base[m] = dict(rows=rows, mean_relL1=float(np.mean([rows[f]["relL1"] for f in FIELDS])),
                           mean_relL1_anomaly=float(np.mean([rows[f]["relL1_anomaly"] for f in FIELDS])),
                           compression_fp32=float(m ** 3), compression_fp16=float(2 * m ** 3))
            log(f"low-pass /{m}: mean relL1 {base[m]['mean_relL1']:.3f}%")
    # ── tables ──
    hdr = ("| block | leaf half-size | tokens per field | bits per cell and field | compression vs fp32 | " +
           " | ".join(f"{f}" for f in FIELDS) + " | mean |")
    md = ["## Relative L1 error (%), physical units, all 256^3 cells", "", hdr, "|" + "---|" * (6 + len(FIELDS))]
    for s, _ in S:
        md.append(f"| {s['block']}^3 | 1/{round(1 / s['leaf_half_size'])} | {s['tokens_per_field']:,} | "
                  f"{s['bits_per_cell']:.4g} | {s['compression_vs_fp32']:.1f}x | "
                  + " | ".join(f"{s['rows'][f]['relL1']:.2f}" for f in FIELDS) + f" | **{s['mean_relL1']:.2f}** |")
    md += ["", "## Anomaly relative L1 (%): sum|pred - true| / sum|true - mean(true)|", "",
           "| block | " + " | ".join(FIELDS) + " | mean |", "|" + "---|" * (2 + len(FIELDS))]
    for s, _ in S:
        md.append(f"| {s['block']}^3 | " + " | ".join(f"{s['rows'][f]['relL1_anomaly']:.2f}" for f in FIELDS)
                  + f" | **{s['mean_relL1_anomaly']:.2f}** |")
    if base:
        md += ["", "## Reference: ideal low-pass to (256/m)^3 values (no quantization), relative L1 (%)", "",
               "| m | values per field | compression fp32 / fp16 | " + " | ".join(FIELDS) + " | mean |",
               "|" + "---|" * (4 + len(FIELDS))]
        for m, B in base.items():
            md.append(f"| {m} | {(G // m) ** 3:,} | {B['compression_fp32']:.0f}x / {B['compression_fp16']:.0f}x | "
                      + " | ".join(f"{B['rows'][f]['relL1']:.2f}" for f in FIELDS) + f" | {B['mean_relL1']:.2f} |")
    md += ["", "## Cost (all 7 fields; values = cells x fields)", "",
           "| block | GPU | tiles (core leaves) | window overhead | peak GPU memory | encode | decode | "
           "geometry (CPU) | tokenize wall | values/s (wall) | values/s (GPU) |", "|" + "---|" * 11]
    for s, _ in S:
        sec, cps = s["seconds"], s.get("values_per_second") or s["cells_per_second"]   # (before 3 Nov 15:18: old key)
        md.append(f"| {s['block']}^3 | {s['gpu']} | {s['tiling']['tiles']} ({s['tiling']['core']}^3) | "
                  f"{s['tiling']['overhead']:.2f} | {s['peak_gpu_gb']:.1f} GB | {sec['encode']:.0f} s | "
                  f"{sec['decode']:.0f} s | {sec['geometry']:.0f} s | {sec['tokenize_wall'] / 60:.1f} min | "
                  f"{cps['wall'] / 1e6:.2f} M | {cps['gpu'] / 1e6:.2f} M |")
    md += ["", "## Token entropy (zeroth order, bits per token; fixed-length tokens are 23 bits)", "",
           "| block | " + " | ".join(FIELDS) + " |", "|" + "---|" * (1 + len(FIELDS))]
    for s, _ in S:
        md.append(f"| {s['block']}^3 | " + " | ".join(
            f"{s['rows'][f]['entropy_morph'] + s['rows'][f]['entropy_amp']:.2f}" for f in FIELDS) + " |")
    extra = {}
    n_snap = int(a.dataset_snapshots)
    raw = G ** 3 * len(FIELDS) * 4
    md += ["", "## Storage: one snapshot (7 fields) and the whole MHD_256 dataset "
           f"({n_snap:,} snapshots of the same size; fixed-rate tokens, so the ratio is exact)", "",
           "| representation | bytes per snapshot | saved per snapshot | saved | whole dataset | saved on the dataset |",
           "|---|---|---|---|---|---|",
           f"| float32 (The Well's files) | {raw / 1e6:.1f} MB | | | {raw * n_snap / 1e12:.2f} TB | |"]
    storage = dict(float32_bytes=raw, snapshots_in_dataset=n_snap, levels={})
    for s, d in S:
        packed = s["tokens_per_field"] * len(FIELDS) * 23 / 8
        npz = (d / "tokens.npz").stat().st_size
        ent = sum(s["tokens_per_field"] * (s["rows"][f]["entropy_morph"] + s["rows"][f]["entropy_amp"]) / 8
                  for f in FIELDS)
        storage["levels"][str(s["block"])] = dict(packed_23bit_bytes=packed, npz_bytes=npz, entropy0_bytes=ent,
                                                  saved_bytes=raw - packed, saved_frac=1 - packed / raw)
        md.append(f"| {s['block']}^3 tokens, 23 bits each | {packed / 1e6:.2f} MB | {(raw - packed) / 1e6:.1f} MB | "
                  f"{100 * (1 - packed / raw):.2f} % | {packed * n_snap / 1e9:.1f} GB | "
                  f"{(raw - packed) * n_snap / 1e12:.2f} TB |")
    md += ["", "Token files on disk (tokens.npz, int16 indices, zlib): " + ", ".join(
        f"{s['block']}^3 {storage['levels'][str(s['block'])]['npz_bytes'] / 1e6:.2f} MB" for s, _ in S)
        + ". Zeroth-order entropy of the indices (estimate, code tables not counted): " + ", ".join(
        f"{s['block']}^3 {storage['levels'][str(s['block'])]['entropy0_bytes'] / 1e6:.2f} MB" for s, _ in S) + "."]
    extra["storage"] = storage
    if a.alt_runs:                                         # the same levels in another frame (e.g. the domain frame)
        A = sorted((json.loads((Path(d) / "summary.json").read_text()) for d in a.alt_runs.split(",") if d),
                   key=lambda t: t["block"])
        main = {s["block"]: s for s, _ in S}
        md += ["", "## Frame: the calibration-chosen leaf half-size vs other frames (test snapshot, relative L1 %)", "",
               "| block | leaf half-size | " + " | ".join(FIELDS) + " | mean |", "|" + "---|" * (3 + len(FIELDS))]
        for s in sorted(list(main.values()) + A, key=lambda t: (t["block"], -t["leaf_half_size"])):
            tag = " (used)" if any(s is m for m in main.values()) else ""
            md.append(f"| {s['block']}^3 | 1/{round(1 / s['leaf_half_size'])}{tag} | "
                      + " | ".join(f"{s['rows'][f]['relL1']:.2f}" for f in FIELDS) + f" | {s['mean_relL1']:.2f} |")
        extra["alt_frames"] = [{k: t[k] for k in ("block", "frame", "leaf_half_size", "mean_relL1", "rows")} for t in A]
    if a.selftest:
        rows = [json.loads(line) for line in (Path(a.selftest) / "selftest.jsonl").read_text().splitlines()]
        wh = [r for r in rows if r["case"] == "whole"]
        flds = sorted({r["field"] for r in wh}, key=FIELDS.index)
        md += ["", "## Calibration snapshot (first 128^3 cells): leaf half-size sweep, relative L1 % (one whole window)",
               "", "| block | leaf half-size | " + " | ".join(flds) + " | mean |", "|" + "---|" * (3 + len(flds))]
        sweep = {}
        for p_ in sorted({r["block"] for r in wh}):
            for hk in sorted({round(2 * r["frame"] / r["block"]) for r in wh if r["block"] == p_}):
                sel = {r["field"]: r["relL1"] for r in wh if r["block"] == p_ and round(2 * r["frame"] / p_) == hk}
                m = float(np.mean(list(sel.values())))
                sweep.setdefault(p_, {})[hk] = m
                md.append(f"| {p_}^3 | 1/{hk} | " + " | ".join(f"{sel[f]:.3f}" for f in flds) + f" | {m:.3f} |")
        ti = [r for r in rows if r["case"] == "tiled"]
        md += ["", "## Exact windows: tiled vs one whole window (calibration 128^3, GPU bf16)", "",
               "| block | tiles | field | relL1 tiled / whole | max abs diff | rel. L1 of the diff (%) | tokens identical "
               "(morph / amp) | stored-token decode max abs diff |", "|" + "---|" * 8]
        for r in ti:
            w = next(x_ for x_ in wh if x_["block"] == r["block"] and x_["field"] == r["field"]
                     and x_["frame"] == r["frame"])
            md.append(f"| {r['block']}^3 | {r['tiling']['tiles']} (core {r['core']}^3) | {r['field']} | "
                      f"{r['relL1']:.4f} / {w['relL1']:.4f} | {r['tiled_vs_whole_maxabs']:.1e} | "
                      f"{r['tiled_vs_whole_relL1']:.1e} | {100 * r['token_agreement_morph']:.3f} / "
                      f"{100 * r['token_agreement_amp']:.3f} | {r['verify_decode_max_abs']:.1e} |")
        extra["selftest"] = dict(frame_sweep_mean_relL1={str(k): {f"1/{h}": v for h, v in d.items()}
                                                         for k, d in sweep.items()},
                                 tiled=[{k: r[k] for k in ("block", "core", "field", "relL1", "tiled_vs_whole_maxabs",
                                                           "tiled_vs_whole_relL1", "token_agreement_morph",
                                                           "token_agreement_amp", "verify_decode_max_abs")} for r in ti])
    if a.codeopt:                                          # one or more codeopt dirs (field subsets), per block size
        name = {"quant": "encoder tokens", "quant_opt": "optimized tokens", "cont": "continuous, encoder",
                "cont_opt": "continuous, optimized"}
        by_block = {}
        for d in [x_ for x_ in a.codeopt.split(",") if x_]:
            C = json.loads((Path(d) / "codeopt.json").read_text())
            B = by_block.setdefault(C["block"], dict(rows={}, seconds=0.0, peak_gb=0.0, gpu=set(), sub=C["sub"],
                                                     frame=C["frame"], leaf_half_size=C["leaf_half_size"]))
            if (C["sub"], C["frame"]) != (B["sub"], B["frame"]):
                raise ValueError(f"{d}: another sub-volume or frame than the other {C['block']}^3 codeopt runs")
            B["rows"].update(C["rows"])
            B["seconds"] += C["seconds"]
            B["peak_gb"] = max(B["peak_gb"], C["peak_gb"])
            B["gpu"].add(C["gpu"])
        extra["codeopt"] = {}
        for blk, B in sorted(by_block.items()):
            fl = [f for f in FIELDS if f in B["rows"]]
            mean = {m: float(np.mean([B["rows"][f][m]["relL1"] for f in fl])) for m in CO_MODES}
            md += ["", f"## Latent settings at {blk}^3 blocks on the first {B['sub']}^3 cells (as their own domain, "
                   f"leaf half-size 1/{round(1 / B['leaf_half_size'])}), relative L1 %", "",
                   "| setting | " + " | ".join(fl) + " | mean | vs encoder tokens |", "|" + "---|" * (3 + len(fl))]
            for m in CO_MODES:
                md.append(f"| {name[m]} | " + " | ".join(f"{B['rows'][f][m]['relL1']:.2f}" for f in fl)
                          + f" | {mean[m]:.2f} | "
                          + ("" if m == "quant" else f"{100 * (mean[m] / mean['quant'] - 1):+.0f} %") + " |")
            md.append(f"\n{', '.join(sorted(B['gpu']))}; {B['seconds'] / 60:.0f} GPU-min in all, peak "
                      f"{B['peak_gb']:.1f} GB.")
            extra["codeopt"][str(blk)] = dict(sub=B["sub"], frame=B["frame"], leaf_half_size=B["leaf_half_size"],
                                              fields=fl, mean_relL1=mean, rows=B["rows"], seconds=B["seconds"],
                                              peak_gb=B["peak_gb"], gpu=sorted(B["gpu"]))
    low = None
    if a.lowtok:
        low = json.loads((Path(a.lowtok) / "lowtok.json").read_text())["sizes"]
        md += ["", "## Matched bits, another route: low-pass the grid to n^3, tokenize it at 2^3 blocks, interpolate back "
               "(relative L1 % vs the 256^3 truth)", "",
               "| route | tokens per field | compression vs fp32 | " + " | ".join(FIELDS) + " | mean | low-pass alone | "
               "vs the n^3 field |", "|" + "---|" * (6 + len(FIELDS))]
        bl = {s["tokens_per_field"]: s for s, _ in S}
        for n, L in sorted(low.items(), key=lambda t: -int(t[0])):
            md.append(f"| {n}^3 low-pass + 2^3 blocks (h = 1/{round(1 / L['leaf_half_size'])}) | "
                      f"{L['tokens_per_field']:,} | {L['compression_vs_fp32']:.0f}x | "
                      + " | ".join(f"{L['rows'][f]['vs_truth']['relL1']:.2f}" for f in FIELDS)
                      + f" | **{L['mean_relL1']:.2f}** | {L['mean_relL1_lowpass_only']:.2f} | "
                      f"{L['mean_relL1_vs_lowpassed']:.2f} |")
            b = bl.get(L["tokens_per_field"])
            if b:
                md.append(f"| 256^3 at {b['block']}^3 blocks (same bits) | {b['tokens_per_field']:,} | "
                          f"{b['compression_vs_fp32']:.0f}x | " + " | ".join(f"{b['rows'][f]['relL1']:.2f}" for f in FIELDS)
                          + f" | **{b['mean_relL1']:.2f}** | | |")
        extra["lowtok"] = {n: {k: L[k] for k in ("grid", "tokens_per_field", "compression_vs_fp32", "mean_relL1",
                                                 "mean_relL1_lowpass_only", "mean_relL1_vs_lowpassed", "leaf_half_size",
                                                 "peak_gpu_gb", "seconds")} for n, L in low.items()}
    if a.ref64:
        R64 = json.loads(Path(a.ref64).read_text())
        b2 = next((s for s, _ in S if s["block"] == 2), None)
        md += ["", "## The same snapshot at 64^3 (well_mhd64 test member 95, t = 90: its ideal low-pass), Ariadne at 2^3",
               "", "| data | tokens per field | " + " | ".join(FIELDS) + " | mean |", "|" + "---|" * (3 + len(FIELDS)),
               "| 64^3 (paper evaluation, vs the 64^3 field) | 32,768 | "
               + " | ".join(f"{R64['per_field'][f]['relL1']:.2f}" for f in FIELDS)
               + f" | {np.mean([R64['per_field'][f]['relL1'] for f in FIELDS]):.2f} |"]
        for s, _ in S:
            md.append(f"| 256^3, {s['block']}^3 blocks (this run, vs the 256^3 field) | {s['tokens_per_field']:,} | "
                      + " | ".join(f"{s['rows'][f]['relL1']:.2f}" for f in FIELDS) + f" | {s['mean_relL1']:.2f} |")
        extra["ref64"] = R64
    (fig_dir / "tables.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    vel, mag = VECTORS["velocity"], VECTORS["magnetic_field"]
    tex = [r"\begin{tabular}{@{}rrrrrrrr@{}}", r"\toprule",
           r"block & tokens / field & bits / cell & vs.\ fp32 & $\rho$ & $\mathbf{B}$ & $\mathbf{v}$ & mean \\",
           r"\midrule"]
    for s, _ in S:
        r = s["rows"]
        tex.append(f"${s['block']}^3$ & {s['tokens_per_field']:,} & {s['bits_per_cell']:.3g} & "
                   f"{s['compression_vs_fp32']:.0f}$\\times$ & {r['density']['relL1']:.2f} & "
                   f"{np.mean([r[f]['relL1'] for f in mag]):.2f} & {np.mean([r[f]['relL1'] for f in vel]):.2f} & "
                   f"{s['mean_relL1']:.2f} \\\\")
    if low:
        tex.append(r"\midrule")
        for n, L in sorted(low.items(), key=lambda t: -int(t[0])):
            r = L["rows"]
            tex.append(f"${n}^3$ low-pass $+\\,2^3$ & {L['tokens_per_field']:,} & {23.0 * L['tokens_per_field'] / G ** 3:.3g} & "
                       f"{L['compression_vs_fp32']:.0f}$\\times$ & {r['density']['vs_truth']['relL1']:.2f} & "
                       f"{np.mean([r[f]['vs_truth']['relL1'] for f in mag]):.2f} & "
                       f"{np.mean([r[f]['vs_truth']['relL1'] for f in vel]):.2f} & {L['mean_relL1']:.2f} \\\\")
    if base:
        tex.append(r"\midrule")
        for m, B in base.items():
            r = B["rows"]
            tex.append(f"low-pass ${G // m}^3$ & {(G // m) ** 3:,} & {32 / m ** 3:.3g} & {m ** 3:.0f}$\\times$ & "
                       f"{r['density']['relL1']:.2f} & {np.mean([r[f]['relL1'] for f in mag]):.2f} & "
                       f"{np.mean([r[f]['relL1'] for f in vel]):.2f} & {B['mean_relL1']:.2f} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (fig_dir / "table_levels.tex").write_text("\n".join(tex) + "\n")
    summary = dict(levels={str(s["block"]): {k: s.get(k) for k in ("block", "frame", "leaf_half_size",
                                                                       "tokens_per_field", "bits_per_cell",
                                                                       "compression_vs_fp32", "mean_relL1",
                                                                       "mean_relL1_anomaly", "pooled_relL1", "rows",
                                                                       "seconds", "values_per_second",
                                                                       "cells_per_second_all_fields", "peak_gpu_gb",
                                                                       "gpu", "tiling", "verify_decode_max_abs",
                                                                       "verify_decode")}
                           for s, _ in S},
                   lowpass=base, data=S[0][0]["data_provenance"], codec=S[0][0]["codec"], ckpt=S[0][0]["ckpt"],
                   **extra)
    (fig_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    # ── figures ──
    render_slices(plt, x, recs, blocks, S, fig_dir, a)
    render_recon_slices(plt, x, recs, blocks, S, fig_dir, FIELDS, "mhd256_recon_slices_all")
    render_recon_slices(plt, x, recs, blocks, S, fig_dir, [f for f in a.slice_fields.split(",") if f],
                        "mhd256_recon_slices")
    render_spectra(plt, S, runs, fig_dir)
    render_rd(plt, S, base, fig_dir, low, extra.get("codeopt"))
    log("wrote", fig_dir)


def render_slices(plt, x, recs, blocks, S, fig_dir, a):
    G = x[FIELDS[0]].shape[0]
    k = G // 2
    show = [f for f in a.slice_fields.split(",") if f]
    ncol = 1 + 2 * len(blocks)
    fig, axs = plt.subplots(len(show), ncol, figsize=(2.3 * ncol, 2.75 * len(show) + 0.7), dpi=150, squeeze=False)
    for i, f in enumerate(show):
        tv = x[f][:, :, k].T
        lo, hi = np.percentile(tv, [0.5, 99.5])
        cmap = "magma" if f == "density" else "RdBu_r"
        if f != "density":
            m = max(abs(lo), abs(hi))
            lo, hi = -m, m
        ax = axs[i][0]
        ax.imshow(tv, origin="lower", cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
        ax.set_title(f"{LABEL[f]} truth", fontsize=8)
        for j, (p, (s, _)) in enumerate(zip(blocks, S)):
            rv = recs[p][f][:, :, k].T
            ax = axs[i][1 + 2 * j]
            ax.imshow(rv, origin="lower", cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
            ax.set_title(f"{p}$^3$ blocks ({s['compression_vs_fp32']:.0f}x)\nrel. L1 {s['rows'][f]['relL1']:.2f}%",
                         fontsize=8)
            ax = axs[i][2 + 2 * j]
            em = float(np.percentile(np.abs(rv - tv), 99.5)) or 1e-12      # each error panel on its own scale
            ax.imshow(rv - tv, origin="lower", cmap="RdBu_r", vmin=-em, vmax=em, interpolation="nearest")
            ax.set_title(f"{p}$^3$ error\n(colour range $\\pm${em:.2g})", fontsize=8)
        for ax in axs[i]:
            ax.set_xticks([]); ax.set_yticks([])
    md = S[0][0]["data_provenance"]
    fig.suptitle(f"The Well MHD_256 ({G}$^3$, Ma {md['file_attrs'].get('Ma')}, Ms {md['file_attrs'].get('Ms')}, "
                 f"{md['split']} trajectory, t = {md['time']:.2f}), slice z = {k}: Ariadne zero-shot, one 23-bit token "
                 "per block and field", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=1.2)
    fig.savefig(fig_dir / "mhd256_slices.png", facecolor="white")
    fig.savefig(fig_dir / "mhd256_slices.pdf", facecolor="white")
    plt.close(fig)
    # zoom: a 64^2 corner of one field, all levels side by side
    f = show[0]
    z0 = slice(G // 2 - 32, G // 2 + 32)
    fig, axs = plt.subplots(1, 1 + len(blocks), figsize=(2.6 * (1 + len(blocks)), 2.9), dpi=150, squeeze=False)
    tv = x[f][z0, z0, k].T
    lo, hi = np.percentile(tv, [0.5, 99.5])
    cmap = "magma" if f == "density" else "RdBu_r"
    axs[0][0].imshow(tv, origin="lower", cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
    axs[0][0].set_title(f"{LABEL[f]} truth (64$^2$ zoom)", fontsize=8)
    for j, p in enumerate(blocks):
        axs[0][1 + j].imshow(recs[p][f][z0, z0, k].T, origin="lower", cmap=cmap, vmin=lo, vmax=hi,
                             interpolation="nearest")
        axs[0][1 + j].set_title(f"{p}$^3$ blocks", fontsize=8)
    for ax in axs[0]:
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(fig_dir / "mhd256_zoom.png", facecolor="white")
    fig.savefig(fig_dir / "mhd256_zoom.pdf", facecolor="white")
    plt.close(fig)


def render_recon_slices(plt, x, recs, blocks, S, fig_dir, fields, name):
    """Slice z = G/2 of the truth and of each level's reconstruction, one row per field, one colour scale per row
    (the truth's 0.5 / 99.5 % range; symmetric for the signed fields)."""
    G = x[FIELDS[0]].shape[0]
    k = G // 2
    ncol = 1 + len(blocks)
    fig, axs = plt.subplots(len(fields), ncol, figsize=(2.5 * ncol + 0.6, 2.85 * len(fields) + 0.6), dpi=150,
                            squeeze=False, layout="constrained")
    for i, f in enumerate(fields):
        tv = x[f][:, :, k].T
        lo, hi = np.percentile(tv, [0.5, 99.5])
        cmap = "magma" if f == "density" else "RdBu_r"
        if f != "density":
            m = max(abs(lo), abs(hi))
            lo, hi = -m, m
        im = axs[i][0].imshow(tv, origin="lower", cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
        axs[i][0].set_title(f"{LABEL[f]}: truth\n(float32, 32 bits per cell)", fontsize=7.5)
        for j, (p, (s, _)) in enumerate(zip(blocks, S)):
            axs[i][1 + j].imshow(recs[p][f][:, :, k].T, origin="lower", cmap=cmap, vmin=lo, vmax=hi,
                                 interpolation="nearest")
            axs[i][1 + j].set_title(f"{p}$^3$ blocks: {s['bits_per_cell']:.3g} bits per cell "
                                    f"({s['compression_vs_fp32']:.0f}x)\nrel. L1 {s['rows'][f]['relL1']:.2f}%",
                                    fontsize=7.5)
        for ax in axs[i]:
            ax.set_xticks([]); ax.set_yticks([])
        fig.colorbar(im, ax=list(axs[i]), fraction=0.025, pad=0.01, aspect=15)
    md = S[0][0]["data_provenance"]
    fig.suptitle(f"The Well MHD_256 ({G}$^3$, Ma {md['file_attrs'].get('Ma')}, Ms {md['file_attrs'].get('Ms')}, "
                 f"{md['split']} trajectory, t = {md['time']:.2f}), slice z = {k}\ntruth and Ariadne's zero-shot "
                 "reconstructions, one 23-bit token per block and field", fontsize=9)
    fig.savefig(fig_dir / f"{name}.png", facecolor="white", bbox_inches="tight")
    fig.savefig(fig_dir / f"{name}.pdf", facecolor="white", bbox_inches="tight")
    plt.close(fig)


def render_spectra(plt, S, runs, fig_dir):
    """Row 1: shell spectra of the truth, each reconstruction and each error; row 2: the error's share per shell
    E_err / E_true (scales above 1 are lost); row 3: the per-shell coherence of reconstruction and truth."""
    sp = {s["block"]: dict(np.load(d / "spectra.npz")) for s, d in S}
    G = S[0][0]["grid"]
    names = [("velocity", "velocity, $\\frac{1}{2}|\\hat v|^2$"),
             ("magnetic_field", "magnetic field, $\\frac{1}{2}|\\hat B|^2$"),
             ("density", "density, $\\frac{1}{2}|\\hat\\rho|^2$")]
    colors = {2: "#1f77b4", 4: "#ff7f0e", 8: "#2ca02c"}
    fig, axs = plt.subplots(3, len(names), figsize=(4.3 * len(names), 9.6), dpi=150, squeeze=False,
                            sharex=True)
    p0 = S[0][0]["block"]
    for j, (nm, title) in enumerate(names):
        k = sp[p0][f"{nm}_k"]
        sel = (k >= 1) & (k <= G // 2)
        et = sp[p0][f"{nm}_true"][sel]
        ax = axs[0][j]
        ax.loglog(k[sel], et, color="black", lw=1.8, label="truth")
        for s, _ in S:
            p = s["block"]
            c = colors.get(p)
            ax.loglog(k[sel], sp[p][f"{nm}_pred"][sel], color=c, lw=1.2, label=f"{p}$^3$ reconstruction")
            ax.loglog(k[sel], sp[p][f"{nm}_err"][sel], color=c, lw=1.0, ls="--", label=f"{p}$^3$ error")
        ax.set_title(title, fontsize=9)
        ax.set_ylim(max(et.min() * 1e-3, 1e-16), et.max() * 3)
        ax = axs[1][j]
        for s, _ in S:
            p = s["block"]
            ax.loglog(k[sel], sp[p][f"{nm}_err"][sel] / et, color=colors.get(p), lw=1.2, label=f"{p}$^3$")
        ax.axhline(1.0, color="black", lw=0.6)
        ax.set_ylim(1e-5, 10)
        ax = axs[2][j]
        for s, _ in S:
            p = s["block"]
            ax.semilogx(k[sel], sp[p][f"{nm}_coherence"][sel], color=colors.get(p), lw=1.2, label=f"{p}$^3$")
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("wavenumber k")
        for r in range(3):
            for s, _ in S:
                axs[r][j].axvline(G / (2 * s["block"]), color=colors.get(s["block"]), lw=0.6, ls=":")
    axs[0][0].set_ylabel("E(k)")
    axs[1][0].set_ylabel("E$_{err}$(k) / E$_{true}$(k)")
    axs[2][0].set_ylabel("coherence")
    axs[0][0].legend(fontsize=6.5)
    axs[1][0].legend(fontsize=7)
    fig.suptitle("The Well MHD_256, one 256$^3$ snapshot: shell spectra of the truth, Ariadne's reconstructions and "
                 "their errors (dotted: block scale k = G / 2p)", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(fig_dir / "mhd256_spectra.png", facecolor="white")
    fig.savefig(fig_dir / "mhd256_spectra.pdf", facecolor="white")
    plt.close(fig)


def render_rd(plt, S, base, fig_dir, low=None, co=None):
    """Mean relative L1 over the 7 fields vs compression (shaded: min-max over the fields): Ariadne's block sizes on
    the full grid, the low-pass + 2^3 route at the same bits (lowtok), and the ideal low-pass with fp32 / fp16 values."""
    fig, ax = plt.subplots(1, 1, figsize=(5.4, 3.9), dpi=150)
    cr = [s["compression_vs_fp32"] for s, _ in S]
    per = np.array([[s["rows"][f]["relL1"] for f in FIELDS] for s, _ in S])
    ax.fill_between(cr, per.min(1), per.max(1), color="black", alpha=0.12, lw=0)
    ax.loglog(cr, [s["mean_relL1"] for s, _ in S], color="black", lw=2.0, marker="o",
              label="Ariadne, 2$^3$ / 4$^3$ / 8$^3$ blocks on 256$^3$")
    for s, _ in S:
        ax.annotate(f"{s['block']}$^3$", (s["compression_vs_fp32"], s["mean_relL1"]), textcoords="offset points",
                    xytext=(6, -11), fontsize=8)
    if low:
        ns = sorted(low, key=lambda n: -int(n))
        c = "#7b3fb5"
        x_ = [low[n]["compression_vs_fp32"] for n in ns]
        pl = np.array([[low[n]["rows"][f]["vs_truth"]["relL1"] for f in FIELDS] for n in ns])
        ax.fill_between(x_, pl.min(1), pl.max(1), color=c, alpha=0.12, lw=0)
        ax.loglog(x_, [low[n]["mean_relL1"] for n in ns], color=c, lw=1.6, ls="-.", marker="D", ms=5,
                  label="low-pass to n$^3$, Ariadne 2$^3$ blocks")
        for n in ns:
            ax.annotate(f"n = {n}", (low[n]["compression_vs_fp32"], low[n]["mean_relL1"]), textcoords="offset points",
                        xytext=(-46, 4), fontsize=7, color=c)
    if co:                                                 # optimized tokens (same bits), on the codeopt sub-volume
        bs = sorted(co, key=int)
        x_ = [32.0 * int(b) ** 3 / 23.0 for b in bs]
        c = "#d62728"
        ax.loglog(x_, [co[b]["mean_relL1"]["quant"] for b in bs], ls="none", marker="o", ms=5, mfc="none",
                  mec="black", label=f"encoder tokens, first {co[bs[0]]['sub']}$^3$ cells")
        ax.loglog(x_, [co[b]["mean_relL1"]["quant_opt"] for b in bs], color=c, lw=1.4, marker="*", ms=9,
                  label=f"optimized tokens (same bits), first {co[bs[0]]['sub']}$^3$ cells")
    if base:
        ms = sorted(base)
        ax.loglog([base[m]["compression_fp32"] for m in ms], [base[m]["mean_relL1"] for m in ms], color="gray",
                  ls="--", marker="s", ms=4, label="ideal low-pass, fp32 values")
        ax.loglog([base[m]["compression_fp16"] for m in ms], [base[m]["mean_relL1"] for m in ms], color="gray",
                  ls=":", marker="s", ms=4, mfc="none", label="ideal low-pass, fp16 values")
    ax.set_xlabel("compression vs float32")
    ax.set_ylabel("relative L1 error (%), mean of 7 fields")
    ax.grid(True, which="both", lw=0.3, alpha=0.5)
    ax.legend(fontsize=7, loc="lower right")
    ax.set_title("The Well MHD_256, one 256$^3$ snapshot (7 fields), Ariadne zero-shot\n(shaded: range over the fields)",
                 fontsize=8.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "mhd256_error_vs_compression.png", facecolor="white")
    fig.savefig(fig_dir / "mhd256_error_vs_compression.pdf", facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["download", "calib", "plan", "compute", "selftest", "codeopt", "lowtok", "ref64",
                                     "report"])
    ap.add_argument("--ckpt", default="/path/to/work/ariadne/AE/Ariadne_public_fields_geo/ckpt_final.pt")
    ap.add_argument("--data", default="", help="local snapshot (download's .h5)")
    ap.add_argument("--codec", default="", help="calib's FieldCodec records (json)")
    ap.add_argument("--out", default="")
    ap.add_argument("--force", action="store_true")
    # download
    ap.add_argument("--split", default="test", choices=["train", "valid", "test"])
    ap.add_argument("--params", default="Ma_2_Ms_2", help="The Well file stem after MHD_, e.g. Ma_0.7_Ms_0.5")
    ap.add_argument("--traj", type=int, default=0)
    ap.add_argument("--time", type=int, default=90)
    ap.add_argument("--out-dir", default="/path/to/scratch/ariadne/raw/well_mhd256")
    ap.add_argument("--threads", type=int, default=8)
    # plan / compute
    ap.add_argument("--grid", type=int, default=256)
    ap.add_argument("--block", type=int, default=2, help="block edge in cells (2 as trained, 4, 8)")
    ap.add_argument("--core", type=int, default=64, help="tile core edge in leaves")
    ap.add_argument("--check-m", type=int, default=0, help="plan: also build the reach tables with this M and compare")
    ap.add_argument("--show", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=1 << 18)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--sub", type=int, default=0, help="only the first --sub^3 cells (smoke tests, selftest)")
    ap.add_argument("--verify-decode", default="", help="compute: fields re-decoded from the stored tokens (or all)")
    ap.add_argument("--sizes", default="128,64", help="lowtok: low-passed grid sizes n (tokenized at 2^3 blocks)")
    ap.add_argument("--items", default=str(REPO / "renders/joint_eval_public/Ariadne_public_fields_geo/"
                                                   "well_mhd64_items.npz"), help="ref64: eval_joint --per-item file")
    ap.add_argument("--member", type=int, default=95, help="ref64: well_mhd64 member (test, Ma 2, Ms 2)")
    ap.add_argument("--frame", default="", help="compute: coordinate frame, G or h<k> (default: the grid, dx = 1 / G)")
    # selftest
    ap.add_argument("--cases", default="2:32,4:16,8:8", help="selftest: block:core pairs")
    ap.add_argument("--fields", default="density,velocity_x", help="selftest fields")
    ap.add_argument("--frames", default="256,h32,h64,h128", help="selftest: frames of the whole-window runs: G (dx = 1 / "
                                                                 "G) or h<k> (leaf half-size 1 / k; h64 = training grids)")
    ap.add_argument("--main-frame", type=int, default=256)
    # codeopt: code_opt_eval.py's options with the defaults of its FINAL four-setting run (as cbl_code_opt.py)
    ap.add_argument("--opt-max-leaves", type=int, default=32768)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--lr-m", type=float, default=0.03)
    ap.add_argument("--lr-a", type=float, default=2.0)
    ap.add_argument("--topk", type=int, default=4)
    ap.add_argument("--amp-steps", default="-1,0,1")
    ap.add_argument("--sweeps", type=int, default=1)
    ap.add_argument("--qopt", choices=["snap", "anneal"], default="anneal")
    ap.add_argument("--anneal-steps", type=int, default=200)
    ap.add_argument("--anneal-k", type=int, default=16)
    ap.add_argument("--kappa", default="50,5000")
    ap.add_argument("--anneal-lr-m", type=float, default=0.01)
    ap.add_argument("--anneal-lr-a", type=float, default=1.0)
    ap.add_argument("--anneal-every", type=int, default=10)
    ap.add_argument("--anneal-from", choices=["cont_opt", "cont"], default="cont")
    ap.add_argument("--co-fields", default="", help="codeopt: comma-separated subset of the fields (default all)")
    # report
    ap.add_argument("--runs", default="", help="report: compute --out dirs, comma-separated")
    ap.add_argument("--fig", default="renders/mhd_large")
    ap.add_argument("--slice-fields", default="density,velocity_x,magnetic_field_y")
    ap.add_argument("--no-baseline", action="store_true")
    ap.add_argument("--alt-runs", default="", help="report: the same levels in other frames (compute --out dirs)")
    ap.add_argument("--selftest", default="", help="report: selftest --out dir (frame sweep, tiled vs whole)")
    ap.add_argument("--codeopt", default="", help="report: codeopt --out dirs, comma-separated (merged per block)")
    ap.add_argument("--ref64", default="", help="report: Ariadne's per-field result on the 64^3 copy (json)")
    ap.add_argument("--lowtok", default="", help="report: lowtok --out dir (low-pass + 2^3 at matched bits)")
    ap.add_argument("--dataset-snapshots", type=int, default=10000,
                    help="report: snapshots in the whole dataset for the storage table (MHD_256: 100 trajectories x "
                         "100 times)")
    a = ap.parse_args()
    {"download": download, "calib": calib, "plan": plan, "compute": compute, "selftest": selftest,
     "codeopt": codeopt, "lowtok": lowtok, "ref64": ref64, "report": report}[a.mode](a)


if __name__ == "__main__":
    main()
