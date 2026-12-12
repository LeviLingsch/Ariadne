#!/usr/bin/env python
"""SparsePCGC (Wang et al., TPAMI 2022; NJUVISION/SparsePCGC, MIT licence) with its published pretrained weights on
voxelised point clouds (5 Nov 2026; the learned point-cloud codec next to G-PCC / Draco in geometry_rd_public).

The codec is sparsepcgc_torch.py: SparsePCGC's dense models and coder re-implemented in PyTorch on minkowski_shim.py
(running the downloaded SparsePCGC code or compiling MinkowskiEngine was not allowed here), loading the published
checkpoints with weights_only=True; entropy coding with torchac 0.9.3 (from --pydeps), as the original. Runs in
blackwell_venv (any GPU).

Modes per item and depth D = D0 + rel (the item's points voxelised exactly as geometry_rd_public.voxels does; export npz
from learned_pcc_baseline.py, key Q<D>), each encoded to a bitstream and DECODED from it:
  lossless      the dense lossless coder (ckpts/dense, 8-stage SOPA): the voxel set at D, decoded exactly;
  sr<k>         the dense lossy coder, SR route (LossyCoderDense scale_SR = k): max-pooled k times, coded losslessly at
                D - k, k learned upsamplings (ckpts/dense_1stage) back to D keeping the top-n voxels (n sent per scale);
  ae / ae_sr<k> the same after k SR steps with the SLNE autoencoder (ckpts/dense_slne, scale_AE = 1): occupancy one
                scale coarser + 32-channel latents two scales coarser, decoded by one more learned upsampling.
These are the authors' six dense lossy rate points (scale_AE, scale_SR) and the lossless coder, at every depth; the
lossy modes are decoded at every --rho (top-k ratio of the learned upsampling, a decoder-side setting: setting suffix
r<rho>; 1 = the authors' default).
Bits = the packed file as the authors pack it (BasicCoder.pack_bitstream: count + lengths + streams; the last stream
the <= 32 coarsest voxels as int16) + the SLNE stream (16-byte header + latents) + 32 bits per sent voxel count (the
authors count 4 bits per count; --validate reports both). Ideal code lengths (-sum log2 p) are kept alongside.
Times: wall clock with CUDA synchronisation, after a warm-up (encode = downscale + coding; decode = entropy decoding +
upsampling). base_ok: the losslessly coded set decoded from the bitstream equals the encoder's.

--validate PLY,... reproduces the authors' 8iVFB rate points R0-R5 and compares bits per point and D1 PSNR (MPEG
pc_error p2point, peak --peak) with their results/dense_lossy/ours.csv (--published).

-> <out>/<dataset>_<item>.npz: D<setting> int32 decoded voxel indices per setting + meta (JSON string).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


MODES = {"lossless": None, "sr1": (0, 1), "sr2": (0, 2), "sr3": (0, 3), "ae": (1, 0), "ae_sr1": (1, 1),
         "ae_sr2": (1, 2)}


def keyset(Q):
    Q = np.asarray(Q, np.int64)
    return np.unique((Q[:, 2] << 42) | (Q[:, 1] << 21) | Q[:, 0])


class Runner:
    def __init__(self, ckpts, pydeps):
        sys.path.insert(0, str(HERE))
        sys.path.append(pydeps)
        import torch
        torch.backends.cuda.matmul.allow_tf32 = False
        import sparsepcgc_torch as SP
        self.torch, self.SP = torch, SP
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.codec = SP.SparsePCGC(ckpts, self.dev)
        self.gpu = torch.cuda.get_device_name() if self.dev.type == "cuda" else "cpu"

    def sync(self):
        if self.dev.type == "cuda":
            self.torch.cuda.synchronize()

    def run(self, Q, mode, rhos=(1.0,)):
        """-> (decoded voxel indices, bits, enc_s, dec_s, extras); lossy modes with several rhos: lists of decoded sets
        and decode times (one per rho; the base is decoded once, its time counted in every rho's decode time)"""
        torch, SP, c = self.torch, self.SP, self.codec
        with torch.no_grad():
            x = SP.sparse(Q, self.dev)
            self.sync()
            t0 = time.time()
            if MODES[mode] is None:
                streams, ideal = c.encode_lossless(x)
                self.sync()
                t1 = time.time()
                xd = c.decode_lossless(streams)
                self.sync()
                t2 = time.time()
                Qd = xd.C[:, 1:].cpu().numpy().astype(np.int32)
                bits = c.packed_bits(streams)
                return Qd, bits, t1 - t0, t2 - t1, dict(
                    base_voxels=int(len(Q)), base_ok=bool(np.array_equal(keyset(Qd), keyset(Q))), counts=[],
                    ae_bits=0, ideal_bits=ideal + 8 * (4 + 4 * len(streams)))
            sae, ssr = MODES[mode]
            xb, bae, iae, counts = c.downscale(x, sae, ssr)
            streams, ideal = c.encode_lossless(xb)
            self.sync()
            t1 = time.time()
            xbd = c.decode_lossless(streams)
            self.sync()
            tb = time.time() - t1
            outs, tds = [], []
            for rho in rhos:
                t2 = time.time()
                try:
                    xd = c.upscale(xbd, bae, counts, rho)
                except torch.OutOfMemoryError:
                    if rho == 1 or len(rhos) == 1:
                        raise
                    torch.cuda.empty_cache()                   # a large rho at a fine depth: drop this rho only
                    outs.append(None)
                    tds.append(None)
                    continue
                self.sync()
                outs.append(xd.C[:, 1:].cpu().numpy().astype(np.int32))
                tds.append(tb + time.time() - t2)
                del xd
            Qb, Qbd = xb.C[:, 1:].cpu().numpy(), xbd.C[:, 1:].cpu().numpy()
            ae_bits = 8 * len(bae) if bae is not None else 0
            bits = c.packed_bits(streams) + 32 * len(counts) + ae_bits
            one = len(rhos) == 1
            return outs[0] if one else outs, bits, t1 - t0, tds[0] if one else tds, dict(
                base_voxels=int(len(Qb)), base_ok=bool(np.array_equal(keyset(Qbd), keyset(Qb))), counts=counts,
                ae_bits=ae_bits, ideal_bits=ideal + 8 * (4 + 4 * len(streams)) + 32 * len(counts) + iae)

    def warmup(self):
        g = np.stack(np.meshgrid(*[np.arange(48)] * 3, indexing="ij"), -1).reshape(-1, 3)
        r = np.linalg.norm(g - 23.5, axis=1)
        sh = g[np.abs(r - 18) < 0.9].astype(np.int32)
        for m in ("lossless", "sr1", "ae"):
            Qd, bits, te, td, ex = self.run(sh, m)
            log(f"warm-up {m:8s}: {len(sh):,} vox -> {len(Qd):,}, {bits / len(sh):.3f} bpp (ideal "
                f"{ex['ideal_bits'] / len(sh):.3f}), base_ok {ex['base_ok']}, enc {te:.2f} s dec {td:.2f} s")


def read_ply_xyz(path):
    """ASCII PLY (the authors' 8iVFB test files) -> integer voxel coordinates (unique)"""
    with open(path, "rb") as fh:
        n = None
        while True:
            ln = fh.readline().decode().strip()
            if ln.startswith("element vertex"):
                n = int(ln.split()[-1])
            if ln == "end_header":
                break
        P = np.loadtxt(fh, max_rows=n, usecols=(0, 1, 2))
    return np.unique(np.rint(P).astype(np.int32), axis=0)


def d1_psnr(A, B, peak):
    """MPEG pc_error D1 (point-to-point): mseF = max over both directions of the mean squared nearest-neighbour
    distance; PSNR = 10 log10(3 peak^2 / mseF)"""
    from scipy.spatial import cKDTree
    dab = cKDTree(B).query(A, workers=-1)[0]
    dba = cKDTree(A).query(B, workers=-1)[0]
    mse = max(float(np.mean(dab ** 2)), float(np.mean(dba ** 2)))
    return mse, float(10 * np.log10(3 * peak ** 2 / mse))


def validate(a, R, out):
    """the authors' LossyCoderDense rate points R0..R5 = (scale_AE, scale_SR) (1,0) (0,1) (1,1) (0,2) (1,2) (0,3)"""
    import csv
    pub = {}
    if a.published:
        with open(a.published) as fh:
            for r in csv.DictReader(fh):
                pub[Path(r["filedir"]).stem] = r
    res = []
    for path in [x for x in a.validate.split(",") if x]:
        Q = read_ply_xyz(path)
        stem, N = Path(path).stem, len(Q)
        Qd, bits, te, td, ex = R.run(Q, "lossless")
        res.append(dict(file=stem, n=N, rate="lossless", bpp=bits / N, ideal_bpp=ex["ideal_bits"] / N, enc_s=te, dec_s=td,
                        base_ok=ex["base_ok"]))
        log(f"{stem} ({N:,} pts) lossless: {bits / N:.4f} bpp (ideal {ex['ideal_bits'] / N:.4f}), exact "
            f"{ex['base_ok']}, enc {te:.2f} s dec {td:.2f} s")
        for j, m in enumerate(["ae", "sr1", "ae_sr1", "sr2", "ae_sr2", "sr3"]):
            Qd, bits, te, td, ex = R.run(Q, m)
            theirs = bits - 32 * len(ex["counts"]) + 4 * len(ex["counts"])
            mse, psnr = d1_psnr(Q.astype(np.float64), Qd.astype(np.float64), a.peak)
            p = pub.get(stem)
            r = dict(file=stem, n=N, rate=f"R{j}", mode=m, bpp=bits / N, bpp_authors_accounting=theirs / N,
                     ideal_bpp=ex["ideal_bits"] / N, n_dec=int(len(Qd)), d1_mse=mse, d1_psnr=psnr, enc_s=te, dec_s=td,
                     base_ok=ex["base_ok"],
                     published_bpp=float(p[f"R{j}_bpp"]) if p else None,
                     published_d1_mse=float(p[f"R{j}_mseF      (p2point)"]) if p else None,
                     published_d1_psnr=float(p[f"R{j}_mseF,PSNR (p2point)"]) if p else None,
                     published_n_dec=int(p[f"R{j}_num_points"]) if p else None)
            res.append(r)
            log(f"{stem} R{j} {m:7s}: bpp {theirs / N:.4f} (published {r['published_bpp']}) | D1 PSNR {psnr:.3f} "
                f"(published {r['published_d1_psnr']}) | {len(Qd):,} pts | base_ok {ex['base_ok']} | "
                f"enc {te:.2f} s dec {td:.2f} s")
            (out / "validate.json").write_text(json.dumps(res, indent=1))
    log(f"wrote {out}/validate.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpts", required=True, help="the unpacked published models (ckpts/dense, dense_1stage, dense_slne)")
    ap.add_argument("--pydeps", default="/path/to/scratch/ariadne/learned_pcc/pydeps",
                    help="pip --target dir with torchac 0.9.3 (+ ninja for its JIT build)")
    ap.add_argument("--inp", default="", help="dir of export npz files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rel", default="-4,-3,-2,-1,0,1,2", help="depths relative to D0")
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--rho", default="1", help="lossy modes: decoder top-k ratios (comma list; 1 = the authors')")
    ap.add_argument("--only", default="", help="comma list of <dataset>_<item> stems (default: all)")
    ap.add_argument("--validate", default="", help="comma list of the authors' 8iVFB .ply test clouds")
    ap.add_argument("--published", default="", help="validate: the authors' results/dense_lossy/ours.csv")
    ap.add_argument("--peak", type=float, default=1023.0, help="validate: D1 PSNR peak (the authors' psnr_resolution)")
    a = ap.parse_args()
    R = Runner(a.ckpts, a.pydeps)
    R.warmup()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.validate:
        validate(a, R, out)
        return
    rels = [int(x) for x in a.rel.split(",") if x]
    rhos = [float(x) for x in a.rho.split(",") if x]
    modes = [m for m in a.modes.split(",") if m]
    only = {s for s in a.only.split(",") if s}
    for f in sorted(Path(a.inp).glob("*.npz")):
        if only and f.stem not in only:
            continue
        g = out / f.name
        if g.exists():
            continue
        z = np.load(f)
        D0, N = int(z["D0"]), int(z["n_points"])
        arrs, rows = {}, []
        for k in rels:
            D = D0 + k
            if f"Q{D}" not in z:
                continue
            Q = z[f"Q{D}"]
            for m in modes:
                if MODES[m] is not None and D - sum(MODES[m]) < 2:
                    continue
                rh = [1.0] if MODES[m] is None else rhos
                try:
                    Qds, bits, te, tds, ex = R.run(Q, m, rh)
                except Exception as e:                        # noqa: BLE001  (e.g. out of memory on a huge set)
                    log(f"  {f.stem} {m}@{k:+d} failed: {type(e).__name__}: {str(e)[:200]}")
                    R.torch.cuda.empty_cache()
                    continue
                if len(rh) == 1:
                    Qds, tds = [Qds], [tds]
                for rho, Qd, td in zip(rh, Qds, tds):
                    name = f"{m}@{k:+d}" + ("" if rho == 1 else f"r{rho:g}")
                    if Qd is None:
                        log(f"  {f.stem} {name} skipped: out of GPU memory")
                        continue
                    arrs[f"D{name}"] = Qd
                    rows.append(dict(setting=name, mode=m, rel=k, depth=D, rho=rho, bits=int(bits),
                                     voxels_in=int(len(Q)), voxels_out=int(len(Qd)), enc_s=te, dec_s=td, **ex))
                    log(f"  {f.stem} {name:14s} D{D} {len(Q):>9,} vox -> {len(Qd):>9,} | {bits / N:7.3f} b/pt (ideal "
                        f"{ex['ideal_bits'] / N:7.3f}) | enc {te:6.2f} s dec {td:6.2f} s | base_ok {ex['base_ok']}")
        meta = dict(item=f.stem, D0=D0, n_points=N, rows=rows, device=R.gpu, torch=R.torch.__version__,
                    codec="sparsepcgc_torch.py (SparsePCGC dense / dense_1stage / dense_slne, published weights)",
                    max_mem_gb=R.torch.cuda.max_memory_allocated() / 2 ** 30 if R.dev.type == "cuda" else None)
        np.savez_compressed(g, meta=json.dumps(meta), **arrs)
        log(f"{f.stem}: {len(rows)} settings")
    log("done")


if __name__ == "__main__":
    main()
