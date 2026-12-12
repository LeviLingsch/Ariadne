"""Merge per-member-shard token .nc files (from parallel tokenize_dataset.py runs)
into one file, concatenated along the member dimension.

Each shard has a `member` coordinate of GLOBAL member ids; shards are stitched in
ascending member order so the merged `member` coord is 0..N-1. All other dims,
token variables, variable attrs and global attrs are taken from the first shard
(they are identical across shards: same AE, same normalization, same split).

    python scripts/merge_token_shards.py --out final.nc --shards s0.nc s1.nc ...
"""
from __future__ import annotations

import argparse
from pathlib import Path

import netCDF4 as nc
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--shards", nargs="+", required=True)
    args = p.parse_args()

    # Open shards, order by their starting (minimum) global member id.
    metas = []
    for s in args.shards:
        d = nc.Dataset(str(s), "r")
        members = np.asarray(d.variables["member"][:], dtype=np.int64)
        metas.append((int(members.min()), d, members))
    metas.sort(key=lambda x: x[0])
    ds0 = metas[0][1]
    total = int(sum(len(m[2]) for m in metas))

    token_var_names = [v for v in ds0.variables if v.startswith("tokens_")]
    spatial = [ds0.dimensions[dn].size for dn in ("tx", "ty", "tz")]
    print(f"[merge] {len(metas)} shards -> {total} members; token vars={token_var_names}")

    out_path = Path(args.out)
    if out_path.exists():
        out_path.unlink()
    out = nc.Dataset(str(out_path), "w", format="NETCDF4")
    out.createDimension("member", total)
    for dn in ("time", "tx", "ty", "tz"):
        out.createDimension(dn, ds0.dimensions[dn].size)

    mv = out.createVariable("member", "i4", ("member",))
    tv = out.createVariable("time", "f4", ("time",))
    tv[:] = ds0.variables["time"][:]

    out_vars = {}
    for vn in token_var_names:
        sv = ds0.variables[vn]
        ov = out.createVariable(
            vn, sv.dtype, ("member", "time", "tx", "ty", "tz"),
            zlib=True, complevel=4, shuffle=True, chunksizes=(1, 1, *spatial),
        )
        for a in sv.ncattrs():
            ov.setncattr(a, sv.getncattr(a))
        out_vars[vn] = ov

    for a in ds0.ncattrs():
        out.setncattr(a, ds0.getncattr(a))

    offset = 0
    for start_id, d, members in metas:
        n = len(members)
        mv[offset : offset + n] = np.asarray(members, dtype=np.int32)
        for vn in token_var_names:
            out_vars[vn][offset : offset + n] = d.variables[vn][:]  # one var-block at a time
        print(f"[merge] members [{start_id}, {start_id + n}) -> rows [{offset}, {offset + n})", flush=True)
        offset += n
        d.close()

    out.close()
    assert offset == total, f"row count mismatch {offset} != {total}"
    print(f"[merge] wrote {out_path} ({out_path.stat().st_size / 2**30:.2f} GiB, {total} members)")


if __name__ == "__main__":
    main()
