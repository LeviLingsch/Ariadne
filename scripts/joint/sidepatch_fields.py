#!/usr/bin/env python
"""Surface PDE fields (SuperWing Cp / Cf, ...) tokenized on plain octree cubes vs side-aware patches, same tokenizer
(the final Ariadne checkpoint, zero-shot), at an equal token count (20 Oct 2026).

Patches as in levelset_sidepatch.py: the octree is built at n_max' so that cubes + extra B patches = the plain n_max
token count; every two-sided cube (normals more than 70 deg from the cube's mean) is split by the principal axis of its
normals (signs consistent between neighbouring split cubes) into its A points and B points (one extra token, same cube
box). The two sides of the surface are coded in separate passes (levelset_sidepatch.assign_layers: A patches + the
one-sided cubes continuing the A skin, B patches + those continuing the B skin; own kNN leaf graph each), so the
partition of unity never blends the two sides of a thin part. Each field's tokens are decoded at its own points
(each point in its own patch). Also reported: side-aware at the plain n_max (more tokens; the split alone).
Errors: relative L1 / L2 over all points, and over the points in the plain cubes' two-sided cubes (trailing edges,
tips: where the two sides meet).

  JOINT_REGISTRY=ariadne/joint/registry_new_shapes.yaml python scripts/joint/sidepatch_fields.py run \
      --items superwing:507 --ckpt $AE/Ariadne_v2q_F_vq8192/ckpt_final.pt --out $SCRATCH/.../fields
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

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


SP = load_module("levelset_sidepatch", HERE / "levelset_sidepatch.py")
LC, LS, GC = SP.LC, SP.LS, SP.GC


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class FixedCoder(GC.Coder):
    """Coder.code with fixed per-field normalisation (the item's mean / std over ALL its points), so that coding the
    two layers in separate passes does not give the side-aware patches an extra per-layer offset / scale."""

    def code_fixed(self, lv, extent, fields, queries, q_own, stats):
        out = [np.empty(len(queries)) for _ in fields]
        for i in range(0, len(queries), self.chunk_q):
            Y, own = queries[i:i + self.chunk_q], np.asarray(q_own[i:i + self.chunk_q], np.int64)
            p_pt, p_leaf, p_u, p_own = GC.pou_pairs(Y, lv["center"], lv["half"], lv["depth"], GC.OVERLAP, own=own,
                                                    workers=16)
            geo = dict(lv["geo"], p_pt=p_pt, p_leaf=p_leaf, p_u=p_u, p_own=p_own, q_leaf=own,
                       q_slot=np.zeros(len(Y), np.int64), q_gidx=np.zeros(len(Y), np.int64), n_q=len(Y))
            ws = [GC.finish(geo, lv["idx"], ((f - mu) / sd).astype(np.float32), 1.0, dict(geometry_codec=True),
                            extent=extent) for f, (mu, sd) in zip(fields, stats)]
            preds, _ = self.ev.run(ws, collect_tokens=False)
            for k, (mu, sd) in enumerate(stats):
                out[k][i:i + len(Y)] = mu + sd * preds[k]
        return out


def owner(lc, n):
    perm, count = np.asarray(lc.perm, np.int64), np.asarray(lc.count, np.int64)
    own = np.empty(n, np.int64)
    own[perm] = np.repeat(np.arange(len(count)), count)
    return own


def code_layer(coder, P, ext, center, half, depth, members, values, knn, n_slots, stats):
    """members: list of point-id arrays (one per patch) -> decoded values at those points (concatenated order)."""
    T = len(members)
    count = np.array([len(m) for m in members], np.int64)
    idx = np.concatenate(members) if T else np.zeros(0, np.int64)
    start = np.concatenate([[0], np.cumsum(count)[:-1]]) if T else np.zeros(0, np.int64)
    cells = SimpleNamespace(idx=idx, start=start, count=count, center=center, half=half)
    ptr, src = SP.knn_graph(center, half, knn)
    dst = np.repeat(np.arange(T, dtype=np.int64), np.diff(ptr))
    lv = coder.leaves(P, cells, depth, src, dst, n_slots)
    own = np.repeat(np.arange(T), count)
    Q = P[idx]
    preds = coder.code_fixed(lv, ext, values, Q, own, stats)      # carriers = all points: values indexed by point id
    return idx, preds


def errors(pred, true, mask):
    out = {}
    for nm, m in (("all", np.ones(len(true), bool)), ("two_sided", mask)):
        if not m.any():
            continue
        e = pred[m] - true[m]
        out[nm] = dict(relL1=float(100 * np.abs(e).sum() / np.abs(true[m]).sum()),
                       relL2=float(100 * np.sqrt((e ** 2).sum() / (true[m] ** 2).sum())), n=int(m.sum()))
    return out


def run(a):
    import torch
    from ariadne.joint.format import JointDataset
    from ariadne.joint.patch_cache import build_patch_cache
    from ariadne.joint.registry import load_registry
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = a.device if torch.cuda.is_available() else "cpu"
    coder = FixedCoder(a.ckpt, dev)
    log(f"Ariadne: {a.ckpt} (step {coder.step})")
    reg = load_registry()
    for spec in a.items.split(","):
        name, i = spec.split(":")
        i = int(i)
        f = out / f"{name}_{i}.json"
        if f.exists():
            continue
        t0 = time.time()
        ds = JointDataset(name)
        e = reg[name]
        fields = list(e.get("fields") or [])
        patch = e.get("patch") or {}
        bd, md, kn = patch.get("base_div", 8), patch.get("max_depth", 12), patch.get("knn", 12)
        it = LC.Item(ds, "test", i, bd, nearest_side=True, field_k=2)
        P, N, ext = it.P, it.N, it.ext
        vals = np.asarray(ds.item("test", i)["values"], np.float64)
        values = [vals[:, k] for k in range(vals.shape[1])]
        stats = [(float(v.mean()), float(v.std() + 1e-30)) for v in values]
        rows = []
        for nm in [int(x) for x in a.nmax.split(",")]:
            lc0 = ds.cache("test", i, nm, 0)
            _, _, own0, two0 = LS.leaf_info(lc0, N, len(P), 70.0)
            ts_mask = two0[own0]
            # plain cubes
            c0, h0 = np.asarray(lc0.center, np.float64), np.asarray(lc0.half, np.float64)
            members = [np.flatnonzero(own0 == l) for l in range(len(c0))]
            idx, preds = code_layer(coder, P, ext, c0, h0, np.asarray(lc0.depth), members, values, kn, nm, stats)
            row = dict(method="plain", n_max=nm, tokens=int(len(c0)), fields={})
            for k, fn in enumerate(fields):
                pr = np.empty(len(P))
                pr[idx] = preds[k]
                row["fields"][fn] = errors(pr, values[k], ts_mask)
            rows.append(row)
            log(f"{name} {i} n{nm} plain: {len(c0)} tokens/field, " + ", ".join(
                f"{fn} {row['fields'][fn]['all']['relL1']:.2f}% (two-sided {row['fields'][fn].get('two_sided', {}).get('relL1', float('nan')):.2f}%)"
                for fn in fields))
            target = len(c0)
            best = None
            for nb_ in list(range(nm, 2 * nm)) + list(range(2 * nm, 4 * nm + 1, 2)):
                lc = build_patch_cache(P, (nb_,), bd, md, kn, key=f"side_{name}_{i}")[(nb_, 0)]
                two, axis, groups = SP.side_split(lc, N)
                tot = len(lc.count) + int(two.sum())
                if best is None or abs(tot - target) < abs(best[0] - target):
                    best = (tot, nb_, lc)
                if tot <= target:
                    break
            cands = [("sidepatch", best[1], best[2])]
            if a.same:
                cands.append(("sidepatch_same", nm, build_patch_cache(P, (nm,), bd, md, kn,
                                                                      key=f"side_{name}_{i}")[(nm, 0)]))
            for meth, nb_, lc in cands:
                two, axis, groups = SP.side_split(lc, N)
                c, h, d = np.asarray(lc.center, np.float64), np.asarray(lc.half, np.float64), np.asarray(lc.depth)
                tw = np.flatnonzero(two)
                passes, _ = SP.assign_layers(lc, N, two, axis, groups)
                pr_all = [np.empty(len(P)) for _ in fields]
                for ps in passes:                            # the two sides of the surface, coded separately
                    cb = ps["cube"]
                    if not len(cb):
                        continue
                    ip, pp = code_layer(coder, P, ext, c[cb], h[cb], d[cb], ps["members"], values, kn, nb_, stats)
                    for k in range(len(fields)):
                        pr_all[k][ip] = pp[k]
                r2 = dict(method=meth, n_max=nm, n_max_build=int(nb_), tokens=int(len(c) + len(tw)), cubes=int(len(c)),
                          split=int(len(tw)), fields={fn: errors(pr_all[k], values[k], ts_mask)
                                                      for k, fn in enumerate(fields)})
                rows.append(r2)
                log(f"{name} {i} n{nm} {meth} (built at n{nb_}): {len(c)} cubes + {len(tw)} B = {r2['tokens']} "
                    f"tokens/field (plain {target}), " + ", ".join(
                        f"{fn} {r2['fields'][fn]['all']['relL1']:.2f}% (two-sided "
                        f"{r2['fields'][fn].get('two_sided', {}).get('relL1', float('nan')):.2f}%)" for fn in fields))
        f.write_text(json.dumps(dict(dataset=name, item=i, ckpt=a.ckpt, n_points=int(len(P)), fields=fields,
                                     rows=rows, seconds=time.time() - t0), indent=1))
    log("done")


def report(a):
    rs = [json.loads(f.read_text()) for f in sorted(Path(a.out).glob("*.json"))]
    md = ["| item | field | plain: tokens / relL1 all / two-sided | side-aware equal tokens: tokens / all / two-sided | "
          "side-aware at plain n_max: tokens / all / two-sided |", "|---|---|---|---|---|"]
    agg = {}
    for js in rs:
        for fn in js["fields"]:
            byk = {r["method"]: r for r in js["rows"]}
            cells = []
            for mth in ("plain", "sidepatch", "sidepatch_same"):
                r = byk.get(mth)
                if r is None:
                    cells.append("-")
                    continue
                ff = r["fields"][fn]
                cells.append(f"{r['tokens']} / {ff['all']['relL1']:.2f}% / "
                             f"{ff.get('two_sided', {}).get('relL1', float('nan')):.2f}%")
                agg.setdefault((js["dataset"], fn, mth), []).append(
                    (ff["all"]["relL1"], ff.get("two_sided", {}).get("relL1", np.nan)))
            md.append(f"| {js['dataset']} {js['item']} | {fn} | " + " | ".join(cells) + " |")
    md += ["", "| dataset | field | plain all / two-sided | side-aware equal tokens | side-aware at plain n_max |",
           "|---|---|---|---|---|"]
    for ds in sorted({k[0] for k in agg}):
        for fn in sorted({k[1] for k in agg if k[0] == ds}):
            cells = []
            for mth in ("plain", "sidepatch", "sidepatch_same"):
                v = np.array(agg.get((ds, fn, mth), []), float)
                cells.append("-" if not len(v) else f"{np.mean(v[:, 0]):.2f}% / {np.nanmean(v[:, 1]):.2f}%")
            md.append(f"| {ds} ({len(agg.get((ds, fn, 'plain'), []))} items) | {fn} | " + " | ".join(cells) + " |")
    txt = "\n".join(md) + "\n"
    print(txt)
    (Path(a.out) / "summary_table.md").write_text(txt)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["run", "report"])
    ap.add_argument("--items", default="superwing:507")
    ap.add_argument("--ckpt", default="/path/to/work/ariadne/AE/Ariadne_v2q_F_vq8192/ckpt_final.pt")
    ap.add_argument("--nmax", default="32")
    ap.add_argument("--same", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run(a) if a.mode == "run" else report(a)


if __name__ == "__main__":
    main()
