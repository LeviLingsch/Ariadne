#!/usr/bin/env python
"""Side-aware patches for the signed level set at an equal token budget (20 Oct 2026): a zero-shot test with an
unchanged checkpoint.

Today a token is an octree cube with at most n_max points, whatever side of the surface they lie on; at a trailing edge
or a thin wall one cube (and one token) holds both skins. Here:
  1. the octree is built with a larger n_max' (chosen so that the TOTAL token count below matches the plain n_max
     leaves, i.e. the same bits);
  2. every two-sided cube (some normal more than 70 deg from the cube's mean normal: the eval's two-sided leaves) is
     split by the principal axis e of its normals into an A patch (points with n . e >= 0, the cube's original token)
     and a B patch (n . e < 0, one extra token with the same cube box);
  3. each patch's token codes the ONE-SIDED field of its own points (levelset_geometry.Field side = +e / -e; plain
     cubes keep the trained nearest-side field), so every token holds a single smooth sheet;
  4. decoding: the partition of unity only blends patches of the same layer (A layer = every cube, B layer = the B
     patches), f_A and f_B are decoded separately, and in a split cube f = max(f_A, f_B) when the material lies between
     the two skins (thin plate: A's normal points away from B) or min(f_A, f_B) when air lies between them (slot):
     1 extra bit per split cube.
Bits = octree bits of the cubes + 23 per token + 1 per split cube; compared with the plain n_max leaves of the same
checkpoint, decoded and scored exactly like the eval (levelset_codec.decode_signed, levelset_geometry.thin / score;
"thin" = accuracy in the plain leaves' two-sided leaves, the same points for both).

  JOINT_REGISTRY=ariadne/joint/registry_new_shapes.yaml python scripts/joint/levelset_sidepatch.py run \
      --items superwing:507 --model mix=$AE/Ariadne_lsft_shapes_mix/ckpt_final.pt --out $SCRATCH/.../sidepatch
  python scripts/joint/levelset_sidepatch.py report --out $SCRATCH/.../sidepatch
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
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

TOKEN_BITS = 23.0


def load_module(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


LC = load_module("levelset_codec", HERE / "levelset_codec.py")
LS, GC, HF = LC.LS, LC.GC, LC.LS.HF


def side_split(lc, N, max_angle=70.0):
    """-> two (L,) bool, axis (L, 3) (principal normal axis of the two-sided cubes, signs made consistent between
    neighbouring split cubes), groups: {cube: (ids_A, ids_B)} for the two-sided cubes."""
    perm, count = np.asarray(lc.perm, np.int64), np.asarray(lc.count, np.int64)
    start = np.concatenate([[0], np.cumsum(count)[:-1]])
    max_cos = np.cos(np.radians(max_angle))
    L = len(count)
    two = np.zeros(L, bool)
    axis = np.zeros((L, 3))
    groups = {}
    for l in range(L):
        ids = perm[start[l]:start[l] + count[l]]
        if len(ids) < 2:
            continue
        nl = N[ids]
        m = nl.mean(0)
        if np.linalg.norm(m) > 1e-6 and (nl @ (m / np.linalg.norm(m))).min() >= max_cos:
            continue
        _, V = np.linalg.eigh(nl.T @ nl)
        e = None
        for cand in (V[:, -1], V[:, -2]):
            if (nl @ cand >= 0).any() and (nl @ cand < 0).any():
                e = cand
                break
        if e is None:
            continue
        two[l], axis[l] = True, e
    # one consistent side per sheet: neighbouring split cubes must put the SAME skin in layer A, or each layer blends
    # the upper and the lower skin across cube boundaries. Seed: largest axis component positive; then propagate over a
    # kNN graph of the split cubes (breadth first), flipping a cube's axis when it disagrees with its parent's.
    tw = np.flatnonzero(two)
    if len(tw):
        center, half = np.asarray(lc.center, np.float64), np.asarray(lc.half, np.float64)
        k = min(7, len(tw))
        dd, nb = cKDTree(center[tw]).query(center[tw], k)
        nb, dd = np.atleast_2d(nb), np.atleast_2d(dd)
        seen = np.zeros(len(tw), bool)
        for root in np.argsort(-half[tw]):
            if seen[root]:
                continue
            a0 = axis[tw[root]]
            if a0[np.argmax(np.abs(a0))] < 0:
                axis[tw[root]] = -a0
            seen[root] = True
            queue = [root]
            while queue:
                u = queue.pop(0)
                for j, d in zip(nb[u], dd[u]):
                    if seen[j] or d > 3.0 * (half[tw[u]] + half[tw[j]]):
                        continue
                    if axis[tw[j]] @ axis[tw[u]] < 0:
                        axis[tw[j]] = -axis[tw[j]]
                    seen[j] = True
                    queue.append(j)
        for l in tw:
            ids = perm[start[l]:start[l] + count[l]]
            nl = N[ids]
            groups[l] = (ids[nl @ axis[l] >= 0], ids[nl @ axis[l] < 0])
    return two, axis, groups


def assign_layers(lc, N, two, axis, groups):
    """Two coding passes = the two sides of the surface. Split cubes: the A patch in pass 0, the B patch in pass 1.
    One-sided cubes: pass 1 when their mean normal opposes the axis of the nearest split cube within 2.5 x the summed
    half-sizes (they continue the B skin), else pass 0. -> per pass: dict(cube (T,), part (T,) 'A'/'B'/'all',
    side (T, 3) one-sided-field direction (0 = the trained field), members [point ids per token])."""
    perm, count = np.asarray(lc.perm, np.int64), np.asarray(lc.count, np.int64)
    start = np.concatenate([[0], np.cumsum(count)[:-1]])
    center, half = np.asarray(lc.center, np.float64), np.asarray(lc.half, np.float64)
    L = len(count)
    tw = np.flatnonzero(two)
    lay = np.zeros(L, np.int64)
    if len(tw):
        tr = cKDTree(center[tw])
        for l in np.flatnonzero(~two):
            ids = perm[start[l]:start[l] + count[l]]
            if not len(ids):
                continue
            m = N[ids].mean(0)
            d, j = tr.query(center[l])
            j = tw[j]
            if d <= 2.5 * (half[l] + half[j]) and m @ axis[j] < 0:
                lay[l] = 1
    passes = []
    for p_ in (0, 1):
        cube, part, side, mem = [], [], [], []
        for l in range(L):
            ids = perm[start[l]:start[l] + count[l]]
            if two[l]:
                cube.append(l)
                part.append("A" if p_ == 0 else "B")
                side.append(axis[l] if p_ == 0 else -axis[l])
                mem.append(groups[l][0] if p_ == 0 else groups[l][1])
            elif lay[l] == p_:
                cube.append(l)
                part.append("all")
                side.append(np.zeros(3))
                mem.append(ids)
        passes.append(dict(cube=np.asarray(cube, np.int64), part=np.asarray(part), side=np.asarray(side).reshape(-1, 3),
                           members=mem))
    return passes, lay


def knn_graph(center, half, knn=12):
    """kNN leaf graph in LeafCache's layout (edge_ptr, edge_src) over the given leaves."""
    L = len(center)
    k = min(knn + 1, L)
    _, nb = cKDTree(center).query(center, k)
    nb = np.atleast_2d(nb)
    src = []
    ptr = [0]
    for i in range(L):
        s = [int(j) for j in nb[i] if j != i][:knn]
        src += s
        ptr.append(len(src))
    return np.asarray(ptr, np.int64), np.asarray(src, np.int64)


class SideCoder(GC.Coder):
    """Coder.code with the partition of unity restricted to leaves of the query's layer."""

    def code_layer(self, lv, extent, fields, queries, q_own, layer, q_layer):
        OVERLAP, finish, pou_pairs = GC.OVERLAP, GC.finish, GC.pou_pairs
        out = [np.empty(len(queries)) for _ in fields]
        for i in range(0, len(queries), self.chunk_q):
            Y, own = queries[i:i + self.chunk_q], np.asarray(q_own[i:i + self.chunk_q], np.int64)
            ql = np.asarray(q_layer[i:i + self.chunk_q])
            p_pt, p_leaf, p_u, p_own = pou_pairs(Y, lv["center"], lv["half"], lv["depth"], OVERLAP, own=own,
                                                 workers=16)
            keep = (layer[p_leaf] == ql[p_pt]) | p_own
            p_pt, p_leaf, p_u, p_own = p_pt[keep], p_leaf[keep], p_u[keep], p_own[keep]
            geo = dict(lv["geo"], p_pt=p_pt, p_leaf=p_leaf, p_u=p_u, p_own=p_own, q_leaf=own,
                       q_slot=np.zeros(len(Y), np.int64), q_gidx=np.zeros(len(Y), np.int64), n_q=len(Y))
            ws = []
            for f in fields:
                mu, sd = float(f.mean()), float(f.std() + 1e-30)
                ws.append(finish(geo, lv["idx"], ((f - mu) / sd).astype(np.float32), 1.0, dict(geometry_codec=True),
                                 extent=extent))
            preds, _ = self.ev.run(ws, collect_tokens=False)
            for k, f in enumerate(fields):
                mu, sd = float(f.mean()), float(f.std() + 1e-30)
                out[k][i:i + len(Y)] = mu + sd * preds[k]
        return out


def side_field(it, Y, side):
    """the trained field where side == 0 (nearest-side), the one-sided field of side `side` elsewhere."""
    f = np.empty(len(Y))
    z = ~np.abs(side).sum(1).astype(bool)
    if z.any():
        f[z] = it.field(Y[z])[0]
    if (~z).any():
        f[~z] = it.field(Y[~z], side=side[~z])[0]
    return f


class SidePatchField:
    """Two coding passes = the two sides of the surface (assign_layers): every token of pass 0 / 1 is coded and blended
    only with tokens of its own pass. __call__(Y, own) with own = cube index -> in split cubes op(f_0, f_1) (max when
    the material lies between the skins, min when air does; 1 bit per split cube), elsewhere the field of the cube's
    own pass."""

    def __init__(self, it, lc, coder, two, axis, groups, k=3, knn=12):
        self.it, self.coder = it, coder
        cA, hA, dA = np.asarray(lc.center, np.float64), np.asarray(lc.half, np.float64), np.asarray(lc.depth)
        L = len(cA)
        self.two = two
        self.op_max = np.zeros(L, bool)
        for l in np.flatnonzero(two):
            a, b = groups[l]
            self.op_max[l] = float(axis[l] @ (it.P[b].mean(0) - it.P[a].mean(0))) < 0
        passes, self.lay = assign_layers(lc, it.N, two, axis, groups)
        self.tok = np.full((2, L), -1, np.int64)                 # cube -> token index in each pass
        self.P_ = []
        for p_, ps in enumerate(passes):
            self.tok[p_, ps["cube"]] = np.arange(len(ps["cube"]))
            self.P_.append(self._layer(cA[ps["cube"]], hA[ps["cube"]], dA[ps["cube"]], ps["side"], k, knn)
                           if len(ps["cube"]) else None)

    def _layer(self, center, half, depth, side, k, knn):
        U = GC.lattice_offsets(k)
        K, T = len(U), len(center)
        car = (center[:, None, :] + half[:, None, None] * U[None]).reshape(-1, 3)
        own_c = np.repeat(np.arange(T), K)
        f = side_field(self.it, car, np.repeat(side, K, 0))
        sig = f / GC.length_scale(car, own_c, center, half, depth)
        ptr, src = knn_graph(center, half, knn)
        dst = np.repeat(np.arange(T, dtype=np.int64), np.diff(ptr))
        cells = SimpleNamespace(idx=np.arange(T * K), start=np.arange(T) * K, count=np.full(T, K, np.int64),
                                center=center, half=half)
        return dict(center=center, half=half, depth=depth, sig=sig,
                    lv=self.coder.leaves(car, cells, depth, src, dst, K))

    def _eval(self, p_, Y, own_tok):
        lay = self.P_[p_]
        sig = self.coder.code(lay["lv"], self.it.ext, [lay["sig"]], Y, own_tok)[0]
        return sig * GC.length_scale(Y, own_tok, lay["center"], lay["half"], lay["depth"])

    def __call__(self, Y, own):
        own = np.asarray(own, np.int64)
        f = np.empty(len(Y))
        sp = self.two[own]
        for p_ in (0, 1):                                     # unsplit cubes: their own pass
            m = (~sp) & (self.lay[own] == p_)
            if m.any():
                f[m] = self._eval(p_, Y[m], self.tok[p_, own[m]])
        if sp.any():
            f0 = self._eval(0, Y[sp], self.tok[0, own[sp]])
            f1 = self._eval(1, Y[sp], self.tok[1, own[sp]])
            f[sp] = np.where(self.op_max[own[sp]], np.maximum(f0, f1), np.minimum(f0, f1))
        return f


def score(it, X, lc_two_pt):
    Xt = LS.thin(X, it.lo, it.sbar)
    return LS.score(Xt, it.P, it.N, it.tree, it.sbar, lc_two_pt)


def run(a):
    import torch
    from ariadne.joint.format import JointDataset
    from ariadne.joint.patch_cache import build_patch_cache
    from ariadne.joint.registry import load_registry
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = a.device if torch.cuda.is_available() else "cpu"
    lab, ck = a.model.split("=", 1)
    coder = GC.Coder(ck, dev)
    log(f"model {lab}: {ck} (step {coder.step})")
    reg = load_registry()
    for spec in a.items.split(","):
        name, i = spec.split(":")
        i = int(i)
        f = out / f"{name}_{i}.json"
        if f.exists():
            continue
        t0 = time.time()
        ds = JointDataset(name)
        patch = reg[name].get("patch") or {}
        bd, md, kn = patch.get("base_div", 8), patch.get("max_depth", 12), patch.get("knn", 12)
        it = LC.Item(ds, "test", i, bd, nearest_side=True, field_k=a.field_k)
        shape = bool((reg[name].get("special") or {}).get("geometry_only"))
        rotated = a.rotate == "yes" or (a.rotate == "auto" and shape)
        if rotated:                                  # levelset_shapes_eval.py's seeded rotation of shape-corpus items
            import zlib
            from scipy.spatial.transform import Rotation
            EV = load_module("levelset_shapes_eval", HERE / "levelset_shapes_eval.py")
            R = Rotation.random(random_state=zlib.crc32(f"{name}_{i}_0".encode())).as_matrix()
            EV.rotate_item(it, R, True, a.field_k)
        P, N, s = it.P, it.N, it.sbar
        rows = []
        for nm in [int(x) for x in a.nmax.split(",")]:
            lc0 = (build_patch_cache(P, (nm,), bd, md, kn, key=f"eval_{name}_{i}")[(nm, 0)] if rotated
                   else ds.cache("test", i, nm, 0))
            _, _, own0, two0 = LS.leaf_info(lc0, N, len(P), 70.0)
            two_pt = two0[own0]
            # plain cubes (the eval's decode)
            row, X = LC.evaluate_item(it, lc0, "signed", 3, coder, two_pt)
            row.update(method="plain", n_max=nm, n_max_build=nm, tokens=int(len(lc0.count)), split=0)
            rows.append(row)
            log(f"{name} {i} n{nm} plain: {row['leaves']} tokens, {row['bits_per_point']:.3f} b/pt, acc "
                f"{row['accuracy']['mean']:.4f}, thin {(row.get('two_sided') or {}).get('accuracy')}, missed "
                f"{row.get('missed_frac')}")
            # side-aware patches at the same token count: search n_max'
            target = len(lc0.count)
            best = None
            for nb_ in list(range(nm, 2 * nm)) + list(range(2 * nm, 4 * nm + 1, 2)):
                lc = build_patch_cache(P, (nb_,), bd, md, kn, key=f"side_{name}_{i}")[(nb_, 0)]
                two, axis, groups = side_split(lc, N)
                tot = len(lc.count) + int(two.sum())
                if best is None or abs(tot - target) < abs(best[0] - target):
                    best = (tot, nb_, lc, two, axis, groups)
                if tot <= target:
                    break
            lc_same = build_patch_cache(P, (nm,), bd, md, kn, key=f"side_{name}_{i}")[(nm, 0)]
            cands = [("sidepatch", best[1:])]
            if a.same:                                       # also at the plain n_max (more tokens): the split alone
                cands.append(("sidepatch_same", (nm, lc_same) + side_split(lc_same, N)))
            for meth, (nb_, lc, two, axis, groups) in cands:
                self_row = side_row(meth, name, i, nm, nb_, lc, two, axis, groups, it, coder, two_pt, bd, kn, target)
                rows.append(self_row)
        f.write_text(json.dumps(dict(dataset=name, item=i, model=ck, label=lab, n_points=int(len(P)), sbar=s,
                                     rotated=rotated, rows=rows, seconds=time.time() - t0), indent=1, default=float))
    log("done")


def side_row(meth, name, i, nm, nb_, lc, two, axis, groups, it, coder, two_pt, bd, kn, target):
    P, s = it.P, it.sbar
    fld = SidePatchField(it, lc, coder, two, axis, groups, knn=kn)
    X, info = LC.decode_signed(fld, np.asarray(lc.center, np.float64), np.asarray(lc.half, np.float64), s)
    sc = score(it, X, two_pt)
    tree_bits, _, _ = GC.octree_bits_leaves(np.asarray(lc.center, np.float64), np.asarray(lc.half, np.float64),
                                            it.lo, it.ext, bd)
    nsplit = int(two.sum())
    bits = tree_bits + TOKEN_BITS * (len(lc.count) + nsplit) + nsplit
    r2 = dict(method=meth, n_max=nm, n_max_build=int(nb_), tokens=int(len(lc.count) + nsplit),
              split=nsplit, cubes=int(len(lc.count)), op_max=float(fld.op_max[two].mean()) if nsplit else None,
              bits_per_point=float(bits / len(P)), field="signed", k=3, decoded_raw=int(len(X)), **info, **sc)
    log(f"{name} {i} n{nm} {meth} (built at n{nb_}): {len(lc.count)} cubes + {nsplit} B patches = "
        f"{r2['tokens']} tokens (plain {target}), {r2['bits_per_point']:.3f} b/pt, acc "
        f"{r2['accuracy']['mean']:.4f}, thin {(r2.get('two_sided') or {}).get('accuracy')}, missed "
        f"{r2.get('missed_frac')}")
    return r2


def report(a):
    md = ["| item | leaves | plain: tokens / b/pt / acc / thin / missed | side-aware: tokens (cubes + B) / b/pt / acc / "
          "thin / missed | built at n_max | side-aware at the plain n_max (more tokens) |", "|---|---|---|---|---|---|"]
    for f in sorted(Path(a.out).glob("*.json")):
        js = json.loads(f.read_text())
        rows = js["rows"]
        for nm in sorted({r["n_max"] for r in rows}):
            p = next(r for r in rows if r["n_max"] == nm and r["method"] == "plain")
            q = next(r for r in rows if r["n_max"] == nm and r["method"] == "sidepatch")
            q2 = next((r for r in rows if r["n_max"] == nm and r["method"] == "sidepatch_same"), None)
            t = lambda r: (r.get("two_sided") or {}).get("accuracy")                   # noqa: E731
            fm = lambda x: "-" if x is None else f"{x:.3f}"                             # noqa: E731
            md.append(f"| {js['dataset']} {js['item']} | {nm} | {p['tokens']} / {p['bits_per_point']:.2f} / "
                      f"{p['accuracy']['mean']:.3f} / {fm(t(p))} / {100 * p.get('missed_frac', 0):.1f}% | "
                      f"{q['tokens']} ({q['cubes']} + {q['split']}) / {q['bits_per_point']:.2f} / "
                      f"{q['accuracy']['mean']:.3f} / {fm(t(q))} / {100 * q.get('missed_frac', 0):.1f}% | "
                      f"{q['n_max_build']} | " + ("-" if q2 is None else
                      f"{q2['tokens']} ({q2['cubes']} + {q2['split']}) / {q2['bits_per_point']:.2f} / "
                      f"{q2['accuracy']['mean']:.3f} / {fm(t(q2))} / {100 * q2.get('missed_frac', 0):.1f}%") + " |")
    txt = "\n".join(md) + "\n"
    print(txt)
    (Path(a.out) / "summary_table.md").write_text(txt)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["run", "report"])
    ap.add_argument("--items", default="superwing:507")
    ap.add_argument("--model", default="")
    ap.add_argument("--nmax", default="32")
    ap.add_argument("--field-k", type=int, default=2)
    ap.add_argument("--same", action="store_true", help="also split the plain n_max cubes (more tokens)")
    ap.add_argument("--rotate", choices=["auto", "yes", "no"], default="auto",
                    help="auto = the eval's seeded rotation of the shape corpus (geometry_only), not the CFD items")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run(a) if a.mode == "run" else report(a)


if __name__ == "__main__":
    main()
