#!/usr/bin/env python
"""Close-ups of the leaves (patches) where a level-set model does worst on real test items, with what the model is
asked to fit there (20 Oct 2026).

decode (GPU): per item, the model decodes a candidate set of its n_max leaves (every two-sided leaf + a random sample
of the others; levelset_codec.decode_signed on the subset, i.e. exactly the eval's per-leaf decode), each candidate leaf
is scored by its decoded samples (mean point-to-plane error to the nearest true point, + the share of the leaf's true
points with no decoded sample within 1 s, + half the share of samples more than 3 s from every true point) and the K
worst leaves (at least 3 leaf sizes apart) are kept. For each, on a plane through the leaf's points spanned by the two
main directions of their normals (so a thin part or crease is seen in cross-section):
  exact    the training target (levelset_geometry.Field, the item's normals) on a grid, in spacings;
  decoded  the model's decoded field on the same grid (each grid point decoded in the leaf whose box holds it);
  gwn      the generalised winding number of the oriented points (true inside / outside; its 0.5 level);
  carriers the 3 x 3 x 3 carriers of the leaves near the plane with their target values (what each token must hold);
  points   true points and decoded samples within 0.5 s of the plane.
render: one row per patch: 3-D view of the true points around the leaf (coloured by which way their normal faces) with
the leaf box and the plane; the target with carriers, its zero level (black) and the winding-number surface (dashed);
the decoded field with its zero level and the decoded samples; decoded - target.

  JOINT_REGISTRY=ariadne/joint/registry_new_shapes.yaml python scripts/joint/levelset_patch_examples.py decode \
      --items superwing:507 --model mix=$AE/Ariadne_lsft_shapes_mix/ckpt_final.pt --out $SCRATCH/.../patches
  python scripts/joint/levelset_patch_examples.py render --out $SCRATCH/.../patches --fig renders/levelset_patches
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

NAME = {"superwing": "SuperWing", "drivaernet": "DrivAerNet++", "nasa_crm": "NASA CRM", "abc": "ABC",
        "thingi10k": "Thingi10K", "gso": "GSO", "drivaerml_surf": "DrivAerML"}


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


def own_leaves(Y, center, half, k=16):
    """leaf whose box contains each point (-1 where none) (levelset_field_render.own_leaves)."""
    _, nb = cKDTree(center).query(Y, min(k, len(center)), workers=-1)
    own = np.full(len(Y), -1, np.int64)
    for j in range(nb.shape[1]):
        c = nb[:, j]
        inside = (own < 0) & (np.abs(Y - center[c]) <= half[c, None] * (1 + 1e-9)).all(1)
        own[inside] = c[inside]
    return own


def decode(a):
    import torch
    from ariadne.joint.format import JointDataset
    from ariadne.joint.registry import load_registry
    LC = load_module("levelset_codec", HERE / "levelset_codec.py")
    AU = load_module("levelset_field_audit", HERE / "levelset_field_audit.py")
    LS, GC = LC.LS, LC.GC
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
        if (out / f"{name}_{i}.json").exists():
            continue
        t0 = time.time()
        rng = np.random.default_rng([a.seed, i])
        ds = JointDataset(name)
        patch = reg[name].get("patch") or {}
        it = LC.Item(ds, "test", i, patch.get("base_div", 8), nearest_side=True, field_k=a.field_k)
        P, N, s = it.P, it.N, it.sbar
        lc = ds.cache("test", i, a.nmax, 0)
        fld = LC.AsField(it, lc, "signed", 3, coder)
        center, half = fld.center, fld.half
        _, _, own_pt, two = LS.leaf_info(lc, N, len(P), 70.0)
        cnt = np.bincount(own_pt, minlength=len(center))
        pool = np.flatnonzero(~two & (cnt >= 8))
        sel = np.union1d(np.flatnonzero(two & (cnt >= 8)), rng.choice(pool, min(a.n_cand, len(pool)), replace=False))
        log(f"{name} {i}: {len(P):,} pts, {len(center):,} leaves ({int(two.sum()):,} two-sided); decoding {len(sel):,}")
        X, _ = LC.decode_signed(lambda Y, o: fld(Y, sel[o]), center[sel], half[sel], s)
        Xo = own_leaves(X, center, half)
        dX, jX = it.tree.query(X, workers=-1)
        e = np.abs(((X - P[jX]) * N[jX]).sum(1)) / s
        near = dX < 3 * s
        tX = cKDTree(X)
        miss_pt = tX.query(P, workers=-1)[0] > s
        score = np.full(len(center), -np.inf)
        stats = {}
        for l in sel:
            m = Xo == l
            pts = own_pt == l
            if m.sum() == 0:
                me, sp = 0.0, 0.0
            else:
                me = float(e[m & near].mean()) if (m & near).any() else 3.0
                sp = float((~near[m]).mean())
            mi = float(miss_pt[pts].mean()) if pts.any() else 0.0
            score[l] = me + mi + 0.5 * sp
            stats[int(l)] = dict(mean_err=me, missed=mi, spurious=sp, n_samples=int(m.sum()), n_points=int(pts.sum()),
                                 two_sided=bool(two[l]))
        order = np.argsort(-score)
        chosen = []
        for l in order:
            if not np.isfinite(score[l]) or len(chosen) == a.k:
                break
            if all(np.linalg.norm(center[l] - center[c]) > 3 * 2 * half[l] for c in chosen):
                chosen.append(int(l))
        A = np.pi * it.tree.query(P, 9, workers=-1)[0][:, -1] ** 2 / 8.0
        res = dict(dataset=name, item=i, tag=ds.item("test", i)["tag"], sbar=s, model=ck, label=lab, nmax=a.nmax,
                   leaves=int(len(center)), two_sided=float(two.mean()), decoded_leaves=int(len(sel)), patches=[])
        for r, l in enumerate(chosen):
            h = float(half[l])
            ids = np.flatnonzero(own_pt == l)
            Nl = N[ids]
            _, V = np.linalg.eigh(Nl.T @ Nl)
            e1, e2 = V[:, -1], V[:, -2]
            e3 = np.cross(e1, e2)
            o = P[ids].mean(0)
            R = a.window * h
            g = np.linspace(-R, R, a.grid)
            U, W = np.meshgrid(g, g, indexing="ij")
            Y = o + U.ravel()[:, None] * e1 + W.ravel()[:, None] * e2
            own = own_leaves(Y, center, half)
            ok = own >= 0
            ex, dc = np.full(len(Y), np.nan), np.full(len(Y), np.nan)
            ex[ok] = it.field(Y[ok])[0] / s
            dc[ok] = fld(Y[ok], own[ok]) / s
            w = AU.gwn(Y, P, N, A, dev)
            box = (np.abs(P - center[l]) <= a.box3d * h).all(1)            # 3-D view: points around the leaf
            slab_p = (np.abs((P - o) @ e3) < 0.5 * s) & (np.abs((P - o) @ e1) < R) & (np.abs((P - o) @ e2) < R)
            slab_x = (np.abs((X - o) @ e3) < 0.5 * s) & (np.abs((X - o) @ e1) < R) & (np.abs((X - o) @ e2) < R)
            U3 = GC.lattice_offsets(3)
            near_leaves = np.flatnonzero((np.abs(center - o) <= half[:, None] + R).all(1))
            car = (center[near_leaves, None, :] + half[near_leaves, None, None] * U3[None]).reshape(-1, 3)
            dcar = (car - o) @ e3
            cs = (np.abs(dcar) < 0.35 * h) & (np.abs((car - o) @ e1) < R) & (np.abs((car - o) @ e2) < R)
            car = car[cs]
            np.savez(out / f"{name}_{i}_p{r}.npz", U=U / s, W=W / s, exact=ex.reshape(U.shape), dec=dc.reshape(U.shape),
                     gwn=w.reshape(U.shape), own=own.reshape(U.shape),
                     pts_uv=np.stack([(P[slab_p] - o) @ e1, (P[slab_p] - o) @ e2], 1) / s,
                     pts_side=np.sign(N[slab_p] @ e1), pts_n=np.stack([N[slab_p] @ e1, N[slab_p] @ e2], 1),
                     dec_uv=np.stack([(X[slab_x] - o) @ e1, (X[slab_x] - o) @ e2], 1) / s, dec_err=e[slab_x],
                     dec_far=~near[slab_x],
                     car_uv=np.stack([(car - o) @ e1, (car - o) @ e2], 1) / s, car_val=it.field(car)[0] / s,
                     P3=(P[box] - center[l]) / s, N3=N[box], side3=np.sign(N[box] @ e1),
                     X3=(X[(np.abs(X - center[l]) <= a.box3d * h).all(1)] - center[l]) / s,
                     e1=e1, e2=e2, e3=e3, o=(o - center[l]) / s, h=h / s, R=R / s)
            res["patches"].append(dict(leaf=l, rank=r, score=float(score[l]), center=center[l].tolist(), half_s=h / s,
                                       **stats[l]))
            log(f"  patch {r}: leaf {l} score {score[l]:.3f} {stats[l]}")
        (out / f"{name}_{i}.json").write_text(json.dumps(res, indent=1))
        log(f"  {time.time() - t0:.0f} s")
    log("done")


def render(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    out, fig_dir = Path(a.out), Path(a.fig)
    fig_dir.mkdir(parents=True, exist_ok=True)
    metas = [json.loads(f.read_text()) for f in sorted(out.glob("*.json"))]
    order = {d: n for n, d in enumerate(["superwing", "drivaernet", "nasa_crm", "drivaerml_surf", "abc", "thingi10k",
                                          "gso"])}
    metas.sort(key=lambda m: (order.get(m["dataset"], 99), m["item"]))
    sets = [("worst", [(m, m["patches"][0]) for m in metas if m["patches"]])]
    sets += [(f"{m['dataset']}_{m['item']}", [(m, p) for p in m["patches"]]) for m in metas]
    clim = a.clim
    for tag, rows in sets:
        if not rows:
            continue
        fig = plt.figure(figsize=(17.5, 3.7 * len(rows)), dpi=110)
        for r, (m, p) in enumerate(rows):
            z = np.load(out / f"{m['dataset']}_{m['item']}_p{p['rank']}.npz")
            U, W, R = z["U"], z["W"], float(z["R"])
            ext = (-R, R, -R, R)
            # 3-D view
            ax = fig.add_subplot(len(rows), 4, 4 * r + 1, projection="3d")
            P3, s3 = z["P3"], z["side3"]
            ax.scatter(*P3.T, s=2, c=np.where(s3 > 0, "#ff7f0e", "#1f77b4"), depthshade=False)
            h = float(z["h"])
            cube = np.array([[x, y, w] for x in (-h, h) for y in (-h, h) for w in (-h, h)])
            for c0 in range(8):                                  # the 12 edges of the leaf box
                for c1 in range(c0 + 1, 8):
                    if np.isclose(np.abs(cube[c0] - cube[c1]).sum(), 2 * h):
                        ax.plot(*cube[[c0, c1]].T, color="k", lw=0.6)
            e1, e2, o = z["e1"], z["e2"], z["o"]
            corners = np.array([o + R * (sa * e1 + sb * e2) for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))])
            ax.plot(*corners.T, color="#2ca02c", lw=1.0)
            ax.set_box_aspect((1, 1, 1))
            ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
            ax.set_title(f"{NAME.get(m['dataset'], m['dataset'])} {m['item']}, leaf {p['leaf']}"
                         f"{' (two-sided)' if p['two_sided'] else ''}\n{p['n_points']} true points; orange / blue = "
                         f"normal faces +e1 / -e1;\nblack = leaf box, green = slice", fontsize=7.5)
            # target
            ax = fig.add_subplot(len(rows), 4, 4 * r + 2)
            ex = np.ma.masked_invalid(z["exact"])
            ax.imshow(np.clip(ex, -clim, clim).T, origin="lower", extent=ext, cmap="RdBu_r",
                      norm=TwoSlopeNorm(0, -clim, clim), interpolation="nearest")
            if np.isfinite(z["exact"]).any():
                ax.contour(U, W, np.nan_to_num(z["exact"], nan=99), levels=[0], colors="k", linewidths=1.0)
            ax.contour(U, W, z["gwn"], levels=[0.5], colors="#d62728", linewidths=1.0, linestyles="--")
            pu = z["pts_uv"]
            ax.scatter(*pu.T, s=5, c=np.where(z["pts_side"] > 0, "#ff7f0e", "#1f77b4"), edgecolors="none", zorder=3)
            cu, cv = z["car_uv"], z["car_val"]
            ax.scatter(*cu.T, s=26, c=np.clip(cv, -clim, clim), cmap="RdBu_r", norm=TwoSlopeNorm(0, -clim, clim),
                       marker="s", edgecolors="k", linewidths=0.5, zorder=4)
            own = z["own"]
            edge = np.zeros_like(own, bool)
            edge[1:, :] |= own[1:, :] != own[:-1, :]
            edge[:, 1:] |= own[:, 1:] != own[:, :-1]
            ax.contour(U, W, edge.astype(float), levels=[0.5], colors="#777777", linewidths=0.4)
            ax.set_xlim(-R, R); ax.set_ylim(-R, R); ax.set_aspect("equal")
            ax.set_title("training target (signed field, spacings)\nblack = its zero level, red dashed = true "
                         "inside/outside (winding no.),\nsquares = carriers (what the token must hold)", fontsize=7.5)
            # decoded
            ax = fig.add_subplot(len(rows), 4, 4 * r + 3)
            dc = np.ma.masked_invalid(z["dec"])
            ax.imshow(np.clip(dc, -clim, clim).T, origin="lower", extent=ext, cmap="RdBu_r",
                      norm=TwoSlopeNorm(0, -clim, clim), interpolation="nearest")
            if np.isfinite(z["dec"]).any():
                ax.contour(U, W, np.nan_to_num(z["dec"], nan=99), levels=[0], colors="#2ca02c", linewidths=1.0)
            ax.scatter(*pu.T, s=5, c="k", edgecolors="none", zorder=3)
            du = z["dec_uv"]
            if len(du):
                ax.scatter(*du.T, s=3, c=np.where(z["dec_far"], "#d62728", "#9467bd"), edgecolors="none", zorder=4)
            ax.contour(U, W, edge.astype(float), levels=[0.5], colors="#777777", linewidths=0.4)
            ax.set_xlim(-R, R); ax.set_ylim(-R, R); ax.set_aspect("equal")
            ax.set_title(f"decoded by the model ({m['label']}): green = zero level,\npurple = decoded samples (red: "
                         f"> 3 s from any point), black = true points\nleaf error {p['mean_err']:.2f} s, "
                         f"missed {100 * p['missed']:.0f}%, stray {100 * p['spurious']:.0f}%", fontsize=7.5)
            # difference
            ax = fig.add_subplot(len(rows), 4, 4 * r + 4)
            ax.imshow(np.clip(dc - ex, -1, 1).T, origin="lower", extent=ext, cmap="PuOr_r", vmin=-1, vmax=1,
                      interpolation="nearest")
            if np.isfinite(z["exact"]).any():
                ax.contour(U, W, np.nan_to_num(z["exact"], nan=99), levels=[0], colors="k", linewidths=0.8)
                ax.contour(U, W, np.nan_to_num(z["dec"], nan=99), levels=[0], colors="#2ca02c", linewidths=0.8)
            ax.contour(U, W, edge.astype(float), levels=[0.5], colors="#777777", linewidths=0.4)
            ax.set_xlim(-R, R); ax.set_ylim(-R, R); ax.set_aspect("equal")
            ax.set_title("decoded - target (+-1 s); grey = leaf boundaries\nblack / green = target / decoded zero "
                         "level", fontsize=7.5)
        fig.suptitle("Worst leaves of the signed level set (" + rows[0][0]["label"] + f", {rows[0][0]['nmax']}-point "
                     "leaves): slices through each leaf across its surface(s); axes in point spacings", fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.985))
        f = fig_dir / f"patches_{tag}.png"
        fig.savefig(f, facecolor="white")
        plt.close(fig)
        log("wrote", f)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["decode", "render"])
    ap.add_argument("--items", default="superwing:507")
    ap.add_argument("--model", default="")
    ap.add_argument("--field-k", type=int, default=2)
    ap.add_argument("--nmax", type=int, default=32)
    ap.add_argument("--n-cand", type=int, default=3000, help="random one-sided leaves decoded besides the two-sided")
    ap.add_argument("--k", type=int, default=3, help="worst leaves kept per item")
    ap.add_argument("--window", type=float, default=2.2, help="slice half-width / leaf half-size")
    ap.add_argument("--box3d", type=float, default=1.6, help="3-D view: points within this x the leaf half-size")
    ap.add_argument("--grid", type=int, default=160)
    ap.add_argument("--clim", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fig", default="renders/levelset_patches")
    a = ap.parse_args()
    decode(a) if a.mode == "decode" else render(a)


if __name__ == "__main__":
    main()
