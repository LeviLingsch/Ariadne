#!/usr/bin/env python
"""Local curvature and thin-part statistics of surface point items (19 Oct 2026): the public shape corpus (abc,
thingi10k, gso) against the geometry fine-tune's training sets (superwing, drivaernet).

Per point, with the definitions of scripts/joint/levelset_curvature.py (source / face normals, sbar = the item's median
nearest-neighbour spacing):
  kappa   75th percentile over the 16 nearest points facing less than 120 deg away of |n_j - n_i| / |p_j - p_i|;
          R = 1 / kappa in spacings (bins < 3, 3-10, 10-30, 30-100, > 100 as levelset_curvature) and in units of the
          item extent (longest bbox side)
  thin    an opposite-facing (> 120 deg) neighbour within 3 sbar (levelset_curvature's flag)
  t_opp   distance to the nearest opposite-facing point among the 48 nearest, in spacings (the local thickness of
          a thin part; > ~4 spacings means none in range)
  s_loc   local spacing = distance to the nearest neighbour / sbar (density variation within an item)
Items: --n items per dataset drawn uniformly (seed 0) from --split; new datasets read their normals from the item
fields (special.normals_fields), superwing / drivaernet from the heightfield_normals_cache.py files (--normals).
Histograms are pooled over points (each item weighted by its point count) and also reported per item
(fraction of thin points per item).

  JOINT_REGISTRY=ariadne/joint/registry_new_shapes.yaml python scripts/joint/shapes_geometry_stats.py \
      --datasets abc,thingi10k,gso,superwing,drivaernet --out $SCRATCH/ariadne/shapes/analysis --render renders/shapes_corpus
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

from ariadne.joint.format import JointDataset                                       # noqa: E402
from ariadne.joint.registry import load_registry                                    # noqa: E402

R_EDGES = np.array([0, 3, 10, 30, 100, np.inf])
R_LABEL = ["< 3", "3-10", "10-30", "30-100", "> 100"]
LOG_R = np.logspace(-0.5, 4, 46)                 # R in spacings
LOG_RE = np.logspace(-4, 1, 51)                  # R / extent
LOG_T = np.logspace(-1.5, 1, 26)                 # thickness in spacings
LOG_S = np.logspace(-1.5, 1.5, 31)               # local spacing / sbar
NAME = {"superwing": "SuperWing", "drivaernet": "DrivAerNet++", "abc": "ABC", "thingi10k": "Thingi10K",
        "gso": "GSO"}
_G = {}


def curvature(P, N, tree, sbar, k=16, q=75, cos_max=-0.5):
    """levelset_curvature.curvature (verbatim definition) + the opposite-skin distance and local spacing."""
    d, nb = tree.query(P, 49, workers=1)
    s_loc = d[:, 1] / sbar
    dd, nn = d[:, 1:k + 1], nb[:, 1:k + 1]
    dot = (N[nn] * N[:, None, :]).sum(-1)
    r = np.linalg.norm(N[nn] - N[:, None, :], axis=-1) / np.maximum(dd, 1e-12)
    r = np.where(dot > cos_max, r, np.nan)
    allnan = np.isnan(r).all(1, keepdims=True)
    kap = np.nanpercentile(np.where(allnan, 0.0, r), q, axis=1)
    thin = ((dot <= cos_max) & (dd <= 3 * sbar)).any(1)
    dot48 = (N[nb[:, 1:]] * N[:, None, :]).sum(-1)
    t_opp = np.where(dot48 <= cos_max, d[:, 1:], np.inf).min(1) / sbar
    return kap, thin, t_opp, s_loc


def item_stats(args):
    name, root, split, i, normals_root = args
    if name not in _G:
        reg = load_registry()
        nf = (reg[name].get("special") or {}).get("normals_fields")
        nc = None
        if not nf:
            nc = (np.load(Path(normals_root) / f"{name}_{split}_normals.npy", mmap_mode="r"),
                  np.load(Path(normals_root) / f"{name}_{split}_ptr.npy"))
        _G[name] = (JointDataset(name, root=root), nf, nc)
    ds, nf, nc = _G[name]
    g = ds.geometry(split, i)
    P = np.asarray(g.points, np.float64)
    if nf:
        N = np.asarray(ds.item(split, i)["values"], np.float64)[:, [ds.fields.index(f) for f in nf]]
        tag = ds.item(split, i)["tag"]
    else:
        N = np.asarray(nc[0][nc[1][i]:nc[1][i + 1]], np.float64)
        tag = ds.item(split, i)["tag"]
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    tree = cKDTree(P)
    sbar = float(np.median(tree.query(P, 2, workers=1)[0][:, 1]))
    kap, thin, t_opp, s_loc = curvature(P, N, tree, sbar)
    ext = float(g.extent)
    R = 1.0 / np.maximum(kap, 1e-12)
    rb = np.clip(np.searchsorted(R_EDGES, R / sbar, side="right") - 1, 0, len(R_LABEL) - 1)
    rb[thin] = len(R_LABEL)
    return dict(name=name, i=int(i), tag=tag, n=int(len(P)), sbar=sbar, sbar_ext=sbar / ext,
                rbins=np.bincount(rb, minlength=len(R_LABEL) + 1).tolist(),
                hR=np.histogram(R / sbar, LOG_R)[0].tolist(), hRe=np.histogram(R / ext, LOG_RE)[0].tolist(),
                hT=np.histogram(t_opp, LOG_T)[0].tolist(), hS=np.histogram(s_loc, LOG_S)[0].tolist(),
                thin=float(thin.mean()), t_le={str(t): float((t_opp <= t).mean()) for t in (1, 2, 3)},
                R_lt3=float((R / sbar < 3).mean()), s_p5=float(np.percentile(s_loc, 5)),
                s_p95=float(np.percentile(s_loc, 95)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", default="abc,thingi10k,gso,superwing,drivaernet")
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--n-ref", type=int, default=60, help="items for superwing / drivaernet")
    ap.add_argument("--root", default=None)
    ap.add_argument("--normals", default="/path/to/scratch/ariadne/heightfield_ariadne/normals")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", required=True)
    ap.add_argument("--render", default=None)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for name in a.datasets.split(","):
        n_all = JointDataset(name, root=a.root).n_items(a.split)
        n = min(a.n if name in ("abc", "thingi10k", "gso") else a.n_ref, n_all)
        for i in np.sort(np.random.default_rng(0).choice(n_all, n, replace=False)):
            jobs.append((name, a.root, a.split, int(i), a.normals))
    t0 = time.time()
    with Pool(a.workers) as pool:
        rows = pool.map(item_stats, jobs, chunksize=2)
    print(f"{len(rows)} items in {time.time() - t0:.0f} s", flush=True)
    res = {}
    for name in a.datasets.split(","):
        rs = [r for r in rows if r["name"] == name]
        npt = sum(r["n"] for r in rs)
        agg = {k: np.sum([r[k] for r in rs], 0).tolist() for k in ("rbins", "hR", "hRe", "hT", "hS")}
        res[name] = dict(items=len(rs), points=npt, **agg,
                         rbin_frac=(np.array(agg["rbins"]) / npt).round(5).tolist(),
                         thin_pooled=float(sum(r["thin"] * r["n"] for r in rs) / npt),
                         thin_item_quantiles=np.quantile([r["thin"] for r in rs], [0.25, 0.5, 0.75, 0.9]).round(4).tolist(),
                         t_le={t: float(sum(r["t_le"][t] * r["n"] for r in rs) / npt) for t in ("1", "2", "3")},
                         R_lt3_pooled=float(sum(r["R_lt3"] * r["n"] for r in rs) / npt),
                         sbar_ext_median=float(np.median([r["sbar_ext"] for r in rs])),
                         s_p5_median=float(np.median([r["s_p5"] for r in rs])),
                         s_p95_median=float(np.median([r["s_p95"] for r in rs])),
                         points_per_item_median=float(np.median([r["n"] for r in rs])))
    res["_bins"] = dict(R_label=R_LABEL + ["thin"], LOG_R=LOG_R.tolist(), LOG_RE=LOG_RE.tolist(), LOG_T=LOG_T.tolist(),
                        LOG_S=LOG_S.tolist(), split=a.split)
    (out / "geometry_stats.json").write_text(json.dumps(res, indent=1))
    with open(out / "geometry_stats_items.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps({k: v for k, v in r.items() if not k.startswith("h")}) + "\n")
    names = a.datasets.split(",")
    md = [f"# Local curvature and thin parts ({a.split} items; levelset_curvature definitions)\n",
          "R = radius of curvature from the normals of the 16 nearest points (< 120 deg apart), in median spacings; "
          "thin = an opposite-facing (> 120 deg) point within 3 spacings; t <= x = an opposite-facing point within x "
          "spacings (among the 48 nearest). Pooled over points.\n",
          "| dataset | items | points/item (median) | " + " | ".join(f"R {l}" for l in R_LABEL) + " | thin | t <= 1 | t <= 2 "
          "| thin share per item (median / p90) | local spacing p5-p95 (x sbar) |",
          "|---|---|---|" + "---|" * (len(R_LABEL) + 5)]
    for n in names:
        r = res[n]
        md.append(f"| {NAME.get(n, n)} | {r['items']} | {r['points_per_item_median']:.0f} | "
                  + " | ".join(f"{100 * x:.1f}%" for x in r["rbin_frac"]) +
                  f" | {100 * r['t_le']['1']:.2f}% | {100 * r['t_le']['2']:.2f}% | "
                  f"{100 * r['thin_item_quantiles'][1]:.2f}% / {100 * r['thin_item_quantiles'][3]:.2f}% | "
                  f"{r['s_p5_median']:.2f}-{r['s_p95_median']:.2f} |")
    (out / "geometry_stats.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    if a.render:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ren = Path(a.render)
        ren.mkdir(parents=True, exist_ok=True)
        col = {"superwing": "#1f77b4", "drivaernet": "#ff7f0e", "abc": "#2ca02c", "thingi10k": "#d62728",
               "gso": "#9467bd"}
        fig, axs = plt.subplots(1, 4, figsize=(22, 4.8), dpi=120)
        for n in names:
            r = res[n]
            for ax, key, edges in ((axs[0], "hR", LOG_R), (axs[1], "hRe", LOG_RE), (axs[2], "hT", LOG_T),
                                   (axs[3], "hS", LOG_S)):
                h = np.asarray(r[key], np.float64) / r["points"]
                c = np.sqrt(edges[1:] * edges[:-1])
                ax.plot(c, h / np.diff(np.log10(edges)), "-", color=col.get(n), lw=1.8 if n in ("abc", "thingi10k", "gso") else 2.6,
                        ls="-" if n in ("abc", "thingi10k", "gso") else "--", label=f"{NAME.get(n, n)} ({r['items']} items)")
        for ax, xl in ((axs[0], "radius of curvature R (median spacings)"), (axs[1], "R / item extent"),
                       (axs[2], "distance to the opposite skin (spacings; only points with one within ~4)"),
                       (axs[3], "nearest-neighbour distance / median spacing")):
            ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel(xl); ax.grid(alpha=0.3, which="both")
        axs[0].set_ylabel("fraction of points per decade")
        axs[0].axvline(3, color="k", lw=0.8, ls=":"); axs[2].axvline(3, color="k", lw=0.8, ls=":")
        axs[0].legend(fontsize=8)
        fig.suptitle(f"Local curvature, thin parts and spacing spread ({a.split} items; solid: new shape corpus, "
                     "dashed: current geometry training sets)", fontsize=11)
        fig.tight_layout()
        fig.savefig(ren / "geometry_stats.png")
        print(f"wrote {ren / 'geometry_stats.png'}")


if __name__ == "__main__":
    main()
