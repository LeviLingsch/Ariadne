#!/usr/bin/env python
"""Tables of the token affine action study (renders/token_affine_action) from token_affine_action.py's output.

  python scripts/joint/token_affine_report.py --collect <dir>/collect_bf16 [--ref <dir>/collect_fp32] \\
      --out renders/token_affine_action/tables.md --json renders/token_affine_action/summary.json

Definitions (per leaf = patch; T = a map with encoder input A y + B, base = A 1, B 0; u = the l2-normalized
pre-quantization morph vector, 8-dim):
  code agree    share of leaves whose morph code under T equals the base code
  cos u         cos(u_T, u_base); cos code = cos of the two assigned unit codes
  modal map     leaves grouped by base code (codes with >= 5 leaves): share mapped to the group's most frequent code
                under T, i.e. how deterministic the action on code indices is (1 = a permutation of codes)
  level         amplitude level; readout curve l -> m0 median over the 8,192 codes (the token's own mean readout);
                l_pred(mu) inverts it. shift slope = OLS slope of (l_T - l_base) on (l_pred(mu_T) - l_pred(mu_base))
  level err     median |l_T - l_pred(mu_T)| in levels (the base row is the curve's own spread)
  mean err      median |m_T - mu_T| / A: the context decoder's mean readout error in base units (x 1e-3)
  sat           share of leaves on the 8 outermost amplitude levels of either side; out-of-range: mu_T beyond the
                readout curve's range
  flat          share of leaves whose base patch is constant (variance < floor^2 = 1e-8: the encoder log-std sits at
                the floor whatever the map; Riemann's piecewise-constant states)
  floor         share of NON-flat leaves whose encoder log-std did not move by log A (|sig_T - sig_base - log A| >
                0.05): the map pushed them onto the 1e-4 std floor
  res<1         share of non-flat leaves whose patch std under T is below one amplitude-level step at the patch's
                mean (the readout curve's local slope): the mean is then quantized more coarsely than the patch varies
  s0>max        share of non-flat leaves whose log-std under T lies above the largest s0 any token can express
  s0 shift      OLS slope of (s0_T - s0_base) on log A over all b = 0 maps, and median |s0_T - s0_base - log A|
  log-std dir   Du = u_T - u_base for the b = 0 maps (non-floor leaves); one global direction d per dataset fit as
                Du ~ log(a) d; R2 = 1 - sum|Du - log(a) d|^2 / sum|Du|^2
  equivariance  gap = sum |y_hat_T - y_hat_base| / sum |y - mean(y)| where y_hat_T = (D(E(A y + B)) - B) / A, i.e.
                sum |D(E(a y + b)) - (a D(E(y)) + b)| / (a sum |y - mean y|); recon = sum |y_hat - y| / same
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

OUTER = 8
B0 = ["near", "m:0.5,0", "m:2,0", "m:10,0", "m:0.1,0", "m:0.01,0"]


def tag_ab(tag, sums):
    A = np.asarray(sums["A"], np.float64)
    B = np.asarray(sums["B"], np.float64)
    return A, B


class Data:
    def __init__(self, prefix):
        self.meta = json.loads(Path(str(prefix) + ".json").read_text())
        z = np.load(str(prefix) + "_leaves.npz")
        self.leaf = {}
        for k in z.files:
            ds, f, tag, key = k.split("/")
            self.leaf.setdefault((ds, f, tag), {})[key] = z[k]
        self.sums = {tuple(k.split("/")): v for k, v in self.meta["sums"].items()}
        self.embed = np.asarray(self.meta["embed"], np.float64)
        lr = self.meta["level_readout"]
        c = np.asarray(lr["m0_median"], np.float64)
        lv = np.arange(len(c), dtype=np.float64)
        o = np.argsort(c, kind="stable")
        self.curve = (c[o], lv[o])
        self.cmin, self.cmax = float(c.min()), float(c.max())
        self.c = c
        self.floor = float(self.meta["std_floor"])
        self.flat_sig = math.log(math.sqrt(2.0) * self.floor)
        cs = np.convolve(c, np.ones(9) / 9.0, mode="same")              # local level step of the readout curve
        st = np.abs(np.gradient(cs))
        st[:8], st[-8:] = st[8], st[-9]
        self.step = st
        self.s0_min, self.s0_max = float(lr.get("s0_min", np.nan)), float(lr.get("s0_max", np.nan))

    def lpred(self, mu):
        return np.interp(mu, *self.curve)

    def fields(self, ds):
        return self.meta["datasets"][ds]["fields"]

    def tags(self, ds, f):
        return [t for (d, ff, t) in self.leaf if d == ds and ff == f]

    def AB_leaf(self, ds, f, tag):
        """per-leaf A, B (the map's constants of the leaf's window, in window order)."""
        L = self.leaf[(ds, f, tag)]
        sm = self.sums[(ds, f, tag)]
        A, B = tag_ab(tag, sm)
        # windows appear once per item in item order; leaves carry the item id
        items = L["item"]
        uniq, first = np.unique(items, return_index=True)
        order = uniq[np.argsort(first)]
        pos = {int(it): k for k, it in enumerate(order)}
        idx = np.array([pos[int(i)] for i in items])
        return A[idx], B[idx]


def unit(z):
    return z / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-12)


def modal_share(c0, c1, min_n=5):
    """share of leaves (in base-code groups with >= min_n leaves) mapped to their group's modal code under T; and the
    conditional entropy H(c1 | c0) in bits over those groups."""
    o = np.lexsort((c1, c0))
    a, b = c0[o], c1[o]
    hit = tot = 0
    H = 0.0
    starts = np.flatnonzero(np.r_[True, a[1:] != a[:-1]])
    ends = np.r_[starts[1:], len(a)]
    for s, e in zip(starts, ends):
        n = e - s
        if n < min_n:
            continue
        _, cnt = np.unique(b[s:e], return_counts=True)
        hit += int(cnt.max())
        tot += n
        p = cnt / n
        H += n * float(-(p * np.log2(p)).sum())
    return (hit / tot if tot else float("nan")), (H / tot if tot else float("nan")), tot


def pair(D, ds, f, tag, ref="base"):
    """per-leaf comparison of map `tag` against `ref` for one field."""
    L0, L1 = D.leaf[(ds, f, ref)], D.leaf[(ds, f, tag)]
    A, B = D.AB_leaf(ds, f, tag)
    A0, B0_ = D.AB_leaf(ds, f, ref)
    u0, u1 = unit(L0["zpre"][:, :8].astype(np.float64)), unit(L1["zpre"][:, :8].astype(np.float64))
    e0, e1 = D.embed[L0["morph"]], D.embed[L1["morph"]]
    r = dict(agree=(L0["morph"] == L1["morph"]), cos=(u0 * u1).sum(-1), ccos=(e0 * e1).sum(-1), u0=u0, u1=u1,
             c0=L0["morph"].astype(np.int64), c1=L1["morph"].astype(np.int64),
             l0=L0["amp"].astype(np.float64), l1=L1["amp"].astype(np.float64),
             mu0=L0["mu"].astype(np.float64), mu1=L1["mu"].astype(np.float64),
             sig0=L0["sig"].astype(np.float64), sig1=L1["sig"].astype(np.float64),
             m0_0=L0["m0"].astype(np.float64), m0_1=L1["m0"].astype(np.float64),
             s0_0=L0["s0"].astype(np.float64), s0_1=L1["s0"].astype(np.float64),
             m_0=L0["m"].astype(np.float64), m_1=L1["m"].astype(np.float64),
             s_0=L0["s"].astype(np.float64), s_1=L1["s"].astype(np.float64), A=A / A0, B=B, A_abs=A)
    r["logA"] = np.log(r["A"])
    r["flat"] = r["sig0"] < D.flat_sig + 1e-6
    r["floored"] = r["flat"] | (np.abs(r["sig1"] - r["sig0"] - r["logA"]) > 0.05)    # excluded from direction fits
    r["floor_hit"] = ~r["flat"] & (np.abs(r["sig1"] - r["sig0"] - r["logA"]) > 0.05)
    lp1 = np.clip(np.round(D.lpred(r["mu1"])).astype(int), 0, len(D.c) - 1)
    r["res"] = np.exp(r["sig1"]) / D.step[lp1]
    return r


def cat(rs, k):
    return np.concatenate([r[k] for r in rs])


def token_row(D, rs):
    agree, cs, cc = cat(rs, "agree"), cat(rs, "cos"), cat(rs, "ccos")
    ms, H, n = modal_share(np.concatenate([r["c0"] * 0 + i * 10 ** 6 + r["c0"] for i, r in enumerate(rs)]),
                           cat(rs, "c1"))
    l0, l1, mu0, mu1 = cat(rs, "l0"), cat(rs, "l1"), cat(rs, "mu0"), cat(rs, "mu1")
    A = cat(rs, "A_abs")
    lp0, lp1 = D.lpred(mu0), D.lpred(mu1)
    dl, dlp = l1 - l0, lp1 - lp0
    slope = float((dl * dlp).sum() / max((dlp * dlp).sum(), 1e-12)) if np.abs(dlp).max() > 0.5 else float("nan")
    sat = float(((l1 < OUTER) | (l1 >= len(D.c) - OUTER)).mean())
    oor = float(((mu1 < D.cmin) | (mu1 > D.cmax)).mean())
    m1 = cat(rs, "m_1")
    flat = cat(rs, "flat")
    nf = ~flat
    res, sig1 = cat(rs, "res"), cat(rs, "sig1")
    return dict(n=int(agree.size), agree=float(agree.mean()), cos_med=float(np.median(cs)),
                agree_nonflat=float(agree[nf].mean()) if nf.any() else float("nan"),
                cos_med_nonflat=float(np.median(cs[nf])) if nf.any() else float("nan"), flat=float(flat.mean()),
                res_lt1=float((res[nf] < 1).mean()) if nf.any() else float("nan"),
                res_med=float(np.median(res[nf])) if nf.any() else float("nan"),
                s0_over=float((sig1[nf] > D.s0_max).mean()) if nf.any() else float("nan"),
                cos_p10=float(np.percentile(cs, 10)), ccos_med=float(np.median(cc)), modal=ms, H_cond=H,
                level_shift_med=float(np.median(dl)), level_pred_shift_med=float(np.median(dlp)), shift_slope=slope,
                level_err_med=float(np.median(np.abs(l1 - lp1))), level_err_base_med=float(np.median(np.abs(l0 - lp0))),
                mean_err_med=float(np.median(np.abs(m1 - mu1) / A)), sat=sat, out_of_range=oor,
                floor=float(cat(rs, "floor_hit")[nf].mean()) if nf.any() else float("nan"))


def logstd_dir(D, ds, maps):
    """Du = u_T - u_base over the b = 0 maps; global direction fit + diagnostics."""
    rs = {t: [pair(D, ds, f, t) for f in D.fields(ds) if (ds, f, t) in D.leaf] for t in maps}
    rs = {t: v for t, v in rs.items() if v}
    if not rs:
        return None, None
    du, la, cs = [], [], []
    for t, v in rs.items():
        for r in v:
            ok = ~r["floored"]
            du.append((r["u1"] - r["u0"])[ok]); la.append(r["logA"][ok])
    du, la = np.concatenate(du), np.concatenate(la)
    real = np.abs(la) > 0.01                    # excludes the near map from the fit
    d = (la[real, None] * du[real]).sum(0) / max((la[real] ** 2).sum(), 1e-12)
    res = du[real] - la[real, None] * d
    R2 = 1.0 - float((res ** 2).sum() / max((du[real] ** 2).sum(), 1e-12))
    dh = d / max(np.linalg.norm(d), 1e-12)
    out = dict(d=d.tolist(), d_norm=float(np.linalg.norm(d)), R2=R2, per_map={})
    for t, v in rs.items():
        u0, u1, ok = cat(v, "u0"), cat(v, "u1"), ~cat(v, "floored")
        perp = lambda u: unit(u - (u @ dh)[:, None] * dh[None])   # noqa: E731
        s0d, s0b = cat(v, "s0_1") - cat(v, "s0_0"), cat(v, "logA")
        sd, = (cat(v, "s_1") - cat(v, "s_0"),)
        out["per_map"][t] = dict(du_norm_med=float(np.median(np.linalg.norm(u1 - u0, axis=-1)[ok])),
                                 cos_med=float(np.median((u0 * u1).sum(-1)[ok])),
                                 cos_perp_med=float(np.median((perp(u0) * perp(u1)).sum(-1)[ok])),
                                 proj_shift_med=float(np.median(((u1 - u0) @ dh)[ok])),
                                 s0_shift_med=float(np.median(s0d[ok])), s0_err_med=float(np.median(np.abs(s0d - s0b)[ok])),
                                 s_shift_med=float(np.median(sd[ok])), s_err_med=float(np.median(np.abs(sd - s0b)[ok])),
                                 floor=float(cat(v, "floor_hit")[~cat(v, "flat")].mean()))
    # local consistency of the per-leaf direction (same leaves in every map: the field's leaf order)
    def dus(t):
        return np.concatenate([r["u1"] - r["u0"] for r in rs[t]]) if t in rs else None
    loc = {}
    for t1, t2, sign in (("m:2,0", "m:10,0", 1.0), ("m:2,0", "m:0.5,0", -1.0), ("m:0.5,0", "m:0.1,0", 1.0)):
        a1, a2 = dus(t1), dus(t2)
        if a1 is not None and a2 is not None:
            c = (unit(a1) * unit(a2)).sum(-1) * sign
            big = (np.linalg.norm(a1, axis=-1) > 1e-3) & (np.linalg.norm(a2, axis=-1) > 1e-3)
            loc[f"{t1}|{t2}"] = float(np.median(c[big])) if big.any() else float("nan")
    out["local_cos"] = loc
    # s0 readout slope over the b = 0 maps
    s0d = np.concatenate([cat(v, "s0_1") - cat(v, "s0_0") for t, v in rs.items() if t != "near"])
    lA = np.concatenate([cat(v, "logA") for t, v in rs.items() if t != "near"])
    ok = ~np.concatenate([cat(v, "floored") for t, v in rs.items() if t != "near"])
    out["s0_slope"] = float((s0d[ok] * lA[ok]).sum() / max((lA[ok] ** 2).sum(), 1e-12))
    sd = np.concatenate([cat(v, "s_1") - cat(v, "s_0") for t, v in rs.items() if t != "near"])
    out["s_slope"] = float((sd[ok] * lA[ok]).sum() / max((lA[ok] ** 2).sum(), 1e-12))
    return out, d


def probe(D, ds):
    """Linear probes on the base leaves: true log-std from u (8) and from [u, level]; true mean from the level."""
    v = [D.leaf[(ds, f, "base")] for f in D.fields(ds) if (ds, f, "base") in D.leaf]
    u = unit(np.concatenate([x["zpre"][:, :8] for x in v]).astype(np.float64))
    sig = np.concatenate([x["sig"] for x in v]).astype(np.float64)
    lev = np.concatenate([x["amp"] for x in v]).astype(np.float64)
    mu = np.concatenate([x["mu"] for x in v]).astype(np.float64)

    def r2(X, y):
        X = np.c_[X, np.ones(len(X))]
        w, *_ = np.linalg.lstsq(X, y, rcond=None)
        return 1.0 - float(((X @ w - y) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12))
    return dict(logstd_from_u=r2(u, sig), logstd_from_u_level=r2(np.c_[u, lev / 1024.0], sig),
                mean_from_level_curve=1.0 - float(((D.c[lev.astype(int)] - mu) ** 2).sum() /
                                                  max(((mu - mu.mean()) ** 2).sum(), 1e-12)))


def equiv(D, ds, f, tag):
    s = D.sums[(ds, f, tag)]
    b = D.sums[(ds, f, "base")]
    out = dict(gap=100.0 * s["gap"] / s["norm"], recon=100.0 * s["err"] / s["norm"],
               recon_base=100.0 * b["err"] / b["norm"], phys=100.0 * s["perr"] / s["pabs"],
               phys_base=100.0 * b["perr"] / b["pabs"])
    if tag.startswith("ps:"):
        out["gap_ps"] = 100.0 * s["gap_ps"] / s["norm"]
    A, B = np.asarray(s["A"]), np.asarray(s["B"])
    out["A_med"], out["B_med"] = float(np.median(A)), float(np.median(B))
    return out


def fmt(x, p=3):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "–"
    return f"{x:.{p}f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--collect", required=True, help="prefix of token_affine_action.py's output")
    ap.add_argument("--ref", default=None, help="a second run (e.g. fp32) for the code-agreement reference")
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", required=True)
    args = ap.parse_args()
    D = Data(args.collect)
    dss = list(D.meta["datasets"])
    S = dict(collect=str(args.collect), precision=D.meta["precision"], tokens={}, logstd={}, probe={}, equiv={},
             readout=dict(m0_range=[D.cmin, D.cmax], level_step_mid=float(np.median(np.abs(np.diff(D.c))[400:624]))))
    md = [f"Precision {D.meta['precision']}; checkpoint {D.meta['checkpoint']} (step {D.meta['step']}).",
          f"Token mean readout (median m0 over the codes per level) spans [{D.cmin:.2f}, {D.cmax:.2f}] model units; "
          f"median step {S['readout']['level_step_mid']:.4f} units/level over the middle 224 levels.",
          f"Token log-std readout s0 over the whole codebook: [{D.s0_min:.2f}, {D.s0_max:.2f}] nats.", ""]
    E = D.embed
    G = E @ E.T
    np.fill_diagonal(G, -2.0)
    nn = G.max(1)
    S["readout"].update(s0_range=[D.s0_min, D.s0_max], code_nn_cos=dict(p10=float(np.percentile(nn, 10)),
                        median=float(np.median(nn)), p90=float(np.percentile(nn, 90))))
    md += [f"Morph codebook: cosine to the nearest other code p10 / median / p90 = "
           f"{np.percentile(nn, 10):.4f} / {np.median(nn):.4f} / {np.percentile(nn, 90):.4f} "
           f"(half-angle to the Voronoi boundary ~ {math.degrees(0.5 * math.acos(min(1.0, float(np.median(nn))))):.1f} deg).", "",
           "| dataset | flat leaves | log-std p1 / p50 / p99 (non-flat) | mean p1 / p50 / p99 |", "|---|---|---|---|"]
    for ds in dss:
        v = [D.leaf[(ds, f, "base")] for f in D.fields(ds) if (ds, f, "base") in D.leaf]
        sg = np.concatenate([x["sig"] for x in v]).astype(np.float64)
        mu = np.concatenate([x["mu"] for x in v]).astype(np.float64)
        fl = sg < D.flat_sig + 1e-6
        q = np.percentile(sg[~fl], [1, 50, 99]) if (~fl).any() else [np.nan] * 3
        qm = np.percentile(mu, [1, 50, 99])
        md.append(f"| {ds} | {100 * fl.mean():.1f}% | {q[0]:.2f} / {q[1]:.2f} / {q[2]:.2f} | "
                  f"{qm[0]:.2f} / {qm[1]:.2f} / {qm[2]:.2f} |")
    md.append("")
    tags_all = []
    for ds in dss:
        for f in D.fields(ds):
            for t in D.tags(ds, f):
                if t not in tags_all:
                    tags_all.append(t)
    # token table: per dataset (fields pooled) x map
    md += ["## Tokens vs base (fields pooled)", "",
           "| dataset | map | n | code agree (non-flat) | cos u med (non-flat) | cos u p10 | cos code | modal map | H(c'|c) b | level shift (pred) | shift slope | level err (base) | mean err /A x1e3 | sat | out-of-range | flat | floor | res<1 (med res) | s0>max |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for ds in dss:
        S["tokens"][ds] = {}
        for t in tags_all:
            if t == "base":
                continue
            ref = "ps" if t.startswith("ps:") else "base"
            rs = [pair(D, ds, f, t, ref) for f in D.fields(ds) if (ds, f, t) in D.leaf]
            if not rs:
                continue
            row = token_row(D, rs)
            row["ref"] = ref
            S["tokens"][ds][t] = row
            md.append(f"| {ds} | {t}{' vs ps' if ref == 'ps' else ''} | {row['n']} | {100 * row['agree']:.1f}% "
                      f"({100 * row['agree_nonflat']:.1f}%) | {row['cos_med']:.4f} ({row['cos_med_nonflat']:.4f}) | "
                      f"{row['cos_p10']:.3f} | {row['ccos_med']:.3f} | {100 * row['modal']:.1f}% | "
                      f"{row['H_cond']:.2f} | {row['level_shift_med']:+.0f} ({row['level_pred_shift_med']:+.0f}) | "
                      f"{fmt(row['shift_slope'], 2)} | {row['level_err_med']:.1f} ({row['level_err_base_med']:.1f}) | "
                      f"{1e3 * row['mean_err_med']:.2f} | {100 * row['sat']:.2f}% | {100 * row['out_of_range']:.2f}% | "
                      f"{100 * row['flat']:.1f}% | {100 * row['floor']:.2f}% | {100 * row['res_lt1']:.1f}% "
                      f"({row['res_med']:.1f}) | {100 * row['s0_over']:.2f}% |")
    # log-std direction
    md += ["", "## Log-std direction (b = 0 maps, non-floor leaves)", "",
           "| dataset | R2 global | |d| | cos(d, pooled d) | local cos 2 vs 10 | 2 vs 1/2 (flipped) | 1/2 vs 1/10 | s0 slope | s slope | probe R2 logstd~u | ~u+level | mean~level curve |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    ds_dir = {}
    for ds in dss:
        o, d = logstd_dir(D, ds, B0)
        if o is None:
            continue
        S["logstd"][ds] = o
        S["probe"][ds] = probe(D, ds)
        ds_dir[ds] = d
    if ds_dir:
        pooled = unit(np.mean([unit(d) for d in ds_dir.values()], 0))
        for ds, o in S["logstd"].items():
            o["cos_to_pooled"] = float(unit(ds_dir[ds]) @ pooled)
            p = S["probe"][ds]
            lc = o["local_cos"]
            md.append(f"| {ds} | {o['R2']:.3f} | {o['d_norm']:.3f} | {o['cos_to_pooled']:.3f} | "
                      f"{fmt(lc.get('m:2,0|m:10,0'))} | {fmt(lc.get('m:2,0|m:0.5,0'))} | {fmt(lc.get('m:0.5,0|m:0.1,0'))} | "
                      f"{o['s0_slope']:.3f} | {o['s_slope']:.3f} | {p['logstd_from_u']:.3f} | {p['logstd_from_u_level']:.3f} | "
                      f"{p['mean_from_level_curve']:.4f} |")
        md += ["", "Per map (dataset pooled over fields): median |Du|, cos(u_T, u_base), cos after removing the global "
               "direction, median projection on d, s0 shift (expected log a) and its median error, floor share.", "",
               "| dataset | map | |Du| | cos u | cos u_perp | proj on d | s0 shift (log a) | s0 err | s shift | s err | floor |",
               "|---|---|---|---|---|---|---|---|---|---|---|"]
        for ds, o in S["logstd"].items():
            for t, pm in o["per_map"].items():
                la = {"near": math.log(1.001), "m:0.5,0": math.log(0.5), "m:2,0": math.log(2), "m:10,0": math.log(10),
                      "m:0.1,0": math.log(0.1), "m:0.01,0": math.log(0.01)}[t]
                md.append(f"| {ds} | {t} | {pm['du_norm_med']:.4f} | {pm['cos_med']:.4f} | {pm['cos_perp_med']:.4f} | "
                          f"{pm['proj_shift_med']:+.4f} | {pm['s0_shift_med']:+.3f} ({la:+.3f}) | {pm['s0_err_med']:.3f} | "
                          f"{pm['s_shift_med']:+.3f} | {pm['s_err_med']:.3f} | {100 * pm['floor']:.2f}% |")
    # equivariance per field
    eq_tags = [t for t in tags_all if t != "base"]
    md += ["", "## Equivariance and reconstruction per field (rel-L1 %, normalizer sum |y - mean y|)", ""]
    for ds in dss:
        S["equiv"][ds] = {}
        for f in D.fields(ds):
            S["equiv"][ds][f] = {t: equiv(D, ds, f, t) for t in eq_tags if (ds, f, t) in D.sums}
            S["equiv"][ds][f]["base"] = equiv(D, ds, f, "base")
    md += ["Gap = |D(E(a y + b)) - (a D(E(y)) + b)| (ps:a,b: against the ps decode, in parentheses against base).", "",
           "| dataset/field | base recon | phys rel-L1 | " + " | ".join(eq_tags) + " |",
           "|---|---|---|" + "---|" * len(eq_tags)]
    for ds in dss:
        for f in D.fields(ds):
            e = S["equiv"][ds][f]
            cells = []
            for t in eq_tags:
                if t not in e:
                    cells.append("–")
                elif t.startswith("ps:"):
                    cells.append(f"{e[t]['gap_ps']:.3f} ({e[t]['gap']:.2f})")
                else:
                    cells.append(f"{e[t]['gap']:.2f}")
            md.append(f"| {ds}/{f} | {e['base']['recon']:.3f} | {e['base']['phys']:.3f} | " + " | ".join(cells) + " |")
    md += ["", "Reconstruction error of the transformed input (same normalizer, i.e. scale-free): recon_T vs base.", "",
           "| dataset/field | base | " + " | ".join(eq_tags) + " |", "|---|---|" + "---|" * len(eq_tags)]
    for ds in dss:
        for f in D.fields(ds):
            e = S["equiv"][ds][f]
            md.append(f"| {ds}/{f} | {e['base']['recon']:.3f} | " +
                      " | ".join(f"{e[t]['recon']:.3f}" if t in e else "–" for t in eq_tags) + " |")
    # physical maps: effective b
    md += ["", "Physical maps (x -> al x + be s_f): the model-space b they become, median over items.", "",
           "| dataset/field | " + " | ".join(t for t in eq_tags if t.startswith("p:")) + " |",
           "|---|" + "---|" * len([t for t in eq_tags if t.startswith("p:")])]
    for ds in dss:
        for f in D.fields(ds):
            e = S["equiv"][ds][f]
            if not any(t.startswith("p:") and t in e for t in eq_tags):
                continue
            md.append(f"| {ds}/{f} | " + " | ".join(f"b={e[t]['B_med']:+.2f}" if t in e else "–"
                                                    for t in eq_tags if t.startswith("p:")) + " |")
    if args.ref:
        R = Data(args.ref)
        md += ["", f"## Reference run ({R.meta['precision']}): code agreement of the near map and of the main maps", "",
               "| dataset | " + " | ".join(["near", "m:1,1", "m:2,0", "m:10,0", "m:0.5,0", "ps:2,0 vs ps"]) + " |",
               "|---|---|---|---|---|---|---|"]
        S["ref"] = {}
        for ds in R.meta["datasets"]:
            cells, S["ref"][ds] = [], {}
            for t in ["near", "m:1,1", "m:2,0", "m:10,0", "m:0.5,0", "ps:2,0"]:
                ref = "ps" if t.startswith("ps:") else "base"
                rs = [pair(R, ds, f, t, ref) for f in R.fields(ds) if (ds, f, t) in R.leaf]
                if not rs:
                    cells.append("–")
                    continue
                a = float(cat(rs, "agree").mean())
                c = float(np.median(cat(rs, "cos")))
                S["ref"][ds][t] = dict(agree=a, cos_med=c)
                cells.append(f"{100 * a:.1f}% / {c:.4f}")
            md.append(f"| {ds} | " + " | ".join(cells) + " |")
        # bf16 vs fp32 on the base map itself
        md += ["", "Base tokens, collect run vs reference run (same inputs, different precision):", "",
               "| dataset | code agree | cos u med | level agree |", "|---|---|---|---|"]
        for ds in R.meta["datasets"]:
            if ds not in D.meta["datasets"]:
                continue
            a, c, l = [], [], []
            for f in R.fields(ds):
                k = (ds, f, "base")
                if k in R.leaf and k in D.leaf and len(R.leaf[k]["morph"]) == len(D.leaf[k]["morph"]):
                    a.append(R.leaf[k]["morph"] == D.leaf[k]["morph"])
                    c.append((unit(R.leaf[k]["zpre"][:, :8].astype(np.float64)) *
                              unit(D.leaf[k]["zpre"][:, :8].astype(np.float64))).sum(-1))
                    l.append(R.leaf[k]["amp"] == D.leaf[k]["amp"])
            if a:
                md.append(f"| {ds} | {100 * np.concatenate(a).mean():.1f}% | {np.median(np.concatenate(c)):.5f} | "
                          f"{100 * np.concatenate(l).mean():.1f}% |")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(md) + "\n")
    Path(args.json).write_text(json.dumps(S, indent=1))
    print(f"[report] -> {args.out}, {args.json}")


if __name__ == "__main__":
    main()
