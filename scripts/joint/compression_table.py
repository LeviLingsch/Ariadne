#!/usr/bin/env python
"""Per-dataset compression table of the Ariadne paper (3 Nov 2026; renders/compression_finetune/README.md): rates,
compression ratios and the reconstruction errors of four models on the full test splits of the 28 datasets: Ariadne and
the Supernode Perceiver (SP), each pre-trained (the general checkpoint) and fine-tuned on the dataset
(scripts/joint/finetune_dataset.py).

  python scripts/joint/compression_table.py checkpoints    # CHECKPOINTS.md: the fine-tuned checkpoints, held-out first
  python scripts/joint/compression_table.py curves         # validation curves of the fine-tunes (pilot: 10k vs 30k)
  python scripts/joint/compression_table.py report         # table.{md,tex}, table_{compression,errors,types}.{md,tex},
                                                           # summary.json
  python scripts/joint/compression_table.py cost           # cost.md: GPU-hours of the jobs in JOBS.md (sacct)

Inputs: renders/joint_eval_public/{Ariadne_public_fields_geo, TokenSet_public_vq8192_qkn}/<dataset>.json (pre-trained,
reused), renders/compression_finetune/eval/ft_{ariadne,sp}/<dataset>.json (fine-tuned, ckpt_best.pt), the run dirs
$AE/ft_<model>_<dataset> (config.json, best.json, DONE, metrics.jsonl), the registry (type, role, dim, geometry) and the
joint_cache manifests.

Rates (per point and field, the evaluated test items): raw = 32 bits (fp32); tokens nominal = 23 bits x tokens per field
/ points per item; entropy-coded = (H(code) + H(level)) x tokens per field / points per item, the empirical entropies of
the model's own tokens on the test split (eval_joint codebook_usage, as tab:codebook). Coordinates (fp32, D x 32 bits per
point) are counted separately: none on grids (implicit), once per dataset for a fixed geometry (amortised over the test
items), per item otherwise. (a) fields only: ratio 32 / b, saved 1 - b / 32; (b) fields + raw coordinates:
ratio (32 F + c) / (b F + c) with c the coordinate bits per point and F the fields. Errors: relative L1 (%) in physical
units, the paper's headline (pooled over the fields on 3D grids, the mean over fields elsewhere) and the mean over fields.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
SCRATCH = Path("/path/to/scratch/ariadne")
AE = Path("/path/to/work/ariadne/AE")
OUT = REPO / "renders" / "compression_finetune"
PRE = {"ariadne": REPO / "renders" / "joint_eval_public" / "Ariadne_public_fields_geo",
       "sp": REPO / "renders" / "joint_eval_public" / "TokenSet_public_vq8192_qkn"}
FT = {"ariadne": OUT / "eval" / "ft_ariadne", "sp": OUT / "eval" / "ft_sp"}
MODELS = ("ariadne", "sp")
LABEL = {"ariadne": "Ariadne", "sp": "SP"}
TYPES = ["grid2d", "grid3d", "mesh2d", "surface3d", "volume3d"]
TYPE_TEX = {"grid2d": "2D grids", "grid3d": "3D grids", "mesh2d": "2D meshes and point clouds",
            "surface3d": "3D surfaces", "volume3d": "3D volume point clouds"}
HELD_FIRST = ["alc2d_sin", "well_mhd64", "hea2d_lsin", "shift_pump", "drivaerml_surf", "drivaerml_vol"]
BITS = 23.0
RAW = 32.0


def load_module(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def jload(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def gmean(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v) and v > 0], np.float64)
    return float(np.exp(np.log(x).mean())) if x.size else float("nan")


def fmt(x, nd=None):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "--"
    if nd is None:
        nd = 3 if abs(x) < 1 else (2 if abs(x) < 10 else 1)
    return f"{x:.{nd}f}"


def headline(js, typ):
    return js["pooled_relL1"] if typ == "grid3d" else js["mean_relL1"]


def run_dir(model, ds, tag=""):
    return AE / f"ft_{model}_{ds}{tag}"


def run_state(d):
    """(status, info) of a fine-tune run dir: done / running (last step) / not started."""
    d = Path(d)
    if (d / "DONE").exists():
        return "done", jload(d / "DONE")
    m = d / "metrics.jsonl"
    if m.exists():
        last = None
        for line in m.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("kind") == "train":
                    last = r["step"]
        return "running", dict(step=last)
    return "pending", None


def val_curve(d):
    """[(step, score)] of a run's validation records (the last record per step wins: resumes)."""
    m = Path(d) / "metrics.jsonl"
    if not m.exists():
        return []
    out = {}
    for line in m.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("kind") == "val":
                out[int(r["step"])] = float(r["score"])
    return sorted(out.items())


# ── checkpoints ───────────────────────────────────────────────────────────────
def cmd_checkpoints(a):
    from ariadne.joint.registry import load_registry
    reg = load_registry()
    names = HELD_FIRST + [n for n in reg.names("all") if n not in HELD_FIRST]
    L = ["# Fine-tuned checkpoints of the compression table",
         "",
         f"Updated {time.strftime('%Y-%m-%d %H:%M')} by `scripts/joint/compression_table.py checkpoints` "
         "(rerun by a detached loop every 10 min while runs are going). Held-out datasets first: the INR baseline needs "
         "the fine-tuned Ariadne checkpoints of these six.",
         "",
         "**Recipe fixed on 3 Nov 16:31 (step-count pilot): 10k steps; the six held-out Ariadne checkpoints are final.** "
         "SP is fine-tuned at lr 1e-4 (its pre-training peak 3e-4 was unstable in the pilot).",
         "",
         "Use `ckpt_best.pt` (the lowest validation error; `ckpt_final.pt` is the last step). Recipe and splits: "
         "`README.md`. A held-out dataset was fine-tuned on 3/4 of its calib members, the other 1/4 validated; the "
         "test split was never read. The members are in the checkpoint: `config['finetune']` "
         "(`val_exclude_members` = trained on, `train_exclude_members` = validation).",
         "",
         "```python",
         "import torch",
         "from ariadne.joint.model import build_from_checkpoint            # SP: ariadne.joint.tokenset.build_from_checkpoint",
         "from ariadne.joint.transforms import FieldCodec",
         "ck = torch.load(path, map_location='cpu', weights_only=False)",
         "model = build_from_checkpoint(ck, 'cuda')                         # phase B, eval mode",
         "codec = FieldCodec.from_record(ck['config']['transforms'][dataset])  # physical <-> model values (eval_joint.py)",
         "```",
         "Evaluation as in the paper: `python scripts/joint/eval_joint.py --ckpt <path> --datasets <dataset> --out <dir> "
         "--per-item --no-crm-n24` (SP: `eval_tokenset.py test --protocol W ...`).",
         "",
         "| dataset | role | model | status | checkpoint | steps | best step | finished | val mean rel-L1 %, step 0 -> "
         "best | test headline %, pre-trained -> fine-tuned |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for n in names:
        role = reg[n]["role"]
        typ = reg[n]["type"]
        for m in MODELS:
            d = run_dir(m, n)
            st, info = run_state(d)
            best = jload(d / "best.json")
            cur = val_curve(d)
            v0 = dict(cur).get(0)
            vb = best["score"] if best else None
            pre = jload(PRE[m] / f"{n}.json")
            ft = jload(FT[m] / f"{n}.json")
            ok = ft is not None and ft["checkpoint"]["path"] == str((d / "ckpt_best.pt").resolve())
            te = (f"{fmt(headline(pre, typ))} -> {fmt(headline(ft, typ)) if ok else 'pending'}" if pre else "--")
            status = st if st != "running" else f"running (step {info['step']})"
            ck = f"`{d / 'ckpt_best.pt'}`" if st == "done" else ("--" if st == "pending" else f"`{d}/` (running)")
            cfg = jload(d / "config.json")
            steps = cfg["finetune"]["steps"] if cfg and "finetune" in cfg else "--"
            fin = time.strftime("%d %b %H:%M", time.localtime((d / "DONE").stat().st_mtime)) if st == "done" else "--"
            L.append(f"| {n} | {role} | {LABEL[m]} | {status} | {ck} | {steps} | {best['step'] if best else '--'} | "
                     f"{fin} | {fmt(v0)} -> {fmt(vb)} | {te} |")
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / ".CHECKPOINTS.md.tmp"
    tmp.write_text("\n".join(L) + "\n")
    tmp.replace(OUT / "CHECKPOINTS.md")
    print("wrote", OUT / "CHECKPOINTS.md")


# ── validation curves ─────────────────────────────────────────────────────────
ARM_LABEL = {("ariadne", ""): "10k (recipe)", ("ariadne", "_s30k"): "30k", ("sp", ""): "10k, lr 1e-4 (recipe)",
             ("sp", "_lr3e4"): "10k, lr 3e-4", ("sp", "_s30k"): "30k, lr 3e-4", ("sp", "_lr1e4_s30k"): "30k, lr 1e-4"}
def cmd_curves(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ds = a.datasets.split(",")
    tags = [t for t in a.tags.split(",")]
    fig, axs = plt.subplots(2, len(ds), figsize=(4.2 * len(ds), 6.4), squeeze=False)
    rows = []
    for j, n in enumerate(ds):
        for i, m in enumerate(MODELS):
            ax = axs[i, j]
            for t in tags:
                c = val_curve(run_dir(m, n, t))
                if not c:
                    continue
                s, v = zip(*c)
                lab = ARM_LABEL.get((m, t), t.lstrip("_") or "10k")
                ax.plot(s, v, marker=".", ms=3, lw=1, label=lab)
                bi = int(np.argmin(v[1:])) + 1 if len(v) > 1 else 0
                rows.append(dict(model=m, dataset=n, tag=lab, step0=v[0], best=v[bi], best_step=s[bi], last=v[-1],
                                 last_step=s[-1], steps=c))
            ax.set_title(f"{LABEL[m]}: {n}", fontsize=9)
            ax.set_xlabel("step", fontsize=8)
            ax.set_ylabel("val mean rel-L1 (%)", fontsize=8)
            ax.tick_params(labelsize=7)
            ax.legend(fontsize=7)
    fig.tight_layout()
    out = OUT / "pilot"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "val_curves.png", dpi=130)
    L = ["| model | dataset | schedule | val step 0 | best (step) | last | best / step 0 | best at 2k / best |",
         "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        c = dict(r["steps"])
        at2k = min(v for s, v in c.items() if 0 < s <= 2000) if any(0 < s <= 2000 for s in c) else None
        L.append(f"| {LABEL[r['model']]} | {r['dataset']} | {r['tag']} | {r['step0']:.3f} | {r['best']:.3f} "
                 f"({r['best_step']}) | {r['last']:.3f} | {r['best'] / r['step0']:.3f} | "
                 f"{(at2k / r['best']) if at2k else float('nan'):.3f} |")
    (out / "val_summary.md").write_text("\n".join(L) + "\n")
    (out / "val_curves.json").write_text(json.dumps(rows, indent=1))
    print("\n".join(L))
    print("wrote", out)


# ── report ────────────────────────────────────────────────────────────────────
def coord_bits(e, n_items, dim):
    """fp32 coordinate bits per point and item: grids 0 (implicit), fixed geometry once per dataset, else per item."""
    if e["kind"] == "grid":
        return 0.0, "implicit"
    if e.get("geometry") == "fixed":
        return dim * RAW / max(n_items, 1), f"fixed (once / {n_items:,} items)"
    return dim * RAW, f"per item ({e.get('geometry')})"


def collect(reg, LS):
    R = {}
    for typ in TYPES:
        for n in LS.ORDER[typ]:
            e = reg[n]
            q = jload(PRE["ariadne"] / f"{n}.json")
            if q is None:
                raise SystemExit(f"{n}: no pre-trained Ariadne evaluation in {PRE['ariadne']}")
            N, T, F = q["points_per_item"]["mean"], q["tokens_per_field"]["mean"], len(q["fields"])
            nit, dim = q["eval_set"]["n_items"], int(e.get("dim") or 3)
            c, ckind = coord_bits(e, nit, dim)
            r = dict(dataset=n, name=LS.NAMES.get(n, n), type=typ, role=e["role"], points=N, tokens=T, fields=F,
                     n_test=nit, dim=dim, coord_bits=c, coord_kind=ckind, static_fields=list(e.get("static_fields") or []))
            r["bpp"] = BITS * T / N
            if abs(r["bpp"] - q["bits_per_point"]) > 1e-6 * r["bpp"]:
                raise SystemExit(f"{n}: bits per point {r['bpp']} != the evaluation's {q['bits_per_point']}")
            r["ratio_a"] = RAW / r["bpp"]
            r["saved_a"] = 100 * (1 - r["bpp"] / RAW)
            r["bpp_b"] = (r["bpp"] * F + c) / F
            r["ratio_b"] = (RAW * F + c) / (r["bpp"] * F + c)
            r["saved_b"] = 100 * (1 - (r["bpp"] * F + c) / (RAW * F + c))
            r["err"], r["H"], r["ft"] = {}, {}, {}
            for m in MODELS:
                for k, src in (("pre", PRE[m]), ("ft", FT[m])):
                    js = jload(src / f"{n}.json")
                    key = f"{m}_{k}"
                    if js is None:
                        r["err"][key] = None
                        r["H"][key] = None
                        continue
                    if k == "ft":            # the fine-tuned eval must be of this dataset's run, its best checkpoint
                        want = str((run_dir(m, n) / "ckpt_best.pt").resolve())
                        if js["checkpoint"]["path"] != want:
                            raise SystemExit(f"{n}: {src / (n + '.json')} evaluated {js['checkpoint']['path']}, not {want}")
                    if (js["eval_set"]["n_items"] != nit or abs(js["tokens_per_field"]["mean"] - T) > 0.5
                            or abs(js["points_per_item"]["mean"] - N) > 0.5):
                        raise SystemExit(f"{n}: {src} evaluated other items / tokens than Ariadne's pre-trained eval")
                    cb = js["codebook_usage"]
                    r["err"][key] = dict(headline=headline(js, typ), mean=js["mean_relL1"], pooled=js["pooled_relL1"],
                                         per_field=js["per_field_relL1"], mean_relL2=js.get("mean_relL2"))
                    h = cb["morph_bits"] + cb["amp_bits"]
                    r["H"][key] = dict(token_bits=h, morph_bits=cb["morph_bits"], amp_bits=cb["amp_bits"],
                                       bpp=h * T / N, ratio_a=RAW / (h * T / N),
                                       ratio_b=(RAW * F + c) / (h * T / N * F + c),
                                       morph_codes=cb["morph_codes_used"], amp_codes=cb["amp_codes_used"])
            for m in MODELS:
                d = run_dir(m, n)
                best, done, cfg = jload(d / "best.json"), jload(d / "DONE"), jload(d / "config.json")
                cur = val_curve(d)
                r["ft"][m] = dict(dir=str(d), best_step=best["step"] if best else None,
                                  val0=dict(cur).get(0), val_best=best["score"] if best else None,
                                  wall_s=done["wall_s"] if done else None,
                                  steps=cfg["finetune"]["steps"] if cfg else None,
                                  split=cfg["finetune"]["split"] if cfg else None)
            R[n] = r
    return R


def ratios(R, sel, num, den, key):
    out = []
    for n in sel:
        a_, b_ = R[n]["err"].get(num), R[n]["err"].get(den)
        if a_ and b_:
            out.append(a_[key] / b_[key])
    return out


def cmd_report(a):
    from ariadne.joint.registry import load_registry
    reg = load_registry()
    LS = load_module("latent_settings_figure", HERE / "latent_settings_figure.py")
    R = collect(reg, LS)
    names = [n for t in TYPES for n in LS.ORDER[t]]
    star = lambda n: R[n]["name"].replace("--", "\u2013") + ("*" if R[n]["role"] == "heldout" else "")   # noqa: E731
    tstar = lambda n: R[n]["name"] + ("$^{*}$" if R[n]["role"] == "heldout" else "")               # noqa: E731
    E = lambda n, k, f: (R[n]["err"].get(k) or {}).get(f)                                          # noqa: E731
    Hb = lambda n, k: (R[n]["H"].get(k) or {}).get("bpp")                                          # noqa: E731

    # ── markdown: one wide table ──────────────────────────────────────────────
    L = ["| dataset | type | points / item | tokens / field | coord. bits / pt | bits / pt / field, nominal | "
         "bits / pt / field, entropy-coded (Ariadne pre / ft, SP pre / ft) | ratio (a) | saved (a) % | ratio (b) | "
         "saved (b) % | Ariadne pre | Ariadne ft | SP pre | SP ft |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n in names:
        r = R[n]
        hb = " / ".join(fmt(Hb(n, k), 2) for k in ("ariadne_pre", "ariadne_ft", "sp_pre", "sp_ft"))
        errs = " | ".join(f"{fmt(E(n, k, 'headline'))} ({fmt(E(n, k, 'mean'))})"
                          for k in ("ariadne_pre", "ariadne_ft", "sp_pre", "sp_ft"))
        L.append(f"| {star(n)} | {r['type']} | {r['points']:,.0f} | {r['tokens']:,.0f} | {fmt(r['coord_bits'], 2)} | "
                 f"{r['bpp']:.3f} | {hb} | {r['ratio_a']:.1f} | {r['saved_a']:.1f} | {r['ratio_b']:.2f} | "
                 f"{r['saved_b']:.1f} | {errs} |")
    hdr = ["# Compression table: per dataset", "",
           "Errors: relative L1 (%) on the full test split, headline (mean over fields in parentheses; the headline is "
           "pooled over the fields on 3D grids, the mean elsewhere). pre = the general checkpoint, ft = fine-tuned on the "
           "dataset (`ckpt_best.pt`). * held out from pre-training (fine-tuned on 3/4 of its calib members). Rates per "
           "point and field (raw fp32 = 32 bits); (a) fields only, (b) fields + raw fp32 coordinates (counted once for a "
           "fixed geometry, none on grids). Ratios and savings use the nominal 23-bit tokens; entropy-coded rates per "
           "model in their own column.", ""]
    (OUT / "table.md").write_text("\n".join(hdr + L) + "\n")

    # ── compression only (md + tex) ───────────────────────────────────────────
    Lc = ["| dataset | points / item | tokens / field | coord. bits / pt | nominal bits / pt / field | ratio (a) | "
          "saved (a) % | bits / pt / field (b) | ratio (b) | saved (b) % | entropy-coded bits / pt / field: Ariadne "
          "pre | Ariadne ft | SP pre | SP ft | entropy-coded ratio (a), Ariadne ft |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    T = [r"\begin{tabular}{@{}lrrrrrrrrrrrr@{}}", r"\toprule",
         r" & & & & \multicolumn{3}{c}{fields only} & \multicolumn{2}{c}{+ coordinates} & "
         r"\multicolumn{4}{c}{entropy-coded bits / point / field} \\",
         r"\cmidrule(lr){5-7}\cmidrule(lr){8-9}\cmidrule(l){10-13}",
         r"dataset & points & tokens & coord. & bits & ratio & saved & ratio & saved & \multicolumn{2}{c}{Ariadne} & "
         r"\multicolumn{2}{c}{SP} \\",
         r" & / item & / field & bits / pt & / pt / field & & (\%) & & (\%) & pre & ft & pre & ft \\", r"\midrule"]
    for typ in TYPES:
        T.append(r"\multicolumn{13}{@{}l}{\emph{" + TYPE_TEX[typ] + r"}} \\")
        for n in LS.ORDER[typ]:
            r = R[n]
            hbs = [Hb(n, k) for k in ("ariadne_pre", "ariadne_ft", "sp_pre", "sp_ft")]
            haf = (R[n]["H"].get("ariadne_ft") or {}).get("ratio_a")
            Lc.append(f"| {star(n)} | {r['points']:,.0f} | {r['tokens']:,.0f} | {fmt(r['coord_bits'], 2)} | "
                      f"{r['bpp']:.3f} | {r['ratio_a']:.1f} | {r['saved_a']:.1f} | {r['bpp_b']:.3f} | "
                      f"{r['ratio_b']:.2f} | {r['saved_b']:.1f} | " + " | ".join(fmt(x, 2) for x in hbs)
                      + f" | {fmt(haf, 1)} |")
            num = lambda x: f"{x:,.0f}".replace(",", "{,}")                                       # noqa: E731
            T.append(f"{tstar(n)} & {num(r['points'])} & {num(r['tokens'])} & {fmt(r['coord_bits'], 2)} & "
                     f"{r['bpp']:.2f} & {r['ratio_a']:.1f} & {r['saved_a']:.1f} & {r['ratio_b']:.2f} & "
                     f"{r['saved_b']:.1f} & " + " & ".join(fmt(x, 2) for x in hbs) + r" \\")
    T += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "table_compression.md").write_text("\n".join(Lc) + "\n")
    (OUT / "table_compression.tex").write_text("\n".join(T) + "\n")

    # ── errors only (md + tex) ────────────────────────────────────────────────
    KS = ("ariadne_pre", "ariadne_ft", "sp_pre", "sp_ft")
    Le = ["| dataset | Ariadne pre | Ariadne ft | SP pre | SP ft | Ariadne ft / pre | SP ft / pre | best step Ariadne, "
          "SP |", "|---|---|---|---|---|---|---|---|"]
    Te = [r"\begin{tabular}{@{}lrrrrrrrrrr@{}}", r"\toprule",
          r" & \multicolumn{4}{c}{headline relative $L^1$ error (\%)} & \multicolumn{4}{c}{mean over fields (\%)} & "
          r"\multicolumn{2}{c}{fine-tuned / pre-trained} \\",
          r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(l){10-11}",
          r" & \multicolumn{2}{c}{Ariadne} & \multicolumn{2}{c}{SP} & \multicolumn{2}{c}{Ariadne} & "
          r"\multicolumn{2}{c}{SP} & & \\",
          r"dataset & pre & ft & pre & ft & pre & ft & pre & ft & Ariadne & SP \\", r"\midrule"]
    for typ in TYPES:
        Te.append(r"\multicolumn{11}{@{}l}{\emph{" + TYPE_TEX[typ] + r"}} \\")
        for n in LS.ORDER[typ]:
            hl = [E(n, k, "headline") for k in KS]
            mn = [E(n, k, "mean") for k in KS]
            ra = hl[1] / hl[0] if hl[0] and hl[1] else None
            rs = hl[3] / hl[2] if hl[2] and hl[3] else None
            best = min(v for v in hl if v is not None)
            bf = lambda v: ("--" if v is None else (r"\textbf{" + fmt(v) + "}" if v == best else fmt(v)))   # noqa: E731
            Le.append(f"| {star(n)} | " + " | ".join(f"{fmt(h)} ({fmt(m_)})" for h, m_ in zip(hl, mn))
                      + f" | {fmt(ra, 3)} | {fmt(rs, 3)} | {R[n]['ft']['ariadne']['best_step'] or '--'}, "
                      f"{R[n]['ft']['sp']['best_step'] or '--'} |")
            Te.append(f"{tstar(n)} & " + " & ".join(bf(v) for v in hl) + " & " + " & ".join(fmt(v) for v in mn)
                      + f" & {fmt(ra, 2)} & {fmt(rs, 2)} \\\\")
    Te += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "table_errors.md").write_text("\n".join(["Headline relative L1 (%) (mean over fields).", ""] + Le) + "\n")
    (OUT / "table_errors.tex").write_text("\n".join(Te) + "\n")

    # ── the combined LaTeX table (compression + errors, compact) ─────────────
    Tc = [r"\begin{tabular}{@{}lrrrrrrrrrr@{}}", r"\toprule",
          r" & & & \multicolumn{2}{c}{fields} & \multicolumn{2}{c}{+ coord.} & \multicolumn{4}{c}{relative $L^1$ "
          r"error (\%), headline (mean over fields)} \\",
          r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(l){8-11}",
          r" & tokens & bits / pt & ratio & entropy- & ratio & saved & \multicolumn{2}{c}{Ariadne} & "
          r"\multicolumn{2}{c}{SP} \\",
          r"dataset & / field & / field & & coded & & (\%) & pre-trained & fine-tuned & pre-trained & fine-tuned \\",
          r"\midrule"]
    for typ in TYPES:
        Tc.append(r"\multicolumn{11}{@{}l}{\emph{" + TYPE_TEX[typ] + r"}} \\")
        for n in LS.ORDER[typ]:
            r = R[n]
            hl = [E(n, k, "headline") for k in KS]
            best = min(v for v in hl if v is not None)
            cell = lambda k, h: ("--" if h is None else (r"\textbf{" + fmt(h) + "}" if h == best else fmt(h))
                                 + f" ({fmt(E(n, k, 'mean'))})")                                       # noqa: E731
            har = (R[n]["H"].get("ariadne_pre") or {}).get("ratio_a")
            Tc.append(f"{tstar(n)} & " + f"{r['tokens']:,.0f}".replace(",", "{,}") + f" & {r['bpp']:.2f} & "
                      f"{r['ratio_a']:.1f} & {fmt(har, 1)} & {r['ratio_b']:.1f} & {r['saved_b']:.1f} & "
                      + " & ".join(cell(k, h) for k, h in zip(KS, hl)) + r" \\")
    Tc += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "table.tex").write_text("\n".join(Tc) + "\n")

    # ── per data type: geometric means of the ratios ─────────────────────────
    groups = [(TYPE_TEX[t], [n for n in names if R[n]["type"] == t]) for t in TYPES]
    groups += [("training datasets", [n for n in names if R[n]["role"] == "train"]),
               ("held-out datasets", [n for n in names if R[n]["role"] == "heldout"]), ("all", names)]
    PAIRS = (("Ariadne ft / pre", "ariadne_ft", "ariadne_pre"), ("SP ft / pre", "sp_ft", "sp_pre"),
             ("SP / Ariadne, pre", "sp_pre", "ariadne_pre"), ("SP / Ariadne, ft", "sp_ft", "ariadne_ft"))
    Lt = ["| group | datasets | " + " | ".join(f"{p[0]} (headline) | {p[0]} (mean)" for p in PAIRS) + " | "
          "Ariadne ft better than pre | SP ft better than pre | Ariadne ft better than SP ft |",
          "|---|---|" + "---|" * (2 * len(PAIRS)) + "---|---|---|"]
    Tt = [r"\begin{tabular}{@{}lrcccccc@{}}", r"\toprule",
          r" & & \multicolumn{4}{c}{fine-tuned / pre-trained} & \multicolumn{2}{c}{SP / Ariadne} \\",
          r"\cmidrule(lr){3-6}\cmidrule(l){7-8}",
          r" & & \multicolumn{2}{c}{Ariadne} & \multicolumn{2}{c}{SP} & \multicolumn{2}{c}{fine-tuned} \\",
          r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(l){7-8}",
          r"data type & datasets & headline & mean & headline & mean & headline & mean \\", r"\midrule"]
    SHORT = {"2D meshes and point clouds": "2D meshes", "3D volume point clouds": "3D volumes"}
    TS = {}
    for g, sel in groups:
        cells, tcells = [], []
        for _, num_, den_ in PAIRS:
            for key in ("headline", "mean"):
                v = ratios(R, sel, num_, den_, key)
                cells.append(f"{gmean(v):.3f} ({min(v):.2f}-{max(v):.2f}, n={len(v)})" if v else "--")
                TS.setdefault(g, {})[f"{num_}/{den_}/{key}"] = dict(gmean=gmean(v), n=len(v),
                                                                     min=min(v) if v else None, max=max(v) if v else None)
                if (num_, den_) != ("sp_pre", "ariadne_pre"):
                    tcells.append(f"{gmean(v):.2f}" if v else "--")
        wins = [ratios(R, sel, k1, k2, "headline") for k1, k2 in (("ariadne_ft", "ariadne_pre"), ("sp_ft", "sp_pre"),
                                                                    ("sp_ft", "ariadne_ft"))]
        wtxt = [f"{sum(x < 1 for x in wins[0])}/{len(wins[0])}", f"{sum(x < 1 for x in wins[1])}/{len(wins[1])}",
                f"{sum(x > 1 for x in wins[2])}/{len(wins[2])}"]
        Lt.append(f"| {g} | {len(sel)} | " + " | ".join(cells) + " | " + " | ".join(wtxt) + " |")
        if g == "training datasets":
            Tt.append(r"\midrule")
        Tt.append(f"{SHORT.get(g, g)} & {len(sel)} & " + " & ".join(tcells) + r" \\")
    Tt += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "table_types.md").write_text("\n".join(["Geometric means of the error ratios (range, number of datasets with "
                                                    "both evaluations).", ""] + Lt) + "\n")
    (OUT / "table_types.tex").write_text("\n".join(Tt) + "\n")

    # ── fine-tune diagnostics: the validation transient of the codebook re-seeding, restarts, codes used ───────
    Ld = ["| dataset | model | val step 0 | max val / step 0 in the first 2k steps | best val (step) | best / step 0 | "
          "VQ restarts during the fine-tune | morph codes used on val, step 0 -> best | test headline ft / pre |",
          "|---|---|---|---|---|---|---|---|---|"]
    DG = {}
    for n in names:
        for m in MODELS:
            d = run_dir(m, n)
            recs = [json.loads(x) for x in (d / "metrics.jsonl").read_text().splitlines() if x.strip()] \
                if (d / "metrics.jsonl").exists() else []
            val = {}
            for x in recs:
                if x.get("kind") == "val":
                    val[int(x["step"])] = x
            tr = [x for x in recs if x.get("kind") == "train" and x.get("vq_restarts") is not None]
            if not val or 0 not in val:
                continue
            best = jload(d / "best.json")
            v0 = val[0]["score"]
            early = max([v["score"] for s_, v in val.items() if 0 < s_ <= 2000] or [float("nan")])
            rs = (tr[-1]["vq_restarts"] - tr[0]["vq_restarts"]) if tr else None
            cu0 = val[0]["per_type"].get("morph_codes_used")
            cub = val.get(best["step"], {}).get("per_type", {}).get("morph_codes_used") if best else None
            rt = ratios(R, [n], f"{m}_ft", f"{m}_pre", "headline")
            DG[f"{m}/{n}"] = dict(val0=v0, early_max_ratio=early / v0, best=best["score"] if best else None,
                                  best_step=best["step"] if best else None, restarts=rs, codes0=cu0, codes_best=cub,
                                  test_ratio=rt[0] if rt else None)
            Ld.append(f"| {star(n)} | {LABEL[m]} | {v0:.3f} | {early / v0:.2f} | "
                      + (f"{best['score']:.3f} ({best['step']}) | {best['score'] / v0:.3f}" if best else "-- | --")
                      + f" | {rs if rs is not None else '--'} | {cu0} -> {cub} | {fmt(rt[0], 3) if rt else '--'} |")
    (OUT / "table_finetune_diag.md").write_text("\n".join(
        ["Fine-tune diagnostics (validation: mean over fields of the rel-L1 on 32 fixed windows; restarts = dead-code "
         "re-seeds of the cosine VQ during the fine-tune).", ""] + Ld) + "\n")

    summary = dict(created=time.strftime("%Y-%m-%dT%H:%M:%S"), rows=R, type_ratios=TS, finetune_diag=DG,
                   sources=dict(pre={k: str(v) for k, v in PRE.items()}, ft={k: str(v) for k, v in FT.items()}))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print("\n".join(Lt))
    print("wrote", OUT)


def sacct_hours(ids):
    """{job id: (elapsed hours, state, node)} of finished / running jobs (one GPU each)."""
    out = {}
    if not ids:
        return out
    r = subprocess.run(["sacct", "-n", "-P", "-X", "-j", ",".join(ids), "--format=JobID,ElapsedRaw,State,NodeList"],
                       capture_output=True, text=True, timeout=120)
    for line in r.stdout.splitlines():
        p = line.split("|")
        if len(p) >= 4:
            out[p[0]] = (int(p[1] or 0) / 3600.0, p[2], p[3])
    return out


def cmd_cost(a):
    """GPU-hours of every job in JOBS.md (sacct elapsed x 1 GPU). A training job is a recipe job when it trained the run
    now in a recipe dir (AE/ft_<model>_<dataset>/config.json job_id), whatever tag it was submitted under (pilot arms
    renamed into the recipe); every other training job is a pilot arm; tags ev_* are evaluation-only jobs."""
    from ariadne.joint.registry import load_registry
    names = load_registry().names("all")
    recipe = {}
    for m in MODELS:
        for n in names:
            cfg = jload(run_dir(m, n) / "config.json")
            if cfg and cfg.get("job_id"):
                recipe[str(cfg["job_id"])] = (m, n)
    rows = []
    for line in (SCRATCH / "compression_finetune" / "JOBS.md").read_text().splitlines():
        p = [x.strip() for x in line.split("|")]
        if len(p) > 6 and p[1] and p[1][0].isdigit():
            for jg in p[1].split():
                jid, gpu = jg.split(":")
                rows.append(dict(job=jid, gpu=gpu, model=p[2], dataset=p[3], steps=p[4], tag=p[5]))
    H = sacct_hours([r["job"] for r in rows])
    tot = {}
    for r in rows:
        h, st, node = H.get(r["job"], (0.0, "?", "?"))
        r.update(hours=h, state=st, node=node)
        kind = ("evaluation" if r["tag"].startswith("ev_") else
                "recipe (fine-tune + test eval)" if r["job"] in recipe else "pilot arms")
        k = f"{kind}, {LABEL.get(r['model'], r['model'])}"
        tot[k] = tot.get(k, 0.0) + h
        r["kind"] = kind
    sj = SCRATCH / "compression_finetune" / "smoke" / "JOBS.txt"
    smoke = sacct_hours([x.split()[0] for x in sj.read_text().splitlines() if x.strip()]) if sj.exists() else {}
    tot["smoke tests"] = sum(v[0] for v in smoke.values())
    L = ["| part | GPU-hours |", "|---|---|"] + [f"| {k} | {v:.1f} |" for k, v in sorted(tot.items())]
    L += [f"| **total** | **{sum(tot.values()):.1f}** |", "",
          "| tag | kind | job | GPU | node | state | hours |", "|---|---|---|---|---|---|---|"]
    L += [f"| {r['tag']} | {r['kind']} | {r['job']} | {r['gpu']} | {r['node']} | {r['state']} | {r['hours']:.2f} |"
          for r in rows]
    (OUT / "cost.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:len(tot) + 3]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("checkpoints")
    sub.add_parser("cost")
    c = sub.add_parser("curves")
    c.add_argument("--datasets", default="drivaerml_surf,well_mhd64,riemann2d")
    c.add_argument("--tags", default=",_s30k,_lr3e4,_lr1e4_s30k",
                   help="run-dir suffixes to overlay ('' = the recipe's run); missing dirs are skipped")
    sub.add_parser("report")
    a = ap.parse_args()
    dict(checkpoints=cmd_checkpoints, curves=cmd_curves, report=cmd_report, cost=cmd_cost)[a.cmd](a)


if __name__ == "__main__":
    main()
