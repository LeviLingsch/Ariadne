#!/usr/bin/env python
"""Ariadne (the unified any-geometry tokenizer) reconstruction overview, with the CNN (conv Phaedra) tokenizers where a
grid exists: per-dataset figures on the training datasets and on out-of-distribution datasets, a summary bar chart, and
every number shown in one JSON.

Phases
  compute   (GPU job) per dataset: Ariadne through scripts/joint/eval_joint.py (Evaluator / evaluate_set: whole-item exact
            encode / decode, manifest normalisation + the checkpoint's recorded transforms, held-out datasets via calib
            stats, rel-L1 in physical units after the exact inverse) on --summary-items evenly spaced test items (the
            eval_joint.py --max-items rule), and the CNN baseline on the SAME items and the same points. A keep-hook keeps
            the reconstructed values of one render item. -> <cache>/<dataset>.json + <dataset>_render.npz, one dataset at
            a time; datasets already in the cache are skipped (resumable) unless --force.
  plot      (CPU; login node is fine) <cache> -> <out>/ariadne_train.png, ariadne_ood.png, ariadne_summary.png,
            ariadne_numbers.json
  all       compute, then plot

CNN baselines (loaded with the existing helpers, never edited)
  grid2d 128^2   native 2D Phaedra AE_FSQ_4x4 (scripts/phaedra2d_baseline.py: load_phaedra2d / reconstruct2d / normalise /
                 denormalise; CRP_STATS_TOKENIZE on riemann2d, the dataset's manifest stats elsewhere). In-distribution iff
                 the dataset's source is in Phaedra/configs/data_pretraining.yaml (checked at run time), else zero-shot.
  grid3d 64^3    conv 2x fine-tuned on IEU shear (scripts/eval_patch_gnn_ae.py load_conv / conv_recon, quantized path),
                 per-field manifest stats (= the conv data config's + 1e-6 on shear). In-distribution iff the source is
                 the conv's training data (data_3d_ieu_shear.yaml), else zero-shot.
  grid3d 32^3    conv tg16 (17.61 bits/token: NOT bit-matched with Ariadne's 23.08).
  mesh2d         the grid route: points -> 128^2 grid -> native 2D Phaedra -> back to the points
                 (phaedra2d_baseline.pointcloud_baseline), manifest stats; 1,024 tokens per field.
  surface3d, volume3d   no conv tokenizer applies ("no CNN baseline").

Rerun for another checkpoint (e.g. the full model: 19 training datasets, 5 held out):
  SNAP=$(bash scripts/joint/snapshot_code.sh ariadne_fig_full)
  SNAP=$SNAP CKPT=$AE/Ariadne_v1/ckpt_final.pt TRAIN=role:train OOD_PLANNED= OOD_HELDOUT=role:heldout \\
      LABEL="Ariadne (full model)" OUT=renders/ariadne_overview_full sbatch --export=ALL scripts/joint/ariadne_figures.sbatch
  (see ariadne_figures.sbatch for every variable). Re-plot from the cache only:
  python scripts/joint/ariadne_figures.py plot --cache <cache> --out <out> [--fields ds=field,...]
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent                      # scripts/joint (of the snapshot when run from one)
REPO = HERE.parents[1]
LIVE_REPO = Path(os.environ.get("ARIADNE_LIVE", "."))
SCRATCH = Path(os.environ.get("SCRATCH", "/path/to/scratch"))
RESERVED = [(LIVE_REPO / "renders" / "joint_eval").resolve(), (REPO / "renders" / "joint_eval").resolve()]
SCHEMA = "ariadne-figures-v1"

# ── CNN baselines ────────────────────────────────────────────────────────────────────────────────────────────────────
PHAEDRA2D_DATA = Path("/path/to/home/Phaedra/Phaedra/configs/data_pretraining.yaml")
CONV3D = {
    "conv2x": dict(name="conv Phaedra 2x (IEU shear)", grid=64,
                   config="ariadne/configs/model_ae_phaedra_3d_2x_ieushear.yaml",
                   ckpt="/path/to/home/ariadne/AE/Phaedra_IEUShear_2x/checkpoints/"
                        "ariadne_IEUShear_2x_79750",
                   data="ariadne/configs/data_3d_ieu_shear.yaml",
                   base_data="ariadne/configs/data_3d_curved_riemann.yaml"),   # its pre-fine-tuning base (Phaedra_2x)
    "tg16": dict(name="conv Phaedra tg16 (Taylor-Green)", grid=32,
                 config="ariadne/configs/model_ae_phaedra_3d_tg_16cubed.yaml",
                 ckpt="/path/to/home/ariadne/AE/Phaedra_TG_16cubed/checkpoints/"
                      "ariadne_TG_16cubed_79750",
                 data="ariadne/configs/data_3d_taylorgreen.yaml", base_data=None),
}
P2D_NAME = "native 2D Phaedra AE_FSQ_4x4"
P2D_BITS = math.log2(8640) + math.log2(1024)                # [5,4,4,3,3,3,2,2] x 1024 (phaedra2d_baseline docstring)

# ── presentation defaults (every one overridable on the command line) ────────────────────────────────────────────────
DESC = {"riemann2d": "CEU RiemannCurved", "ieu2d_gauss": "IEU Gauss", "awa2d_layer": "AWA Layer",
        "ot2_mhd2d": "Orszag-Tang MHD", "alc2d_sin": "ALC Sin", "shear3d": "IEU cylindrical shear",
        "tg3d": "IEU Taylor-Green", "curvedriemann3d": "CEU curved Riemann 3D", "ewa3d_seismic": "EWA seismic",
        "well_mhd64": "The Well MHD", "cone2d": "CEU Cone (adaptive mesh)", "naca2412": "CEU NACA 2412",
        "seq2d_squarecloud": "SEQ square cloud", "awa2d_csin": "AWA C-Sin", "hea2d_lsin": "heat L-Sin (L-shaped domain)",
        "nasa_crm": "NASA CRM aircraft", "drivaernet": "DrivAerNet++ car", "superwing": "SuperWing",
        "shift_crash": "SHIFT crash", "shift_pump": "SHIFT pump", "team7_cc": "TEAM 7 eddy currents",
        "team13_cc": "TEAM 13", "waverider": "waverider", "team24": "TEAM 24 rotating machine"}
DEFAULT_FIELD = {"riemann2d": "rho", "ieu2d_gauss": "u", "awa2d_layer": "u", "ot2_mhd2d": "rho", "alc2d_sin": "u",
                 "shear3d": "u", "tg3d": "u", "curvedriemann3d": "rho", "ewa3d_seismic": "velocity_Z",
                 "well_mhd64": "density", "cone2d": "rho", "naca2412": "pressure", "seq2d_squarecloud": "u_x",
                 "awa2d_csin": "u", "hea2d_lsin": "u", "nasa_crm": "PressureCoefficient", "drivaernet": "pressure",
                 "superwing": "Cp", "shift_crash": "stress_vm", "shift_pump": "pressure", "team7_cc": "B_real_z",
                 "team13_cc": "B_real_z", "waverider": "Pressure", "team24": "B_x"}
MESH_WINDOW = {"cone2d": (-1.5, 6.5, -3.0, 3.0), "naca2412": (-0.35, 1.35, -0.62, 0.62)}
SURFACE_VIEW = {"nasa_crm": "xy", "shift_pump": "xy"}          # default: iso
SLAB_AXIS = {}                                                # default: 2 (z)
TYPE_LABEL = {"grid2d": "2D grid", "grid3d": "3D grid", "mesh2d": "2D mesh", "surface3d": "3D surface",
              "volume3d": "3D volume point cloud"}
CAT_LABEL = {"train": "in this checkpoint's training mixture",
             "ood_planned": "OOD for this checkpoint; (i) in the full model's planned training set",
             "ood_heldout": "OOD; (ii) held out from everything"}
CONE_BODY = np.array([[-0.5, 0.0], [0.5, 0.5], [0.5, -0.5]])  # eval_cone_patch_sweep.in_cone_body / render_cone_grid_proj.


def log(msg):
    print(f"[ariadne {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_module(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def sha16(path, block=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()[:16]


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    tmp.replace(path)


def parse_map(text):
    out = {}
    for tok in (text or "").split(","):
        if tok.strip():
            k, v = tok.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def check_not_reserved(*paths):
    for p in paths:
        r = Path(p).resolve()
        for res in RESERVED:
            if r == res or res in r.parents:
                raise SystemExit(f"refusing to write into {r}: renders/joint_eval is reserved for the final model's eval")


def evenly_spaced(n_all, k):
    """eval_joint.py --max-items rule."""
    if k and k < n_all:
        return np.unique(np.linspace(0, n_all - 1, k).round().astype(int)).tolist()
    return list(range(n_all))


def pooled(err, tot, fields):
    per = {f: 100.0 * err[f] / tot[f] for f in fields if tot.get(f, 0) > 0}
    dyn = [f for f in fields if f in per]
    mean = float(np.mean([per[f] for f in dyn])) if dyn else None
    pool = 100.0 * sum(err[f] for f in dyn) / max(sum(tot[f] for f in dyn), 1e-300) if dyn else None
    return dict(per_field=per, mean=mean, pooled=pool)


# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════════════
# compute
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════════════
class KeepRecorder(list):
    """eval_joint's `keep` hook: per (item, field) error sums for EVERY item (the Acc.add formula), and the arrays of the
    render items only (so the pooled pass needs no second run)."""

    def __init__(self, render_items):
        super().__init__()
        self.render = set(int(i) for i in render_items)
        self.sums = {}                     # item -> field -> (err, tot)
        self.static = {}
        self.arrays = {}                   # (item, field) -> dict(pred, true, gidx, leaf)
        self.meta = {}

    def append(self, d):
        i, f = int(d["item"]), d["field"]
        e = float(np.abs(d["pred"] - d["true"]).sum())
        t = float(np.abs(d["true"]).sum())
        (self.static if d["static"] else self.sums).setdefault(i, {})[f] = (e, t)
        self.meta[i] = dict(member=int(d["member"]), time=int(d["time"]))
        if i in self.render and not d["static"]:
            self.arrays[(i, f)] = dict(pred=np.asarray(d["pred"], np.float64), true=np.asarray(d["true"], np.float64),
                                       gidx=np.asarray(d["gidx"], np.int64), leaf=np.asarray(d["leaf"], np.int64))


def phaedra2d_train_sources():
    """Dataset names native 2D Phaedra was trained on (its data_pretraining.yaml), e.g. CEU_2D_RiemannCurvedLowRes."""
    import yaml
    d = yaml.safe_load(PHAEDRA2D_DATA.read_text())
    return sorted({str(x["name"]) for x in d["datasets"]})


def conv_meta(key):
    from omegaconf import OmegaConf
    c = CONV3D[key]
    cfg = OmegaConf.load(str(REPO / c["config"]))
    vae, fsq, ct = (cfg.tokenizer_hyperparameters.vae_hyperparameters, cfg.tokenizer_hyperparameters.fsq_hyperparameters,
                    cfg.tokenizer_hyperparameters.ct_hyperparameters)
    down = int(np.prod([int(x) for x in vae.down_factors]))
    bits = math.log2(math.prod(int(x) for x in fsq.fsq_L)) + math.log2(int(ct.continuous_L))
    tok = (int(vae.input_d) // down) ** 3
    data = OmegaConf.load(str(REPO / c["data"]))
    base = str(OmegaConf.load(str(REPO / c["base_data"])).path) if c.get("base_data") else None
    return dict(bits=bits, tokens=tok, data_path=str(data.path), base_data_path=base, fsq_L=list(fsq.fsq_L),
                amp_L=int(ct.continuous_L), input=int(vae.input_d))


BIT_TOL = 0.1      # bits per token: Ariadne and a CNN count as bit-matched within this


def cnn_spec(name, entry, ds, ariadne_bits, p2d_sources):
    """-> dict describing the CNN baseline of a dataset (kind None: no baseline, with the reason)."""
    typ = entry["type"]
    src = str(entry.get("source", ""))
    stem = Path(src).stem
    if typ == "grid2d" and tuple(ds.grid_shape) == (128, 128):
        indist = stem in p2d_sources
        return dict(kind="p2d_grid", name=P2D_NAME, tokens_per_field=1024, bits_per_token=P2D_BITS,
                    status="in-distribution" if indist else "zero-shot",
                    status_detail=(f"native 2D Phaedra was trained on {stem}" if indist else
                                   f"{stem} is not in native 2D Phaedra's training data (data_pretraining.yaml)"),
                    normalisation=("CRP_STATS_TOKENIZE (phaedra2d_baseline; = the manifest reference stats)"
                                   if name == "riemann2d" else
                                   "z-score with the dataset's manifest statistics (" +
                                   ("= native Phaedra's own training stats" if ds.manifest.get("norm_source", {}) and
                                    all(v == "reference" for v in ds.manifest["norm_source"].values()) else
                                    f"{ds.manifest.get('stats_split')} split") + ")"),
                    bit_matched=abs(P2D_BITS - ariadne_bits) < BIT_TOL)
    if typ == "grid3d" and len(set(ds.grid_shape)) == 1 and int(ds.grid_shape[0]) in (64, 32):
        key = "conv2x" if int(ds.grid_shape[0]) == 64 else "tg16"
        m = conv_meta(key)
        indist = Path(m["data_path"]).resolve() == Path(src).resolve()
        if indist:
            st, det = "in-distribution", f"trained on {stem}"
        elif m["base_data_path"] and Path(m["base_data_path"]).resolve() == Path(src).resolve():
            st, det = "zero-shot (base model's pretraining data)", (f"fine-tuned on {Path(m['data_path']).stem}; its "
                                                                     f"base was pretrained on {stem}")
        else:
            st, det = "zero-shot", f"trained on {Path(m['data_path']).stem} only"
        bm = abs(m["bits"] - ariadne_bits) < BIT_TOL
        if not bm:
            st += f", NOT bit-matched ({m['bits']:.2f} vs {ariadne_bits:.2f} bits/token)"
        return dict(kind="conv3d", key=key, name=CONV3D[key]["name"], tokens_per_field=m["tokens"],
                    bits_per_token=m["bits"], status=st, status_detail=det, bit_matched=bm,
                    normalisation=("per field (x - c) / s with the dataset's manifest stats (" +
                                   ("= the conv data config's mean / std + 1e-6" if indist else
                                    f"{ds.manifest.get('stats_split')} split") + ")"),
                    config=CONV3D[key]["config"], ckpt=CONV3D[key]["ckpt"], fsq_L=m["fsq_L"], amp_L=m["amp_L"])
    if typ == "mesh2d":
        return dict(kind="p2d_route", name=f"grid route: {P2D_NAME}", tokens_per_field=1024, bits_per_token=P2D_BITS,
                    status="zero-shot (grid route)", bit_matched=abs(P2D_BITS - ariadne_bits) < BIT_TOL,
                    status_detail="points -> 128^2 grid over the bounding box (linear, nearest fill) -> native 2D "
                                  "Phaedra -> linear back to the points (phaedra2d_baseline.pointcloud_baseline); "
                                  "native Phaedra never saw meshes",
                    normalisation=f"z-score with the dataset's manifest statistics ({ds.manifest.get('stats_split')} "
                                  "split)")
    why = {"surface3d": "3D surface:\nno conv tokenizer applies",
           "volume3d": "3D volume point cloud:\nno conv tokenizer applies"}.get(
        typ, f"{typ} {ds.grid_shape}:\nno matching conv tokenizer")
    return dict(kind=None, name=None, reason=why)


class CNNRunner:
    def __init__(self, dev):
        self.dev = dev
        self._p2d = None
        self._conv = {}
        self.P2D = load_module("phaedra2d_baseline", REPO / "scripts" / "phaedra2d_baseline.py")
        self.EPG = None

    def p2d(self):
        if self._p2d is None:
            t0 = time.time()
            self._p2d = self.P2D.load_phaedra2d(self.dev)
            log(f"loaded {P2D_NAME} in {time.time() - t0:.0f}s: {self._p2d.load_info}")
        return self._p2d

    def conv(self, key):
        if key not in self._conv:
            if self.EPG is None:
                self.EPG = load_module("eval_patch_gnn_ae", REPO / "scripts" / "eval_patch_gnn_ae.py")
            t0 = time.time()
            c = CONV3D[key]
            self._conv[key] = self.EPG.load_conv(str(REPO / c["config"]), c["ckpt"], self.dev)
            log(f"loaded {c['name']} in {time.time() - t0:.0f}s")
        return self._conv[key]

    def item(self, spec, ds, i, name):
        """-> (sums {field: (err, tot)}, recon {field: array like the truth}, truth {field: array}) on all points / cells
        of item i."""
        it = ds.item("test", i)
        x, valid = it["values"], np.asarray(it["valid"], bool)
        fields = [f for k, f in enumerate(ds.fields) if valid[k]]
        fi = [k for k in range(len(ds.fields)) if valid[k]]
        rec = {}
        if spec["kind"] == "p2d_grid":
            P = self.P2D
            st = {f: (P.CRP_STATS_TOKENIZE[f] if name == "riemann2d" else tuple(ds.norm[f])) for f in fields}
            xn = np.stack([P.normalise(np.asarray(x[k], np.float64), st[f]) for k, f in zip(fi, fields)]).astype(np.float32)
            R = P.reconstruct2d(self.p2d(), xn, quantized=True)
            for j, f in enumerate(fields):
                rec[f] = P.denormalise(np.asarray(R[j], np.float64), st[f])
        elif spec["kind"] == "conv3d":
            task, model = self.conv(spec["key"])
            for k, f in zip(fi, fields):
                c, s = (float(v) for v in ds.norm[f])
                vn = ((np.asarray(x[k], np.float64) - c) / s).astype(np.float32)
                rn = self.EPG.conv_recon(task, model, vn, self.dev, continuous=False)
                rec[f] = np.asarray(rn, np.float64) * s + c
        elif spec["kind"] == "p2d_route":
            pts = np.asarray(ds.geometry("test", i).points, np.float64)
            st = (np.array([ds.norm[f][0] for f in fields], np.float64), np.array([ds.norm[f][1] for f in fields]))
            R = self.P2D.pointcloud_baseline(pts, np.asarray(x[:, fi], np.float64), self.p2d(), st)
            for j, f in enumerate(fields):
                rec[f] = np.asarray(R[:, j], np.float64)
        sums, truth = {}, {}
        for k, f in zip(fi, fields):
            xt = np.asarray(x[k] if ds.kind == "grid" else x[:, k], np.float64)
            sums[f] = (float(np.abs(rec[f] - xt).sum()), float(np.abs(xt).sum()))
            truth[f] = xt
        return sums, rec, truth


def default_render_item(ds, items):
    """Model-independent choice (the same item for every checkpoint): the middle of the summary items whose time is at
    least the median time of the split (developed flow, never the initial condition), or the middle item."""
    _, tim = ds.meta("test")
    ut = np.unique(tim)
    cand = list(items)
    if len(ut) > 1:
        tmed = float(np.median(ut))
        c2 = [i for i in items if tim[i] >= tmed]
        cand = c2 or cand
    return int(cand[len(cand) // 2])


def body_polygon(name, entry, tag):
    """Solid body of a 2D mesh item (masked in the renders), or None."""
    if name == "cone2d":
        return CONE_BODY.copy()
    if name == "naca2412":
        import h5py
        p = Path(entry["source"]) / f"{tag}.h5"
        try:
            with h5py.File(p, "r") as f:
                return np.stack([f["geometry/surface_points_x"][:], f["geometry/surface_points_y"][:]], 1).astype(np.float64)
        except Exception as ex:                                  # noqa: BLE001
            log(f"   naca body polygon unavailable ({type(ex).__name__}: {ex}); edge-length mask only")
    return None


def compute_dataset(name, category, ctx):
    a = ctx["args"]
    cache = Path(a.cache)
    jpath, npath = cache / f"{name}.json", cache / f"{name}_render.npz"
    if jpath.exists() and npath.exists() and not a.force:
        log(f"{name}: cached ({jpath}), skipping")
        return
    EJ, reg, cfg, ev = ctx["EJ"], ctx["reg"], ctx["cfg"], ctx["ev"]
    from ariadne.joint.format import JointDataset
    from ariadne.joint.pou_cache import PouCache
    from ariadne.joint.transforms import FieldCodec
    t0 = time.time()
    e = reg[name]
    typ = e["type"]
    ds = JointDataset(name, root=ctx["root"])
    codec = (FieldCodec.from_record(cfg["transforms"][name]) if name in cfg.get("transforms", {})
             else FieldCodec.from_dataset(ds))
    pou = PouCache(ds, overlap=EJ.OVERLAP, strict=True) if ds.kind == "points" else None
    n_all = ds.n_items("test")
    items = evenly_spaced(n_all, a.summary_items)
    over = parse_map(a.render_items)
    rit = int(over[name]) if name in over else default_render_item(ds, items)
    mem, tim = ds.meta("test")
    log(f"{name} ({typ}, {category}): {len(items)} of {n_all} test items, render item {rit} "
        f"(member {int(mem[rit])}, t {int(tim[rit])})")

    # ── Ariadne: eval_joint.evaluate_set, exactly as eval_joint.py; the keep hook records per-item sums + arrays ──
    rec = KeepRecorder([rit])
    acc = EJ.evaluate_set(ev, ds, codec, pou, typ, "test", items, keep=rec)
    summ = acc.summary(typ)
    if rit not in items:                                     # a user-chosen item outside the summary set
        rec_x = KeepRecorder([rit])
        EJ.evaluate_set(ev, ds, codec, pou, typ, "test", [rit], keep=rec_x)
        rec.arrays.update(rec_x.arrays)
        rec.sums[rit] = rec_x.sums.get(rit, {})
        rec.meta.update(rec_x.meta)
    # the per-item sums must reproduce eval_joint's pooled numbers (same formula, same items)
    err = {f: sum(rec.sums[i][f][0] for i in items if i in rec.sums and f in rec.sums[i]) for f in ds.fields}
    tot = {f: sum(rec.sums[i][f][1] for i in items if i in rec.sums and f in rec.sums[i]) for f in ds.fields}
    mine = pooled(err, tot, ds.fields)
    dev_ = max([abs(mine["per_field"][f] - summ["per_field_relL1"][f]) for f in mine["per_field"]] + [0.0])
    if dev_ > 1e-9:
        raise RuntimeError(f"{name}: keep-hook sums disagree with eval_joint's Acc by {dev_:.3g} pct points")
    bpt = ctx["bits"]
    ari_sum = dict(per_field=summ["per_field_relL1"], mean=summ["mean_relL1"], pooled=summ["pooled_relL1"],
                   tokens_per_field=summ["tokens_per_field"], points_per_item=summ["points_per_item"],
                   n_invalid_pairs=int(acc.n_invalid), codebook_usage=summ["codebook_usage"],
                   relL2=dict(mean=summ.get("mean_relL2"), pooled=summ.get("pooled_relL2"),
                              per_field=summ.get("per_field_relL2")),
                   lsd=dict(mean=summ.get("mean_lsd"), per_field=summ.get("per_field_lsd")),
                   per_item={str(i): {f: 100.0 * et[0] / et[1] for f, et in rec.sums[i].items() if et[1] > 0}
                             for i in items if i in rec.sums})
    log(f"   Ariadne: mean {ari_sum['mean']:.3f}% pooled {ari_sum['pooled']:.3f}% "
        f"({summ['tokens_per_field']['mean']:.0f} tokens/field) [{time.time() - t0:.0f}s]")

    # ── reuse check against an existing eval_joint output ──
    reuse = None
    if a.reuse_eval:
        rp = Path(a.reuse_eval) / f"{name}.json"
        if rp.exists():
            r = json.loads(rp.read_text())
            es = r.get("eval_set", {})
            r_items = es.get("items") if es.get("items") is not None else list(range(int(es.get("n_items", -1))))
            match = (r_items == items) and r.get("checkpoint", {}).get("sha256") == ctx["ckinfo"]["sha256"]
            reuse = dict(path=str(rp), items_match=r_items == items,
                         checkpoint_match=r.get("checkpoint", {}).get("sha256") == ctx["ckinfo"]["sha256"],
                         used=bool(match), mean_reused=r.get("mean_relL1"), pooled_reused=r.get("pooled_relL1"),
                         per_field_reused=r.get("per_field_relL1"),
                         relL2_reused=dict(mean=r.get("mean_relL2"), pooled=r.get("pooled_relL2"),
                                           per_field=r.get("per_field_relL2")),
                         lsd_reused=dict(mean=r.get("mean_lsd"), per_field=r.get("per_field_lsd")),
                         max_abs_diff_per_field=(max(abs(r["per_field_relL1"][f] - ari_sum["per_field"][f])
                                                     for f in ari_sum["per_field"]) if match else None))
            log(f"   reuse {rp.name}: items match {reuse['items_match']}, ckpt match {reuse['checkpoint_match']}"
                + (f", max |diff| {reuse['max_abs_diff_per_field']:.2e} pct points" if match else ""))

    # ── CNN on the same items ──
    spec = cnn_spec(name, e, ds, bpt, ctx["p2d_sources"])
    cnn_sum, cnn_render, cnn_items = None, {}, {}
    if spec["kind"] and not a.no_cnn:
        t1 = time.time()
        cerr = {f: 0.0 for f in ds.fields}
        ctot = {f: 0.0 for f in ds.fields}
        from ariadne.joint.metrics import SetMetrics
        cm = SetMetrics()
        try:
            for k, i in enumerate(sorted(set(items) | {rit})):
                s, r, tr = ctx["cnn"].item(spec, ds, i, name)
                cnn_items[str(i)] = {f: 100.0 * et[0] / et[1] for f, et in s.items() if et[1] > 0}
                if i in items:
                    for f, (ee, tt) in s.items():
                        cerr[f] += ee
                        ctot[f] += tt
                        cm.add(f, r[f], tr[f], grid=(r[f], tr[f]) if ds.kind == "grid" else None)
                if i == rit:
                    cnn_render = r
                if (k + 1) % 16 == 0:
                    log(f"   CNN {k + 1}/{len(items)} items ({time.time() - t1:.0f}s)")
            cnn_sum = pooled(cerr, ctot, ds.fields)
            cms = cm.summary(ds.fields)
            cnn_sum["relL2"] = dict(mean=cms["mean_relL2"], pooled=cms["pooled_relL2"], per_field=cms["per_field_relL2"])
            cnn_sum["lsd"] = dict(mean=cms["mean_lsd"], per_field=cms["per_field_lsd"])
            cnn_sum["per_item"] = {k: v for k, v in cnn_items.items() if int(k) in set(items)}
            log(f"   CNN ({spec['name']}): mean {cnn_sum['mean']:.3f}% pooled {cnn_sum['pooled']:.3f}% "
                f"[{time.time() - t1:.0f}s]")
        except Exception as ex:                                  # noqa: BLE001
            import traceback
            traceback.print_exc()
            spec = dict(spec, error=f"{type(ex).__name__}: {ex}")
            cnn_sum, cnn_render = None, {}
            log(f"   CNN FAILED on {name}: {spec['error']}")

    # ── render arrays (all fields of the render item) ──
    it = ds.item("test", rit)
    arrays = {}
    view = {}
    ari_item = {f: 100.0 * et[0] / et[1] for f, et in rec.sums.get(rit, {}).items() if et[1] > 0}
    ntok_item = None
    if ds.kind == "grid":
        N = int(np.prod(ds.grid_shape))
        for k, f in enumerate(ds.fields):
            if (rit, f) not in rec.arrays:
                continue
            A = rec.arrays[(rit, f)]
            if len(np.unique(A["gidx"])) != N:
                raise RuntimeError(f"{name}: grid scoring does not cover every cell once")
            full = np.full(N, np.nan)
            full[A["gidx"]] = A["pred"]
            tr = np.asarray(it["values"][k], np.float64)
            assert np.allclose(tr.ravel()[A["gidx"]], A["true"]), "truth / keep mismatch"
            ar = full.reshape(ds.grid_shape)
            cn = cnn_render.get(f)
            if ds.dim == 3:
                z = int(ds.grid_shape[2]) // 2
                tr, ar = tr[:, :, z], ar[:, :, z]
                cn = None if cn is None else np.asarray(cn)[:, :, z]
                view = dict(kind="slice", axis=2, index=z, n=int(ds.grid_shape[2]))
            arrays[f"truth/{f}"] = tr.astype(np.float32)
            arrays[f"ariadne/{f}"] = ar.astype(np.float32)
            if cn is not None:
                arrays[f"cnn/{f}"] = np.asarray(cn, np.float32)
            ntok_item = int(len(np.unique(A["leaf"])))
    else:
        g = ds.geometry("test", rit)
        pts = np.asarray(g.points, np.float64)
        arrays["coords"] = pts.astype(np.float32)
        N = len(pts)
        for k, f in enumerate(ds.fields):
            if (rit, f) not in rec.arrays:
                continue
            A = rec.arrays[(rit, f)]
            full = np.full(N, np.nan)
            full[A["gidx"]] = A["pred"]
            cover = len(np.unique(A["gidx"]))
            tr = np.asarray(it["values"][:, k], np.float64)
            assert np.allclose(tr[A["gidx"]], A["true"]), "truth / keep mismatch"
            arrays[f"truth/{f}"] = tr.astype(np.float32)
            arrays[f"ariadne/{f}"] = full.astype(np.float32)
            if f in cnn_render:
                arrays[f"cnn/{f}"] = np.asarray(cnn_render[f], np.float32)
            ntok_item = int(len(np.unique(A["leaf"])))
            view["scored_points"] = int(cover)
        view["n_points"] = int(N)
        if typ == "mesh2d":
            b = body_polygon(name, e, it["tag"])
            if b is not None:
                arrays["body"] = b.astype(np.float32)
    np.savez_compressed(npath, **arrays)
    out = dict(schema=SCHEMA, dataset=name, desc=DESC.get(name, Path(str(e.get("source", name))).stem), type=typ,
               registry_role=e["role"], category=category, in_checkpoint_mixture=name in ctx["trained"],
               fields=list(ds.fields), static_fields=list(ds.static_fields or []),
               grid_shape=ds.grid_shape, dim=int(ds.dim), kind=ds.kind,
               field_shown=DEFAULT_FIELD.get(name, ds.fields[0]),
               ariadne=dict(checkpoint=ctx["ckinfo"], bits_per_token=bpt, precision=ctx["plabel"],
                            leaf=("block " + "x".join([str(EJ.GRID_BLOCK[ds.dim])] * ds.dim) if ds.kind == "grid"
                                  else f"n{a.n_max} (base_div {ds.manifest['patch']['base_div']})"),
                            transforms={f: codec.describe(f) for f in codec.transformed()}),
               cnn=spec,
               summary=dict(split="test", n_test=n_all, n_items=len(items), items=items,
                            subsample=f"{len(items)} evenly spaced of {n_all} test items (eval_joint.py --max-items rule)"
                            if len(items) < n_all else "all test items",
                            ariadne=ari_sum, cnn=cnn_sum, reuse=reuse),
               render=dict(item=rit, member=int(it["member"]), time=int(it["time"]), tag=it["tag"],
                           in_summary_items=rit in items, ariadne_relL1=ari_item, ariadne_tokens_per_field=ntok_item,
                           cnn_relL1=cnn_items.get(str(rit)), view=view),
               seconds=round(time.time() - t0, 1),
               created=_dt.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"))
    write_json(jpath, out)
    log(f"{name}: wrote {jpath.name} + {npath.name} [{time.time() - t0:.0f}s]")


def compute_checks(ctx):
    """Like-for-like reference checks on the prior evaluation sets (riemann2d: native 2D Phaedra ~3.50 % mean over
    fields; shear3d: conv 2x ~3.84 % pooled; tg3d: conv tg16 10.85 % pooled at 17.61 bits) -- CNN and Ariadne."""
    a = ctx["args"]
    path = Path(a.cache) / "_checks.json"
    if path.exists() and not a.force:
        log("checks cached")
        return
    EJ, reg, cfg, ev = ctx["EJ"], ctx["reg"], ctx["cfg"], ctx["ev"]
    from ariadne.joint.format import JointDataset
    from ariadne.joint.transforms import FieldCodec
    ref = {"riemann2d": ("mean", 3.50, "native 2D Phaedra, results_report prior (16 test members x t 10, 20)"),
           "shear3d": ("pooled", 3.84, "conv 2x, results_report prior (8 test members x t 0, 2, 4)"),
           "tg3d": ("pooled", 10.85, "conv tg16 at 17.61 bits, results_report prior (members 9820-9827 x 5 times)")}
    pg = EJ.prior_grid_sets()
    res = {}
    for name in [n for n in ref if n in ctx["names"]]:
        ds = JointDataset(name, root=ctx["root"])
        sel, desc = EJ.select_items(ds, "test", name, pg)
        codec = (FieldCodec.from_record(cfg["transforms"][name]) if name in cfg.get("transforms", {})
                 else FieldCodec.from_dataset(ds))
        acc = EJ.evaluate_set(ev, ds, codec, None, reg[name]["type"], "test", sel)
        s = acc.summary(reg[name]["type"])
        spec = cnn_spec(name, reg[name], ds, ctx["bits"], ctx["p2d_sources"])
        cerr = {f: 0.0 for f in ds.fields}
        ctot = {f: 0.0 for f in ds.fields}
        per_item = {}
        from ariadne.joint.metrics import SetMetrics
        cm = SetMetrics()
        for i in sel:
            sm, rr, tr = ctx["cnn"].item(spec, ds, int(i), name)
            per_item[str(i)] = {f: 100 * et[0] / et[1] for f, et in sm.items()}
            for f, (ee, tt) in sm.items():
                cerr[f] += ee
                ctot[f] += tt
                cm.add(f, rr[f], tr[f], grid=(rr[f], tr[f]) if ds.kind == "grid" else None)
        c = pooled(cerr, ctot, ds.fields)
        cms = cm.summary(ds.fields)
        c["relL2"] = dict(mean=cms["mean_relL2"], pooled=cms["pooled_relL2"], per_field=cms["per_field_relL2"])
        c["lsd"] = dict(mean=cms["mean_lsd"], per_field=cms["per_field_lsd"])
        # the downstream convention of phaedra2d_baseline (mean over items of per-item ratios) for completeness
        c["mean_of_item_ratios"] = float(np.mean([np.mean(list(v.values())) for v in per_item.values()]))
        metric, refv, rdesc = ref[name]
        res[name] = dict(eval_set=desc, n_items=len(sel), ariadne=dict(mean=s["mean_relL1"], pooled=s["pooled_relL1"],
                                                                        per_field=s["per_field_relL1"],
                                                                        relL2=dict(mean=s.get("mean_relL2"),
                                                                                   pooled=s.get("pooled_relL2"),
                                                                                   per_field=s.get("per_field_relL2")),
                                                                        lsd=dict(mean=s.get("mean_lsd"),
                                                                                 per_field=s.get("per_field_lsd"))),
                         cnn=dict(c, name=spec["name"], status=spec["status"]), reference=dict(metric=metric, value=refv,
                                                                                               desc=rdesc),
                         cnn_vs_reference=f"{c[metric]:.2f} vs {refv:.2f} ({metric})")
        log(f"check {name}: CNN {metric} {c[metric]:.3f}% vs reference {refv:.2f}% | Ariadne mean {s['mean_relL1']:.3f} "
            f"pooled {s['pooled_relL1']:.3f} on {len(sel)} prior items")
    write_json(path, res)


def run_compute(args, cats):
    import torch
    EJ = load_module("eval_joint", HERE / "eval_joint.py")
    from ariadne.joint.model import bits_per_token, build_from_checkpoint
    from ariadne.joint.registry import load_registry
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device if (torch.cuda.is_available() or args.device == "cpu") else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False                # as eval_joint.py: true fp32 islands
    torch.backends.cudnn.allow_tf32 = False
    root = args.joint_root or os.environ.get("JOINT_LOCAL")
    if not root:
        from ariadne.joint.format import default_root
        root = str(default_root())
        log(f"WARNING: no --joint-root / JOINT_LOCAL: reading {root} directly (stage to node-local disk in jobs)")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = build_from_checkpoint(ck, dev)
    precision = args.precision or cfg.get("precision", {}).get("precision", "bf16")
    plabel = "bf16-autocast, FSQ + enc-ctx fp32" if precision == "bf16" else "fp32"
    ckinfo = dict(path=str(Path(args.ckpt).resolve()), step=int(ck["step"]), sha256=sha16(args.ckpt),
                  run=Path(cfg["args"]["out"]).name, phase=getattr(model, "phase", None))
    trained = set(cfg.get("datasets", []))
    reg = load_registry()
    ev = EJ.Evaluator(model, dev, precision, n_max=args.n_max, chunk=args.chunk)
    ctx = dict(args=args, EJ=EJ, reg=reg, cfg=cfg, ev=ev, root=root, ckinfo=ckinfo, plabel=plabel, trained=trained,
               bits=bits_per_token(cfg["model"]["tok_kw"]), p2d_sources=phaedra2d_train_sources(),
               cnn=CNNRunner(dev), names=[n for n, _ in cats])
    for n, c in cats:
        if c == "train" and n not in trained:
            log(f"WARNING: {n} is listed as a training dataset but is not in the checkpoint's mixture {sorted(trained)}")
        if c != "train" and n in trained:
            log(f"WARNING: {n} is listed as OOD but IS in the checkpoint's mixture")
    write_json(cache / "_run.json", dict(schema=SCHEMA, checkpoint=ckinfo, precision=plabel, label=args.label,
                                         categories=[[n, c] for n, c in cats], trained=sorted(trained),
                                         bits_per_token=ctx["bits"], summary_items=args.summary_items,
                                         joint_root=root, script=str(Path(__file__).resolve()),
                                         phaedra2d_training_data=ctx["p2d_sources"],
                                         created=_dt.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")))
    log(f"checkpoint {args.ckpt} step {ck['step']} phase {ckinfo['phase']} ({plabel}); mixture {sorted(trained)}; "
        f"{len(cats)} datasets -> {cache}")
    failed = []
    for n, c in cats:
        try:
            compute_dataset(n, c, ctx)
        except Exception as ex:                                  # noqa: BLE001
            import traceback
            traceback.print_exc()
            failed.append((n, f"{type(ex).__name__}: {ex}"))
            log(f"{n}: FAILED ({type(ex).__name__}: {ex})")
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    if args.check_prior:
        try:
            compute_checks(ctx)
        except Exception as ex:                                  # noqa: BLE001
            import traceback
            traceback.print_exc()
            failed.append(("_checks", f"{type(ex).__name__}: {ex}"))
    write_json(cache / "_failed.json", failed)
    log(f"compute done; failed: {failed or 'none'}")
    return failed


# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════════════
# plot
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════════════
ARIADNE_C, CNN_C = "#2a78d6", "#eb6834"                       # dataviz reference palette slots 1 / 2 (light mode)
INK, INK2, NODATA = "#0b0b0b", "#52514e", "#b9b8b3"


def fmt_int(x):
    return f"{int(round(x)):,}"


def ari_summary(j):
    """Dataset-level Ariadne numbers: the reused eval_joint.py file's when its item set and checkpoint match (the
    recomputation agrees to bf16 noise and is kept as a cross-check), else this script's."""
    r = j["summary"].get("reuse") or {}
    a = j["summary"]["ariadne"]
    if r.get("used"):
        use2 = (r.get("relL2_reused") or {}).get("mean") is not None
        return dict(mean=r["mean_reused"], pooled=r["pooled_reused"], per_field=r["per_field_reused"],
                    relL2=r["relL2_reused"] if use2 else a.get("relL2"),
                    lsd=r["lsd_reused"] if use2 else a.get("lsd"), source=f"reused {r['path']}")
    return dict(mean=a["mean"], pooled=a["pooled"], per_field=a["per_field"], relL2=a.get("relL2"), lsd=a.get("lsd"),
                source="computed by ariadne_figures.py (eval_joint.evaluate_set)")


def fmt_k(x):
    x = float(x)
    return f"{x / 1000:.1f}k".replace(".0k", "k") if x >= 1000 else f"{x:.0f}"


def tri_hole_mask(x, y, T, k=4.0):
    """Mask Delaunay triangles much larger than the mesh around their vertices (holes, concave notches, outside the
    domain): max edge > k * (per-vertex median over incident triangles of their shortest edge), max over vertices."""
    t = T.triangles
    P = np.stack([x, y], 1)
    e = np.stack([np.linalg.norm(P[t[:, a]] - P[t[:, b]], axis=1) for a, b in ((0, 1), (1, 2), (2, 0))], 1)
    n = len(x)
    iv = t.ravel()
    ie = np.repeat(e.min(1), 3)
    o = np.lexsort((ie, iv))
    iv, ie = iv[o], ie[o]
    s = np.searchsorted(iv, np.arange(n))
    en = np.searchsorted(iv, np.arange(n), side="right")
    med = np.where(en > s, ie[np.clip((s + en) // 2, 0, len(ie) - 1)], np.inf)
    return e.max(1) > k * med[t].max(1)


class Row:
    """Everything one figure row needs, from <cache>/<dataset>.json + _render.npz."""

    def __init__(self, cache, name, field_override=None):
        self.j = json.loads((Path(cache) / f"{name}.json").read_text())
        self.z = dict(np.load(Path(cache) / f"{name}_render.npz"))
        self.name = name
        self.field = field_override or self.j["field_shown"]
        if f"truth/{self.field}" not in self.z:
            raise KeyError(f"{name}: field {self.field} not in the render arrays ({self.j['fields']})")
        self.truth = self.z[f"truth/{self.field}"].astype(np.float64)
        self.ari = self.z[f"ariadne/{self.field}"].astype(np.float64)
        c = self.z.get(f"cnn/{self.field}")
        self.cnn = None if c is None else c.astype(np.float64)


def _surface_images(row, sel, cmap_v, norm_v, cmap_e, norm_e, err_a, err_c, px=(760, 520)):
    import pyvista as pv
    pv.OFF_SCREEN = True
    pts = row.z["coords"].astype(np.float32)
    view = SURFACE_VIEW.get(row.name, "iso")

    def shot(vals, cmap, norm):
        pl = pv.Plotter(off_screen=True, window_size=px, border=False)
        pl.set_background("white")
        cl = pv.PolyData(pts)
        cl["f"] = np.asarray(vals, np.float32)
        pl.add_mesh(cl, scalars="f", cmap=cmap, clim=(float(norm.vmin), float(norm.vmax)), point_size=2.0,
                    show_scalar_bar=False, lighting=False, log_scale=type(norm).__name__ == "LogNorm")
        {"xy": pl.view_xy, "xz": pl.view_xz, "yz": pl.view_yz}.get(view, pl.view_isometric)()
        pl.camera.zoom(1.35)
        img = pl.screenshot(return_img=True)
        pl.close()
        return img
    out = [shot(row.truth, cmap_v, norm_v), shot(row.ari, cmap_v, norm_v), shot(err_a, cmap_e, norm_e)]
    if row.cnn is not None:
        out += [shot(row.cnn, cmap_v, norm_v), shot(err_c, cmap_e, norm_e)]
    return out, f"{'top (xy)' if view == 'xy' else view} view, point render of all {fmt_int(len(pts))} points"


def _display_selection(row):
    """-> (selector for the displayed values, description, extra) per type."""
    typ = row.j["type"]
    if typ in ("grid2d", "grid3d"):
        return slice(None), None
    pts = row.z["coords"].astype(np.float64)
    if typ == "mesh2d":
        w = MESH_WINDOW.get(row.name)
        if w is None:
            lo, hi = pts.min(0), pts.max(0)
            w = (lo[0], hi[0], lo[1], hi[1])
        m = (pts[:, 0] >= w[0]) & (pts[:, 0] <= w[1]) & (pts[:, 1] >= w[2]) & (pts[:, 1] <= w[3])
        return m, dict(window=w)
    if typ == "volume3d":
        ax_ = SLAB_AXIS.get(row.name, 2)
        c = pts[:, ax_]
        act = np.abs(row.truth - np.median(row.truth))
        o = np.argsort(c)
        cw = np.cumsum(act[o])
        z0 = float(c[o][np.searchsorted(cw, 0.5 * cw[-1])]) if cw[-1] > 0 else float(np.median(c))
        ext = float(c.max() - c.min())
        th = 0.015 * ext
        m = np.abs(c - z0) <= th
        while m.sum() < min(800, len(c)) and th < 0.5 * ext:
            th *= 1.25
            m = np.abs(c - z0) <= th
        # zoom on the slab's active region (where the field differs from its background), at least 30 % of the slab
        oth = [a_ for a_ in range(3) if a_ != ax_]
        P = pts[m][:, oth]
        a_s = act[m]
        hot = a_s >= 0.05 * np.percentile(a_s, 99.5) if a_s.size and np.percentile(a_s, 99.5) > 0 else np.ones(len(P), bool)
        lo_, hi_ = np.percentile(P[hot], [0.5, 99.5], axis=0)
        flo, fhi = P.min(0), P.max(0)
        cen = (lo_ + hi_) / 2
        half = np.maximum(0.5 * (hi_ - lo_) * 1.12, 0.15 * (fhi - flo))
        asp = 1.32                                             # panel width / height: fill the panel
        if half[0] < asp * half[1]:
            half[0] = asp * half[1]
        else:
            half[1] = half[0] / asp
        lim = (cen[0] - half[0], cen[0] + half[0], cen[1] - half[1], cen[1] + half[1])
        inview = m & (pts[:, oth[0]] >= lim[0]) & (pts[:, oth[0]] <= lim[1]) & \
            (pts[:, oth[1]] >= lim[2]) & (pts[:, oth[1]] <= lim[3])
        return inview, dict(axis=ax_, z0=z0, half=th, lim=lim, n_slab=int(m.sum()))
    return slice(None), None                                   # surface3d: everything


def plot_rows(rows, title, path, label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri
    from matplotlib.colors import LogNorm, Normalize
    from matplotlib.path import Path as MPath
    from matplotlib.ticker import LogLocator, MaxNLocator

    W, LM, RM, GAP = 20.0, 0.12, 2.15, 0.16
    HDR, PT, PH, BOT = 0.78, 0.36, 2.55, 0.22
    RH = HDR + PT + PH + BOT
    TOP = 0.75
    H = TOP + RH * len(rows) + 0.1
    pw = (W - LM - RM - 4 * GAP) / 5.0
    fig = plt.figure(figsize=(W, H), dpi=100)
    fig.text(LM / W, 1 - 0.22 / H, title, ha="left", va="top", fontsize=17, fontweight="bold", color=INK)
    fig.text(LM / W, 1 - 0.52 / H, label, ha="left", va="top", fontsize=11, color=INK2)
    for r_, row in enumerate(rows):
        j = row.j
        y_top = H - TOP - r_ * RH                              # inches from the bottom
        y_pan = y_top - HDR - PT - PH
        typ = j["type"]
        sel, extra = _display_selection(row)
        tv = row.truth[sel] if not isinstance(sel, slice) else row.truth
        tv = tv[np.isfinite(tv)]
        lo, hi = np.percentile(tv, [0.5, 99.5])
        two_signed = lo < 0 < hi and min(-lo, hi) > 0.15 * max(-lo, hi)
        if two_signed:
            m_ = max(-lo, hi)
            norm_v, cmap_v = Normalize(-m_, m_), "RdBu_r"
        else:
            norm_v, cmap_v = Normalize(lo, hi), "viridis"
        err_a = np.abs(row.ari - row.truth)
        err_c = None if row.cnn is None else np.abs(row.cnn - row.truth)
        ev_ = [err_a[sel] if not isinstance(sel, slice) else err_a]
        if err_c is not None:
            ev_.append(err_c[sel] if not isinstance(sel, slice) else err_c)
        p99 = [float(np.nanpercentile(e_, 99.5)) for e_ in ev_]
        p50 = float(np.nanpercentile(ev_[0], 50))
        emax = max(p99)
        # log error scale when one method's error would be invisible on a linear scale (methods differ > 4x), or, with
        # a single method, when the error is so heavy-tailed (p99.5 > 25 x median) that a linear scale shows ~nothing
        elog = ((len(p99) == 2 and min(p99) > 0 and max(p99) / min(p99) > 4.0) or
                (len(p99) == 1 and p50 > 0 and p99[0] / p50 > 25.0))
        if elog:
            floor = emax / 300.0
            norm_e, cmap_e = LogNorm(floor, emax), "magma"
            err_a = np.where(np.isfinite(err_a), np.maximum(err_a, floor), np.nan)
            err_c = None if err_c is None else np.where(np.isfinite(err_c), np.maximum(err_c, floor), np.nan)
        else:
            norm_e, cmap_e = Normalize(0.0, emax if emax > 0 else 1.0), "magma"

        # ── header ──
        cnn = j["cnn"]
        f = row.field
        ri = j["render"]
        tline = f"t {ri['time']}" if ri["time"] >= 0 else "steady"
        gs = j.get("grid_shape")
        tlabel = TYPE_LABEL[typ] + (" " + "x".join(str(s) for s in gs) if gs else "")
        h1 = f"{j['dataset']}  |  {j['desc']}  |  {tlabel}  |  {CAT_LABEL[j['category']]}"
        ntok = ri.get("ariadne_tokens_per_field")
        h2 = (f"Ariadne: {fmt_int(ntok)} tokens/field x {j['ariadne']['bits_per_token']:.2f} bits/token"
              + (f" (mean over the summary items {fmt_int(j['summary']['ariadne']['tokens_per_field']['mean'])})"
                 if j["kind"] == "points" else ""))
        if cnn.get("kind"):
            h2 += (f"     CNN: {cnn['name']}, {fmt_int(cnn['tokens_per_field'])} tokens/field x "
                   f"{cnn['bits_per_token']:.2f} bits/token, "
                   + (cnn["status"].split(", NOT bit-matched")[0]
                      if abs(cnn["bits_per_token"] - j["ariadne"]["bits_per_token"]) < BIT_TOL else cnn["status"]))
            if cnn.get("error"):
                h2 += f" (FAILED: {cnn['error'][:60]})"
        else:
            h2 += f"     CNN: none ({cnn.get('reason', '').replace(chr(10), ' ')})"
        view_note = ""
        if typ == "grid3d":
            v = ri["view"]
            view_note = f"mid z-slice (z index {v['index']} of {v['n']})"
        elif typ == "mesh2d":
            w = extra["window"]
            view_note = (f"window x [{w[0]:g}, {w[1]:g}], y [{w[2]:g}, {w[3]:g}] of {fmt_int(len(row.truth))} points; "
                         "grey = no data (solid body / outside the domain)")
        elif typ == "volume3d":
            ax_n = "xyz"[extra["axis"]]
            view_note = (f"slab of half-width {extra['half']:.2g} around {ax_n} = {extra['z0']:.3g} "
                         f"({fmt_int(extra['n_slab'])} of {fmt_int(len(row.truth))} points; {fmt_int(sel.sum())} in the "
                         "zoomed view)")
        h3 = (f"test item {ri['item']} (member {ri['member']}, {tline}, tag {ri['tag']}); field {f}"
              + (f"; {view_note}" if view_note else "") + "; panel rel-L1 = this item, this field, whole item")
        fig.text(LM / W, (y_top - 0.04) / H, h1, ha="left", va="top", fontsize=12.5, fontweight="bold", color=INK)
        fig.text(LM / W, (y_top - 0.30) / H, h2, ha="left", va="top", fontsize=10.5, color=INK)
        fig.text(LM / W, (y_top - 0.52) / H, h3, ha="left", va="top", fontsize=10, color=INK2)

        # ── panels ──
        axs = [fig.add_axes([(LM + c * (pw + GAP)) / W, y_pan / H, pw / W, PH / H]) for c in range(5)]
        ra = ri["ariadne_relL1"].get(f)
        rc = (ri.get("cnn_relL1") or {}).get(f)
        titles = [f"truth ({f})", f"Ariadne: rel-L1 {ra:.2f}%", f"Ariadne |error| (rel-L1 {ra:.2f}%)",
                  f"CNN: rel-L1 {rc:.2f}%" if rc is not None else "CNN",
                  f"CNN |error| (rel-L1 {rc:.2f}%)" if rc is not None else "CNN |error|"]
        vals = [(row.truth, cmap_v, norm_v), (row.ari, cmap_v, norm_v), (err_a, cmap_e, norm_e),
                (row.cnn, cmap_v, norm_v), (err_c, cmap_e, norm_e)]
        im_v = im_e = None
        surf_imgs = None
        if typ == "surface3d":
            surf_imgs, vnote = _surface_images(row, sel, cmap_v, norm_v, cmap_e, norm_e, err_a, err_c)
            fig.texts[-1].set_text(h3.replace("; panel rel-L1", f"; {vnote}; panel rel-L1"))
        tri = None
        if typ == "mesh2d":
            pts = row.z["coords"].astype(np.float64)
            x, y = pts[:, 0], pts[:, 1]
            tri = mtri.Triangulation(x, y)
            bad = tri_hole_mask(x, y, tri)
            if "body" in row.z:
                cen = pts[tri.triangles].mean(1)
                bad |= MPath(row.z["body"].astype(np.float64)).contains_points(cen)
            w = extra["window"]
            cen = pts[tri.triangles].mean(1)
            mw = 0.03 * max(w[1] - w[0], w[3] - w[2])
            out_w = ~((cen[:, 0] > w[0] - mw) & (cen[:, 0] < w[1] + mw) & (cen[:, 1] > w[2] - mw) & (cen[:, 1] < w[3] + mw))
            tri.set_mask(bad | out_w)
        for c, (ax, (arr, cm, nm)) in enumerate(zip(axs, vals)):
            ax.set_xticks([])
            ax.set_yticks([])
            for s_ in ax.spines.values():
                s_.set_visible(False)
            if arr is None:
                ax.set_facecolor("#f1f0ec")
                ax.text(0.5, 0.5, "no CNN baseline" + (f"\n({cnn.get('reason')})" if c == 3 and cnn.get("reason")
                                                         else ""),
                        ha="center", va="center", fontsize=11.5 if c == 3 else 10.5, color=INK2, transform=ax.transAxes,
                        wrap=True)
                ax.set_title("CNN" if c == 3 else "CNN |error|", fontsize=11.5, color=INK2, pad=4)
                continue
            if typ in ("grid2d", "grid3d"):
                im = ax.imshow(arr.T, origin="lower", cmap=cm, norm=nm, interpolation="nearest")
            elif typ == "mesh2d":
                im = ax.tripcolor(tri, np.nan_to_num(arr), cmap=cm, norm=nm, shading="gouraud", rasterized=True)
                w = extra["window"]
                ax.set_xlim(w[0], w[1])
                ax.set_ylim(w[2], w[3])
                ax.set_aspect("equal")
                ax.set_facecolor(NODATA)
            elif typ == "volume3d":
                pts = row.z["coords"].astype(np.float64)
                oth = [a_ for a_ in range(3) if a_ != extra["axis"]]
                n_s = int(sel.sum())
                size = float(np.clip(2.4e4 / max(n_s, 1), 2.0, 40.0))
                o = np.argsort(np.abs(arr[sel] - (nm.vmin + nm.vmax) / 2) if cm != "magma" else arr[sel])
                im = ax.scatter(pts[sel, oth[0]][o], pts[sel, oth[1]][o], c=arr[sel][o], cmap=cm, norm=nm, s=size,
                                linewidths=0, rasterized=True)
                lim = extra["lim"]
                ax.set_xlim(lim[0], lim[1])
                ax.set_ylim(lim[2], lim[3])
                ax.set_aspect("equal")
                ax.set_facecolor("#f7f7f5")
            else:                                              # surface3d
                ax.imshow(surf_imgs[c if c < 3 else c], interpolation="lanczos")
                im = None
            if c in (0, 1, 3) and im is not None:
                im_v = im
            if c in (2, 4) and im is not None:
                im_e = im
            ax.set_title(titles[c], fontsize=11.5, color=INK, pad=4)
        # ── shared colour bars (value: truth + both reconstructions; error: both error panels) ──
        x0 = LM + 5 * pw + 4 * GAP
        cax_v = fig.add_axes([(x0 + 0.25) / W, (y_pan + 0.1) / H, 0.13 / W, (PH - 0.2) / H])
        cax_e = fig.add_axes([(x0 + 1.25) / W, (y_pan + 0.1) / H, 0.13 / W, (PH - 0.2) / H])
        sm_v = matplotlib.cm.ScalarMappable(norm=norm_v, cmap=cmap_v)
        sm_e = matplotlib.cm.ScalarMappable(norm=norm_e, cmap=cmap_e)
        for cax, sm, lab, ext in ((cax_v, sm_v, f"{f}", "both"),
                                  (cax_e, sm_e, f"|error| {f}" + (" (log)" if elog else ""), "both" if elog else "max")):
            cb = fig.colorbar(sm, cax=cax, extend=ext)
            cb.ax.tick_params(labelsize=9)
            if isinstance(sm.norm, LogNorm):
                cb.locator = LogLocator(numticks=5)
            else:
                cb.locator = MaxNLocator(nbins=5)
                cb.formatter.set_powerlimits((-2, 3))
            cb.update_ticks()
            cb.ax.yaxis.get_offset_text().set_fontsize(8.5)
            cb.set_label(lab, fontsize=10, labelpad=3)
        # thin separator above each row
        if r_ > 0:
            fig.add_artist(plt.Line2D([LM / W, 1 - 0.1 / W], [(y_top + 0.06) / H] * 2, color="#d6d5d0", lw=1.0))
    fig.savefig(path, dpi=100, facecolor="white")
    plt.close(fig)
    log(f"wrote {path}")


def plot_summary(rows_by_cat, path, label, n_items_note, bits=23.08):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.transforms import blended_transform_factory

    order = [("train", rows_by_cat.get("train", [])),
             ("ood", rows_by_cat.get("ood_planned", []) + rows_by_cat.get("ood_heldout", []))]
    xs, recs, spans = [], [], []
    x = 0.0
    for g, js in order:
        if not js:
            continue
        x0 = x
        for j in js:
            xs.append(x)
            recs.append(j)
            x += 1.0
        spans.append((g, x0, x - 1.0))
        x += 0.9
    vals = [ari_summary(j)["mean"] for j in recs] + [j["summary"]["cnn"]["mean"] for j in recs
                                                     if j["summary"].get("cnn")]
    vals = [v for v in vals if v is not None and v > 0]
    logy = max(vals) / min(vals) > 20
    many = len(recs) > 16
    W, H = max(13.0, 1.18 * len(recs) + 3.5), 9.0
    fig = plt.figure(figsize=(W, H), dpi=100)
    ax = fig.add_axes([0.9 / W, 2.15 / H, (W - 1.2) / W, (H - 3.75) / H])
    fig.text(0.9 / W, 1 - 0.2 / H, "Ariadne vs CNN tokenizers: dataset-level rel-L1 on the test split", ha="left",
             va="top", fontsize=15, fontweight="bold", color=INK)
    sub = (f"{label}\n{n_items_note}; mean over each dataset's dynamic fields, pooled over items and points "
           "(eval_joint.py mean_relL1)" + ("; log scale" if logy else "") +
           "; x labels: tokens/field Ariadne (mean) | CNN")
    fig.text(0.9 / W, 1 - 0.55 / H, sub, ha="left", va="top", fontsize=10.5, color=INK2)
    bw = 0.38
    fs = 8.0 if many else 9.0
    for xi, j in zip(xs, recs):
        hatch = "///" if j["category"] == "ood_heldout" else None
        for off, v, col in ((-bw / 2 - 0.01, ari_summary(j)["mean"], ARIADNE_C),
                            (bw / 2 + 0.01, (j["summary"].get("cnn") or {}).get("mean"), CNN_C)):
            if v is None:
                ax.text(xi + off, min(vals) * 0.6 if logy else 0.012 * max(vals), "no CNN", rotation=90, ha="center",
                        va="bottom", fontsize=fs, color=INK2, zorder=4)
                continue
            ax.bar(xi + off, v, bw, color=col, hatch=hatch, edgecolor="white", linewidth=0.0, zorder=3)
            ax.text(xi + off, v * 1.07 if logy else v + 0.012 * max(vals), f"{v:.2f}" if v < 100 else f"{v:.0f}",
                    ha="center", va="bottom", fontsize=fs, color=INK, rotation=90 if many else 0, zorder=4)
    if logy:
        from matplotlib.ticker import FuncFormatter, LogLocator
        ax.set_yscale("log")
        ax.set_ylim(min(vals) * 0.35, max(vals) * 2.6)
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    else:
        ax.set_ylim(0, max(vals) * 1.25)
    ax.set_xlim(xs[0] - 0.7, xs[-1] + 0.7)
    ax.set_xticks(xs)
    tl = []
    for j in recs:
        cnn = j["cnn"]
        if not cnn.get("kind"):
            st = "no CNN"
        elif cnn["kind"] == "conv3d" and abs(cnn["bits_per_token"] - j["ariadne"]["bits_per_token"]) >= BIT_TOL:
            st = "CNN:\n" + cnn["status"].split(",")[0] + f"\n{cnn['bits_per_token']:.2f} bits:\nnot bit-matched"
        else:
            st = "CNN:\n" + cnn["status"].split(", NOT bit-matched")[0].replace(" (", "\n(")
        tk = j["summary"]["ariadne"]["tokens_per_field"]["mean"]
        tks = f"tokens/field:\n{fmt_k(tk)}" + (f" | {fmt_k(cnn['tokens_per_field'])}" if cnn.get("kind") else "")
        tl.append(f"{j['dataset']}\n{TYPE_LABEL[j['type']].replace(' point cloud', '')}\n{tks}\n{st}")
    ax.set_xticklabels(tl, fontsize=fs, color=INK)
    ax.set_ylabel("rel-L1 % (mean over fields)", fontsize=11.5, color=INK)
    ax.grid(axis="y", which="major", color="#e4e3df", lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    tr = blended_transform_factory(ax.transData, ax.transAxes)
    for k, (g, a0, a1) in enumerate(spans):
        if k > 0:
            ax.axvline(a0 - 0.95, color="#8f8e89", lw=1.2, ls="--", zorder=1)
        txt = ("training datasets (in this checkpoint's mixture)" if g == "train" else
               "out-of-distribution for this checkpoint")
        ax.text((a0 + a1) / 2, 0.985, txt, transform=tr, ha="center", va="top", fontsize=11.5, fontweight="bold",
                color=INK)
        if g == "ood":                                         # sub-groups: planned for the full model / held out
            for cat, sub in (("ood_planned", "(i) in the full model's planned training set"),
                             ("ood_heldout", "(ii) held out from everything")):
                xx = [xi for xi, j in zip(xs, recs) if j["category"] == cat]
                if xx:
                    ax.text((min(xx) + max(xx)) / 2, 0.925, sub, transform=tr, ha="center", va="top", fontsize=10,
                            color=INK2)
    handles = [Patch(facecolor=ARIADNE_C, label=f"Ariadne ({bits:.2f} bits/token)"),
               Patch(facecolor=CNN_C, label="CNN (conv Phaedra; bits/token in the row figures)"),
               Patch(facecolor="white", edgecolor=INK2, hatch="///", label="hatched: held out from everything"),
               Patch(facecolor="white", edgecolor=INK2, label="solid: trained, or OOD here but in the full model's plan")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.9 / W, 1 - 1.0 / H), fontsize=9.5, frameon=False,
               ncol=2, handlelength=2.2, columnspacing=2.0)
    fig.savefig(path, dpi=100, facecolor="white")
    plt.close(fig)
    log(f"wrote {path}")


def run_plot(args, cats):
    cache, out = Path(args.cache), Path(args.out)
    check_not_reserved(out)
    out.mkdir(parents=True, exist_ok=True)
    run = json.loads((cache / "_run.json").read_text()) if (cache / "_run.json").exists() else {}
    if not cats:
        cats = [tuple(x) for x in run.get("categories", [])]
    label = args.label or run.get("label") or ""
    ck = run.get("checkpoint", {})
    sub = (f"checkpoint {ck.get('run')} step {ck.get('step')} (sha {ck.get('sha256')}), {run.get('precision')}; "
           f"{label}") if ck else label
    fo = parse_map(args.fields)
    rows = {"train": [], "ood_planned": [], "ood_heldout": []}
    missing = []
    for n, c in cats:
        if not (cache / f"{n}.json").exists():
            missing.append(n)
            continue
        rows[c].append(Row(cache, n, fo.get(n)))
    if missing:
        log(f"WARNING: not in the cache (not plotted): {missing}")
    if rows["train"]:
        plot_rows(rows["train"], "Ariadne reconstructions on its training datasets (test split)", out / "ariadne_train.png",
                  sub)
    ood = rows["ood_planned"] + rows["ood_heldout"]
    if ood:
        plot_rows(ood, "Ariadne reconstructions out of distribution (test split)", out / "ariadne_ood.png", sub)
    js = {k: [r.j for r in v] for k, v in rows.items()}
    nn = sorted({r.j["summary"]["n_items"] for v in rows.values() for r in v})
    note = (f"{nn[0]} evenly spaced test items per dataset" if len(nn) == 1 else
            f"{min(nn)}-{max(nn)} test items per dataset (all when fewer)") + ", physical units"
    if any(js.values()):
        plot_summary(js, out / "ariadne_summary.png", sub, note, bits=float(run.get("bits_per_token", 23.08)))
    # ── every number shown ──
    checks = json.loads((cache / "_checks.json").read_text()) if (cache / "_checks.json").exists() else None
    nums = dict(schema=SCHEMA, created=_dt.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"), label=label,
                checkpoint=ck, precision=run.get("precision"), cache=str(cache.resolve()),
                metric="rel-L1 % = 100 sum|pred - true| / sum|true| per field in physical units (after the inverse "
                       "transform), pooled over the evaluation items and points; dataset value = mean over the dynamic "
                       "fields (eval_joint.py mean_relL1); panel values = one item, one field, whole item",
                figures=dict(train=str(out / "ariadne_train.png"), ood=str(out / "ariadne_ood.png"),
                             summary=str(out / "ariadne_summary.png")),
                datasets=[], reference_checks=checks, missing=missing)
    for c in ("train", "ood_planned", "ood_heldout"):
        for r in rows[c]:
            j = r.j
            cs, as_ = j["summary"].get("cnn"), j["summary"]["ariadne"]
            nums["datasets"].append(dict(
                dataset=j["dataset"], desc=j["desc"], type=j["type"], category=j["category"],
                category_label=CAT_LABEL[c], in_checkpoint_mixture=j["in_checkpoint_mixture"],
                registry_role=j["registry_role"], fields=j["fields"],
                ariadne=dict(bits_per_token=j["ariadne"]["bits_per_token"], leaf=j["ariadne"]["leaf"],
                             transforms=j["ariadne"]["transforms"],
                             tokens_per_field_summary=as_["tokens_per_field"]),
                cnn={k: v for k, v in j["cnn"].items()},
                summary=dict(n_items=j["summary"]["n_items"], n_test=j["summary"]["n_test"],
                             items=j["summary"]["items"], subsample=j["summary"]["subsample"],
                             ariadne=dict(ari_summary(j), n_invalid_pairs=as_["n_invalid_pairs"],
                                          recomputed=dict(mean=as_["mean"], pooled=as_["pooled"],
                                                          per_field=as_["per_field"])),
                             cnn=None if not cs else dict(mean=cs["mean"], pooled=cs["pooled"], per_field=cs["per_field"],
                                                          relL2=cs.get("relL2"), lsd=cs.get("lsd")),
                             reuse=j["summary"].get("reuse")),
                render=dict(item=j["render"]["item"], member=j["render"]["member"], time=j["render"]["time"],
                            tag=j["render"]["tag"], field=r.field,
                            ariadne_relL1=j["render"]["ariadne_relL1"].get(r.field),
                            cnn_relL1=(j["render"].get("cnn_relL1") or {}).get(r.field),
                            ariadne_relL1_all_fields=j["render"]["ariadne_relL1"],
                            cnn_relL1_all_fields=j["render"].get("cnn_relL1"),
                            ariadne_tokens_per_field=j["render"]["ariadne_tokens_per_field"],
                            cnn_tokens_per_field=j["cnn"].get("tokens_per_field"),
                            view=j["render"]["view"])))
    write_json(out / "ariadne_numbers.json", nums)
    log(f"wrote {out / 'ariadne_numbers.json'}")
    # console table
    print(f"\n{'dataset':18s} {'type':10s} {'category':12s} {'Ariadne':>8s} {'CNN':>8s}  CNN status / tokens / bits")
    for d in nums["datasets"]:
        c = d["summary"]["cnn"]
        print(f"{d['dataset']:18s} {d['type']:10s} {d['category']:12s} {d['summary']['ariadne']['mean']:8.3f} "
              f"{(c['mean'] if c else float('nan')):8.3f}  "
              + (f"{d['cnn']['status']} / {d['cnn']['tokens_per_field']} / {d['cnn']['bits_per_token']:.2f}"
                 if d["cnn"].get("kind") else "no CNN baseline")
              + f" | Ariadne {d['ariadne']['tokens_per_field_summary']['mean']:.0f} tok x "
                f"{d['ariadne']['bits_per_token']:.2f} b")


# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════════════
def categories(args):
    from ariadne.joint.registry import load_registry
    reg = load_registry()
    cats, seen = [], set()
    for sel, c in ((args.train_datasets, "train"), (args.ood_planned, "ood_planned"), (args.ood_heldout, "ood_heldout")):
        for n in (reg.names(sel) if sel else []):
            if n in seen:
                raise SystemExit(f"{n} listed twice")
            seen.add(n)
            cats.append((n, c))
    return cats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=["compute", "plot", "all"])
    ap.add_argument("--ckpt", help="Ariadne checkpoint (train_joint.py ckpt_*.pt); compute / all")
    ap.add_argument("--label", default="", help="free text shown under the figure titles")
    ap.add_argument("--train-datasets", default="", help="registry selector(s): names, role:train, type:..., ...")
    ap.add_argument("--ood-planned", default="", help="OOD for this checkpoint but in the full model's planned training set")
    ap.add_argument("--ood-heldout", default="", help="held out from everything (role:heldout)")
    ap.add_argument("--cache", default=None, help="per-dataset results (default $SCRATCH/ariadne/ariadne_figures/"
                                                  "<run>_<ckpt stem>)")
    ap.add_argument("--out", default=str(LIVE_REPO / "renders" / "ariadne_overview"))
    ap.add_argument("--summary-items", type=int, default=64, help="evenly spaced test items per dataset (all if fewer)")
    ap.add_argument("--render-items", default="", help="override the render item: ds=index,...")
    ap.add_argument("--fields", default="", help="override the shown field: ds=field,... (plot)")
    ap.add_argument("--joint-root", default=os.environ.get("JOINT_LOCAL"))
    ap.add_argument("--reuse-eval", default=None, help="eval_joint.py output dir to reuse / cross-check (same items + ckpt)")
    ap.add_argument("--check-prior", action="store_true", help="CNN + Ariadne on the riemann2d / shear3d / tg3d prior sets")
    ap.add_argument("--no-cnn", action="store_true")
    ap.add_argument("--force", action="store_true", help="recompute datasets already in the cache")
    ap.add_argument("--n-max", type=int, default=32)
    ap.add_argument("--chunk", type=int, default=1 << 18)
    ap.add_argument("--precision", default=None, choices=[None, "bf16", "fp32"])
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.cache is None:
        if not args.ckpt:
            raise SystemExit("--cache required without --ckpt")
        cp = Path(args.ckpt)
        args.cache = str(SCRATCH / "ariadne" / "ariadne_figures" / f"{cp.parent.name}_{cp.stem.replace('ckpt_', '')}")
    check_not_reserved(args.out, args.cache)
    cats = categories(args) if (args.train_datasets or args.ood_planned or args.ood_heldout) else []
    failed = []
    if args.phase in ("compute", "all"):
        if not args.ckpt or not cats:
            raise SystemExit("compute needs --ckpt and at least one dataset list")
        failed = run_compute(args, cats)
    if args.phase in ("plot", "all"):
        run_plot(args, cats)
    if failed:
        log(f"finished with failures: {failed}")
        sys.exit(3)


if __name__ == "__main__":
    main()
