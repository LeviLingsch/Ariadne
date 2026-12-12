#!/usr/bin/env python
"""Arm B of the normalization test (renders/normalization_test, 2 Nov 2026): ONE (center, scale) per physical variable,
pooled over the training splits of a dataset subset, instead of Ariadne's per-dataset, per-field standardization.

Arm A (the control) is the source run's own records (config.json["transforms"]): z = (x - center_ds,f) / scale_ds,f,
then asinh(z / c) * c where the field's stats-split |z|max exceeds the threshold. Arm B keeps that rule but replaces
(center, scale) by the variable's pooled constants, so e.g. density 1.0 maps to the same z in every dataset:
  center_v = sum_k w_k mu_k,   scale_v^2 = sum_k w_k (sigma_k^2 + (mu_k - center_v)^2)
over the members k = (dataset, field) of variable v (the mixture of the members' training distributions). mu_k, sigma_k:
--moments norm (default) = the member's per-dataset constants of arm A (the manifest norm; for well_tgc64 density /
pressure the clipped moments), or stats = the full training-split mean / std. w_k: --weights equal (default; the
trainer samples the datasets of a type with equal weights) or points (training points). The asinh rule (kind and c from
the source's transform spec, threshold 100) is re-applied to the NEW |z|max = max(|max - center_v|, |min - center_v|) /
scale_v of each member's training split, so a field can gain or lose its asinh.

The output JSON holds {"transforms": {dataset: record}} in the checkpoint's format (FieldCodec.from_record), which
train_joint.py / eval_joint.py read with the opt-in --transforms-from, plus the pooled constants and an A -> B table.
--identity writes the source's records unchanged (arm A as a file, to check the round trip).

  python scripts/joint/global_norm_transforms.py --source $AE/Ariadne_public_fields_geo/config.json \\
      --datasets riemann2d,pdebench_cns2d,well_tgc64 --out $SCRATCH/ariadne/normalization_test/transforms_B.json
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
from pathlib import Path

from ariadne.joint.format import JointDataset, default_root, write_json_atomic
from ariadne.joint.transforms import manifest_md5

# One vocabulary for the compressible-flow family (and the velocity-only sets that could widen the velocity pool).
# Cloud-shock stores conserved variables (rho, mx, my, mz, E) and is left out.
VOCAB = {
    "riemann2d": {"rho": "density", "u": "velocity_x", "v": "velocity_y", "p": "pressure"},
    "pdebench_cns2d": {"density": "density", "pressure": "pressure", "Vx": "velocity_x", "Vy": "velocity_y"},
    "well_tgc64": {"density": "density", "pressure": "pressure", "temperature": "temperature",
                   "velocity_x": "velocity_x", "velocity_y": "velocity_y", "velocity_z": "velocity_z"},
    "ieu2d_gauss": {"u": "velocity_x", "v": "velocity_y"},
    "shear3d": {"u": "velocity_x", "v": "velocity_y", "w": "velocity_z"},
    "gencfd_tg3d": {"u": "velocity_x", "v": "velocity_y", "w": "velocity_z"},
}


def load_source(path):
    p = Path(path)
    if p.suffix == ".json":
        cfg = json.loads(p.read_text())
    else:
        import torch
        cfg = torch.load(p, map_location="cpu", weights_only=False)["config"]
    return cfg, hashlib.md5(p.read_bytes()).hexdigest()


def zmax(st, center, scale):
    if not st or st.get("n", 0) == 0:
        return None
    return float(max(abs(st["max"] - center), abs(st["min"] - center)) / scale)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="arm A: a train_joint.py run's config.json (or checkpoint)")
    ap.add_argument("--datasets", required=True, help="comma list: the pool (every one must be in VOCAB)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", choices=["equal", "points"], default="equal")
    ap.add_argument("--moments", choices=["norm", "stats"], default="norm")
    ap.add_argument("--identity", action="store_true", help="write the source's records unchanged (arm A)")
    ap.add_argument("--joint-root", default=None, help="manifests (default $JOINT_ROOT or the joint cache)")
    args = ap.parse_args()

    cfg, src_md5 = load_source(args.source)
    names = [n for n in args.datasets.split(",") if n]
    root = args.joint_root or str(default_root())
    missing = [n for n in names if n not in cfg["transforms"] or n not in VOCAB]
    if missing:
        raise SystemExit(f"no source record or no vocabulary entry for {missing}")
    spec = cfg.get("transform_spec") or {}
    rule = tuple(spec.get("rule") or ("asinh", 8.0))
    thr = float(spec.get("threshold", 100.0))
    overrides = spec.get("fields") or {}
    mans = {n: JointDataset(n, root=root).manifest for n in names}
    src = {n: cfg["transforms"][n] for n in names}
    for n in names:
        if src[n]["manifest_md5"] != manifest_md5(JointDataset(n, root=root)):
            raise SystemExit(f"{n}: the source record's manifest md5 differs from {root}/{n}/manifest.json")
        if set(src[n]["fields"]) != set(VOCAB[n]):
            raise SystemExit(f"{n}: fields {sorted(src[n]['fields'])} vs vocabulary {sorted(VOCAB[n])}")

    # ── pooled constants per variable ────────────────────────────────────────
    members = {}
    for n in names:
        for f, v in VOCAB[n].items():
            r, st = src[n]["fields"][f], mans[n]["stats"][f]
            mu, sd = ((r["center"], r["scale"]) if args.moments == "norm" else (st["mean"], st["std"]))
            members.setdefault(v, []).append(dict(dataset=n, field=f, mean=float(mu), std=float(sd), n=int(st["n"])))
    variables = {}
    for v, ms in members.items():
        w = [1.0 if args.weights == "equal" else float(m["n"]) for m in ms]
        w = [x / sum(w) for x in w]
        c = sum(wk * m["mean"] for wk, m in zip(w, ms))
        s = math.sqrt(sum(wk * (m["std"] ** 2 + (m["mean"] - c) ** 2) for wk, m in zip(w, ms)))
        for wk, m in zip(w, ms):
            m["weight"] = wk
        variables[v] = dict(center=c, scale=s, members=ms)

    # ── per-dataset records ──────────────────────────────────────────────────
    out_tf, changes = {}, {}
    for n in names:
        rec = json.loads(json.dumps(src[n]))
        if not args.identity:
            for f, r in rec["fields"].items():
                v = VOCAB[n][f]
                c, s = variables[v]["center"], variables[v]["scale"]
                zm = zmax(mans[n]["stats"].get(f, {}), c, s)
                key = f"{n}/{f}"
                if key in overrides:
                    kind, cc = overrides[key][0], overrides[key][1]
                    srcname = "override"
                elif zm is not None and zm > thr:
                    kind, cc = rule[0], rule[1]
                    srcname = "rule"
                else:
                    kind, cc, srcname = "none", None, "default"
                if kind not in ("none", "asinh"):
                    raise SystemExit(f"{key}: kind {kind} not supported here")
                a = src[n]["fields"][f]
                changes.setdefault(n, {})[f] = dict(
                    variable=v, center_A=a["center"], scale_A=a["scale"], kind_A=a["kind"], c_A=a["c"], zmax_A=a["zmax"],
                    center_B=c, scale_B=s, kind_B=kind, c_B=float(cc) if cc is not None else None, zmax_B=zm,
                    dataset_mean_in_B=(a["center"] - c) / s, dataset_std_in_B=a["scale"] / s)
                rec["fields"][f] = dict(kind=kind, c=float(cc) if cc is not None else None, center=c, scale=s, zmax=zm,
                                        stats_split=r.get("stats_split"), threshold=thr, source=srcname, variable=v,
                                        norm="global per variable")
            rec["spec"] = (rec.get("spec") or "") + ";global-per-variable"
        out_tf[n] = rec
    doc = dict(kind="global_norm_transforms" if not args.identity else "identity_transforms",
               created=_dt.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
               script="scripts/joint/global_norm_transforms.py", source=str(Path(args.source).resolve()),
               source_md5=src_md5, datasets=names, weights=args.weights, moments=args.moments,
               rule=dict(kind=rule[0], c=rule[1], threshold=thr), variables=None if args.identity else variables,
               changes=changes or None, transforms=out_tf, transform_spec=spec)
    write_json_atomic(args.out, doc)
    print(f"[global_norm] {'identity (arm A)' if args.identity else 'arm B'} -> {args.out}")
    if not args.identity:
        for v, d in variables.items():
            print(f"  {v:12s} center {d['center']:.6g} scale {d['scale']:.6g}  <- " +
                  ", ".join(f"{m['dataset']}/{m['field']} ({m['mean']:.4g} +- {m['std']:.4g}, w {m['weight']:.3f})"
                            for m in d["members"]))
        for n, fs in changes.items():
            for f, c in fs.items():
                print(f"  {n:15s} {f:12s} A ({c['center_A']:.4g}, {c['scale_A']:.4g}, {c['kind_A']}, |z|max "
                      f"{c['zmax_A']:.4g}) -> B ({c['center_B']:.4g}, {c['scale_B']:.4g}, {c['kind_B']}, |z|max "
                      f"{c['zmax_B']:.4g}); dataset in B units: mean {c['dataset_mean_in_B']:+.4f}, std "
                      f"{c['dataset_std_in_B']:.4g}")


if __name__ == "__main__":
    main()
