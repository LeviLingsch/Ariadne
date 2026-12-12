"""Per-field value transforms of the joint tokenizer (JOINT_TRAINER_DESIGN.md section 3).

Every field is first normalised with its manifest `norm` (center, scale):   z = (x - center) / scale.
Heavy-tailed fields then get a compression y = T(z); the model sees y, the training loss is L1 in y, metrics are
computed after the exact inverse, in physical units.

Kinds (all invertible, C-infinity, slope 1 at the origin of their argument):
  none    y = z
  asinh   y = c * asinh(z / c)                     inverse  z = c * sinh(y / c)
  log1p   y = c * log1p((z - z0) / c)              inverse  z = z0 + c * expm1(y / c)
          for NON-NEGATIVE fields only (stats-split min >= 0): z0 = (x0 - center) / scale with the physical lower
          bound x0 = 0, i.e. y = c * log1p(x / (c * scale)). One-sided: the zeros of a sparse field map to y = 0 and
          the compression starts at x = c * scale. Values below x0 (only f16 rounding of the train shards can make
          them) are projected to x0 before the transform; the round trip is exact on x >= x0.

Legacy rule (the default, bit-identical records to the 30 Sep check run): a field gets asinh with c = 8 iff |z|max over
the manifest's STATISTICS split (train for role: train, calib for role: heldout, never test) exceeds `threshold` = 100.
On the 30 Sep 2026 manifests this selects 15 fields of 5 training datasets (ewa3d_seismic velocity_E/N/Z,
seq2d_squarecloud s_xx/s_yy/s_xy, shift_crash effective_plastic_strain, team7_cc all 6 B, drivaernet pressure / wss_y)
and no held-out field.

Transform spec (train_joint.py --transform-spec; the parsed spec and every per-field record go into the checkpoint):
comma-separated entries  <selector>=<value>
  rule=<kind>[:<c>]          kind for every field the threshold rule selects (default asinh:8)
  threshold=<t>              the rule's |z|max threshold (default 100)
  <dataset>/<field>=<kind>[:<c>]   one field, overrides the rule (kind none | asinh:<c> | log1p:<c>)
Examples:  "rule=asinh:8" (= legacy)   "rule=asinh:32"
           "rule=asinh:32,shift_crash/effective_plastic_strain=log1p:1"
The rule's field SELECTION always comes from the manifest statistics (never recomputed from the data the trainer
actually draws, e.g. after a train_exclude), so the selected field set is the same for every spec.

eval_joint.py uses the checkpoint's records for trained datasets and the legacy rule for held-out ones.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ASINH_C = 8.0
THRESHOLD = 100.0
KINDS = ("none", "asinh", "log1p")
KIND_CODE = {"none": 0, "asinh": 1, "log1p": 2}


def manifest_md5(ds):
    p = Path(ds.dir) / "manifest.json"
    return hashlib.md5(p.read_bytes()).hexdigest()


def field_zmax(manifest, field):
    """|z|max of `field` over the manifest's statistics split (None if the field has no valid values)."""
    st = manifest["stats"].get(field, {})
    if not st or st.get("n", 0) == 0:
        # rebuilt manifests without the statistics split (finalize --norm-from) carry the restored |z|max; every
        # other manifest has no `norm_restored` and is unchanged
        rz = (((manifest.get("norm_restored") or {}).get("fields") or {}).get(field) or {}).get("zmax")
        return None if rz is None else float(rz)
    c, s = manifest["norm"][field]
    return float(max(abs(st["max"] - c), abs(st["min"] - c)) / s)


def decide(manifest, threshold=THRESHOLD, c=ASINH_C):
    """{field: record} for every dynamic and static field of a dataset manifest (the legacy rule of the docstring)."""
    out = {}
    for f in list(manifest["fields"]) + list(manifest.get("static_fields") or []):
        center, scale = (float(v) for v in manifest["norm"][f])
        zm = field_zmax(manifest, f)
        kind = "asinh" if (zm is not None and zm > threshold) else "none"
        out[f] = dict(kind=kind, c=float(c) if kind == "asinh" else None, center=center, scale=scale,
                      zmax=zm, stats_split=manifest.get("stats_split"), threshold=float(threshold))
    return out


# ──────────────────────────────────────────────────────────────────────────────
# transform spec
# ──────────────────────────────────────────────────────────────────────────────
def _kind_value(v, where):
    parts = str(v).strip().split(":")
    kind = parts[0].strip()
    if kind not in KINDS:
        raise ValueError(f"transform spec {where}: unknown kind {kind!r} (use none | asinh:<c> | log1p:<c>)")
    if kind == "none":
        if len(parts) > 1:
            raise ValueError(f"transform spec {where}: 'none' takes no parameter")
        return ("none", None)
    if len(parts) != 2:
        raise ValueError(f"transform spec {where}: {kind} needs a parameter, e.g. {kind}:8")
    c = float(parts[1])
    if not (np.isfinite(c) and c > 0):
        raise ValueError(f"transform spec {where}: c must be > 0 (got {parts[1]})")
    return (kind, c)


class TransformSpec:
    """Parsed --transform-spec (see the module docstring). TransformSpec.parse(None) is the legacy rule."""

    def __init__(self, rule=("asinh", ASINH_C), threshold=THRESHOLD, fields=None, text=None):
        self.rule, self.threshold = (rule[0], rule[1]), float(threshold)
        self.fields = dict(fields or {})                   # (dataset, field) -> (kind, c)
        self.text = text

    @classmethod
    def parse(cls, text):
        if text is None or str(text).strip() in ("", "legacy"):
            return cls(text=None)
        rule, thr, fields = ("asinh", ASINH_C), THRESHOLD, {}
        for tok in str(text).split(","):
            tok = tok.strip()
            if not tok:
                continue
            if "=" not in tok:
                raise ValueError(f"transform spec entry {tok!r}: expected <selector>=<value>")
            k, v = (s.strip() for s in tok.split("=", 1))
            if k == "rule":
                rule = _kind_value(v, tok)
            elif k == "threshold":
                thr = float(v)
            elif "/" in k:
                ds, f = (s.strip() for s in k.split("/", 1))
                if (ds, f) in fields:
                    raise ValueError(f"transform spec: {k} given twice")
                fields[(ds, f)] = _kind_value(v, tok)
            else:
                raise ValueError(f"transform spec entry {tok!r}: selector must be rule, threshold or <dataset>/<field>")
        return cls(rule, thr, fields, text=str(text))

    @property
    def is_legacy(self):
        return self.text is None

    def canonical(self):
        kv = lambda k: k[0] if k[0] == "none" else f"{k[0]}:{k[1]:g}"          # noqa: E731
        parts = [f"rule={kv(self.rule)}", f"threshold={self.threshold:g}"]
        parts += [f"{d}/{f}={kv(k)}" for (d, f), k in sorted(self.fields.items())]
        return ",".join(parts)

    def to_dict(self):
        return dict(text=self.text, canonical=self.canonical(), rule=list(self.rule), threshold=self.threshold,
                    fields={f"{d}/{f}": list(k) for (d, f), k in sorted(self.fields.items())})

    def datasets(self):
        return sorted({d for d, _ in self.fields})

    def decide(self, manifest, dataset):
        """{field: record} for one dataset under this spec. The legacy spec returns decide()'s records unchanged."""
        if self.is_legacy:
            return decide(manifest, THRESHOLD, ASINH_C)
        names = list(manifest["fields"]) + list(manifest.get("static_fields") or [])
        for (d, f) in self.fields:
            if d == dataset and f not in names:
                raise ValueError(f"transform spec: {dataset} has no field {f!r} (fields {names})")
        out = {}
        for f in names:
            center, scale = (float(v) for v in manifest["norm"][f])
            zm = field_zmax(manifest, f)
            by_rule = zm is not None and zm > self.threshold
            src = "override" if (dataset, f) in self.fields else ("rule" if by_rule else "default")
            kind, c = self.fields.get((dataset, f), self.rule if by_rule else ("none", None))
            r = dict(kind=kind, c=float(c) if kind != "none" else None, center=center, scale=scale, zmax=zm,
                     stats_split=manifest.get("stats_split"), threshold=float(self.threshold), source=src)
            if kind == "log1p":
                st = manifest["stats"].get(f, {})
                if not st or st.get("n", 0) == 0 or float(st["min"]) < 0.0:
                    raise ValueError(f"transform spec: log1p needs a non-negative field; {dataset}/{f} has "
                                     f"stats-split min {st.get('min')}")
                r["x0"] = 0.0
                r["z0"] = (0.0 - center) / scale
            out[f] = r
        return out


# ──────────────────────────────────────────────────────────────────────────────
# codec
# ──────────────────────────────────────────────────────────────────────────────
class FieldCodec:
    """Physical values <-> model space y for the fields of one dataset. Construct from a JointDataset (rule / spec) or
    from a recorded dict (checkpoint). All numpy maths in float64; outputs float32 unless asked otherwise."""

    def __init__(self, records, dataset=None, md5=None, spec=None):
        self.records = {f: dict(r) for f, r in records.items()}
        self.dataset, self.md5, self.spec = dataset, md5, spec
        for f, r in self.records.items():
            if r["kind"] not in KINDS:
                raise ValueError(f"{dataset}/{f}: unknown transform kind {r['kind']!r}")

    @classmethod
    def from_dataset(cls, ds, threshold=THRESHOLD, c=ASINH_C, spec=None):
        """spec: None (legacy rule with threshold / c) | TransformSpec | spec string."""
        if spec is not None and not isinstance(spec, TransformSpec):
            spec = TransformSpec.parse(spec)
        if spec is None or spec.is_legacy:
            return cls(decide(ds.manifest, threshold, c), dataset=ds.name, md5=manifest_md5(ds))
        return cls(spec.decide(ds.manifest, ds.name), dataset=ds.name, md5=manifest_md5(ds), spec=spec.canonical())

    def record(self):
        rec = dict(dataset=self.dataset, manifest_md5=self.md5, fields=self.records)
        if self.spec is not None:
            rec["spec"] = self.spec
        return rec

    @classmethod
    def from_record(cls, rec):
        if rec.get("item_norm"):      # opt-in per-item constants (normalization test arms C / D; joint/item_norm.py)
            from ariadne.joint.item_norm import ItemNormCodec
            return ItemNormCodec.from_record(rec)
        return cls(rec["fields"], dataset=rec.get("dataset"), md5=rec.get("manifest_md5"), spec=rec.get("spec"))

    def transformed(self):
        return [f for f, r in self.records.items() if r["kind"] != "none"]

    def describe(self, f):
        r = self.records[f]
        return "none" if r["kind"] == "none" else f"{r['kind']} c={r['c']:g}"

    # ── numpy ────────────────────────────────────────────────────────────────
    def z_to_y(self, f, z):
        r = self.records[f]
        z = np.asarray(z, np.float64)
        k = r["kind"]
        if k == "none":
            return z
        c = r["c"]
        if k == "asinh":
            return c * np.arcsinh(z / c)
        z0 = r["z0"]
        return c * np.log1p(np.maximum(z - z0, 0.0) / c)          # log1p: projected onto x >= x0

    def y_to_z(self, f, y):
        r = self.records[f]
        y = np.asarray(y, np.float64)
        k = r["kind"]
        if k == "none":
            return y
        c = r["c"]
        if k == "asinh":
            return c * np.sinh(y / c)
        return r["z0"] + c * np.expm1(y / c)

    def forward(self, f, x, dtype=np.float32):
        """physical -> y."""
        r = self.records[f]
        z = (np.asarray(x, np.float64) - r["center"]) / r["scale"]
        return self.z_to_y(f, z).astype(dtype)

    def inverse(self, f, y, dtype=np.float64):
        """y -> physical."""
        r = self.records[f]
        return (r["center"] + r["scale"] * self.y_to_z(f, y)).astype(dtype)

    def forward_fields(self, fields, x, axis=-1, dtype=np.float32):
        """x with a field axis (len(fields)) -> y, per field."""
        x = np.asarray(x)
        out = np.empty(x.shape, dtype)
        xs = np.moveaxis(x, axis, 0)
        os_ = np.moveaxis(out, axis, 0)
        for k, f in enumerate(fields):
            os_[k] = self.forward(f, xs[k], dtype)
        return out

    # ── torch (eval / validation on the GPU, float64) ────────────────────────
    def inverse_torch(self, f, y):
        import torch
        r = self.records[f]
        y = y.to(torch.float64)
        k = r["kind"]
        if k == "none":
            z = y
        elif k == "asinh":
            z = r["c"] * torch.sinh(y / r["c"])
        else:
            z = r["z0"] + r["c"] * torch.expm1(y / r["c"])
        return r["center"] + r["scale"] * z

    def params(self, f):
        """(kind code 0 none / 1 asinh / 2 log1p, c, center, scale, z0) as floats (vectorised per-window inverse)."""
        r = self.records[f]
        return (float(KIND_CODE[r["kind"]]), float(r["c"] or 1.0), r["center"], r["scale"], float(r.get("z0") or 0.0))


def inverse_torch_vec(y, kind, c, center, scale, z0=None):
    """Vectorised inverse: y (P,) and per-point parameter tensors of the same shape -> physical (float64).
    kind: 0 none, 1 asinh, 2 log1p (the legacy call passes is_asinh in {0, 1} and no z0)."""
    import torch
    y = y.to(torch.float64)
    z = torch.where(kind == 1, c * torch.sinh(y / c), y)
    if z0 is not None:
        z = torch.where(kind == 2, z0 + c * torch.expm1(y / c), z)
    return center + scale * z


def summary_lines(codecs):
    """Human-readable list of the transformed fields per dataset (training log)."""
    out = []
    for name, cd in codecs.items():
        tf = cd.transformed()
        if tf:
            out.append(f"{name}: " + ", ".join(f"{f} [{cd.describe(f)}] (|z|max {cd.records[f]['zmax']:.3g} -> |y|max "
                                                 f"{float(np.abs(cd.z_to_y(f, cd.records[f]['zmax']))):.3g})"
                                                 for f in tf))
    return out


def dumps(codecs):
    return json.dumps({n: cd.record() for n, cd in codecs.items()}, indent=1)
