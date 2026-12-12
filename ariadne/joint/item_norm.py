"""Per-item value transforms: arms C and D of the normalization test (renders/normalization_test, 2 Nov 2026).

Opt-in; grids, and since 3 Nov 2026 point items (for_item field_axis=1, windows.PointItem). Arm A normalizes a dataset's field with one (center, scale), arm B with one per physical
variable. These two arms normalize every item's field with its own constants, which then travel with the tokens as
side information:
  C  mode 'sample'   the item's own statistics of that field;
  D  mode 'initial'  the statistics of its trajectory's initial frame (time index 0 of the same member). They are
                     known when a rollout starts, so a downstream operator never has to predict them.
The statistics follow the field's per-dataset rule (the registry `stats` entry): mean / std, or for 'clipped' fields
(TGC density and pressure) the mean / std of the values winsorized to their 0.1 / 99.9 % quantiles, as
format.FieldStats.summary computes them for a whole split. The scale is floored at floor_frac x the field's
per-dataset scale (arm A's), so near-constant frames do not blow up. The asinh rule of the per-dataset transform
decides the kind per (dataset, field) from the TRAINING split's per-item |z|max (scripts/joint/item_norm_tables.py).

The codec offers the FieldCodec interface the trainer's bookkeeping uses (records / transformed / describe / z_to_y /
record), but no item-free forward or inverse: DatasetSource.grid_field calls for_component(field, x, member) and
eval_joint calls for_item(item). Both return a plain FieldCodec with that item's constants, and the training windows
carry them in meta["norm"], so validation inverts every window with its own constants.
"""
from __future__ import annotations

import numpy as np

from ariadne.joint.transforms import FieldCodec

MODES = ("sample", "initial")


def robust_stats(x, rule):
    """(center, std) of one field's values in float64: 'standard' = mean / std; 'clipped' = mean / std after
    winsorizing to the field's own 0.1 / 99.9 % quantiles. Non-finite values are ignored."""
    v = np.asarray(x, np.float64).ravel()
    v = v[np.isfinite(v)]
    if v.size == 0:
        return 0.0, 0.0
    if rule == "clipped":
        lo, hi = np.quantile(v, [0.001, 0.999])
        v = np.clip(v, lo, hi)
    elif rule != "standard":
        raise ValueError(f"unknown statistics rule {rule!r} (standard | clipped)")
    return float(v.mean()), float(v.std())


class ItemNormCodec:
    """Per-item constants for one dataset (see the module docstring). rec = a transforms record with an "item_norm"
    entry (FieldCodec.from_record dispatches here)."""

    def __init__(self, rec):
        self.rec = rec
        self.dataset, self.md5, self.spec = rec.get("dataset"), rec.get("manifest_md5"), rec.get("spec")
        inn = rec["item_norm"]
        self.mode = inn["mode"]
        if self.mode not in MODES:
            raise ValueError(f"item_norm mode {self.mode!r} (sample | initial)")
        self.floor_frac = float(inn["floor_frac"])
        self.order = list(inn["field_order"])
        self.records = {f: dict(r) for f, r in rec["fields"].items()}
        self._dataset_codec = FieldCodec(self.records, dataset=self.dataset, md5=self.md5)
        if self.mode == "initial":
            z = np.load(inn["table"])
            if list(z["fields"].astype(str)) != self.order:
                raise ValueError(f"{self.dataset}: initial-frame table fields {list(z['fields'])} != {self.order}")
            self._row = {int(m): k for k, m in enumerate(z["member"])}
            self._c0, self._s0 = np.asarray(z["center"], np.float64), np.asarray(z["std"], np.float64)

    @classmethod
    def from_record(cls, rec):
        return cls(rec)

    def record(self):
        return dict(self.rec)

    # ── the FieldCodec bookkeeping interface (dataset level) ─────────────────
    def transformed(self):
        return self._dataset_codec.transformed()

    def describe(self, f):
        return f"{self._dataset_codec.describe(f)}, per-item constants ({self.mode})"

    def z_to_y(self, f, z):
        return self._dataset_codec.z_to_y(f, z)

    def y_to_z(self, f, y):
        return self._dataset_codec.y_to_z(f, y)

    def _no_item(self, *a, **k):
        raise NotImplementedError(f"{self.dataset}: per-item value transforms need the item (for_component / for_item); "
                                  "point datasets and static fields are not supported")

    forward = inverse = forward_fields = inverse_torch = params = _no_item

    # ── per item ─────────────────────────────────────────────────────────────
    def base_constants(self, f):
        """The field's per-dataset (center, scale), for fields an item does not carry (invalid)."""
        r = self.records[f]
        return float(r.get("base_center", r["center"])), float(r.get("base_scale", r["scale"]))

    def constants(self, f, x=None, member=None):
        """(center, floored scale) of field f of one item: its own statistics (sample) or its trajectory's initial
        frame (initial)."""
        r = self.records[f]
        if self.mode == "sample":
            c, s = robust_stats(x, r["rule"])
        else:
            k = self._row.get(int(member))
            if k is None:
                raise KeyError(f"{self.dataset}: member {member} has no initial-frame statistics")
            j = self.order.index(f)
            c, s = float(self._c0[k, j]), float(self._s0[k, j])
        return c, max(s, self.floor_frac * float(r["base_scale"]))

    def _codec(self, consts):
        recs = {}
        for f, (c, s) in consts.items():
            r = self.records[f]
            recs[f] = dict(kind=r["kind"], c=r["c"], center=c, scale=s, zmax=r.get("zmax"),
                           stats_split=r.get("stats_split"), threshold=r.get("threshold"), source=r.get("source"))
        return FieldCodec(recs, dataset=self.dataset, md5=self.md5)

    def for_component(self, f, x, member):
        """A FieldCodec for one field of one item (x = its physical values)."""
        return self._codec({f: self.constants(f, x, member)})

    def for_item(self, it, split=None, field_axis=0):
        """A FieldCodec with the constants of every valid field of one item (JointDataset.item(...) dict). field_axis
        1 (opt-in, 3 Nov 2026): point items (values (N, F)); every field then gets a record, the invalid ones the
        per-dataset constants, so forward_fields over all fields works (windows.PointItem)."""
        x, valid = it["values"], it["valid"]
        if field_axis == 0:
            return self._codec({f: self.constants(f, x[fi], it["member"]) for fi, f in enumerate(self.order)
                                if valid[fi]})
        return self._codec({f: (self.constants(f, x[:, fi], it["member"]) if valid[fi] else self.base_constants(f))
                            for fi, f in enumerate(self.order)})
