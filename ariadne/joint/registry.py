"""Loader for ariadne/joint/registry.yaml plus the split / subsampling rules every converter uses.

    from ariadne.joint.registry import load_registry, resolve_split, subsample_members, subsample_times
    reg = load_registry()
    e = reg["cone2d"]                              # merged over defaults (dict)
    reg.names("type:mesh2d"), reg.names("role:train"), reg.names("all"), reg.names("cone2d,nasa_crm")
    members = resolve_split(e, ids=np.arange(132))            # {split: sorted ids}
    keep = subsample_members(members["train"], e["subsample"]["train"].get("members", "all"))
    times = subsample_times(41, e["subsample"]["train"].get("times", "all"))

Split rules (ids = the converter's sorted list of sample ids; ints unless the rule says otherwise):
  ranges            split: [a, b) of member INDICES (the id values); calib may be {n, seed, from: [a, b]}
  ranges_sorted     as ranges but [a, b) are POSITIONS in the sorted ids
  random_perm       ariadne.dataloader.dataloader._split_members(len(ids), val_frac, test_frac, seed) on positions
  contiguous_train  _split_members_contiguous(len(ids), n_train) on positions (train first, rest halved val/test)
  last_n            test = last `test` ids, val = the `val` before them, train = the rest (after `exclude`)
  value_ranges      member with key k in [a, b) (keys = per-id integer key, e.g. NACA perturbation id)
  rank_ranges       ranks of the sorted unique keys in [a, b) (all ids sharing a key share the split)
  seeded_counts     default_rng(seed).permutation(len(ids)): first `test` -> test, next `calib`/`val` -> ..., rest train
  seeded_groups     as seeded fractions over sorted unique GROUP keys (test_frac, val_frac), ids follow their group
  official_or_seeded  the converter passes official={split: [ids]} if it has the lists, else `seeded` fractions
  nasa_crm_dirs, well_split  dataset-specific (NASACRMSource / The Well split variable): see well_split_members
"""
from __future__ import annotations

import copy
import os
from pathlib import Path

import numpy as np
import yaml

from ariadne.dataloader.dataloader import _split_members, _split_members_contiguous

REGISTRY_PATH = Path(__file__).resolve().parent / "registry.yaml"
TYPES = ("grid2d", "grid3d", "mesh2d", "surface3d", "volume3d")
ROLES = ("train", "heldout")
READERS = ("grid_nc", "vtkhdf", "h5_schema", "vtu")
REQUIRED = ("type", "role", "kind", "reader", "source", "fields", "dim", "split", "subsample", "budget_gb")


def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


class Registry:
    def __init__(self, raw, path):
        self.path = str(path)
        self.raw = raw
        self.defaults = raw.get("defaults", {})
        self.budget = raw.get("budget", {})
        self.groups = raw.get("groups", {})
        self.datasets = {}
        for name, e in raw["datasets"].items():
            m = _merge(self.defaults, e)
            m["name"] = name
            self.datasets[name] = m
        self.validate()

    def __getitem__(self, name):
        if name not in self.datasets:
            raise KeyError(f"dataset {name!r} not in {self.path}")
        return self.datasets[name]

    def __contains__(self, name):
        return name in self.datasets

    def __iter__(self):
        return iter(self.datasets)

    def splits_of(self, name):
        e = self[name]
        return ["train", "val", "test"] if e["role"] == "train" else ["test", "calib"]

    def stats_split(self, name):
        return "train" if self[name]["role"] == "train" else "calib"

    def names(self, selector="all"):
        """all | role:<train|heldout> | type:<type> | group:<g> | <g> | comma list of any of these / names."""
        out = []
        for tok in str(selector).split(","):
            tok = tok.strip()
            if not tok:
                continue
            if tok == "all":
                sel = list(self.datasets)
            elif tok.startswith("role:"):
                sel = [n for n, e in self.datasets.items() if e["role"] == tok[5:]]
            elif tok.startswith("type:"):
                sel = [n for n, e in self.datasets.items() if e["type"] == tok[5:]]
            elif tok.startswith("group:") or tok in self.groups:
                sel = list(self.groups[tok.split(":", 1)[-1]])
            elif tok in self.datasets:
                sel = [tok]
            else:
                raise KeyError(f"unknown dataset / selector {tok!r}")
            out += [n for n in sel if n not in out]
        return out

    def validate(self):
        errs = []
        for n, e in self.datasets.items():
            for k in REQUIRED:
                if k not in e:
                    errs.append(f"{n}: missing {k}")
            if e.get("type") not in TYPES:
                errs.append(f"{n}: bad type {e.get('type')}")
            if e.get("role") not in ROLES:
                errs.append(f"{n}: bad role {e.get('role')}")
            if e.get("reader") not in READERS and "converter" not in e:
                errs.append(f"{n}: bad reader {e.get('reader')}")
            if e.get("kind") == "grid" and len(e.get("grid_shape") or []) != e.get("dim"):
                errs.append(f"{n}: grid_shape / dim mismatch")
            if e.get("kind") == "points" and e.get("geometry") not in ("fixed", "per_sample", "per_step", "per_frame"):
                errs.append(f"{n}: points dataset needs geometry")
            splits = ["train", "val", "test"] if e.get("role") == "train" else ["test", "calib"]
            for sp in splits:
                if sp not in (e.get("subsample") or {}):
                    errs.append(f"{n}: subsample.{sp} missing")
                if sp not in (e.get("budget_gb") or {}):
                    errs.append(f"{n}: budget_gb.{sp} missing")
        for g, names in self.groups.items():
            for x in names:
                if x not in self.datasets:
                    errs.append(f"group {g}: unknown {x}")
        if errs:
            raise ValueError("registry errors:\n  " + "\n  ".join(errs))

    def budget_table(self):
        rows = []
        for n, e in self.datasets.items():
            b = e["budget_gb"]
            rows.append(dict(name=n, type=e["type"], role=e["role"], train=b.get("train", 0.0), val=b.get("val", 0.0),
                             test=b.get("test", 0.0), calib=b.get("calib", 0.0)))
        return rows


def load_registry(path=None):
    p = Path(path) if path else Path(os.environ.get("JOINT_REGISTRY", REGISTRY_PATH))
    with open(p) as f:
        raw = yaml.safe_load(f)
    return Registry(raw, p)


# ──────────────────────────────────────────────────────────────────────────────
# Splits
# ──────────────────────────────────────────────────────────────────────────────
def _draw(pool, spec):
    """spec [a, b] -> the ids of pool in [a, b); {n, seed, from: [a, b]} -> n seeded draws from that range."""
    pool = np.asarray(pool)
    if isinstance(spec, dict):
        lo, hi = spec.get("from", [pool.min(), pool.max() + 1])
        cand = pool[(pool >= lo) & (pool < hi)]
        n = min(int(spec["n"]), len(cand))
        return np.sort(np.random.default_rng(int(spec.get("seed", 0))).choice(cand, size=n, replace=False))
    lo, hi = spec
    return pool[(pool >= lo) & (pool < hi)]


def resolve_split(entry, ids=None, keys=None, official=None, codes=None):
    """-> {split: np.ndarray of ids (sorted)} for the dataset's split rule (module docstring).

    ids   sorted sample ids (default arange(entry['n_members']))
    keys  per-id key for value_ranges / rank_ranges / seeded_groups (aligned with ids)
    official  {split: ids} for official_or_seeded when the official lists exist
    codes per-id split names for well_split (e.g. ['train', 'valid', 'test'][code])"""
    sp = dict(entry["split"])
    rule = sp["rule"]
    role = entry.get("role", "train")
    if ids is None:
        if "n_members" not in entry:
            raise ValueError(f"{entry.get('name')}: rule {rule} needs ids (no n_members in the registry)")
        ids = np.arange(int(entry["n_members"]))
    ids = np.asarray(ids)
    if len(ids) > 1 and not (ids[1:] > ids[:-1]).all():
        raise ValueError("ids must be sorted and unique")
    excl = sp.get("exclude")
    if excl:
        ex = np.asarray(excl, dtype=ids.dtype)
        keep = ~np.isin(ids, ex)
        ids = ids[keep]
        if keys is not None:
            keys = np.asarray(keys)[keep]
    names = ["train", "val", "test"] if role == "train" else ["test", "calib"]
    n = len(ids)
    out = {}
    if rule == "ranges":
        for s in names:
            out[s] = _draw(ids, sp[s])
    elif rule == "ranges_sorted":
        pos = np.arange(n)
        for s in names:
            out[s] = ids[_draw(pos, sp[s])]
    elif rule == "random_perm":
        tr, va, te = _split_members(n, float(sp["val_frac"]), float(sp["test_frac"]), int(sp.get("seed", 0)))
        out = {"train": ids[np.sort(tr)], "val": ids[np.sort(va)], "test": ids[np.sort(te)]}
    elif rule == "contiguous_train":
        tr, va, te = _split_members_contiguous(n, int(sp["n_train"]))
        out = {"train": ids[tr], "val": ids[va], "test": ids[te]}
    elif rule == "last_n":
        nt, nv = int(sp.get("test", 0)), int(sp.get("val", 0))
        out = {"test": ids[n - nt:], "val": ids[n - nt - nv:n - nt], "train": ids[:n - nt - nv]}
    elif rule == "value_ranges":
        if keys is None:
            raise ValueError("value_ranges needs keys")
        k = np.asarray(keys)
        for s in names:
            lo, hi = sp[s]
            out[s] = ids[(k >= lo) & (k < hi)]
    elif rule == "rank_ranges":
        if keys is None:
            raise ValueError("rank_ranges needs keys")
        k = np.asarray(keys)
        uk = np.unique(k)
        rank = np.searchsorted(uk, k)
        for s in names:
            lo, hi = sp[s]
            out[s] = ids[(rank >= lo) & (rank < hi)]
    elif rule == "seeded_counts":
        perm = np.random.default_rng(int(sp.get("seed", 0))).permutation(n)
        o = 0
        for s in [x for x in ("test", "calib", "val") if x in sp]:
            c = int(sp[s])
            out[s] = np.sort(ids[perm[o:o + c]])
            o += c
        if role == "train":
            out["train"] = np.sort(ids[perm[o:]])
    elif rule in ("seeded_groups", "official_or_seeded"):
        if rule == "official_or_seeded" and official:
            out = {s: np.sort(np.intersect1d(ids, np.asarray(official[s]))) for s in names}
        else:
            par = sp if rule == "seeded_groups" else sp["seeded"]
            g = np.asarray(keys) if (rule == "seeded_groups" and keys is not None) else ids
            ug = np.unique(g)
            perm = np.random.default_rng(int(par.get("seed", 0))).permutation(len(ug))
            nte = int(round(float(par.get("test_frac", 0)) * len(ug)))
            nva = int(round(float(par.get("val_frac", 0)) * len(ug)))
            grp = {"test": ug[perm[:nte]], "val": ug[perm[nte:nte + nva]], "train": ug[perm[nte + nva:]]}
            out = {s: ids[np.isin(g, grp[s])] for s in grp}
    elif rule == "well_split":
        if codes is None:
            raise ValueError("well_split needs codes (per-member split names from the file's split variable)")
        c = np.asarray(codes)
        out["test"] = ids[np.isin(c, sp["test"])]
        cal = sp["calib"]
        pool = ids[np.isin(c, cal["from_codes"])]
        m = min(int(cal["n"]), len(pool))
        out["calib"] = np.sort(np.random.default_rng(int(cal.get("seed", 0))).choice(pool, size=m, replace=False))
    elif rule == "nasa_crm_dirs":
        raise NotImplementedError("nasa_crm_dirs: use pointcloud_patches.NASACRMSource(...).files")
    else:
        raise ValueError(f"unknown split rule {rule!r}")
    _check_disjoint(out)
    return {s: np.asarray(v) for s, v in out.items()}


def _check_disjoint(out):
    seen = {}
    for s, v in out.items():
        for x in np.asarray(v).tolist():
            if x in seen:
                raise ValueError(f"split overlap: {x} in {seen[x]} and {s}")
            seen[x] = s


# ──────────────────────────────────────────────────────────────────────────────
# Subsampling
# ──────────────────────────────────────────────────────────────────────────────
def subsample_members(members, spec="all"):
    """members (sorted) -> sorted subset. spec: all | {n, seed} | {stride, start} | {first}."""
    m = np.asarray(members)
    if spec in (None, "all"):
        return m
    if "n" in spec:
        k = min(int(spec["n"]), len(m))
        return np.sort(np.random.default_rng(int(spec.get("seed", 0))).choice(m, size=k, replace=False))
    if "stride" in spec:
        return m[int(spec.get("start", 0))::int(spec["stride"])]
    if "first" in spec:
        return m[:int(spec["first"])]
    raise ValueError(f"bad member subsample spec {spec!r}")


def subsample_times(times, spec="all"):
    """times: int n (-> range(n)) or a list of available time indices -> selected list.
    spec: all | {start, stride, stop} | [explicit list]."""
    avail = list(range(int(times))) if np.isscalar(times) else [int(t) for t in times]
    if spec in (None, "all"):
        return avail
    if isinstance(spec, (list, tuple)):
        s = set(avail)
        return [int(t) for t in spec if int(t) in s]
    start, stride = int(spec.get("start", 0)), int(spec.get("stride", 1))
    stop = spec.get("stop")
    return [t for t in avail if t >= start and (t - start) % stride == 0 and (stop is None or t < int(stop))]


def valid_mask(entry, fields, time):
    """(F,) bool from the entry's valid_rules for an item at source time `time` (auto-constant is separate)."""
    v = np.ones(len(fields), dtype=bool)
    for r in entry.get("valid_rules") or []:
        if int(time) in [int(t) for t in r.get("times", [])]:
            fs = r.get("fields", [])
            for k, f in enumerate(fields):
                if fs == "all" or f in fs:
                    v[k] = False
    return v


def well_split_members(split_codes, code_names):
    """Map The Well's int split codes to names: code_names e.g. {0: 'train', 1: 'valid', 2: 'test'}."""
    return np.array([code_names[int(c)] for c in np.asarray(split_codes)])
