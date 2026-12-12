#!/usr/bin/env python
"""Evaluate a learned-token-set baseline checkpoint with eval_joint.py's protocol (BASELINE_DESIGN.md section 6).

eval_joint.py is imported and run unchanged except for three hooks: the checkpoint builder (tokenset.TokenSetTokenizer,
with the evaluation-context protocol set), the leaf centres attached to every evaluation window (eval_joint's own
windows: whole items, n32 leaves / grid blocks, all points), and a per-item record of the error sums (so any item
subset, e.g. tab:main's 64 evenly spaced items, is pooled from this one pass). Same JSON schema, plus model / protocol.

  # protocol choice on the validation split (8 datasets with items bigger than a training window, both protocols):
  python scripts/joint/eval_tokenset.py protocol-check --ckpt $AE/TokenSet_<run>/ckpt_final.pt --out <dir> [--max-items 16]
  # full test splits with the chosen protocol:
  python scripts/joint/eval_tokenset.py test --ckpt ... --protocol W|G --out renders/joint_eval_tokenset [eval_joint args]
  # a quantized checkpoint decoded from its continuous latents (Ariadne's --bypass-quant map; tokenset.continuous_latent):
  python scripts/joint/eval_tokenset.py test --ckpt ... --protocol W|G --bypass-quant --out ... [eval_joint args]
A checkpoint trained with --quant cont is always evaluated on its continuous latents (bits_per_token null in the JSON).
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import ariadne.joint.tokenset as TS                                   # noqa: E402
from ariadne.joint.registry import load_registry                      # noqa: E402

BIG = ["cone2d", "shear3d", "curvedriemann3d", "ewa3d_seismic", "nasa_crm", "drivaernet", "shift_crash", "waverider"]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


EJ = load_module("eval_joint", REPO / "scripts" / "joint" / "eval_joint.py")
STATE = dict(protocol="G", items={})


# ── hooks ────────────────────────────────────────────────────────────────────
_finish = EJ.finish


def _finish_ctr(geo, idx, values, dim3, meta, extent=1.0):
    w = _finish(geo, idx, values, dim3, meta, extent=extent)
    if "leaf_c" in w:
        TS.attach_point_ctr(w, extent)
    return w


class _CtrBuilder:
    """A grid builder whose windows carry leaf_ctr (every other attribute passes through)."""

    def __init__(self, bld):
        self._bld = bld
        self._ctr = TS.grid_builder_centres(bld)

    def __getattr__(self, k):
        return getattr(self._bld, k)

    def window(self, *a, **kw):
        w = self._bld.window(*a, **kw)
        w["leaf_ctr"] = self._ctr
        return w


_grid_builder = EJ.Evaluator.grid_builder


def _grid_builder_ctr(self, ds):
    return _CtrBuilder(_grid_builder(self, ds))


def _build(ck, device="cpu"):
    m = TS.build_from_checkpoint(ck, device)
    STATE["trained_quant"] = m.kw.get("quant", "vq")
    if STATE.get("bypass"):
        m.kw["quant"] = "cont"            # decode from the continuous latents (same map as eval_joint --bypass-quant)
    reg = load_registry()
    m.eval_protocol = STATE["protocol"]
    m.eval_types = {n: reg[n]["type"] for n in reg.names("all")}
    return m


def _record(fn):
    def wrapped(self, ds, *a, **kw):
        # eval_grid_item(ds, codec, split, i, acc, ...) / eval_point_item(ds, codec, pou, split, i, acc, ...)
        acc = a[3] if fn.__name__ == "eval_grid_item" else a[4]
        i = a[2] if fn.__name__ == "eval_grid_item" else a[3]
        e0, t0 = dict(acc.err), dict(acc.tot)
        r = fn(self, ds, *a, **kw)
        STATE["items"].setdefault(ds.name, {})[int(i)] = {f: (acc.err[f] - e0[f], acc.tot[f] - t0[f]) for f in acc.err}
        return r
    wrapped.__name__ = fn.__name__
    return wrapped


def install():
    EJ.finish = _finish_ctr
    EJ.Evaluator.grid_builder = _grid_builder_ctr
    EJ.build_from_checkpoint = _build
    EJ.Evaluator.eval_grid_item = _record(EJ.Evaluator.eval_grid_item)
    EJ.Evaluator.eval_point_item = _record(EJ.Evaluator.eval_point_item)


def dump_items(out):
    for name, d in STATE["items"].items():
        items = sorted(d)
        fields = sorted({f for v in d.values() for f in v})
        arr = np.array([[d[i].get(f, (np.nan, np.nan)) for f in fields] for i in items], np.float64)
        np.savez_compressed(Path(out) / f"{name}_items.npz", items=np.asarray(items), fields=np.asarray(fields), sums=arr)


# ── modes ────────────────────────────────────────────────────────────────────
def run_test(argv):
    import argparse
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--protocol", choices=["G", "W"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bypass-quant", action="store_true")
    a, rest = ap.parse_known_args(argv)
    STATE["protocol"] = a.protocol
    STATE["bypass"] = a.bypass_quant
    install()
    sys.argv = ["eval_joint.py", "--out", a.out] + rest
    EJ.main()
    dump_items(a.out)
    for name in STATE["items"]:            # only this invocation's datasets (parallel per-dataset jobs share --out)
        p = Path(a.out) / f"{name}.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        r["model"] = "Supernode Perceiver (SP; learned token set, UPT-inspired baseline; ariadne/joint/tokenset.py)"
        trained = STATE.get("trained_quant", "vq")
        if trained == "cont" or a.bypass_quant:
            r["quantization"] = ("none: trained and evaluated with continuous latents" if trained == "cont" else
                                 "bypassed: quantized checkpoint decoded from its continuous latents")
            r["bits_per_token"] = None
            r["bits_per_point"] = None
            r["codebook_usage"] = None
        else:
            r["quantization"] = "Ariadne's: 8,192-code cosine VQ (8 dims) + 1,024-level amplitude FSQ"
        r["eval_context_protocol"] = dict(G="whole item in one attention context",
                                          W="core + halo windows of the training window size")[a.protocol]
        r["supernodes"] = "one per leaf: the leaf point nearest the leaf centroid"
        r["script"] = r.get("script", "") + "; via scripts/joint/eval_tokenset.py"
        tmp = p.with_name("." + p.name + ".tmp")
        tmp.write_text(json.dumps(r, indent=1))
        os.replace(tmp, p)


def run_protocol_check(argv):
    import argparse
    from ariadne.joint.format import JointDataset, default_root
    from ariadne.joint.pou_cache import PouCache
    from ariadne.joint.transforms import FieldCodec
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--joint-root", default=os.environ.get("JOINT_LOCAL"))
    ap.add_argument("--max-items", type=int, default=16)
    ap.add_argument("--datasets", default=",".join(BIG))
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    install()
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    reg = load_registry()
    res = dict(checkpoint=str(Path(a.ckpt).resolve()), step=int(ck["step"]), split="val", per_dataset={}, protocols={})
    models = {}
    for proto in ("G", "W"):
        STATE["protocol"] = proto
        models[proto] = EJ.build_from_checkpoint(ck, dev)
    for name in a.datasets.split(","):
        ds = JointDataset(name, root=a.joint_root or str(default_root()))
        codec = FieldCodec.from_record(cfg["transforms"][name])
        pou = PouCache(ds, overlap=EJ.OVERLAP, strict=True) if ds.kind == "points" else None
        n = ds.n_items("val")
        items = np.unique(np.linspace(0, n - 1, min(a.max_items, n)).round().astype(int)).tolist()
        res["per_dataset"][name] = {}
        for proto, m in models.items():
            ev = EJ.Evaluator(m, dev, "bf16", n_max=32)
            t0 = time.time()
            acc = EJ.evaluate_set(ev, ds, codec, pou, reg[name]["type"], "val", items)
            s = acc.summary(reg[name]["type"])
            res["per_dataset"][name][proto] = dict(mean_relL1=s["mean_relL1"], pooled_relL1=s["pooled_relL1"],
                                                   tokens_per_field=s["tokens_per_field"]["mean"], n_items=len(items),
                                                   seconds=time.time() - t0)
            print(f"[protocol] {name:16s} {proto}: mean rel-L1 {s['mean_relL1']:.4f}% pooled {s['pooled_relL1']:.4f}% "
                  f"({len(items)} val items, {time.time() - t0:.0f} s)", flush=True)
    for proto in models:
        v = [res["per_dataset"][n][proto]["mean_relL1"] for n in res["per_dataset"]]
        res["protocols"][proto] = float(np.exp(np.mean(np.log(v))))
    res["choice"] = min(res["protocols"], key=res["protocols"].get)
    res["rule"] = "lowest geometric mean of validation mean rel-L1 over the datasets above; applied to all test splits"
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "protocol_check.json").write_text(json.dumps(res, indent=1))
    print(f"[protocol] geometric means {res['protocols']} -> choice {res['choice']}", flush=True)


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("test", "protocol-check"):
        raise SystemExit("usage: eval_tokenset.py test|protocol-check ...")
    (run_test if sys.argv[1] == "test" else run_protocol_check)(sys.argv[2:])


if __name__ == "__main__":
    main()
