#!/usr/bin/env python
"""Encode-time token search on PDE fields (21 Oct 2026): the geometry route's token search (token_search.py) applied
to grid datasets. The encoder knows the true field, so each block's token is re-chosen from the encoder's top-k codes x
amplitude steps by the decoded L1 error against the true values (token_search.search_batch: whole-field decodes,
leaf-graph colour sweeps). Same tokens per field, same decoder, same bits.
Per test item (evenly spaced over the split, as eval_joint --max-items) and field: relative L1 / L2 of the encoder's
tokens and the searched ones in physical units, and the same on the 5% of cells with the largest gradient magnitude
(fronts, shocks). Output <out>/<dataset>_<item>.json; `report` -> summary_table.md.

  python scripts/joint/field_token_search.py eval --dataset riemann2d --items 40 --part 0 --n-parts 4 --out <dir>
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
CKPT = "/path/to/work/ariadne/AE/Ariadne_v2q_F_vq8192/ckpt_final.pt"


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


def errors(xp, xt, grid_shape):
    e = xp - xt
    rel1 = float(np.abs(e).sum() / max(np.abs(xt).sum(), 1e-30))
    rel2 = float(np.sqrt((e * e).sum() / max((xt * xt).sum(), 1e-30)))
    g = np.gradient(xt.reshape(grid_shape))
    gm = np.sqrt(sum(gi * gi for gi in g)).ravel()
    front = gm >= np.quantile(gm, 0.95)
    rel1f = float(np.abs(e[front]).sum() / max(np.abs(xt[front]).sum(), 1e-30))
    return dict(rel_l1=rel1, rel_l2=rel2, rel_l1_front=rel1f, mae=float(np.abs(e).mean()))


def evaluate(a):
    import torch
    from ariadne.joint.format import JointDataset, default_root
    from ariadne.joint.mixture import prepare
    from ariadne.joint.model import build_from_checkpoint
    from ariadne.joint.transforms import FieldCodec
    from ariadne.joint.windows import collate_windows
    EJ = load_module("eval_joint", HERE / "eval_joint.py")
    TS = load_module("token_search", HERE / "token_search.py")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model = build_from_checkpoint(ck, dev)
    model.eval()
    ev = EJ.Evaluator(model, dev, "bf16" if dev.type == "cuda" else "fp32")
    ts = TS.TokenSearch(SimpleNamespace(model=model, dev=dev))
    cfg = ck["config"]
    ds = JointDataset(a.dataset, root=a.root or default_root())
    codec = (FieldCodec.from_record(cfg["transforms"][a.dataset]) if a.dataset in cfg.get("transforms", {})
             else FieldCodec.from_dataset(ds))
    bld = ev.grid_builder(ds)
    n_all = ds.n_items("test")
    items = np.unique(np.linspace(0, n_all - 1, a.items).round().astype(int)).tolist()[a.part::a.n_parts]
    log(f"{a.dataset}: {len(items)} of {n_all} test items in this part; model {a.ckpt} (step {ck['step']}), "
        f"{bld.n_leaves} tokens per field")
    for i in items:
        f_out = out / f"{a.dataset}_{i}.json"
        if f_out.exists():
            continue
        t0 = time.time()
        it = ds.item("test", i)
        x = it["values"]
        rows = []
        for fi, f in enumerate(ds.fields):
            if not it["valid"][fi]:
                continue
            y = codec.forward(f, x[fi])
            w = bld.window(y, dict(ds=ds.name, field=f))
            b = prepare(collate_windows([w]), dev)
            q_gidx = bld.gl.carve[w["q_leaf"], w["q_slot"]]
            tq = np.asarray(y, np.float64).ravel()[q_gidx]
            z0, z, info = TS.search_batch(ts, b, tq, a.topk, sweeps=a.sweeps)
            xt = np.asarray(x[fi], np.float64).ravel()[q_gidx]
            res = {}
            for lab, zz in (("encoder", z0), ("search", z)):
                yp = ts.decode(zz, b).double().cpu().numpy()
                res[lab] = errors(np.asarray(codec.inverse(f, yp), np.float64), xt, ds.grid_shape)
            rows.append(dict(field=f, time=int(it["time"]), member=int(it["member"]), changed=info["changed"],
                             loss=info["loss"], **{f"{k}_{m}": v for k, r in res.items() for m, v in r.items()}))
        f_out.write_text(json.dumps(dict(dataset=a.dataset, item=int(i), rows=rows, seconds=time.time() - t0), indent=1))
        log(f"{a.dataset} {i} (t {int(it['time'])}): {time.time() - t0:.0f} s | " + " | ".join(
            f"{r['field']} rel-L1 {r['encoder_rel_l1']:.4f} -> {r['search_rel_l1']:.4f} (fronts {r['encoder_rel_l1_front']:.3f}"
            f" -> {r['search_rel_l1_front']:.3f})" for r in rows))
    log("done")


def report(a):
    rows = []
    for f in sorted(Path(a.out).glob(f"{a.dataset}_*.json")):
        js = json.loads(f.read_text())
        rows += [dict(r, item=js["item"]) for r in js["rows"]]
    fields = list(dict.fromkeys(r["field"] for r in rows))
    md = [f"{a.dataset}: {len({r['item'] for r in rows})} test items", "",
          "| field | rel-L1 encoder | rel-L1 searched | change | rel-L2 enc -> search | rel-L1 on fronts (top 5% grad) enc -> search | tokens changed |",
          "|---|---:|---:|---:|---|---|---:|"]
    for f in fields + ["all"]:
        sel = [r for r in rows if f == "all" or r["field"] == f]
        m = lambda k: float(np.mean([r[k] for r in sel]))   # noqa: E731
        md.append(f"| {f} | {m('encoder_rel_l1'):.4f} | {m('search_rel_l1'):.4f} | "
                  f"{100 * (m('search_rel_l1') / m('encoder_rel_l1') - 1):+.1f}% | {m('encoder_rel_l2'):.4f} -> "
                  f"{m('search_rel_l2'):.4f} | {m('encoder_rel_l1_front'):.4f} -> {m('search_rel_l1_front'):.4f} | "
                  f"{100 * m('changed'):.0f}% |")
    txt = "\n".join(md) + "\n"
    print(txt)
    (Path(a.out) / f"summary_{a.dataset}.md").write_text(txt)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["eval", "report"])
    ap.add_argument("--dataset", default="riemann2d")
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--root", default=None)
    ap.add_argument("--items", type=int, default=40)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--n-parts", type=int, default=1)
    ap.add_argument("--topk", type=int, default=16)
    ap.add_argument("--sweeps", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="/path/to/scratch/ariadne/field_search")
    a = ap.parse_args()
    evaluate(a) if a.mode == "eval" else report(a)


if __name__ == "__main__":
    main()
