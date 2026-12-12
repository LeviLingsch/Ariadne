#!/usr/bin/env python
"""Memory of one whole-batch annealing step through code_opt_eval.FastDecode (eager leaf-chunked, then compiled) on
one item's first batch: allocated GiB after each stage (renders/codeopt_fast; debugging the out-of-memory of profile
v5). python scripts/joint/codeopt_fast_memdebug.py --dataset shift_pump --chunk 524288"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))


class _Stop(Exception):
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="shift_pump")
    ap.add_argument("--item", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=1 << 19)
    ap.add_argument("--compiled", action="store_true")
    ap.add_argument("--joint-root", default=os.environ.get("JOINT_LOCAL"))
    a = ap.parse_args()
    import torch
    import torch.nn.functional as F
    from ariadne.joint.format import JointDataset
    from ariadne.joint.mixture import prepare
    from ariadne.joint.model import build_from_checkpoint
    from ariadne.joint.pou_cache import PouCache
    from ariadne.joint.transforms import FieldCodec
    from ariadne.joint.windows import OVERLAP, collate_windows
    from ariadne.model.mixed_precision import precision_mode
    import importlib.util

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod
    COE = load("code_opt_eval", HERE / "code_opt_eval.py")
    EJ = load("eval_joint", HERE / "eval_joint.py")
    TS = load("token_search", HERE / "token_search.py")
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False

    def mem(tag):
        torch.cuda.synchronize()
        print(f"{time.strftime('%H:%M:%S')} {tag:42s} alloc {torch.cuda.memory_allocated() / 2**30:6.2f} GiB  "
              f"peak {torch.cuda.max_memory_allocated() / 2**30:6.2f} GiB", flush=True)

    ck = torch.load(f"/path/to/work/ariadne/AE/ft_ariadne_{a.dataset}/ckpt_best.pt", map_location="cpu",
                    weights_only=False)
    model = build_from_checkpoint(ck, dev).eval()
    model.requires_grad_(False)
    o = SimpleNamespace(opt_max_leaves=65536, anneal_k=16, chunk=1 << 18)
    Ev, Objective = COE.build_evaluator(EJ, TS, torch, model, dev, o)
    ev = Ev(model, dev, "bf16", n_max=32, chunk=o.chunk)
    ds = JointDataset(a.dataset, root=a.joint_root)
    codec = FieldCodec.from_record(ck["config"]["transforms"][a.dataset])
    pou = PouCache(ds, overlap=OVERLAP, strict=True)
    ev.codec = codec
    cap = {}

    def grab(windows, collect_tokens=True, agree_key=None):
        cap["w"] = windows
        raise _Stop()
    ev.run = grab
    try:
        ev.eval_point_item(ds, codec, pou, "test", a.item, EJ.Acc(ds.fields, [], caps=ev.caps), n_max=32)
    except _Stop:
        pass
    ws = cap["w"]
    per = max(1, 65536 // len(ws[0]["leaf_logh"]))
    b = prepare(collate_windows(ws[:per]), dev)
    obj = Objective(b, codec)
    mem("batch + objective")
    with torch.no_grad(), precision_mode("bf16", dev):
        z = model.tokens(b, use_ctx=True)["z"].float()
    mem("tokens")
    fd = COE.FastDecode(torch, model, b, "bf16", dev, compiled=a.compiled, chunk_pairs=a.chunk)
    print("parts", [(p[0], p[1], p[3] - p[2]) for p in fd.parts], "P", fd.P, "L", fd.L, flush=True)
    mem("FastDecode")
    out = fd.decode(z)
    mem("no-grad decode")
    del out
    zp = z.clone().requires_grad_(True)
    torch.cuda.reset_peak_memory_stats()
    with torch.enable_grad(), precision_mode("bf16", dev):
        c = torch.cat([zp, fd._mix(zp)], dim=-1) if a.compiled else None
        if c is None:
            m0, s0 = model.stat_heads(zp)
            c, _, _, _ = model.dec.leaf_context_dim(zp, m0, s0, *fd.static, b["e_src"], b["e_dst"], b["e_rel"],
                                                    b["e_logr"])
    mem("mixer with grad")
    from torch.utils.checkpoint import checkpoint
    shapes = []
    with torch.enable_grad(), precision_mode("bf16", dev):
        for k, (l0, l1, i0, i1, plk) in enumerate(fd.parts):
            shapes.append(checkpoint(fd.shape_fn, model, c[l0:l1], plk, fd.hin_s[i0:i1], use_reentrant=False))
            mem(f"chunk {k} forward (checkpointed)")
        shape = torch.cat(shapes)
        y = fd.blend_fn(model, c, shape, fd.pl_s, fd.pp_s, fd.w_s, fd.n)
    mem("blend")
    loss = obj.window(y).sum()

    def hook(g):
        mem("grad reached the chunk outputs")
        return g
    shape.register_hook(hook)
    loss.backward()
    mem("backward done")
    print("grad norm", float(zp.grad.norm()), flush=True)
    print(torch.cuda.memory_summary(abbreviated=True), flush=True)


if __name__ == "__main__":
    main()
