#!/usr/bin/env python
"""Where does the per-sample latent optimisation of code_opt_eval.py spend its time on CFD surfaces / volumes?
(6 Nov 2026, renders/codeopt_fast). One test item per dataset, the first batch of windows (as code_opt_eval.compute
batches them), on the job's GPU:

  geometry  the item's CPU geometry + window build (eval_point_item up to Evaluator.run)
  encoder   model.tokens (phase B: with the encoder context)
  decode    one no-grad decode (code_opt_eval's decode): total, the token mixer (leaf_context_dim) alone, the point
            field (point_values) alone
  step      one soft-to-hard annealing step as code_opt_eval.anneal runs it: forward with gradients, then backward
            (the field runs in checkpointed chunks when JointContextDecoder.point_values' memory guard trips)
  subset    the same step on a random subset of the query points (all leaves in the mixer, the pairs of the chosen
            points in the field): forward + backward
  split     forward + backward of the mixer alone and of the field alone (detached context), whole batch and subsets
  sweep     the colour classes (CPU colouring time) and one candidate decode + support score (a sweep decodes
            n_colours x (topk x amp steps + 1) times)
  profiler  torch.profiler's top CUDA kernels of one full annealing step and of one subset step
-> <out>/<dataset>.json, <out>/<dataset>_profile.txt

  python scripts/joint/codeopt_fast_profile.py --datasets shift_pump --out <dir>   (in a GPU job, data staged)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))


class _Stop(Exception):
    pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", default="shift_pump")
    ap.add_argument("--ckpt-tmpl", default="/path/to/work/ariadne/AE/ft_ariadne_{ds}/ckpt_best.pt")
    ap.add_argument("--item", type=int, default=0)
    ap.add_argument("--joint-root", default=os.environ.get("JOINT_LOCAL"))
    ap.add_argument("--subsets", default="16384,65536,262144")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--compile", action="store_true", help="also profile --fast-decode --compile (torch.compile)")
    ap.add_argument("--skip-basic", action="store_true", help="skip the subset / eager fast-decode / sweep parts")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import torch
    import torch.nn.functional as F
    from ariadne.joint.format import JointDataset, default_root
    from ariadne.joint.mixture import prepare
    from ariadne.joint.model import build_from_checkpoint
    from ariadne.joint.pou_cache import PouCache
    from ariadne.joint.registry import load_registry
    from ariadne.joint.transforms import FieldCodec, inverse_torch_vec
    from ariadne.joint.windows import OVERLAP, collate_windows
    from ariadne.model.mixed_precision import precision_mode
    COE_path = HERE / "code_opt_eval.py"
    import importlib.util

    def load_module(name, path):
        if name in sys.modules:
            return sys.modules[name]
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod
    COE = load_module("code_opt_eval", COE_path)
    EJ = load_module("eval_joint", HERE / "eval_joint.py")
    TS = load_module("token_search", HERE / "token_search.py")
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    gpu = torch.cuda.get_device_name(0)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    # inr_codeopt.sbatch's COMMON + a50 settings
    o = SimpleNamespace(opt_max_leaves=65536, steps=0, lr_m=0.03, lr_a=2.0, topk=4, amp_steps="-1,0,1", sweeps=1,
                        warmup=0, qopt="anneal", anneal_steps=50, anneal_k=16, kappa="50,5000", anneal_lr_m=0.01,
                        anneal_lr_a=1.0, anneal_every=10, anneal_from="cont", n_max=32, chunk=1 << 18)
    reg = load_registry()
    root = a.joint_root or str(default_root())

    def sync():
        torch.cuda.synchronize()

    def timeit(fn, reps=a.reps):
        fn()
        sync()
        ts = []
        for _ in range(reps):
            t = time.perf_counter()
            fn()
            sync()
            ts.append(time.perf_counter() - t)
        return float(np.median(ts))

    for name in reg.names(a.datasets):
        res = dict(dataset=name, item=a.item, gpu=gpu, torch=torch.__version__)
        ck = torch.load(a.ckpt_tmpl.format(ds=name), map_location="cpu", weights_only=False)
        cfg = ck["config"]
        model = build_from_checkpoint(ck, dev)
        model.eval()
        model.requires_grad_(False)
        precision = cfg.get("precision", {}).get("precision", "bf16")
        mode = "bf16" if precision == "bf16" else "fp32"
        Ev, Objective = COE.build_evaluator(EJ, TS, torch, model, dev, o)
        ev = Ev(model, dev, precision, n_max=32, chunk=o.chunk)
        ds = JointDataset(name, root=root)
        codec = (FieldCodec.from_record(cfg["transforms"][name]) if name in cfg.get("transforms", {})
                 else FieldCodec.from_dataset(ds))
        pou = PouCache(ds, overlap=OVERLAP, strict=True)
        ev.codec = codec
        acc = EJ.Acc(ds.fields, ds.static_fields or [], caps=ev.caps)
        cap = {}

        def grab(windows, collect_tokens=True, agree_key=None):
            cap["w"], cap["t"] = windows, time.time()
            raise _Stop()
        ev.run = grab
        geo_t = []
        for _ in range(2):                       # 2nd call: warm page cache (the timing of a new sample's geometry)
            t0 = time.time()
            try:
                ev.eval_point_item(ds, codec, pou, "test", a.item, acc, n_max=32)
            except _Stop:
                pass
            geo_t.append(cap["t"] - t0)
        res["geometry_s"] = geo_t
        ws = cap["w"]
        L0 = len(ws[0]["leaf_logh"])
        per = max(1, o.opt_max_leaves // max(L0, 1))
        res["windows"] = len(ws)
        res["windows_per_batch"] = per
        b = prepare(collate_windows(ws[:per]), dev)
        obj = Objective(b, codec)
        Q, L, E, P = int(b["n_q"]), int(b["leaf_win"].shape[0]), int(b["e_src"].shape[0]), int(b["p_leaf"].shape[0])
        pp = b["p_pt"]
        res.update(Q=Q, L=L, E=E, P=P, n_win=int(b["n_win"]), pairs_per_point=P / Q, points_per_leaf=Q / L,
                   p_pt_sorted=bool((pp[1:] >= pp[:-1]).all()),
                   max_pairs_per_leaf=int(torch.bincount(b["p_leaf"], minlength=L).max()))
        f = model.dec.field
        res["field_grad_guard"] = bool(12 * P * f.width * f.n_layers > 6 * 2 ** 30)
        print(name, json.dumps({k: v for k, v in res.items()}), flush=True)

        # encoder
        def enc():
            with torch.no_grad(), precision_mode(mode, dev):
                return model.tokens(b, use_ctx=(model.phase == "B"))
        res["encoder_s"] = timeit(enc)
        tk = enc()
        z_q = tk["z"].float()
        nm = ev.nm

        # no-grad decode, split
        res["decode_s"] = timeit(lambda: ev.decode(z_q, b))

        def mixer(z):
            m0, s0 = model.stat_heads(z)
            return model.dec.leaf_context_dim(z, m0, s0, b["leaf_logh"], b["leaf_logn"], b["leaf_dim3"],
                                              b["e_src"], b["e_dst"], b["e_rel"], b["e_logr"])

        def mixer_ng():
            with torch.no_grad(), precision_mode(mode, dev):
                return mixer(z_q)
        res["decode_mixer_s"] = timeit(mixer_ng)
        c, m, s, _ = mixer_ng()

        def field_ng():
            with torch.no_grad(), precision_mode(mode, dev):
                return model.dec.point_values(c, m, s, b["p_pt"], b["p_leaf"], b["p_u"], b["p_own"], Q, chunk=o.chunk)
        res["decode_field_s"] = timeit(field_ng)

        def pe_inp():
            with torch.no_grad(), precision_mode(mode, dev):
                return f.inp(f.pe(b["p_u"]))
        res["decode_field_pe_inp_s"] = timeit(pe_inp)
        mx = model.dec.mixer

        def edge_proj():
            with torch.no_grad(), precision_mode(mode, dev):
                e = mx.edge_features(b["e_rel"], b["e_logr"])
                return [ly.e(e) for ly in mx.layers]
        res["decode_mixer_edge_proj_s"] = timeit(edge_proj)
        res["objective_window_s"] = timeit(lambda: obj.window(ev.decode(z_q, b))) - res["decode_s"]
        res["objective_support_s"] = timeit(lambda: obj.support(ev.decode(z_q, b))) - res["decode_s"]

        # one annealing step (code_opt_eval.anneal's body), whole batch
        K, kappa = int(o.anneal_k), 50.0

        def soft_z(mp, ap_):
            mn = F.normalize(mp, dim=-1)
            with torch.no_grad():
                idx = (mn.detach() @ ev.code_dir.T).topk(K, dim=1).indices
                ai = (ev.amp_lat[None, :] - ap_.detach()[:, 0][:, None]).abs().argmin(1)
            cos = (mn[:, None, :] * ev.code_dir[idx]).sum(-1)
            pw = torch.softmax(kappa * cos, dim=1)
            ms = (pw[..., None] * ev.code_lat[idx]).sum(1)
            ms = ms * (ev.R / ms.norm(dim=1, keepdim=True).clamp_min(1e-12))
            aq = ev.amp_lat[ai][:, None]
            return torch.cat([ms, ap_ + (aq - ap_).detach()], 1)

        mp = z_q[:, :nm].clone().requires_grad_(True)
        apar = z_q[:, nm:].clone().requires_grad_(True)

        def step_fwd(bb=b, sel=None):
            zin = soft_z(mp, apar)
            with precision_mode(mode, dev):
                o_, _ = model.decode_ctx(zin, bb)
            if sel is None:
                return obj.window(o_.float()).sum()
            inv = tuple(x[sel] for x in obj.inv)
            return ((inverse_torch_vec(o_.float(), *inv) - obj.t[sel]).abs() * obj.w[sel]).sum()

        def step_full(bb=b, sel=None):
            mp.grad = None
            apar.grad = None
            step_fwd(bb, sel).backward()

        torch.cuda.reset_peak_memory_stats()
        res["step_fwd_s"] = timeit(lambda: step_fwd())
        res["step_s"] = timeit(lambda: step_full())
        res["step_peak_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
        res["soft_z_s"] = timeit(lambda: soft_z(mp, apar))
        step_full()
        g_model = torch.cat([mp.grad.flatten(), apar.grad.flatten()]).clone()
        ref = ev.decode(z_q, b)

        if a.compile:                         # --fast-decode --compile: compile cost, speed, agreement with the model
            cx = {}
            fde = COE.FastDecode(torch, model, b, mode, dev, compiled=False)      # eager, leaf-chunked field

            def estep():
                mp.grad = apar.grad = None
                zin = soft_z(mp, apar)
                obj.window(fde.decode(zin, grad=True)).sum().backward()
            cx["eager_decode_s"] = timeit(lambda: fde.decode(z_q))
            oute = fde.decode(z_q)
            cx["eager_max_abs_diff"] = float((oute - ref).abs().max())
            cx["eager_window_err"] = [float(x) for x in obj.window(oute)]
            torch.cuda.reset_peak_memory_stats()
            cx["eager_step_s"] = timeit(estep)
            cx["eager_step_peak_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
            estep()
            g_e = torch.cat([mp.grad.flatten(), apar.grad.flatten()])
            cx["eager_grad_cos"] = float(F.cosine_similarity(g_e[None], g_model[None])[0])
            cx["parts"] = len(fde.parts)
            cx["cache"] = fde.describe()
            print(name, "eager leaf-chunked", json.dumps(cx), flush=True)
            del fde
            t = time.perf_counter()
            fdc = COE.FastDecode(torch, model, b, mode, dev, compiled=True)
            outc = fdc.decode(z_q)
            sync()
            cx["first_decode_s"] = time.perf_counter() - t
            cx["decode_s"] = timeit(lambda: fdc.decode(z_q))
            print(name, "compiled decode", cx["first_decode_s"], cx["decode_s"], flush=True)
            dif = (outc - ref).abs()
            cx.update(max_abs_diff=float(dif.max()), mean_abs_diff=float(dif.mean()),
                      window_err_model=[float(x) for x in obj.window(ref)],
                      window_err_compiled=[float(x) for x in obj.window(outc)])

            def cstep():
                mp.grad = apar.grad = None
                zin = soft_z(mp, apar)
                obj.window(fdc.decode(zin, grad=True)).sum().backward()
            torch.cuda.reset_peak_memory_stats()
            t = time.perf_counter()
            cstep()
            sync()
            cx["first_step_s"] = time.perf_counter() - t
            cx["step_s"] = timeit(cstep)
            print(name, "compiled step", cx["first_step_s"], cx["step_s"], flush=True)
            cx["step_peak_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
            cstep()
            g_c = torch.cat([mp.grad.flatten(), apar.grad.flatten()])
            cx["grad_rel_diff"] = float((g_c - g_model).norm() / g_model.norm().clamp_min(1e-30))
            cx["grad_cos"] = float(F.cosine_similarity(g_c[None], g_model[None])[0])
            if len(ws) > per:                 # another batch (other sizes): recompilation?
                b2 = prepare(collate_windows(ws[per:2 * per]), dev)
                with torch.no_grad(), precision_mode(mode, dev):
                    z2 = model.tokens(b2, use_ctx=(model.phase == "B"))["z"].float()
                fd2 = COE.FastDecode(torch, model, b2, mode, dev, compiled=True)
                t = time.perf_counter()
                fd2.decode(z2)
                sync()
                cx["batch2_first_decode_s"] = time.perf_counter() - t
                m2 = z2[:, :nm].clone().requires_grad_(True)
                a2 = z2[:, nm:].clone().requires_grad_(True)
                obj2 = Objective(b2, codec)

                def cstep2():
                    m2.grad = a2.grad = None
                    zin = soft_z(m2, a2)
                    obj2.window(fd2.decode(zin, grad=True)).sum().backward()
                t = time.perf_counter()
                cstep2()
                sync()
                cx["batch2_first_step_s"] = time.perf_counter() - t
                cx["batch2_step_s"] = timeit(cstep2)
                cx["batch2_sizes"] = dict(L=int(b2["leaf_win"].shape[0]), P=int(b2["p_leaf"].shape[0]))
                del fd2, b2, obj2
            res["compiled"] = cx
            print(name, "compiled", json.dumps(cx), flush=True)
            del fdc
        if a.skip_basic:
            (out / f"{name}.json").write_text(json.dumps(res, indent=1))
            print(name, json.dumps(res), flush=True)
            del b, obj, model, ev
            torch.cuda.empty_cache()
            continue

        # mixer / field split with gradients (field on a detached context)
        def split_mixer():
            zin = soft_z(mp, apar)
            with precision_mode(mode, dev):
                cc, mm, ss, _ = mixer(zin)
            (cc.float().sum() + mm.sum() + ss.sum()).backward()

        cd = c.detach().clone().requires_grad_(True)
        md, sd = m.detach().clone().requires_grad_(True), s.detach().clone().requires_grad_(True)

        def split_field(bb=b):
            cd.grad = md.grad = sd.grad = None
            with precision_mode(mode, dev):
                v = model.dec.point_values(cd, md, sd, bb["p_pt"], bb["p_leaf"], bb["p_u"], bb["p_own"], int(bb["n_q"]))
            v.float().abs().sum().backward()
        res["step_mixer_s"] = timeit(split_mixer)
        res["step_field_s"] = timeit(split_field)

        # subsets of the query points
        def sub_batch(S):
            keep = torch.zeros(Q, dtype=torch.bool, device=dev)
            keep[S] = True
            pm = keep[b["p_pt"]]
            remap = torch.full((Q,), -1, dtype=torch.long, device=dev)
            remap[S] = torch.arange(len(S), device=dev)
            bs = dict(b)
            bs["p_pt"] = remap[b["p_pt"][pm]]
            for k in ("p_leaf", "p_u", "p_own"):
                bs[k] = b[k][pm]
            bs["n_q"] = torch.tensor(len(S))
            return bs
        res["subset"] = {}
        g = torch.Generator(device=dev)
        g.manual_seed(0)
        for n in [int(x) for x in a.subsets.split(",") if x]:
            if n >= Q:
                continue
            S = torch.randperm(Q, device=dev, generator=g)[:n].sort().values
            tb = timeit(lambda: sub_batch(S))
            bs = sub_batch(S)
            r = dict(points=n, pairs=int(bs["p_leaf"].shape[0]), build_s=tb,
                     step_s=timeit(lambda: step_full(bs, S)), field_s=timeit(lambda: split_field(bs)))
            res["subset"][str(n)] = r
            print(name, "subset", n, r, flush=True)

        # --fast-decode: exactness against the model's decode, and its timings
        t = time.perf_counter()
        fd = COE.fast_decoder(torch, model, b, mode, dev)
        sync()
        fx = dict(setup_s=time.perf_counter() - t)
        got = fd.decode(z_q, chunk=o.chunk)
        dif = (got - ref).abs()
        fx.update(max_abs_diff=float(dif.max()), mean_abs_diff=float(dif.mean()), ref_mean_abs=float(ref.abs().mean()),
                  window_err_model=[float(x) for x in obj.window(ref)], window_err_fast=[float(x) for x in obj.window(got)])
        fx["decode_s"] = timeit(lambda: fd.decode(z_q, chunk=o.chunk))
        fx["decode_nochunk_s"] = timeit(lambda: fd.decode(z_q))
        S = torch.randperm(Q, device=dev, generator=g)[:65536].sort().values
        sp = COE.sub_points(torch, b, S)
        # gradient agreement on a subset (model path vs fast path)
        grads = []
        for use_fast in (False, True):
            mp.grad = apar.grad = None
            zin = soft_z(mp, apar)
            if use_fast:
                o_ = fd.decode(zin, sub=sp, grad=True)
            else:
                with precision_mode(mode, dev):
                    o_, _ = model.decode_ctx(zin, COE.sub_batch(torch, b, sp))
                o_ = o_.float()
            ((inverse_torch_vec(o_, *(x[S] for x in obj.inv)) - obj.t[S]).abs() * obj.w[S]).sum().backward()
            grads.append(torch.cat([mp.grad.flatten(), apar.grad.flatten()]).clone())
        gd = (grads[1] - grads[0]).norm() / grads[0].norm().clamp_min(1e-30)
        fx["subset_grad_rel_diff"] = float(gd)
        fx["subset_grad_cos"] = float(F.cosine_similarity(grads[0][None], grads[1][None])[0])

        def fstep(sp_, cm=None, ctx=False):
            mp.grad = apar.grad = None
            zin = soft_z(mp, apar)
            if ctx:
                cm = fd.context(zin)
            o_ = fd.decode(zin, sub=sp_, grad=True, cm=cm)
            sel = sp_.sel if sp_ is not None else None
            if sel is None:
                obj.window(o_).sum().backward()
            else:
                ((inverse_torch_vec(o_, *(x[sel] for x in obj.inv)) - obj.t[sel]).abs() * obj.w[sel]).sum().backward()
        fx["step_full_s"] = timeit(lambda: fstep(None))
        cm0 = fd.context(z_q)
        fx["context_s"] = timeit(lambda: fd.context(z_q))
        fx["subset"] = {}
        for n in [int(x) for x in a.subsets.split(",") if x] + [131072]:
            if n >= Q:
                continue
            Sn = torch.randperm(Q, device=dev, generator=g)[:n].sort().values
            spn = COE.sub_points(torch, b, Sn)
            r = dict(points=n, pairs=int(spn.pidx.shape[0]),
                     sub_points_s=timeit(lambda: COE.sub_points(torch, b, Sn)),
                     step_s=timeit(lambda: fstep(spn)),
                     step_no_ctx_grad_s=timeit(lambda: fstep(spn, ctx=True)),
                     step_cached_ctx_s=timeit(lambda: fstep(spn, cm=cm0)))
            fx["subset"][str(n)] = r
            print(name, "fast subset", n, r, flush=True)
        res["fast"] = fx
        print(name, "fast", json.dumps({k: v for k, v in fx.items() if k != "subset"}), flush=True)
        del fd

        # sweep pieces
        t = time.time()
        col = ev.colours(b)
        res["colour_s"] = time.time() - t
        res["n_colours"] = int(col.max()) + 1
        res["sweep_decodes"] = res["n_colours"] * (int(o.topk) * len(o.amp_steps.split(",")) + 1)
        res["sweep_est_s"] = res["sweep_decodes"] * (res["decode_s"] + res["objective_support_s"])
        cls = torch.as_tensor(col, device=dev)
        sizes = torch.bincount(cls).float()
        res["colour_class_leaves"] = [float(sizes.min()), float(sizes.median()), float(sizes.max())]
        # points whose PoU support touches one colour class (the points a candidate change of that class can move)
        pt_cov = []
        for cc_ in range(min(res["n_colours"], 4)):
            inc = (cls[b["p_leaf"]] == cc_)
            pt_cov.append(float(torch.zeros(Q, device=dev).index_add_(0, b["p_pt"], inc.float()).gt(0).float().mean()))
        res["colour_class_point_cover"] = pt_cov

        # profiler: one full step, one 65k-point step
        from torch.profiler import ProfilerActivity, profile
        lines = []
        for lab, fn in (("full step", lambda: step_full()),):
            fn()
            sync()
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                fn()
                sync()
            ka = prof.key_averages()
            tab = None
            for key in ("self_device_time_total", "self_cuda_time_total", "device_time_total", "cuda_time_total"):
                try:
                    tab = ka.table(sort_by=key, row_limit=30)
                    break
                except Exception:      # noqa: BLE001 -- the sort key's name differs across torch versions
                    continue
            lines += [f"=== {name} item {a.item}: {lab} (L {L}, E {E}, P {P}, Q {Q}) on {gpu}", tab or "", ""]
        if "65536" in res["subset"]:
            S = torch.randperm(Q, device=dev, generator=g)[:65536].sort().values
            bs = sub_batch(S)
            step_full(bs, S)
            sync()
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                step_full(bs, S)
                sync()
            ka = prof.key_averages()
            for key in ("self_device_time_total", "self_cuda_time_total", "device_time_total", "cuda_time_total"):
                try:
                    lines += [f"=== {name}: 65,536-point subset step", ka.table(sort_by=key, row_limit=30), ""]
                    break
                except Exception:      # noqa: BLE001
                    continue
        (out / f"{name}_profile.txt").write_text("\n".join(lines))
        (out / f"{name}.json").write_text(json.dumps(res, indent=1))
        print(name, json.dumps(res), flush=True)
        del b, obj, model, ev
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
