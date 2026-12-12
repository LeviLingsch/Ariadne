#!/usr/bin/env python
"""Train/eval gap of 3D-grid context models on their TRAINING windows vs the whole-volume evaluation (diagnostic for
the encoder-context runs, e.g. CtxDec_shear_p2_encctx vs its control and the no-message capacity control).

Why: with encoder-side context (patch_encoder_context.EncCtxTokenizer, K hops) a training window's tokens are computed
on the window's leaf graph. The dependency-box filter (region_streams_3d.Grid3DRegionStream(enc_hops)) makes the tokens
every scored leaf NEEDS exact (own, 1-hop kNN, PoU candidates), but the decoder mixer's hops 2..4 also read tokens of
leaves nearer the crop edge, and those come from a truncated encoder graph; the whole-volume eval never sees such
tokens. Per-patch arms (control, --enc-ctx-no-edges) have exact tokens everywhere in the crop. Decoding the window
twice separates the two effects on the scored voxels (z units, mean over voxels):

  tok_gap   |decode_window(window tokens) - decode_window(whole-volume tokens)|   the encoder-context-only mismatch
  mix_gap   |decode_window(whole-volume tokens) - decode_whole(whole tokens)|    decoder-mixer truncation (every arm)
  err_win   |decode_window(window tokens) - truth|     what training minimises on these voxels
  err_whole |decode_whole - truth|                      what the eval scores on the same voxels
plus the share of window leaves / of scored leaves' own tokens whose codes differ from the whole volume's.

MESSAGE USAGE (encoder-context arms with messages, whole volumes, all voxels): the same trained model re-encoded with
the messages removed at eval (EncoderContext.no_edges switched on, nothing else changed): the share of codes that
change, |f'(messages) - f'(none)| vs |f' - f| in feature space, and the rel-L1 (physical units, pooled over fields)
with and without the messages. If removing the messages costs nothing, the arm is a per-patch MLP in practice.

MODULE SPREAD (every arm with an encoder-context module, incl. --enc-ctx-no-edges): delta = f' - f per leaf; spread =
std over leaves of delta (mean over dims), offset = |mean over leaves of delta| (mean over dims). spread / offset << 1
means the module has COLLAPSED to a leaf-independent constant shift of the features (a bias the head could hold; seen on
shear at 35k steps: bias-dominated pre-LayerNorm activations erase the per-leaf signal), i.e. neither context nor capacity.

  python scripts/diag_encctx_window_gap.py --source shear --ckpt control=$AE/CtxDec_shear_p2_ftenc_cont/ckpt.pt \\
      encctx=$AE/CtxDec_shear_p2_encctx/ckpt.pt --out renders/context_decoder/X/window_gap.txt
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ariadne.dataloader.region_patches import collate, to_device, with_values           # noqa: E402
from ariadne.dataloader.region_patches_3d import volume_geometry                         # noqa: E402
from ariadne.dataloader.region_streams_3d import Grid3DData, Grid3DRegionStream          # noqa: E402
from ariadne.model.patch_context_decoder import load_context_model                      # noqa: E402


def E3_feat(E3, model, vn, dev, p=2):
    """Per-patch encoder features of a whole volume in encctx_carve's exact chunks (before the encoder context)."""
    from scripts.eval_patch_gnn_ae import carve
    from ariadne.dataloader.synthetic_fields import grid_cell_centers
    from ariadne.model.patch_encoder_context import tok_features
    patches, _ = carve(vn, p)
    pos0 = grid_cell_centers(p, device=dev)
    fs = []
    for s in range(0, patches.shape[0], E3.GNN_CHUNK):
        v = torch.from_numpy(patches[s:s + E3.GNN_CHUNK]).to(dev)
        fs.append(tok_features(model.tok, pos0.unsqueeze(0).expand(v.shape[0], -1, -1), v,
                               torch.ones_like(v, dtype=torch.bool)))
    return torch.cat(fs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["shear", "tg"], default="shear")
    ap.add_argument("--ckpt", nargs="+", required=True, help="LABEL=PATH (train_context_decoder.py checkpoints)")
    ap.add_argument("--out", required=True, help="text file to write")
    ap.add_argument("--n-test", type=int, default=2, help="first N test members")
    ap.add_argument("--times", type=int, nargs="+", default=None)
    ap.add_argument("--n-random", type=int, default=6, help="random placements on top of the fixed ones")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    import scripts.eval_context_decoder_3d as E3
    dev = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    data = Grid3DData(args.source)
    members = [int(m) for m in data.members["test"][:args.n_test]]
    times = args.times or {"shear": [0, 4], "tg": [0, 50]}[args.source]
    models = []
    for spec in args.ckpt:
        lab, path = spec.split("=", 1)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        a = ck["config"]["args"]
        win = (int(a["crop3d"]), int(a["rim3d"]), int(a.get("window_enc_hops") or a.get("enc_ctx_layers") or 0),
               float(a["overlap"]), int(a["knn"]))
        kind = ("encctx, no messages" if (ck["config"].get("enc_ctx_kw") or {}).get("no_edges") else
                f"encctx {ck['config']['enc_ctx_kw']['n_layers']} hops" if ck["config"].get("enc_ctx_kw") else "per-patch")
        models.append((lab, load_context_model(path, dev).eval(), win, kind, ck.get("step")))
        del ck
    wins = {m[2] for m in models}
    if len(wins) != 1:
        raise SystemExit(f"checkpoints trained on different windows {wins}; run them separately")
    crop, rim, wh, ov, knn = wins.pop()
    t0 = time.time()
    st = Grid3DRegionStream(args.source, split="test", batch=1, crop=crop, rim=rim, overlap=ov, knn=knn, enc_hops=wh,
                            workers=args.workers, vols_per_read=1, batches_per_read=1)
    nL, n_o = st.nL, st.nL - crop + 1
    rng = np.random.default_rng(0)
    fixed = [(n_o // 2,) * 3, (0, n_o // 2, n_o // 2), (0, 0, n_o // 2), (0, 0, 0), (n_o - 1, 0, n_o - 1),
             (3, 7, n_o - 1)] if n_o > 1 else [(0, 0, 0)]
    pls = [np.asarray(o) for o in dict.fromkeys(fixed)] + ([rng.integers(0, n_o, 3) for _ in range(args.n_random)]
                                                          if n_o > 1 else [])
    gl, geo = volume_geometry(data.shape, 2, data.dx, ov, knn, workers=args.workers)
    bz = to_device(collate([with_values(geo, gl.carve, np.zeros(int(np.prod(data.shape)), np.float32))]), dev)
    wgeo = {}
    for o in pls:
        e = st.edges(o)
        if e not in wgeo:
            wr = st.geometry(e)["q_gidx"]
            wgeo[e] = np.unravel_index(wr, (crop * 2,) * 3)
    print(f"[gap] {args.source}: crop {crop} / rim {rim} / filter for {wh} hops, {len(pls)} placements, members {members} "
          f"x t {times} x {data.fields} ({time.time() - t0:.0f} s setup)", flush=True)
    acc = {lab: dict(tok=0.0, mix=0.0, ew=0.0, eW=0.0, n=0, wl=0, wd=0, sl=0, sd=0) for lab, *_ in models}
    msg = {lab: dict(cd=0, cn=0, dmsg=0.0, dctx=0.0, nf=0, e1=0.0, e0=0.0, den=0.0) for lab, model, *_ in models
           if getattr(model, "enc_ctx", None) is not None and not model.enc_ctx.no_edges}
    spread = {lab: [0.0, 0.0, 0] for lab, model, *_ in models if getattr(model, "enc_ctx", None) is not None}
    with h5py.File(data.path, "r") as h, torch.no_grad():
        for mem in members:
            for t in times:
                vols = data.read(h, mem, t)
                for fi, f in enumerate(data.fields):
                    vn = np.ascontiguousarray(vols[fi], dtype=np.float32)
                    for lab, model, *_ in models:
                        zW, miW, aiW = E3.ctx_tokens(model, vn, dev, bz)
                        rW = np.empty(vn.size, np.float32)
                        rW[geo["q_gidx"]] = model.decode(zW, bz, chunk=262144).float().cpu().numpy()
                        if lab in spread:               # module spread: per-leaf signal vs constant shift
                            fs_ = E3_feat(E3, model, vn, dev)
                            dl = model.enc_ctx(fs_, bz["leaf_logh"], bz["leaf_logn"], bz["e_src"], bz["e_dst"], bz["e_rel"],
                                               bz["e_logr"]) - fs_
                            spread[lab][0] += float(dl.std(0).mean()); spread[lab][1] += float(dl.mean(0).abs().mean())
                            spread[lab][2] += 1
                        if lab in msg:                  # message usage: the same model, messages removed at eval
                            q = msg[lab]
                            mu, sd = data.stats[f]
                            raw = vn * sd + mu
                            model.enc_ctx.no_edges = True
                            try:
                                z0, mi0, ai0 = E3.ctx_tokens(model, vn, dev, bz)
                                f0 = E3_feat(E3, model, vn, dev)
                                fn = model.enc_ctx(f0, bz["leaf_logh"], bz["leaf_logn"], bz["e_src"], bz["e_dst"],
                                                   bz["e_rel"], bz["e_logr"])
                            finally:
                                model.enc_ctx.no_edges = False
                            fm = model.enc_ctx(f0, bz["leaf_logh"], bz["leaf_logn"], bz["e_src"], bz["e_dst"],
                                               bz["e_rel"], bz["e_logr"])
                            r0 = np.empty(vn.size, np.float32)
                            r0[geo["q_gidx"]] = model.decode(z0, bz, chunk=262144).float().cpu().numpy()
                            q["cd"] += int(((mi0 != miW) | (ai0 != aiW)).sum()); q["cn"] += int(miW.numel())
                            q["dmsg"] += float((fm - fn).abs().mean()); q["dctx"] += float((fm - f0).abs().mean())
                            q["nf"] += 1
                            q["e1"] += float(np.abs(rW.reshape(vn.shape) * sd + mu - raw).sum())
                            q["e0"] += float(np.abs(r0.reshape(vn.shape) * sd + mu - raw).sum())
                            q["den"] += float(np.abs(raw).sum())
                        a = acc[lab]
                        for o in pls:
                            bw = to_device(collate([st.window(vn, o)]), dev)
                            zw, miw, aiw = model.tokens(bw["leaf_pos"], bw["leaf_val"], bw["leaf_mask"], graph=bw)
                            gid = torch.from_numpy(st.global_ids(o)).to(dev)
                            ow = model.decode(zw, bw).float().cpu().numpy()
                            ox = model.decode(zW[gid], bw).float().cpu().numpy()
                            ii, jj, kk = wgeo[st.edges(o)]
                            grow = np.ravel_multi_index((o[0] * 2 + ii, o[1] * 2 + jj, o[2] * 2 + kk), vn.shape)
                            tr = vn.ravel()[grow]
                            a["tok"] += float(np.abs(ow - ox).sum()); a["mix"] += float(np.abs(ox - rW[grow]).sum())
                            a["ew"] += float(np.abs(ow - tr).sum()); a["eW"] += float(np.abs(rW[grow] - tr).sum())
                            a["n"] += len(grow)
                            dif = ((miw != miW[gid]) | (aiw != aiW[gid]))
                            a["wl"] += int(dif.numel()); a["wd"] += int(dif.sum())
                            ql = torch.unique(bw["q_leaf"])
                            a["sl"] += int(ql.numel()); a["sd"] += int(dif[ql].sum())
            print(f"  member {mem} done ({time.time() - t0:.0f} s)", flush=True)
    lines = [f"Train/eval window gap ({args.source}; scripts/diag_encctx_window_gap.py): crop {crop} / rim {rim} windows with "
             f"the {wh}-hop dependency-box filter (the runs' windows), {len(pls)} placements (interior, domain face / edge / "
             f"corner, {args.n_random} random) x test members {members} x t {times} x {data.fields}; z units, mean over the "
             f"scored voxels",
             "  tok_gap   = |decode_window(window tokens) - decode_window(whole-volume tokens)|  (encoder-context-only mismatch)",
             "  mix_gap   = |decode_window(whole tokens) - decode_whole(whole tokens)|           (decoder-mixer truncation)",
             "  err_win / err_whole = |window decode - truth| / |whole-volume decode - truth| on the same voxels",
             f"{'model':12s} {'kind':22s} {'step':>7s} {'tok_gap':>9s} {'mix_gap':>9s} {'err_win':>9s} {'err_whole':>9s} "
             f"{'tok/err':>8s} {'mix/err':>8s}  codes != whole: window leaves | scored leaves"]
    for lab, _, _, kind, step in models:
        a = acc[lab]; n = max(a["n"], 1)
        lines.append(f"{lab:12s} {kind:22s} {str(step):>7s} {a['tok'] / n:9.2e} {a['mix'] / n:9.2e} {a['ew'] / n:9.5f} "
                     f"{a['eW'] / n:9.5f} {a['tok'] / max(a['eW'], 1e-30):8.2e} {a['mix'] / max(a['eW'], 1e-30):8.2e}  "
                     f"{100 * a['wd'] / max(a['wl'], 1):.2f}% of {a['wl']:,} | {100 * a['sd'] / max(a['sl'], 1):.3f}% of "
                     f"{a['sl']:,}")
    lines.append("  (per-patch arms: tok_gap and differing codes are GPU arithmetic noise only (chunk shapes differ between "
                 "window and whole volume); the encoder-context arm's excess tok_gap is the training-only mismatch)")
    if msg:
        lines.append("\nMessage usage (whole volumes, all voxels; the same trained model re-encoded with the messages removed "
                     "at eval, EncoderContext.no_edges on):")
        for lab, q in msg.items():
            lines.append(f"  {lab:12s} codes changed by removing the messages: {100 * q['cd'] / max(q['cn'], 1):.3f}% of "
                         f"{q['cn']:,}; feature space: mean|f'(msgs) - f'(none)| {q['dmsg'] / max(q['nf'], 1):.2e} vs mean|f' - f| "
                         f"{q['dctx'] / max(q['nf'], 1):.2e}; rel-L1 (physical, pooled) with messages "
                         f"{100 * q['e1'] / max(q['den'], 1e-30):.3f}% vs messages removed {100 * q['e0'] / max(q['den'], 1e-30):.3f}%")
    if spread:
        lines.append("\nEncoder-context module spread (delta = f' - f over the leaves of each whole volume, averaged): "
                     "spread / offset << 1 = collapsed to a constant feature shift")
        for lab, (sp_, of_, n_) in spread.items():
            n_ = max(n_, 1)
            lines.append(f"  {lab:12s} spread {sp_ / n_:.2e}  offset {of_ / n_:.2e}  spread/offset {sp_ / max(of_, 1e-30):.2e}"
                         + ("   <- COLLAPSED" if sp_ < 0.01 * of_ else ""))
    txt = "\n".join(lines)
    print(txt, flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(txt + "\n")


if __name__ == "__main__":
    main()
