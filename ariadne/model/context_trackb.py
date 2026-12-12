"""Model construction for the Track B isolating runs (RiemannCurved), used by
scripts/train_context_decoder.py so that the shared training script only needs a one-call hook.

  B1  wider / deeper context decoder: --mix-d / --mix-layers / --ctx-dim (existing flags) and
      --dec-width / --dec-layers (point-decoder field; function-preserving expanded warm start,
      context_decoder_scaling.warm_start_expanded)
  B3  encoder-side context: --enc-ctx-layers K > 0 (EncoderContext, K hops of kNN message passing
      between patches before the quantizers), --enc-ctx-d, --enc-ctx-lr. RiemannCurved: crop / rim checked
      here (check_encctx_windows); 3D grids (shear, tg): the windows' scored leaves are filtered to exact ones by
      region_streams_3d.Grid3DRegionStream(enc_hops = --window-enc-hops, default K)
      --enc-ctx-no-edges: the capacity control for B3, the same EncoderContext (params, zero init, lr) with empty edge
      lists, i.e. a per-patch residual MLP before the head (no messages; tokens stay per patch)
  --init-ctx CKPT  continue from a trained context-decoder checkpoint (its tokenizer incl. a
      fine-tuned encoder, and its decoder) instead of warm-starting from the local decoder; used by
      B3 (from CtxDec_riemann_p4_ftenc, so step 0 == that model) and its continuation control.

With none of these flags the result is exactly the original construction (ContextDecoder at the
tokenizer's field size, ContextDecoder.warm_start, ContextTokenizer).
"""
from __future__ import annotations

import json

import torch

from ariadne.model.context_decoder_scaling import n_params, warm_start_expanded
from ariadne.model.patch_context_decoder import ContextDecoder, ContextTokenizer
from ariadne.model.patch_encoder_context import (EncCtxTokenizer, EncoderContext, check_encctx_windows,
                                                 feature_dim)


def _same(a, b):
    return json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


def build_training_model(args, tok, tok_kw, dec_kw, dev):
    """-> (dec, model, extra_optimizer_groups, extra_cfg). tok is already loaded from --init-tok."""
    dec = ContextDecoder(**dec_kw).to(dev)
    extra_cfg, ck = {}, None
    if getattr(args, "init_ctx", None):
        ck = torch.load(args.init_ctx, map_location=dev)
        c = ck["config"]
        if not _same(c["tok_kw"], tok_kw):
            raise SystemExit(f"--init-ctx {args.init_ctx}: tokenizer config {c['tok_kw']} != --init-tok's {tok_kw}")
        if not _same(c["dec_kw"], dec_kw):
            raise SystemExit(f"--init-ctx {args.init_ctx}: decoder config {c['dec_kw']} != the flags' {dec_kw}")
        tok.load_state_dict(ck["tok"])
        dec.load_state_dict(ck["model"])
        extra_cfg["init_ctx"] = {"path": args.init_ctx, "step": ck.get("step"), "val": ck.get("val"),
                                 "finetuned_encoder": bool(c["args"].get("finetune_encoder"))}
        print(f"[ctx-dec] init from context checkpoint {args.init_ctx} (step {ck.get('step')}, val {ck.get('val')}): "
              "tokenizer (incl. its encoder) and decoder loaded, no warm start", flush=True)
    elif not args.no_warm_start:
        warm_start_expanded(dec, tok)          # == dec.warm_start(tok) at the tokenizer's width / depth
        if (dec.field.width, dec.field.n_layers) != (tok.dec.width, tok.dec.n_layers):
            print(f"[ctx-dec] field {tok.dec.width}x{tok.dec.n_layers} -> {dec.field.width}x{dec.field.n_layers}: "
                  "function-preserving expanded warm start", flush=True)
    kw = dict(finetune_encoder=args.finetune_encoder, pair_budget=args.enc_pairs, grad_pair_budget=args.enc_grad_pairs)
    groups = []
    K = int(getattr(args, "enc_ctx_layers", 0) or 0)
    if getattr(args, "enc_ctx_no_edges", False) and K <= 0:
        raise SystemExit("--enc-ctx-no-edges needs --enc-ctx-layers K > 0 (it is the K-layer module with messages off)")
    if K > 0:
        ekw = dict(feat_dim=feature_dim(tok), d=args.enc_ctx_d, n_layers=K)
        if getattr(args, "enc_ctx_no_edges", False):  # capacity control: same module, messages off (per-patch MLP)
            ekw["no_edges"] = True
        ectx = EncoderContext(**ekw).to(dev)
        if ck is not None and "enc_ctx" in ck and _same(ck["config"].get("enc_ctx_kw"), ekw):
            ectx.load_state_dict(ck["enc_ctx"])
            print("[ctx-dec] encoder context loaded from --init-ctx", flush=True)
        model = EncCtxTokenizer(tok, dec, ectx, **kw)
        groups.append({"params": list(ectx.parameters()), "lr": args.enc_ctx_lr or args.lr})
        extra_cfg.update(enc_ctx_kw=ekw, n_params_enc_ctx=n_params(ectx))
        if args.source == "riemann":
            chk = check_encctx_windows(args.crop, args.rim, K, overlap=args.overlap, knn=args.knn)
            extra_cfg["encctx_window_check"] = chk
            print(f"[ctx-dec] encoder context: {K} hops, d {args.enc_ctx_d}, {n_params(ectx):,} params, lr "
                  f"{args.enc_ctx_lr or args.lr:g}. Windows crop {args.crop} / rim {args.rim}: tokens of every scored "
                  f"leaf's 1-hop neighbours + PoU candidates exact for {chk['scored'] - chk['bad']}/{chk['scored']} "
                  f"scored leaves over all placements" + ("" if chk["bad"] == 0 else
                                                          "  WARNING: TRUNCATED encoder context in training"),
                  flush=True)
        else:
            from ariadne.dataloader.region_streams_3d import GRID3D_CONFIGS, window_enc_hops
            if args.source in GRID3D_CONFIGS:     # 3D grids: Grid3DRegionStream(enc_hops) filters the scored leaves
                wh = window_enc_hops(args)
                if wh < K:
                    raise SystemExit(f"--window-enc-hops {wh} < --enc-ctx-layers {K}: scored leaves would get truncated "
                                     "tokens in training")
                print(f"[ctx-dec] encoder context: {K} hops, d {args.enc_ctx_d}, {n_params(ectx):,} params, lr "
                      f"{args.enc_ctx_lr or args.lr:g}. 3D windows crop {args.crop3d} / rim {args.rim3d}: scored leaves "
                      f"exact for {wh} encoder hops (dependency-box filter; counts in the window check below)", flush=True)
        if ectx.no_edges:
            print(f"[ctx-dec] --enc-ctx-no-edges: CAPACITY CONTROL, the same {K}-layer encoder-context module with EMPTY "
                  "edge lists (no messages between patches): a per-patch residual MLP before the head, tokens per patch",
                  flush=True)
    else:
        model = ContextTokenizer(tok, dec, **kw)
    extra_cfg.update(n_params_tokenizer=n_params(tok), n_params_encoder=n_params(tok.enc),
                     n_params_mixer=n_params(dec.mixer), n_params_field=n_params(dec.field))
    return dec, model.to(dev).train(), groups, extra_cfg
