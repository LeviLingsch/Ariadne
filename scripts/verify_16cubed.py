"""Build each 16^3 arm, verify structure/shapes/entropy, and benchmark speed."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
from omegaconf import OmegaConf
from ariadne.systems import SYSTEM_REGISTRY
from ariadne.model.building_blocks.blocks.encoder_decoder_3d import (
    DepthToSpaceUpsample3D, AdaptiveGroupNorm3d)

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"device={dev}\n")
for arm in ("A", "C", "D"):
    cfg = OmegaConf.load(f"ariadne/configs/model_ae_phaedra_3d_16cubed_{arm}.yaml")
    task = SYSTEM_REGISTRY[cfg.system_class](cfg)
    m = task.model.to(dev)
    n = sum(p.numel() for p in m.parameters())

    # structural assertions
    d2s = sum(isinstance(mm, DepthToSpaceUpsample3D) for mm in m.modules())
    agn = sum(isinstance(mm, AdaptiveGroupNorm3d) for mm in m.modules())
    assert d2s > 0, "depth_to_space upsample not installed"
    assert agn > 0, "adaptive GroupNorm not installed"
    assert m.entropy_weight > 0, "entropy regularizer disabled"

    B = int(cfg.system_config.dataloader_kwargs.batch_size)
    x = torch.randn(B, 1, 64, 64, 64, device=dev)
    m.train()
    with torch.autocast("cuda", torch.bfloat16, enabled=dev.type == "cuda"):
        rec, emb, quant, toks, _ = m(x)
    mt, at = toks
    assert tuple(mt.shape) == (B, 16, 16, 16), f"morph tokens {mt.shape} != 16^3"
    assert tuple(at.shape) == (B, 16, 16, 16), f"amp tokens {at.shape} != 16^3"
    assert rec.shape == x.shape, f"recon {rec.shape}"
    assert mt.max().item() < m.quantizer.codebook_size
    assert at.max().item() < m.approximate_continuous.codebook_size

    # entropy must be live and differentiable
    loss = torch.nn.functional.l1_loss(rec.float(), x) + emb.float()
    loss.backward()
    gnorm = sum(float(p.grad.norm()) for p in m.parameters() if p.grad is not None)
    assert gnorm > 0 and torch.isfinite(torch.tensor(gnorm))

    # speed
    if dev.type == "cuda":
        opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
        for _ in range(2):
            opt.zero_grad()
            with torch.autocast("cuda", torch.bfloat16):
                r, e, *_ = m(x)
                l = torch.nn.functional.l1_loss(r.float(), x) + e.float()
            l.backward(); opt.step()
        torch.cuda.synchronize(); t0 = time.time(); N = 8
        for _ in range(N):
            opt.zero_grad()
            with torch.autocast("cuda", torch.bfloat16):
                r, e, *_ = m(x)
                l = torch.nn.functional.l1_loss(r.float(), x) + e.float()
            l.backward(); opt.step()
        torch.cuda.synchronize()
        bps = N / (time.time() - t0)
        peak = torch.cuda.max_memory_allocated() / 2**30
        torch.cuda.reset_peak_memory_stats()
    else:
        bps, peak = float("nan"), float("nan")

    print(f"arm {arm}: params={n/1e6:6.2f}M  morph_cb={m.quantizer.codebook_size:5d} "
          f"amp_cb={m.approximate_continuous.codebook_size:4d}  d2s={d2s} adaGN={agn}")
    print(f"        tokens {tuple(mt.shape)} x2 | recon {tuple(rec.shape)} | "
          f"emb_loss={float(emb):+.4f} | {bps:.2f} batch/s (B={B}) | peak {peak:.1f} GiB")
    if bps == bps:
        for E in (2, 3, 4):
            tot = 40000 // B * E
            print(f"          epochs={E}: {tot} batches -> {tot/bps/3600:5.2f} h, "
                  f"{(tot//8)} optimizer steps")
    del m, task, x
    if dev.type == "cuda": torch.cuda.empty_cache()
    print()
print("ALL 16^3 ARMS VERIFIED")
