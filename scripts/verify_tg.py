"""Verify the Taylor-Green arms build at the intended bottleneck, that the
contiguous split is what the config claims, and benchmark to size epochs."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
from omegaconf import OmegaConf
from ariadne.systems import SYSTEM_REGISTRY
from ariadne.dataloader.dataloader import _split_members_contiguous
from ariadne.model.building_blocks.blocks.encoder_decoder_3d import (
    DepthToSpaceUpsample3D, AdaptiveGroupNorm3d)

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dcfg = OmegaConf.load("ariadne/configs/data_3d_taylorgreen.yaml")
tr, va, te = _split_members_contiguous(10000, int(dcfg.n_train_members))
print(f"split: train {tr[0]}..{tr[-1]} ({len(tr)}) | val {va[0]}..{va[-1]} ({len(va)}) "
      f"| test {te[0]}..{te[-1]} ({len(te)})")
pool = len(tr) * 51 * 3
print(f"train pool = {len(tr)} members x 51 times x 3 fields = {pool:,} samples; "
      f"drawing {int(dcfg.max_train_samples):,}\n")

for arm, want in (("16cubed", 16), ("8cubed", 8)):
    cfg = OmegaConf.load(f"ariadne/configs/model_ae_phaedra_3d_tg_{arm}.yaml")
    task = SYSTEM_REGISTRY[cfg.system_class](cfg); m = task.model.to(dev)
    n = sum(p.numel() for p in m.parameters())
    assert sum(isinstance(x, DepthToSpaceUpsample3D) for x in m.modules()) == len(list(cfg.tokenizer_hyperparameters.vae_hyperparameters.down_factors))
    assert sum(isinstance(x, AdaptiveGroupNorm3d) for x in m.modules()) > 0
    assert m.entropy_weight > 0

    B = int(cfg.system_config.dataloader_kwargs.batch_size)
    x = torch.randn(B, 1, 32, 32, 32, device=dev)
    m.train()
    with torch.autocast("cuda", torch.bfloat16, enabled=dev.type == "cuda"):
        rec, emb, quant, toks, _ = m(x)
    mt, at = toks
    assert tuple(mt.shape) == (B, want, want, want), f"{arm}: morph {mt.shape} != {want}^3"
    assert tuple(at.shape) == (B, want, want, want)
    assert rec.shape == x.shape
    (torch.nn.functional.l1_loss(rec.float(), x) + emb.float()).backward()

    bps = float("nan"); peak = float("nan")
    if dev.type == "cuda":
        opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
        for _ in range(3):
            opt.zero_grad()
            with torch.autocast("cuda", torch.bfloat16):
                r, e, *_ = m(x); l = torch.nn.functional.l1_loss(r.float(), x) + e.float()
            l.backward(); opt.step()
        torch.cuda.synchronize(); t0 = time.time(); N = 10
        for _ in range(N):
            opt.zero_grad()
            with torch.autocast("cuda", torch.bfloat16):
                r, e, *_ = m(x); l = torch.nn.functional.l1_loss(r.float(), x) + e.float()
            l.backward(); opt.step()
        torch.cuda.synchronize(); bps = N / (time.time() - t0)
        peak = torch.cuda.max_memory_allocated() / 2**30; torch.cuda.reset_peak_memory_stats()

    print(f"{arm}: params={n/1e6:5.2f}M  bottleneck={want}^3 ({want**3} tok/field)  "
          f"emb_loss={float(emb):+.4f}  {bps:.1f} batch/s (B={B})  peak {peak:.1f} GiB")
    if bps == bps:
        S = int(dcfg.max_train_samples)
        for E in (2, 4, 6):
            nb = S // B * E
            print(f"      epochs={E}: {nb:6d} batches -> {nb/bps/3600:5.2f} h, {nb//8:5d} opt steps")
    del m, task, x
    if dev.type == "cuda": torch.cuda.empty_cache()
    print()
print("TAYLOR-GREEN ARMS VERIFIED")
