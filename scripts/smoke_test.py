"""
Smoke test for ariadne:
  * builds each of the three model configs,
  * runs a single forward pass on a dummy 64**3 input,
  * verifies that decoded output matches input shape.

Run from the ariadne repo root:
    python scripts/smoke_test.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
from omegaconf import OmegaConf

from ariadne.model.ae_fsq_3d import FSQ_AE_3D


def main():
    cfg_dir = ROOT / "ariadne" / "configs"
    cfgs = [
        cfg_dir / "model_ae_fsq_3d_2x.yaml",
        cfg_dir / "model_ae_fsq_3d_3x.yaml",
        cfg_dir / "model_ae_fsq_3d_4x.yaml",
    ]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.randn(1, 1, 64, 64, 64, device=dev)

    for cfg_path in cfgs:
        cfg = OmegaConf.load(cfg_path)
        model = FSQ_AE_3D(cfg.tokenizer_hyperparameters).to(dev)
        model.eval()
        n_params = sum(p.numel() for p in model.parameters())
        with torch.no_grad():
            dec, emb_loss, quant, tokens, _ = model(x)
        assert dec.shape == x.shape, f"shape mismatch for {cfg_path.name}: {dec.shape}"
        # tokens shape depends on the bottleneck
        bottleneck = quant.shape[-3:]
        tok_shape = tokens.shape if torch.is_tensor(tokens) else "n/a"
        print(
            f"{cfg_path.name:32s}  params={n_params/1e6:6.2f}M  "
            f"bottleneck={bottleneck}  tokens={tok_shape}  "
            f"emb_loss={float(emb_loss):.3e}"
        )

    print("\nSmoke test passed ✓")


if __name__ == "__main__":
    main()
