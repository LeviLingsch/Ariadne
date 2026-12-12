from pathlib import Path
import torch
from accelerate import Accelerator


def save_checkpoint(
    accelerator: Accelerator,
    step: int,
    checkpoint_dir="./checkpoints",
    name: str = "checkpoint",
    ema=None,
):
    accelerator.print(f"Saving checkpoint {step}.")
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    accelerator.save_state(checkpoint_dir / name, safe_serialization=False)
    if ema is not None and accelerator.is_main_process:
        torch.save(ema.state_dict(), checkpoint_dir / name / "ema.pt")


def load_checkpoint(
    accelerator: Accelerator,
    checkpoint_dir="./checkpoints",
    name: str = "checkpoint",
    ema=None,
):
    accelerator.print(f"Loading checkpoint {name}.")
    checkpoint_dir = Path(checkpoint_dir)
    accelerator.load_state(checkpoint_dir / name)
    ema_path = checkpoint_dir / name / "ema.pt"
    if ema is not None and ema_path.exists():
        ema.load_state_dict(torch.load(ema_path, map_location=accelerator.device))


def load_finetune_weights(
    accelerator: Accelerator,
    model,
    ema,
    checkpoint_path,
    strict: bool = True,
):
    """Initialize model (+ EMA) weights from another experiment's checkpoint.

    Unlike `load_checkpoint`, this does NOT restore optimizer state or the
    step counter — it only seeds the weights, so a fresh optimizer/scheduler
    fine-tunes them on a new dataset.

    Set `strict=False` when the target model has *extra* submodules absent from
    the checkpoint (e.g. the multi-res coarse branch): the shared (fine) weights
    are loaded and the new modules stay at their fresh initialization. When
    strict=False the EMA is NOT seeded from the checkpoint (its parameter set
    differs — it must be rebuilt over the new trainable params by the caller).
    """
    checkpoint_path = Path(checkpoint_path)
    weights_path = checkpoint_path / "pytorch_model.bin"
    if not weights_path.exists():
        raise FileNotFoundError(f"Fine-tune init weights not found: {weights_path}")
    accelerator.print(f"Loading fine-tune init weights from {weights_path} (strict={strict})")
    state = torch.load(weights_path, map_location=accelerator.device)
    cleaned = {k.removeprefix("module."): v for k, v in state.items()}
    result = accelerator.unwrap_model(model).load_state_dict(cleaned, strict=strict)
    if not strict:
        missing = [k for k in getattr(result, "missing_keys", [])]
        unexpected = [k for k in getattr(result, "unexpected_keys", [])]
        accelerator.print(
            f"  loaded base weights; {len(missing)} missing (newly-initialized) "
            f"and {len(unexpected)} unexpected keys"
        )
        if unexpected:
            accelerator.print(f"  unexpected keys (first few): {unexpected[:5]}")
        # Do not seed EMA: it is defined over the new trainable params only.
        return

    ema_path = checkpoint_path / "ema.pt"
    if ema is not None and ema_path.exists():
        ema.load_state_dict(torch.load(ema_path, map_location=accelerator.device))
        accelerator.print(f"Loaded EMA state from {ema_path}")
