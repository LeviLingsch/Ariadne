import os
import sys
from pathlib import Path
import logging
from accelerate import Accelerator
from accelerate.logging import get_logger


def log_metric(logger, name, value, epoch, global_step, log_wandb):
    # .6g not .6f: an annealing LR (9.99e-05) renders as "0.000100" under
    # .6f, which looks identical to a frozen schedule.
    logger.info(f"[epoch {epoch}, step {global_step}] {name}: {value:.6g}")
    if log_wandb:
        logger.wandb_log({name: value}, step=global_step, epoch=epoch)


def create_logger(
    accelerator: Accelerator,
    logging_dir=None,
    *,
    all_processes: bool = False,
    log_level: str = "INFO",
    enable_wandb: bool = False,
    wandb_init_kwargs: dict | None = None,
):
    logger = get_logger(__name__, log_level=log_level)

    # Attach a stdout handler on the main process so progress appears in SLURM
    # .out files (and in interactive runs). Without this, `logger.info(...)`
    # only ever lands in the file handler below.
    if all_processes or accelerator.is_main_process:
        sh = logging.StreamHandler(stream=sys.stdout)
        sh.setFormatter(logging.Formatter("[%(asctime)s] %(message)s", "%Y-%m-%d %H:%M:%S"))
        logger.logger.addHandler(sh)
        logger.logger.setLevel(getattr(logging, log_level))
        # Force any buffered prints to flush
        try:
            sys.stdout.reconfigure(line_buffering=True)
        except Exception:
            pass

    if logging_dir and (all_processes or accelerator.is_main_process):
        logging_dir = Path(logging_dir)
        logging_dir.mkdir(parents=True, exist_ok=True)
        name = (wandb_init_kwargs or {}).get("name", "run")
        fh = logging.FileHandler(logging_dir / f"{name}.txt", mode="a")
        fh.setFormatter(logging.Formatter("[%(asctime)s] %(message)s", "%Y-%m-%d %H:%M:%S"))
        logger.logger.addHandler(fh)

    # Default: a no-op that tolerates any signature.
    logger.wandb_log = lambda *args, **kwargs: None

    if enable_wandb and (all_processes or accelerator.is_main_process):
        # Talk to wandb directly rather than through accelerate's tracker
        # system. The previous code set `accelerator.state.log_with`, but
        # log_with lives on the Accelerator (and is fixed at construction),
        # so init_trackers() saw an empty tracker list and logged nothing.
        try:
            import wandb as _wandb
        except ImportError:
            logger.info("wandb requested but not installed - continuing without it")
        else:
            kw = dict(wandb_init_kwargs or {})
            _wandb.init(
                project=kw.pop("project", "ariadne"),
                name=kw.pop("name", None),
                entity=kw.pop("entity", None),
                config=kw.pop("config", None),
                mode=os.environ.get("WANDB_MODE", "online"),
            )

            def _wandb_log(metrics, step=None, epoch=None):
                # log_metric passes epoch=; the old lambda only accepted
                # (metrics, step) and raised TypeError on the first call.
                payload = metrics if isinstance(metrics, dict) else {"value": metrics}
                if epoch is not None:
                    payload = {**payload, "epoch": epoch}
                _wandb.log(payload, step=step)

            logger.wandb_log = _wandb_log
            logger.info(f"wandb logging enabled (mode={os.environ.get('WANDB_MODE','online')})")

    return logger
