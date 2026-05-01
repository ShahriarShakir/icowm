"""Checkpoint save / resume utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from loguru import logger


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any | None,
    scaler: torch.amp.GradScaler | None,
    epoch: int,
    global_step: int,
    metrics: dict[str, float] | None = None,
    extra: dict | None = None,
) -> None:
    """Save training checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    state = {
        "epoch": epoch,
        "global_step": global_step,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }
    if scheduler is not None:
        state["scheduler_state_dict"] = scheduler.state_dict()
    if scaler is not None:
        state["scaler_state_dict"] = scaler.state_dict()
    if metrics is not None:
        state["metrics"] = metrics
    if extra is not None:
        state["extra"] = extra

    torch.save(state, path)
    logger.info(f"Checkpoint saved → {path} (epoch {epoch}, step {global_step})")


def load_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    scaler: torch.amp.GradScaler | None = None,
    map_location: str = "cpu",
    strict: bool = True,
) -> dict:
    """Load training checkpoint.

    Returns:
        The full checkpoint dictionary (includes epoch, global_step, metrics).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    ckpt = torch.load(path, map_location=map_location, weights_only=False)

    model.load_state_dict(ckpt["model_state_dict"], strict=strict)
    logger.info(f"Model loaded from {path}")

    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        logger.info("Optimizer state restored")

    if scheduler is not None and "scheduler_state_dict" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        logger.info("Scheduler state restored")

    if scaler is not None and "scaler_state_dict" in ckpt:
        scaler.load_state_dict(ckpt["scaler_state_dict"])
        logger.info("GradScaler state restored")

    return ckpt


def find_latest_checkpoint(ckpt_dir: str | Path) -> Path | None:
    """Find the highest-epoch checkpoint in a directory.

    Prefers ``epoch_XXXX.pt`` files sorted by epoch number.
    Falls back to most-recently-modified ``.pt`` file if no epoch
    checkpoints exist (e.g. only ``best.pt``).
    """
    ckpt_dir = Path(ckpt_dir)
    if not ckpt_dir.exists():
        return None

    # Prefer epoch-numbered checkpoints (resume from latest training state)
    import re
    epoch_ckpts = []
    for p in ckpt_dir.glob("epoch_*.pt"):
        m = re.search(r"epoch_(\d+)", p.stem)
        if m:
            epoch_ckpts.append((int(m.group(1)), p))

    if epoch_ckpts:
        epoch_ckpts.sort(key=lambda x: x[0])
        latest = epoch_ckpts[-1][1]
        logger.info(f"Found latest epoch checkpoint: {latest.name}")
        return latest

    # Fall back to any .pt file (e.g. best.pt)
    ckpts = sorted(ckpt_dir.glob("*.pt"), key=lambda p: p.stat().st_mtime)
    if ckpts:
        logger.info(f"No epoch checkpoints; falling back to {ckpts[-1].name}")
        return ckpts[-1]

    return None
