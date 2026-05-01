"""Optimizer and LR scheduler construction."""

from __future__ import annotations

import math

import torch
from torch.optim import AdamW, SGD
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    CosineAnnealingWarmRestarts,
    LambdaLR,
    SequentialLR,
)

from ..utils.config import Config


def build_optimizer(model: torch.nn.Module, cfg: Config) -> torch.optim.Optimizer:
    """Build optimizer with optional per-group weight decay.

    Biases and LayerNorm parameters are not weight-decayed.
    """
    lr = cfg.get("training.learning_rate", 3e-4)
    wd = cfg.get("training.weight_decay", 1e-4)
    opt_name = cfg.get("training.optimizer", "adamw").lower()

    # Separate parameters
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "bias" in name or "norm" in name or "ln" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": wd},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]

    if opt_name == "adamw":
        return AdamW(param_groups, lr=lr, betas=(0.9, 0.999), eps=1e-8)
    elif opt_name == "sgd":
        return SGD(param_groups, lr=lr, momentum=0.9)
    else:
        raise ValueError(f"Unknown optimizer: {opt_name}")


def _warmup_lambda(current_step: int, warmup_steps: int) -> float:
    if current_step < warmup_steps:
        return float(current_step) / float(max(1, warmup_steps))
    return 1.0


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    cfg: Config,
    steps_per_epoch: int,
) -> torch.optim.lr_scheduler._LRScheduler | None:
    """Build LR scheduler.

    Supports: cosine, cosine_warmup, none.
    """
    sched_name = cfg.get("training.lr_scheduler", "cosine_warmup").lower()
    epochs = cfg.get("training.epochs", 100)

    if sched_name == "none":
        return None

    total_steps = epochs * steps_per_epoch
    warmup_epochs = cfg.get("training.warmup_epochs", 5)
    warmup_steps = warmup_epochs * steps_per_epoch

    if sched_name == "cosine":
        return CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-6)

    elif sched_name == "cosine_warmup":
        warmup_sched = LambdaLR(
            optimizer,
            lr_lambda=lambda step: _warmup_lambda(step, warmup_steps),
        )
        cosine_sched = CosineAnnealingLR(
            optimizer,
            T_max=total_steps - warmup_steps,
            eta_min=1e-6,
        )
        return SequentialLR(
            optimizer,
            schedulers=[warmup_sched, cosine_sched],
            milestones=[warmup_steps],
        )

    raise ValueError(f"Unknown scheduler: {sched_name}")
