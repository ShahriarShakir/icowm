"""Training loops: one epoch train & validation."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader
from loguru import logger
from tqdm import tqdm

from ..losses.total_loss import compute_total_loss
from ..eval.metrics_core import compute_all_metrics
from ..eval.metrics_rollout import aggregate_epoch_metrics


def train_one_epoch(
    model: torch.nn.Module,
    dataloader: DataLoader,
    intervention_gen,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler: torch.amp.GradScaler | None,
    cfg,
    device: torch.device,
    epoch: int,
    global_step: int,
    log_backend=None,
) -> tuple[dict[str, float], int]:
    """Run one training epoch.

    Returns:
        (epoch_metrics, updated_global_step).
    """
    model.train()
    use_amp = cfg.get("training.amp", True) and device.type == "cuda"
    grad_clip = cfg.get("training.gradient_clip_norm", 1.0)
    log_interval = cfg.get("training.log_interval", 20)

    epoch_losses = []
    batch_count = 0

    pbar = tqdm(dataloader, desc=f"Train E{epoch}", leave=False)
    for batch in pbar:
        clips = batch["clip"].to(device, non_blocking=True)
        B, T, C, H, W = clips.shape

        # Generate interventions
        intv = intervention_gen(clips)
        clips_intervened = clips * (1 - intv.masks) + intv.masks * 0.5
        severity = intv.severity.to(device)
        visibility = intv.visibility.to(device)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", enabled=use_amp):
            output = model(clips, clips_intervened)
            total_loss, loss_dict = compute_total_loss(
                output, severity, visibility, cfg, clean_frames=clips,
            )

        if scaler is not None:
            scaler.scale(total_loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            total_loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        if scheduler is not None:
            scheduler.step()

        global_step += 1
        batch_count += 1

        # Detach loss values
        loss_vals = {k: v.item() if isinstance(v, torch.Tensor) else v
                     for k, v in loss_dict.items()}
        epoch_losses.append(loss_vals)

        # Progress bar
        pbar.set_postfix(loss=f"{total_loss.item():.4f}")

        # Logging
        if log_backend and global_step % log_interval == 0:
            for k, v in loss_vals.items():
                log_backend.log_scalar(f"train/{k}", v, global_step)
            lr = optimizer.param_groups[0]["lr"]
            log_backend.log_scalar("train/lr", lr, global_step)

    epoch_metrics = aggregate_epoch_metrics(epoch_losses)
    return epoch_metrics, global_step


@torch.no_grad()
def validate_one_epoch(
    model: torch.nn.Module,
    dataloader: DataLoader,
    intervention_gen,
    cfg,
    device: torch.device,
    epoch: int,
    global_step: int,
    log_backend=None,
) -> dict[str, float]:
    """Run one validation epoch.

    Returns:
        Aggregated validation metrics.
    """
    model.eval()
    use_amp = cfg.get("training.amp", True) and device.type == "cuda"

    all_metrics = []
    all_losses = []

    for batch in tqdm(dataloader, desc=f"Val E{epoch}", leave=False):
        clips = batch["clip"].to(device, non_blocking=True)

        intv = intervention_gen(clips)
        clips_intervened = clips * (1 - intv.masks) + intv.masks * 0.5
        severity = intv.severity.to(device)
        visibility = intv.visibility.to(device)

        with torch.amp.autocast("cuda", enabled=use_amp):
            output = model(clips, clips_intervened)
            total_loss, loss_dict = compute_total_loss(
                output, severity, visibility, cfg, clean_frames=clips,
            )

        loss_vals = {k: v.item() if isinstance(v, torch.Tensor) else v
                     for k, v in loss_dict.items()}
        all_losses.append(loss_vals)

        # Full metrics
        batch_m = compute_all_metrics(
            z_amodal_clean=output.z_amodal_clean,
            z_amodal_intervened=output.z_amodal_intervened,
            z_vis_clean=output.z_vis_clean,
            z_vis_intervened=output.z_vis_intervened,
            severity=severity,
            visibility=visibility,
            policy_clean=output.policy_clean,
            policy_intervened=output.policy_intervened,
            policy_mode=cfg.get("model.policy_head.mode", "value"),
        )
        all_metrics.append(batch_m)

    # Aggregate
    val_losses = aggregate_epoch_metrics(all_losses)
    val_metrics = aggregate_epoch_metrics(all_metrics)
    combined = {**{f"val/{k}": v for k, v in val_losses.items()},
                **{f"val/{k}": v for k, v in val_metrics.items()}}

    # Log
    if log_backend:
        for k, v in combined.items():
            log_backend.log_scalar(k, v, global_step)

    return combined
