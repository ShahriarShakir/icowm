#!/usr/bin/env python3
"""Debug forward pass — smoke test the entire pipeline.

Runs one batch through: data → interventions → model → losses → metrics.
Prints every tensor shape and every loss value. Use this before full GPU
training to catch shape mismatches.

Usage:
    python scripts/debug_forward.py [--config configs/base.yaml]
"""

from __future__ import annotations

import sys
import argparse
from pathlib import Path

# Ensure repository root is on sys.path so `import icowm` works
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from loguru import logger

from icowm.utils.config import get_config
from icowm.utils.seed import seed_everything
from icowm.utils.device import get_device, device_info
from icowm.models.icowm_model import ICOWM
from icowm.data.datasets import build_dataloader
from icowm.data.occlusion_interventions import OcclusionInterventionGenerator
from icowm.losses.total_loss import compute_total_loss
from icowm.eval.metrics_core import compute_all_metrics


def main():
    parser = argparse.ArgumentParser(description="ICOWM Debug Forward Pass")
    parser.add_argument("--config", default="configs/base.yaml",
                        help="Path to config YAML")
    args = parser.parse_args()

    cfg = get_config(args.config)
    seed_everything(42)
    device = get_device()
    logger.info(device_info())

    # ----- Model -----
    logger.info("Building model...")
    model = ICOWM(cfg).to(device)
    n_params = model.get_param_count()
    logger.info(f"Total parameters: {n_params['total']:,}")
    for k, v in n_params.items():
        if k != "total":
            logger.info(f"  {k}: {v:,}")

    # ----- Data -----
    logger.info("Building dataloader...")
    loader = build_dataloader(cfg, split="train")
    batch = next(iter(loader))
    clips = batch["clip"].to(device)
    logger.info(f"Clip shape: {clips.shape}")  # [B, T, C, H, W]

    # ----- Interventions -----
    logger.info("Generating interventions...")
    intv_gen = OcclusionInterventionGenerator(cfg)
    intv = intv_gen(clips)
    clips_intervened = clips * (1 - intv.masks) + intv.masks * 0.5

    logger.info(f"  masks:      {intv.masks.shape}")
    logger.info(f"  severity:   {intv.severity.shape}  range [{intv.severity.min():.3f}, {intv.severity.max():.3f}]")
    logger.info(f"  visibility: {intv.visibility.shape} range [{intv.visibility.min():.3f}, {intv.visibility.max():.3f}]")

    # ----- Forward -----
    logger.info("Running forward pass...")
    model.train()
    output = model(clips, clips_intervened)

    logger.info("--- Output shapes ---")
    logger.info(f"  z_vis_clean:        {output.z_vis_clean.shape}")
    logger.info(f"  z_amodal_clean:     {output.z_amodal_clean.shape}")
    _nuis_c = output.z_nuis_clean
    logger.info(f"  z_nuis_clean:       {_nuis_c.shape if _nuis_c is not None else 'None'}")
    logger.info(f"  z_vis_intervened:   {output.z_vis_intervened.shape}")
    logger.info(f"  z_amodal_intervened:{output.z_amodal_intervened.shape}")
    _nuis_i = output.z_nuis_intervened
    logger.info(f"  z_nuis_intervened:  {_nuis_i.shape if _nuis_i is not None else 'None'}")
    logger.info(f"  z_vis_pred_clean:   {output.z_vis_pred_clean.shape}")
    logger.info(f"  z_amodal_pred_clean:{output.z_amodal_pred_clean.shape}")
    if output.policy_clean is not None:
        logger.info(f"  policy_clean:       {output.policy_clean.shape}")
    else:
        logger.info(f"  policy_clean:       None")

    # ----- Losses -----
    logger.info("Computing losses...")
    severity = intv.severity.to(device)
    visibility = intv.visibility.to(device)
    total_loss, loss_dict = compute_total_loss(output, severity, visibility, cfg)

    logger.info("--- Losses ---")
    for k, v in sorted(loss_dict.items()):
        val = v.item() if isinstance(v, torch.Tensor) else v
        logger.info(f"  {k:30s}: {val:.6f}")
    logger.info(f"  {'TOTAL':30s}: {total_loss.item():.6f}")

    # ----- Backward -----
    logger.info("Running backward pass...")
    total_loss.backward()
    total_grad_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total_grad_norm += p.grad.data.norm(2).item() ** 2
    total_grad_norm = total_grad_norm ** 0.5
    logger.info(f"  Total gradient norm: {total_grad_norm:.4f}")

    # ----- Metrics -----
    logger.info("Computing metrics...")
    with torch.no_grad():
        metrics = compute_all_metrics(
            z_amodal_clean=output.z_amodal_clean,
            z_amodal_intervened=output.z_amodal_intervened,
            z_vis_clean=output.z_vis_clean,
            z_vis_intervened=output.z_vis_intervened,
            severity=severity,
            visibility=visibility,
            policy_clean=output.policy_clean,
            policy_intervened=output.policy_intervened,
        )
    logger.info("--- Metrics ---")
    for k, v in sorted(metrics.items()):
        logger.info(f"  {k:30s}: {v:.6f}" if isinstance(v, float) else f"  {k:30s}: {v}")

    logger.info("✓ Debug forward pass completed successfully!")


if __name__ == "__main__":
    main()
