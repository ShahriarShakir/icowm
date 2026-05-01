#!/usr/bin/env python3
"""Full evaluation script.

Usage:
    python scripts/eval_all.py --checkpoint outputs/checkpoints/best.pt [--config configs/base.yaml]
"""

from __future__ import annotations

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from loguru import logger

from icowm.utils.config import get_config
from icowm.utils.seed import seed_everything
from icowm.utils.device import get_device
from icowm.models.icowm_model import ICOWM
from icowm.data.datasets import build_dataloader
from icowm.data.occlusion_interventions import OcclusionInterventionGenerator
from icowm.eval.eval_protocol import run_evaluation_protocol
from icowm.train.checkpointing import load_checkpoint


def main():
    parser = argparse.ArgumentParser(description="ICOWM Full Evaluation")
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoint")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir", default="outputs/eval_results")
    parser.add_argument("--tag", default="eval")
    args = parser.parse_args()

    cfg = get_config(args.config)
    seed_everything(42)
    device = get_device()

    # Build model and load checkpoint
    model = ICOWM(cfg).to(device)
    load_checkpoint(args.checkpoint, model, map_location=str(device))
    logger.info(f"Loaded checkpoint from {args.checkpoint}")

    # Build eval dataloader
    val_loader = build_dataloader(cfg, split="val")
    intv_gen = OcclusionInterventionGenerator(cfg)

    # Run evaluation
    metrics = run_evaluation_protocol(
        model=model,
        dataloader=val_loader,
        intervention_gen=intv_gen,
        cfg=cfg,
        output_dir=args.output_dir,
        tag=args.tag,
    )

    logger.info("=== Evaluation Results ===")
    for k, v in sorted(metrics.items()):
        if isinstance(v, float):
            logger.info(f"  {k:30s}: {v:.6f}")

    logger.info(f"Results saved to {args.output_dir}/")


if __name__ == "__main__":
    main()
