#!/usr/bin/env python3
"""Run ablation study — systematically disable components.

Usage:
    python scripts/run_ablations.py [--config configs/base.yaml] [--output-dir outputs/ablations]
"""

from __future__ import annotations

import sys
import copy
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from loguru import logger

from icowm.utils.config import get_config, load_config, Config
from icowm.utils.seed import seed_everything
from icowm.utils.device import get_device
from icowm.models.icowm_model import ICOWM
from icowm.data.datasets import build_dataloader
from icowm.data.occlusion_interventions import OcclusionInterventionGenerator
from icowm.eval.eval_protocol import run_evaluation_protocol
from icowm.eval.metrics_rollout import severity_binned_evaluation


# Ablations to run
ABLATIONS = {
    "full_model": {},
    "no_oic_loss": {"losses.lambda_oic": 0.0},
    "no_disentangle": {"losses.lambda_vis_sens": 0.0, "losses.lambda_nuis_decorr": 0.0},
    "no_reappearance": {"losses.lambda_reapp": 0.0},
    "no_planning": {"losses.lambda_plan": 0.0, "model.use_policy": False},
    "no_memory": {"model.use_memory": False},
    "single_latent": {"model.factorization.mode": "single"},
    "no_severity_curriculum": {"intervention.curriculum.enabled": False},
}


def apply_ablation(cfg_dict: dict, overrides: dict) -> dict:
    """Apply ablation overrides to config dict."""
    modified = copy.deepcopy(cfg_dict)
    for key, val in overrides.items():
        parts = key.split(".")
        d = modified
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = val
    return modified


def main():
    parser = argparse.ArgumentParser(description="ICOWM Ablation Study")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir", default="outputs/ablations")
    parser.add_argument("--checkpoint", default=None,
                        help="Pre-trained checkpoint (if evaluating, not training)")
    parser.add_argument("--only", nargs="*", default=None,
                        help="Run only specific ablations")
    args = parser.parse_args()

    base_cfg = get_config(args.config)
    seed_everything(42)
    device = get_device()
    output_root = Path(args.output_dir)

    ablations = ABLATIONS
    if args.only:
        ablations = {k: v for k, v in ablations.items() if k in args.only}

    results_summary = {}

    for abl_name, overrides in ablations.items():
        logger.info(f"\n{'='*60}")
        logger.info(f"Ablation: {abl_name}")
        logger.info(f"  Overrides: {overrides}")
        logger.info(f"{'='*60}")

        # Apply overrides
        abl_dict = apply_ablation(base_cfg._data, overrides)
        abl_cfg = Config(abl_dict)

        abl_dir = output_root / abl_name
        abl_dir.mkdir(parents=True, exist_ok=True)

        try:
            model = ICOWM(abl_cfg).to(device)
            val_loader = build_dataloader(abl_cfg, split="val")
            intv_gen = OcclusionInterventionGenerator(abl_cfg)

            if args.checkpoint:
                from icowm.train.checkpointing import load_checkpoint
                load_checkpoint(args.checkpoint, model, map_location=str(device), strict=False)

            metrics = run_evaluation_protocol(
                model=model,
                dataloader=val_loader,
                intervention_gen=intv_gen,
                cfg=abl_cfg,
                output_dir=str(abl_dir),
                tag=abl_name,
            )

            results_summary[abl_name] = {
                k: v for k, v in metrics.items() if isinstance(v, (int, float))
            }
            logger.info(f"  OIC: {metrics.get('oic_score', 'N/A')}")

        except Exception as e:
            logger.error(f"  Ablation {abl_name} failed: {e}")
            results_summary[abl_name] = {"error": str(e)}

    # Summary table
    logger.info("\n" + "=" * 60)
    logger.info("ABLATION SUMMARY")
    logger.info("=" * 60)
    for name, res in results_summary.items():
        oic = res.get("oic_score", "ERR")
        drift = res.get("drift_mean", "ERR")
        logger.info(f"  {name:25s}  OIC={oic}  drift={drift}")


if __name__ == "__main__":
    main()
