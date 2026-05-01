#!/usr/bin/env python3
"""Stage 2 training: full model with memory + policy head.

Resumes from Stage 1 best checkpoint.

Usage:
    python scripts/train_stage2.py [--config configs/train_stage2.yaml]
"""

from __future__ import annotations

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from loguru import logger
from icowm.utils.config import get_config
from icowm.utils.seed import seed_everything
from icowm.train.trainer import Trainer


def main():
    parser = argparse.ArgumentParser(description="ICOWM Stage 2 Training")
    parser.add_argument("--config", default="configs/train_stage2.yaml")
    parser.add_argument("--seed", type=int, default=None,
                        help="Override cfg.seed")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Override cfg.paths.output_dir and downstream paths")
    parser.add_argument("--run-name", type=str, default=None,
                        help="Override cfg.logging.run_name")
    args = parser.parse_args()

    cfg = get_config(args.config)

    # CLI overrides (used by multi-seed launchers)
    if args.seed is not None:
        cfg.set("seed", args.seed)
    if args.output_dir is not None:
        od = args.output_dir.rstrip("/")
        cfg.set("paths.output_dir", od)
        cfg.set("paths.checkpoint_dir", f"{od}/checkpoints")
        cfg.set("paths.log_dir", f"{od}/logs")
        cfg.set("paths.figure_dir", f"{od}/figures")
        cfg.set("paths.table_dir", f"{od}/tables")
    if args.run_name is not None:
        cfg.set("logging.run_name", args.run_name)

    logger.info(f"Stage 2 training with config: {args.config}")
    logger.info(f"seed={cfg.seed}  output_dir={cfg.paths.output_dir}")
    seed_everything(cfg.seed)

    trainer = Trainer(cfg)
    trainer.run()


if __name__ == "__main__":
    main()

