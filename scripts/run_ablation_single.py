"""Run a single ablation study.

Usage:
    python run_ablation_single.py --config configs/train_full.yaml \
                                  --ablation_config configs/ablation_configs.yaml \
                                  --ablation no_oic \
                                  --output_dir ./outputs/ablations/no_oic
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from icowm.utils.config import get_config, Config


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base (override wins)."""
    result = copy.deepcopy(base)
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = deep_merge(result[k], v)
        else:
            result[k] = v
    return result


def run_ablation(args):
    # Load base config
    base_cfg = get_config(args.config)

    # Load ablation config
    with open(args.ablation_config) as f:
        ablation_defs = yaml.safe_load(f)

    ablation_name = args.ablation
    if ablation_name not in ablation_defs.get("ablations", {}):
        avail = list(ablation_defs.get("ablations", {}).keys())
        raise ValueError(f"Unknown ablation '{ablation_name}'. Available: {avail}")

    overrides = ablation_defs["ablations"][ablation_name]
    note = overrides.pop("note", "")
    print(f"=== Ablation: {ablation_name} ===")
    print(f"Note: {note}")
    print(f"Overrides: {overrides}")

    # Merge overrides into base config
    merged_data = deep_merge(base_cfg._data, overrides)

    # Override output paths
    output_dir = Path(args.output_dir)
    merged_data.setdefault("paths", {})
    merged_data["paths"]["output_dir"] = str(output_dir)
    merged_data["paths"]["checkpoint_dir"] = str(output_dir / "checkpoints")
    merged_data["paths"]["log_dir"] = str(output_dir / "logs")

    cfg = Config(merged_data)

    # Import and run trainer
    from icowm.train.trainer import Trainer
    trainer = Trainer(cfg)
    trainer.train()

    print(f"=== Ablation {ablation_name} complete ===")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--ablation_config", type=str, required=True)
    parser.add_argument("--ablation", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    args = parser.parse_args()
    run_ablation(args)
