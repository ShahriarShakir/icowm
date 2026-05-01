"""Full evaluation protocol.

Runs the complete evaluation pipeline: feed data through model,
compute all metrics, aggregate, bin by severity, export results.
"""

from __future__ import annotations

import json
import csv
from pathlib import Path
from collections import defaultdict

import torch
from torch.utils.data import DataLoader

from ..utils.config import Config
from ..utils.device import get_device
from .metrics_core import compute_all_metrics
from .metrics_rollout import (
    severity_binned_evaluation,
    aggregate_epoch_metrics,
    intervention_type_breakdown,
)


@torch.no_grad()
def evaluate_model(
    model,
    dataloader: DataLoader,
    intervention_gen,
    cfg: Config,
    device: torch.device | None = None,
) -> dict[str, float]:
    """Full evaluation pass.

    Args:
        model:             ICOWM model (eval mode).
        dataloader:        Validation or test DataLoader.
        intervention_gen:  ``OcclusionInterventionGenerator``.
        cfg:               Config object.
        device:            Target device.

    Returns:
        Aggregated metrics dictionary.
    """
    if device is None:
        device = get_device()

    model.eval()
    all_batch_metrics = []
    all_severity_bins = []

    for batch in dataloader:
        clips = batch["clip"].to(device)
        B, T, C, H, W = clips.shape

        # Generate interventions
        intv = intervention_gen(clips)
        clips_intervened = clips * (1 - intv.masks) + intv.masks * 0.5  # grey fill
        severity = intv.severity.to(device)
        visibility = intv.visibility.to(device)

        # Forward pass
        output = model(clips, clips_intervened)

        # Core metrics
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
        all_batch_metrics.append(batch_m)

        # Severity-binned
        sev_bins = severity_binned_evaluation(
            output.z_amodal_clean,
            output.z_amodal_intervened,
            severity,
            n_bins=cfg.get("evaluation.n_severity_bins", 5),
        )
        all_severity_bins.append(sev_bins)

    # Aggregate
    metrics = aggregate_epoch_metrics(all_batch_metrics)

    # Average severity bins
    if all_severity_bins:
        n_bins = len(all_severity_bins[0]["bin_centroids"])
        avg_bin_scores = []
        for i in range(n_bins):
            vals = [s["bin_oic_scores"][i] for s in all_severity_bins
                    if not (s["bin_oic_scores"][i] != s["bin_oic_scores"][i])]  # NaN check
            avg_bin_scores.append(float(sum(vals) / len(vals)) if vals else float("nan"))
        metrics["severity_bin_centroids"] = all_severity_bins[0]["bin_centroids"]
        metrics["severity_bin_oic_scores"] = avg_bin_scores

    return metrics


def export_metrics_csv(
    metrics: dict[str, float],
    path: str | Path,
) -> None:
    """Export scalar metrics to CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for k, v in sorted(metrics.items()):
            if isinstance(v, (int, float)):
                writer.writerow([k, f"{v:.6f}"])


def export_metrics_json(
    metrics: dict,
    path: str | Path,
) -> None:
    """Export full metrics (including lists) to JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w") as f:
        json.dump(metrics, f, indent=2, default=str)


def run_evaluation_protocol(
    model,
    dataloader: DataLoader,
    intervention_gen,
    cfg: Config,
    output_dir: str | Path,
    tag: str = "eval",
) -> dict[str, float]:
    """Complete evaluation protocol with export.

    Args:
        model:             ICOWM model.
        dataloader:        Eval DataLoader.
        intervention_gen:  Intervention generator.
        cfg:               Config.
        output_dir:        Directory for result files.
        tag:               Prefix for output filenames.

    Returns:
        Metrics dictionary.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics = evaluate_model(model, dataloader, intervention_gen, cfg)

    # Export
    export_metrics_csv(metrics, output_dir / f"{tag}_metrics.csv")
    export_metrics_json(metrics, output_dir / f"{tag}_metrics.json")

    return metrics
