"""Multi-step rollout evaluation.

Evaluates the world model's ability to predict multiple steps ahead
under various occlusion conditions, with severity-binned analysis
for generating the paper's core figures.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import numpy as np
from collections import defaultdict

from .metrics_core import oic_score, hidden_state_drift


def severity_binned_evaluation(
    z_amodal_clean: torch.Tensor,
    z_amodal_intervened: torch.Tensor,
    severity: torch.Tensor,
    n_bins: int = 5,
) -> dict[str, list[float]]:
    """Evaluate OIC score across severity bins.

    This produces the key figure: OIC vs severity curve.
    ICOWM should show flat/gentle slope; baselines should degrade steeply.

    Args:
        z_amodal_clean:      ``[B, T, D]``.
        z_amodal_intervened: ``[B, T, D]``.
        severity:            ``[B, T]``.
        n_bins:              Number of severity bins.

    Returns:
        Dictionary with bin edges, centroids, and per-bin OIC scores.
    """
    sev_flat = severity.detach().cpu().numpy().ravel()
    cos_sim = F.cosine_similarity(
        z_amodal_clean, z_amodal_intervened, dim=-1
    ).detach().cpu().numpy().ravel()

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    centroids = []
    scores = []
    counts = []

    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (sev_flat >= lo) & (sev_flat <= hi)
        else:
            mask = (sev_flat >= lo) & (sev_flat < hi)
        centroids.append(float((lo + hi) / 2))
        if mask.sum() > 0:
            scores.append(float(cos_sim[mask].mean()))
            counts.append(int(mask.sum()))
        else:
            scores.append(float("nan"))
            counts.append(0)

    return {
        "bin_edges": bin_edges.tolist(),
        "bin_centroids": centroids,
        "bin_oic_scores": scores,
        "bin_counts": counts,
    }


def rollout_accuracy(
    z_pred: torch.Tensor,
    z_gt: torch.Tensor,
    horizons: list[int] | None = None,
) -> dict[str, float]:
    """Measure prediction accuracy at multiple horizons.

    Args:
        z_pred: ``[B, T, D]`` predicted latents from rollout.
        z_gt:   ``[B, T, D]`` ground-truth latents.
        horizons: Time steps to evaluate at (default: 1, 3, 5, 10).

    Returns:
        Per-horizon cosine similarity and MSE.
    """
    if horizons is None:
        horizons = [1, 3, 5, 10]

    B, T, D = z_pred.shape
    results = {}

    for h in horizons:
        if h >= T:
            continue
        cs = F.cosine_similarity(z_pred[:, h], z_gt[:, h], dim=-1).mean().item()
        mse = F.mse_loss(z_pred[:, h], z_gt[:, h]).item()
        results[f"rollout_cos@{h}"] = cs
        results[f"rollout_mse@{h}"] = mse

    return results


@torch.no_grad()
def multi_step_rollout(
    model,
    z_init: torch.Tensor,
    n_steps: int,
    channel: str = "amodal",
    actions: torch.Tensor | None = None,
) -> torch.Tensor:
    """Unroll the dynamics model for N steps from initial latent.

    Args:
        model:    ICOWM model (must have ``dynamics`` attribute).
        z_init:   ``[B, D]`` initial latent state.
        n_steps:  Number of steps to predict.
        channel:  ``"amodal"`` or ``"vis"`` — which GRU channel to roll.
        actions:  ``[B, n_steps, action_dim]`` optional actions.

    Returns:
        ``[B, n_steps, D]`` predicted latent trajectory.
    """
    B, D = z_init.shape
    device = z_init.device

    predictions = []
    z_t = z_init

    for t in range(n_steps):
        action_t = actions[:, t] if actions is not None else None

        # Build single-step input: [B, 1, D]
        z_in = z_t.unsqueeze(1)

        if channel == "amodal":
            out = model.dynamics(z_vis=z_in, z_amodal=z_in, actions=action_t)
            z_t = out.z_amodal_next[:, 0]  # [B, D]
        elif channel == "vis":
            out = model.dynamics(z_vis=z_in, z_amodal=z_in, actions=action_t)
            z_t = out.z_vis_next[:, 0]
        else:
            raise ValueError(f"Unknown channel: {channel}")

        predictions.append(z_t)

    return torch.stack(predictions, dim=1)  # [B, n_steps, D]


def intervention_type_breakdown(
    z_amodal_clean: torch.Tensor,
    z_amodal_intervened: torch.Tensor,
    severity: torch.Tensor,
    intervention_names: list[str],
) -> dict[str, dict[str, float]]:
    """Per-intervention-type OIC breakdown.

    Useful for table: which occlusion types are hardest.

    Args:
        z_amodal_clean:      ``[B, T, D]``.
        z_amodal_intervened: ``[B, T, D]``.
        severity:            ``[B, T]``.
        intervention_names:  ``[B]`` names of intervention type per sample.

    Returns:
        Per-type OIC scores.
    """
    results = {}
    types = sorted(set(intervention_names))

    for itype in types:
        mask = [n == itype for n in intervention_names]
        idx = [i for i, m in enumerate(mask) if m]
        if not idx:
            continue
        idx_t = torch.tensor(idx, device=z_amodal_clean.device)
        z_c = z_amodal_clean[idx_t]
        z_i = z_amodal_intervened[idx_t]
        sev = severity[idx_t]
        results[itype] = oic_score(z_c, z_i, sev)

    return results


def aggregate_epoch_metrics(
    batch_metrics_list: list[dict[str, float]],
) -> dict[str, float]:
    """Average metrics across batches in an epoch.

    Args:
        batch_metrics_list: List of per-batch metric dictionaries.

    Returns:
        Averaged metrics.
    """
    if not batch_metrics_list:
        return {}

    aggregated = defaultdict(list)
    for batch_m in batch_metrics_list:
        for k, v in batch_m.items():
            if isinstance(v, (int, float)) and not np.isnan(v):
                aggregated[k].append(v)

    return {k: float(np.mean(v)) for k, v in aggregated.items()}
