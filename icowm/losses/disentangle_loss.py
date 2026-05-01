"""Visible-channel sensitivity loss: prevents z_vis from collapsing.

The visible latent z_vis SHOULD change when occlusion is applied.
Without this loss, the model might make z_vis identical to z_amodal
(invariant to occlusion), defeating the purpose of factorization.

Implementation: a simple margin-based loss that encourages z_vis(clean)
and z_vis(intervened) to be different when severity > 0.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def disentangle_loss(
    z_vis_clean: torch.Tensor,
    z_vis_intervened: torch.Tensor,
    severity: torch.Tensor,
    margin: float = 0.3,
    severity_eps: float = 1e-6,
) -> dict[str, torch.Tensor]:
    """Visible-channel sensitivity / disentanglement loss.

    Encourages z_vis to change under occlusion, preventing collapse
    of the factorization.

    Args:
        z_vis_clean:      ``[B, T, D]`` visible latent from clean.
        z_vis_intervened: ``[B, T, D]`` visible latent from occluded.
        severity:         ``[B, T]`` occlusion severity.
        margin:           Minimum distance to encourage.
        severity_eps:     Epsilon for normalization.

    Returns:
        Dictionary with ``"loss_vis"`` and diagnostic stats.
    """
    # Cosine similarity between clean and intervened visible latents
    cos_sim = F.cosine_similarity(z_vis_clean, z_vis_intervened, dim=-1)  # [B, T]

    # We want z_vis to be DIFFERENT under occlusion
    # Loss = max(0, cos_sim - (1 - margin)) weighted by severity
    # High cos_sim = too similar = bad
    target_sim = 1.0 - margin
    per_frame_loss = F.relu(cos_sim - target_sim)  # [B, T]

    # Weight by severity: more occlusion → stronger push for difference
    weights = severity
    weight_sum = weights.sum() + severity_eps
    loss = (per_frame_loss * weights).sum() / weight_sum

    with torch.no_grad():
        avg_cos = cos_sim.mean().item()
        avg_diff = (1.0 - cos_sim).mean().item()

    return {
        "loss_vis": loss,
        "vis_cos_sim": avg_cos,
        "vis_mean_diff": avg_diff,
    }


def nuisance_decorrelation_loss(
    z_amodal: torch.Tensor,
    z_nuis: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Penalize correlation between amodal and nuisance channels.

    Encourages orthogonality to ensure clean factorization.

    Args:
        z_amodal: ``[B, T, D]`` amodal latent.
        z_nuis:   ``[B, T, D]`` nuisance latent.

    Returns:
        Dictionary with ``"loss_nuis"`` and correlation stat.
    """
    # Flatten to [B*T, D]
    B, T, D = z_amodal.shape
    a = z_amodal.reshape(-1, D)
    n = z_nuis.reshape(-1, D)

    # Center
    a = a - a.mean(dim=0, keepdim=True)
    n = n - n.mean(dim=0, keepdim=True)

    # Cross-correlation matrix [D, D]
    # Normalize by std for numerical stability
    a_std = a.std(dim=0, keepdim=True).clamp(min=1e-6)
    n_std = n.std(dim=0, keepdim=True).clamp(min=1e-6)
    a_norm = a / a_std
    n_norm = n / n_std

    cross_corr = (a_norm.T @ n_norm) / max(a_norm.shape[0], 1)  # [D, D]

    # Penalize off-diagonal correlations (Frobenius norm)
    loss = (cross_corr ** 2).mean()

    with torch.no_grad():
        max_corr = cross_corr.abs().max().item()

    return {
        "loss_nuis": loss,
        "nuis_max_corr": max_corr,
    }
