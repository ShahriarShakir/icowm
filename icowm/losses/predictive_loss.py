"""Predictive latent loss: next-step prediction accuracy.

Trains the dynamics model to accurately predict latent transitions.
Supports MSE and cosine similarity modes.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def predictive_loss(
    z_pred: torch.Tensor,
    z_target: torch.Tensor,
    mode: str = "mse",
) -> dict[str, torch.Tensor]:
    """Compute next-step predictive latent loss.

    Args:
        z_pred:   Predicted latent ``[B, T-1, D]`` from dynamics model.
        z_target: Target latent ``[B, T-1, D]`` from encoder at t+1.
        mode:     ``"mse"`` or ``"cosine"``.

    Returns:
        Dictionary with ``"loss_pred"`` and ``"pred_mse"`` stats.
    """
    if mode == "mse":
        loss = F.mse_loss(z_pred, z_target)
    elif mode == "cosine":
        # 1 - cosine_similarity, averaged
        cos_sim = F.cosine_similarity(z_pred, z_target, dim=-1)
        loss = (1.0 - cos_sim).mean()
    else:
        raise ValueError(f"Unknown pred mode: {mode}")

    with torch.no_grad():
        mse = F.mse_loss(z_pred, z_target).item()

    return {"loss_pred": loss, "pred_mse": mse}
