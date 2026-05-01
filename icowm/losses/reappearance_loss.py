"""Reappearance recovery loss: align pre-reveal persistent latent
with post-reveal encoded latent.

When an object is occluded and then reappears, a good world model
should have maintained an accurate amodal representation throughout
the occlusion.  This loss verifies that by comparing z_amodal at the
last occluded frame with the encoded z_amodal at the first visible
frame after reappearance.

Handles edge cases:
- Batches with zero reappearance events
- Events at batch boundaries
- Numerical stability for empty tensors
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..utils.masks import detect_reappearance_events


def reappearance_loss(
    z_amodal_clean: torch.Tensor,
    z_amodal_intervened: torch.Tensor,
    visibility: torch.Tensor,
    threshold: float = 0.5,
    min_occluded_frames: int = 2,
    mode: str = "cosine",
) -> dict[str, torch.Tensor]:
    """Compute reappearance recovery loss.

    Compares z_amodal at the last occluded frame (from intervened input)
    with z_amodal at the first reappearance frame (from clean input,
    serving as ground truth).

    Args:
        z_amodal_clean:      ``[B, T, D]`` amodal latent from clean input.
        z_amodal_intervened: ``[B, T, D]`` amodal latent from occluded input.
        visibility:          ``[B, T]`` per-frame visibility ratios.
        threshold:           Visibility threshold for occlusion detection.
        min_occluded_frames: Minimum consecutive occluded frames for events.
        mode:                ``"cosine"`` or ``"mse"``.

    Returns:
        Dictionary with:
        - ``"loss_reapp"``: Reappearance loss.
        - ``"num_events"``: Number of reappearance events found.
        - ``"reapp_cos_sim"``: Mean cosine similarity at events.
        - ``"reapp_mse"``: Mean MSE at events.
    """
    device = z_amodal_clean.device

    # Detect reappearance events
    pre_idx, post_idx, event_mask = detect_reappearance_events(
        visibility, threshold, min_occluded_frames
    )

    num_events = pre_idx.shape[0]

    # Handle zero events gracefully
    if num_events == 0:
        zero = torch.tensor(0.0, device=device, requires_grad=True)
        return {
            "loss_reapp": zero,
            "num_events": 0,
            "reapp_cos_sim": 0.0,
            "reapp_mse": 0.0,
        }

    # Extract latent pairs at reappearance events
    # Pre: z_amodal from INTERVENED input at last occluded frame
    # Post: z_amodal from CLEAN input at first visible frame (ground truth)
    z_pre = z_amodal_intervened[pre_idx[:, 0], pre_idx[:, 1]]   # [N, D]
    z_post = z_amodal_clean[post_idx[:, 0], post_idx[:, 1]]     # [N, D]

    # Compute loss
    if mode == "cosine":
        cos_sim = F.cosine_similarity(z_pre, z_post, dim=-1)    # [N]
        loss = (1.0 - cos_sim).mean()
    elif mode == "mse":
        loss = F.mse_loss(z_pre, z_post)
        cos_sim = F.cosine_similarity(z_pre, z_post, dim=-1)
    else:
        raise ValueError(f"Unknown reapp mode: {mode}")

    with torch.no_grad():
        avg_cos = cos_sim.mean().item()
        avg_mse = F.mse_loss(z_pre, z_post).item()

    return {
        "loss_reapp": loss,
        "num_events": num_events,
        "reapp_cos_sim": avg_cos,
        "reapp_mse": avg_mse,
    }
