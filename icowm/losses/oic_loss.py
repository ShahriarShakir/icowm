"""OIC Loss: Occlusion Intervention Consistency — the main novelty.

Enforces that z_amodal(clean) ≈ z_amodal(intervened) under occlusion,
weighted by per-frame occlusion severity.

Key design decisions:
- Severity weighting: frames with heavier occlusion contribute more to
  the loss, since consistency under heavy occlusion is harder and more
  informative.
- Safe normalization: handles batches with zero total severity gracefully.
- Supports both cosine similarity and MSE modes.
- Masked computation: optionally ignores frames with near-zero severity.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def oic_loss(
    z_amodal_clean: torch.Tensor,
    z_amodal_intervened: torch.Tensor,
    severity: torch.Tensor,
    mode: str = "cosine",
    severity_eps: float = 1e-6,
    min_severity: float = 0.01,
) -> dict[str, torch.Tensor]:
    """Compute the Occlusion Intervention Consistency loss.

    This is the core loss of ICOWM.  The amodal latent should be
    invariant to visibility-only interventions.  We weight the
    consistency objective by occlusion severity so that harder
    occlusions contribute more.

    Args:
        z_amodal_clean:      ``[B, T, D]`` amodal latent from clean input.
        z_amodal_intervened: ``[B, T, D]`` amodal latent from occluded input.
        severity:            ``[B, T]`` per-frame occlusion severity in [0, 1].
        mode:                ``"cosine"`` or ``"mse"``.
        severity_eps:        Epsilon for safe normalization.
        min_severity:        Minimum severity threshold; frames below this
                             are excluded from the loss.

    Returns:
        Dictionary with:
        - ``"loss_oic"``: The OIC loss value.
        - ``"oic_cos_sim"``: Mean cosine similarity (for logging).
        - ``"oic_mse"``: Mean MSE (for logging).
        - ``"avg_severity"``: Mean severity of contributing frames.
        - ``"valid_frames"``: Number of frames above min_severity.
    """
    B, T, D = z_amodal_clean.shape
    device = z_amodal_clean.device

    # Mask: only include frames with meaningful occlusion
    valid_mask = severity > min_severity  # [B, T]
    num_valid = valid_mask.sum().float()

    # Handle edge case: no valid frames
    if num_valid < 1.0:
        zero = torch.tensor(0.0, device=device, requires_grad=True)
        return {
            "loss_oic": zero,
            "oic_cos_sim": 0.0,
            "oic_mse": 0.0,
            "avg_severity": 0.0,
            "valid_frames": 0,
        }

    # Compute per-frame consistency (float32 + clamp to eliminate FP16 overshoot).
    z_a = z_amodal_clean.float()
    z_b = z_amodal_intervened.float()
    if mode == "cosine":
        # Cosine similarity: 1 = identical, 0 = orthogonal
        cos_sim = F.cosine_similarity(z_a, z_b, dim=-1).clamp(-1.0, 1.0)  # [B, T]
        per_frame_loss = 1.0 - cos_sim  # [B, T], higher = worse consistency
    elif mode == "mse":
        per_frame_loss = ((z_a - z_b) ** 2).mean(dim=-1)  # [B, T]
        cos_sim = F.cosine_similarity(z_a, z_b, dim=-1).clamp(-1.0, 1.0)
    else:
        raise ValueError(f"Unknown OIC mode: {mode}")

    # Severity weighting: harder occlusions matter more
    weights = severity * valid_mask.float()  # [B, T]
    weight_sum = weights.sum() + severity_eps

    # Weighted mean loss
    loss = (per_frame_loss * weights).sum() / weight_sum

    # Logging statistics
    with torch.no_grad():
        avg_cos = ((cos_sim.clamp(-1.0, 1.0)) * valid_mask.float()).sum() / (num_valid + severity_eps)
        avg_cos = avg_cos.clamp(-1.0, 1.0)
        avg_mse = (((z_a - z_b) ** 2).mean(dim=-1) * valid_mask.float()).sum() / (num_valid + severity_eps)
        avg_sev = severity[valid_mask].mean() if num_valid > 0 else torch.tensor(0.0)

    return {
        "loss_oic": loss,
        "oic_cos_sim": avg_cos.item(),
        "oic_mse": avg_mse.item(),
        "avg_severity": avg_sev.item(),
        "valid_frames": int(num_valid.item()),
    }
