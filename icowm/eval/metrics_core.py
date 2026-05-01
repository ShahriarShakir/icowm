"""Core evaluation metrics for ICOWM.

Implements the novel metric suite proposed in the paper:
1. OIC Score: amodal consistency under occlusion
2. Hidden-State Drift: stability of z_amodal during contiguous occlusion
3. Reappearance Consistency: pre-reveal vs post-reveal alignment
4. Counterfactual Planning Consistency: stability of downstream predictions

These metrics are the primary evaluation tools and key contributions.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import numpy as np

from ..utils.masks import detect_reappearance_events


def oic_score(
    z_amodal_clean: torch.Tensor,
    z_amodal_intervened: torch.Tensor,
    severity: torch.Tensor,
    eps: float = 1e-6,
) -> dict[str, float]:
    """Compute OIC Score: severity-weighted amodal consistency.

    Higher = better consistency. Perfect model gets 1.0.

    Args:
        z_amodal_clean:      ``[B, T, D]``.
        z_amodal_intervened: ``[B, T, D]``.
        severity:            ``[B, T]`` in [0, 1].

    Returns:
        Dictionary with ``"oic_score"`` and per-severity-bin scores.
    """
    # Cast to float32 to eliminate FP16 overshoot of cosine similarity above 1.0,
    # then clamp to the mathematically valid range [-1, 1].
    z_a = z_amodal_clean.float()
    z_b = z_amodal_intervened.float()
    cos_sim = F.cosine_similarity(z_a, z_b, dim=-1).clamp(-1.0, 1.0)  # [B, T]

    # Severity-weighted average (weights > 0 always hold because of clamp below)
    weights = severity.float().clamp(min=0.01)
    weighted_sim = (cos_sim * weights).sum() / weights.sum().clamp(min=eps)
    weighted_sim = weighted_sim.clamp(-1.0, 1.0)

    # Unweighted average
    mean_sim = cos_sim.mean().clamp(-1.0, 1.0)

    return {
        "oic_score": weighted_sim.item(),
        "oic_score_unweighted": mean_sim.item(),
    }


def hidden_state_drift(
    z_amodal: torch.Tensor,
    visibility: torch.Tensor,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Measure drift of z_amodal during contiguous occlusion windows.

    Lower drift = better persistent representation.

    We identify contiguous occlusion segments and measure how much
    z_amodal changes from the start to end of each segment.

    Args:
        z_amodal:   ``[B, T, D]``.
        visibility: ``[B, T]`` visibility ratios.
        threshold:  Below this = occluded.

    Returns:
        Dictionary with drift statistics.
    """
    B, T, D = z_amodal.shape
    occluded = visibility < threshold  # [B, T]

    drifts = []
    segment_lengths = []

    for b in range(B):
        seg_start = None
        for t in range(T):
            if occluded[b, t]:
                if seg_start is None:
                    seg_start = t
            else:
                if seg_start is not None and t - seg_start >= 2:
                    z_start = z_amodal[b, seg_start].float()
                    z_end = z_amodal[b, t - 1].float()
                    drift = 1.0 - F.cosine_similarity(
                        z_start.unsqueeze(0), z_end.unsqueeze(0), dim=-1
                    ).clamp(-1.0, 1.0).item()
                    drifts.append(max(0.0, drift))
                    segment_lengths.append(t - seg_start)
                seg_start = None

        # Handle segment ending at T
        if seg_start is not None and T - seg_start >= 2:
            z_start = z_amodal[b, seg_start].float()
            z_end = z_amodal[b, T - 1].float()
            drift = 1.0 - F.cosine_similarity(
                z_start.unsqueeze(0), z_end.unsqueeze(0), dim=-1
            ).clamp(-1.0, 1.0).item()
            drifts.append(max(0.0, drift))
            segment_lengths.append(T - seg_start)

    if not drifts:
        return {
            "drift_mean": 0.0,
            "drift_max": 0.0,
            "drift_std": 0.0,
            "num_segments": 0,
            "avg_segment_length": 0.0,
        }

    return {
        "drift_mean": float(np.mean(drifts)),
        "drift_max": float(np.max(drifts)),
        "drift_std": float(np.std(drifts)),
        "num_segments": len(drifts),
        "avg_segment_length": float(np.mean(segment_lengths)),
    }


def reappearance_consistency(
    z_amodal_clean: torch.Tensor,
    z_amodal_intervened: torch.Tensor,
    visibility: torch.Tensor,
    threshold: float = 0.5,
    min_occluded: int = 2,
) -> dict[str, float]:
    """Measure reappearance consistency at transition events.

    When an object reappears after occlusion, how well does the
    persistent representation (maintained during occlusion) match
    the freshly encoded representation?

    Args:
        z_amodal_clean:      ``[B, T, D]`` from clean input.
        z_amodal_intervened: ``[B, T, D]`` from occluded input.
        visibility:          ``[B, T]`` visibility ratios.

    Returns:
        Dictionary with reappearance consistency scores.
    """
    pre_idx, post_idx, _ = detect_reappearance_events(
        visibility, threshold, min_occluded
    )

    num_events = pre_idx.shape[0]
    if num_events == 0:
        return {
            "reapp_consistency": 0.0,
            "reapp_num_events": 0,
        }

    # Pre-occlusion z_amodal (from intervened — maintained during occlusion)
    z_pre = z_amodal_intervened[pre_idx[:, 0], pre_idx[:, 1]].float()
    # Post-reveal z_amodal (from clean — ground truth of reappeared state)
    z_post = z_amodal_clean[post_idx[:, 0], post_idx[:, 1]].float()

    cos_sim = F.cosine_similarity(z_pre, z_post, dim=-1).clamp(-1.0, 1.0)

    return {
        "reapp_consistency": cos_sim.mean().item(),
        "reapp_num_events": num_events,
    }


def counterfactual_planning_consistency(
    policy_clean: torch.Tensor | None,
    policy_intervened: torch.Tensor | None,
    mode: str = "value",
) -> dict[str, float]:
    """Stability of planning outputs under visibility-only interventions.

    Args:
        policy_clean:     Policy head output from clean input.
        policy_intervened: Policy head output from intervened input.
        mode:     ``"value"`` or ``"action_logits"``.

    Returns:
        Dictionary with planning consistency scores.
    """
    if policy_clean is None or policy_intervened is None:
        return {"plan_consistency": 0.0}

    if mode == "value":
        # Correlation between value predictions
        clean_flat = policy_clean.detach().flatten()
        intv_flat = policy_intervened.detach().flatten()

        if clean_flat.std() < 1e-8 or intv_flat.std() < 1e-8:
            corr = 0.0
        else:
            corr = float(torch.corrcoef(torch.stack([clean_flat, intv_flat]))[0, 1].item())

        mse = F.mse_loss(policy_clean, policy_intervened).item()
        return {
            "plan_consistency": corr,
            "plan_mse": mse,
        }

    elif mode == "action_logits":
        # Agreement rate of top-1 predictions
        top_clean = policy_clean.detach().argmax(dim=-1)
        top_intv = policy_intervened.detach().argmax(dim=-1)
        agreement = (top_clean == top_intv).float().mean().item()

        return {
            "plan_consistency": agreement,
            "plan_agreement_rate": agreement,
        }

    return {"plan_consistency": 0.0}


def compute_all_metrics(
    z_amodal_clean: torch.Tensor,
    z_amodal_intervened: torch.Tensor,
    z_vis_clean: torch.Tensor,
    z_vis_intervened: torch.Tensor,
    severity: torch.Tensor,
    visibility: torch.Tensor,
    policy_clean: torch.Tensor | None = None,
    policy_intervened: torch.Tensor | None = None,
    policy_mode: str = "value",
) -> dict[str, float]:
    """Compute all ICOWM metrics in one call.

    Returns:
        Flat dictionary with all metric values.
    """
    metrics = {}

    # OIC Score (aggregate + per-severity-bin)
    metrics.update(oic_score(z_amodal_clean, z_amodal_intervened, severity))
    metrics.update(oic_score_by_severity_bin(
        z_amodal_clean, z_amodal_intervened, severity,
        bins=(0.1, 0.3, 0.5, 0.7, 0.9),
    ))

    # Hidden-State Drift
    metrics.update(hidden_state_drift(z_amodal_intervened, visibility))

    # Reappearance Consistency
    metrics.update(reappearance_consistency(
        z_amodal_clean, z_amodal_intervened, visibility
    ))

    # Planning Consistency
    metrics.update(counterfactual_planning_consistency(
        policy_clean, policy_intervened, policy_mode
    ))

    # Latent channel statistics
    with torch.no_grad():
        metrics["z_amodal_var"] = z_amodal_clean.var().item()
        metrics["z_vis_var"] = z_vis_clean.var().item()
        metrics["z_amodal_norm"] = z_amodal_clean.norm(dim=-1).mean().item()
        metrics["z_vis_norm"] = z_vis_clean.norm(dim=-1).mean().item()

        # Cross-channel correlation (amodal vs visible): |corr|_max across dims.
        a = z_amodal_clean.reshape(-1, z_amodal_clean.shape[-1])
        v = z_vis_clean.reshape(-1, z_vis_clean.shape[-1])
        a = (a - a.mean(0, keepdim=True)) / (a.std(0, keepdim=True) + 1e-6)
        v = (v - v.mean(0, keepdim=True)) / (v.std(0, keepdim=True) + 1e-6)
        cross = (a.unsqueeze(-1) * v.unsqueeze(-2)).mean(0).abs()  # [D_a, D_v]
        metrics["amodal_visible_max_corr"] = float(cross.max().item())
        metrics["amodal_visible_mean_corr"] = float(cross.mean().item())

        # Collapse check: if all latents are near-identical
        z_a_flat = z_amodal_clean.reshape(-1, z_amodal_clean.shape[-1])
        z_v_flat = z_vis_clean.reshape(-1, z_vis_clean.shape[-1])
        metrics["z_amodal_collapse"] = float(z_a_flat.std(dim=0).mean().item())
        metrics["z_vis_collapse"] = float(z_v_flat.std(dim=0).mean().item())

    return metrics


def oic_score_by_severity_bin(
    z_amodal_clean: torch.Tensor,
    z_amodal_intervened: torch.Tensor,
    severity: torch.Tensor,
    bins: tuple[float, ...] = (0.1, 0.3, 0.5, 0.7, 0.9),
) -> dict[str, float]:
    """Bucketed per-severity-bin OIC score.

    Reports mean cosine similarity inside each severity bucket
    ``[b_i, b_{i+1})``.  Provides a monotonicity check for the severity
    curriculum claim: under a well-trained model the score should stay
    close to 1.0 across all bins, while an un-curriculum-trained model
    degrades as severity grows.
    """
    z_a = z_amodal_clean.float()
    z_b = z_amodal_intervened.float()
    cos_sim = F.cosine_similarity(z_a, z_b, dim=-1).clamp(-1.0, 1.0)  # [B, T]
    sev = severity.float().reshape(-1)
    flat = cos_sim.reshape(-1)

    edges = list(bins) + [1.0 + 1e-6]
    out: dict[str, float] = {}
    prev = 0.0
    for e in edges:
        mask = (sev >= prev) & (sev < e)
        if mask.sum() > 0:
            out[f"oic_bin_{prev:.1f}_{e:.1f}"] = float(flat[mask].mean().item())
            out[f"oic_bin_{prev:.1f}_{e:.1f}_count"] = int(mask.sum().item())
        else:
            out[f"oic_bin_{prev:.1f}_{e:.1f}"] = float("nan")
            out[f"oic_bin_{prev:.1f}_{e:.1f}_count"] = 0
        prev = e
    return out
