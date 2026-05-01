"""Planning consistency loss: downstream predictions should be stable
under visibility-only interventions.

If the world model maintains a truly consistent amodal state, then
its downstream planning outputs (value estimates or action rankings)
should NOT change when only the visible observation changes due to
occlusion.

Supports:
- Value mode: MSE between value predictions from clean vs intervened
- Action logits mode: KL divergence between action distributions
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def planning_consistency_loss(
    policy_out_clean: torch.Tensor,
    policy_out_intervened: torch.Tensor,
    mode: str = "value",
    temperature: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Compute planning consistency loss.

    Args:
        policy_out_clean:     Output from policy head on clean input.
        policy_out_intervened: Output from policy head on intervened input.
        mode:     ``"value"`` (scalar) or ``"action_logits"`` (classification).
        temperature: Temperature for softmax in action_logits mode.

    Returns:
        Dictionary with ``"loss_plan"`` and diagnostic stats.
    """
    if policy_out_clean is None or policy_out_intervened is None:
        device = policy_out_clean.device if policy_out_clean is not None else torch.device("cpu")
        zero = torch.tensor(0.0, device=device, requires_grad=True)
        return {"loss_plan": zero, "plan_diff": 0.0}

    if mode == "value":
        # MSE between scalar value predictions
        loss = F.mse_loss(policy_out_clean, policy_out_intervened)
        with torch.no_grad():
            diff = (policy_out_clean - policy_out_intervened).abs().mean().item()

    elif mode == "action_logits":
        # KL divergence between action distributions
        log_p = F.log_softmax(policy_out_clean / temperature, dim=-1)
        q = F.softmax(policy_out_intervened / temperature, dim=-1)
        # KL(q || p) = sum q * (log q - log p)
        loss = F.kl_div(log_p, q, reduction="batchmean", log_target=False)
        with torch.no_grad():
            diff = loss.item()

    else:
        raise ValueError(f"Unknown planning mode: {mode}")

    return {
        "loss_plan": loss,
        "plan_diff": diff,
    }
