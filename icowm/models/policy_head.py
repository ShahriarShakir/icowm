"""Policy/value head for planning proxy.

A small MLP that takes the fused latent and outputs either:
- (a) a scalar value estimate, or
- (b) action logits for ranking/classification.

Used for the **planning consistency loss**: the downstream action
or value prediction should be stable under visibility-only
interventions.  If the world model truly maintains a consistent
amodal state, then its planning outputs should not change when
only the visible observation is occluded.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class PolicyHead(nn.Module):
    """MLP head on fused latent for planning consistency evaluation.

    Args:
        input_dim: Fused latent dimension.
        hidden_dim: Hidden layer dimension.
        action_dim: Number of action classes (for logits mode).
        mode: ``"value"`` for scalar output, ``"action_logits"`` for classification.
    """

    def __init__(
        self,
        input_dim: int = 256,
        hidden_dim: int = 128,
        action_dim: int = 4,
        mode: str = "value",
    ) -> None:
        super().__init__()
        self.mode = mode

        output_dim = 1 if mode == "value" else action_dim
        self.mlp = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, z_fused: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            z_fused: ``[B, T, D_fused]`` or ``[B, D_fused]``.

        Returns:
            ``[B, T, 1]`` or ``[B, T, action_dim]`` depending on mode.
        """
        return self.mlp(z_fused)
