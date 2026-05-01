"""Latent dynamics model: predicts next-step latent transitions.

Supports GRU-based dynamics with optional action conditioning.
Predicts z_amodal_next and z_vis_next separately, reflecting the
principle that amodal dynamics should be stable while visible
dynamics can change with viewpoint/occlusion.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class DynamicsPrediction:
    """Container for dynamics model predictions.

    Attributes:
        z_vis_next:    Predicted visible latent ``[B, T-1, D]``.
        z_amodal_next: Predicted amodal latent ``[B, T-1, D]``.
        hidden_states: Final hidden states for recurrence.
    """
    z_vis_next: torch.Tensor
    z_amodal_next: torch.Tensor
    hidden_states: torch.Tensor | None = None


class GRUDynamics(nn.Module):
    """GRU-based latent dynamics model.

    Separate GRUs for visible and amodal channels, reflecting the
    assumption that their dynamics have different invariance properties.

    Args:
        latent_dim: Per-channel latent dimension.
        hidden_dim: GRU hidden state dimension.
        num_layers: Number of GRU layers.
        action_dim: Dimension of action input (0 = no actions).
        action_conditioned: Whether to condition on actions.
    """

    def __init__(
        self,
        latent_dim: int = 128,
        hidden_dim: int = 256,
        num_layers: int = 1,
        action_dim: int = 0,
        action_conditioned: bool = False,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.action_conditioned = action_conditioned and action_dim > 0

        input_dim = latent_dim + (action_dim if self.action_conditioned else 0)

        # Separate GRUs for each channel
        self.gru_vis = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.gru_amodal = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )

        # Projection back to latent dim
        self.proj_vis = nn.Linear(hidden_dim, latent_dim)
        self.proj_amodal = nn.Linear(hidden_dim, latent_dim)

    def forward(
        self,
        z_vis: torch.Tensor,
        z_amodal: torch.Tensor,
        actions: torch.Tensor | None = None,
    ) -> DynamicsPrediction:
        """Predict next-step latents from current latent sequence.

        Args:
            z_vis: Visible latent ``[B, T, D]``.
            z_amodal: Amodal latent ``[B, T, D]``.
            actions: Optional action tensor ``[B, T, A]``.

        Returns:
            ``DynamicsPrediction`` with ``[B, T-1, D]`` predictions.
            We predict t+1 from t, so output length is T-1.
        """
        B, T, D = z_vis.shape

        # Use frames 0..T-2 to predict 1..T-1
        vis_input = z_vis[:, :-1]      # [B, T-1, D]
        amodal_input = z_amodal[:, :-1]

        if self.action_conditioned and actions is not None:
            act = actions[:, :-1]  # [B, T-1, A]
            vis_input = torch.cat([vis_input, act], dim=-1)
            amodal_input = torch.cat([amodal_input, act], dim=-1)

        # GRU forward
        vis_out, _ = self.gru_vis(vis_input)      # [B, T-1, hidden_dim]
        amodal_out, _ = self.gru_amodal(amodal_input)

        # Project to latent dim
        z_vis_next = self.proj_vis(vis_out)         # [B, T-1, D]
        z_amodal_next = self.proj_amodal(amodal_out)

        return DynamicsPrediction(
            z_vis_next=z_vis_next,
            z_amodal_next=z_amodal_next,
        )


def build_dynamics(
    dynamics_type: str = "gru",
    latent_dim: int = 128,
    hidden_dim: int = 256,
    num_layers: int = 1,
    action_dim: int = 0,
    action_conditioned: bool = False,
) -> nn.Module:
    """Factory function to build a dynamics model.

    Args:
        dynamics_type: Currently only ``"gru"`` supported.
        latent_dim: Per-channel latent dimension.
        hidden_dim: Hidden state dimension.
        num_layers: Number of recurrent layers.
        action_dim: Action space dimension.
        action_conditioned: Whether to condition on actions.

    Returns:
        Dynamics module.
    """
    if dynamics_type == "gru":
        return GRUDynamics(
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            action_dim=action_dim,
            action_conditioned=action_conditioned,
        )
    else:
        raise ValueError(f"Unknown dynamics type: {dynamics_type}")
