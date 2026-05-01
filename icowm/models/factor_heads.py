"""Factorization head: maps encoder features into disentangled latent channels.

This is the core architectural novelty of ICOWM. The factorization head
produces 2 (or 3) latent channels with distinct semantic roles:

- **z_vis** (visible latent): Responds to visibility changes.  Should change
  when occlusion is applied — this channel captures what is currently seen.
- **z_amodal** (amodal/persistent latent): Invariant to occlusion-only
  interventions.  This channel captures the underlying scene state that
  persists even when objects are occluded.
- **z_nuis** (nuisance latent, optional): Captures irrelevant variation
  (lighting flicker, compression artefacts, etc.)

The OIC (Occlusion Intervention Consistency) loss enforces consistency on
``z_amodal`` between clean and occluded inputs while the visible-channel
sensitivity loss ensures ``z_vis`` does NOT collapse to the same representation.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class FactorizedLatent:
    """Container for factorized latent representations.

    Attributes:
        z_vis:    Visible latent ``[B, T, D]``.
        z_amodal: Amodal/persistent latent ``[B, T, D]``.
        z_nuis:   Nuisance latent ``[B, T, D]`` or ``None``.
        z_fused:  Concatenation of active channels ``[B, T, D_total]``.
    """
    z_vis: torch.Tensor
    z_amodal: torch.Tensor
    z_nuis: torch.Tensor | None
    z_fused: torch.Tensor


class FactorizationHead(nn.Module):
    """Maps encoder features into factorized latent channels.

    Architecture per channel:
        encoder_features → LayerNorm → Linear → GELU → Linear → latent

    Args:
        encoder_dim: Input feature dimension from encoder.
        latent_dim: Per-channel latent dimension.
        use_nuisance: Whether to produce a 3rd nuisance channel.
    """

    def __init__(
        self,
        encoder_dim: int = 256,
        latent_dim: int = 128,
        use_nuisance: bool = False,
        l2_normalize: bool = False,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.use_nuisance = use_nuisance
        self.l2_normalize = l2_normalize

        def _make_head() -> nn.Module:
            return nn.Sequential(
                nn.LayerNorm(encoder_dim),
                nn.Linear(encoder_dim, latent_dim * 2),
                nn.GELU(),
                nn.Linear(latent_dim * 2, latent_dim),
            )

        self.head_vis = _make_head()
        self.head_amodal = _make_head()
        self.head_nuis = _make_head() if use_nuisance else None

    def _maybe_norm(self, z: torch.Tensor) -> torch.Tensor:
        # Unit-normalize so ||a-b||^2 = 2(1 - cos-sim(a,b)) holds exactly.
        if self.l2_normalize:
            return torch.nn.functional.normalize(z, p=2, dim=-1, eps=1e-8)
        return z

    def forward(self, features: torch.Tensor, B: int, T: int) -> FactorizedLatent:
        """Factorize encoder features into latent channels.

        Args:
            features: ``[B*T, encoder_dim]`` from encoder.
            B: Batch size.
            T: Sequence length.

        Returns:
            ``FactorizedLatent`` with shapes ``[B, T, latent_dim]``.
        """
        z_vis = self._maybe_norm(self.head_vis(features)).reshape(B, T, self.latent_dim)
        z_amodal = self._maybe_norm(self.head_amodal(features)).reshape(B, T, self.latent_dim)

        z_nuis = None
        if self.head_nuis is not None:
            z_nuis = self._maybe_norm(self.head_nuis(features)).reshape(B, T, self.latent_dim)

        # Fused representation: concatenate active channels
        parts = [z_vis, z_amodal]
        if z_nuis is not None:
            parts.append(z_nuis)
        z_fused = torch.cat(parts, dim=-1)  # [B, T, D_total]

        return FactorizedLatent(
            z_vis=z_vis,
            z_amodal=z_amodal,
            z_nuis=z_nuis,
            z_fused=z_fused,
        )


class SingleLatentHead(nn.Module):
    """Non-factorized baseline: single latent channel (ablation control).

    When ``use_factorization=False`` in config, this replaces the
    FactorizationHead to serve as a baseline that doesn't disentangle
    visible/amodal channels.
    """

    def __init__(self, encoder_dim: int = 256, latent_dim: int = 128) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.head = nn.Sequential(
            nn.LayerNorm(encoder_dim),
            nn.Linear(encoder_dim, latent_dim * 2),
            nn.GELU(),
            nn.Linear(latent_dim * 2, latent_dim),
        )

    def forward(self, features: torch.Tensor, B: int, T: int) -> FactorizedLatent:
        """Map features to a single latent (used as both z_vis and z_amodal).

        Returns a ``FactorizedLatent`` where z_vis == z_amodal for
        compatibility with the loss/eval interface.
        """
        z = self.head(features).reshape(B, T, self.latent_dim)
        return FactorizedLatent(
            z_vis=z,
            z_amodal=z,
            z_nuis=None,
            z_fused=z,
        )
