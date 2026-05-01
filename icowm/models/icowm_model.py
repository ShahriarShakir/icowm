"""ICOWM: Intervention-Consistent Occlusion World Model.

This is the top-level model that composes all sub-modules:
- Encoder (ConvNet or ViT)
- Factorization head (vis / amodal / nuis channels)
- Dynamics model (GRU-based next-step prediction)
- Optional memory bank
- Optional policy/value head

The model processes paired clean/intervened clips and returns all
intermediate representations needed for the OIC loss suite.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn

from .decoder_optional import build_decoder
from .dynamics import DynamicsPrediction, build_dynamics
from .encoder import build_encoder
from .factor_heads import FactorizationHead, FactorizedLatent, SingleLatentHead
from .memory_bank import MemoryBank
from .policy_head import PolicyHead


@dataclass
class ICOWMOutput:
    """All outputs from a single forward pass.

    Attributes:
        latent:     Factorized latent for this input.
        dynamics:   Next-step dynamics predictions.
        policy_out: Policy/value head output (or None).
        memory_retrieved: Memory bank retrieval (or None).
        reconstruction: Decoded frames (or None if decoder disabled).
    """
    latent: FactorizedLatent
    dynamics: DynamicsPrediction
    policy_out: torch.Tensor | None = None
    memory_retrieved: torch.Tensor | None = None
    reconstruction: torch.Tensor | None = None


@dataclass
class ICOWMPairedOutput:
    """Paired outputs from clean and intervened forward passes.

    This is what the loss functions consume.
    """
    clean: ICOWMOutput
    intervened: ICOWMOutput

    # ── Convenience accessors for loss / metric code ──
    @property
    def z_vis_clean(self) -> torch.Tensor:
        return self.clean.latent.z_vis

    @property
    def z_amodal_clean(self) -> torch.Tensor:
        return self.clean.latent.z_amodal

    @property
    def z_nuis_clean(self) -> torch.Tensor:
        return self.clean.latent.z_nuis

    @property
    def z_vis_intervened(self) -> torch.Tensor:
        return self.intervened.latent.z_vis

    @property
    def z_amodal_intervened(self) -> torch.Tensor:
        return self.intervened.latent.z_amodal

    @property
    def z_nuis_intervened(self) -> torch.Tensor:
        return self.intervened.latent.z_nuis

    @property
    def z_vis_pred_clean(self) -> torch.Tensor:
        return self.clean.dynamics.z_vis_next

    @property
    def z_amodal_pred_clean(self) -> torch.Tensor:
        return self.clean.dynamics.z_amodal_next

    @property
    def z_vis_pred_intervened(self) -> torch.Tensor:
        return self.intervened.dynamics.z_vis_next

    @property
    def z_amodal_pred_intervened(self) -> torch.Tensor:
        return self.intervened.dynamics.z_amodal_next

    @property
    def policy_clean(self) -> torch.Tensor | None:
        return self.clean.policy_out

    @property
    def policy_intervened(self) -> torch.Tensor | None:
        return self.intervened.policy_out


class ICOWM(nn.Module):
    """Intervention-Consistent Occlusion World Model.

    The model implements the OIC principle: the amodal (persistent) latent
    channel should be invariant to visibility-only interventions (occlusions),
    while the visible latent channel should remain sensitive to them.

    Args:
        cfg: Configuration object with model parameters.
    """

    def __init__(self, cfg: Any) -> None:
        super().__init__()
        self.cfg = cfg
        m = cfg.model

        # Encoder
        self.encoder = build_encoder(
            encoder_type=m.encoder_type,
            in_channels=cfg.data.channels,
            encoder_dim=m.encoder_dim,
            img_size=cfg.data.resolution,
        )

        # Factorization head
        if m.use_factorization:
            self.factor_head = FactorizationHead(
                encoder_dim=m.encoder_dim,
                latent_dim=m.latent_dim,
                use_nuisance=m.use_nuisance,
                l2_normalize=getattr(m, "l2_normalize", False),
            )
        else:
            self.factor_head = SingleLatentHead(
                encoder_dim=m.encoder_dim,
                latent_dim=m.latent_dim,
            )

        # Dynamics model
        dyn = m.dynamics
        self.dynamics = build_dynamics(
            dynamics_type=dyn.type,
            latent_dim=m.latent_dim,
            hidden_dim=dyn.hidden_dim,
            num_layers=dyn.num_layers,
            action_dim=dyn.action_dim,
            action_conditioned=dyn.action_conditioned,
        )

        # Optional memory bank
        self.memory = None
        if m.use_memory:
            mem = m.memory
            self.memory = MemoryBank(
                capacity=mem.capacity,
                key_dim=m.latent_dim,
                retrieval_threshold=mem.retrieval_threshold,
            )

        # Optional policy/value head
        self.policy_head = None
        if m.use_policy_head:
            ph = m.policy_head
            fused_dim = m.latent_dim * (3 if m.use_nuisance else 2)
            if not m.use_factorization:
                fused_dim = m.latent_dim
            self.policy_head = PolicyHead(
                input_dim=fused_dim,
                hidden_dim=ph.hidden_dim,
                action_dim=ph.action_dim,
                mode=ph.mode,
            )

        # Reconstruction decoder (for recon loss + qualitative results)
        self.decoder = None
        use_decoder = getattr(m, "use_decoder", False)
        if use_decoder:
            dec_cfg = getattr(m, "decoder", None)
            dec_type = dec_cfg.type if dec_cfg and hasattr(dec_cfg, "type") else "conv"
            dec_dim = m.latent_dim * (3 if m.use_nuisance else 2)
            if not m.use_factorization:
                dec_dim = m.latent_dim
            self.decoder = build_decoder(
                decoder_type=dec_type,
                latent_dim=dec_dim,
                out_channels=cfg.data.channels,
                resolution=cfg.data.resolution,
            )

    def encode(
        self,
        clip: torch.Tensor,
        actions: torch.Tensor | None = None,
        visibility: torch.Tensor | None = None,
    ) -> ICOWMOutput:
        """Encode a video clip through the full pipeline.

        Args:
            clip: Video tensor ``[B, T, C, H, W]``.
            actions: Optional action tensor ``[B, T, A]``.
            visibility: Optional visibility scores ``[B, T]`` for memory.

        Returns:
            ``ICOWMOutput`` with all representations.
        """
        B, T, C, H, W = clip.shape

        # Encode all frames
        flat_frames = clip.reshape(B * T, C, H, W)
        features = self.encoder(flat_frames)  # [B*T, encoder_dim]

        # Factorize into latent channels
        latent = self.factor_head(features, B, T)

        # Memory bank operations (if enabled)
        memory_retrieved = None
        if self.memory is not None and visibility is not None:
            # Write high-visibility frames to memory
            for t in range(T):
                self.memory.write(
                    latent.z_amodal[:, t],
                    visibility[:, t],
                    timestep=t,
                )
            # Read from memory (query with current amodal state)
            # Use the last frame as query
            memory_retrieved, _ = self.memory.read(latent.z_amodal[:, -1])

        # Dynamics prediction
        dynamics = self.dynamics(
            latent.z_vis,
            latent.z_amodal,
            actions=actions,
        )

        # Policy/value head (if enabled)
        policy_out = None
        if self.policy_head is not None:
            policy_out = self.policy_head(latent.z_fused)

        # Reconstruction (if decoder enabled)
        reconstruction = None
        if self.decoder is not None:
            recon_flat = self.decoder(latent.z_fused.reshape(B * T, -1))
            reconstruction = recon_flat.reshape(B, T, C, H, W)

        return ICOWMOutput(
            latent=latent,
            dynamics=dynamics,
            policy_out=policy_out,
            memory_retrieved=memory_retrieved,
            reconstruction=reconstruction,
        )

    def forward(
        self,
        clip_clean: torch.Tensor,
        clip_intervened: torch.Tensor,
        actions: torch.Tensor | None = None,
        visibility_clean: torch.Tensor | None = None,
        visibility_intervened: torch.Tensor | None = None,
    ) -> ICOWMPairedOutput:
        """Forward pass on paired clean/intervened clips.

        This is the main entry point during training.  Both clips are
        encoded through the same model, and the paired outputs are used
        to compute OIC and other consistency losses.

        Args:
            clip_clean:         ``[B, T, C, H, W]`` clean video clip.
            clip_intervened:    ``[B, T, C, H, W]`` occluded video clip.
            actions:            Optional ``[B, T, A]`` action tensor.
            visibility_clean:   ``[B, T]`` visibility for clean clip (usually 1.0).
            visibility_intervened: ``[B, T]`` visibility for intervened clip.

        Returns:
            ``ICOWMPairedOutput`` with clean and intervened representations.
        """
        # Reset memory between paired passes to avoid cross-contamination
        if self.memory is not None:
            self.memory.reset()

        clean_out = self.encode(clip_clean, actions, visibility_clean)

        if self.memory is not None:
            self.memory.reset()

        intervened_out = self.encode(clip_intervened, actions, visibility_intervened)

        return ICOWMPairedOutput(clean=clean_out, intervened=intervened_out)

    def get_param_count(self) -> dict[str, int]:
        """Return parameter counts per sub-module."""
        counts = {}
        for name, module in [
            ("encoder", self.encoder),
            ("factor_head", self.factor_head),
            ("dynamics", self.dynamics),
        ]:
            counts[name] = sum(p.numel() for p in module.parameters())

        if self.memory is not None:
            counts["memory"] = sum(p.numel() for p in self.memory.parameters())
        if self.policy_head is not None:
            counts["policy_head"] = sum(p.numel() for p in self.policy_head.parameters())
        if self.decoder is not None:
            counts["decoder"] = sum(p.numel() for p in self.decoder.parameters())

        counts["total"] = sum(counts.values())
        return counts
