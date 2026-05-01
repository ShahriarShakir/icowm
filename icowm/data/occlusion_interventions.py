"""Occlusion intervention generator — the core data augmentation for ICOWM.

This module generates paired (clean, intervened) video clips with rich
metadata including per-frame occlusion masks, severity scores, and
visibility ratios.

Key principle: interventions must change ONLY the visibility (what is
seen) without changing the underlying scene semantics.  This is what
makes OIC a valid consistency objective.

Supported intervention types:
- static_rectangle:       Fixed rectangular occluder
- moving_occluder:        Rectangle that traverses the frame over time
- blob_cutout:            Irregular blob/circle mask
- texture_overlay:        Textured rectangle overlay
- partial_reveal:         Gradual occlusion → reveal schedule
- background_distractor:  Background noise overlay (mild)
- camera_jitter:          Mild spatial translation

All interventions are reproducible via seed and support curriculum
on severity (easy → hard over training).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F


@dataclass
class InterventionMetadata:
    """Metadata for a batch of occlusion interventions.

    Attributes:
        masks:          Binary occlusion masks ``[B, T, 1, H, W]`` (1 = occluded).
        intervention_type: Name of the intervention applied.
        severity:       Per-frame severity ``[B, T]`` in [0, 1].
        visibility:     Per-frame visibility ratio ``[B, T]`` (1 − severity).
    """
    masks: torch.Tensor
    intervention_type: str
    severity: torch.Tensor
    visibility: torch.Tensor


class OcclusionInterventionGenerator:
    """Generate paired clean/intervened video clips with metadata.

    Args:
        intervention_types: List of enabled intervention types.
        severity_min: Minimum severity (fraction of occluded area).
        severity_max: Maximum severity.
        curriculum_enabled: Whether to use severity curriculum.
        curriculum_warmup: Number of warmup epochs before reaching max severity.
    """

    def __init__(
        self,
        cfg=None,
        intervention_types: list[str] | None = None,
        severity_min: float = 0.1,
        severity_max: float = 0.7,
        curriculum_enabled: bool = False,
        curriculum_warmup: int = 5,
    ) -> None:
        # If Config object passed, extract values from it
        if cfg is not None:
            intervention_types = cfg.get("intervention.types", None)
            # Ensure list type (Config might wrap it)
            if intervention_types is not None and not isinstance(intervention_types, list):
                intervention_types = list(intervention_types)
            severity_min = cfg.get("intervention.severity_min", severity_min)
            severity_max = cfg.get("intervention.severity_max", severity_max)
            curriculum_enabled = cfg.get("intervention.curriculum.enabled", curriculum_enabled)
            curriculum_warmup = cfg.get("intervention.curriculum.warmup_epochs", curriculum_warmup)

        self.types = intervention_types or [
            "static_rectangle",
            "moving_occluder",
            "blob_cutout",
            "texture_overlay",
            "partial_reveal",
            "background_distractor",
            "camera_jitter",
        ]
        self.severity_min = severity_min
        self.severity_max = severity_max
        self.curriculum_enabled = curriculum_enabled
        self.curriculum_warmup = curriculum_warmup
        self._current_epoch = 0
        self._total_epochs = 1

        self._dispatch = {
            "static_rectangle": self._static_rectangle,
            "moving_occluder": self._moving_occluder,
            "blob_cutout": self._blob_cutout,
            "texture_overlay": self._texture_overlay,
            "partial_reveal": self._partial_reveal,
            "background_distractor": self._background_distractor,
            "camera_jitter": self._camera_jitter,
        }

    def get_severity_range(self, epoch: int = 0) -> tuple[float, float]:
        """Get the current severity range, adjusted for curriculum.

        Args:
            epoch: Current training epoch.

        Returns:
            (min_severity, max_severity) tuple.
        """
        if not self.curriculum_enabled or epoch >= self.curriculum_warmup:
            return self.severity_min, self.severity_max

        progress = epoch / max(self.curriculum_warmup, 1)
        current_max = self.severity_min + progress * (self.severity_max - self.severity_min)
        return self.severity_min, current_max

    def update_curriculum(self, epoch: int, total_epochs: int) -> None:
        """Update internal epoch state for curriculum scheduling.

        Args:
            epoch: Current training epoch.
            total_epochs: Total number of training epochs.
        """
        self._current_epoch = epoch
        self._total_epochs = total_epochs

    def __call__(
        self,
        clip_clean: torch.Tensor,
        epoch: int | None = None,
        intervention_type: str | None = None,
    ) -> InterventionMetadata:
        """Apply a random occlusion intervention.

        Args:
            clip_clean: Clean video ``[B, T, C, H, W]`` in [0, 1].
            epoch: Current epoch (for curriculum). If None, uses internal state.
            intervention_type: Force a specific type (or random).

        Returns:
            InterventionMetadata with masks, severity, visibility.
            Caller applies the mask to generate intervened clip.
        """
        if epoch is None:
            epoch = self._current_epoch
        if intervention_type is None:
            intervention_type = random.choice(self.types)

        assert intervention_type in self._dispatch, (
            f"Unknown intervention: {intervention_type}"
        )

        sev_min, sev_max = self.get_severity_range(epoch)
        severity = random.uniform(sev_min, sev_max)

        _clip_out, metadata = self._dispatch[intervention_type](clip_clean, severity)
        return metadata

    # ── Intervention implementations ─────────────────────────────────

    def _static_rectangle(
        self, clip: torch.Tensor, severity: float,
    ) -> tuple[torch.Tensor, InterventionMetadata]:
        """Fixed rectangular occluder at random position."""
        B, T, C, H, W = clip.shape
        device = clip.device

        # Rectangle size proportional to severity
        occ_h = max(1, int(H * math.sqrt(severity)))
        occ_w = max(1, int(W * math.sqrt(severity)))
        y = random.randint(0, max(0, H - occ_h))
        x = random.randint(0, max(0, W - occ_w))

        mask = torch.zeros(B, T, 1, H, W, device=device)
        mask[:, :, :, y:y + occ_h, x:x + occ_w] = 1.0

        # Apply: fill occluded region with random color
        fill_color = torch.rand(1, 1, C, 1, 1, device=device)
        clip_out = clip.clone()
        clip_out = clip_out * (1 - mask) + fill_color * mask

        frame_severity = mask.mean(dim=(-1, -2, -3))  # [B, T]
        return clip_out, InterventionMetadata(
            masks=mask,
            intervention_type="static_rectangle",
            severity=frame_severity,
            visibility=1.0 - frame_severity,
        )

    def _moving_occluder(
        self, clip: torch.Tensor, severity: float,
    ) -> tuple[torch.Tensor, InterventionMetadata]:
        """Rectangular occluder that moves across the frame over time."""
        B, T, C, H, W = clip.shape
        device = clip.device

        occ_h = max(1, int(H * math.sqrt(severity) * 0.8))
        occ_w = max(1, int(W * math.sqrt(severity) * 0.8))

        # Random start and end positions
        y_start = random.randint(0, max(0, H - occ_h))
        x_start = random.randint(0, max(0, W - occ_w))
        y_end = random.randint(0, max(0, H - occ_h))
        x_end = random.randint(0, max(0, W - occ_w))

        mask = torch.zeros(B, T, 1, H, W, device=device)
        for t in range(T):
            progress = t / max(T - 1, 1)
            y_t = int(y_start + progress * (y_end - y_start))
            x_t = int(x_start + progress * (x_end - x_start))
            mask[:, t, :, y_t:y_t + occ_h, x_t:x_t + occ_w] = 1.0

        fill_color = torch.rand(1, 1, C, 1, 1, device=device)
        clip_out = clip.clone()
        clip_out = clip_out * (1 - mask) + fill_color * mask

        frame_severity = mask.mean(dim=(-1, -2, -3))
        return clip_out, InterventionMetadata(
            masks=mask,
            intervention_type="moving_occluder",
            severity=frame_severity,
            visibility=1.0 - frame_severity,
        )

    def _blob_cutout(
        self, clip: torch.Tensor, severity: float,
    ) -> tuple[torch.Tensor, InterventionMetadata]:
        """Circular/elliptical blob mask."""
        B, T, C, H, W = clip.shape
        device = clip.device

        # Create coordinate grids
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, H, device=device),
            torch.linspace(-1, 1, W, device=device),
            indexing="ij",
        )

        # Random center and radius
        cy = random.uniform(-0.5, 0.5)
        cx = random.uniform(-0.5, 0.5)
        radius = math.sqrt(severity) * 0.8

        dist = ((yy - cy) ** 2 + (xx - cx) ** 2).sqrt()
        blob = (dist < radius).float()  # [H, W]

        mask = blob.unsqueeze(0).unsqueeze(0).unsqueeze(0)  # [1, 1, 1, H, W]
        mask = mask.expand(B, T, 1, H, W)

        fill_val = random.uniform(0.0, 0.3)
        clip_out = clip.clone()
        clip_out = clip_out * (1 - mask) + fill_val * mask

        frame_severity = mask.mean(dim=(-1, -2, -3))
        return clip_out, InterventionMetadata(
            masks=mask,
            intervention_type="blob_cutout",
            severity=frame_severity,
            visibility=1.0 - frame_severity,
        )

    def _texture_overlay(
        self, clip: torch.Tensor, severity: float,
    ) -> tuple[torch.Tensor, InterventionMetadata]:
        """Textured rectangle overlay (simulates real occluders)."""
        B, T, C, H, W = clip.shape
        device = clip.device

        occ_h = max(1, int(H * math.sqrt(severity)))
        occ_w = max(1, int(W * math.sqrt(severity)))
        y = random.randint(0, max(0, H - occ_h))
        x = random.randint(0, max(0, W - occ_w))

        mask = torch.zeros(B, T, 1, H, W, device=device)
        mask[:, :, :, y:y + occ_h, x:x + occ_w] = 1.0

        # Generate texture: random noise pattern
        texture = torch.rand(1, 1, C, occ_h, occ_w, device=device)
        # Smooth with small Gaussian-like averaging
        texture = texture.repeat(B, T, 1, 1, 1)

        clip_out = clip.clone()
        clip_out[:, :, :, y:y + occ_h, x:x + occ_w] = (
            clip[:, :, :, y:y + occ_h, x:x + occ_w] * (1 - severity)
            + texture * severity
        )

        frame_severity = mask.mean(dim=(-1, -2, -3))
        return clip_out, InterventionMetadata(
            masks=mask,
            intervention_type="texture_overlay",
            severity=frame_severity,
            visibility=1.0 - frame_severity,
        )

    def _partial_reveal(
        self, clip: torch.Tensor, severity: float,
    ) -> tuple[torch.Tensor, InterventionMetadata]:
        """Gradual occlusion → reveal schedule (creates reappearance events)."""
        B, T, C, H, W = clip.shape
        device = clip.device

        occ_h = max(1, int(H * math.sqrt(severity)))
        occ_w = max(1, int(W * math.sqrt(severity)))
        y = random.randint(0, max(0, H - occ_h))
        x = random.randint(0, max(0, W - occ_w))

        # Schedule: occluded for first 60%, then gradually reveal
        reveal_start = int(T * 0.6)
        mask = torch.zeros(B, T, 1, H, W, device=device)

        for t in range(T):
            if t < reveal_start:
                # Fully occluded
                mask[:, t, :, y:y + occ_h, x:x + occ_w] = 1.0
            else:
                # Gradual reveal: shrink occluder
                progress = (t - reveal_start) / max(T - reveal_start - 1, 1)
                current_h = max(1, int(occ_h * (1 - progress)))
                current_w = max(1, int(occ_w * (1 - progress)))
                mask[:, t, :, y:y + current_h, x:x + current_w] = 1.0

        fill_color = torch.rand(1, 1, C, 1, 1, device=device)
        clip_out = clip.clone()
        clip_out = clip_out * (1 - mask) + fill_color * mask

        frame_severity = mask.mean(dim=(-1, -2, -3))
        return clip_out, InterventionMetadata(
            masks=mask,
            intervention_type="partial_reveal",
            severity=frame_severity,
            visibility=1.0 - frame_severity,
        )

    def _background_distractor(
        self, clip: torch.Tensor, severity: float,
    ) -> tuple[torch.Tensor, InterventionMetadata]:
        """Add background noise/texture distractor overlay."""
        B, T, C, H, W = clip.shape
        device = clip.device

        # Random noise overlay with severity-controlled alpha
        noise = torch.rand(B, T, C, H, W, device=device)
        alpha = severity * 0.5  # Keep mild

        clip_out = clip * (1 - alpha) + noise * alpha

        # Mask: treat entire frame as "intervened" but mildly
        mask = torch.ones(B, T, 1, H, W, device=device)
        frame_severity = torch.full((B, T), alpha, device=device)

        return clip_out, InterventionMetadata(
            masks=mask,
            intervention_type="background_distractor",
            severity=frame_severity,
            visibility=1.0 - frame_severity,
        )

    def _camera_jitter(
        self, clip: torch.Tensor, severity: float,
    ) -> tuple[torch.Tensor, InterventionMetadata]:
        """Mild spatial jitter/translation (camera shake)."""
        B, T, C, H, W = clip.shape
        device = clip.device

        max_shift = max(1, int(severity * 8))

        # Reshape for grid_sample
        flat = clip.reshape(B * T, C, H, W)

        # Random per-frame shifts
        dx = torch.randint(-max_shift, max_shift + 1, (B * T, 1), device=device).float()
        dy = torch.randint(-max_shift, max_shift + 1, (B * T, 1), device=device).float()

        theta = torch.eye(2, 3, device=device).unsqueeze(0).repeat(B * T, 1, 1)
        theta[:, 0, 2:] = 2.0 * dx / W
        theta[:, 1, 2:] = 2.0 * dy / H

        grid = F.affine_grid(theta, flat.shape, align_corners=False)
        shifted = F.grid_sample(flat, grid, mode="bilinear",
                                padding_mode="zeros", align_corners=False)

        clip_out = shifted.reshape(B, T, C, H, W)

        # Create mask from zero-padded regions
        ones = torch.ones_like(flat)
        ones_shifted = F.grid_sample(ones, grid, mode="nearest",
                                     padding_mode="zeros", align_corners=False)
        mask = (1 - ones_shifted).reshape(B, T, C, H, W)
        mask = mask[:, :, :1, :, :]  # Take first channel as mask

        frame_severity = mask.mean(dim=(-1, -2, -3))
        return clip_out, InterventionMetadata(
            masks=mask,
            intervention_type="camera_jitter",
            severity=frame_severity,
            visibility=1.0 - frame_severity,
        )
