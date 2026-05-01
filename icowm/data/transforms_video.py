"""Video transform utilities for preprocessing."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def normalize_clip(clip: torch.Tensor) -> torch.Tensor:
    """Normalize clip to [0, 1] if not already.

    Args:
        clip: ``[B, T, C, H, W]`` or ``[T, C, H, W]``.

    Returns:
        Normalized clip in [0, 1].
    """
    if clip.max() > 1.0:
        clip = clip.float() / 255.0
    return clip.clamp(0.0, 1.0)


def resize_clip(clip: torch.Tensor, size: int) -> torch.Tensor:
    """Resize clip frames to (size, size).

    Args:
        clip: ``[B, T, C, H, W]``.
        size: Target spatial resolution.

    Returns:
        Resized clip.
    """
    B, T, C, H, W = clip.shape
    if H == size and W == size:
        return clip
    flat = clip.reshape(B * T, C, H, W)
    resized = F.interpolate(flat, size=(size, size), mode="bilinear", align_corners=False)
    return resized.reshape(B, T, C, size, size)
