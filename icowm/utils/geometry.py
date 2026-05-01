"""Geometry utilities for spatial transforms and occlusion operations."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def random_crop_params(
    H: int, W: int, crop_ratio: float = 0.9
) -> tuple[int, int, int, int]:
    """Generate random crop parameters.

    Args:
        H, W: Input spatial dimensions.
        crop_ratio: Fraction of the original size to keep (0, 1].

    Returns:
        (y, x, crop_h, crop_w) crop coordinates.
    """
    crop_h = int(H * crop_ratio)
    crop_w = int(W * crop_ratio)
    y = torch.randint(0, H - crop_h + 1, (1,)).item()
    x = torch.randint(0, W - crop_w + 1, (1,)).item()
    return y, x, crop_h, crop_w


def apply_spatial_jitter(
    frames: torch.Tensor, max_shift: int = 4
) -> torch.Tensor:
    """Apply random spatial jitter (translation) to video frames.

    Args:
        frames: Video tensor ``[B, T, C, H, W]``.
        max_shift: Maximum pixel shift in each direction.

    Returns:
        Jittered frames with same shape (zero-padded).
    """
    B, T, C, H, W = frames.shape
    dx = torch.randint(-max_shift, max_shift + 1, (1,)).item()
    dy = torch.randint(-max_shift, max_shift + 1, (1,)).item()

    # Reshape for grid_sample: [B*T, C, H, W]
    flat = frames.reshape(B * T, C, H, W)

    # Create affine identity + translation
    theta = torch.eye(2, 3, device=frames.device).unsqueeze(0).repeat(B * T, 1, 1)
    theta[:, 0, 2] = 2.0 * dx / W
    theta[:, 1, 2] = 2.0 * dy / H

    grid = F.affine_grid(theta, flat.shape, align_corners=False)
    shifted = F.grid_sample(flat, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    return shifted.reshape(B, T, C, H, W)
