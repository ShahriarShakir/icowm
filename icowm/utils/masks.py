"""Mask and occlusion utility functions."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def compute_visibility_ratio(mask: torch.Tensor) -> torch.Tensor:
    """Compute per-frame visibility ratio from occlusion masks.

    Args:
        mask: Binary occlusion mask ``[B, T, 1, H, W]`` where 1 = occluded.

    Returns:
        Visibility ratio ``[B, T]`` in [0, 1] (1 = fully visible).
    """
    # mask: [B, T, 1, H, W] -> ratio of non-occluded pixels
    return 1.0 - mask.float().mean(dim=(-1, -2, -3))


def compute_severity(mask: torch.Tensor) -> torch.Tensor:
    """Compute per-frame occlusion severity from masks.

    Severity = fraction of pixels occluded.

    Args:
        mask: Binary occlusion mask ``[B, T, 1, H, W]``.

    Returns:
        Severity score ``[B, T]`` in [0, 1].
    """
    return mask.float().mean(dim=(-1, -2, -3))


def detect_reappearance_events(
    visibility: torch.Tensor,
    threshold: float = 0.5,
    min_occluded_frames: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Detect reappearance events from visibility ratio time series.

    A reappearance event occurs when visibility transitions from below
    ``threshold`` (for at least ``min_occluded_frames``) to above it.

    Args:
        visibility: Visibility ratio ``[B, T]``.
        threshold: Visibility threshold for "occluded" vs "visible".
        min_occluded_frames: Minimum consecutive occluded frames.

    Returns:
        Tuple of:
        - ``pre_indices``: ``[N, 2]`` batch and time indices of last occluded frame
        - ``post_indices``: ``[N, 2]`` batch and time indices of first visible frame
        - ``event_mask``: ``[B, T]`` boolean mask marking reappearance timesteps
    """
    B, T = visibility.shape
    device = visibility.device
    occluded = visibility < threshold  # [B, T]

    pre_list = []
    post_list = []
    event_mask = torch.zeros(B, T, dtype=torch.bool, device=device)

    for b in range(B):
        occ_count = 0
        for t in range(T):
            if occluded[b, t]:
                occ_count += 1
            else:
                if occ_count >= min_occluded_frames and t > 0:
                    pre_list.append([b, t - 1])  # last occluded frame
                    post_list.append([b, t])       # first visible frame
                    event_mask[b, t] = True
                occ_count = 0

    if len(pre_list) == 0:
        empty = torch.zeros(0, 2, dtype=torch.long, device=device)
        return empty, empty, event_mask

    pre_indices = torch.tensor(pre_list, dtype=torch.long, device=device)
    post_indices = torch.tensor(post_list, dtype=torch.long, device=device)
    return pre_indices, post_indices, event_mask


def create_rectangular_mask(
    B: int, T: int, H: int, W: int,
    x: int, y: int, h: int, w: int,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Create a static rectangular occlusion mask.

    Args:
        B, T, H, W: Batch, temporal, height, width dimensions.
        x, y: Top-left corner of rectangle.
        h, w: Height and width of rectangle.
        device: Target device.

    Returns:
        Binary mask ``[B, T, 1, H, W]``.
    """
    mask = torch.zeros(B, T, 1, H, W, device=device)
    y2 = min(y + h, H)
    x2 = min(x + w, W)
    mask[:, :, :, y:y2, x:x2] = 1.0
    return mask
