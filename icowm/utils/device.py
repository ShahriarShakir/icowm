"""Device selection utilities."""

from __future__ import annotations

import torch


def get_device(force_cpu: bool = False) -> torch.device:
    """Return the best available device.

    Args:
        force_cpu: If True, always return CPU device.

    Returns:
        ``torch.device`` for either CUDA or CPU.
    """
    if force_cpu:
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def device_info() -> str:
    """Return a human-readable string describing the device configuration."""
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        return f"CUDA: {name} ({mem:.1f} GB)"
    return "CPU"
