"""Reconstruction decoder for ICOWM.

Decodes factorized latents back to pixel space for:
1. Reconstruction loss (training signal)
2. Qualitative visualisation in the paper (amodal vs visible reconstructions)
3. Diagnostic debugging

Supports two decoder types:
- ``"conv"``  – lightweight transposed-conv (fast, good for 64×64)
- ``"upconv"`` – heavier 5-stage decoder with skip-style upsampling (for 128×128)
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvDecoder(nn.Module):
    """Transposed-conv decoder: latent → image.

    Dynamically builds the appropriate number of upsampling stages
    based on ``resolution``.

    Args:
        latent_dim: Total input latent dimension.
        out_channels: Output image channels (default 3 for RGB).
        resolution: Target output resolution (must be power of 2, ≥ 32).
    """

    def __init__(
        self,
        latent_dim: int = 256,
        out_channels: int = 3,
        resolution: int = 64,
    ) -> None:
        super().__init__()
        self.resolution = resolution
        base_size = 4
        n_upsample = int(math.log2(resolution // base_size))
        assert base_size * (2 ** n_upsample) == resolution, \
            f"resolution must be power of 2 and ≥ {base_size * 2}"

        self.fc = nn.Linear(latent_dim, 256 * base_size * base_size)
        self.base_size = base_size

        channels = [256] + [max(32, 256 // (2 ** i)) for i in range(1, n_upsample)] + [out_channels]
        layers = []
        for i in range(n_upsample):
            in_c = channels[i]
            out_c = channels[i + 1]
            if i < n_upsample - 1:
                layers.extend([
                    nn.ConvTranspose2d(in_c, out_c, 4, stride=2, padding=1),
                    nn.BatchNorm2d(out_c),
                    nn.GELU(),
                ])
            else:
                # Last layer — sigmoid output
                layers.extend([
                    nn.ConvTranspose2d(in_c, out_c, 4, stride=2, padding=1),
                    nn.Sigmoid(),
                ])
        self.layers = nn.Sequential(*layers)

    def forward(self, z_fused: torch.Tensor) -> torch.Tensor:
        """z_fused: [B*T, D] → [B*T, C, H, W]"""
        h = self.fc(z_fused)
        h = h.reshape(-1, 256, self.base_size, self.base_size)
        return self.layers(h)


class UpConvDecoder(nn.Module):
    """Higher-quality decoder using bilinear upsample + conv (avoids checkerboard).

    Better for 128×128+ resolution.
    """

    def __init__(
        self,
        latent_dim: int = 256,
        out_channels: int = 3,
        resolution: int = 128,
    ) -> None:
        super().__init__()
        self.resolution = resolution
        base_size = 4
        n_upsample = int(math.log2(resolution // base_size))

        self.fc = nn.Linear(latent_dim, 256 * base_size * base_size)
        self.base_size = base_size

        channels = [256] + [max(32, 256 // (2 ** i)) for i in range(1, n_upsample)] + [out_channels]
        blocks = nn.ModuleList()
        for i in range(n_upsample):
            in_c = channels[i]
            out_c = channels[i + 1]
            if i < n_upsample - 1:
                blocks.append(nn.Sequential(
                    nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                    nn.Conv2d(in_c, out_c, 3, padding=1),
                    nn.BatchNorm2d(out_c),
                    nn.GELU(),
                ))
            else:
                blocks.append(nn.Sequential(
                    nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                    nn.Conv2d(in_c, out_c, 3, padding=1),
                    nn.Sigmoid(),
                ))
        self.blocks = blocks

    def forward(self, z_fused: torch.Tensor) -> torch.Tensor:
        h = self.fc(z_fused).reshape(-1, 256, self.base_size, self.base_size)
        for block in self.blocks:
            h = block(h)
        return h


def build_decoder(
    decoder_type: str = "conv",
    latent_dim: int = 256,
    out_channels: int = 3,
    resolution: int = 64,
) -> nn.Module:
    """Factory for decoder construction.

    Args:
        decoder_type: ``"conv"`` or ``"upconv"``.
    """
    if decoder_type == "conv":
        return ConvDecoder(latent_dim, out_channels, resolution)
    elif decoder_type == "upconv":
        return UpConvDecoder(latent_dim, out_channels, resolution)
    else:
        raise ValueError(f"Unknown decoder type: {decoder_type}")
