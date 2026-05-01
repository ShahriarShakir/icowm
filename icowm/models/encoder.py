"""Frame encoder: maps video clips to per-frame feature representations.

Supports ConvNet, ResNet-18, and ViT-tiny architectures via config.
The interface is generic so encoders can be swapped without changing
downstream code.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Conv -> BatchNorm -> GELU block."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 2) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ConvEncoder(nn.Module):
    """Simple 4-layer ConvNet encoder for video frames.

    Input:  ``[B*T, C, H, W]``
    Output: ``[B*T, encoder_dim]``
    """

    def __init__(self, in_channels: int = 3, encoder_dim: int = 256) -> None:
        super().__init__()
        self.encoder_dim = encoder_dim
        self.layers = nn.Sequential(
            ConvBlock(in_channels, 32, stride=2),    # H/2
            ConvBlock(32, 64, stride=2),              # H/4
            ConvBlock(64, 128, stride=2),             # H/8
            ConvBlock(128, encoder_dim, stride=2),    # H/16
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: ``[B*T, C, H, W]`` input frames.

        Returns:
            ``[B*T, encoder_dim]`` feature vectors.
        """
        return self.layers(x)


class ResNetEncoder(nn.Module):
    """ResNet-18 encoder (from torchvision), adapted for arbitrary resolution.

    Uses layers up to avgpool from a standard ResNet-18, giving 512-d features.
    Supports both pretrained (ImageNet) and random init.  A learnable
    projection maps the 512-d features to ``encoder_dim``.

    Input:  ``[B*T, C, H, W]``  (H,W ≥ 32)
    Output: ``[B*T, encoder_dim]``
    """

    def __init__(
        self,
        in_channels: int = 3,
        encoder_dim: int = 256,
        pretrained: bool = False,
    ) -> None:
        super().__init__()
        self.encoder_dim = encoder_dim
        import torchvision.models as tvm

        weights = tvm.ResNet18_Weights.DEFAULT if pretrained else None
        backbone = tvm.resnet18(weights=weights)

        # Replace first conv if channels ≠ 3
        if in_channels != 3:
            backbone.conv1 = nn.Conv2d(
                in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False,
            )

        # Keep everything up to (and including) avgpool
        self.features = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
            backbone.layer4,
            backbone.avgpool,
            nn.Flatten(),
        )
        backbone_dim = 512
        self.proj = (
            nn.Linear(backbone_dim, encoder_dim)
            if backbone_dim != encoder_dim
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.features(x))


class ViTTinyEncoder(nn.Module):
    """Minimal Vision Transformer encoder using timm.

    Input:  ``[B*T, C, H, W]``
    Output: ``[B*T, encoder_dim]``
    """

    def __init__(self, in_channels: int = 3, encoder_dim: int = 256,
                 img_size: int = 64) -> None:
        super().__init__()
        self.encoder_dim = encoder_dim
        try:
            import timm
            self.backbone = timm.create_model(
                "vit_tiny_patch16_224",
                pretrained=False,
                img_size=img_size,
                in_chans=in_channels,
                num_classes=0,  # remove classification head
            )
            backbone_dim = self.backbone.num_features
        except ImportError:
            raise ImportError("timm is required for ViT encoder: pip install timm")

        self.proj = nn.Linear(backbone_dim, encoder_dim) if backbone_dim != encoder_dim else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)  # [B*T, backbone_dim]
        return self.proj(features)   # [B*T, encoder_dim]


def build_encoder(
    encoder_type: str = "convnet",
    in_channels: int = 3,
    encoder_dim: int = 256,
    img_size: int = 64,
    pretrained: bool = False,
) -> nn.Module:
    """Factory function to build an encoder.

    Args:
        encoder_type: ``"convnet"``, ``"resnet18"``, or ``"vit_tiny"``.
        in_channels: Number of input channels.
        encoder_dim: Output feature dimension.
        img_size: Input image resolution (used for ViT).
        pretrained: Use pretrained weights (ResNet only).

    Returns:
        Encoder module.
    """
    if encoder_type == "convnet":
        return ConvEncoder(in_channels, encoder_dim)
    elif encoder_type == "resnet18":
        return ResNetEncoder(in_channels, encoder_dim, pretrained=pretrained)
    elif encoder_type == "vit_tiny":
        return ViTTinyEncoder(in_channels, encoder_dim, img_size)
    else:
        raise ValueError(f"Unknown encoder type: {encoder_type}")
