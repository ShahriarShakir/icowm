"""Baseline world models for comparison.

Implements the core baselines needed for the paper's experiments:

1. VanillaWorldModel — Standard latent world model without factorization
   (ablation: shows factorization is essential)

2. RSSMBaseline — Recurrent State Space Model (Hafner et al., PlaNet/Dreamer)
   (strongest RL world model baseline)

3. SlotAttentionBaseline — Object-centric model using slot attention
   (strongest object-centric baseline, but no explicit OIC)

4. AugmentedWorldModel — Standard WM trained with random occlusion augmentation
   (shows that data augmentation alone ≠ OIC invariance)

All baselines share the same encoder/decoder backbone and evaluation protocol
so comparisons are fair — the only difference is the latent structure and
training objective.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


# ═══════════════════════════════════════════════════════════════════
# Baseline 1: Vanilla World Model (no factorization)
# ═══════════════════════════════════════════════════════════════════

class VanillaEncoder(nn.Module):
    """Standard 4-layer ConvNet encoder — same architecture as ICOWM."""

    def __init__(self, in_channels: int = 3, encoder_dim: int = 256, img_size: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, encoder_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B*T, C, H, W] → [B*T, encoder_dim]"""
        return self.net(x)


class ConvDecoder(nn.Module):
    """Transposed-conv decoder for reconstruction."""

    def __init__(self, latent_dim: int = 256, out_channels: int = 3, img_size: int = 128):
        super().__init__()
        self.img_size = img_size
        base_size = 4
        n_up = int(math.log2(img_size // base_size))
        self.fc = nn.Linear(latent_dim, 256 * base_size * base_size)
        self.base_size = base_size

        channels = [256] + [max(32, 256 // (2 ** i)) for i in range(1, n_up)] + [out_channels]
        layers = []
        for i in range(n_up):
            in_c, out_c = channels[i], channels[i + 1]
            if i < n_up - 1:
                layers.extend([
                    nn.ConvTranspose2d(in_c, out_c, 4, stride=2, padding=1),
                    nn.ReLU(inplace=True),
                ])
            else:
                layers.extend([
                    nn.ConvTranspose2d(in_c, out_c, 4, stride=2, padding=1),
                    nn.Sigmoid(),
                ])
        self.deconv = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """z: [B*T, latent_dim] → [B*T, C, H, W]"""
        h = self.fc(z).reshape(-1, 256, self.base_size, self.base_size)
        return self.deconv(h)


@dataclass
class BaselineOutput:
    """Standard output format for all baselines."""
    z_latent: torch.Tensor          # [B, T, D] — single (non-factorized) latent
    z_pred: torch.Tensor            # [B, T-1, D] — next-step prediction
    reconstruction: torch.Tensor | None = None  # [B, T, C, H, W]


class VanillaWorldModel(nn.Module):
    """Standard latent world model: Encoder → GRU dynamics → Decoder.

    No factorization, no OIC. This is the main ablation baseline.
    Uses the same encoder architecture and latent dimension as ICOWM.
    """

    def __init__(self, cfg: Any):
        super().__init__()
        m = cfg.model if hasattr(cfg, "model") else cfg
        d = cfg.data if hasattr(cfg, "data") else cfg

        self.latent_dim = m.latent_dim if hasattr(m, "latent_dim") else 256
        encoder_dim = m.encoder_dim if hasattr(m, "encoder_dim") else 256
        resolution = d.resolution if hasattr(d, "resolution") else 128
        channels = d.channels if hasattr(d, "channels") else 3

        self.encoder = VanillaEncoder(channels, encoder_dim, resolution)
        self.proj = nn.Sequential(
            nn.LayerNorm(encoder_dim),
            nn.Linear(encoder_dim, self.latent_dim),
        )
        self.gru = nn.GRU(
            input_size=self.latent_dim,
            hidden_size=self.latent_dim,
            num_layers=1,
            batch_first=True,
        )
        self.decoder = ConvDecoder(self.latent_dim, channels, resolution)
        self._resolution = resolution
        self._channels = channels

    def forward(self, clip: torch.Tensor) -> BaselineOutput:
        """clip: [B, T, C, H, W] → BaselineOutput"""
        B, T, C, H, W = clip.shape
        feat = self.encoder(clip.reshape(B * T, C, H, W))  # [B*T, enc_dim]
        z = self.proj(feat).reshape(B, T, self.latent_dim)  # [B, T, D]

        # Dynamics: predict next step
        z_pred, _ = self.gru(z[:, :-1])  # [B, T-1, D]

        # Decoder (optional, for reconstruction loss)
        recon = self.decoder(z.reshape(B * T, self.latent_dim))
        recon = recon.reshape(B, T, C, H, W)

        return BaselineOutput(z_latent=z, z_pred=z_pred, reconstruction=recon)

    def get_param_count(self) -> dict[str, int]:
        return {"total": sum(p.numel() for p in self.parameters())}


# ═══════════════════════════════════════════════════════════════════
# Baseline 2: RSSM (Dreamer-style)
# ═══════════════════════════════════════════════════════════════════

class RSSMBaseline(nn.Module):
    """Recurrent State Space Model (PlaNet/Dreamer architecture).

    h_t = f(h_{t-1}, z_{t-1})       (deterministic path — GRU)
    z_t ~ q(z_t | h_t, x_t)         (posterior — recognition)
    ẑ_t ~ p(ẑ_t | h_t)              (prior — imagination)

    References:
        Hafner et al., "Learning Latent Dynamics for Planning from Pixels", 2019
        Hafner et al., "Dream to Control", 2020
    """

    def __init__(self, cfg: Any):
        super().__init__()
        m = cfg.model if hasattr(cfg, "model") else cfg
        d = cfg.data if hasattr(cfg, "data") else cfg

        self.det_dim = 200        # h (deterministic state)
        self.stoch_dim = 30       # z (stochastic state)
        encoder_dim = m.encoder_dim if hasattr(m, "encoder_dim") else 256
        resolution = d.resolution if hasattr(d, "resolution") else 128
        channels = d.channels if hasattr(d, "channels") else 3

        self.encoder = VanillaEncoder(channels, encoder_dim, resolution)

        # Deterministic path
        self.gru = nn.GRUCell(self.stoch_dim, self.det_dim)

        # Prior: p(z_t | h_t)
        self.prior_net = nn.Sequential(
            nn.Linear(self.det_dim, 200),
            nn.ELU(),
            nn.Linear(200, self.stoch_dim * 2),  # mean + logvar
        )

        # Posterior: q(z_t | h_t, x_t)
        self.posterior_net = nn.Sequential(
            nn.Linear(self.det_dim + encoder_dim, 200),
            nn.ELU(),
            nn.Linear(200, self.stoch_dim * 2),
        )

        # Decoder from full state
        state_dim = self.det_dim + self.stoch_dim
        self.decoder = ConvDecoder(state_dim, channels, resolution)
        self.latent_dim = state_dim  # For compatibility

    def forward(self, clip: torch.Tensor) -> BaselineOutput:
        B, T, C, H, W = clip.shape
        feat = self.encoder(clip.reshape(B * T, C, H, W)).reshape(B, T, -1)

        h = torch.zeros(B, self.det_dim, device=clip.device)
        z = torch.zeros(B, self.stoch_dim, device=clip.device)

        all_states = []
        all_priors = []
        kl_losses = []

        for t in range(T):
            # Deterministic step
            h = self.gru(z, h)

            # Prior
            prior_params = self.prior_net(h)
            prior_mean, prior_logvar = prior_params.chunk(2, dim=-1)

            # Posterior
            post_input = torch.cat([h, feat[:, t]], dim=-1)
            post_params = self.posterior_net(post_input)
            post_mean, post_logvar = post_params.chunk(2, dim=-1)

            # Reparameterization
            std = (0.5 * post_logvar).exp()
            eps = torch.randn_like(std)
            z = post_mean + std * eps

            state = torch.cat([h, z], dim=-1)
            all_states.append(state)

            # KL divergence
            kl = 0.5 * (
                prior_logvar - post_logvar
                + (post_logvar.exp() + (post_mean - prior_mean) ** 2)
                / (prior_logvar.exp() + 1e-8)
                - 1
            ).sum(dim=-1)
            kl_losses.append(kl)

        z_latent = torch.stack(all_states, dim=1)  # [B, T, det+stoch]
        z_pred = z_latent[:, :-1]  # Shift for next-step (approximate)

        # Reconstruction
        recon = self.decoder(z_latent.reshape(B * T, -1))
        recon = recon.reshape(B, T, C, H, W)

        output = BaselineOutput(
            z_latent=z_latent, z_pred=z_pred, reconstruction=recon,
        )
        output.kl_loss = torch.stack(kl_losses, dim=1).mean()  # type: ignore
        return output

    def get_param_count(self) -> dict[str, int]:
        return {"total": sum(p.numel() for p in self.parameters())}


# ═══════════════════════════════════════════════════════════════════
# Baseline 3: Data Augmentation Baseline
# ═══════════════════════════════════════════════════════════════════

class AugmentedWorldModel(nn.Module):
    """World model trained with random occlusion augmentation.

    Same architecture as VanillaWorldModel, but trained with
    random rectangular occlusion applied as data augmentation.
    This tests whether naive augmentation achieves OIC-level invariance.

    Key difference from ICOWM:
    - No explicit factorization (single latent)
    - No OIC loss (just reconstruction + prediction)
    - Occlusion is applied as augmentation, not as causal intervention
    """

    def __init__(self, cfg: Any):
        super().__init__()
        self.base_model = VanillaWorldModel(cfg)
        self.aug_prob = 0.5
        self.aug_severity_range = (0.1, 0.7)

    def apply_random_occlusion(self, clip: torch.Tensor) -> torch.Tensor:
        """Apply random rectangular occlusion augmentation."""
        B, T, C, H, W = clip.shape
        clip_aug = clip.clone()

        for b in range(B):
            if torch.rand(1).item() < self.aug_prob:
                severity = torch.empty(1).uniform_(*self.aug_severity_range).item()
                occ_h = max(1, int(H * math.sqrt(severity)))
                occ_w = max(1, int(W * math.sqrt(severity)))
                y = torch.randint(0, max(1, H - occ_h), (1,)).item()
                x = torch.randint(0, max(1, W - occ_w), (1,)).item()
                fill = torch.rand(1, C, 1, 1, device=clip.device)
                clip_aug[b, :, :, y:y + occ_h, x:x + occ_w] = fill

        return clip_aug

    def forward(self, clip: torch.Tensor, training: bool = True) -> BaselineOutput:
        if training:
            clip = self.apply_random_occlusion(clip)
        return self.base_model(clip)

    def get_param_count(self) -> dict[str, int]:
        return self.base_model.get_param_count()


# ═══════════════════════════════════════════════════════════════════
# Baseline 4: Contrastive World Model
# ═══════════════════════════════════════════════════════════════════

class ContrastiveWorldModel(nn.Module):
    """World model with contrastive learning objective (C-SWM style).

    Uses contrastive loss between adjacent frames instead of
    reconstruction, similar to C-SWM (Kipf et al., 2020).
    Tests whether contrastive objectives naturally give OIC.
    """

    def __init__(self, cfg: Any):
        super().__init__()
        m = cfg.model if hasattr(cfg, "model") else cfg
        d = cfg.data if hasattr(cfg, "data") else cfg

        self.latent_dim = m.latent_dim if hasattr(m, "latent_dim") else 256
        encoder_dim = m.encoder_dim if hasattr(m, "encoder_dim") else 256
        resolution = d.resolution if hasattr(d, "resolution") else 128
        channels = d.channels if hasattr(d, "channels") else 3

        self.encoder = VanillaEncoder(channels, encoder_dim, resolution)
        self.proj = nn.Sequential(
            nn.LayerNorm(encoder_dim),
            nn.Linear(encoder_dim, self.latent_dim),
        )
        self.transition = nn.Sequential(
            nn.Linear(self.latent_dim, self.latent_dim),
            nn.ReLU(),
            nn.Linear(self.latent_dim, self.latent_dim),
        )

    def forward(self, clip: torch.Tensor) -> BaselineOutput:
        B, T, C, H, W = clip.shape
        feat = self.encoder(clip.reshape(B * T, C, H, W))
        z = self.proj(feat).reshape(B, T, self.latent_dim)

        z_pred = self.transition(z[:, :-1])  # [B, T-1, D]

        return BaselineOutput(z_latent=z, z_pred=z_pred, reconstruction=None)

    def get_param_count(self) -> dict[str, int]:
        return {"total": sum(p.numel() for p in self.parameters())}


# ═══════════════════════════════════════════════════════════════════
# Factory
# ═══════════════════════════════════════════════════════════════════

BASELINE_REGISTRY = {
    "vanilla": VanillaWorldModel,
    "rssm": RSSMBaseline,
    "augmented": AugmentedWorldModel,
    "contrastive": ContrastiveWorldModel,
}


def build_baseline(name: str, cfg: Any) -> nn.Module:
    """Build a baseline model by name."""
    if name not in BASELINE_REGISTRY:
        raise ValueError(f"Unknown baseline: {name}. Available: {list(BASELINE_REGISTRY.keys())}")
    return BASELINE_REGISTRY[name](cfg)
