"""Lightweight key-value memory bank for persistent (amodal) latent states.

The memory bank stores z_amodal representations with timestamps and
optional confidence scores.  Retrieval is triggered when occlusion
severity is high (i.e., visibility is low), providing the dynamics
model with cached persistent representations from when the entity
was last clearly visible.

This module is optional and controlled via ``model.use_memory`` in config.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MemoryBank(nn.Module):
    """Key-value memory for amodal latent representations.

    Args:
        capacity: Maximum number of stored entries.
        key_dim: Dimension of keys and values (must match latent_dim).
        retrieval_threshold: Minimum similarity score for retrieval.
    """

    def __init__(
        self,
        capacity: int = 64,
        key_dim: int = 128,
        retrieval_threshold: float = 0.3,
    ) -> None:
        super().__init__()
        self.capacity = capacity
        self.key_dim = key_dim
        self.retrieval_threshold = retrieval_threshold

        # Learnable key/value projection
        self.key_proj = nn.Linear(key_dim, key_dim)
        self.value_proj = nn.Linear(key_dim, key_dim)
        self.query_proj = nn.Linear(key_dim, key_dim)

        # Stored memory (not learnable, updated dynamically)
        self.register_buffer("keys", torch.zeros(capacity, key_dim))
        self.register_buffer("values", torch.zeros(capacity, key_dim))
        self.register_buffer("timestamps", torch.zeros(capacity, dtype=torch.long))
        self.register_buffer("confidence", torch.zeros(capacity))
        self.register_buffer("write_ptr", torch.tensor(0, dtype=torch.long))
        self.register_buffer("num_stored", torch.tensor(0, dtype=torch.long))

    def write(
        self,
        z_amodal: torch.Tensor,
        visibility: torch.Tensor,
        timestep: int,
    ) -> None:
        """Write high-visibility amodal latents into memory.

        Only writes entries where visibility > retrieval_threshold.

        Args:
            z_amodal: ``[B, D]`` amodal latent for a single timestep.
            visibility: ``[B]`` visibility scores.
            timestep: Current time index.
        """
        # Select high-visibility entries
        mask = visibility > self.retrieval_threshold
        if not mask.any():
            return

        z_write = z_amodal[mask]  # [N, D]
        conf = visibility[mask]

        for i in range(z_write.shape[0]):
            ptr = self.write_ptr.item()
            self.keys[ptr] = self.key_proj(z_write[i].detach())
            self.values[ptr] = self.value_proj(z_write[i].detach())
            self.timestamps[ptr] = timestep
            self.confidence[ptr] = conf[i]
            self.write_ptr = (self.write_ptr + 1) % self.capacity
            self.num_stored = min(self.num_stored + 1, torch.tensor(self.capacity, device=self.num_stored.device))

    def read(self, query: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Retrieve from memory using attention over stored entries.

        Args:
            query: ``[B, D]`` query vectors.

        Returns:
            Tuple of :
            - ``retrieved``: ``[B, D]`` attention-weighted values
            - ``attn_weights``: ``[B, capacity]`` attention distribution
        """
        n = self.num_stored.item()
        if n == 0:
            return torch.zeros_like(query), torch.zeros(
                query.shape[0], self.capacity, device=query.device
            )

        q = self.query_proj(query)                 # [B, D]
        k = self.keys[:n]                           # [n, D]
        v = self.values[:n]                         # [n, D]

        # Scaled dot-product attention
        scores = torch.matmul(q, k.T) / (self.key_dim ** 0.5)  # [B, n]
        attn = F.softmax(scores, dim=-1)            # [B, n]
        retrieved = torch.matmul(attn, v)           # [B, D]

        # Pad attention weights to full capacity
        attn_full = torch.zeros(query.shape[0], self.capacity, device=query.device)
        attn_full[:, :n] = attn

        return retrieved, attn_full

    def reset(self) -> None:
        """Clear all stored entries."""
        self.keys.zero_()
        self.values.zero_()
        self.timestamps.zero_()
        self.confidence.zero_()
        self.write_ptr.fill_(0)
        self.num_stored.fill_(0)
