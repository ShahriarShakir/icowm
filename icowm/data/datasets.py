"""Synthetic video dataset for ICOWM development and debugging.

Generates procedural video clips with:
- Moving shapes (circles, rectangles) on backgrounds
- Deterministic from seed for reproducibility
- Known object persistence properties (ground truth for OIC)

This is the primary development dataset.  Real-world datasets
(MOT, DAVIS, Kinetics) are future extensions.
"""

from __future__ import annotations

import math
import random
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset


class SyntheticVideoDataset(Dataset):
    """Procedurally generated video clips with moving shapes.

    Each clip contains 1-3 objects (colored circles/rectangles) moving
    on a random background.  The dataset is deterministic per seed.

    Args:
        num_clips: Number of clips in the dataset.
        clip_length: Number of frames per clip.
        resolution: Spatial resolution (square).
        channels: Number of channels (3 for RGB).
        num_objects: Number of moving objects per clip.
        seed: Random seed for reproducibility.
    """

    def __init__(
        self,
        num_clips: int = 1000,
        clip_length: int = 16,
        resolution: int = 64,
        channels: int = 3,
        num_objects: int = 2,
        seed: int = 42,
    ) -> None:
        self.num_clips = num_clips
        self.clip_length = clip_length
        self.resolution = resolution
        self.channels = channels
        self.num_objects = num_objects
        self.seed = seed

        # Pre-compute clip parameters for determinism
        rng = np.random.RandomState(seed)
        self._clip_seeds = rng.randint(0, 2**31, size=num_clips)

    def __len__(self) -> int:
        return self.num_clips

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Generate a single video clip.

        Returns:
            Dictionary with:
            - ``clip``: ``[T, C, H, W]`` video tensor in [0, 1].
            - ``id``: clip index.
        """
        rng = np.random.RandomState(self._clip_seeds[idx])
        H = W = self.resolution
        T = self.clip_length
        C = self.channels

        # Random background color
        bg = rng.uniform(0.0, 0.3, size=(1, C, 1, 1))
        clip = np.broadcast_to(bg, (T, C, H, W)).copy()

        # Generate objects
        for _ in range(self.num_objects):
            # Random object properties
            color = rng.uniform(0.4, 1.0, size=(C,))
            radius = rng.randint(3, max(4, H // 4))
            shape_type = rng.choice(["circle", "rectangle"])

            # Random motion: starting position + velocity
            cx = rng.uniform(radius, W - radius)
            cy = rng.uniform(radius, H - radius)
            vx = rng.uniform(-2.0, 2.0)
            vy = rng.uniform(-2.0, 2.0)

            for t in range(T):
                # Update position with bouncing
                cx_t = cx + vx * t
                cy_t = cy + vy * t

                # Bounce off walls
                cx_t = abs(cx_t) % (2 * (W - radius))
                if cx_t > (W - radius):
                    cx_t = 2 * (W - radius) - cx_t
                cy_t = abs(cy_t) % (2 * (H - radius))
                if cy_t > (H - radius):
                    cy_t = 2 * (H - radius) - cy_t

                # Draw shape
                yy, xx = np.mgrid[:H, :W]
                if shape_type == "circle":
                    mask = ((xx - cx_t) ** 2 + (yy - cy_t) ** 2) < radius ** 2
                else:
                    mask = (
                        (abs(xx - cx_t) < radius)
                        & (abs(yy - cy_t) < radius)
                    )

                for c in range(C):
                    clip[t, c][mask] = color[c]

        clip = np.clip(clip, 0.0, 1.0).astype(np.float32)
        return {
            "clip": torch.from_numpy(clip),  # [T, C, H, W]
            "id": idx,
        }


class NpzVideoDataset(Dataset):
    """Dataset loading pre-generated video clips from npz files.

    Each npz file contains:
        frames: [T, H, W, 3] float32 (0-1)
        segmasks: [T, H, W] int32
        depths: [T, H, W] float32
        occlusion_events: [T, num_objects] float32
        num_objects: int

    Args:
        data_dir: Directory containing clip_*.npz files.
        clip_length: Number of frames to use (truncate if longer).
        resolution: Target resolution (resize if needed).
    """

    def __init__(
        self,
        data_dir: str,
        clip_length: int = 16,
        resolution: int = 128,
    ) -> None:
        from pathlib import Path
        self.data_dir = Path(data_dir)
        self.clip_length = clip_length
        self.resolution = resolution
        self.files = sorted(self.data_dir.glob("clip_*.npz"))
        if len(self.files) == 0:
            raise FileNotFoundError(f"No clip_*.npz files found in {data_dir}")
        print(f"NpzVideoDataset: {len(self.files)} clips from {data_dir}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        data = np.load(self.files[idx])
        frames = data["frames"]  # [T, H, W, 3]
        T_orig, H_orig, W_orig, C = frames.shape

        # Truncate or pad to clip_length
        T = self.clip_length
        if T_orig >= T:
            frames = frames[:T]
        else:
            pad = np.zeros((T - T_orig, H_orig, W_orig, C), dtype=np.float32)
            frames = np.concatenate([frames, pad], axis=0)

        # Resize if needed
        if H_orig != self.resolution or W_orig != self.resolution:
            from PIL import Image
            resized = []
            for t in range(T):
                img = Image.fromarray((frames[t] * 255).astype(np.uint8))
                img = img.resize((self.resolution, self.resolution), Image.BILINEAR)
                resized.append(np.array(img).astype(np.float32) / 255.0)
            frames = np.stack(resized)

        # Convert to [T, C, H, W]
        frames = frames.transpose(0, 3, 1, 2)
        clip = torch.from_numpy(frames.astype(np.float32))

        result = {"clip": clip, "id": idx}

        # Load optional metadata
        if "occlusion_events" in data:
            occ = data["occlusion_events"][:T] if data["occlusion_events"].shape[0] >= T else data["occlusion_events"]
            # Pad to max_objects=8 so all clips have same shape for batching
            max_obj = 8
            if occ.shape[-1] < max_obj:
                pad_width = [(0, 0)] * (occ.ndim - 1) + [(0, max_obj - occ.shape[-1])]
                occ = np.pad(occ, pad_width, mode="constant", constant_values=0.0)
            result["occlusion_events"] = torch.from_numpy(occ[:, :max_obj].astype(np.float32))
        if "segmasks" in data:
            seg = data["segmasks"][:T] if data["segmasks"].shape[0] >= T else data["segmasks"]
            result["segmasks"] = torch.from_numpy(seg.astype(np.int64))

        return result


def build_dataloader(
    cfg: Any,
    split: str = "train",
) -> torch.utils.data.DataLoader:
    """Build a DataLoader from config.

    Supports:
    - ``dataset: "synthetic"`` — procedural generation (default)
    - ``dataset: "npz"`` — pre-generated npz files
    - Any string with a path — treated as npz directory

    Args:
        cfg: Configuration object.
        split: ``"train"`` or ``"val"`` or ``"test"``.

    Returns:
        PyTorch DataLoader.
    """
    d = cfg.data
    dataset_type = getattr(d, "dataset", "synthetic")
    data_dir = getattr(d, "data_dir", None)

    if dataset_type == "synthetic" or (dataset_type is None and data_dir is None):
        num_clips = 2000 if split == "train" else 200
        dataset = SyntheticVideoDataset(
            num_clips=num_clips,
            clip_length=d.clip_length,
            resolution=d.resolution,
            channels=d.channels,
            seed=cfg.seed if split == "train" else cfg.seed + 1000,
        )
    else:
        # NpzVideoDataset — look for data_dir/split/
        if data_dir is None:
            raise ValueError("data_dir must be set when using non-synthetic dataset")
        import os
        split_dir = os.path.join(data_dir, split)
        if not os.path.isdir(split_dir):
            # Fallback: use data_dir directly
            split_dir = data_dir
        dataset = NpzVideoDataset(
            data_dir=split_dir,
            clip_length=d.clip_length,
            resolution=d.resolution,
        )

    return torch.utils.data.DataLoader(
        dataset,
        batch_size=d.batch_size,
        shuffle=(split == "train"),
        num_workers=d.num_workers,
        pin_memory=d.pin_memory,
        drop_last=True,
    )
