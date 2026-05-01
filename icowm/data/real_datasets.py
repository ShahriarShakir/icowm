"""Dataset loaders for real-world benchmarks.

Supports:
1. MOVi-C/D/E (Kubric multi-object video) — standard object-centric benchmark
2. CATER — compositional scene reasoning with object permanence
3. CLEVRER — collision + occlusion reasoning
4. Custom folder-based video datasets

All datasets return a standardized dict:
    clip:       [T, C, H, W]  float32 in [0,1]
    segm:       [T, 1, H, W]  int   object IDs (if available)
    depth:      [T, 1, H, W]  float (if available)
    metadata:   dict with dataset-specific info
"""

from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

try:
    from torchvision.io import read_video
    HAS_TORCHVISION_VIDEO = True
except ImportError:
    HAS_TORCHVISION_VIDEO = False


class MOViDataset(Dataset):
    """MOVi dataset from Google Kubric (pre-downloaded as TFRecords or PNG frames).

    Expected folder structure (after conversion from TFRecords):
        root/
            scene_000000/
                rgba_00000.png  ... rgba_00023.png
                segmentation_00000.png ...
                metadata.json
            scene_000001/
            ...

    Or as .npz files:
        root/
            scene_000000.npz   (keys: video, segmentation, metadata)
            ...

    Args:
        root:        Path to dataset root.
        split:       "train" | "validation" | "test".
        clip_length: Number of frames to sample.
        resolution:  Resize to this spatial resolution.
        variant:     "c" | "d" | "e" — MOVi complexity level.
    """

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        clip_length: int = 16,
        resolution: int = 128,
        variant: str = "c",
        max_clips: int | None = None,
    ) -> None:
        self.root = Path(root) / f"movi_{variant}" / split
        self.clip_length = clip_length
        self.resolution = resolution
        self.variant = variant

        if not self.root.exists():
            raise FileNotFoundError(
                f"MOVi-{variant.upper()} not found at {self.root}. "
                f"Run `python scripts/download_movi.py --variant {variant}` first."
            )

        # Discover scenes
        if list(self.root.glob("*.npz")):
            self.format = "npz"
            self.scenes = sorted(self.root.glob("*.npz"))
        else:
            self.format = "folder"
            self.scenes = sorted([
                d for d in self.root.iterdir()
                if d.is_dir() and (d / "rgba_00000.png").exists()
            ])

        if max_clips:
            self.scenes = self.scenes[:max_clips]

        if len(self.scenes) == 0:
            raise FileNotFoundError(f"No scenes found in {self.root}")

    def __len__(self) -> int:
        return len(self.scenes)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        if self.format == "npz":
            return self._load_npz(idx)
        return self._load_folder(idx)

    def _load_npz(self, idx: int) -> dict[str, Any]:
        data = np.load(self.scenes[idx], allow_pickle=True)
        video = data["video"]  # [T_full, H, W, C] uint8
        T_full = video.shape[0]

        # Sample clip
        if T_full > self.clip_length:
            start = random.randint(0, T_full - self.clip_length)
            video = video[start:start + self.clip_length]
        elif T_full < self.clip_length:
            # Pad by repeating last frame
            pad = self.clip_length - T_full
            video = np.concatenate([video, np.stack([video[-1]] * pad)], axis=0)

        # Convert to [T, C, H, W] float32
        clip = torch.from_numpy(video).permute(0, 3, 1, 2).float() / 255.0

        # Resize if needed
        if clip.shape[-1] != self.resolution or clip.shape[-2] != self.resolution:
            clip = torch.nn.functional.interpolate(
                clip, size=(self.resolution, self.resolution),
                mode="bilinear", align_corners=False,
            )

        result = {"clip": clip[:, :3], "id": idx}  # Drop alpha if RGBA

        if "segmentation" in data:
            segm = data["segmentation"]
            if T_full > self.clip_length:
                segm = segm[start:start + self.clip_length]
            segm = torch.from_numpy(segm).unsqueeze(1).float()
            if segm.shape[-1] != self.resolution:
                segm = torch.nn.functional.interpolate(
                    segm, size=(self.resolution, self.resolution),
                    mode="nearest",
                )
            result["segm"] = segm

        return result

    def _load_folder(self, idx: int) -> dict[str, Any]:
        from PIL import Image
        scene_dir = self.scenes[idx]
        frames = sorted(scene_dir.glob("rgba_*.png"))

        T_full = len(frames)
        if T_full > self.clip_length:
            start = random.randint(0, T_full - self.clip_length)
            frames = frames[start:start + self.clip_length]
        elif T_full < self.clip_length:
            frames = frames + [frames[-1]] * (self.clip_length - T_full)

        images = []
        for f in frames:
            img = Image.open(f).convert("RGB")
            img = img.resize((self.resolution, self.resolution), Image.BILINEAR)
            images.append(np.array(img))

        clip = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float() / 255.0
        return {"clip": clip, "id": idx}


class FolderVideoDataset(Dataset):
    """Generic video dataset from a folder of video files or frame folders.

    Expected structure:
        root/
            video_001/
                frame_000.png ... frame_N.png
            video_002/
            ...
    Or:
        root/
            video_001.mp4
            video_002.mp4
            ...
    """

    def __init__(
        self,
        root: str | Path,
        clip_length: int = 16,
        resolution: int = 128,
        frame_stride: int = 1,
        max_clips: int | None = None,
    ) -> None:
        self.root = Path(root)
        self.clip_length = clip_length
        self.resolution = resolution
        self.frame_stride = frame_stride

        # Discover videos
        video_exts = {".mp4", ".avi", ".mov", ".webm"}
        self.video_files = sorted([
            f for f in self.root.rglob("*")
            if f.suffix.lower() in video_exts
        ])

        self.frame_dirs = sorted([
            d for d in self.root.iterdir()
            if d.is_dir() and list(d.glob("*.png"))
        ])

        self.items = self.video_files or self.frame_dirs
        if max_clips:
            self.items = self.items[:max_clips]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        from PIL import Image
        item = self.items[idx]

        if item.is_dir():
            frames = sorted(item.glob("*.png"))[::self.frame_stride]
            T_full = len(frames)
            if T_full > self.clip_length:
                start = random.randint(0, T_full - self.clip_length)
                frames = frames[start:start + self.clip_length]
            images = []
            for f in frames[:self.clip_length]:
                img = Image.open(f).convert("RGB")
                img = img.resize((self.resolution, self.resolution), Image.BILINEAR)
                images.append(np.array(img))
            clip = np.stack(images)
        elif HAS_TORCHVISION_VIDEO:
            video, _, _ = read_video(str(item), pts_unit="sec")
            video = video[::self.frame_stride]
            T_full = video.shape[0]
            if T_full > self.clip_length:
                start = random.randint(0, T_full - self.clip_length)
                video = video[start:start + self.clip_length]
            clip = video[:self.clip_length].numpy()
        else:
            raise RuntimeError("torchvision video backend needed for video files")

        # Pad if needed
        while len(clip) < self.clip_length:
            clip = np.concatenate([clip, clip[-1:]], axis=0)

        clip = torch.from_numpy(clip).permute(0, 3, 1, 2).float() / 255.0
        if clip.shape[-1] != self.resolution:
            clip = torch.nn.functional.interpolate(
                clip, size=(self.resolution, self.resolution),
                mode="bilinear", align_corners=False,
            )

        return {"clip": clip, "id": idx}


class CATERDataset(Dataset):
    """CATER dataset — compositional scene reasoning with object permanence.

    This is ideal for OIC evaluation because CATER has:
    - Objects that get occluded behind cones (containment action)
    - Multiple object tracking with occlusion
    - Ground-truth object positions

    Expected structure:
        root/
            videos/
                CATER_new_000001.avi
                ...
            lists/
                train.txt
                val.txt
    """

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        clip_length: int = 16,
        resolution: int = 128,
        frame_stride: int = 2,
        max_clips: int | None = None,
    ) -> None:
        self.root = Path(root)
        self.clip_length = clip_length
        self.resolution = resolution
        self.frame_stride = frame_stride

        list_file = self.root / "lists" / f"{split}.txt"
        if list_file.exists():
            with open(list_file) as f:
                video_names = [line.strip().split()[0] for line in f if line.strip()]
            self.video_paths = [self.root / "videos" / f"{n}.avi" for n in video_names]
            self.video_paths = [p for p in self.video_paths if p.exists()]
        else:
            video_dir = self.root / "videos"
            self.video_paths = sorted(video_dir.glob("*.avi")) if video_dir.exists() else []

        if max_clips:
            self.video_paths = self.video_paths[:max_clips]

    def __len__(self) -> int:
        return len(self.video_paths)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        if not HAS_TORCHVISION_VIDEO:
            raise RuntimeError("torchvision video backend required for CATER")

        video, _, info = read_video(str(self.video_paths[idx]), pts_unit="sec")
        video = video[::self.frame_stride]

        T_full = video.shape[0]
        if T_full > self.clip_length:
            start = random.randint(0, T_full - self.clip_length)
            video = video[start:start + self.clip_length]

        clip = video[:self.clip_length].permute(0, 3, 1, 2).float() / 255.0
        while clip.shape[0] < self.clip_length:
            clip = torch.cat([clip, clip[-1:]], dim=0)

        if clip.shape[-1] != self.resolution:
            clip = torch.nn.functional.interpolate(
                clip, size=(self.resolution, self.resolution),
                mode="bilinear", align_corners=False,
            )

        return {"clip": clip, "id": idx}


# ── Factory ──────────────────────────────────────────────────────────

DATASET_REGISTRY = {
    "synthetic": "icowm.data.datasets.SyntheticVideoDataset",
    "movi": "MOViDataset",
    "folder": "FolderVideoDataset",
    "cater": "CATERDataset",
}


def build_real_dataloader(
    cfg: Any,
    split: str = "train",
) -> torch.utils.data.DataLoader:
    """Build a DataLoader for real-world datasets.

    Args:
        cfg: Config with cfg.data.dataset_type and cfg.data.dataset_root.
    """
    d = cfg.data
    dataset_type = d.get("dataset_type", "synthetic") if hasattr(d, "get") else "synthetic"
    dataset_root = d.get("dataset_root", None) if hasattr(d, "get") else None
    resolution = d.resolution if hasattr(d, "resolution") else 128
    clip_length = d.clip_length if hasattr(d, "clip_length") else 16
    batch_size = d.batch_size if hasattr(d, "batch_size") else 32

    max_clips = d.get("max_clips", None) if hasattr(d, "get") else None

    if dataset_type == "synthetic":
        from .datasets import SyntheticVideoDataset
        num_clips = 2000 if split == "train" else 200
        dataset = SyntheticVideoDataset(
            num_clips=num_clips,
            clip_length=clip_length,
            resolution=resolution,
            seed=42 if split == "train" else 1042,
        )
    elif dataset_type == "movi":
        variant = d.get("movi_variant", "c") if hasattr(d, "get") else "c"
        dataset = MOViDataset(
            root=dataset_root,
            split="train" if split == "train" else "validation",
            clip_length=clip_length,
            resolution=resolution,
            variant=variant,
            max_clips=max_clips,
        )
    elif dataset_type == "cater":
        dataset = CATERDataset(
            root=dataset_root,
            split=split,
            clip_length=clip_length,
            resolution=resolution,
            max_clips=max_clips,
        )
    elif dataset_type == "folder":
        dataset = FolderVideoDataset(
            root=Path(dataset_root) / split,
            clip_length=clip_length,
            resolution=resolution,
            max_clips=max_clips,
        )
    else:
        raise ValueError(f"Unknown dataset type: {dataset_type}")

    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=d.num_workers if hasattr(d, "num_workers") else 4,
        pin_memory=True,
        drop_last=True,
    )
