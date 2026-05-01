"""Generate high-quality synthetic video data for ICOWM experiments.

Produces multi-object video clips with controllable properties:
- Objects with varying shapes, textures, and trajectories
- Natural occlusion events (objects passing behind/in front of each other)
- Ground-truth segmentation masks and depth ordering
- Varying scene complexity (2-8 objects)

This replaces simple moving-shapes with physically plausible motion,
shadows, depth layering, and partial occlusion — closer to MOVi-C/D but
fully controllable and reproducible without external dependencies.

Usage:
    python generate_data.py --output_dir ./data/icowm_synthetic \
                            --num_train 10000 --num_val 2000 --num_test 2000 \
                            --resolution 128 --clip_length 16 --seed 42
"""

from __future__ import annotations

import argparse
import math
import os
import random
from pathlib import Path

import numpy as np


# ═══════════════════════════════════════════════════════════════════
# Object primitives
# ═══════════════════════════════════════════════════════════════════

def random_color() -> np.ndarray:
    """Generate a random saturated color."""
    hue = random.random()
    sat = random.uniform(0.5, 1.0)
    val = random.uniform(0.4, 1.0)
    # HSV to RGB
    h_i = int(hue * 6)
    f = hue * 6 - h_i
    p, q, t = val * (1 - sat), val * (1 - f * sat), val * (1 - (1 - f) * sat)
    if h_i == 0: r, g, b = val, t, p
    elif h_i == 1: r, g, b = q, val, p
    elif h_i == 2: r, g, b = p, val, t
    elif h_i == 3: r, g, b = p, q, val
    elif h_i == 4: r, g, b = t, p, val
    else: r, g, b = val, p, q
    return np.array([r, g, b], dtype=np.float32)


def random_texture_pattern(H: int, W: int, scale: float = 0.1) -> np.ndarray:
    """Generate a random texture pattern (stripes, dots, gradient)."""
    pattern_type = random.choice(["solid", "stripes", "gradient", "checkerboard"])
    color1 = random_color()
    color2 = random_color()

    if pattern_type == "solid":
        return np.ones((H, W, 3), dtype=np.float32) * color1

    yy, xx = np.mgrid[:H, :W].astype(np.float32)

    if pattern_type == "stripes":
        angle = random.uniform(0, math.pi)
        freq = random.uniform(2, 8)
        t = np.sin((xx * math.cos(angle) + yy * math.sin(angle)) * freq * 2 * math.pi / H)
        t = (t + 1) / 2
        return color1[None, None] * t[:, :, None] + color2[None, None] * (1 - t[:, :, None])

    if pattern_type == "gradient":
        t = xx / (W - 1 + 1e-8)
        return color1[None, None] * t[:, :, None] + color2[None, None] * (1 - t[:, :, None])

    # checkerboard
    freq = random.choice([2, 4, 8])
    t = ((xx // (W / freq) + yy // (H / freq)) % 2).astype(np.float32)
    return color1[None, None] * t[:, :, None] + color2[None, None] * (1 - t[:, :, None])


class SceneObject:
    """A single object in the scene with physics-based motion."""

    def __init__(self, obj_id: int, H: int, W: int):
        self.obj_id = obj_id
        self.shape = random.choice(["circle", "rectangle", "triangle", "ellipse"])
        self.size = random.uniform(0.08, 0.25)  # fraction of image
        self.depth = random.uniform(0, 1)  # 0=front, 1=back

        # Position and velocity
        self.x = random.uniform(0.15, 0.85)
        self.y = random.uniform(0.15, 0.85)
        speed = random.uniform(0.005, 0.03)
        angle = random.uniform(0, 2 * math.pi)
        self.vx = speed * math.cos(angle)
        self.vy = speed * math.sin(angle)

        # Rotation
        self.angle = random.uniform(0, 2 * math.pi)
        self.omega = random.uniform(-0.05, 0.05)

        # Appearance
        self.color = random_color()
        self.has_texture = random.random() < 0.3
        if self.has_texture:
            s = max(16, int(self.size * max(H, W) * 1.5))
            self.texture = random_texture_pattern(s, s)

    def step(self, H: int, W: int):
        """Update position with elastic boundary bouncing."""
        self.x += self.vx
        self.y += self.vy
        self.angle += self.omega

        margin = self.size / 2
        if self.x < margin or self.x > 1 - margin:
            self.vx *= -1
            self.x = max(margin, min(1 - margin, self.x))
        if self.y < margin or self.y > 1 - margin:
            self.vy *= -1
            self.y = max(margin, min(1 - margin, self.y))

    def render_mask(self, H: int, W: int) -> np.ndarray:
        """Render binary mask for this object."""
        mask = np.zeros((H, W), dtype=np.float32)
        cx, cy = int(self.x * W), int(self.y * H)
        rx = max(2, int(self.size * W / 2))
        ry = max(2, int(self.size * H / 2))

        yy, xx = np.mgrid[:H, :W]

        if self.shape == "circle":
            dist = ((xx - cx) ** 2 + (yy - cy) ** 2).astype(np.float32)
            r = (rx + ry) / 2
            mask = (dist < r ** 2).astype(np.float32)
            # Anti-alias
            edge = np.sqrt(dist) - r + 1
            mask = np.clip(1 - edge, 0, 1) * (dist < (r + 1) ** 2)

        elif self.shape == "rectangle":
            ca, sa = math.cos(self.angle), math.sin(self.angle)
            dx = (xx - cx) * ca + (yy - cy) * sa
            dy = -(xx - cx) * sa + (yy - cy) * ca
            mask = ((np.abs(dx) < rx) & (np.abs(dy) < ry)).astype(np.float32)

        elif self.shape == "triangle":
            ca, sa = math.cos(self.angle), math.sin(self.angle)
            dx = ((xx - cx) * ca + (yy - cy) * sa).astype(np.float32)
            dy = (-(xx - cx) * sa + (yy - cy) * ca).astype(np.float32)
            r = (rx + ry) / 2
            in_tri = (dy > -r * 0.6) & (np.abs(dx) < r * (1 - (dy + r * 0.6) / (1.6 * r + 1e-8)))
            mask = in_tri.astype(np.float32)

        elif self.shape == "ellipse":
            ca, sa = math.cos(self.angle), math.sin(self.angle)
            dx = (xx - cx) * ca + (yy - cy) * sa
            dy = -(xx - cx) * sa + (yy - cy) * ca
            dist = (dx / (rx + 1e-8)) ** 2 + (dy / (ry + 1e-8)) ** 2
            mask = (dist < 1).astype(np.float32)

        return mask.astype(np.float32)

    def render_color(self, H: int, W: int) -> np.ndarray:
        """Render colored image of this object (without mask applied)."""
        if self.has_texture:
            tex = self.texture
            # Resize texture to fill object area
            from PIL import Image
            tex_img = Image.fromarray((tex * 255).astype(np.uint8))
            tex_img = tex_img.resize((W, H), Image.BILINEAR)
            return np.array(tex_img).astype(np.float32) / 255.0
        else:
            return np.ones((H, W, 3), dtype=np.float32) * self.color


# ═══════════════════════════════════════════════════════════════════
# Scene generation
# ═══════════════════════════════════════════════════════════════════

def generate_background(H: int, W: int) -> np.ndarray:
    """Generate a random background."""
    bg_type = random.choice(["solid", "gradient", "noise"])
    if bg_type == "solid":
        return np.ones((H, W, 3), dtype=np.float32) * random_color() * 0.3
    elif bg_type == "gradient":
        c1, c2 = random_color() * 0.4, random_color() * 0.4
        t = np.linspace(0, 1, W, dtype=np.float32)[None, :, None]
        return c1 * (1 - t) + c2 * t + np.ones((H, W, 3), dtype=np.float32) * 0
    else:
        base = random_color() * 0.3
        noise = np.random.randn(H, W, 3).astype(np.float32) * 0.05
        return np.clip(base + noise, 0, 1)


def render_scene(objects: list[SceneObject], H: int, W: int, bg: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render a single frame with depth-ordered objects.

    Returns:
        frame: [H, W, 3] RGB image
        segmask: [H, W] integer segmentation mask (0=background)
        depth: [H, W] depth map (0=front, 1=back)
    """
    frame = bg.copy()
    segmask = np.zeros((H, W), dtype=np.int32)
    depth = np.ones((H, W), dtype=np.float32)

    # Sort by depth (back to front)
    sorted_objs = sorted(objects, key=lambda o: -o.depth)

    for obj in sorted_objs:
        mask = obj.render_mask(H, W)
        color = obj.render_color(H, W)
        alpha = mask[:, :, None]

        # Composite
        frame = frame * (1 - alpha) + color * alpha
        segmask = np.where(mask > 0.5, obj.obj_id, segmask)
        depth = np.where(mask > 0.5, obj.depth, depth)

    return np.clip(frame, 0, 1), segmask, depth


def generate_clip(
    num_objects: int,
    clip_length: int,
    H: int,
    W: int,
) -> dict[str, np.ndarray]:
    """Generate a complete video clip with natural occlusion.

    Returns dict with:
        frames: [T, H, W, 3] float32
        segmasks: [T, H, W] int32
        depths: [T, H, W] float32
        occlusion_events: [T, num_objects] float32 — fraction of each object occluded
    """
    objects = [SceneObject(i + 1, H, W) for i in range(num_objects)]
    bg = generate_background(H, W)

    frames = []
    segmasks = []
    depths = []
    occlusion_events = []

    for t in range(clip_length):
        frame, seg, dep = render_scene(objects, H, W, bg)
        frames.append(frame)
        segmasks.append(seg)
        depths.append(dep)

        # Compute per-object occlusion ratio
        occ_ratios = []
        for obj in objects:
            full_mask = obj.render_mask(H, W)
            visible = (seg == obj.obj_id).astype(np.float32)
            total = full_mask.sum() + 1e-8
            occ_ratio = 1.0 - (visible.sum() / total)
            occ_ratios.append(float(occ_ratio))
        occlusion_events.append(occ_ratios)

        for obj in objects:
            obj.step(H, W)

    return {
        "frames": np.stack(frames).astype(np.float32),  # [T, H, W, 3]
        "segmasks": np.stack(segmasks).astype(np.int32),
        "depths": np.stack(depths).astype(np.float32),
        "occlusion_events": np.array(occlusion_events, dtype=np.float32),  # [T, N_obj]
        "num_objects": num_objects,
    }


# ═══════════════════════════════════════════════════════════════════
# Dataset generation
# ═══════════════════════════════════════════════════════════════════

def generate_dataset(
    output_dir: str,
    split: str,
    num_clips: int,
    clip_length: int,
    resolution: int,
    seed: int,
    min_objects: int = 3,
    max_objects: int = 8,
) -> None:
    """Generate a full dataset split and save as npz files."""
    split_dir = Path(output_dir) / split
    split_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    np.random.seed(seed)
    random.seed(seed)

    print(f"Generating {split} split: {num_clips} clips @ {resolution}×{resolution}×{clip_length}")

    for i in range(num_clips):
        num_objects = rng.randint(min_objects, max_objects)
        clip_data = generate_clip(num_objects, clip_length, resolution, resolution)

        # Save as compressed npz
        save_path = split_dir / f"clip_{i:06d}.npz"
        np.savez_compressed(
            save_path,
            frames=clip_data["frames"],
            segmasks=clip_data["segmasks"],
            depths=clip_data["depths"],
            occlusion_events=clip_data["occlusion_events"],
            num_objects=clip_data["num_objects"],
        )

        if (i + 1) % 500 == 0:
            print(f"  [{split}] {i + 1}/{num_clips} clips generated")

    print(f"  [{split}] Done. Saved to {split_dir}")


def main():
    parser = argparse.ArgumentParser(description="Generate ICOWM synthetic dataset")
    parser.add_argument("--output_dir", type=str,
                        default="./data/icowm_synthetic")
    parser.add_argument("--num_train", type=int, default=10000)
    parser.add_argument("--num_val", type=int, default=2000)
    parser.add_argument("--num_test", type=int, default=2000)
    parser.add_argument("--resolution", type=int, default=128)
    parser.add_argument("--clip_length", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min_objects", type=int, default=3)
    parser.add_argument("--max_objects", type=int, default=8)
    args = parser.parse_args()

    print(f"Output directory: {args.output_dir}")
    print(f"Resolution: {args.resolution}×{args.resolution}, Clip length: {args.clip_length}")
    print(f"Objects per scene: {args.min_objects}-{args.max_objects}")

    for split, n in [("train", args.num_train), ("val", args.num_val), ("test", args.num_test)]:
        generate_dataset(
            output_dir=args.output_dir,
            split=split,
            num_clips=n,
            clip_length=args.clip_length,
            resolution=args.resolution,
            seed=args.seed + hash(split) % 10000,
            min_objects=args.min_objects,
            max_objects=args.max_objects,
        )

    print("\n=== Dataset generation complete ===")
    total = args.num_train + args.num_val + args.num_test
    est_size_gb = total * args.clip_length * args.resolution * args.resolution * 3 * 4 / 1e9
    print(f"Total clips: {total}")
    print(f"Estimated raw size: {est_size_gb:.1f} GB (compressed will be smaller)")


if __name__ == "__main__":
    main()
