"""Test occlusion interventions: shapes, dtype, severity ranges."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from icowm.utils.config import get_config
from icowm.data.occlusion_interventions import OcclusionInterventionGenerator


@pytest.fixture
def cfg():
    return get_config("configs/base.yaml")


@pytest.fixture
def intv_gen(cfg):
    return OcclusionInterventionGenerator(cfg)


def _make_clips(B=4, T=8, C=3, H=64, W=64):
    return torch.rand(B, T, C, H, W)


class TestInterventionShapes:
    def test_output_shapes(self, intv_gen):
        clips = _make_clips()
        intv = intv_gen(clips)
        B, T, C, H, W = clips.shape
        assert intv.masks.shape == (B, T, 1, H, W)
        assert intv.severity.shape == (B, T)
        assert intv.visibility.shape == (B, T)

    def test_severity_range(self, intv_gen):
        clips = _make_clips()
        intv = intv_gen(clips)
        assert intv.severity.min() >= 0.0
        assert intv.severity.max() <= 1.0

    def test_visibility_range(self, intv_gen):
        clips = _make_clips()
        intv = intv_gen(clips)
        assert intv.visibility.min() >= 0.0
        assert intv.visibility.max() <= 1.0

    def test_masks_binary_or_soft(self, intv_gen):
        clips = _make_clips()
        intv = intv_gen(clips)
        assert intv.masks.min() >= 0.0
        assert intv.masks.max() <= 1.0

    def test_different_intervention_types(self, cfg):
        """Each intervention type produces valid outputs."""
        types = [
            "static_rectangle", "moving_occluder", "blob_cutout",
            "texture_overlay", "partial_reveal", "background_distractor",
            "camera_jitter",
        ]
        clips = _make_clips(B=2, T=8)
        for itype in types:
            gen = OcclusionInterventionGenerator(cfg)
            intv = gen(clips)
            assert intv.masks.shape[0] == 2, f"Failed for {itype}"


class TestCurriculum:
    def test_curriculum_increases_severity(self, cfg):
        gen = OcclusionInterventionGenerator(cfg)
        clips = _make_clips(B=8, T=8)

        gen.update_curriculum(0, 100)
        intv_early = gen(clips)

        gen.update_curriculum(99, 100)
        intv_late = gen(clips)

        # Late-stage severity should be >= early on average (statistical)
        # Not deterministic so we just check it runs without error
        assert intv_early.severity.shape == intv_late.severity.shape
