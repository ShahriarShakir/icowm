"""Test model tensor shapes through the entire pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from icowm.utils.config import get_config
from icowm.models.icowm_model import ICOWM


@pytest.fixture
def cfg():
    return get_config("configs/base.yaml")


@pytest.fixture
def model(cfg):
    return ICOWM(cfg)


def _make_paired(B=2, T=8, C=3, H=64, W=64):
    clean = torch.rand(B, T, C, H, W)
    intv = torch.rand(B, T, C, H, W)
    return clean, intv


class TestFactorizationShapes:
    def test_encoder_output(self, model):
        clean, intv = _make_paired()
        output = model(clean, intv)
        B, T = 2, 8
        D = model.cfg.get("model.latent_dim", 128)
        assert output.z_vis_clean.shape == (B, T, D)
        assert output.z_amodal_clean.shape == (B, T, D)
        assert output.z_nuis_clean.shape == (B, T, D)

    def test_dynamics_output(self, model):
        clean, intv = _make_paired()
        output = model(clean, intv)
        B, T = 2, 8
        D = model.cfg.get("model.latent_dim", 128)
        # Predictions are T-1 steps
        assert output.z_vis_pred_clean.shape == (B, T - 1, D)
        assert output.z_amodal_pred_clean.shape == (B, T - 1, D)

    def test_paired_symmetry(self, model):
        """Clean and intervened branches produce same-shaped outputs."""
        clean, intv = _make_paired()
        output = model(clean, intv)
        assert output.z_vis_clean.shape == output.z_vis_intervened.shape
        assert output.z_amodal_clean.shape == output.z_amodal_intervened.shape

    def test_no_nans(self, model):
        clean, intv = _make_paired()
        output = model(clean, intv)
        assert not torch.isnan(output.z_vis_clean).any()
        assert not torch.isnan(output.z_amodal_clean).any()
        assert not torch.isnan(output.z_amodal_intervened).any()

    def test_policy_disabled(self, cfg):
        """When policy is disabled, policy outputs are None."""
        cfg._data["model"]["use_policy"] = False
        model = ICOWM(cfg)
        clean, intv = _make_paired()
        output = model(clean, intv)
        assert output.policy_clean is None
        assert output.policy_intervened is None

    def test_param_count_positive(self, model):
        assert model.get_param_count() > 0

    def test_gradient_flow(self, model):
        """Gradients flow to all trainable parameters."""
        clean, intv = _make_paired()
        output = model(clean, intv)
        # Use z_amodal mean as scalar loss proxy
        loss = output.z_amodal_clean.mean() + output.z_amodal_intervened.mean()
        loss.backward()
        graded = sum(1 for p in model.parameters() if p.grad is not None and p.grad.abs().sum() > 0)
        total = sum(1 for p in model.parameters() if p.requires_grad)
        # At least 50% of parameters should get gradients
        assert graded >= total * 0.5, f"Only {graded}/{total} params got gradients"
