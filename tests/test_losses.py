"""Test all loss functions for shape correctness and finite values."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from icowm.utils.config import get_config
from icowm.models.icowm_model import ICOWM, ICOWMPairedOutput
from icowm.losses.total_loss import compute_total_loss
from icowm.losses.predictive_loss import predictive_loss
from icowm.losses.oic_loss import oic_loss
from icowm.losses.reappearance_loss import reappearance_loss
from icowm.losses.disentangle_loss import disentangle_loss, nuisance_decorrelation_loss
from icowm.losses.planning_consistency_loss import planning_consistency_loss


@pytest.fixture
def cfg():
    return get_config("configs/base.yaml")


def _make_latents(B=4, T=8, D=128):
    return torch.randn(B, T, D, requires_grad=True)


def _make_pred(B=4, T=7, D=128):
    return torch.randn(B, T, D, requires_grad=True)


class TestPredictiveLoss:
    def test_shape(self):
        pred = _make_pred()
        gt = _make_latents()[:, 1:, :]  # T-1
        loss = predictive_loss(pred, gt)
        assert loss.shape == ()
        assert loss.isfinite()

    def test_zero_when_identical(self):
        z = torch.randn(4, 7, 128)
        loss = predictive_loss(z, z)
        assert loss.item() < 1e-5


class TestOICLoss:
    def test_finite(self):
        z_c = _make_latents()
        z_i = _make_latents()
        sev = torch.rand(4, 8)
        loss, stats = oic_loss(z_c, z_i, sev)
        assert loss.isfinite()
        assert "oic_cos_sim" in stats

    def test_zero_severity(self):
        z = _make_latents()
        sev = torch.zeros(4, 8)
        loss, stats = oic_loss(z, z.detach(), sev)
        assert loss.isfinite()


class TestReappearanceLoss:
    def test_no_events(self):
        z_c = _make_latents()
        z_i = _make_latents()
        vis = torch.ones(4, 8)  # Fully visible → no reappearance
        loss = reappearance_loss(z_c, z_i, vis)
        assert loss.item() == 0.0

    def test_with_occlusion(self):
        z_c = _make_latents()
        z_i = _make_latents()
        vis = torch.ones(4, 8)
        vis[:, 2:5] = 0.1  # Create occlusion window
        loss = reappearance_loss(z_c, z_i, vis)
        assert loss.isfinite()


class TestDisentangleLoss:
    def test_finite(self):
        z_vis_c = _make_latents()
        z_vis_i = _make_latents()
        sev = torch.rand(4, 8)
        loss = disentangle_loss(z_vis_c, z_vis_i, sev)
        assert loss.isfinite()

    def test_nuisance_decorr(self):
        z_amodal = _make_latents()
        z_nuis = _make_latents()
        loss = nuisance_decorrelation_loss(z_amodal, z_nuis)
        assert loss.isfinite()


class TestPlanningConsistencyLoss:
    def test_value_mode(self):
        p_c = torch.randn(4, 8, 1)
        p_i = torch.randn(4, 8, 1)
        loss = planning_consistency_loss(p_c, p_i, mode="value")
        assert loss.isfinite()

    def test_none_inputs(self):
        loss = planning_consistency_loss(None, None)
        assert loss.item() == 0.0


class TestTotalLoss:
    def test_total_loss_integration(self, cfg):
        model = ICOWM(cfg)
        clean = torch.rand(2, 8, 3, 64, 64)
        intv = torch.rand(2, 8, 3, 64, 64)
        output = model(clean, intv)
        sev = torch.rand(2, 8)
        vis = torch.rand(2, 8)
        total, loss_dict = compute_total_loss(output, sev, vis, cfg)
        assert total.isfinite()
        assert len(loss_dict) >= 4
        # Backward should work
        total.backward()
