"""Test rollout consistency — dynamics predict coherent futures."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from icowm.utils.config import get_config
from icowm.models.icowm_model import ICOWM
from icowm.eval.metrics_core import (
    oic_score,
    hidden_state_drift,
    reappearance_consistency,
    compute_all_metrics,
)
from icowm.eval.metrics_rollout import (
    severity_binned_evaluation,
    rollout_accuracy,
    aggregate_epoch_metrics,
)


@pytest.fixture
def cfg():
    return get_config("configs/base.yaml")


class TestOICScore:
    def test_perfect(self):
        z = torch.randn(4, 8, 128)
        sev = torch.rand(4, 8)
        result = oic_score(z, z, sev)
        assert result["oic_score"] > 0.99

    def test_random(self):
        z1 = torch.randn(4, 8, 128)
        z2 = torch.randn(4, 8, 128)
        sev = torch.rand(4, 8)
        result = oic_score(z1, z2, sev)
        assert -1.0 <= result["oic_score"] <= 1.0


class TestHiddenStateDrift:
    def test_no_occlusion(self):
        z = torch.randn(4, 8, 128)
        vis = torch.ones(4, 8)
        result = hidden_state_drift(z, vis)
        assert result["num_segments"] == 0

    def test_with_occlusion(self):
        z = torch.randn(4, 8, 128)
        vis = torch.ones(4, 8)
        vis[:, 2:6] = 0.1
        result = hidden_state_drift(z, vis)
        assert result["num_segments"] > 0


class TestSeverityBins:
    def test_bin_count(self):
        z1 = torch.randn(10, 8, 128)
        z2 = torch.randn(10, 8, 128)
        sev = torch.rand(10, 8)
        result = severity_binned_evaluation(z1, z2, sev, n_bins=5)
        assert len(result["bin_centroids"]) == 5
        assert len(result["bin_oic_scores"]) == 5


class TestRolloutAccuracy:
    def test_horizons(self):
        pred = torch.randn(4, 12, 128)
        gt = torch.randn(4, 12, 128)
        result = rollout_accuracy(pred, gt, horizons=[1, 3, 5])
        assert "rollout_cos@1" in result
        assert "rollout_mse@3" in result

    def test_horizon_beyond_T(self):
        pred = torch.randn(4, 5, 128)
        gt = torch.randn(4, 5, 128)
        result = rollout_accuracy(pred, gt, horizons=[1, 3, 10])
        assert "rollout_cos@10" not in result  # 10 >= T=5


class TestAggregation:
    def test_aggregate(self):
        batches = [
            {"oic_score": 0.8, "drift_mean": 0.1},
            {"oic_score": 0.9, "drift_mean": 0.2},
        ]
        agg = aggregate_epoch_metrics(batches)
        assert abs(agg["oic_score"] - 0.85) < 1e-6
        assert abs(agg["drift_mean"] - 0.15) < 1e-6

    def test_empty(self):
        assert aggregate_epoch_metrics([]) == {}


class TestComputeAllMetrics:
    def test_all_keys(self):
        B, T, D = 4, 8, 128
        metrics = compute_all_metrics(
            z_amodal_clean=torch.randn(B, T, D),
            z_amodal_intervened=torch.randn(B, T, D),
            z_vis_clean=torch.randn(B, T, D),
            z_vis_intervened=torch.randn(B, T, D),
            severity=torch.rand(B, T),
            visibility=torch.rand(B, T),
        )
        assert "oic_score" in metrics
        assert "drift_mean" in metrics
        assert "z_amodal_var" in metrics
