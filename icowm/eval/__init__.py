"""Evaluation package for ICOWM."""

from .metrics_core import (
    oic_score,
    hidden_state_drift,
    reappearance_consistency,
    counterfactual_planning_consistency,
    compute_all_metrics,
)
from .metrics_rollout import (
    severity_binned_evaluation,
    rollout_accuracy,
    multi_step_rollout,
    aggregate_epoch_metrics,
)
from .eval_protocol import (
    evaluate_model,
    run_evaluation_protocol,
    export_metrics_csv,
    export_metrics_json,
)

__all__ = [
    "oic_score",
    "hidden_state_drift",
    "reappearance_consistency",
    "counterfactual_planning_consistency",
    "compute_all_metrics",
    "severity_binned_evaluation",
    "rollout_accuracy",
    "multi_step_rollout",
    "aggregate_epoch_metrics",
    "evaluate_model",
    "run_evaluation_protocol",
    "export_metrics_csv",
    "export_metrics_json",
]
