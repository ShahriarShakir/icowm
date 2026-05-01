"""Total loss combiner: aggregates all ICOWM losses with configurable weights.

Dispatches to individual loss modules and returns a combined scalar loss
plus a detailed breakdown dictionary for logging.
"""

from __future__ import annotations

from typing import Any

import torch

from ..models.icowm_model import ICOWMPairedOutput
from .disentangle_loss import disentangle_loss, nuisance_decorrelation_loss
from .oic_loss import oic_loss
from .planning_consistency_loss import planning_consistency_loss
from .predictive_loss import predictive_loss
from .reappearance_loss import reappearance_loss


def compute_total_loss(
    paired_output: ICOWMPairedOutput,
    severity: torch.Tensor,
    visibility: torch.Tensor,
    cfg: Any,
    clean_frames: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute all losses and return weighted total.

    Args:
        paired_output: ``ICOWMPairedOutput`` with clean/intervened.
        severity:      ``[B, T]`` occlusion severity.
        visibility:    ``[B, T]`` visibility ratio.
        cfg:           Config object with ``cfg.losses.*`` weights.
        clean_frames:  ``[B, T, C, H, W]`` clean frames for reconstruction loss.

    Returns:
        Tuple of:
        - ``total_loss``: Scalar loss for backprop.
        - ``loss_dict``: Detailed breakdown for logging.
    """
    lc = cfg.losses
    clean = paired_output.clean
    intervened = paired_output.intervened
    device = clean.latent.z_amodal.device

    loss_dict: dict[str, Any] = {}
    total = torch.tensor(0.0, device=device, requires_grad=True)

    # 1) Predictive loss (on clean signal)
    if lc.lambda_pred > 0:
        z_target = clean.latent.z_amodal[:, 1:]  # [B, T-1, D]
        pred = predictive_loss(
            clean.dynamics.z_amodal_next, z_target,
            mode=lc.pred_mode,
        )
        total = total + lc.lambda_pred * pred["loss_pred"]
        loss_dict.update(pred)

        # Also add visible channel predictive loss
        z_vis_target = clean.latent.z_vis[:, 1:]
        pred_vis = predictive_loss(
            clean.dynamics.z_vis_next, z_vis_target,
            mode=lc.pred_mode,
        )
        total = total + lc.lambda_pred * pred_vis["loss_pred"]
        loss_dict["loss_pred_vis"] = pred_vis["loss_pred"]

        # Full-latent prediction MSE for apples-to-apples reporting against baselines.
        # This is *not* added to the loss; it is a logging-only metric so that the
        # paper can report ICOWM's prediction error on the full concatenated latent
        # in addition to the amodal-only and visible-only channels separately.
        with torch.no_grad():
            z_full_pred = torch.cat(
                [clean.dynamics.z_amodal_next, clean.dynamics.z_vis_next], dim=-1
            )
            z_full_target = torch.cat(
                [clean.latent.z_amodal[:, 1:], clean.latent.z_vis[:, 1:]], dim=-1
            )
            loss_dict["pred_mse_full_latent"] = torch.nn.functional.mse_loss(
                z_full_pred, z_full_target
            )

    # 2) OIC loss (main novelty)
    if lc.lambda_oic > 0:
        oic = oic_loss(
            clean.latent.z_amodal,
            intervened.latent.z_amodal,
            severity,
            mode=lc.oic_mode,
        )
        total = total + lc.lambda_oic * oic["loss_oic"]
        loss_dict.update(oic)

    # 3) Visible-channel sensitivity loss
    if lc.lambda_vis > 0:
        vis = disentangle_loss(
            clean.latent.z_vis,
            intervened.latent.z_vis,
            severity,
        )
        total = total + lc.lambda_vis * vis["loss_vis"]
        loss_dict.update(vis)

    # 4) Reappearance recovery loss
    if lc.lambda_reapp > 0:
        reapp = reappearance_loss(
            clean.latent.z_amodal,
            intervened.latent.z_amodal,
            visibility,
        )
        total = total + lc.lambda_reapp * reapp["loss_reapp"]
        loss_dict.update(reapp)

    # 5) Nuisance decorrelation loss (if nuisance channel exists)
    if lc.lambda_nuis > 0 and clean.latent.z_nuis is not None:
        nuis = nuisance_decorrelation_loss(
            clean.latent.z_amodal,
            clean.latent.z_nuis,
        )
        total = total + lc.lambda_nuis * nuis["loss_nuis"]
        loss_dict.update(nuis)

    # 6) Planning consistency loss (if policy head exists)
    if lc.lambda_plan > 0 and clean.policy_out is not None:
        plan_mode = cfg.model.policy_head.mode if hasattr(cfg.model, 'policy_head') else "value"
        plan = planning_consistency_loss(
            clean.policy_out,
            intervened.policy_out,
            mode=plan_mode,
        )
        total = total + lc.lambda_plan * plan["loss_plan"]
        loss_dict.update(plan)

    # 7) Reconstruction loss (if decoder enabled)
    lambda_recon = getattr(lc, "lambda_recon", 0.0)
    if lambda_recon > 0 and clean.reconstruction is not None:
        recon_loss = torch.nn.functional.mse_loss(
            clean.reconstruction, clean_frames,
        ) if clean_frames is not None else torch.tensor(0.0, device=device)
        total = total + lambda_recon * recon_loss
        loss_dict["loss_recon"] = recon_loss

    loss_dict["total_loss"] = total
    return total, loss_dict
