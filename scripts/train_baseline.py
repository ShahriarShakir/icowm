"""Train a single baseline model.

Usage:
    python train_baseline.py --config configs/train_full.yaml \
                             --baseline vanilla \
                             --output_dir ./outputs/baselines/vanilla
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from icowm.utils.config import get_config
from icowm.utils.seed import seed_everything
from icowm.utils.device import get_device
from icowm.data.datasets import build_dataloader
from icowm.data.occlusion_interventions import OcclusionInterventionGenerator
from icowm.baselines import build_baseline, BaselineOutput
from icowm.train.optim import build_optimizer, build_scheduler
from icowm.train.checkpointing import save_checkpoint, load_checkpoint, find_latest_checkpoint


def train_baseline(args):
    cfg = get_config(args.config)
    if getattr(args, "seed", None) is not None:
        cfg.set("seed", args.seed)
    seed_everything(cfg.seed)
    device = get_device()
    print(f"Training baseline: {args.baseline}")
    print(f"Device: {device}")

    # Override output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)

    # Build model
    model = build_baseline(args.baseline, cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}")

    # Build data + optimizer
    train_loader = build_dataloader(cfg, split="train")
    val_loader = build_dataloader(cfg, split="val")
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg, len(train_loader))
    use_amp = cfg.training.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # Intervention generator for evaluation
    intervention_gen = OcclusionInterventionGenerator(cfg=cfg)

    # Resumption
    start_epoch = 0
    global_step = 0
    best_val_loss = float("inf")
    latest = find_latest_checkpoint(str(ckpt_dir))
    if latest:
        ckpt = load_checkpoint(latest, model, optimizer, scheduler, scaler)
        start_epoch = ckpt.get("epoch", 0)
        global_step = ckpt.get("global_step", 0)
        best_val_loss = ckpt.get("extra", {}).get("best_val_loss", float("inf"))
        print(f"Resumed from epoch {start_epoch}")

    epochs = cfg.training.epochs

    for epoch in range(start_epoch, epochs):
        model.train()
        epoch_loss = 0.0
        n_batches = 0
        t0 = time.time()

        for batch in train_loader:
            clip = batch["clip"].to(device)  # [B, T, C, H, W]
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                output: BaselineOutput = model(clip)

                # Compute losses
                loss = torch.tensor(0.0, device=device, requires_grad=True)

                # Predictive loss (next-step)
                z_target = output.z_latent[:, 1:]
                if output.z_pred.shape[1] == z_target.shape[1]:
                    pred_loss = F.mse_loss(output.z_pred, z_target)
                    loss = loss + pred_loss

                # Reconstruction loss
                if output.reconstruction is not None:
                    recon_loss = F.mse_loss(output.reconstruction, clip)
                    loss = loss + recon_loss

                # KL loss (RSSM)
                if hasattr(output, "kl_loss"):
                    loss = loss + 0.1 * output.kl_loss

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            if scheduler is not None:
                scheduler.step()

            epoch_loss += loss.item()
            n_batches += 1
            global_step += 1

        avg_loss = epoch_loss / max(n_batches, 1)
        dt = time.time() - t0

        if (epoch + 1) % cfg.training.val_every == 0:
            # Validate
            model.eval()
            val_loss_total = 0.0
            val_batches = 0
            with torch.no_grad():
                for batch in val_loader:
                    clip = batch["clip"].to(device)
                    output = model(clip)
                    val_loss = torch.tensor(0.0, device=device)
                    z_target = output.z_latent[:, 1:]
                    if output.z_pred.shape[1] == z_target.shape[1]:
                        val_loss = val_loss + F.mse_loss(output.z_pred, z_target)
                    if output.reconstruction is not None:
                        val_loss = val_loss + F.mse_loss(output.reconstruction, clip)
                    val_loss_total += val_loss.item()
                    val_batches += 1

            avg_val = val_loss_total / max(val_batches, 1)
            print(f"Epoch {epoch+1}/{epochs}  train={avg_loss:.4f}  val={avg_val:.4f}  time={dt:.1f}s")

            if avg_val < best_val_loss:
                best_val_loss = avg_val
                save_checkpoint(
                    str(ckpt_dir / "best.pt"), model, optimizer, scheduler, scaler,
                    epoch=epoch + 1, global_step=global_step,
                    extra={"best_val_loss": best_val_loss},
                )
        else:
            print(f"Epoch {epoch+1}/{epochs}  train={avg_loss:.4f}  time={dt:.1f}s")

        # Regular checkpoint
        if (epoch + 1) % cfg.training.save_every == 0:
            save_checkpoint(
                str(ckpt_dir / f"epoch_{epoch+1:04d}.pt"), model, optimizer, scheduler, scaler,
                epoch=epoch + 1, global_step=global_step,
                extra={"best_val_loss": best_val_loss},
            )

    # Evaluate with OIC metrics at the end
    print("\n=== Final Evaluation ===")
    evaluate_baseline_oic(model, val_loader, intervention_gen, device, cfg, output_dir)
    print("Done.")


def evaluate_baseline_oic(model, val_loader, intervention_gen, device, cfg, output_dir):
    """Evaluate a baseline model using the per-frame OIC evaluation protocol.

    This is the IDENTICAL protocol used for ICOWM in eval/metrics_core.oic_score:
    per-frame cosine similarity along the feature dimension, severity-weighted,
    clamped to [-1, 1].  Baselines have no factorized latent so z_latent is used
    as a whole (equivalent to the amodal+visible concatenation for ICOWM); this
    removes the apples-to-oranges flattening used in the previous protocol.
    """
    model.eval()
    oic_vals: list[float] = []
    pred_vals: list[float] = []
    full_pred_vals: list[float] = []  # full-latent MSE (primary apples-to-apples metric)
    severity_accum: list[float] = []

    with torch.no_grad():
        for i, batch in enumerate(val_loader):
            if i >= cfg.evaluation.num_eval_batches:
                break
            clip = batch["clip"].to(device)
            B, T, C, H, W = clip.shape

            # Clean forward
            out_clean: BaselineOutput = model(clip)

            # Apply intervention (same as training distribution)
            clip_occ = clip.clone()
            intervention_gen.update_curriculum(cfg.training.epochs, cfg.training.epochs)
            meta = intervention_gen(clip_occ)
            clip_occ = clip_occ * (1 - meta.masks) + meta.masks * 0.5
            severity = meta.severity.to(device)  # [B, T]

            # Intervened forward
            out_occ: BaselineOutput = model(clip_occ)

            # Per-frame OIC identical to ICOWM (float32 + clamp)
            z_a = out_clean.z_latent.float()
            z_b = out_occ.z_latent.float()
            cos_sim = F.cosine_similarity(z_a, z_b, dim=-1).clamp(-1.0, 1.0)  # [B, T]
            weights = severity.float().clamp(min=0.01)
            weighted = (cos_sim * weights).sum() / weights.sum().clamp(min=1e-6)
            oic_vals.append(float(weighted.clamp(-1.0, 1.0).item()))
            severity_accum.append(float(severity.mean().item()))

            # Prediction error on FULL latent (apples-to-apples with ICOWM full latent).
            if out_clean.z_pred.shape[1] > 0:
                z_target = out_clean.z_latent[:, 1:]
                pred_err = F.mse_loss(out_clean.z_pred, z_target).item()
                full_pred_vals.append(pred_err)
                pred_vals.append(pred_err)

    import json
    avg_oic = sum(oic_vals) / max(len(oic_vals), 1)
    avg_pred = sum(pred_vals) / max(len(pred_vals), 1)
    avg_full = sum(full_pred_vals) / max(len(full_pred_vals), 1)
    summary = {
        "oic_score": avg_oic,
        "pred_error": avg_pred,
        "pred_error_full_latent": avg_full,
        "protocol": "per_frame_oic_clamped",
        "num_eval_batches": len(oic_vals),
    }
    print(f"  OIC score (per-frame, clamped): {avg_oic:.6f}")
    print(f"  Full-latent prediction MSE: {avg_full:.6e}")

    with open(output_dir / "eval_results.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/train_full.yaml")
    parser.add_argument("--baseline", type=str, required=True,
                        choices=["vanilla", "rssm", "augmented", "contrastive"])
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--seed", type=int, default=None, help="Override cfg.seed")
    args = parser.parse_args()
    train_baseline(args)
