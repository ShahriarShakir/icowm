"""Main Trainer class orchestrating the full training pipeline."""

from __future__ import annotations

from pathlib import Path

import torch
from loguru import logger

from ..utils.config import Config
from ..utils.device import get_device, device_info
from ..utils.seed import seed_everything
from ..utils.logging import TensorBoardBackend, CSVBackend
from ..models.icowm_model import ICOWM
from ..data.datasets import build_dataloader
from ..data.occlusion_interventions import OcclusionInterventionGenerator
from .optim import build_optimizer, build_scheduler
from .checkpointing import save_checkpoint, load_checkpoint, find_latest_checkpoint
from .loops import train_one_epoch, validate_one_epoch


class Trainer:
    """Full training pipeline.

    Usage::

        trainer = Trainer(cfg)
        trainer.run()
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.device = get_device()
        logger.info(device_info())

        seed_everything(cfg.get("training.seed", cfg.get("seed", 42)))

        # Build model
        self.model = ICOWM(cfg).to(self.device)
        n_params = self.model.get_param_count()
        logger.info(f"Model parameters: {n_params['total']:,} (breakdown: {n_params})")

        # Build data
        self.train_loader = build_dataloader(cfg, split="train")
        self.val_loader = build_dataloader(cfg, split="val")
        steps_per_epoch = len(self.train_loader)
        logger.info(f"Train batches: {steps_per_epoch}, Val batches: {len(self.val_loader)}")

        # Build optimizer & scheduler
        self.optimizer = build_optimizer(self.model, cfg)
        self.scheduler = build_scheduler(self.optimizer, cfg, steps_per_epoch)

        # AMP scaler
        use_amp = cfg.get("training.amp", True) and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda") if use_amp else None

        # Intervention generator
        self.intervention_gen = OcclusionInterventionGenerator(cfg)

        # Logging
        output_dir = Path(cfg.get("paths.output_dir", "outputs"))
        output_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir = output_dir
        self.ckpt_dir = output_dir / "checkpoints"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        log_type = cfg.get("logging.backend", "tensorboard")
        if log_type == "tensorboard":
            self.log_backend = TensorBoardBackend(str(output_dir / "tb_logs"))
        else:
            self.log_backend = CSVBackend(str(output_dir / "csv_logs"))

        # State
        self.start_epoch = 0
        self.global_step = 0
        self.best_oic = -1.0

        # Resume if requested
        resume_path = cfg.get("training.resume_from", None)
        if resume_path:
            self._resume(resume_path)
        else:
            auto = find_latest_checkpoint(self.ckpt_dir)
            if auto:
                logger.info(f"Auto-resuming from {auto}")
                self._resume(str(auto))

    def _resume(self, path: str) -> None:
        ckpt = load_checkpoint(
            path, self.model, self.optimizer, self.scheduler, self.scaler,
            map_location=str(self.device),
        )
        self.start_epoch = ckpt.get("epoch", 0) + 1
        self.global_step = ckpt.get("global_step", 0)
        best = ckpt.get("metrics", {}).get("val/oic_score", -1.0)
        if best > self.best_oic:
            self.best_oic = best
        logger.info(f"Resumed from epoch {self.start_epoch - 1}, step {self.global_step}")

    def train(self) -> None:
        """Alias for ``run()``."""
        self.run()

    def run(self) -> None:
        """Main training loop."""
        epochs = self.cfg.get("training.epochs", 100)
        eval_every = self.cfg.get("training.val_every",
                       self.cfg.get("training.eval_every", 1))
        save_every = self.cfg.get("training.save_every", 5)

        logger.info(f"Training for epochs {self.start_epoch}..{epochs - 1}")

        for epoch in range(self.start_epoch, epochs):
            # Severity curriculum
            self.intervention_gen.update_curriculum(epoch, epochs)

            # Train
            train_metrics, self.global_step = train_one_epoch(
                model=self.model,
                dataloader=self.train_loader,
                intervention_gen=self.intervention_gen,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                scaler=self.scaler,
                cfg=self.cfg,
                device=self.device,
                epoch=epoch,
                global_step=self.global_step,
                log_backend=self.log_backend,
            )

            # Log train metrics
            for k, v in train_metrics.items():
                self.log_backend.log_scalar(f"train_epoch/{k}", v, epoch)

            logger.info(f"E{epoch} train: {_format_metrics(train_metrics)}")

            # Validate
            if epoch % eval_every == 0:
                val_metrics = validate_one_epoch(
                    model=self.model,
                    dataloader=self.val_loader,
                    intervention_gen=self.intervention_gen,
                    cfg=self.cfg,
                    device=self.device,
                    epoch=epoch,
                    global_step=self.global_step,
                    log_backend=self.log_backend,
                )
                logger.info(f"E{epoch} val: {_format_metrics(val_metrics)}")

                # Best model
                oic = val_metrics.get("val/oic_score", 0.0)
                if oic > self.best_oic:
                    self.best_oic = oic
                    save_checkpoint(
                        self.ckpt_dir / "best.pt",
                        self.model, self.optimizer, self.scheduler, self.scaler,
                        epoch, self.global_step, val_metrics,
                    )
                    logger.info(f"  ✦ New best OIC: {oic:.4f}")
            else:
                val_metrics = {}

            # Periodic save
            if epoch % save_every == 0 or epoch == epochs - 1:
                save_checkpoint(
                    self.ckpt_dir / f"epoch_{epoch:04d}.pt",
                    self.model, self.optimizer, self.scheduler, self.scaler,
                    epoch, self.global_step, val_metrics,
                )

        self.log_backend.close()

        # Save final evaluation results for paper generation
        final_results = self._final_evaluation()
        import json
        results_path = self.output_dir / "eval_results.json"
        with open(results_path, "w") as f:
            json.dump(final_results, f, indent=2)
        logger.info(f"Eval results saved → {results_path}")
        logger.info("Training complete.")

    def _final_evaluation(self) -> dict:
        """Run comprehensive evaluation on best model and return results dict."""
        # Load best checkpoint if exists
        best_path = self.ckpt_dir / "best.pt"
        if best_path.exists():
            load_checkpoint(
                str(best_path), self.model, map_location=str(self.device),
            )
            logger.info("Loaded best checkpoint for final evaluation")

        # Run validation to get metrics
        val_metrics = validate_one_epoch(
            model=self.model,
            dataloader=self.val_loader,
            intervention_gen=self.intervention_gen,
            cfg=self.cfg,
            device=self.device,
            epoch=-1,
            global_step=self.global_step,
            log_backend=None,
        )

        results = {
            "oic_score": val_metrics.get("val/oic_score", 0.0),
            "pred_error": val_metrics.get("val/total_loss", 0.0),
            "amodal_invariance": val_metrics.get("val/amodal_invariance", 0.0),
            "visible_sensitivity": val_metrics.get("val/visible_sensitivity", 0.0),
            "factorization_score": val_metrics.get("val/factorization_score", 0.0),
            "reappearance_error": val_metrics.get("val/reappearance_error", 0.0),
            "best_oic": self.best_oic,
            "all_metrics": val_metrics,
        }
        return results


def _format_metrics(m: dict, n: int = 5) -> str:
    """Format top-n metrics for logging."""
    items = sorted(m.items())[:n]
    return " | ".join(f"{k}={v:.4f}" for k, v in items)
