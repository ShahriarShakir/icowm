"""Pluggable logging backend for ICOWM experiments."""

from __future__ import annotations

import csv
import json
import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from loguru import logger


class LogBackend(ABC):
    """Abstract logging backend."""

    @abstractmethod
    def log_scalar(self, tag: str, value: float, step: int) -> None: ...

    @abstractmethod
    def log_scalars(self, tag_value: dict[str, float], step: int) -> None: ...

    @abstractmethod
    def log_image(self, tag: str, image: Any, step: int) -> None: ...

    @abstractmethod
    def close(self) -> None: ...


class TensorBoardBackend(LogBackend):
    """TensorBoard logging backend."""

    def __init__(self, log_dir: str) -> None:
        from torch.utils.tensorboard import SummaryWriter
        self.writer = SummaryWriter(log_dir=log_dir)
        logger.info(f"TensorBoard logging to {log_dir}")

    def log_scalar(self, tag: str, value: float, step: int) -> None:
        self.writer.add_scalar(tag, value, step)

    def log_scalars(self, tag_value: dict[str, float], step: int) -> None:
        for tag, value in tag_value.items():
            self.writer.add_scalar(tag, value, step)

    def log_image(self, tag: str, image: Any, step: int) -> None:
        self.writer.add_image(tag, image, step)

    def close(self) -> None:
        self.writer.close()


class CSVBackend(LogBackend):
    """Simple CSV logging backend."""

    def __init__(self, log_dir: str) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.log_dir / "metrics.csv"
        self._columns: set[str] = set()
        self._rows: list[dict[str, Any]] = []
        logger.info(f"CSV logging to {self.csv_path}")

    def log_scalar(self, tag: str, value: float, step: int) -> None:
        self._rows.append({"step": step, tag: value})
        self._columns.add(tag)

    def log_scalars(self, tag_value: dict[str, float], step: int) -> None:
        row = {"step": step, **tag_value}
        self._rows.append(row)
        self._columns.update(tag_value.keys())

    def log_image(self, tag: str, image: Any, step: int) -> None:
        pass  # CSV backend does not support images

    def close(self) -> None:
        if not self._rows:
            return
        columns = ["step"] + sorted(self._columns)
        with open(self.csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(self._rows)
        logger.info(f"Saved {len(self._rows)} log rows to {self.csv_path}")


def create_logger(backend: str, log_dir: str) -> LogBackend:
    """Factory function to create a logging backend.

    Args:
        backend: One of ``"tensorboard"``, ``"csv"``.
        log_dir: Directory for log output.

    Returns:
        Instantiated logging backend.
    """
    if backend == "tensorboard":
        return TensorBoardBackend(log_dir)
    elif backend == "csv":
        return CSVBackend(log_dir)
    else:
        raise ValueError(f"Unknown logging backend: {backend}")
