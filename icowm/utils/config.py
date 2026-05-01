"""ICOWM configuration system with YAML inheritance support."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base, returning a new dict."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config file with optional ``_base_`` inheritance.

    If the YAML contains a ``_base_`` key, the base config is loaded first
    and the current file's values are merged on top.

    Args:
        path: Path to the YAML config file.

    Returns:
        Fully merged configuration dictionary.
    """
    path = Path(path)
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}

    if "_base_" in cfg:
        base_path = path.parent / cfg.pop("_base_")
        base_cfg = load_config(base_path)
        cfg = _deep_merge(base_cfg, cfg)

    return cfg


class Config:
    """Dot-access wrapper around a config dictionary.

    Supports both ``cfg.model.latent_dim`` and ``cfg["model"]["latent_dim"]``.
    Also supports dotted-path ``get``: ``cfg.get("model.latent_dim", 128)``.
    """

    def __init__(self, d: dict[str, Any]) -> None:
        self._data = d  # keep raw dict accessible
        for key, value in d.items():
            if isinstance(value, dict):
                setattr(self, key, Config(value))
            else:
                setattr(self, key, value)

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def __contains__(self, key: str) -> bool:
        return hasattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        """Get a value by dotted path, e.g. ``cfg.get("model.latent_dim")``."""
        parts = key.split(".")
        obj = self
        for p in parts:
            if isinstance(obj, Config):
                obj = getattr(obj, p, None)
            elif isinstance(obj, dict):
                obj = obj.get(p)
            else:
                return default
            if obj is None:
                return default
        return obj

    def set(self, key: str, value: Any) -> None:
        """Set a value by dotted path, e.g. ``cfg.set("paths.output_dir", "/x")``.

        Creates intermediate ``Config`` nodes if needed. Mirrors the change in
        both the underlying ``_data`` dict and as attributes so both access
        styles stay in sync.
        """
        parts = key.split(".")
        obj = self
        data = self._data
        for p in parts[:-1]:
            if not hasattr(obj, p) or not isinstance(getattr(obj, p), Config):
                setattr(obj, p, Config({}))
                data[p] = {}
            obj = getattr(obj, p)
            data = data[p] if isinstance(data.get(p), dict) else obj._data
            data = obj._data
        leaf = parts[-1]
        setattr(obj, leaf, value)
        obj._data[leaf] = value

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self._data)

    def __repr__(self) -> str:
        return f"Config({self._data})"


def get_config(path: str | Path) -> Config:
    """Load config from YAML and return as a ``Config`` object."""
    return Config(load_config(path))
