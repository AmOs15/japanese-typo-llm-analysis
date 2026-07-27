"""Configuration loading and validation via OmegaConf."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

_REQUIRED_KEYS: list[str] = ["experiment_name", "seed"]


def load_config(path: str | Path) -> DictConfig:
    """Load a YAML config file and return a DictConfig."""
    path = Path(path)
    if not path.exists():
        msg = f"Config file not found: {path}"
        raise FileNotFoundError(msg)
    cfg = OmegaConf.load(path)
    if not isinstance(cfg, DictConfig):
        msg = f"Expected a mapping at top level, got {type(cfg).__name__}"
        raise TypeError(msg)
    return cfg


def validate_config(cfg: DictConfig) -> list[str]:
    """Validate a config and return a list of error messages (empty = valid)."""
    errors: list[str] = []
    for key in _REQUIRED_KEYS:
        if key not in cfg:
            errors.append(f"Missing required key: {key}")
    seed = cfg.get("seed")
    if seed is not None and not isinstance(seed, int):
        errors.append(f"'seed' must be an integer, got {type(seed).__name__}")
    return errors


def load_and_validate(path: str | Path) -> tuple[DictConfig, list[str]]:
    """Load and validate a config file. Returns (cfg, errors)."""
    cfg = load_config(path)
    errors = validate_config(cfg)
    return cfg, errors


def config_to_dict(cfg: DictConfig) -> dict[str, Any]:
    """Convert DictConfig to a plain dict for serialization."""
    result: dict[str, Any] = OmegaConf.to_container(cfg, resolve=True)  # type: ignore[assignment]
    return result
