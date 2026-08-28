"""Shared utilities: seeding, logging, numerical helpers."""
from __future__ import annotations

import logging
import random
from typing import Any

import numpy as np

_LOGGER_NAME = "neuro_continuum"


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a configured logger."""
    full = _LOGGER_NAME if not name else f"{_LOGGER_NAME}.{name}"
    logger = logging.getLogger(full)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s [%(name)s] %(levelname)s: %(message)s")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def seed_everything(seed: int) -> None:
    """Seed Python ``random``, ``numpy``, and (if installed) ``torch``."""
    random.seed(seed)
    np.random.seed(seed)
    try:  # torch is optional
        import torch  # type: ignore

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def clip01(x: float) -> float:
    """Clip a scalar to the [0, 1] interval."""
    return float(max(0.0, min(1.0, x)))


def sigmoid(x: float | np.ndarray) -> float | np.ndarray:
    """Numerically-stable sigmoid."""
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


def safe_div(a: float, b: float, default: float = 0.0) -> float:
    """Division that returns ``default`` if ``b`` is (near) zero."""
    return float(a / b) if abs(b) > 1e-12 else default


def merge_dicts(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursive dict merge — values in ``override`` win."""
    out: dict[str, Any] = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge_dicts(out[k], v)
        else:
            out[k] = v
    return out


__all__ = [
    "get_logger",
    "seed_everything",
    "clip01",
    "sigmoid",
    "safe_div",
    "merge_dicts",
]
