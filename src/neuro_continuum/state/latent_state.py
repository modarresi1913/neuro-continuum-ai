"""Latent interaction state.

This is the *probabilistic* internal representation the system maintains about
the user's current interaction context. It is NOT a medical or neurological
diagnosis — every dimension is an interpretable but fundamentally
*behavioral* proxy inferred from observable signals.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Iterable

import numpy as np

# Canonical order — indexes must match StateEstimator prior vectors.
STATE_DIM_NAMES: tuple[str, ...] = (
    "cognitive_load",
    "arousal",
    "interaction_friction",
    "uncertainty",
    "task_complexity",
    "confidence",
)
STATE_DIM = len(STATE_DIM_NAMES)


@dataclass(frozen=True)
class LatentState:
    """A probabilistic latent interaction state with calibrated uncertainty.

    Attributes
    ----------
    cognitive_load
        Estimated processing demand on the user, derived from behavioral
        signals (typing friction, response latency, revision rate). NOT a
        measurement of prefrontal activity.
    arousal
        Estimated activation level of the interaction. Behavioral proxy only.
    interaction_friction
        Estimated difficulty the user is having producing input. Higher values
        suggest the response should be simplified or restructured.
    uncertainty
        Estimated uncertainty the user is expressing about the task.
    task_complexity
        Estimated complexity of the task the user is currently engaged in.
    confidence
        Calibrated confidence the estimator has in the current estimate, in
        ``[0, 1]``. Below the router threshold, the system reverts to the
        neutral policy.
    variance
        Per-dimension posterior variance. Same ordering as ``STATE_DIM_NAMES``.
    """

    cognitive_load: float
    arousal: float
    interaction_friction: float
    uncertainty: float
    task_complexity: float
    confidence: float
    variance: tuple[float, ...] = field(default_factory=lambda: tuple([0.05] * STATE_DIM))

    # ------------------------------------------------------------------ #
    # Validation
    # ------------------------------------------------------------------ #
    def __post_init__(self) -> None:
        for name in ("cognitive_load", "arousal", "interaction_friction",
                     "uncertainty", "task_complexity", "confidence"):
            v = getattr(self, name)
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {v}")
        if len(self.variance) != STATE_DIM:
            raise ValueError(
                f"variance must have length {STATE_DIM}, got {len(self.variance)}"
            )

    # ------------------------------------------------------------------ #
    # Conversions
    # ------------------------------------------------------------------ #
    def to_vector(self) -> np.ndarray:
        """Return the latent state as an ordered ``np.ndarray``."""
        return np.array(
            [
                self.cognitive_load,
                self.arousal,
                self.interaction_friction,
                self.uncertainty,
                self.task_complexity,
                self.confidence,
            ],
            dtype=float,
        )

    @classmethod
    def from_vector(cls, v: Iterable[float], variance: Iterable[float] | None = None) -> "LatentState":
        """Construct from an ordered vector (matching ``STATE_DIM_NAMES``)."""
        v_list = list(v)
        if len(v_list) != STATE_DIM:
            raise ValueError(f"vector must have length {STATE_DIM}, got {len(v_list)}")
        var = list(variance) if variance is not None else [0.05] * STATE_DIM
        return cls(
            cognitive_load=v_list[0],
            arousal=v_list[1],
            interaction_friction=v_list[2],
            uncertainty=v_list[3],
            task_complexity=v_list[4],
            confidence=v_list[5],
            variance=tuple(var),
        )

    def to_dict(self) -> dict[str, float | tuple[float, ...]]:
        return asdict(self)


__all__ = ["LatentState", "STATE_DIM_NAMES", "STATE_DIM"]
