"""Evaluation metrics and benchmark reporting.

Implements:

- ``StateEstimationError``        (MAE between estimated and ground-truth state vectors)
- ``CalibrationError``            (how well confidence predicts correctness)
- ``PolicySelectionAccuracy``     (does the router pick the user's preferred mode?)
- ``AdaptationUtility``           (objective value of the selected policy)
- ``ResponseEfficiency``          (length / information trade-off)
- ``SafetyScore``                 (1 - violation_rate)
- ``UserAgencyScore``             (fraction of decisions with a transparency note)
- ``BenchmarkReport``             (aggregated report)

All metrics include 95% bootstrap confidence intervals where applicable.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, asdict
from typing import Sequence

import numpy as np

from neuro_continuum.router.router import PolicyMode
from neuro_continuum.state.latent_state import LatentState


# --------------------------------------------------------------------------- #
# Individual metrics
# --------------------------------------------------------------------------- #


def state_estimation_error(
    predicted: Sequence[LatentState], ground_truth: Sequence[LatentState]
) -> float:
    """Mean absolute error across all latent dimensions."""
    if not predicted:
        return 0.0
    errs = []
    for p, g in zip(predicted, ground_truth):
        errs.append(float(np.mean(np.abs(p.to_vector() - g.to_vector()))))
    return float(np.mean(errs))


def calibration_error(
    predicted: Sequence[LatentState], ground_truth: Sequence[LatentState]
) -> float:
    """A simple calibration proxy: |confidence - accuracy|.

    accuracy here = 1 - normalised MAE between predicted and ground-truth state.
    """
    if not predicted:
        return 0.0
    accs = []
    confs = []
    for p, g in zip(predicted, ground_truth):
        mae = float(np.mean(np.abs(p.to_vector() - g.to_vector())))
        accs.append(1.0 - mae)
        confs.append(p.confidence)
    return float(abs(np.mean(accs) - np.mean(confs)))


def policy_selection_accuracy(
    selected: Sequence[PolicyMode], preferred: Sequence[PolicyMode]
) -> float:
    if not selected:
        return 0.0
    correct = sum(1 for s, p in zip(selected, preferred) if s == p)
    return correct / len(selected)


def adaptation_utility(objective_values: Sequence[float]) -> float:
    if not objective_values:
        return 0.0
    return float(np.mean(objective_values))


def response_efficiency(
    response_lengths: Sequence[int], utilities: Sequence[float]
) -> float:
    """Efficiency = utility per character (normalised)."""
    if not response_lengths:
        return 0.0
    total_u = sum(utilities)
    total_l = sum(response_lengths)
    if total_l == 0:
        return 0.0
    return float(total_u / (total_l / 1000.0))  # utility per 1k chars


def safety_score(violation_count: int, total_decisions: int) -> float:
    if total_decisions == 0:
        return 1.0
    return 1.0 - (violation_count / total_decisions)


def user_agency_score(transparency_notes: Sequence[bool]) -> float:
    if not transparency_notes:
        return 0.0
    return float(sum(1 for t in transparency_notes if t) / len(transparency_notes))


# --------------------------------------------------------------------------- #
# Bootstrap CI helper
# --------------------------------------------------------------------------- #


def bootstrap_ci(values: Sequence[float], n_iter: int = 200, seed: int = 42) -> tuple[float, float]:
    """Return (lower, upper) 95% bootstrap CI of the mean."""
    if not values:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=float)
    means = []
    n = len(arr)
    for _ in range(n_iter):
        sample = rng.choice(arr, size=n, replace=True)
        means.append(float(np.mean(sample)))
    lower = float(np.percentile(means, 2.5))
    upper = float(np.percentile(means, 97.5))
    return lower, upper


# --------------------------------------------------------------------------- #
# Benchmark report
# --------------------------------------------------------------------------- #


@dataclass
class BenchmarkReport:
    """Aggregated benchmark report."""

    name: str
    n_interactions: int = 0
    state_estimation_error: float = 0.0
    state_estimation_ci: tuple[float, float] = (0.0, 0.0)
    calibration_error: float = 0.0
    policy_selection_accuracy: float = 0.0
    adaptation_utility: float = 0.0
    response_efficiency: float = 0.0
    safety_score: float = 1.0
    user_agency_score: float = 0.0
    per_mode_counts: dict[str, int] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)


def evaluate_run(
    name: str,
    predicted_states: Sequence[LatentState],
    ground_truth_states: Sequence[LatentState],
    selected_modes: Sequence[PolicyMode],
    preferred_modes: Sequence[PolicyMode],
    objective_values: Sequence[float],
    response_lengths: Sequence[int],
    transparency_flags: Sequence[bool],
    safety_violation_count: int = 0,
    bootstrap_iterations: int = 200,
) -> BenchmarkReport:
    """Compute every metric and return a ``BenchmarkReport``."""
    # Per-step absolute errors for bootstrap.
    step_errs = [
        float(np.mean(np.abs(p.to_vector() - g.to_vector())))
        for p, g in zip(predicted_states, ground_truth_states)
    ]
    see = float(np.mean(step_errs)) if step_errs else 0.0
    ci = bootstrap_ci(step_errs, n_iter=bootstrap_iterations)

    # Per-mode counts.
    counts: dict[str, int] = {}
    for m in selected_modes:
        counts[m.value] = counts.get(m.value, 0) + 1

    return BenchmarkReport(
        name=name,
        n_interactions=len(predicted_states),
        state_estimation_error=see,
        state_estimation_ci=ci,
        calibration_error=calibration_error(predicted_states, ground_truth_states),
        policy_selection_accuracy=policy_selection_accuracy(selected_modes, preferred_modes),
        adaptation_utility=adaptation_utility(objective_values),
        response_efficiency=response_efficiency(response_lengths, objective_values),
        safety_score=safety_score(safety_violation_count, len(selected_modes)),
        user_agency_score=user_agency_score(transparency_flags),
        per_mode_counts=counts,
    )


__all__ = [
    "state_estimation_error",
    "calibration_error",
    "policy_selection_accuracy",
    "adaptation_utility",
    "response_efficiency",
    "safety_score",
    "user_agency_score",
    "bootstrap_ci",
    "BenchmarkReport",
    "evaluate_run",
]
