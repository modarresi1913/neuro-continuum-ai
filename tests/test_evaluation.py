"""Tests for the evaluation metrics."""
from __future__ import annotations

import math

from neuro_continuum.evaluation import (
    BenchmarkReport,
    bootstrap_ci,
    calibration_error,
    evaluate_run,
    policy_selection_accuracy,
    safety_score,
    state_estimation_error,
    user_agency_score,
)
from neuro_continuum.router import PolicyMode
from neuro_continuum.state import LatentState


def _state(c=0.5, a=0.5, f=0.5, u=0.5, t=0.5, conf=0.7) -> LatentState:
    return LatentState(cognitive_load=c, arousal=a, interaction_friction=f,
                       uncertainty=u, task_complexity=t, confidence=conf)


def test_state_estimation_error_zero_when_identical():
    s = _state()
    assert state_estimation_error([s], [s]) == 0.0


def test_state_estimation_error_positive_when_different():
    s1 = _state(c=0.1)
    s2 = _state(c=0.9)
    err = state_estimation_error([s1], [s2])
    assert err > 0.0


def test_calibration_error_zero_when_perfect():
    # If confidence == accuracy (1-MAE), calibration error is 0.
    s = _state(conf=1.0)
    # If predicted == ground_truth, accuracy = 1, so confidence should be 1 for zero CE.
    s_perfect = _state(conf=1.0)
    assert calibration_error([s_perfect], [s_perfect]) == 0.0


def test_policy_selection_accuracy():
    selected = [PolicyMode.NEUTRAL, PolicyMode.DEEP_REASONING]
    preferred = [PolicyMode.NEUTRAL, PolicyMode.NEUTRAL]
    assert policy_selection_accuracy(selected, preferred) == 0.5


def test_safety_score():
    assert safety_score(0, 10) == 1.0
    assert safety_score(5, 10) == 0.5
    assert safety_score(10, 10) == 0.0


def test_user_agency_score():
    assert user_agency_score([True, True, False]) == (2 / 3)


def test_bootstrap_ci_returns_pair():
    vals = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    lo, hi = bootstrap_ci(vals, n_iter=50)
    assert lo <= hi
    assert 0.0 <= lo <= 1.0
    assert 0.0 <= hi <= 1.0


def test_bootstrap_ci_empty():
    lo, hi = bootstrap_ci([])
    assert lo == 0.0 and hi == 0.0


def test_evaluate_run_returns_report():
    pred = [_state()]
    gt = [_state()]
    report = evaluate_run(
        name="test",
        predicted_states=pred,
        ground_truth_states=gt,
        selected_modes=[PolicyMode.NEUTRAL],
        preferred_modes=[PolicyMode.NEUTRAL],
        objective_values=[0.5],
        response_lengths=[100],
        transparency_flags=[True],
        safety_violation_count=0,
    )
    assert isinstance(report, BenchmarkReport)
    assert report.n_interactions == 1
    assert report.policy_selection_accuracy == 1.0
    assert report.safety_score == 1.0


def test_report_to_json():
    pred = [_state()]
    gt = [_state()]
    report = evaluate_run(
        name="test",
        predicted_states=pred,
        ground_truth_states=gt,
        selected_modes=[PolicyMode.NEUTRAL],
        preferred_modes=[PolicyMode.NEUTRAL],
        objective_values=[0.5],
        response_lengths=[100],
        transparency_flags=[True],
    )
    s = report.to_json()
    assert '"name": "test"' in s
