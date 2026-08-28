"""Tests for the context router."""
from __future__ import annotations

import pytest

from neuro_continuum.router import ContextRouter, PolicyMode, RouterConfigModel
from neuro_continuum.state import LatentState


def _state(confidence=0.8, friction=0.3, cog_load=0.4, arousal=0.4,
           uncertainty=0.4, complexity=0.5) -> LatentState:
    return LatentState(
        cognitive_load=cog_load,
        arousal=arousal,
        interaction_friction=friction,
        uncertainty=uncertainty,
        task_complexity=complexity,
        confidence=confidence,
    )


def test_router_returns_decision():
    r = ContextRouter()
    d = r.route(_state())
    assert d.mode in list(PolicyMode)
    assert isinstance(d.reason, str) and len(d.reason) > 0
    assert 0.0 <= d.confidence <= 1.0


def test_router_low_confidence_forces_neutral():
    r = ContextRouter()
    d = r.route(_state(confidence=0.2, friction=0.9))
    assert d.mode == PolicyMode.NEUTRAL
    assert d.fallback is True


def test_router_high_friction_picks_low_cognitive_load():
    r = ContextRouter()
    d = r.route(_state(confidence=0.9, friction=0.9, cog_load=0.9, complexity=0.2))
    assert d.mode == PolicyMode.LOW_COGNITIVE_LOAD


def test_router_high_complexity_low_friction_picks_deep_reasoning():
    r = ContextRouter()
    d = r.route(_state(confidence=0.9, friction=0.1, cog_load=0.3, complexity=0.9))
    assert d.mode == PolicyMode.DEEP_REASONING


def test_router_high_uncertainty_picks_clarification():
    r = ContextRouter()
    # High uncertainty + low complexity => clarification should dominate.
    d = r.route(_state(confidence=0.9, friction=0.3, uncertainty=0.95, complexity=0.2))
    assert d.mode == PolicyMode.CLARIFICATION


def test_router_safety_caution_zone():
    r = ContextRouter()
    # risk_signal = 0.5*arousal + 0.5*uncertainty, both 0.9 -> 0.9
    d = r.route(_state(confidence=0.9, arousal=0.95, uncertainty=0.95))
    assert d.mode == PolicyMode.SAFETY_CAUTION


def test_router_config_validation():
    with pytest.raises(Exception):
        RouterConfigModel(confidence_threshold=1.5)  # type: ignore[arg-type]


def test_router_decision_has_reason():
    r = ContextRouter()
    d = r.route(_state(confidence=0.9, friction=0.9, cog_load=0.9, complexity=0.2))
    assert "friction" in d.reason.lower() or "cognitive" in d.reason.lower() or "load" in d.reason.lower()


def test_router_scores_populated_when_not_fallback():
    r = ContextRouter()
    d = r.route(_state(confidence=0.9, friction=0.3, complexity=0.7))
    if not d.fallback:
        assert d.scores is not None
        assert len(d.scores) >= 4
