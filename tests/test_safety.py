"""Tests for the safety guard."""
from __future__ import annotations

import pytest

from neuro_continuum.router import PolicyMode
from neuro_continuum.safety import SafetyGuard, SafetyRule, SafetyViolation
from neuro_continuum.state import LatentState


def _state(confidence=0.8) -> LatentState:
    return LatentState(
        cognitive_load=0.5,
        arousal=0.5,
        interaction_friction=0.5,
        uncertainty=0.5,
        task_complexity=0.5,
        confidence=confidence,
    )


def test_check_output_passes_clean_text():
    g = SafetyGuard()
    g.check_output("This is a safe response.")


def test_check_output_rejects_forbidden_phrase():
    g = SafetyGuard()
    with pytest.raises(SafetyViolation) as exc:
        g.check_output("You have ADHD.")
    assert exc.value.rule == SafetyRule.NO_SENSITIVE_PROFILING


def test_check_output_rejects_medical_phrase():
    g = SafetyGuard()
    with pytest.raises(SafetyViolation):
        g.check_output("Your cortisol level is high.")


def test_check_output_rejects_neurological_phrase():
    g = SafetyGuard()
    with pytest.raises(SafetyViolation):
        g.check_output("This indicates prefrontal cortex dysfunction.")


def test_check_state_rejects_invalid_confidence():
    g = SafetyGuard()
    # LatentState validation already prevents out-of-range, but we still check
    # the saturation guard.
    s = LatentState(
        cognitive_load=0.999999,
        arousal=0.999999,
        interaction_friction=0.999999,
        uncertainty=0.999999,
        task_complexity=0.999999,
        confidence=0.999999,
    )
    with pytest.raises(SafetyViolation) as exc:
        g.check_state(s)
    assert exc.value.rule == SafetyRule.NO_BIOLOGICAL_DETERMINISM


def test_check_routing_forces_neutral_on_low_confidence():
    g = SafetyGuard()
    s = _state(confidence=0.2)
    mode, reason = g.check_routing(PolicyMode.DEEP_REASONING, s, "some reason")
    assert mode == PolicyMode.NEUTRAL
    assert "Confidence" in reason or "confidence" in reason


def test_check_routing_keeps_mode_when_safe():
    g = SafetyGuard()
    s = _state(confidence=0.9)
    mode, reason = g.check_routing(PolicyMode.DEEP_REASONING, s, "high complexity")
    assert mode == PolicyMode.DEEP_REASONING
    assert reason == "high complexity"


def test_check_routing_rejects_empty_reason():
    g = SafetyGuard()
    s = _state(confidence=0.9)
    mode, reason = g.check_routing(PolicyMode.LOW_COGNITIVE_LOAD, s, "")
    assert mode == PolicyMode.NEUTRAL


def test_assert_user_override_supported():
    g = SafetyGuard()
    g.assert_user_override_supported("standard")
    g.assert_user_override_supported("full")
    g.assert_user_override_supported("minimal")
    with pytest.raises(SafetyViolation) as exc:
        g.assert_user_override_supported("aggressive")
    assert exc.value.rule == SafetyRule.PRESERVE_AGENCY
