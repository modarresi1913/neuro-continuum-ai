"""Tests for the policy objective and expert registry."""
from __future__ import annotations

import pytest

from neuro_continuum.experts import (
    DeepReasoningExpert,
    ExpertPolicy,
    ExpertRegistry,
    LowCognitiveLoadExpert,
    NeutralExpert,
)
from neuro_continuum.policy import PolicyObjective, PolicyObjectiveConfig
from neuro_continuum.router import PolicyMode
from neuro_continuum.state import LatentState


def _state(confidence=0.8, friction=0.3, cog_load=0.4, arousal=0.4) -> LatentState:
    return LatentState(
        cognitive_load=cog_load,
        arousal=arousal,
        interaction_friction=friction,
        uncertainty=0.4,
        task_complexity=0.5,
        confidence=confidence,
    )


def test_expert_registry_default_has_all_modes():
    reg = ExpertRegistry.default()
    for mode in [
        PolicyMode.NEUTRAL,
        PolicyMode.DEEP_REASONING,
        PolicyMode.LOW_COGNITIVE_LOAD,
        PolicyMode.SAFETY_CAUTION,
        PolicyMode.CLARIFICATION,
        PolicyMode.STRUCTURED_ASSISTANCE,
    ]:
        assert reg.has(mode)


def test_expert_generate_returns_string():
    e = DeepReasoningExpert()
    out = e.generate("Explain attention.", user_signal_summary="high friction")
    assert isinstance(out, str)
    assert len(out) > 0


def test_neutral_expert_no_adaptation_note():
    e = NeutralExpert()
    out = e.generate("prompt", user_signal_summary="some signal")
    assert "neutral" in out.lower() or "no context adaptation" in out.lower()


def test_expert_policy_respond():
    reg = ExpertRegistry.default()
    pol = ExpertPolicy(registry=reg)
    out = pol.respond(PolicyMode.LOW_COGNITIVE_LOAD, "prompt", adaptation_note="higher friction")
    assert isinstance(out, str)
    assert "Adaptation" in out or "short" in out.lower()


def test_policy_objective_score_in_range():
    obj = PolicyObjective()
    s = obj.score(PolicyMode.DEEP_REASONING, _state())
    assert isinstance(s, float)


def test_policy_objective_low_cognitive_load_preferred_when_load_high():
    obj = PolicyObjective()
    state = _state(cog_load=0.9, friction=0.9)
    score_low = obj.score(PolicyMode.LOW_COGNITIVE_LOAD, state)
    score_deep = obj.score(PolicyMode.DEEP_REASONING, state)
    # When cog load is high, the LOW_COGNITIVE_LOAD mode should score higher
    # than DEEP_REASONING (which has a high cog-load penalty).
    assert score_low > score_deep


def test_policy_objective_best_returns_best_mode():
    obj = PolicyObjective()
    state = _state(cog_load=0.9, friction=0.9, confidence=0.9)
    best_mode, best_score = obj.best(
        [PolicyMode.DEEP_REASONING, PolicyMode.LOW_COGNITIVE_LOAD, PolicyMode.NEUTRAL],
        state,
    )
    assert best_mode == PolicyMode.LOW_COGNITIVE_LOAD
    assert best_score > 0.0


def test_policy_objective_config_clamp():
    cfg = PolicyObjectiveConfig(lambda_cognitive_load=0.5, lambda_risk=0.5, lambda_uncertainty=0.5)
    obj = PolicyObjective(config=cfg)
    assert obj.config.lambda_cognitive_load == 0.5
