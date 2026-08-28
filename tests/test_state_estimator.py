"""Tests for the state estimator."""
from __future__ import annotations

import numpy as np
import pytest

from neuro_continuum.data.observation import (
    InteractionSignals,
    Observation,
    TypingSignals,
    WearableSignals,
)
from neuro_continuum.state import LatentState, StateEstimator, StateEstimatorConfig


def _make_obs(**overrides) -> Observation:
    typing = TypingSignals(typing_speed=0.5, backspace_rate=0.2, pause_duration=0.3,
                           correction_rate=0.1, burstiness=0.4)
    interaction = InteractionSignals(message_length=0.5, response_latency=0.4,
                                     repeated_questions=0.2, prompt_revision_rate=0.1)
    wearable = WearableSignals(heart_rate=0.5, hrv=0.5, sleep_duration=0.7,
                               activity_level=0.5, source="simulated")
    return Observation(timestamp=0.0, typing=typing, interaction=interaction, wearable=wearable)


def test_latent_state_validation():
    with pytest.raises(ValueError):
        LatentState(
            cognitive_load=1.5,  # out of range
            arousal=0.5,
            interaction_friction=0.5,
            uncertainty=0.5,
            task_complexity=0.5,
            confidence=0.5,
        )


def test_latent_state_to_vector_roundtrip():
    s = LatentState(
        cognitive_load=0.3, arousal=0.4, interaction_friction=0.5,
        uncertainty=0.6, task_complexity=0.7, confidence=0.8,
    )
    v = s.to_vector()
    assert v.shape == (6,)
    s2 = LatentState.from_vector(v)
    assert abs(s2.cognitive_load - s.cognitive_load) < 1e-9
    assert abs(s2.confidence - s.confidence) < 1e-9


def test_estimator_returns_latent_state():
    est = StateEstimator()
    state = est.estimate(_make_obs())
    assert isinstance(state, LatentState)
    for v in state.to_vector():
        assert 0.0 <= v <= 1.0


def test_estimator_confidence_increases_with_signal():
    est = StateEstimator()
    empty = Observation(timestamp=0.0)  # no signals at all
    full = _make_obs()
    s_empty = est.estimate(empty)
    est.reset()
    s_full = est.estimate(full)
    assert s_full.confidence >= s_empty.confidence


def test_estimator_handles_missing_signals():
    est = StateEstimator()
    obs = Observation(
        timestamp=0.0,
        typing=TypingSignals(typing_speed=None, backspace_rate=None),
        interaction=InteractionSignals(message_length=None, response_latency=None),
        wearable=WearableSignals(heart_rate=None, hrv=None),
    )
    state = est.estimate(obs)
    # Even with no observations, the estimator must still return a valid state.
    assert 0.0 <= state.cognitive_load <= 1.0
    assert 0.0 <= state.confidence <= 1.0


def test_estimator_reset():
    est = StateEstimator()
    est.estimate(_make_obs())
    assert est.steps == 1
    est.reset()
    assert est.steps == 0


def test_estimator_temporal_smoothing():
    """Repeated high-friction observations should pull friction upward over time."""
    est = StateEstimator()
    high_friction_obs = Observation(
        timestamp=0.0,
        typing=TypingSignals(typing_speed=0.2, backspace_rate=0.8, pause_duration=0.8,
                             correction_rate=0.7, burstiness=0.6),
        interaction=InteractionSignals(message_length=0.7, response_latency=0.8,
                                       repeated_questions=0.7, prompt_revision_rate=0.7),
        wearable=WearableSignals(),
    )
    state_after_1 = est.estimate(high_friction_obs)
    for _ in range(5):
        state_after_n = est.estimate(high_friction_obs)
    assert state_after_n.interaction_friction >= state_after_1.interaction_friction


def test_state_estimator_config_from_dict():
    cfg = StateEstimatorConfig(smoothing_alpha=0.5, prior_mean=(0.5,) * 6)
    est = StateEstimator(config=cfg)
    assert est.config.smoothing_alpha == 0.5
