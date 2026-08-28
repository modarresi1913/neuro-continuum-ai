"""Tests for the feature engine."""
from __future__ import annotations

import pytest

from neuro_continuum.features import (
    FeatureEngine,
    RawInteractionEvents,
    RawTypingEvents,
    RawWearableSamples,
)


def test_extract_typing_basic():
    fe = FeatureEngine()
    raw = RawTypingEvents(
        timestamps=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        backspaces=1,
        corrections=0,
        pauses=[],
    )
    sig = fe.extract_typing(raw)
    assert sig.typing_speed is not None and 0.0 <= sig.typing_speed <= 1.0
    assert sig.backspace_rate is not None and 0.0 <= sig.backspace_rate <= 1.0


def test_extract_typing_empty_returns_none_fields():
    fe = FeatureEngine()
    raw = RawTypingEvents(timestamps=[0.0], backspaces=0, corrections=0, pauses=[])
    sig = fe.extract_typing(raw)
    assert sig.typing_speed is None


def test_extract_typing_burstiness():
    fe = FeatureEngine()
    # Bursty: large gaps interspersed with small ones.
    raw = RawTypingEvents(
        timestamps=[0.0, 0.05, 0.1, 2.0, 2.05, 4.0, 4.05, 6.0, 6.05, 8.0],
        backspaces=0,
        corrections=0,
        pauses=[],
    )
    sig = fe.extract_typing(raw)
    assert sig.burstiness is not None
    assert sig.burstiness > 0.0


def test_extract_interaction_normalised():
    fe = FeatureEngine()
    raw = RawInteractionEvents(
        message_lengths=[100, 200, 150],
        response_latencies=[2.0, 4.0, 6.0],
        repeated_questions=1,
        prompt_revisions=2,
        total_messages=3,
    )
    sig = fe.extract_interaction(raw)
    assert 0.0 <= sig.message_length <= 1.0
    assert 0.0 <= sig.response_latency <= 1.0
    assert 0.0 <= sig.repeated_questions <= 1.0
    assert 0.0 <= sig.prompt_revision_rate <= 1.0


def test_extract_wearable_in_range():
    fe = FeatureEngine()
    raw = RawWearableSamples(
        heart_rate_bpm=[70.0, 75.0],
        hrv_ms=[50.0, 55.0],
        sleep_hours=7.5,
        activity_steps_per_min=[60.0, 80.0],
    )
    sig = fe.extract_wearable(raw, source="simulated")
    assert sig.heart_rate is not None and 0.0 <= sig.heart_rate <= 1.0
    assert sig.hrv is not None and 0.0 <= sig.hrv <= 1.0
    assert sig.sleep_duration is not None and 0.0 <= sig.sleep_duration <= 1.0
    assert sig.activity_level is not None and 0.0 <= sig.activity_level <= 1.0
    assert sig.source == "simulated"


def test_extract_full_observation():
    fe = FeatureEngine()
    typing = RawTypingEvents(
        timestamps=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
        backspaces=0,
        corrections=0,
        pauses=[],
    )
    interaction = RawInteractionEvents(
        message_lengths=[100],
        response_latencies=[2.0],
        repeated_questions=0,
        prompt_revisions=0,
        total_messages=1,
    )
    wearable = RawWearableSamples(heart_rate_bpm=[70.0], hrv_ms=[50.0])
    obs = fe.extract(typing=typing, interaction=interaction, wearable=wearable, timestamp=1.5)
    assert obs.timestamp == 1.5
    assert obs.typing.typing_speed is not None
    assert obs.interaction.message_length is not None
    assert obs.wearable.heart_rate is not None
