"""Tests for the synthetic data generator."""
from __future__ import annotations

from neuro_continuum.data.synthetic import (
    SyntheticGeneratorConfig,
    SyntheticInteractionGenerator,
)


def test_generator_produces_users():
    gen = SyntheticInteractionGenerator()
    users = gen.generate_dataset(n_users=5)
    assert len(users) == 5
    for trace in users:
        assert trace.synthetic is True
        assert len(trace.interactions) > 0
        for step in trace.interactions:
            assert step.synthetic is True
            # Ground truth state must be valid.
            v = step.ground_truth_state.to_vector()
            assert v.shape == (6,)
            assert (v >= 0).all() and (v <= 1).all()


def test_generator_deterministic_with_seed():
    cfg1 = SyntheticGeneratorConfig(seed=123, n_users=3)
    cfg2 = SyntheticGeneratorConfig(seed=123, n_users=3)
    g1 = SyntheticInteractionGenerator(cfg1)
    g2 = SyntheticInteractionGenerator(cfg2)
    t1 = g1.generate_dataset()
    t2 = g2.generate_dataset()
    assert t1[0].user.user_id == t2[0].user.user_id
    assert t1[0].interactions[0].ground_truth_state.cognitive_load == \
           t2[0].interactions[0].ground_truth_state.cognitive_load


def test_generator_applies_missingness():
    cfg = SyntheticGeneratorConfig(seed=42, n_users=5, missing_rate=0.5)
    gen = SyntheticInteractionGenerator(cfg)
    traces = gen.generate_dataset()
    # With 50% missingness, at least some observations should have None fields.
    found_missing = False
    for trace in traces:
        for step in trace.interactions:
            if step.observation.typing.typing_speed is None or \
               step.observation.wearable.heart_rate is None:
                found_missing = True
                break
        if found_missing:
            break
    assert found_missing, "Expected at least some missing signals with missing_rate=0.5"


def test_generator_trace_length():
    cfg = SyntheticGeneratorConfig(seed=42, n_users=2, interactions_per_user=10)
    gen = SyntheticInteractionGenerator(cfg)
    traces = gen.generate_dataset()
    assert all(len(t.interactions) == 10 for t in traces)


def test_synthetic_data_explicitly_tagged():
    gen = SyntheticInteractionGenerator()
    traces = gen.generate_dataset(n_users=2)
    for t in traces:
        assert t.synthetic is True
