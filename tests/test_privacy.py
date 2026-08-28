"""Tests for the privacy layer."""
from __future__ import annotations

import pytest

from neuro_continuum.config.loader import PrivacyConfig
from neuro_continuum.features import (
    FeatureEngine,
    RawInteractionEvents,
    RawTypingEvents,
    RawWearableSamples,
)
from neuro_continuum.privacy import (
    PrivacyBoundary,
    SimulatedFederatedClient,
    fed_avg,
)


def test_default_boundary_blocks_raw_central_access():
    b = PrivacyBoundary()
    assert b.can_send_raw_signals() is False
    assert b.can_store_features() is True
    assert b.can_store_state() is True
    assert b.can_store_raw() is False


def test_filter_for_central_returns_observation_not_raw():
    b = PrivacyBoundary()
    fe = FeatureEngine()
    obs = b.filter_for_central(
        raw_typing=RawTypingEvents(timestamps=[0.0, 0.1, 0.2], backspaces=0, corrections=0, pauses=[]),
        raw_interaction=RawInteractionEvents(message_lengths=[100], response_latencies=[1.0],
                                             repeated_questions=0, prompt_revisions=0, total_messages=1),
        raw_wearable=RawWearableSamples(heart_rate_bpm=[70.0], hrv_ms=[50.0]),
        feature_engine=fe,
        timestamp=1.0,
    )
    # The central side gets a derived Observation — it does NOT get raw events.
    assert obs.typing.typing_speed is not None
    assert obs.interaction.message_length is not None
    assert obs.wearable.heart_rate is not None


def test_audit_lists_current_policy():
    b = PrivacyBoundary(config=PrivacyConfig(raw_signal_storage=False, feature_storage=True))
    audit = b.audit()
    assert "raw_signal_storage" in audit
    assert audit["feature_storage"] is True


def test_simulated_federated_client_protocol():
    c = SimulatedFederatedClient(client_id="c1", private_state={"w": 0.5})
    new_state = c.local_step({"w": 0.0})
    assert "w" in new_state
    update = c.submit_update()
    assert update == new_state


def test_fed_avg_simple():
    out = fed_avg([
        {"w": 1.0, "b": 0.0},
        {"w": 3.0, "b": 4.0},
    ])
    assert out["w"] == 2.0
    assert out["b"] == 2.0


def test_fed_avg_empty():
    assert fed_avg([]) == {}


def test_federated_client_is_protocol():
    """SimulatedFederatedClient should satisfy the FederatedClient Protocol."""
    from neuro_continuum.privacy import FederatedClient
    c = SimulatedFederatedClient(client_id="c1", private_state={"w": 0.5})
    assert isinstance(c, FederatedClient)
