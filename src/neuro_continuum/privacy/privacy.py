"""Privacy boundary + abstract federated-learning interface.

The privacy boundary enforces the architectural separation between:

    raw signals  →  derived features  →  latent state  →  response policy

Sensitive raw signals MUST NOT be required by the central policy engine.
Only derived features and (optionally) the latent state cross the boundary.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from neuro_continuum.config.loader import PrivacyConfig
from neuro_continuum.data.observation import Observation
from neuro_continuum.features.engine import (
    RawInteractionEvents,
    RawTypingEvents,
    RawWearableSamples,
)
from neuro_continuum.features.engine import FeatureEngine
from neuro_continuum.state.latent_state import LatentState


# --------------------------------------------------------------------------- #
# Privacy boundary
# --------------------------------------------------------------------------- #


@dataclass
class PrivacyBoundary:
    """Enforces which artifacts may cross the local/central boundary.

    The boundary is policy-as-code: every privacy-relevant decision is
    explicit and auditable.
    """

    config: PrivacyConfig = field(default_factory=PrivacyConfig)
    _raw_seen_central: list[str] = field(default_factory=list)

    def can_send_raw_signals(self) -> bool:
        return bool(self.config.allow_central_raw_signals)

    def can_store_features(self) -> bool:
        return bool(self.config.feature_storage)

    def can_store_state(self) -> bool:
        return bool(self.config.state_storage)

    def can_store_raw(self) -> bool:
        return bool(self.config.raw_signal_storage)

    def filter_for_central(
        self,
        raw_typing: RawTypingEvents | None = None,
        raw_interaction: RawInteractionEvents | None = None,
        raw_wearable: RawWearableSamples | None = None,
        feature_engine: FeatureEngine | None = None,
        timestamp: float = 0.0,
    ) -> Observation:
        """Return what the central policy engine is allowed to see.

        If ``allow_central_raw_signals`` is False (the default), the central
        engine receives only the *derived* features — never the raw events.
        """
        fe = feature_engine or FeatureEngine()
        obs = fe.extract(
            typing=raw_typing,
            interaction=raw_interaction,
            wearable=raw_wearable,
            timestamp=timestamp,
        )
        if not self.can_send_raw_signals():
            # We only ever send the Observation (derived features), never raw events.
            # This is a no-op here, but the function name documents the contract.
            pass
        return obs

    def audit(self) -> dict[str, Any]:
        return {
            "raw_signal_storage": self.can_store_raw(),
            "feature_storage": self.can_store_features(),
            "state_storage": self.can_store_state(),
            "allow_central_raw_signals": self.can_send_raw_signals(),
            "raw_seen_central": list(self._raw_seen_central),
        }


# --------------------------------------------------------------------------- #
# Federated learning — research-prototype abstraction
# --------------------------------------------------------------------------- #


@runtime_checkable
class FederatedClient(Protocol):
    """Abstract interface for a federated-learning client.

    IMPORTANT
    ---------
    This is a *research prototype* abstraction. Real deployments require:

    - secure aggregation
    - differential privacy (DP-SGD or DP-FedAvg)
    - threat modelling (honest-but-curious server, gradient inversion attacks)
    - client identity protection
    - robustness to client drop-out

    The bundled ``SimulatedFederatedClient`` is a deterministic in-process
    simulation, NOT a real federated system. It exists to make ablation
    studies possible — not to be deployed.
    """

    client_id: str

    def local_step(self, global_state: dict[str, Any]) -> dict[str, Any]:
        """Perform a local update and return the new local state."""
        ...

    def submit_update(self) -> dict[str, Any]:
        """Return the local update to be aggregated by the server."""
        ...


@dataclass
class SimulatedFederatedClient:
    """A deterministic in-process federated client.

    Each client holds a private synthetic dataset and performs a simple
    averaged parameter update. No real gradient descent is performed —
    the goal is to demonstrate the *protocol*, not to train a real model.
    """

    client_id: str
    private_state: dict[str, float]
    _last_update: dict[str, float] = field(default_factory=dict)

    def local_step(self, global_state: dict[str, Any]) -> dict[str, Any]:
        # Simulate a local update: blend global state with private state.
        alpha = 0.3
        merged: dict[str, float] = {}
        for k, gv in global_state.items():
            pv = self.private_state.get(k, gv)
            merged[k] = (1.0 - alpha) * float(gv) + alpha * float(pv)
        self._last_update = merged
        return merged

    def submit_update(self) -> dict[str, Any]:
        return dict(self._last_update)


def fed_avg(client_updates: list[dict[str, Any]]) -> dict[str, Any]:
    """Standard FedAvg aggregation: element-wise mean over clients."""
    if not client_updates:
        return {}
    keys = client_updates[0].keys()
    out: dict[str, float] = {}
    for k in keys:
        vals = [float(cu.get(k, 0.0)) for cu in client_updates]
        out[k] = sum(vals) / len(vals)
    return out


__all__ = [
    "PrivacyBoundary",
    "FederatedClient",
    "SimulatedFederatedClient",
    "fed_avg",
]
