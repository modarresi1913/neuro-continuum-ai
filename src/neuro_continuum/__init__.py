"""
Neuro-Continuum
================

An experimental architecture for context-adaptive AI that estimates probabilistic
interaction states and dynamically selects safer, more useful response policies.

Core principle
--------------
Adaptation ≠ Diagnosis
Personalization ≠ Determinism
Context → Policy Adaptation, NOT Human Classification

Public API
----------
- ``LatentState``               – probabilistic interaction state container
- ``Observation``              – observable interaction signals
- ``StateEstimator``           – Bayesian state-space estimator
- ``ContextRouter``            – uncertainty-aware policy selector
- ``ExpertPolicy`` / experts   – mixture-of-experts policy layer
- ``SafetyGuard``              – epistemic guardrail layer
- ``SyntheticInteractionGenerator`` – synthetic data generator
- ``LongitudinalMemory``       – user-controlled longitudinal memory
- ``FederatedClient``          – abstract federated learning interface
"""

from neuro_continuum.state import LatentState, StateEstimator, StateEstimatorConfig
from neuro_continuum.data import Observation, ObservationSchema
from neuro_continuum.features import FeatureEngine, BehavioralFeatures, WearableFeatures
from neuro_continuum.router import ContextRouter, RouterConfig, PolicyMode
from neuro_continuum.experts import Expert, ExpertRegistry, ExpertPolicy
from neuro_continuum.policy import PolicyObjective, PolicyObjectiveConfig, ResponseContext, Response
from neuro_continuum.privacy import PrivacyBoundary, FederatedClient
from neuro_continuum.safety import SafetyGuard, SafetyViolation
from neuro_continuum.data.synthetic import SyntheticInteractionGenerator, SyntheticUser
from neuro_continuum.memory import LongitudinalMemory, MemoryEntry
from neuro_continuum.evaluation import evaluate_run, BenchmarkReport

__version__ = "0.1.0"
__all__ = [
    "LatentState",
    "StateEstimator",
    "StateEstimatorConfig",
    "Observation",
    "ObservationSchema",
    "FeatureEngine",
    "BehavioralFeatures",
    "WearableFeatures",
    "ContextRouter",
    "RouterConfig",
    "PolicyMode",
    "Expert",
    "ExpertRegistry",
    "ExpertPolicy",
    "PolicyObjective",
    "PolicyObjectiveConfig",
    "ResponseContext",
    "Response",
    "PrivacyBoundary",
    "FederatedClient",
    "SafetyGuard",
    "SafetyViolation",
    "SyntheticInteractionGenerator",
    "SyntheticUser",
    "LongitudinalMemory",
    "MemoryEntry",
    "BenchmarkReport",
    "evaluate_run",
    "__version__",
]
