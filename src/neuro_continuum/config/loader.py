"""Central configuration loader for Neuro-Continuum.

Reads YAML configs (``configs/default.yaml`` and ``configs/research.yaml``),
validates them with pydantic, and exposes typed access throughout the package.
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator

# --------------------------------------------------------------------------- #
# Config sub-models
# --------------------------------------------------------------------------- #


class StateConfig(BaseModel):
    smoothing_alpha: float = 0.3
    prior_mean: list[float] = Field(default_factory=lambda: [0.4, 0.4, 0.3, 0.4, 0.4, 0.7])
    prior_var: float = 0.05
    observation_noise: float = 0.04
    transition_var: float = 0.02
    missing_signal_imputation: Literal["last_known", "prior", "zero"] = "last_known"


class FeaturesTypingConfig(BaseModel):
    window_seconds: int = 30
    min_keystrokes: int = 5


class FeaturesInteractionConfig(BaseModel):
    history_window: int = 8


class FeaturesWearableConfig(BaseModel):
    enabled: bool = False


class FeaturesConfig(BaseModel):
    typing: FeaturesTypingConfig = Field(default_factory=FeaturesTypingConfig)
    interaction: FeaturesInteractionConfig = Field(default_factory=FeaturesInteractionConfig)
    wearable: FeaturesWearableConfig = Field(default_factory=FeaturesWearableConfig)


class RouterConfig(BaseModel):
    confidence_threshold: float = 0.55
    friction_threshold: float = 0.65
    complexity_threshold: float = 0.65
    uncertainty_threshold: float = 0.65
    safety_caution_zone: float = 0.85

    @field_validator("confidence_threshold")
    @classmethod
    def _check_threshold(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("confidence_threshold must be in [0, 1]")
        return v


class PolicyObjectiveConfig(BaseModel):
    lambda_cognitive_load: float = 0.25
    lambda_risk: float = 0.35
    lambda_uncertainty: float = 0.20


class MemoryConfig(BaseModel):
    enabled: bool = True
    max_entries: int = 200
    decay_half_life_steps: int = 50


class PrivacyConfig(BaseModel):
    raw_signal_storage: bool = False
    feature_storage: bool = True
    state_storage: bool = True
    allow_central_raw_signals: bool = False


class SafetyConfig(BaseModel):
    enforce_no_medical_diagnosis: bool = True
    enforce_no_biological_determinism: bool = True
    enforce_no_sensitive_profiling: bool = True
    enforce_transparency: bool = True
    enforce_user_agency: bool = True
    forbidden_labels: list[str] = Field(default_factory=list)


class FederationConfig(BaseModel):
    enabled: bool = False
    num_clients: int = 5
    rounds: int = 3
    note: str = "Research prototype only."


class ExperimentsConfig(BaseModel):
    synthetic_users: int = 100
    interactions_per_user: int = 20
    bootstrap_iterations: int = 200


class ProjectConfig(BaseModel):
    name: str = "neuro-continuum"
    version: str = "0.1.0"
    seed: int = 42


class NeuroContinuumConfig(BaseModel):
    """Top-level typed configuration."""

    project: ProjectConfig = Field(default_factory=ProjectConfig)
    state: StateConfig = Field(default_factory=StateConfig)
    features: FeaturesConfig = Field(default_factory=FeaturesConfig)
    router: RouterConfig = Field(default_factory=RouterConfig)
    policy: PolicyObjectiveConfig = Field(default_factory=PolicyObjectiveConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    privacy: PrivacyConfig = Field(default_factory=PrivacyConfig)
    safety: SafetyConfig = Field(default_factory=SafetyConfig)
    federation: FederationConfig = Field(default_factory=FederationConfig)
    experiments: ExperimentsConfig = Field(default_factory=ExperimentsConfig)


# --------------------------------------------------------------------------- #
# Loader
# --------------------------------------------------------------------------- #

_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "default.yaml"


def load_config(path: str | Path | None = None) -> NeuroContinuumConfig:
    """Load a YAML config and validate it.

    Parameters
    ----------
    path
        Path to a YAML config. If ``None``, the bundled ``configs/default.yaml``
        is loaded.
    """
    if path is None:
        path = _DEFAULT_CONFIG_PATH
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    # Support `defaults_from:` by merging with the default config first.
    parent = raw.pop("defaults_from", None)
    if parent:
        base = load_config(_DEFAULT_CONFIG_PATH)
        base_dict = base.model_dump()
        # Deep-ish merge: top-level keys override.
        for k, v in raw.items():
            if isinstance(v, dict) and isinstance(base_dict.get(k), dict):
                base_dict[k].update(v)
            else:
                base_dict[k] = v
        return NeuroContinuumConfig(**base_dict)

    return NeuroContinuumConfig(**raw)


__all__ = [
    "NeuroContinuumConfig",
    "ProjectConfig",
    "StateConfig",
    "FeaturesConfig",
    "RouterConfig",
    "PolicyObjectiveConfig",
    "MemoryConfig",
    "PrivacyConfig",
    "SafetyConfig",
    "FederationConfig",
    "ExperimentsConfig",
    "load_config",
]
