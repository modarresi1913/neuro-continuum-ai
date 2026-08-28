"""Policy objective and response-context container.

The policy objective is the *conceptual* utility function the system
optimises when selecting a response policy:

    π* = argmax_π [ Utility(π)
                    − λ₁ · CognitiveLoad(π)
                    − λ₂ · Risk(π)
                    − λ₃ · UncertaintyPenalty(π) ]

This module exposes:

- ``ResponseContext`` — everything an expert needs to produce a response.
- ``Response``        — the produced response with provenance metadata.
- ``PolicyObjective`` — evaluates a candidate policy against the objective.

The objective is intentionally *transparent* and *lightweight*. It is NOT
a learned reward model — every term has a closed-form, auditable definition.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

from neuro_continuum.router.router import PolicyMode
from neuro_continuum.state.latent_state import LatentState


# --------------------------------------------------------------------------- #
# Response / context containers
# --------------------------------------------------------------------------- #


@dataclass
class ResponseContext:
    """Everything an expert needs to produce a response."""

    prompt: str
    state: LatentState
    mode: PolicyMode
    memory_summary: str = ""
    adaptation_note: str = ""


@dataclass
class Response:
    """A produced response with provenance metadata."""

    text: str
    mode: PolicyMode
    state: LatentState
    adaptation_note: str
    objective_value: float = 0.0
    safety_checked: bool = False
    safety_violations: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Objective
# --------------------------------------------------------------------------- #


class PolicyObjectiveConfig(BaseModel):
    lambda_cognitive_load: float = Field(default=0.25, ge=0.0)
    lambda_risk: float = Field(default=0.35, ge=0.0)
    lambda_uncertainty: float = Field(default=0.20, ge=0.0)


# Per-mode heuristic utility, risk and cognitive-load profiles.
# These numbers are research defaults, not fitted values.
_MODE_PROFILE: dict[PolicyMode, dict[str, float]] = {
    PolicyMode.NEUTRAL:              {"utility": 0.50, "cognitive_load": 0.50, "risk": 0.10},
    PolicyMode.DEEP_REASONING:       {"utility": 0.85, "cognitive_load": 0.80, "risk": 0.15},
    PolicyMode.LOW_COGNITIVE_LOAD:   {"utility": 0.70, "cognitive_load": 0.20, "risk": 0.10},
    PolicyMode.STRUCTURED_ASSISTANCE:{"utility": 0.75, "cognitive_load": 0.45, "risk": 0.10},
    PolicyMode.CLARIFICATION:        {"utility": 0.55, "cognitive_load": 0.30, "risk": 0.05},
    PolicyMode.SAFETY_CAUTION:       {"utility": 0.60, "cognitive_load": 0.35, "risk": 0.02},
}


class PolicyObjective:
    """Evaluates candidate policy modes against the objective function."""

    def __init__(self, config: PolicyObjectiveConfig | None = None) -> None:
        self.config = config or PolicyObjectiveConfig()

    def score(self, mode: PolicyMode, state: LatentState) -> float:
        """Return the objective value for a (mode, state) pair."""
        profile = _MODE_PROFILE.get(mode, _MODE_PROFILE[PolicyMode.NEUTRAL])
        utility = profile["utility"]
        cog_load = profile["cognitive_load"]
        risk = profile["risk"]

        # State-conditioned adjustments:
        # - If user is already at high cognitive load, penalise high-cog-load modes.
        cog_load_penalty = cog_load * (0.5 + 0.5 * state.cognitive_load)
        # - If estimator is uncertain, penalise confident / high-stakes modes.
        uncertainty_penalty = (1.0 - state.confidence) * (1.0 if mode != PolicyMode.NEUTRAL else 0.2)
        # - Risk scales with arousal.
        risk_adjusted = risk * (0.5 + 0.5 * state.arousal)

        value = (
            utility
            - self.config.lambda_cognitive_load * cog_load_penalty
            - self.config.lambda_risk * risk_adjusted
            - self.config.lambda_uncertainty * uncertainty_penalty
        )
        return float(value)

    def best(
        self, candidate_modes: list[PolicyMode], state: LatentState
    ) -> tuple[PolicyMode, float]:
        """Return the (mode, score) with the highest objective value."""
        if not candidate_modes:
            return PolicyMode.NEUTRAL, self.score(PolicyMode.NEUTRAL, state)
        best_mode = candidate_modes[0]
        best_score = self.score(best_mode, state)
        for m in candidate_modes[1:]:
            s = self.score(m, state)
            if s > best_score:
                best_mode = m
                best_score = s
        return best_mode, best_score


__all__ = [
    "ResponseContext",
    "Response",
    "PolicyObjective",
    "PolicyObjectiveConfig",
]
