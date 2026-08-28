"""Context Router — uncertainty-aware policy selector.

The router decides which *policy mode* the system should operate in, given
the current latent state, the textual task context, and the longitudinal
memory.

Critical design principle
-------------------------
**If the estimator's confidence is below a configurable threshold, the
router MUST fall back to the neutral policy.** Over-personalising on an
uncertain estimate is forbidden by design.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from pydantic import BaseModel, Field

from neuro_continuum.state.latent_state import LatentState


class PolicyMode(str, Enum):
    """Possible response-policy modes the router can select."""

    NEUTRAL = "NEUTRAL"                          # safe default, no adaptation
    DEEP_REASONING = "DEEP_REASONING"            # long-form, technical
    LOW_COGNITIVE_LOAD = "LOW_COGNITIVE_LOAD"    # concise, prioritised
    STRUCTURED_ASSISTANCE = "STRUCTURED_ASSISTANCE"  # step-by-step scaffolding
    CLARIFICATION = "CLARIFICATION"              # ask for clarification
    SAFETY_CAUTION = "SAFETY_CAUTION"            # conservative, high-stakes


@dataclass
class RouterDecision:
    """The output of a routing call."""

    mode: PolicyMode
    confidence: float                       # estimator confidence at decision time
    reason: str                             # human-readable explanation
    fallback: bool = False                  # True if decision is the safe default
    scores: dict[str, float] | None = None  # per-mode soft scores (debug)


class RouterConfigModel(BaseModel):
    confidence_threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    friction_threshold: float = Field(default=0.65, ge=0.0, le=1.0)
    complexity_threshold: float = Field(default=0.65, ge=0.0, le=1.0)
    uncertainty_threshold: float = Field(default=0.65, ge=0.0, le=1.0)
    safety_caution_zone: float = Field(default=0.85, ge=0.0, le=1.0)


class ContextRouter:
    """Selects a ``PolicyMode`` from a latent state.

    The router is intentionally rule-based and transparent. There is no
    learned classifier — every decision is explainable.
    """

    def __init__(self, config: RouterConfigModel | None = None) -> None:
        self.config = config or RouterConfigModel()

    def route(
        self,
        state: LatentState,
        task_complexity_override: float | None = None,
        memory_signal: float | None = None,
    ) -> RouterDecision:
        """Route a latent state to a policy mode.

        Parameters
        ----------
        state
            The current latent interaction state.
        task_complexity_override
            Optional external estimate of task complexity in ``[0, 1]``.
        memory_signal
            Optional scalar summarising longitudinal memory (e.g. historical
            preference for concise responses). Currently informational only.
        """
        # --- Uncertainty guard ------------------------------------------------
        if state.confidence < self.config.confidence_threshold:
            return RouterDecision(
                mode=PolicyMode.NEUTRAL,
                confidence=state.confidence,
                reason=(
                    f"Estimator confidence {state.confidence:.2f} below threshold "
                    f"{self.config.confidence_threshold:.2f}; reverting to NEUTRAL policy "
                    "to avoid over-personalisation on an uncertain estimate."
                ),
                fallback=True,
            )

        # --- Compute soft scores per mode ------------------------------------
        scores: dict[str, float] = {
            PolicyMode.DEEP_REASONING.value: 0.0,
            PolicyMode.LOW_COGNITIVE_LOAD.value: 0.0,
            PolicyMode.STRUCTURED_ASSISTANCE.value: 0.0,
            PolicyMode.CLARIFICATION.value: 0.0,
            PolicyMode.SAFETY_CAUTION.value: 0.0,
        }

        # Deep reasoning prefers low friction + high task complexity.
        complexity = task_complexity_override if task_complexity_override is not None else state.task_complexity
        scores[PolicyMode.DEEP_REASONING.value] = (
            0.4 * complexity + 0.3 * (1.0 - state.interaction_friction) + 0.3 * state.confidence
        )

        # Low cognitive load prefers high friction + high cognitive load.
        scores[PolicyMode.LOW_COGNITIVE_LOAD.value] = (
            0.5 * state.interaction_friction + 0.3 * state.cognitive_load + 0.2 * (1.0 - complexity)
        )

        # Structured assistance prefers moderate complexity + moderate friction.
        scores[PolicyMode.STRUCTURED_ASSISTANCE.value] = (
            0.4 * complexity + 0.4 * state.interaction_friction + 0.2 * state.uncertainty
        )

        # Clarification prefers high uncertainty.
        scores[PolicyMode.CLARIFICATION.value] = (
            0.6 * state.uncertainty + 0.2 * state.interaction_friction + 0.2 * (1.0 - state.confidence)
        )

        # Safety caution when arousal/uncertainty are extremely high.
        risk_signal = 0.5 * state.arousal + 0.5 * state.uncertainty
        if risk_signal >= self.config.safety_caution_zone:
            return RouterDecision(
                mode=PolicyMode.SAFETY_CAUTION,
                confidence=state.confidence,
                reason=(
                    f"Risk signal {risk_signal:.2f} entered the safety-caution zone "
                    f"(>= {self.config.safety_caution_zone:.2f}). Selecting SAFETY_CAUTION."
                ),
                scores=scores,
            )

        # --- Argmax ----------------------------------------------------------
        best_mode_str = max(scores, key=scores.get)  # type: ignore[arg-type]
        best_mode = PolicyMode(best_mode_str)
        best_score = scores[best_mode_str]

        # If the best mode barely beats NEUTRAL, stay NEUTRAL.
        # (NEUTRAL is implicitly scored at the confidence threshold.)
        neutral_baseline = self.config.confidence_threshold
        if best_score < neutral_baseline:
            return RouterDecision(
                mode=PolicyMode.NEUTRAL,
                confidence=state.confidence,
                reason=(
                    f"No mode clearly dominates the neutral baseline "
                    f"({best_score:.2f} < {neutral_baseline:.2f}). Staying NEUTRAL."
                ),
                fallback=True,
                scores=scores,
            )

        reason = self._explain(best_mode, state)
        return RouterDecision(
            mode=best_mode,
            confidence=state.confidence,
            reason=reason,
            scores=scores,
        )

    # ------------------------------------------------------------------ #
    def _explain(self, mode: PolicyMode, state: LatentState) -> str:
        if mode == PolicyMode.DEEP_REASONING:
            return (
                "Task complexity appears high and interaction friction is low; "
                "selecting DEEP_REASONING for thorough analysis."
            )
        if mode == PolicyMode.LOW_COGNITIVE_LOAD:
            return (
                "Higher interaction friction and cognitive load detected; "
                "selecting LOW_COGNITIVE_LOAD to reduce processing demand. "
                "This is a probabilistic estimate, not a diagnosis."
            )
        if mode == PolicyMode.STRUCTURED_ASSISTANCE:
            return (
                "Moderate friction and complexity detected; selecting "
                "STRUCTURED_ASSISTANCE to scaffold the response step-by-step."
            )
        if mode == PolicyMode.CLARIFICATION:
            return (
                "Higher uncertainty detected; selecting CLARIFICATION to "
                "ask for disambiguation before committing to an answer."
            )
        if mode == PolicyMode.SAFETY_CAUTION:
            return (
                "High arousal/uncertainty detected; selecting SAFETY_CAUTION "
                "for a conservative, well-hedged response."
            )
        return "NEUTRAL policy selected."


__all__ = [
    "PolicyMode",
    "RouterDecision",
    "RouterConfigModel",
    "ContextRouter",
]


# Backwards-compatible alias used elsewhere in the package.
RouterConfig = RouterConfigModel
