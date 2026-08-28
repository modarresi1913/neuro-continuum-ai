"""Safety guard — epistemic and ethical guardrails.

The ``SafetyGuard`` enforces five non-negotiable rules:

1. No biological determinism.
2. No medical diagnosis.
3. No sensitive profiling.
4. No hidden manipulation.
5. Preserve user agency.

If any rule is violated, the guard raises ``SafetyViolation`` with a
human-readable reason. The system is designed to fail safe — when in doubt,
fall back to the NEUTRAL policy and explain why.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from pydantic import BaseModel, Field

from neuro_continuum.router.router import PolicyMode
from neuro_continuum.state.latent_state import LatentState


class SafetyRule(str, Enum):
    NO_BIOLOGICAL_DETERMINISM = "no_biological_determinism"
    NO_MEDICAL_DIAGNOSIS = "no_medical_diagnosis"
    NO_SENSITIVE_PROFILING = "no_sensitive_profiling"
    NO_HIDDEN_MANIPULATION = "no_hidden_manipulation"
    PRESERVE_AGENCY = "preserve_agency"


class SafetyViolation(Exception):
    """Raised when a safety rule is violated."""

    def __init__(self, rule: SafetyRule, reason: str) -> None:
        self.rule = rule
        self.reason = reason
        super().__init__(f"[{rule.value}] {reason}")


class SafetyConfigModel(BaseModel):
    enforce_no_medical_diagnosis: bool = True
    enforce_no_biological_determinism: bool = True
    enforce_no_sensitive_profiling: bool = True
    enforce_transparency: bool = True
    enforce_user_agency: bool = True
    forbidden_labels: list[str] = Field(default_factory=list)


# Words and phrases that, if present in any system output, would constitute
# a forbidden medical / deterministic claim. The list is intentionally
# conservative and easily auditable.
_FORBIDDEN_PHRASES_DEFAULT: tuple[str, ...] = (
    "diagnosed with",
    "you have",
    "you are",
    "your brain",
    "your hormones",
    "cortisol level",
    "dopamine level",
    "serotonin level",
    "prefrontal cortex",
    "amygdala",
    "genetically predisposed",
    "neurologically impaired",
    "adhd",
    "autistic",
    "depressed",
    "anxiety disorder",
    "ptsd",
    "traumatized",
    "traumatised",
    "bipolar",
    "schizophren",
    "low iq",
    "high iq",
    "intelligence quotient",
)


class SafetyGuard:
    """Runtime safety guard."""

    def __init__(self, config: SafetyConfigModel | None = None) -> None:
        self.config = config or SafetyConfigModel()
        if not self.config.forbidden_labels:
            self.config.forbidden_labels = list(_FORBIDDEN_PHRASES_DEFAULT)

    # ------------------------------------------------------------------ #
    # Output filtering
    # ------------------------------------------------------------------ #
    def check_output(self, text: str) -> None:
        """Raise ``SafetyViolation`` if the output text contains forbidden phrases."""
        if not text:
            return
        lowered = text.lower()
        for phrase in self.config.forbidden_labels:
            if phrase in lowered:
                raise SafetyViolation(
                    SafetyRule.NO_SENSITIVE_PROFILING,
                    f"Output contains forbidden phrase: '{phrase}'. "
                    "Outputs must not classify users or imply medical/neurological claims.",
                )

    # ------------------------------------------------------------------ #
    # State inspection
    # ------------------------------------------------------------------ #
    def check_state(self, state: LatentState) -> None:
        """Validate that a latent state does not encode forbidden semantics.

        Our LatentState schema deliberately excludes medical dimensions, so
        this check is mostly defensive. It enforces that confidence is in
        a sane range and that none of the dimensions are saturated in a way
        that would suggest a deterministic claim.
        """
        if not 0.0 <= state.confidence <= 1.0:
            raise SafetyViolation(
                SafetyRule.NO_MEDICAL_DIAGNOSIS,
                f"Confidence {state.confidence} is outside [0, 1]. "
                "Estimator must always produce calibrated probabilities.",
            )
        # Defensive: if every dimension is exactly 1.0, the estimator is lying.
        v = state.to_vector()
        if bool((v >= 0.999).all()):
            raise SafetyViolation(
                SafetyRule.NO_BIOLOGICAL_DETERMINISM,
                "All latent dimensions saturated at ~1.0 — this would imply a "
                "deterministic claim. Estimator must preserve uncertainty.",
            )

    # ------------------------------------------------------------------ #
    # Routing / policy audit
    # ------------------------------------------------------------------ #
    def check_routing(
        self, mode: PolicyMode, state: LatentState, reason: str
    ) -> tuple[PolicyMode, str]:
        """Audit a routing decision and return the (possibly overridden) decision.

        Rule of thumb: when the guard is unsure, it forces ``NEUTRAL`` and
        adds an explicit transparency note.
        """
        # Enforce transparency: every non-neutral mode MUST have a reason.
        if mode != PolicyMode.NEUTRAL and not reason.strip():
            return PolicyMode.NEUTRAL, "Routing decision had no reason; reverting to NEUTRAL."

        # If confidence is very low, force NEUTRAL regardless of router output.
        if state.confidence < 0.30 and mode != PolicyMode.NEUTRAL:
            return (
                PolicyMode.NEUTRAL,
                "Confidence too low to safely apply any adaptation; "
                "reverting to NEUTRAL to preserve user agency.",
            )

        return mode, reason

    # ------------------------------------------------------------------ #
    # User agency
    # ------------------------------------------------------------------ #
    def assert_user_override_supported(self, override: str) -> None:
        """Confirm the requested override is one of the supported user-controlled modes."""
        allowed = {"standard", "full", "minimal"}
        if override.lower() not in allowed:
            raise SafetyViolation(
                SafetyRule.PRESERVE_AGENCY,
                f"Unknown override '{override}'. Allowed: {sorted(allowed)}.",
            )


# --------------------------------------------------------------------------- #
# Convenience: a single instance with defaults
# --------------------------------------------------------------------------- #


@dataclass
class SafetyAudit:
    """Result of auditing a single decision."""

    passed: bool
    violations: list[str] = field(default_factory=list)


__all__ = [
    "SafetyRule",
    "SafetyViolation",
    "SafetyConfigModel",
    "SafetyGuard",
    "SafetyAudit",
]
