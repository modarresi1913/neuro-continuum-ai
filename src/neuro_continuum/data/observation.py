"""Observable interaction signals.

These are the inputs the system actually sees. They NEVER include direct
biological readouts (no cortisol, no dopamine, no PFC activity). Wearable
signals — when present — are *contextual* and are explicitly tagged as
indirect proxies.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

# --------------------------------------------------------------------------- #
# Typing / behavioral
# --------------------------------------------------------------------------- #


class TypingSignals(BaseModel):
    """Behavioral signals derived from typing dynamics over a short window.

    All fields are optional — real systems frequently have missing windows.
    Values are normalised to ``[0, 1]`` where applicable.
    """

    typing_speed: float | None = Field(default=None, ge=0.0, le=1.0)
    backspace_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    pause_duration: float | None = Field(default=None, ge=0.0, le=1.0)
    correction_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    burstiness: float | None = Field(default=None, ge=0.0, le=1.0)


class InteractionSignals(BaseModel):
    """Signals derived from message-level interaction history."""

    message_length: float | None = Field(default=None, ge=0.0, le=1.0)
    response_latency: float | None = Field(default=None, ge=0.0, le=1.0)
    repeated_questions: float | None = Field(default=None, ge=0.0, le=1.0)
    prompt_revision_rate: float | None = Field(default=None, ge=0.0, le=1.0)


class WearableSignals(BaseModel):
    """Optional wearable-derived contextual signals.

    IMPORTANT
    ---------
    These are NOT direct measurements of hormones, neurotransmitters, or
    neurological activity. They are noisy, indirect contextual proxies.
    The system treats them as additional observable inputs and explicitly
    refuses to map them deterministically to biological states.
    """

    heart_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    hrv: float | None = Field(default=None, ge=0.0, le=1.0)
    sleep_duration: float | None = Field(default=None, ge=0.0, le=1.0)
    activity_level: float | None = Field(default=None, ge=0.0, le=1.0)
    source: Literal["unknown", "user_provided", "simulated"] = "unknown"


class ObservationSchema(BaseModel):
    """A single observation frame — the input to the state estimator."""

    timestamp: float = Field(..., description="Monotonic time stamp (seconds).")
    typing: TypingSignals = Field(default_factory=TypingSignals)
    interaction: InteractionSignals = Field(default_factory=InteractionSignals)
    wearable: WearableSignals = Field(default_factory=WearableSignals)

    @model_validator(mode="after")
    def _check_timestamp(self) -> "Observation":
        if self.timestamp < 0:
            raise ValueError("timestamp must be >= 0")
        return self


# Aliases for ergonomics
Observation = ObservationSchema

__all__ = [
    "TypingSignals",
    "InteractionSignals",
    "WearableSignals",
    "Observation",
    "ObservationSchema",
]
