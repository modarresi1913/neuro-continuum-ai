"""Feature engine — derives normalised features from raw interaction signals.

The feature engine is the *only* place where raw signals (keystroke events,
message timestamps, wearable samples) are converted into the normalised
``[0, 1]`` channels consumed by the state estimator.

Design rules
------------
- Every output channel is normalised to ``[0, 1]``.
- Every channel can be ``None`` (missing).
- No biological determinism — outputs are behavioural proxies only.
- Wearable signals are explicitly tagged as ``simulated`` in research mode.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from neuro_continuum.data.observation import (
    InteractionSignals,
    Observation,
    TypingSignals,
    WearableSignals,
)
from neuro_continuum.utils.common import clip01, sigmoid

# --------------------------------------------------------------------------- #
# Raw input containers
# --------------------------------------------------------------------------- #


@dataclass
class RawTypingEvents:
    """Raw keystroke event log over a short window.

    Attributes
    ----------
    timestamps
        Sorted ascending timestamps of keystroke events (seconds).
    backspaces
        Number of backspace / delete events in the window.
    corrections
        Number of correction events (e.g. typing then deleting then retyping).
    pauses
        List of inter-keystroke gaps longer than ``pause_threshold`` seconds.
    """

    timestamps: list[float] = field(default_factory=list)
    backspaces: int = 0
    corrections: int = 0
    pauses: list[float] = field(default_factory=list)


@dataclass
class RawInteractionEvents:
    """Raw message-level interaction events."""

    message_lengths: list[int] = field(default_factory=list)
    response_latencies: list[float] = field(default_factory=list)
    repeated_questions: int = 0
    prompt_revisions: int = 0
    total_messages: int = 0


@dataclass
class RawWearableSamples:
    """Raw wearable samples (optional)."""

    heart_rate_bpm: list[float] = field(default_factory=list)
    hrv_ms: list[float] = field(default_factory=list)
    sleep_hours: float | None = None
    activity_steps_per_min: list[float] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Normalisation helpers
# --------------------------------------------------------------------------- #

# Reference ranges for normalisation. Calibrated conservatively so that
# typical user behaviour lands around 0.3-0.6.
_TYPING_SPEED_REF_WPM = 60.0      # 60 wpm -> 0.5
_PAUSE_REF_S = 2.0                # 2s pause -> 0.5
_MSG_LEN_REF_CHARS = 200.0
_LATENCY_REF_S = 8.0
_HR_REF_BPM = (50.0, 110.0)       # min, max -> 0..1
_HRV_REF_MS = (20.0, 80.0)
_SLEEP_REF_H = (4.0, 9.0)
_ACTIVITY_REF = 120.0             # steps/min


def _mean(xs: Sequence[float]) -> float | None:
    if not xs:
        return None
    return float(sum(xs) / len(xs))


def _rate(n: int, total: int) -> float | None:
    if total <= 0:
        return None
    return clip01(n / total)


# --------------------------------------------------------------------------- #
# Derived feature containers
# --------------------------------------------------------------------------- #


@dataclass
class BehavioralFeatures:
    typing_speed: float | None
    backspace_rate: float | None
    pause_duration: float | None
    correction_rate: float | None
    burstiness: float | None
    message_length: float | None
    response_latency: float | None
    repeated_questions: float | None
    prompt_revision_rate: float | None

    def to_typing_signals(self) -> TypingSignals:
        return TypingSignals(
            typing_speed=self.typing_speed,
            backspace_rate=self.backspace_rate,
            pause_duration=self.pause_duration,
            correction_rate=self.correction_rate,
            burstiness=self.burstiness,
        )

    def to_interaction_signals(self) -> InteractionSignals:
        return InteractionSignals(
            message_length=self.message_length,
            response_latency=self.response_latency,
            repeated_questions=self.repeated_questions,
            prompt_revision_rate=self.prompt_revision_rate,
        )


@dataclass
class WearableFeatures:
    heart_rate: float | None
    hrv: float | None
    sleep_duration: float | None
    activity_level: float | None
    source: str = "unknown"

    def to_wearable_signals(self) -> WearableSignals:
        return WearableSignals(
            heart_rate=self.heart_rate,
            hrv=self.hrv,
            sleep_duration=self.sleep_duration,
            activity_level=self.activity_level,
            source=self.source,  # type: ignore[arg-type]
        )


# --------------------------------------------------------------------------- #
# Feature engine
# --------------------------------------------------------------------------- #


class FeatureEngine:
    """Converts raw events into normalised features wrapped in an ``Observation``."""

    def extract_typing(self, raw: RawTypingEvents) -> TypingSignals:
        n_keys = len(raw.timestamps)
        if n_keys < 2:
            return TypingSignals()

        # typing_speed: keys per second -> normalised against 5 keys/s (=300 wpm).
        duration = max(raw.timestamps[-1] - raw.timestamps[0], 1e-3)
        kps = n_keys / duration
        typing_speed = clip01(kps / 5.0)

        backspace_rate = _rate(raw.backspaces, n_keys)
        correction_rate = _rate(raw.corrections, n_keys)

        # pause_duration: mean of pause gaps, normalised.
        if raw.pauses:
            mean_pause = sum(raw.pauses) / len(raw.pauses)
            pause_duration = clip01(mean_pause / _PAUSE_REF_S)
        else:
            pause_duration = 0.0

        # burstiness: variance of inter-keystroke intervals, normalised.
        diffs = [
            raw.timestamps[i + 1] - raw.timestamps[i]
            for i in range(len(raw.timestamps) - 1)
        ]
        if len(diffs) >= 2:
            mean_d = sum(diffs) / len(diffs)
            var_d = sum((d - mean_d) ** 2 for d in diffs) / len(diffs)
            # CV = std/mean -> bursty if high.
            cv = (var_d ** 0.5) / max(mean_d, 1e-3)
            burstiness = clip01(float(cv) / 2.0)
        else:
            burstiness = None

        return TypingSignals(
            typing_speed=typing_speed,
            backspace_rate=backspace_rate,
            pause_duration=pause_duration,
            correction_rate=correction_rate,
            burstiness=burstiness,
        )

    def extract_interaction(self, raw: RawInteractionEvents) -> InteractionSignals:
        n = max(raw.total_messages, 1)
        msg_lengths = raw.message_lengths or [0]
        msg_len_norm = clip01(_mean([float(x) for x in msg_lengths]) / _MSG_LEN_REF_CHARS)

        latencies = raw.response_latencies or [0.0]
        latency_norm = clip01(_mean(latencies) / _LATENCY_REF_S)

        repeated = _rate(raw.repeated_questions, n)
        revisions = _rate(raw.prompt_revisions, n)

        return InteractionSignals(
            message_length=msg_len_norm,
            response_latency=latency_norm,
            repeated_questions=repeated,
            prompt_revision_rate=revisions,
        )

    def extract_wearable(
        self, raw: RawWearableSamples, source: str = "unknown"
    ) -> WearableSignals:
        hr = _mean(raw.heart_rate_bpm)
        hrv = _mean(raw.hrv_ms)
        sleep = raw.sleep_hours
        activity = _mean(raw.activity_steps_per_min)

        return WearableSignals(
            heart_rate=clip01((hr - _HR_REF_BPM[0]) / (_HR_REF_BPM[1] - _HR_REF_BPM[0]))
            if hr is not None else None,
            hrv=clip01((hrv - _HRV_REF_MS[0]) / (_HRV_REF_MS[1] - _HRV_REF_MS[0]))
            if hrv is not None else None,
            sleep_duration=clip01((sleep - _SLEEP_REF_H[0]) / (_SLEEP_REF_H[1] - _SLEEP_REF_H[0]))
            if sleep is not None else None,
            activity_level=clip01(activity / _ACTIVITY_REF) if activity is not None else None,
            source=source,  # type: ignore[arg-type]
        )

    def extract(
        self,
        typing: RawTypingEvents | None = None,
        interaction: RawInteractionEvents | None = None,
        wearable: RawWearableSamples | None = None,
        timestamp: float = 0.0,
        wearable_source: str = "unknown",
    ) -> Observation:
        """Build a complete ``Observation`` from raw events."""
        t = self.extract_typing(typing) if typing else TypingSignals()
        i = self.extract_interaction(interaction) if interaction else InteractionSignals()
        w = (
            self.extract_wearable(wearable, source=wearable_source)
            if wearable
            else WearableSignals()
        )
        return Observation(timestamp=timestamp, typing=t, interaction=i, wearable=w)


__all__ = [
    "RawTypingEvents",
    "RawInteractionEvents",
    "RawWearableSamples",
    "BehavioralFeatures",
    "WearableFeatures",
    "FeatureEngine",
]
