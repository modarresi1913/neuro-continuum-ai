"""Synthetic interaction data generator.

Generates realistic-but-artificial users and their interaction traces.
Every produced artefact is explicitly tagged ``synthetic=True``.

CRITICAL
--------
The generator NEVER produces medical, genetic, or hormonal labels. It only
produces behavioural signals and a *behavioural* latent ground truth that
matches the same ``LatentState`` schema the estimator uses.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from neuro_continuum.data.observation import Observation
from neuro_continuum.features.engine import (
    RawInteractionEvents,
    RawTypingEvents,
    RawWearableSamples,
)
from neuro_continuum.features.engine import FeatureEngine
from neuro_continuum.router.router import PolicyMode
from neuro_continuum.state.latent_state import LatentState
from neuro_continuum.utils.common import clip01, seed_everything


# --------------------------------------------------------------------------- #
# User profile
# --------------------------------------------------------------------------- #


@dataclass
class SyntheticUser:
    """A synthetic user with a behavioural profile."""

    user_id: str
    base_cognitive_load: float        # 0..1
    base_arousal: float               # 0..1
    base_friction: float              # 0..1
    base_uncertainty: float           # 0..1
    preferred_mode: PolicyMode        # the mode that "works" for this user
    preferred_response_length: float  # 0..1
    preferred_structure: str          # "step-by-step", "concise", "long-form"
    # Wearable profile — purely contextual, NOT medical.
    base_hr: float                    # bpm
    base_hrv: float                   # ms
    base_sleep: float                 # hours
    base_activity: float              # steps/min


class SyntheticGeneratorConfig(BaseModel):
    n_users: int = 50
    interactions_per_user: int = 20
    noise_std: float = 0.05
    missing_rate: float = 0.10
    seed: int = 42
    wearable_source: Literal["simulated", "user_provided", "unknown"] = "simulated"


# --------------------------------------------------------------------------- #
# Generator
# --------------------------------------------------------------------------- #


_MODE_PROFILES: dict[PolicyMode, dict[str, float]] = {
    PolicyMode.DEEP_REASONING:        {"friction": 0.25, "cognitive_load": 0.7,  "complexity": 0.8, "response_length": 0.85},
    PolicyMode.LOW_COGNITIVE_LOAD:    {"friction": 0.75, "cognitive_load": 0.8,  "complexity": 0.4, "response_length": 0.25},
    PolicyMode.STRUCTURED_ASSISTANCE: {"friction": 0.55, "cognitive_load": 0.6,  "complexity": 0.6, "response_length": 0.55},
    PolicyMode.CLARIFICATION:         {"friction": 0.45, "cognitive_load": 0.5,  "complexity": 0.7, "response_length": 0.40},
    PolicyMode.SAFETY_CAUTION:        {"friction": 0.65, "cognitive_load": 0.65, "complexity": 0.7, "response_length": 0.50},
    PolicyMode.NEUTRAL:               {"friction": 0.40, "cognitive_load": 0.45, "complexity": 0.45, "response_length": 0.50},
}


class SyntheticInteractionGenerator:
    """Generate synthetic users and their interaction traces."""

    def __init__(self, config: SyntheticGeneratorConfig | None = None) -> None:
        self.config = config or SyntheticGeneratorConfig()
        seed_everything(self.config.seed)
        self._rng = random.Random(self.config.seed)
        self._np_rng = np.random.default_rng(self.config.seed)

    # ------------------------------------------------------------------ #
    # User sampling
    # ------------------------------------------------------------------ #
    def sample_user(self, user_id: str | None = None) -> SyntheticUser:
        uid = user_id or f"synth-user-{self._rng.randint(0, 10_000_000)}"
        mode = self._rng.choice(list(_MODE_PROFILES.keys()))
        prof = _MODE_PROFILES[mode]

        structure = self._rng.choice(["step-by-step", "concise", "long-form"])
        return SyntheticUser(
            user_id=uid,
            base_cognitive_load=clip01(prof["cognitive_load"] + self._noise()),
            base_arousal=clip01(0.4 + self._noise() * 2),
            base_friction=clip01(prof["friction"] + self._noise()),
            base_uncertainty=clip01(0.3 + self._noise() * 2),
            preferred_mode=mode,
            preferred_response_length=clip01(prof["response_length"] + self._noise()),
            preferred_structure=structure,
            base_hr=60 + self._rng.uniform(-5, 15),
            base_hrv=45 + self._rng.uniform(-10, 15),
            base_sleep=7 + self._rng.uniform(-2, 1.5),
            base_activity=60 + self._rng.uniform(-30, 40),
        )

    # ------------------------------------------------------------------ #
    # Trace generation
    # ------------------------------------------------------------------ #
    def generate_trace(self, user: SyntheticUser, n_steps: int | None = None) -> list["SyntheticInteraction"]:
        n = n_steps or self.config.interactions_per_user
        out: list[SyntheticInteraction] = []
        for t in range(n):
            step = self._sample_step(user, t)
            out.append(step)
        return out

    def generate_dataset(self, n_users: int | None = None) -> list["SyntheticUserTrace"]:
        n_users = n_users or self.config.n_users
        traces: list[SyntheticUserTrace] = []
        for i in range(n_users):
            u = self.sample_user(user_id=f"synth-user-{i:04d}")
            tr = self.generate_trace(u)
            traces.append(SyntheticUserTrace(user=u, interactions=tr, synthetic=True))
        return traces

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _noise(self) -> float:
        return float(self._np_rng.normal(0.0, self.config.noise_std))

    def _maybe_missing(self, value: float) -> float | None:
        if self._rng.random() < self.config.missing_rate:
            return None
        return clip01(value)

    def _sample_step(self, user: SyntheticUser, t: int) -> "SyntheticInteraction":
        # Step-level perturbation around the user's base profile.
        cog = clip01(user.base_cognitive_load + self._noise())
        fric = clip01(user.base_friction + self._noise())
        unc = clip01(user.base_uncertainty + self._noise())
        arousal = clip01(user.base_arousal + self._noise())
        complexity = clip01(0.5 + self._noise() + 0.3 * (1.0 if user.preferred_mode == PolicyMode.DEEP_REASONING else 0.0))

        # Confidence: how strongly the (synthetic) ground truth is knowable.
        confidence = clip01(0.7 + self._noise())

        gt_state = LatentState(
            cognitive_load=cog,
            arousal=arousal,
            interaction_friction=fric,
            uncertainty=unc,
            task_complexity=complexity,
            confidence=confidence,
            variance=tuple([0.03] * 6),
        )

        # Build raw typing events consistent with the latent state.
        n_keys = self._rng.randint(8, 60)
        timestamps: list[float] = []
        cur = float(t) * 5.0
        for k in range(n_keys):
            # Higher friction -> larger inter-key intervals.
            gap = 0.05 + fric * 0.6 + float(self._np_rng.exponential(0.05))
            cur += gap
            timestamps.append(cur)
        backspaces = int(n_keys * fric * 0.4)
        corrections = int(n_keys * fric * 0.2)
        pauses = [g for g in (timestamps[i + 1] - timestamps[i] for i in range(len(timestamps) - 1)) if g > 0.5]

        raw_typing = RawTypingEvents(
            timestamps=timestamps,
            backspaces=backspaces,
            corrections=corrections,
            pauses=pauses,
        )

        # Interaction events.
        msg_len = int(50 + user.preferred_response_length * 400 + self._rng.randint(-20, 20))
        msg_len = max(5, msg_len)
        latency = 0.5 + fric * 6.0 + float(self._np_rng.exponential(0.5))
        raw_interaction = RawInteractionEvents(
            message_lengths=[msg_len],
            response_latencies=[latency],
            repeated_questions=int(unc * 3),
            prompt_revisions=int(fric * 2),
            total_messages=1,
        )

        # Wearable samples.
        raw_wearable = RawWearableSamples(
            heart_rate_bpm=[user.base_hr + arousal * 10 + self._noise() * 5],
            hrv_ms=[user.base_hrv - arousal * 10 + self._noise() * 5],
            sleep_hours=user.base_sleep,
            activity_steps_per_min=[user.base_activity + self._noise() * 10],
        )

        # Build the Observation the system would see (with possible missingness).
        fe = FeatureEngine()
        obs = fe.extract(
            typing=raw_typing,
            interaction=raw_interaction,
            wearable=raw_wearable,
            timestamp=float(t) * 5.0,
            wearable_source=self.config.wearable_source,
        )

        # Apply missingness.
        obs = self._apply_missingness(obs)

        return SyntheticInteraction(
            step=t,
            timestamp=float(t) * 5.0,
            ground_truth_state=gt_state,
            observation=obs,
            preferred_policy=user.preferred_mode,
            synthetic=True,
        )

    def _apply_missingness(self, obs: Observation) -> Observation:
        # Randomly blank out some channels.
        if self._rng.random() < self.config.missing_rate:
            obs.typing.typing_speed = None
        if self._rng.random() < self.config.missing_rate:
            obs.interaction.response_latency = None
        if self._rng.random() < self.config.missing_rate * 2:
            obs.wearable.heart_rate = None
            obs.wearable.hrv = None
        return obs


# --------------------------------------------------------------------------- #
# Output containers
# --------------------------------------------------------------------------- #


@dataclass
class SyntheticInteraction:
    """A single synthetic interaction step."""

    step: int
    timestamp: float
    ground_truth_state: LatentState
    observation: Observation
    preferred_policy: PolicyMode
    synthetic: bool = True


@dataclass
class SyntheticUserTrace:
    """A synthetic user's full trace."""

    user: SyntheticUser
    interactions: list[SyntheticInteraction]
    synthetic: bool = True


__all__ = [
    "SyntheticUser",
    "SyntheticGeneratorConfig",
    "SyntheticInteractionGenerator",
    "SyntheticInteraction",
    "SyntheticUserTrace",
]
