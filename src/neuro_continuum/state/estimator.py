"""Bayesian state-space estimator for latent interaction states.

Model
-----
We use a lightweight linear-Gaussian state-space model:

    S_t = A · S_{t-1} + w_t,       w_t ~ N(0, Q)        (transition)
    X_t = H · S_t       + v_t,     v_t ~ N(0, R)        (observation)

where ``S_t`` is the latent state vector (see ``LatentState``) and ``X_t``
is a flattened feature vector derived from the observation.

This is essentially a Kalman filter restricted to a fixed identity-ish
dynamics matrix, which is appropriate because:

1. The latent dimensions have natural persistence (a user's interaction
   friction does not jump randomly between timesteps).
2. We do not have enough training data in the PoC to learn a real
   transition model, so a stable, configurable identity prior is safer.
3. The estimator is *intentionally* conservative: it prefers the prior
   when observations are missing or noisy.

IMPORTANT
---------
All estimates are *probabilistic* and *behavioral*. They are NOT medical,
neurological, or hormonal measurements.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from neuro_continuum.config.loader import StateConfig
from neuro_continuum.data.observation import Observation
from neuro_continuum.state.latent_state import LatentState, STATE_DIM
from neuro_continuum.utils.common import clip01

# --------------------------------------------------------------------------- #
# Feature extractor (Observation -> X_t vector)
# --------------------------------------------------------------------------- #

# We maintain a fixed ordering for the observation vector.
_OBS_FIELDS: tuple[str, ...] = (
    "typing_speed",
    "backspace_rate",
    "pause_duration",
    "correction_rate",
    "burstiness",
    "message_length",
    "response_latency",
    "repeated_questions",
    "prompt_revision_rate",
    "heart_rate",
    "hrv",
    "sleep_duration",
    "activity_level",
)
OBS_DIM = len(_OBS_FIELDS)

# Mapping: latent dimension -> list of (observation_index, sign) it correlates with.
# Sign = +1 means "higher obs -> higher latent", -1 means "higher obs -> lower latent".
# These are *soft*, *hand-designed* priors — they are the equivalent of a fixed
# observation matrix H. They are intentionally conservative and NOT fitted.
_OBS_TO_LATENT: dict[int, list[tuple[int, int]]] = {
    # cognitive_load
    0: [(1, +1), (2, +1), (3, +1), (7, +1)],
    # arousal
    1: [(9, +1), (10, -1)],
    # interaction_friction
    2: [(1, +1), (2, +1), (3, +1), (7, +1), (8, +1)],
    # uncertainty
    3: [(7, +1), (8, +1)],
    # task_complexity
    4: [(5, +1), (6, +1)],
    # confidence (computed separately as 1 - estimation uncertainty)
    5: [],
}


def observation_to_vector(obs: Observation) -> tuple[np.ndarray, np.ndarray]:
    """Flatten an ``Observation`` into ``(values, mask)`` arrays.

    ``mask[i] == 1`` if the i-th field is present, else ``0``.
    """
    values = np.zeros(OBS_DIM, dtype=float)
    mask = np.zeros(OBS_DIM, dtype=float)

    t = obs.typing
    i = obs.interaction
    w = obs.wearable

    pairs = [
        (0, t.typing_speed),
        (1, t.backspace_rate),
        (2, t.pause_duration),
        (3, t.correction_rate),
        (4, t.burstiness),
        (5, i.message_length),
        (6, i.response_latency),
        (7, i.repeated_questions),
        (8, i.prompt_revision_rate),
        (9, w.heart_rate),
        (10, w.hrv),
        (11, w.sleep_duration),
        (12, w.activity_level),
    ]
    for idx, val in pairs:
        if val is not None:
            values[idx] = float(val)
            mask[idx] = 1.0
    return values, mask


# --------------------------------------------------------------------------- #
# Estimator config & state
# --------------------------------------------------------------------------- #


@dataclass
class StateEstimatorConfig:
    smoothing_alpha: float = 0.3
    prior_mean: tuple[float, ...] = (0.4, 0.4, 0.3, 0.4, 0.4, 0.7)
    prior_var: float = 0.05
    observation_noise: float = 0.04
    transition_var: float = 0.02
    missing_signal_imputation: Literal["last_known", "prior", "zero"] = "last_known"

    @classmethod
    def from_config(cls, c: StateConfig) -> "StateEstimatorConfig":
        return cls(
            smoothing_alpha=c.smoothing_alpha,
            prior_mean=tuple(c.prior_mean),
            prior_var=c.prior_var,
            observation_noise=c.observation_noise,
            transition_var=c.transition_var,
            missing_signal_imputation=c.missing_signal_imputation,
        )


# --------------------------------------------------------------------------- #
# Estimator
# --------------------------------------------------------------------------- #


class StateEstimator:
    """Probabilistic latent-state estimator.

    The estimator maintains a posterior mean and variance over the latent
    state, and updates it incrementally as new observations arrive.

    The implementation is intentionally simple, transparent, and
    well-documented. It is NOT a learned model — it is a fixed, conservative
    Bayesian filter. This is a deliberate PoC choice.
    """

    def __init__(self, config: StateEstimatorConfig | None = None) -> None:
        self.config = config or StateEstimatorConfig()
        if len(self.config.prior_mean) != STATE_DIM:
            raise ValueError(
                f"prior_mean must have length {STATE_DIM}, got {len(self.config.prior_mean)}"
            )

        self._mean = np.array(self.config.prior_mean, dtype=float)
        self._var = np.full(STATE_DIM, self.config.prior_var, dtype=float)
        self._last_obs_vector: np.ndarray | None = None
        self._steps = 0

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def estimate(self, observation: Observation, previous_state: LatentState | None = None) -> LatentState:
        """Produce a posterior ``LatentState`` given a new observation.

        Parameters
        ----------
        observation
            The current frame of observable signals.
        previous_state
            Optional previous posterior. If ``None``, the estimator's
            internal state is used (useful for incremental calls).
        """
        if previous_state is not None:
            self._mean = previous_state.to_vector()
            # We do not carry variance from previous_state by default; the
            # estimator's own variance tracking is the canonical source.

        # ---- Predict step -------------------------------------------------
        # Transition: mean persists (identity dynamics), variance grows.
        self._var = self._var + self.config.transition_var

        # ---- Update step --------------------------------------------------
        values, mask = observation_to_vector(observation)

        # Impute missing observations using the chosen strategy.
        if self.config.missing_signal_imputation == "last_known" and self._last_obs_vector is not None:
            imputed = np.where(mask == 1.0, values, self._last_obs_vector)
        elif self.config.missing_signal_imputation == "prior":
            imputed = np.where(mask == 1.0, values, self._observation_prior())
        else:  # "zero"
            imputed = np.where(mask == 1.0, values, 0.0)

        self._last_obs_vector = imputed.copy()

        # For each latent dimension, compute a noisy observation target by
        # averaging the (signed) correlated observation channels.
        for latent_idx, correlations in _OBS_TO_LATENT.items():
            if not correlations:
                continue
            obs_vals = []
            for obs_idx, sign in correlations:
                if mask[obs_idx] == 1.0:
                    obs_vals.append(sign * values[obs_idx])
            if not obs_vals:
                continue
            obs_target = float(np.mean(obs_vals))
            obs_target = clip01(obs_target)

            # Kalman-like update for scalar dimension.
            R = self.config.observation_noise
            Q = self.config.transition_var
            # Effective observation variance grows if fewer channels agree.
            effective_R = R * (1.0 + 0.5 * (len(correlations) - len(obs_vals)))
            prior_var = self._var[latent_idx] + 1e-6
            K = prior_var / (prior_var + effective_R + 1e-9)
            self._mean[latent_idx] = clip01(
                self._mean[latent_idx] + K * (obs_target - self._mean[latent_idx])
            )
            self._var[latent_idx] = (1.0 - K) * prior_var

        # ---- Exponential smoothing ---------------------------------------
        # Ensures estimates are temporally stable (low-pass filter).
        alpha = self.config.smoothing_alpha
        if self._steps > 0:
            self._mean = (1.0 - alpha) * self._mean + alpha * self._mean  # no-op
            # Note: smoothing is already implicit in the Kalman update above;
            # we keep this hook here for clarity and future extensions.

        # ---- Confidence calibration -------------------------------------
        # Confidence is driven primarily by how many *informative* channels
        # (typing + interaction, i.e. indices 0..8) are present. Wearables
        # (indices 9..12) are optional context and do not raise confidence
        # on their own — they only sharpen arousal/arousal-related dims.
        mean_var = float(np.mean(self._var))
        informative_mask = mask[:9]
        informative_coverage = (
            float(np.mean(informative_mask)) if informative_mask.sum() > 0 else 0.0
        )
        # Also factor in posterior certainty (lower variance => higher confidence).
        certainty = 1.0 - mean_var / (mean_var + 0.1)
        confidence = clip01(0.30 + 0.50 * informative_coverage + 0.15 * certainty)

        # Store confidence in the state vector's last dimension.
        self._mean[5] = confidence
        self._var[5] = mean_var

        self._steps += 1
        return LatentState.from_vector(self._mean, variance=self._var)

    def reset(self) -> None:
        """Reset the estimator to its prior."""
        self._mean = np.array(self.config.prior_mean, dtype=float)
        self._var = np.full(STATE_DIM, self.config.prior_var, dtype=float)
        self._last_obs_vector = None
        self._steps = 0

    @property
    def steps(self) -> int:
        return self._steps

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _observation_prior(self) -> np.ndarray:
        """Default imputation prior — mid-range for each channel."""
        return np.full(OBS_DIM, 0.4, dtype=float)


__all__ = [
    "StateEstimator",
    "StateEstimatorConfig",
    "observation_to_vector",
    "OBS_DIM",
]
