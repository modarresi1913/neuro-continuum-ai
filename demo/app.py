"""Streamlit demo for Neuro-Continuum.

Run with:
    streamlit run demo/app.py

The demo lets a user manipulate synthetic interaction signals and observe
the estimated latent state, the router's policy decision, and the produced
response — with a clear "ESTIMATE, not DIAGNOSIS" disclaimer.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Allow running without `pip install -e .` (useful for quick demos).
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import streamlit as st  # noqa: E402

from neuro_continuum import (  # noqa: E402
    ContextRouter,
    ExpertPolicy,
    ExpertRegistry,
    LatentState,
    PolicyObjective,
    SafetyGuard,
    StateEstimator,
)
from neuro_continuum.data.observation import (  # noqa: E402
    InteractionSignals,
    Observation,
    TypingSignals,
    WearableSignals,
)
from neuro_continuum.features import (  # noqa: E402
    RawInteractionEvents,
    RawTypingEvents,
    RawWearableSamples,
)
from neuro_continuum.features.engine import FeatureEngine  # noqa: E402


st.set_page_config(
    page_title="Neuro-Continuum — Context-Adaptive AI Demo",
    page_icon="🧠",
    layout="wide",
)

st.title("Neuro-Continuum")
st.caption("From Stateless AI to Context-Aware Intelligence")
st.markdown(
    """
    This is an **experimental research prototype**. Every number below is a
    **probabilistic estimate** of a *behavioural* latent state —
    **NOT a medical or neurological diagnosis**.
    """
)

# --------------------------------------------------------------------------- #
# Initialise session state
# --------------------------------------------------------------------------- #

if "estimator" not in st.session_state:
    st.session_state.estimator = StateEstimator()
if "router" not in st.session_state:
    st.session_state.router = ContextRouter()
if "experts" not in st.session_state:
    st.session_state.experts = ExpertRegistry.default()
if "policy" not in st.session_state:
    st.session_state.policy = ExpertPolicy(registry=st.session_state.experts)
if "objective" not in st.session_state:
    st.session_state.objective = PolicyObjective()
if "safety" not in st.session_state:
    st.session_state.safety = SafetyGuard()
if "feature_engine" not in st.session_state:
    st.session_state.feature_engine = FeatureEngine()
if "history" not in st.session_state:
    st.session_state.history: list[dict] = []


# --------------------------------------------------------------------------- #
# Sidebar: user-controlled signals
# --------------------------------------------------------------------------- #

st.sidebar.header("Interaction signals")
st.sidebar.caption("Adjust to simulate different user states.")

typing_speed = st.sidebar.slider("Typing speed (0=slow, 1=fast)", 0.0, 1.0, 0.5, 0.05)
backspace_rate = st.sidebar.slider("Backspace rate", 0.0, 1.0, 0.2, 0.05)
pause_duration = st.sidebar.slider("Pause duration", 0.0, 1.0, 0.3, 0.05)
correction_rate = st.sidebar.slider("Correction rate", 0.0, 1.0, 0.15, 0.05)
burstiness = st.sidebar.slider("Burstiness", 0.0, 1.0, 0.4, 0.05)

message_length = st.sidebar.slider("Message length (normalised)", 0.0, 1.0, 0.5, 0.05)
response_latency = st.sidebar.slider("Response latency (normalised)", 0.0, 1.0, 0.4, 0.05)
repeated_questions = st.sidebar.slider("Repeated questions rate", 0.0, 1.0, 0.1, 0.05)
prompt_revision_rate = st.sidebar.slider("Prompt revision rate", 0.0, 1.0, 0.1, 0.05)

st.sidebar.divider()
st.sidebar.subheader("Optional wearable context")
wearable_enabled = st.sidebar.toggle("Enable wearable signals", value=False)
heart_rate = st.sidebar.slider("Heart rate (bpm)", 40.0, 180.0, 70.0, 1.0) if wearable_enabled else None
hrv = st.sidebar.slider("HRV (ms)", 5.0, 120.0, 50.0, 1.0) if wearable_enabled else None
sleep_hours = st.sidebar.slider("Sleep (hours)", 0.0, 12.0, 7.0, 0.5) if wearable_enabled else None
activity = st.sidebar.slider("Activity (steps/min)", 0.0, 200.0, 60.0, 1.0) if wearable_enabled else None

st.sidebar.divider()
prompt_text = st.sidebar.text_area(
    "User's textual task", value="Explain how attention works in the brain."
)

user_override = st.sidebar.selectbox(
    "User override (preserves agency)",
    options=["auto", "standard", "full", "minimal"],
    index=0,
)

# --------------------------------------------------------------------------- #
# Build observation from sliders
# --------------------------------------------------------------------------- #

fe: FeatureEngine = st.session_state.feature_engine

# Convert sliders to raw events to exercise the feature engine.
n_keys = int(20 + (1.0 - typing_speed) * 40)
timestamps = list(np.cumsum(np.random.exponential(
    0.05 + (1.0 - typing_speed) * 0.5 + pause_duration * 0.5, size=n_keys
))) if n_keys > 1 else [0.0, 0.5]

raw_typing = RawTypingEvents(
    timestamps=timestamps,
    backspaces=int(backspace_rate * n_keys),
    corrections=int(correction_rate * n_keys),
    pauses=[g for g in np.diff(timestamps) if g > 0.5] if len(timestamps) > 1 else [],
)
raw_interaction = RawInteractionEvents(
    message_lengths=[int(message_length * 400 + 20)],
    response_latencies=[response_latency * 8.0],
    repeated_questions=int(repeated_questions * 5),
    prompt_revisions=int(prompt_revision_rate * 5),
    total_messages=1,
)
raw_wearable = (
    RawWearableSamples(
        heart_rate_bpm=[heart_rate] if heart_rate else [],
        hrv_ms=[hrv] if hrv else [],
        sleep_hours=sleep_hours,
        activity_steps_per_min=[activity] if activity else [],
    )
    if wearable_enabled
    else None
)

obs = fe.extract(
    typing=raw_typing,
    interaction=raw_interaction,
    wearable=raw_wearable,
    timestamp=len(st.session_state.history) * 5.0,
    wearable_source="user_provided" if wearable_enabled else "unknown",
)

# --------------------------------------------------------------------------- #
# Run pipeline
# --------------------------------------------------------------------------- #

estimator: StateEstimator = st.session_state.estimator
router: ContextRouter = st.session_state.router
policy: ExpertPolicy = st.session_state.policy
objective: PolicyObjective = st.session_state.objective
safety: SafetyGuard = st.session_state.safety

state = estimator.estimate(obs)
decision = router.route(state)

# Apply user override if requested.
override_mode = None
if user_override == "standard":
    override_mode = "NEUTRAL"
elif user_override == "full":
    override_mode = "DEEP_REASONING"
elif user_override == "minimal":
    override_mode = "LOW_COGNITIVE_LOAD"

if override_mode is not None:
    from neuro_continuum.router.router import PolicyMode
    safety.assert_user_override_supported(user_override)
    final_mode = PolicyMode(override_mode)
    final_reason = f"User override applied: {user_override}."
else:
    final_mode, final_reason = safety.check_routing(decision.mode, state, decision.reason)

response_text = policy.respond(final_mode, prompt=prompt_text, adaptation_note=final_reason)
try:
    safety.check_output(response_text)
    safety_violation = False
except Exception as e:
    safety_violation = True
    response_text = (
        f"<safety fallback> The generated response was blocked by the safety guard: {e}\n\n"
        "Reverting to a neutral, non-adapted response."
    )
    response_text = policy.respond(
        __import__("neuro_continuum").router.PolicyMode.NEUTRAL,
        prompt=prompt_text,
        adaptation_note="safety fallback",
    )

obj_val = objective.score(final_mode, state)

# --------------------------------------------------------------------------- #
# Layout: two-column dashboard
# --------------------------------------------------------------------------- #

col_state, col_decision = st.columns(2)

with col_state:
    st.subheader("Estimated latent state")
    st.caption("These are *probabilistic estimates* of *behavioural* latent dimensions. "
               "They are NOT measurements of brain activity, hormones, or any medical variable.")

    dims = [
        ("Cognitive load", state.cognitive_load),
        ("Arousal", state.arousal),
        ("Interaction friction", state.interaction_friction),
        ("Uncertainty", state.uncertainty),
        ("Task complexity", state.task_complexity),
        ("Confidence", state.confidence),
    ]
    for label, val in dims:
        st.write(f"**{label}**: `{val:.3f}`")
        st.progress(val)

with col_decision:
    st.subheader("Routing decision")
    st.write(f"**Selected policy**: `{final_mode.value}`")
    st.write(f"**Objective value**: `{obj_val:.3f}`")
    st.write(f"**Confidence at decision time**: `{state.confidence:.3f}`")
    if safety_violation:
        st.error("Safety violation detected — response was sanitized.")
    else:
        st.success("Safety guard: passed")
    st.info(f"**Reason**: {final_reason}")

# Per-mode scores (debug)
if decision.scores is not None and not decision.fallback:
    with st.expander("Per-mode soft scores (debug)"):
        for mode, score in sorted(decision.scores.items(), key=lambda x: -x[1]):
            st.write(f"{mode:<28} {score:.3f}")

st.divider()

# --------------------------------------------------------------------------- #
# Response
# --------------------------------------------------------------------------- #

st.subheader("Generated response")
st.markdown(response_text)

st.caption(
    "This is an experimental probabilistic estimate, not a medical assessment. "
    "The user can override the system at any time using the sidebar selector."
)

# --------------------------------------------------------------------------- #
# History
# --------------------------------------------------------------------------- #

if st.button("Record this interaction"):
    st.session_state.history.append({
        "step": len(st.session_state.history),
        "mode": final_mode.value,
        "confidence": state.confidence,
        "cognitive_load": state.cognitive_load,
        "friction": state.interaction_friction,
        "objective": obj_val,
    })
    st.success(f"Recorded interaction #{len(st.session_state.history)}")

if st.session_state.history:
    st.subheader("Interaction history")
    st.dataframe(st.session_state.history, use_container_width=True)

if st.button("Reset estimator"):
    st.session_state.estimator = StateEstimator()
    st.session_state.history = []
    st.success("Estimator reset to prior.")
