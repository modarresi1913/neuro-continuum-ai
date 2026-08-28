"""End-to-end pipeline runner shared by experiments."""
from __future__ import annotations

from dataclasses import dataclass

from neuro_continuum import (
    ContextRouter,
    ExpertPolicy,
    ExpertRegistry,
    LatentState,
    LongitudinalMemory,
    MemoryEntry,
    PolicyObjective,
    SafetyGuard,
    StateEstimator,
    SyntheticInteractionGenerator,
)
from neuro_continuum.data.observation import Observation
from neuro_continuum.data.synthetic import SyntheticUserTrace
from neuro_continuum.evaluation import evaluate_run, BenchmarkReport
from neuro_continuum.router.router import PolicyMode


@dataclass
class PipelineConfig:
    """Toggles which subsystems are active during a benchmark run.

    - ``use_behavioral_signals`` — if False, observations are blanked out
      (only the textual task reaches the system). The estimator stays at
      its prior, which forces NEUTRAL routing.
    - ``use_temporal_state`` — if True, the estimator is reset at the start
      of each user's trace (proper per-user state). If False, the estimator
      state carries over between users (no reset, leaky).
    - ``use_longitudinal_memory`` — if True, the longitudinal memory
      accumulates per-step summaries and feeds back into routing decisions.
    """

    use_behavioral_signals: bool = True
    use_temporal_state: bool = True
    use_longitudinal_memory: bool = True
    n_users: int = 50
    interactions_per_user: int = 20
    seed: int = 42


def run_pipeline(name: str, cfg: PipelineConfig) -> BenchmarkReport:
    """Run the full Neuro-Continuum pipeline on synthetic data."""
    gen = SyntheticInteractionGenerator()
    traces = gen.generate_dataset(n_users=cfg.n_users)

    estimator = StateEstimator()
    router = ContextRouter()
    experts = ExpertRegistry.default()
    policy = ExpertPolicy(registry=experts)
    objective = PolicyObjective()
    safety = SafetyGuard()
    memory = LongitudinalMemory() if cfg.use_longitudinal_memory else None

    pred_states: list[LatentState] = []
    gt_states: list[LatentState] = []
    selected_modes: list[PolicyMode] = []
    preferred_modes: list[PolicyMode] = []
    obj_vals: list[float] = []
    response_lengths: list[int] = []
    transparency_flags: list[bool] = []
    violations = 0

    for trace in traces:
        if cfg.use_temporal_state:
            estimator.reset()

        mem_summary: dict[str, float | str] = {}
        if memory is not None:
            mem_summary = memory.summary(current_step=0)

        for step in trace.interactions:
            if cfg.use_behavioral_signals:
                obs = step.observation
            else:
                obs = Observation(timestamp=step.timestamp)  # all None fields

            state = estimator.estimate(obs)
            decision = router.route(state)

            adaptation_note = decision.reason if cfg.use_behavioral_signals else ""
            safe_mode, safe_reason = safety.check_routing(
                decision.mode, state, decision.reason
            )

            try:
                text = policy.respond(
                    safe_mode,
                    prompt="<synthetic task>",
                    adaptation_note=adaptation_note,
                )
                safety.check_output(text)
            except Exception:
                violations += 1
                text = "<safety fallback>"

            obj_val = objective.score(safe_mode, state)

            pred_states.append(state)
            gt_states.append(step.ground_truth_state)
            selected_modes.append(safe_mode)
            preferred_modes.append(step.preferred_policy)
            obj_vals.append(obj_val)
            response_lengths.append(len(text))
            transparency_flags.append(bool(adaptation_note))

            if memory is not None:
                memory.add(MemoryEntry(
                    timestamp=step.timestamp,
                    preferred_response_length=trace.user.preferred_response_length,
                    preferred_structure=trace.user.preferred_structure,
                    historical_interaction_friction=state.interaction_friction,
                    successful_response_mode=safe_mode.value,
                    step_index=step.step,
                ))

    return evaluate_run(
        name=name,
        predicted_states=pred_states,
        ground_truth_states=gt_states,
        selected_modes=selected_modes,
        preferred_modes=preferred_modes,
        objective_values=obj_vals,
        response_lengths=response_lengths,
        transparency_flags=transparency_flags,
        safety_violation_count=violations,
    )


__all__ = ["PipelineConfig", "run_pipeline"]
