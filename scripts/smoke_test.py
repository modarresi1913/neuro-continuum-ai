"""Quick smoke test — verifies the end-to-end pipeline runs."""
from __future__ import annotations

import neuro_continuum as nc
from neuro_continuum.config.loader import load_config


def main() -> None:
    cfg = load_config()
    print(f"Loaded config: {cfg.project.name} v{cfg.project.version}")

    gen = nc.SyntheticInteractionGenerator()
    users = gen.generate_dataset(n_users=3)
    print(f"Generated {len(users)} synthetic users")

    estimator = nc.StateEstimator()
    router = nc.ContextRouter()
    experts = nc.ExpertRegistry.default()
    policy = nc.ExpertPolicy(registry=experts)
    objective = nc.PolicyObjective()
    safety = nc.SafetyGuard()
    memory = nc.LongitudinalMemory()

    user = users[0]
    print(f"\nUser {user.user.user_id} preferred mode: {user.user.preferred_mode.value}")

    for step in user.interactions[:3]:
        state = estimator.estimate(step.observation)
        decision = router.route(state)
        safe_mode, safe_reason = safety.check_routing(decision.mode, state, decision.reason)
        text = policy.respond(safe_mode, prompt="Explain how attention works.",
                              adaptation_note=safe_reason)
        safety.check_output(text)
        obj_val = objective.score(safe_mode, state)
        memory.add(nc.MemoryEntry(
            timestamp=step.timestamp,
            preferred_response_length=user.user.preferred_response_length,
            preferred_structure=user.user.preferred_structure,
            historical_interaction_friction=state.interaction_friction,
            successful_response_mode=safe_mode.value,
            step_index=step.step,
        ))
        print(f"\n--- step {step.step} ---")
        print(f"GT state: cognitive_load={step.ground_truth_state.cognitive_load:.2f}")
        print(f"Est state: cognitive_load={state.cognitive_load:.2f}  confidence={state.confidence:.2f}")
        print(f"Decision: {safe_mode.value}  (objective={obj_val:.3f})")
        print(f"Reason: {safe_reason[:100]}...")
        print(f"Response preview: {text[:120]}...")

    print("\nMemory summary:", memory.summary(current_step=3))
    print("\nAll smoke checks passed.")


if __name__ == "__main__":
    main()
