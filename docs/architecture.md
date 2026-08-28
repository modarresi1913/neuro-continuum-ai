# Architecture

This document describes the Neuro-Continuum architecture end-to-end. It is
intentionally explicit about what each component does, what it does *not*
do, and how the privacy boundary is enforced.

## 1. High-level pipeline

The system is organised as a five-stage pipeline:

1. **Feature Engine** — converts raw interaction signals (keystrokes, message
   timestamps, optional wearable samples) into normalised `[0, 1]` feature
   channels with explicit missingness masks.
2. **State Estimator** — runs a Bayesian state-space filter (a lightweight
   Kalman-style update) to maintain a posterior over six interpretable
   latent dimensions.
3. **Context Router** — selects a response-policy mode from the latent
   state, using transparent, rule-based scoring. Below a configurable
   confidence threshold it falls back to `NEUTRAL`.
4. **Mixture-of-Experts Policy Layer** — a registry of policy experts, each
   tuned for a different interaction mode (deep reasoning, low cognitive
   load, structured assistance, clarification, safety caution, neutral).
5. **Safety Guard** — a runtime guardrail that audits every routing decision
   and every generated output against five non-negotiable rules.

Cross-cutting subsystems:

- **Longitudinal Memory** — stores only abstract interaction summaries
  (preferred response length, preferred structure, historical friction).
  User-controlled: `forget()`, `reset()`, `export()`.
- **Privacy Boundary** — policy-as-code that enforces which artefacts may
  cross the local/central boundary.
- **Federated Client** — an abstract interface (with a deterministic
  in-process simulation) for future federated-learning experiments.

## 2. Data flow

```
raw signals  ->  features  ->  latent state  ->  policy mode  ->  response
   ^                ^              ^                 ^               |
   |                |              |                 |               v
   +----------------+--------------+-----------------+        longitudinal memory
```

Raw signals NEVER cross the privacy boundary by default. Only derived
features and the latent state are shared with the central policy layer.

## 3. Component contracts

Every component has a small, typed interface:

- `FeatureEngine.extract(...) -> Observation`
- `StateEstimator.estimate(observation, previous_state=None) -> LatentState`
- `ContextRouter.route(state, ...) -> RouterDecision`
- `Expert.generate(prompt, user_signal_summary="") -> str`
- `PolicyObjective.score(mode, state) -> float`
- `SafetyGuard.check_output(text) / check_state(state) / check_routing(...)`
- `LongitudinalMemory.add(entry) / forget() / reset() / export() / summary()`

These contracts make the system modular: any single component can be
replaced without rewriting the others.

## 4. What the architecture does NOT do

- It does **not** measure brain activity, hormones, or any biological variable.
- It does **not** diagnose any medical or psychiatric condition.
- It does **not** classify users by protected characteristics.
- It does **not** silently restrict access to information.
- It does **not** claim to "read minds" or "understand the user".
- It does **not** perform real federated learning — the bundled federated
  client is a deterministic simulation for research ablations.

## 5. See also

- `docs/scientific-foundation.md` — the mathematical model and references.
- `docs/privacy.md` — privacy architecture in detail.
- `docs/safety.md` — the five safety rules.
- `diagrams/system-architecture.mmd` — visual diagram.
