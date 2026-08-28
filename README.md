# Neuro-Continuum

**From Stateless AI to Context-Aware Intelligence.**

> Neuro-Continuum is an experimental architecture for context-adaptive AI
> that estimates probabilistic interaction states and dynamically selects
> safer, more useful response policies.

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Try%20it%20now-00f0ff?style=for-the-badge)](https://modarresi1913.github.io/neuro-continuum-ai/demo/neuro_continuum_viral.html)
[![GitHub Release](https://img.shields.io/badge/Release-v0.1.0-00ff9d?style=for-the-badge)](https://github.com/modarresi1913/neuro-continuum-ai/releases)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue?style=for-the-badge)](LICENSE)
[![Tests](https://img.shields.io/badge/Tests-74%20passing-brightgreen?style=for-the-badge)](#)

```text
Adaptation ≠ Diagnosis
Personalization ≠ Determinism
Context → Policy Adaptation, NOT Human Classification
```

---

## 🎬 Live Demo

**Try the interactive demo in your browser — no installation required:**

👉 **[modarresi1913.github.io/neuro-continuum-ai/demo](https://modarresi1913.github.io/neuro-continuum-ai/demo/neuro_continuum_viral.html)**

The demo lets you manipulate synthetic interaction signals (typing dynamics,
interaction patterns, optional wearable context) and observe, in real time,
the estimated latent state, the router's policy decision, and the generated
response. Every number is labelled **ESTIMATE**, never **DIAGNOSIS**.

---

## Why this matters

Modern AI systems primarily model the user's *linguistic input* while
largely ignoring the temporal, behavioural, and contextual signals in
which that input occurs. Two users sending the same prompt may have very
different interaction states — one calm and engaged, another fatigued
and revising heavily — and a stateless system treats them identically.

Neuro-Continuum explores whether AI systems can improve interaction
quality by estimating **probabilistic latent interaction states** from
observable signals and adapting the response policy accordingly. The
core hypothesis is falsifiable: contextual adaptation *may* improve
interaction quality, but it may also be counterproductive in cases the
benchmark is designed to surface.

```mermaid
flowchart LR
    A[Raw signals] --> B[Feature Engine]
    B --> C[State Estimator]
    C --> D[Context Router]
    D --> E[Mixture-of-Experts Policy]
    E --> F[Safety Guard]
    F --> G[Response + Transparency Note]
    C -.-> H[Longitudinal Memory]
    H -.-> D
```

> The full architecture diagram is in [`diagrams/system-architecture.mmd`](diagrams/system-architecture.mmd).

---

## The problem

Stateless AI treats every interaction as independent. It cannot:

- detect when a user is struggling and simplify its response,
- detect when a user is highly uncertain and ask for clarification,
- detect when a user is in a high-stakes context and hedge appropriately,
- remember what interaction patterns have worked for this user before.

Naive personalization, however, is dangerous. It can:

- classify users by protected characteristics,
- imply medical or neurological claims,
- silently restrict access to information,
- manipulate rather than assist.

Neuro-Continuum proposes an architecture that attempts to capture the
*benefits* of contextual adaptation while being explicit about its
*limits*.

---

## The hypothesis

> Estimating a small set of interpretable, *behavioural* latent states
> from observable interaction signals, and adapting the response policy
> to those states, can measurably improve interaction quality — provided
> that adaptation is uncertainty-aware, transparent, and user-controllable.

This hypothesis is **falsifiable**. The benchmark is designed to be able
to produce positive, neutral, or negative results.

---

## Architecture

The system is organised as a five-stage pipeline:

1. **Feature Engine** — converts raw interaction signals into normalised
   `[0, 1]` feature channels with explicit missingness masks.
2. **State Estimator** — a Bayesian state-space filter that maintains a
   posterior over six interpretable latent dimensions.
3. **Context Router** — selects a response-policy mode using transparent,
   uncertainty-aware, rule-based scoring.
4. **Mixture-of-Experts Policy Layer** — a registry of policy experts,
   each tuned for a different interaction mode.
5. **Safety Guard** — audits every decision and every output against five
   non-negotiable rules.

Cross-cutting subsystems:

- **Longitudinal Memory** — abstract interaction summaries only; never
  raw signals; user-controlled (`forget`, `reset`, `export`).
- **Privacy Boundary** — policy-as-code enforcing data minimisation.
- **Federated Client** — research-prototype abstraction for future
  federated-learning experiments.

See [`docs/architecture.md`](docs/architecture.md) for the full
description and [`diagrams/`](diagrams/) for visual diagrams.

---

## Mathematical formulation

Let `X_t` be observed interaction signals, `S_t` the latent interaction
state, `M_t` longitudinal memory, `C_t` user-controlled priors, and
`T_t` the textual task context. The system estimates:

```text
P(S_t | X_{1:t}, M_t, C_t)
```

The latent state has six dimensions:

```text
S_t = (cognitive_load, arousal, interaction_friction,
       uncertainty, task_complexity, confidence)
```

The response policy `π` is selected by maximising:

```text
π* = argmax_π [ Utility(π)
                - λ₁ · CognitiveLoad(π)
                - λ₂ · Risk(π)
                - λ₃ · UncertaintyPenalty(π) ]
```

See [`docs/scientific-foundation.md`](docs/scientific-foundation.md) for
the full mathematical model and the scientific traditions it draws from.

---

## Context Router

The router selects one of six policy modes:

- `NEUTRAL` — safe default, no adaptation.
- `DEEP_REASONING` — long-form, technical, thorough.
- `LOW_COGNITIVE_LOAD` — concise, prioritised, step-by-step.
- `STRUCTURED_ASSISTANCE` — scaffolded, decomposed.
- `CLARIFICATION` — ask for disambiguation.
- `SAFETY_CAUTION` — conservative, hedged, high-stakes.

**Critical design principle:** if the estimator's confidence is below a
configurable threshold, the router MUST fall back to `NEUTRAL`.
Over-personalising on an uncertain estimate is forbidden by design.

---

## State Estimation

The estimator is a lightweight Kalman-style state-space filter:

```text
S_t = A · S_{t-1} + w_t,    w_t ~ N(0, Q)        (transition)
X_t = H · S_t       + v_t,  v_t ~ N(0, R)        (observation)
```

`A` is the identity (states are persistent). `H` is a fixed,
hand-designed mapping from observation channels to latent dimensions.
The estimator is intentionally conservative — it prefers the prior when
observations are missing or noisy.

All estimates are **probabilistic** and **behavioural**. They are NOT
medical, neurological, or hormonal measurements.

---

## Privacy

The privacy boundary enforces:

```text
raw signals  ->  derived features  ->  latent state  ->  response policy
```

Raw signals NEVER cross the local/central boundary by default. Only
derived features and the latent state are shared. See
[`docs/privacy.md`](docs/privacy.md).

---

## Safety

Five non-negotiable rules, enforced at runtime by the `SafetyGuard`:

1. No biological determinism.
2. No medical diagnosis.
3. No sensitive profiling.
4. No hidden manipulation.
5. Preserve user agency.

See [`docs/safety.md`](docs/safety.md).

---

## Demo

```bash
pip install -e ".[demo]"
streamlit run demo/app.py
```

The demo lets you manipulate synthetic interaction signals and observe,
in real time, the estimated latent state, the router's decision, and
the generated response. Every number is labelled **ESTIMATE**, never
**DIAGNOSIS**.

---

## Quick Start

```bash
git clone https://github.com/neuro-continuum/neuro-continuum.git
cd neuro-continuum
pip install -e ".[dev,demo]"

# Run the test suite
pytest

# Run the benchmark
python experiments/benchmark.py --n-users 40 --output benchmarks/

# Launch the interactive demo
streamlit run demo/app.py
```

The first version works entirely with synthetic data. **No proprietary
API is required. No cloud account is required. No real biometric data
is required.**

---

## Installation

```bash
pip install -e .           # core only
pip install -e ".[demo]"   # + streamlit demo
pip install -e ".[dev]"    # + pytest, ruff, mypy
pip install -e ".[docs]"   # + mkdocs
```

Requires Python 3.11+.

---

## Usage

```python
import neuro_continuum as nc

# Generate synthetic data
gen = nc.SyntheticInteractionGenerator()
traces = gen.generate_dataset(n_users=10)

# Initialise components
estimator = nc.StateEstimator()
router = nc.ContextRouter()
experts = nc.ExpertRegistry.default()
policy = nc.ExpertPolicy(registry=experts)
objective = nc.PolicyObjective()
safety = nc.SafetyGuard()

# Run a single step
state = estimator.estimate(traces[0].interactions[0].observation)
decision = router.route(state)
safe_mode, safe_reason = safety.check_routing(decision.mode, state, decision.reason)
text = policy.respond(safe_mode, prompt="Explain attention.", adaptation_note=safe_reason)
safety.check_output(text)
```

---

## Experiments

| Experiment | What it does |
|------------|-------------|
| `experiments/baseline.py` | Standard LLM-style policy, no context adaptation. |
| `experiments/state_estimation.py` | Measures estimator quality vs ground truth. |
| `experiments/router_ablation.py` | Progressive ablation: baseline → +signals → +state → +memory → full. |
| `experiments/benchmark.py` | Full benchmark with JSON report output. |

---

## Benchmarks

Run the benchmark and inspect the JSON output in `benchmarks/`. See
[`docs/benchmarking.md`](docs/benchmarking.md) for the metric definitions
and how to interpret the results.

The benchmark is **falsifiable**: contextual adaptation does not always
improve every metric. The honest finding, on synthetic data, is that
adding behavioural signals increases utility but does not necessarily
improve preferred-mode selection accuracy.

---

## Limitations

Neuro-Continuum is a research prototype. Honest limitations:

- The state estimator is **not learned** — `H` is hand-designed.
- The router is **rule-based**, not learned.
- The experts are **deterministic mocks**, not LLMs.
- Memory **does not yet bias routing** (plumbing exists).
- Federated learning is a **simulation**, not a real system.
- All data is **synthetic**.
- Confidence calibration is **not validated** on real users.

See [`docs/limitations.md`](docs/limitations.md).

---

## Research Questions

See [`docs/research-agenda.md`](docs/research-agenda.md) for the full
list. Highlights:

- **RQ1**: Can interaction signals reliably estimate latent cognitive-load proxies?
- **RQ2**: Does adaptive response policy improve task completion?
- **RQ3**: When does personalization become counterproductive?
- **RQ4**: How should uncertainty control adaptation strength?
- **RQ5**: Can local state estimation provide useful personalization without exposing sensitive raw data?
- **RQ6**: How can we distinguish helpful adaptation from covert behavioural manipulation?

---

## Roadmap

See [`ROADMAP.md`](ROADMAP.md). High-level:

- **v0.1.0** — Context-adaptive AI research prototype (this release).
- **v0.2.0** — Memory feeds back into routing; calibration validation on synthetic distributions.
- **v0.3.0** — Soft-blend policy experts; graded adaptation strength.
- **v0.4.0** — Real (simulated but principled) federated experiment with DP-FedAvg.
- **v0.5.0** — Plug-in LLM-backed experts behind the existing `Expert` protocol.

---

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md). Contributions that weaken the
safety guard, weaken the privacy boundary, or introduce medical /
deterministic claims will be rejected.

---

## Citation

If you use Neuro-Continuum in your research, please cite it as described
in [`CITATION.cff`](CITATION.cff).

---

## ❓ Frequently Asked Questions

<details>
<summary><b>What is Neuro-Continuum?</b></summary>

Neuro-Continuum is an experimental architecture for context-adaptive AI that estimates probabilistic interaction states from observable behavioral signals (typing dynamics, interaction patterns, optional wearable context) and dynamically selects safer, more useful response policies via a mixture-of-experts layer. It is privacy-preserving, uncertainty-aware, and safety-guarded. The core principle is: **Adaptation ≠ Diagnosis, Personalization ≠ Determinism**.
</details>

<details>
<summary><b>How does Neuro-Continuum work?</b></summary>

The pipeline has 5 stages: (1) Feature Engine normalizes raw interaction signals to `[0,1]` channels with missingness masks, (2) State Estimator runs a Kalman-style Bayesian state-space filter to maintain a posterior over 6 interpretable latent dimensions (`cognitive_load`, `arousal`, `interaction_friction`, `uncertainty`, `task_complexity`, `confidence`), (3) Context Router selects one of 6 policy modes using transparent uncertainty-aware rule-based scoring, (4) Mixture-of-Experts Policy Layer generates the response from the selected expert, (5) Safety Guard audits every decision and output against 5 non-negotiable rules.
</details>

<details>
<summary><b>Is Neuro-Continuum a medical device or diagnostic tool?</b></summary>

**No.** Neuro-Continuum is explicitly NOT a medical device, NOT a diagnostic instrument, and NOT a model of the human brain. It estimates behavioral latent states only — proxies like cognitive load, interaction friction, and uncertainty — never medical or neurological variables. The safety guard enforces 5 rules including **no medical diagnosis** and **no biological determinism**. Every number is labeled ESTIMATE, never DIAGNOSIS.
</details>

<details>
<summary><b>What are the 5 safety rules in Neuro-Continuum?</b></summary>

The 5 non-negotiable safety rules are:
1. **No biological determinism** — never claim genes determine personality or physiology determines capability.
2. **No medical diagnosis** — the system must not diagnose.
3. **No sensitive profiling** — no classification by protected characteristics.
4. **No hidden manipulation** — every adaptation must be transparent and accompanied by a human-readable reason.
5. **Preserve user agency** — the user can always request `standard`, `full`, or `minimal` mode.
</details>

<details>
<summary><b>What is the mathematical model behind Neuro-Continuum?</b></summary>

Neuro-Continuum uses a linear-Gaussian state-space model:

```
S_t = A · S_{t-1} + w_t,    w_t ~ N(0, Q)        (transition, A is identity)
X_t = H · S_t       + v_t,  v_t ~ N(0, R)        (observation)
```

The 6-dimensional latent state is `S_t = (cognitive_load, arousal, interaction_friction, uncertainty, task_complexity, confidence)`. The policy `π` is selected by maximizing:

```
π* = argmax_π [ Utility(π) − λ₁·CognitiveLoad(π) − λ₂·Risk(π) − λ₃·UncertaintyPenalty(π) ]
```
</details>

<details>
<summary><b>Is Neuro-Continuum open source and free?</b></summary>

Yes. Neuro-Continuum is open-source under the **Apache 2.0 license**. The repository includes a modular Python implementation, 74 passing pytest tests, experiments, benchmarks, an interactive Streamlit demo, and a standalone HTML demo. **No proprietary API, no cloud account, and no real biometric data is required** to run it.
</details>

<details>
<summary><b>What is the difference between Neuro-Continuum and traditional AI personalization?</b></summary>

Traditional personalization often classifies users into static segments based on demographics or history. Neuro-Continuum instead estimates a **dynamic, probabilistic latent state at every interaction step** and adapts the response policy accordingly. It never classifies the user, never makes medical claims, and always preserves a user-controlled override. The key distinction is: **Context → Policy Adaptation, NOT Human Classification**.
</details>

<details>
<summary><b>Can I use Neuro-Continuum in production?</b></summary>

**Not yet.** Neuro-Continuum is a research prototype (v0.1.0). Known limitations include: the state estimator is not learned (H is hand-designed), the router is rule-based, the experts are deterministic mocks, memory does not yet bias routing, federated learning is a simulation, all data is synthetic, and confidence calibration is not validated on real users. Real deployment would require extensive independent validation.
</details>

<details>
<summary><b>How do I cite Neuro-Continuum?</b></summary>

See [`CITATION.cff`](CITATION.cff). The BibTeX entry is also available from the GitHub repository's "Cite this repository" button.
</details>

---

## License

Apache License 2.0. See [`LICENSE`](LICENSE).
