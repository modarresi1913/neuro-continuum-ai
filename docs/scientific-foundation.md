# Scientific Foundation

This document describes the mathematical model behind Neuro-Continuum and
cites the scientific traditions it draws from.

## 1. Position

Neuro-Continuum is a *research prototype* that explores whether AI systems
can improve interaction quality by estimating contextual latent states from
observable interaction signals and adapting response policies accordingly.

It is **not** a model of the human brain. It is **not** a medical device.
It is **not** a diagnostic instrument.

The project distinguishes carefully between:

- **Established science** — cited below.
- **Hypothesis** — that contextual adaptation can measurably improve
  interaction quality.
- **Engineering proposal** — the architecture in this repository.
- **Experimental result** — the benchmark numbers produced by
  `experiments/benchmark.py` on synthetic data.
- **Speculation** — explicitly labelled as such in `docs/research-agenda.md`.

## 2. Mathematical model

Let:

- `X_t` — observed interaction signals at time `t` (typing, interaction,
  optional wearable).
- `S_t` — latent user interaction state at time `t`.
- `M_t` — longitudinal memory summarising past interactions.
- `C_t` — user-controlled contextual priors (overrides, preferences).
- `T_t` — current textual / task context.

The system estimates:

```
P(S_t | X_{1:t}, M_t, C_t)
```

The latent state has six interpretable dimensions:

```
S_t = (cognitive_load, arousal, interaction_friction,
       uncertainty, task_complexity, confidence)
```

All dimensions are normalised to `[0, 1]` and accompanied by a posterior
variance. The `confidence` dimension is the estimator's own calibrated
confidence in the current estimate.

## 3. State-space formulation

We use a linear-Gaussian state-space model:

```
S_t = A · S_{t-1} + w_t,    w_t ~ N(0, Q)        (transition)
X_t = H · S_t       + v_t,  v_t ~ N(0, R)        (observation)
```

In the prototype, `A` is the identity matrix (states are persistent) and
`H` is a fixed, hand-designed mapping from observation channels to latent
dimensions. This is a deliberate choice:

- We do not have enough training data to learn `H` reliably.
- A transparent, fixed `H` is auditable.
- The estimator is intentionally conservative.

The update step is a per-dimension Kalman update:

```
K = prior_var / (prior_var + R_eff)
S_t[latent] = S_{t-1}[latent] + K · (obs_target - S_{t-1}[latent])
posterior_var = (1 - K) · prior_var
```

where `R_eff` increases when fewer observation channels are present
(sparse evidence -> larger effective observation noise).

## 4. Policy objective

The system selects a response policy `π` by maximising:

```
π* = argmax_π [ Utility(π)
                - λ₁ · CognitiveLoad(π)
                - λ₂ · Risk(π)
                - λ₃ · UncertaintyPenalty(π) ]
```

The weights `λ₁, λ₂, λ₃` are configurable in `configs/default.yaml`.
The per-mode profiles (`Utility`, `CognitiveLoad`, `Risk`) are
heuristic, hand-designed priors — they are **not** fitted to data.

## 5. Scientific traditions

The architecture draws on (and explicitly does not claim to advance):

- **Bayesian inference & state-space models** — Kalman, R. E. (1960).
  *A New Approach to Linear Filtering and Prediction Problems.*
  ASME Journal of Basic Engineering.
- **Predictive processing** — Clark, A. (2013). *Whatever next? Predictive
  brains, situated agents, and the future of cognitive science.*
  Behavioral and Brain Sciences.
- **Cognitive load theory** — Sweller, J. (1988). *Cognitive load during
  problem solving: Effects on learning.* Cognitive Science.
- **Mixture of experts** — Jacobs, R. A., Jordan, M. I., Nowlan, S. J.,
  & Hinton, G. E. (1991). *Adaptive Mixtures of Local Experts.*
  Neural Computation.
- **Human-computer interaction & adaptive interfaces** — Jameson, A. (2003).
  *Adaptive Interfaces and Agents.* In: The Human-Computer Interaction
  Handbook.
- **Uncertainty calibration** — Guo, C., Pleiss, G., Sun, Y., & Weinberger,
  K. Q. (2017). *On Calibration of Modern Neural Networks.*
  ICML.
- **Privacy-preserving ML** — Dwork, C. (2008). *Differential Privacy: A
  Survey of Results.* TMFCS.
- **Federated learning** — McMahan, H. B., Moore, E., Ramage, D.,
  Hampson, S., & Arcas, B. A. (2017). *Communication-Efficient Learning of
  Deep Networks from Decentralized Data.* AISTATS.
- **Responsible AI** — Mitchell, M. et al. (2019). *Model Cards for Model
  Reporting.* FAT*.
- **Behavioral signal processing** — Cummins, N., Scherer, S., Krajewski, J.,
  Schnieder, S., Epps, J., & Quatieri, T. F. (2015). *A review of depression
  and suicide risk assessment using speech analysis.* Speech Communication.

All citations are real. If you find a citation that does not resolve,
please open an issue — fabricated references are not acceptable in this
project.

## 6. What is NOT claimed

- The system does **not** estimate cortisol, dopamine, serotonin, or any
  hormone.
- The system does **not** infer prefrontal cortex activity, amygdala
  response, or any neurological variable.
- The system does **not** diagnose ADHD, autism, depression, anxiety, PTSD,
  or any other condition.
- The system does **not** classify users by gender, ethnicity, age,
  disability, or any protected characteristic.
- The system does **not** predict future behaviour deterministically.

## 7. See also

- `docs/limitations.md` — what the prototype cannot yet do.
- `docs/research-agenda.md` — open research questions.
- `docs/safety.md` — the five safety rules.
