# Limitations

Neuro-Continuum is a research prototype. This document is an honest list
of what it cannot yet do, and what it will never do.

## What it cannot yet do

### 1. The state estimator is not learned

The observation matrix `H` is hand-designed, not fitted. The Kalman
update uses fixed noise variances. A real deployment would learn these
from data — but doing so requires labelled ground truth, which we
explicitly do not collect (see `docs/privacy.md`).

### 2. The router is rule-based

The router uses transparent, hand-designed scoring rules. It does not
learn from feedback. This is a deliberate PoC choice — explainability
matters more than marginal accuracy gains in a research prototype.

### 3. The experts are deterministic mocks

The bundled experts produce templated responses. They do not call an
LLM. Real deployments would plug in small local models or LLM-backed
experts behind the same `Expert` protocol.

### 4. Memory does not yet bias routing

The longitudinal memory stores summaries but does not yet feed back
into the router's scoring. The plumbing exists (`mem_summary` is
computed in `experiments/pipeline.py`) but is not yet consumed. This
is documented as future work.

### 5. No real federated learning

The bundled federated client is a deterministic in-process simulation.
It does not implement secure aggregation, differential privacy, or any
real federated-learning defence. See `docs/privacy.md`.

### 6. No real biometric data

All data is synthetic. The synthetic generator encodes assumptions
about how behavioural signals correlate with latent states. These
assumptions may not generalise to real populations.

### 7. No calibration on real users

The confidence calibration formula is a hand-designed heuristic. It has
not been validated on real users. The calibration error reported by
the benchmark is computed against the synthetic ground truth, which is
itself a model.

### 8. Single-language, single-modality

The system handles text-based interaction only. No speech, no vision,
no multi-language support.

## What it will NOT do

- It will not measure brain activity, hormones, or any biological variable.
- It will not diagnose any medical or psychiatric condition.
- It will not classify users by protected characteristics.
- It will not silently restrict access to information.
- It will not be deployed in high-stakes decisions without extensive
  independent validation.

## Known experimental findings

When run on synthetic data with the default configuration, the benchmark
typically produces:

- **baseline** (no signals, no state, no memory): low utility, NEUTRAL
  always selected, ~30% preferred-mode accuracy (i.e. the fraction of
  synthetic users whose preferred mode is NEUTRAL).
- **+behavioral_signals**: utility increases substantially, but
  preferred-mode accuracy may DECREASE — the router's heuristics do not
  perfectly match the synthetic user's preferred mode.
- **+temporal_state**: small additional improvement in state estimation
  error.
- **+longitudinal_memory**: no measurable effect yet (because memory
  does not feed back into routing — see limitation 4 above).

These findings are **honest**. They demonstrate that the system is
falsifiable: contextual adaptation does not always improve every metric.

## See also

- `docs/research-agenda.md` — open questions.
- `docs/safety.md` — the safety guard.
- `experiments/benchmark.py` — reproduce the numbers yourself.
