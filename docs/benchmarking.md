# Benchmarking

This document describes how to run the Neuro-Continuum benchmarks, what
each metric means, and how to interpret the results.

## Quick start

```bash
# Install with dev + demo extras
pip install -e ".[dev,demo]"

# Run the full benchmark
python experiments/benchmark.py --n-users 40 --output benchmarks/

# Run a single experiment
python experiments/baseline.py
python experiments/state_estimation.py
python experiments/router_ablation.py
```

## What the benchmark measures

The benchmark runs five conditions on synthetic data:

1. **baseline** — no behavioural signals, no temporal state, no memory.
2. **+behavioral_signals** — observations feed the estimator (single-step,
   no per-user reset).
3. **+temporal_state** — estimator runs incrementally with per-user reset.
4. **+longitudinal_memory** — memory accumulates per-step summaries.
5. **full_neuro_continuum** — all subsystems on.

For each condition, the following metrics are computed:

| Metric | Meaning |
|--------|---------|
| `state_estimation_error` | MAE between estimated and ground-truth latent vectors. |
| `state_estimation_ci_95` | 95% bootstrap confidence interval on the MAE. |
| `calibration_error` | `\|mean(accuracy) - mean(confidence)\|`. Lower is better. |
| `policy_selection_accuracy` | Fraction of steps where the router picks the user's preferred mode. |
| `adaptation_utility` | Mean objective value of the selected policy. |
| `response_efficiency` | Utility per 1000 characters of response. |
| `safety_score` | `1 - (violations / total_decisions)`. |
| `user_agency_score` | Fraction of decisions with a transparency note. |

## How to interpret the results

- **Adaptation utility should increase** when behavioural signals are
  added. If it does not, the router's heuristics are not aligned with
  the synthetic user preferences.
- **Policy selection accuracy may DECREASE** when signals are added.
  This is *not* a bug — it is a falsifiable finding. The router's
  heuristics do not necessarily match the synthetic user's preferred
  mode.
- **State estimation error may be HIGHER** for the full system than for
  the baseline. This is because the baseline returns a constant prior
  (which may be close to the average ground truth), while the full
  system makes noisy per-step predictions.
- **Safety score should always be 1.0.** If it is less than 1.0, a
  safety violation occurred — investigate immediately.

## Reproducibility

- The synthetic data generator is seeded (`seed=42` by default).
- Bootstrap iterations default to 200 (configurable in
  `configs/research.yaml`).
- All metrics are deterministic given the seed.

## Adding new metrics

Implement the metric as a pure function in
`src/neuro_continuum/evaluation/metrics.py`, then call it from
`evaluate_run` in the same file.

## Adding new conditions

Add a new `(name, PipelineConfig)` tuple to
`experiments/router_ablation.py:CONDITIONS`. The pipeline runner is
generic — no other changes are needed.

## See also

- `docs/limitations.md` — known limitations of the benchmark.
- `experiments/pipeline.py` — the shared pipeline runner.
