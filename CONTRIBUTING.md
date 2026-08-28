# Contributing to Neuro-Continuum

Thank you for your interest in contributing. This project has a small
number of hard rules — please read them carefully before opening a PR.

## Hard rules (non-negotiable)

1. **No medical or deterministic claims.** Contributions that introduce
   language implying diagnosis, biological determinism, or classification
   by protected characteristics will be rejected. The forbidden-phrase
   list in `src/neuro_continuum/safety/guard.py` is the canonical
   reference.

2. **No weakening of the safety guard.** The five rules in
   `docs/safety.md` are non-negotiable. If you believe a rule should be
   refined, open an issue first; do not change the implementation in a PR
   without prior discussion.

3. **No weakening of the privacy boundary.** Raw signals must never cross
   the local/central boundary by default. If you need to add a new data
   flow, route it through `PrivacyBoundary.filter_for_central`.

4. **No fabricated science.** All citations must be real. If you add a
   reference, verify it resolves. Fabricated DOIs, authors, or results
   are grounds for immediate rejection.

5. **No fake benchmark numbers.** If you add an experiment, run it and
   report the actual numbers. Do not paste numbers from a paper or a
   different run.

## Development workflow

```bash
git clone https://github.com/neuro-continuum/neuro-continuum.git
cd neuro-continuum
pip install -e ".[dev,demo]"

# Run tests
pytest

# Run the linter
ruff check src tests experiments demo

# Run the benchmark
python experiments/benchmark.py --n-users 30 --output benchmarks/
```

## Pull request checklist

- [ ] Tests pass (`pytest`).
- [ ] Linter passes (`ruff check`).
- [ ] No new forbidden phrases introduced.
- [ ] No new raw-signal data flow introduced (use the privacy boundary).
- [ ] Documentation updated if behaviour changed.
- [ ] Benchmark numbers (if applicable) are real and reproducible.

## Adding a new expert

1. Implement the `Expert` protocol in `src/neuro_continuum/experts/`.
2. Register it in `ExpertRegistry.default()`.
3. Add a corresponding `PolicyMode` if needed (rare).
4. Add a per-mode profile in `src/neuro_continuum/policy/objective.py`.
5. Add tests in `tests/test_policy.py`.

## Adding a new metric

1. Implement the metric as a pure function in
   `src/neuro_continuum/evaluation/metrics.py`.
2. Call it from `evaluate_run`.
3. Add tests in `tests/test_evaluation.py`.

## Reporting issues

- Bugs: include a minimal reproduction (Python snippet + version).
- Safety concerns: tag with `safety` and describe the failing scenario.
- Research questions: tag with `research-question`.

## Code of conduct

See [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md). Be kind. Be precise. Be
honest about limitations.
