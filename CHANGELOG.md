# Changelog

All notable changes to Neuro-Continuum will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] — 2026-08-29

### Added
- Initial public release.
- Modular Python implementation under `src/neuro_continuum/`.
- Bayesian state-space estimator (`state.estimator.StateEstimator`).
- Six-dimensional latent state (`state.latent_state.LatentState`).
- Feature engine with typing, interaction, and optional wearable signals
  (`features.engine.FeatureEngine`).
- Uncertainty-aware context router with six policy modes
  (`router.router.ContextRouter`).
- Mixture-of-experts policy layer with five deterministic mock experts
  (`experts.experts`).
- Policy objective with configurable λ weights
  (`policy.objective.PolicyObjective`).
- Safety guard enforcing five non-negotiable rules
  (`safety.guard.SafetyGuard`).
- Privacy boundary as policy-as-code (`privacy.privacy.PrivacyBoundary`).
- Abstract federated client interface + simulated client
  (`privacy.privacy.FederatedClient`, `SimulatedFederatedClient`).
- Longitudinal memory with `forget`, `reset`, `export`
  (`memory.memory.LongitudinalMemory`).
- Synthetic data generator
  (`data.synthetic.SyntheticInteractionGenerator`).
- Evaluation metrics with bootstrap CIs (`evaluation.metrics`).
- Experiments: baseline, state estimation, router ablation, full benchmark.
- Streamlit demo (`demo/app.py`).
- Documentation: architecture, scientific foundation, safety, privacy,
  ethics, limitations, benchmarking, research agenda.
- Mermaid diagrams: system architecture, state estimation, context
  router, privacy boundary, federated learning.
- 74 pytest tests, all passing.
- Default and research YAML configs.
- Apache 2.0 license, CITATION.cff, CONTRIBUTING.md, CODE_OF_CONDUCT.md,
  SECURITY.md, ROADMAP.md.

### Known limitations
- The state estimator is not learned — `H` is hand-designed.
- The router is rule-based, not learned.
- The experts are deterministic mocks, not LLMs.
- Memory does not yet bias routing (plumbing exists).
- Federated learning is a simulation, not a real system.
- All data is synthetic.
- Confidence calibration is not validated on real users.
