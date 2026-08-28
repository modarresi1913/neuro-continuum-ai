# Roadmap

This document describes the planned evolution of Neuro-Continuum. Dates
are intentionally omitted — this is a research project, not a product.

## v0.1.0 — Context-Adaptive AI Research Prototype (this release)

- Modular Python implementation.
- Bayesian state-space estimator (Kalman-style, fixed `H`).
- Uncertainty-aware context router with six policy modes.
- Mixture-of-experts policy layer (deterministic mock experts).
- Safety guard with five non-negotiable rules.
- Privacy boundary (policy-as-code).
- Longitudinal memory (user-controlled: `forget`, `reset`, `export`).
- Synthetic data generator.
- Experiments: baseline, state estimation, ablation, benchmark.
- Streamlit demo.
- Documentation: architecture, scientific foundation, safety, privacy,
  ethics, limitations, benchmarking, research agenda.
- Mermaid diagrams.

## v0.2.0 — Memory feedback & calibration

- Memory feeds back into the router's scoring.
- Calibration validation on a broader synthetic distribution sweep.
- Per-mode objective profiles fitted (carefully) to synthetic data.
- Better confidence calibration formula, validated against ground truth.

## v0.3.0 — Graded adaptation

- Soft-blend policy experts (blend NEUTRAL with the selected mode based
  on confidence).
- Graded adaptation strength (no longer binary).
- A new ablation condition: `+graded_adaptation`.

## v0.4.0 — Principled federated experiment

- Real (simulated but principled) federated experiment with DP-FedAvg.
- Threat model document.
- Privacy-utility tradeoff benchmark.

## v0.5.0 — Plug-in LLM-backed experts

- The `Expert` protocol stays unchanged.
- A new `LLMExpert` adapter that wraps any OpenAI-compatible / local LLM.
- A new ablation: `+llm_experts` vs `+mock_experts`.

## v0.6.0 — Real-data pilot (with IRB approval)

- A small, consented, IRB-approved data collection.
- Re-train the estimator's `H` on real (anonymised) data.
- Re-validate the safety guard's forbidden-phrase list.

## v0.7.0 — Multi-language & multi-modality

- Speech input (with consent).
- Vision input (with consent).
- Multi-language router.

## Beyond v1.0

- Formal manipulation score (RQ6).
- Distribution-shift evaluation (RQ8).
- Real federated deployment pilot.

## Non-goals

The project will NOT:

- Become a medical device.
- Classify users by protected characteristics.
- Be deployed in high-stakes decisions without extensive independent
  validation.
- Add any feature that violates the five safety rules.
