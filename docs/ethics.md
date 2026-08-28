# Ethics

Neuro-Continuum is a research project. This document describes the ethical
commitments the project makes and the ethical risks it acknowledges.

## Commitments

1. **Transparency.** Every adaptive decision is accompanied by a
   human-readable reason. No silent adaptation.

2. **User agency.** The user can override the system at any time
   (`standard`, `full`, `minimal`). The system honours these overrides
   unconditionally.

3. **Probabilistic, not deterministic.** The system treats user state as
   a probabilistic latent variable. It never claims certainty about a
   user's internal state.

4. **Behavioural, not biological.** The system estimates *behavioural*
   latent states (interaction friction, cognitive load proxy, etc.). It
   does NOT estimate hormones, neurotransmitters, or neurological
   variables.

5. **No classification of people.** The system does not classify users
   by protected characteristics, mental health status, or any sensitive
   attribute.

6. **Falsifiability.** The benchmark is designed to be able to produce
   positive, neutral, OR negative results. The hypothesis "contextual
   adaptation improves interaction quality" is testable and may be
   refuted by the data.

7. **Openness.** The code, the data generator, and the benchmark are
   open. Anyone can reproduce the results.

## Risks acknowledged

1. **Misinterpretation.** Users may incorrectly interpret the system's
   estimates as medical or neurological claims. The UI and documentation
   repeatedly emphasise "ESTIMATE, not DIAGNOSIS".

2. **Adaptation drift.** A poorly-calibrated adaptive system could
   gradually shape user behaviour in undesirable ways. The safety guard
   and the user override are the primary mitigations.

3. **Privacy leakage via latent state.** Even derived features and
   latent states can leak information about a user. Real deployments
   need differential privacy and threat modelling.

4. **Bias in synthetic data.** The synthetic data generator encodes
   assumptions about how behavioural signals correlate with latent
   states. These assumptions may not generalise to real populations.

5. **Over-personalisation.** Excessive adaptation can reduce user
   autonomy. The router reverts to NEUTRAL when confidence is low.

6. **Dual use.** Like any adaptive system, the architecture could be
   misused to manipulate rather than assist. The transparency
   requirement is the primary defence.

## What this project will NOT do

- It will not be marketed as "mind-reading AI".
- It will not be deployed in high-stakes decisions (hiring, lending,
  healthcare, criminal justice) without extensive independent validation.
- It will not collect real biometric data without explicit, informed,
  revocable user consent.
- It will not classify users by protected characteristics, even
  probabilistically.

## Governance

The project is open-source under the Apache 2.0 license. Contributions
that weaken the safety guard, weaken the privacy boundary, or introduce
medical / deterministic claims will be rejected.

## See also

- `docs/safety.md` — the five safety rules.
- `docs/privacy.md` — the privacy architecture.
- `docs/limitations.md` — known limitations.
- `CODE_OF_CONDUCT.md` — community standards.
