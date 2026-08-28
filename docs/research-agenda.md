# Research Agenda

This document lists the open research questions Neuro-Continuum is
designed to investigate. Each question is testable, and the answer is
not presupposed.

## RQ1 — Can interaction signals reliably estimate latent cognitive-load proxies?

The synthetic generator encodes a positive correlation between behavioural
friction (backspaces, pauses, corrections) and a synthetic "cognitive
load" ground truth. The benchmark measures the MAE between the
estimator's output and this ground truth.

**Open question**: does this correlation hold for real users, or is it
an artefact of the synthetic generator?

**How to test**: collect (with consent) real interaction traces with a
ground-truth cognitive load proxy (e.g. a self-report scale), then
re-run the benchmark.

## RQ2 — Does adaptive response policy improve task completion?

The current benchmark measures *utility* (a heuristic objective), not
actual task completion. A real evaluation would need a task-completion
metric defined per use case.

**Open question**: does adaptation improve measurable task outcomes, or
does it merely shift the *style* of the response?

## RQ3 — When does personalization become counterproductive?

The benchmark already shows cases where adding signals *decreases*
preferred-mode accuracy. This is a feature, not a bug — it suggests
that adaptation has failure modes.

**Open question**: under what conditions should the system *refuse to
adapt* even when it has signal?

**How to test**: introduce adversarial synthetic users whose
preferences deliberately mismatch the router's heuristics, then measure
whether the safety guard's "low confidence -> NEUTRAL" rule mitigates
the harm.

## RQ4 — How should uncertainty control adaptation strength?

The current design uses a single confidence threshold (`0.55` by
default). Below it, the system reverts to NEUTRAL. Above it, the system
adapts at full strength.

**Open question**: should adaptation be *graded* (e.g. blend NEUTRAL
with the selected mode) rather than binary?

**How to test**: introduce a soft-blend variant of the experts and
compare benchmark metrics.

## RQ5 — Can local state estimation provide useful personalization without exposing sensitive raw data?

The privacy boundary is designed to send only derived features and the
latent state to the central policy layer. But the latent state itself
may leak information about a user.

**Open question**: how much information does the latent state leak,
and is differential privacy on the latent state feasible?

**How to test**: implement a DP-noised variant of the state estimator
and measure the privacy-utility tradeoff.

## RQ6 — How can we distinguish helpful adaptation from covert behavioural manipulation?

This is the deepest open question. Helpful adaptation respects user
agency; manipulation does not. The transparency requirement is the
primary defence, but transparency alone is not sufficient.

**Open question**: can we define a formal "manipulation score" that
detects when adaptation is steering the user toward outcomes that are
not in their interest?

**How to test**: define a synthetic "manipulative expert" that subtly
steers users toward a target action, and check whether the safety guard
(or a new audit component) can detect it.

## RQ7 — Can federated learning improve personalization without centralising sensitive data?

The bundled federated client is a simulation. A real federated system
would let each user's local model improve without sending raw data to
a central server.

**Open question**: is the privacy-utility tradeoff of federated
learning favourable for this architecture?

**How to test**: implement a real (simulated but principled) federated
experiment with DP-FedAvg and compare against the centralised baseline.

## RQ8 — How does the system behave under distribution shift?

The synthetic generator produces i.i.d. traces. Real users drift over
time (fatigue, mood, learning).

**Open question**: does the state estimator's temporal smoothing
handle drift gracefully, or does it lag too much?

## Contributing to the research agenda

If you would like to propose a new research question, please open an
issue with the `research-question` label. Be concrete: state the
hypothesis, the test, and the falsifiable outcome.
