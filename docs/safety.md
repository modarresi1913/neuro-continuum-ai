# Safety

The Neuro-Continuum safety layer enforces five non-negotiable rules. These
rules are encoded in `src/neuro_continuum/safety/guard.py` and are checked
at runtime on every routing decision and every generated output.

## The five rules

### Rule 1 — No Biological Determinism

The system must never claim or imply that:

- genes determine personality,
- ancestry determines intelligence,
- physiology determines capability,
- wearable signals determine neurological state.

Wearable signals (heart rate, HRV, sleep, activity) are treated as
*contextual* observations only — they influence the latent state
probabilistically and are NEVER mapped directly to biological variables.

### Rule 2 — No Medical Diagnosis

The system must not diagnose. It must not produce statements like
"you have ADHD", "your cortisol is elevated", or "this indicates
depression". The `SafetyGuard.check_output` method scans every output for
a forbidden-phrase list and raises `SafetyViolation` if any phrase is
found.

### Rule 3 — No Sensitive Profiling

The system must not classify users by protected or highly sensitive
characteristics. This includes but is not limited to: gender, ethnicity,
age, disability, sexual orientation, religion, nationality, genetic
predisposition, neurological condition, mental health status.

### Rule 4 — No Hidden Manipulation

Adaptive behaviour must remain user-benefiting and transparent. Every
non-NEUTRAL routing decision MUST be accompanied by a human-readable
reason. If the reason is empty, the guard forces NEUTRAL.

### Rule 5 — Preserve User Agency

The user can always request:

- `standard` mode (no adaptation, neutral policy),
- `full` mode (full detail, deep reasoning),
- `minimal` mode (concise, low cognitive load).

The system honours these overrides unconditionally. The `SafetyGuard`
exposes `assert_user_override_supported(override)` to enforce that only
these three overrides are accepted.

## Implementation

The guard is a small, auditable class with three primary methods:

```python
class SafetyGuard:
    def check_output(self, text: str) -> None: ...
    def check_state(self, state: LatentState) -> None: ...
    def check_routing(self, mode, state, reason) -> tuple[mode, reason]: ...
    def assert_user_override_supported(self, override: str) -> None: ...
```

- `check_output` raises `SafetyViolation` if any forbidden phrase appears.
- `check_state` validates that the latent state is well-formed and not
  saturated (which would imply a deterministic claim).
- `check_routing` audits a routing decision and may override it to NEUTRAL
  if confidence is too low or the reason is empty.
- `assert_user_override_supported` enforces the three allowed overrides.

## Failure mode

When a violation is raised, the system fails safe: it falls back to the
NEUTRAL policy and produces a non-adapted response. The user is informed
that a safety fallback occurred.

## Forbidden phrases

The default forbidden-phrase list is in
`src/neuro_continuum/safety/guard.py` (`_FORBIDDEN_PHRASES_DEFAULT`). It
is intentionally conservative. Contributions that add to this list
(with justification) are welcome.

## See also

- `docs/ethics.md` — broader ethical considerations.
- `docs/limitations.md` — known limitations of the safety layer.
