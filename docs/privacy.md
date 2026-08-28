# Privacy

Neuro-Continuum is designed around **data minimisation** as a first
principle. The privacy boundary is policy-as-code: every
privacy-relevant decision is explicit and auditable.

## Architecture

```
Local device                         Central policy layer
============                         ====================

raw signals                          router + experts
   |                                    ^
   v                                    |
feature engine  -- features only ---->  |
   |                                    |
   v                                    |
state estimator -- latent state only -->+
   |
   v
longitudinal memory (local)
```

Raw signals NEVER cross the local/central boundary by default. Only
derived features and the latent state are shared with the central policy
layer.

## The PrivacyBoundary class

`src/neuro_continuum/privacy/privacy.py` defines:

```python
class PrivacyBoundary:
    config: PrivacyConfig

    def can_send_raw_signals(self) -> bool: ...
    def can_store_features(self) -> bool: ...
    def can_store_state(self) -> bool: ...
    def can_store_raw(self) -> bool: ...

    def filter_for_central(
        self, raw_typing, raw_interaction, raw_wearable,
        feature_engine, timestamp
    ) -> Observation: ...

    def audit(self) -> dict: ...
```

The `filter_for_central` method is the single chokepoint through which
all data flowing to the central policy layer must pass. It always returns
an `Observation` (derived features) — never raw events.

## Configuration

The default privacy configuration (`configs/default.yaml`) is:

```yaml
privacy:
  raw_signal_storage: false
  feature_storage: true
  state_storage: true
  allow_central_raw_signals: false
```

This means:

- Raw signals are NOT stored persistently.
- Derived features MAY be stored (configurable).
- Latent state MAY be stored (configurable).
- The central policy engine NEVER receives raw signals.

## Wearable signals — special note

Wearable signals (heart rate, HRV, sleep duration, activity level) are
OPTIONAL contextual inputs. They are tagged with a `source` field
(`user_provided`, `simulated`, `unknown`) so that downstream components
can reason about their provenance.

Wearable signals are NEVER mapped to biological variables. The system
explicitly refuses to compute "cortisol from HRV" or "dopamine from
sleep" — these mappings are forbidden by the safety layer.

## Federated learning — research prototype only

The bundled federated learning components are a **research prototype**.
They demonstrate the *protocol* (local update, submit update, aggregate)
but they do NOT implement:

- secure aggregation,
- differential privacy (DP-SGD / DP-FedAvg),
- threat modelling against honest-but-curious servers,
- gradient inversion attack defences,
- client identity protection,
- robustness to client drop-out.

Real deployment would require all of the above. The simulation exists
solely to make ablation studies possible.

## See also

- `docs/safety.md` — the safety rules.
- `docs/ethics.md` — broader ethical considerations.
- `diagrams/privacy-boundary.mmd` — visual diagram.
