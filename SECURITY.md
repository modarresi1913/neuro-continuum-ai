# Security Policy

## Reporting a vulnerability

If you discover a security vulnerability in Neuro-Continuum, please
report it responsibly:

1. **Do not** open a public GitHub issue.
2. Email security@neuro-continuum.org (placeholder — replace before
   public launch) with a description of the vulnerability and, if
   possible, a minimal reproduction.
3. You will receive an acknowledgement within 72 hours.

## Scope

The following are considered security-relevant:

- Any weakness in the **privacy boundary** that allows raw signals to
  cross the local/central boundary when they should not.
- Any weakness in the **safety guard** that allows forbidden phrases
  (medical, deterministic, profiling) to reach the user.
- Any path that allows the system to **silently override a user override**
  (`standard` / `full` / `minimal`).
- Any deserialisation or code-execution vulnerability in the
  configuration loader or the demo.

The following are NOT security-relevant (please open a regular issue):

- A benchmark number that does not match your expectations.
- A routing decision you disagree with.
- A heuristic that you think is suboptimal.

## Supported versions

Only the latest minor release receives security updates.

## Hardening recommendations for deployments

- Keep `privacy.allow_central_raw_signals = false` (the default).
- Keep `safety.enforce_no_medical_diagnosis = true` (the default).
- Do not deploy the federated client simulation in production — it is
  a research prototype.
- Do not connect the demo to the internet without authentication.
- Audit the forbidden-phrase list and extend it for your domain.
