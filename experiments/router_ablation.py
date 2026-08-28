"""Ablation study — compares progressive subsets of the architecture.

Conditions
----------
1. ``baseline``              — no signals, no state, no memory.
2. ``+behavioral_signals``   — observations feed the estimator (single-step).
3. ``+temporal_state``       — estimator runs incrementally across the trace.
4. ``+longitudinal_memory``  — memory records per-step summaries.
5. ``full``                  — Neuro-Continuum with all subsystems on.

The study is *falsifiable*: if context adaptation does not help, the
baseline will outperform the full system on at least one metric.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from experiments.pipeline import PipelineConfig, run_pipeline  # noqa: E402


CONDITIONS = [
    ("baseline",              PipelineConfig(False, False, False)),
    ("+behavioral_signals",   PipelineConfig(True,  False, False)),
    ("+temporal_state",       PipelineConfig(True,  True,  False)),
    ("+longitudinal_memory",  PipelineConfig(True,  True,  True)),
    ("full_neuro_continuum",  PipelineConfig(True,  True,  True)),
]


def main() -> None:
    out = {}
    for name, cfg in CONDITIONS:
        print(f"\n=== {name} ===")
        report = run_pipeline(name, cfg)
        out[name] = report.to_dict()
        print(json.dumps({k: v for k, v in report.to_dict().items()
                          if k in {"state_estimation_error",
                                   "policy_selection_accuracy",
                                   "adaptation_utility",
                                   "user_agency_score",
                                   "safety_score"}}, indent=2, default=str))

    # Compact summary table.
    print("\n=== Summary ===")
    print(f"{'condition':<28}{'SEE':>10}{'PSA':>10}{'Util':>10}{'Agency':>10}{'Safety':>10}")
    for name, r in out.items():
        print(
            f"{name:<28}"
            f"{r['state_estimation_error']:>10.3f}"
            f"{r['policy_selection_accuracy']:>10.3f}"
            f"{r['adaptation_utility']:>10.3f}"
            f"{r['user_agency_score']:>10.3f}"
            f"{r['safety_score']:>10.3f}"
        )


if __name__ == "__main__":
    main()
