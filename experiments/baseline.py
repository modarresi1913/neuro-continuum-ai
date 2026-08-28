"""Baseline experiment — standard LLM-style policy, no context adaptation."""
from __future__ import annotations

import json
import sys
from pathlib import Path

# Ensure src is importable when run as a script.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from experiments.pipeline import PipelineConfig, run_pipeline  # noqa: E402


def main() -> None:
    cfg = PipelineConfig(
        use_behavioral_signals=False,
        use_temporal_state=False,
        use_longitudinal_memory=False,
        n_users=30,
        interactions_per_user=15,
    )
    report = run_pipeline("baseline-no-context", cfg)
    print(json.dumps(report.to_dict(), indent=2, default=str))


if __name__ == "__main__":
    main()
