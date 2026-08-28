"""Full benchmark — runs the ablation study and writes JSON reports to disk."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from experiments.router_ablation import CONDITIONS  # noqa: E402
from experiments.pipeline import run_pipeline  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Neuro-Continuum benchmark.")
    parser.add_argument("--config", default=None, help="Path to a YAML config (optional).")
    parser.add_argument("--output", default="benchmarks", help="Output directory.")
    parser.add_argument("--n-users", type=int, default=40)
    args = parser.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Running benchmark with {args.n_users} synthetic users per condition...\n")

    results = {}
    for name, cfg in CONDITIONS:
        cfg.n_users = args.n_users
        report = run_pipeline(name, cfg)
        results[name] = report.to_dict()
        print(f"  {name:<28}  SEE={report.state_estimation_error:.3f}  "
              f"PSA={report.policy_selection_accuracy:.3f}  "
              f"Util={report.adaptation_utility:.3f}  "
              f"Safety={report.safety_score:.3f}")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    out_path = out_dir / f"benchmark-{stamp}.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump({"timestamp": stamp, "results": results}, fh, indent=2, default=str)
    print(f"\nBenchmark written to: {out_path}")


if __name__ == "__main__":
    main()
