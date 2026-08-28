"""State estimation experiment — measures estimator quality vs ground truth."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from neuro_continuum import StateEstimator, SyntheticInteractionGenerator  # noqa: E402
from neuro_continuum.evaluation import state_estimation_error, calibration_error, bootstrap_ci  # noqa: E402
import numpy as np  # noqa: E402


def main() -> None:
    gen = SyntheticInteractionGenerator()
    traces = gen.generate_dataset(n_users=30)

    estimator = StateEstimator()

    preds = []
    gts = []
    per_step_errs = []

    for trace in traces:
        estimator.reset()
        for step in trace.interactions:
            state = estimator.estimate(step.observation)
            preds.append(state)
            gts.append(step.ground_truth_state)
            err = float(np.mean(np.abs(state.to_vector() - step.ground_truth_state.to_vector())))
            per_step_errs.append(err)

    see = state_estimation_error(preds, gts)
    ce = calibration_error(preds, gts)
    ci = bootstrap_ci(per_step_errs, n_iter=200)

    out = {
        "n_interactions": len(preds),
        "state_estimation_error": see,
        "state_estimation_ci_95": ci,
        "calibration_error": ce,
        "mean_per_step_error": float(np.mean(per_step_errs)),
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
