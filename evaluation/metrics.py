"""Offline scoring. Evaluation outcomes never flow back into the agent."""

import numpy as np
from scipy.special import ndtri

from environments.lab import FloatArray
from models.surrogate import Prediction


COVERAGE_LEVELS = (0.50, 0.80, 0.90, 0.95)


def calibration(
    prediction: Prediction, outcomes: FloatArray, noise_sd: float
) -> dict[str, float]:
    variance = prediction.variance + noise_sd**2
    error = outcomes - prediction.mean
    z = np.abs(error) / np.sqrt(variance)
    result = {
        "rmse": float(np.sqrt(np.mean(error**2))),
        "nlpd": float(np.mean(0.5 * (np.log(2 * np.pi * variance) + z**2))),
        "mean_predictive_sd": float(np.sqrt(variance).mean()),
    }
    for level in COVERAGE_LEVELS:
        result[f"coverage_{int(level * 100)}"] = float(np.mean(z <= ndtri((1 + level) / 2)))
    return result


def first_hit(best: FloatArray, regret: FloatArray, tolerance: float) -> int | None:
    hits = np.flatnonzero(regret <= tolerance)
    return int(best[hits[0]]) if hits.size else None
