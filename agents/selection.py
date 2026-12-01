"""Experiment-selection rules. Agents receive public candidates and observed history."""

from typing import Literal

import numpy as np

from environments.lab import CandidatePool, FloatArray, IndexArray
from models.surrogate import ExactSurrogate, GPSettings


STRATEGIES = ("random", "greedy", "standard_bo", "fixed_prior_bo", "adaptive_prior_bo")
PriorMode = Literal["standard", "fixed", "adaptive"]


def fit_surrogate(
    strategy: str,
    pool: CandidatePool,
    ids: IndexArray,
    outcomes: FloatArray,
    settings: GPSettings,
    backend: str,
) -> ExactSurrogate | None:
    if strategy == "random":
        return None
    mode: PriorMode = {
        "greedy": "standard",
        "standard_bo": "standard",
        "fixed_prior_bo": "fixed",
        "adaptive_prior_bo": "adaptive",
    }[strategy]
    if backend == "botorch":
        from models.botorch_gp import BoTorchSurrogate

        return BoTorchSurrogate(pool, ids, outcomes, mode, settings)
    if backend != "numpy":
        raise ValueError(f"Unknown backend: {backend}")
    return ExactSurrogate(pool, ids, outcomes, mode, settings)


def select(
    strategy: str,
    model: ExactSurrogate | None,
    available: IndexArray,
    best: float,
    rng: np.random.Generator,
) -> int:
    if model is None:
        return int(rng.choice(available))
    prediction = model.predict(available)
    scores = prediction.mean if strategy == "greedy" else model.log_ei(available, best, prediction)
    return int(available[np.argmax(scores)])
