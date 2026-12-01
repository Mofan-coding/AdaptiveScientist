"""A finite experiment pool with an observation-only agent interface."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]
IndexArray = NDArray[np.int64]


@dataclass(frozen=True)
class CandidatePool:
    features: FloatArray
    prior: FloatArray  # centered historical prediction, in objective units

    def __post_init__(self) -> None:
        features = np.array(self.features, dtype=float, copy=True)
        prior = np.array(self.prior, dtype=float, copy=True)
        if features.ndim != 2 or not len(features) or prior.shape != (len(features),):
            raise ValueError("Expected a nonempty feature matrix and one prior value per row.")
        if not np.isfinite(features).all() or not np.isfinite(prior).all():
            raise ValueError("Features and prior must be finite.")
        features.flags.writeable = False
        prior.flags.writeable = False
        object.__setattr__(self, "features", features)
        object.__setattr__(self, "prior", prior)


class VirtualLab:
    def __init__(self, outcomes: FloatArray, selectable: IndexArray):
        self._outcomes = np.array(outcomes, dtype=float, copy=True)
        self._available = set(map(int, selectable))
        if self._outcomes.ndim != 1 or not np.isfinite(self._outcomes).all():
            raise ValueError("A replay table must contain finite scalar outcomes.")
        if not self._available or min(self._available) < 0 or max(self._available) >= len(outcomes):
            raise ValueError("Selectable IDs must index the replay table.")
        self._observed: dict[int, float] = {}

    @property
    def available(self) -> IndexArray:
        return np.array(sorted(self._available), dtype=np.int64)

    def observe(self, candidate: int) -> float:
        if candidate not in self._available:
            raise ValueError(f"Candidate {candidate} is unavailable or already observed.")
        self._available.remove(candidate)
        value = float(self._outcomes[candidate])
        self._observed[candidate] = value
        return value

    def history(self) -> tuple[IndexArray, FloatArray]:
        return (
            np.fromiter(self._observed, dtype=np.int64),
            np.fromiter(self._observed.values(), dtype=float),
        )


@dataclass(frozen=True)
class ReplayTask:
    name: str
    pool: CandidatePool
    outcomes: FloatArray  # private to the replay driver and offline evaluator
