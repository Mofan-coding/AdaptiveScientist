"""Exact GP inference with a Gaussian prior on the historical coefficient."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from scipy.special import erfcx, ndtr

from environments.lab import CandidatePool, FloatArray, IndexArray


@dataclass(frozen=True)
class GPSettings:
    lengthscale: float
    residual_sd: float = 0.16
    intercept_sd: float = 0.25
    noise_sd: float = 0.04
    rho_sd: float = 1.0


@dataclass(frozen=True)
class Prediction:
    mean: FloatArray
    variance: FloatArray


class ExactSurrogate:
    """Fixed-hyperparameter GP. The posterior integrates over rho exactly."""

    def __init__(
        self, pool: CandidatePool, ids: IndexArray, y: FloatArray, mode: str, settings: GPSettings
    ):
        self.pool = pool
        self.settings = settings
        self.ids = ids
        self.rho_mean = float(mode != "standard")
        self.rho_variance = settings.rho_sd**2 if mode == "adaptive" else 0.0
        covariance = self._kernel(ids, ids) + np.eye(len(ids)) * settings.noise_sd**2
        self._cholesky = cho_factor(covariance, lower=True)
        self._alpha = cho_solve(self._cholesky, y - self._mean(ids))

    def _mean(self, ids: IndexArray) -> FloatArray:
        return 0.5 + self.rho_mean * self.pool.prior[ids]

    def _kernel(self, left: IndexArray, right: IndexArray) -> FloatArray:
        s = self.settings
        r = np.sqrt(5) * cdist(self.pool.features[left], self.pool.features[right]) / s.lengthscale
        stationary = s.residual_sd**2 * (1 + r + r**2 / 3) * np.exp(-r)
        transfer = self.rho_variance * np.outer(self.pool.prior[left], self.pool.prior[right])
        return stationary + s.intercept_sd**2 + transfer

    def predict(self, ids: IndexArray) -> Prediction:
        k = self._kernel(self.ids, ids)
        diagonal = (
            self.settings.residual_sd**2
            + self.settings.intercept_sd**2
            + self.rho_variance * self.pool.prior[ids] ** 2
        )
        variance = diagonal - np.sum(k * cho_solve(self._cholesky, k), axis=0)
        return Prediction(self._mean(ids) + k.T @ self._alpha, np.maximum(variance, 1e-12))

    def log_ei(self, ids: IndexArray, best: float, prediction: Prediction) -> FloatArray:
        sd = np.sqrt(prediction.variance)
        z = (prediction.mean - best) / sd
        log_phi = -0.5 * (z**2 + np.log(2 * np.pi))
        tail = z < -1.0
        log_h = np.empty_like(z)
        log_h[tail] = log_phi[tail] + np.log1p(
            z[tail] * np.sqrt(np.pi / 2) * erfcx(-z[tail] / np.sqrt(2))
        )
        log_h[~tail] = np.log(np.exp(log_phi[~tail]) + z[~tail] * ndtr(z[~tail]))
        return np.log(sd) + log_h

    def relevance(self) -> tuple[float, float]:
        covariance = self.rho_variance * self.pool.prior[self.ids]
        variance = self.rho_variance - covariance @ cho_solve(self._cholesky, covariance)
        return float(self.rho_mean + covariance @ self._alpha), float(np.sqrt(max(0.0, variance)))
