"""BoTorch implementation of the same GP and analytic LogEI."""

import numpy as np
import torch
from botorch.acquisition import LogExpectedImprovement
from botorch.models import SingleTaskGP
from gpytorch.kernels import LinearKernel, MaternKernel, ScaleKernel
from gpytorch.means import Mean

from environments.lab import CandidatePool, FloatArray, IndexArray
from models.surrogate import ExactSurrogate, GPSettings, Prediction


class HistoricalMean(Mean):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 0.5 + x[..., -2]


class BoTorchSurrogate(ExactSurrogate):
    def __init__(
        self, pool: CandidatePool, ids: IndexArray, y: FloatArray, mode: str, settings: GPSettings
    ):
        # The scalar relevance diagnostic uses the identical conjugate update.
        super().__init__(pool, ids, y, mode, settings)
        dimensions = pool.features.shape[1]
        self.design = torch.from_numpy(
            np.column_stack(
                (
                    pool.features,
                    np.full(len(pool.prior), settings.intercept_sd),
                    self.rho_mean * pool.prior,
                    np.sqrt(self.rho_variance) * pool.prior,
                )
            )
        )
        residual = ScaleKernel(
            MaternKernel(nu=2.5, active_dims=tuple(range(dimensions)))
        ).double()
        residual.base_kernel.lengthscale = settings.lengthscale
        residual.outputscale = settings.residual_sd**2
        linear = LinearKernel(active_dims=(dimensions, dimensions + 2)).double()
        linear.variance = 1.0
        target = torch.from_numpy(y)[:, None]
        self.model = SingleTaskGP(
            self.design[ids],
            target,
            train_Yvar=torch.full_like(target, settings.noise_sd**2),
            mean_module=HistoricalMean(),
            covar_module=residual + linear,
            outcome_transform=None,
        )
        self.model.eval()

    def predict(self, ids: IndexArray) -> Prediction:
        with torch.no_grad():
            posterior = self.model.posterior(self.design[ids, None, :])
            mean = posterior.mean.reshape(-1).numpy()
            variance = posterior.variance.reshape(-1).numpy()
        return Prediction(mean, variance)

    def log_ei(self, ids: IndexArray, best: float, prediction: Prediction) -> FloatArray:
        acquisition = LogExpectedImprovement(self.model, best_f=best)
        with torch.no_grad():
            return acquisition(self.design[ids, None, :]).numpy()
