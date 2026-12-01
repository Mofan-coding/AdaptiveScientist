"""Controlled prior shift on a shared finite, two-dimensional design."""

import numpy as np

from environments.lab import CandidatePool, ReplayTask


SCENARIOS = ("helpful", "imperfect", "misleading")


def synthetic_task(scenario: str, seed: int, grid_size: int = 21) -> ReplayTask:
    rng = np.random.default_rng(np.random.SeedSequence([seed, 2]))
    if grid_size < 2:
        raise ValueError("grid_size must be at least 2.")
    axis = np.linspace(0, 1, grid_size)
    x, y = np.meshgrid(axis, axis)
    features = np.column_stack((x.ravel(), y.ravel()))
    phases = rng.uniform(0, 2 * np.pi, size=4)
    historical = (
        0.12 * np.sin(2 * np.pi * features[:, 0] + phases[0])
        + 0.12 * np.cos(2 * np.pi * features[:, 1] + phases[1])
    )
    discrepancy = (
        0.13 * np.sin(2 * np.pi * features.sum(axis=1) + phases[2])
        + 0.08 * np.cos(4 * np.pi * features[:, 0] + phases[3])
    )
    # The target and the historical surface share a generator. The historical
    # surface is defined without reading any target outcome.
    rho, residual_scale = {
        "helpful": (1.0, 0.35),
        "imperfect": (0.50, 0.95),
        "misleading": (-0.85, 0.65),
    }[scenario]
    benchmark = 0.50 + rho * historical + residual_scale * discrepancy
    return ReplayTask(scenario, CandidatePool(features, historical), benchmark)
