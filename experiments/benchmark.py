"""Paired, finite-pool benchmark and artifact generation."""

import argparse
import hashlib
import json
import platform
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from agents.selection import STRATEGIES, fit_surrogate, select
from environments.buchwald import load_tasks
from environments.lab import ReplayTask, VirtualLab
from environments.synthetic import SCENARIOS, synthetic_task
from evaluation.metrics import calibration, first_hit
from models.surrogate import ExactSurrogate, GPSettings


@dataclass(frozen=True)
class RunSettings:
    initial: int = 5
    steps: int = 25
    seeds: int = 20
    holdout_fraction: float = 0.2
    regret_tolerance: float = 0.05
    backend: str = "botorch"


def run_seed(
    task: ReplayTask, scenario: str, seed: int, run: RunSettings, gp: GPSettings
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return query-level and final predictive metrics for each paired strategy."""
    if run.initial < 1 or run.steps < 1 or not 0 < run.holdout_fraction < 1:
        raise ValueError("Use positive initial and sequential budgets and a holdout in (0, 1).")
    rng = np.random.default_rng(seed)
    ordering = rng.permutation(len(task.pool.features))
    holdout_size = max(1, round(len(ordering) * run.holdout_fraction))
    holdout, selectable = np.split(ordering, [holdout_size])
    if len(selectable) < run.initial + run.steps:
        raise ValueError(f"Experiment budget exceeds eligible candidates for {task.name}.")
    initial = selectable[: run.initial]
    frames, diagnostics = [], []

    for strategy in STRATEGIES:
        lab = VirtualLab(task.outcomes, selectable)
        for candidate in initial:
            lab.observe(int(candidate))
        start = perf_counter()
        step_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
        rows = []
        snapshots: list[tuple[int, ExactSurrogate]] = []
        for query in range(run.steps + 1):
            ids, y = lab.history()
            model = fit_surrogate(strategy, task.pool, ids, y, gp, run.backend)
            rho, rho_sd = model.relevance() if model is not None else (np.nan, np.nan)
            rows.append((len(y), ids[-1], y[-1], y.max(), rho, rho_sd))
            if query in {0, run.steps} and model is not None:
                snapshots.append((len(y), model))
            if query < run.steps:
                candidate = select(strategy, model, lab.available, float(y.max()), step_rng)
                lab.observe(candidate)

        runtime = perf_counter() - start
        # Offline oracle evaluations occur only after each trajectory has stopped.
        trace = pd.DataFrame(
            rows, columns=["experiments", "candidate", "yield", "best", "rho", "rho_sd"]
        )
        trace["regret"] = task.outcomes[selectable].max() - trace["best"]
        trace["initial_candidates"] = ""
        trace.loc[0, "initial_candidates"] = json.dumps(initial.tolist())
        trace["scenario"], trace["task"], trace["seed"], trace["strategy"] = (
            scenario, task.name, seed, strategy
        )
        hit = first_hit(trace["experiments"].to_numpy(), trace["regret"].to_numpy(), run.regret_tolerance)
        trace["first_within_tolerance"] = hit if hit is not None else np.nan
        trace["runtime_seconds"] = runtime
        frames.append(trace)
        for budget, model in snapshots:
            scores = calibration(model.predict(holdout), task.outcomes[holdout], gp.noise_sd)
            diagnostics.append(
                dict(scenario=scenario, task=task.name, seed=seed, strategy=strategy,
                     experiments=budget, **scores)
            )

    return pd.concat(frames, ignore_index=True), pd.DataFrame(diagnostics)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("synthetic", "buchwald"), default="synthetic")
    parser.add_argument("--data", type=Path, default=Path("data/buchwald.csv"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backend", choices=("botorch", "numpy"), default="botorch")
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--initial", type=int, default=5)
    parser.add_argument("--holdout-fraction", type=float, default=0.20)
    parser.add_argument("--regret-tolerance", type=float, default=0.05)
    args = parser.parse_args()
    if args.seeds < 1 or args.regret_tolerance < 0:
        parser.error("Use a positive seed count and a nonnegative regret tolerance.")
    run = RunSettings(args.initial, args.steps, args.seeds, args.holdout_fraction,
                      args.regret_tolerance, args.backend)
    if run.backend == "botorch":
        import torch

        torch.set_num_threads(1)
    gp = GPSettings(lengthscale=0.32 if args.dataset == "synthetic" else 1.2)
    if args.dataset == "synthetic":
        schedule = [
            (synthetic_task(scenario, seed), scenario, seed)
            for scenario in SCENARIOS
            for seed in range(run.seeds)
        ]
    else:
        tasks = load_tasks(args.data)
        schedule = [(tasks[seed % len(tasks)], "buchwald", seed) for seed in range(run.seeds)]

    runs = [run_seed(task, scenario, seed, run, gp) for task, scenario, seed in schedule]
    traces, predictive = map(lambda frames: pd.concat(frames, ignore_index=True), zip(*runs))
    args.out.mkdir(parents=True, exist_ok=True)
    traces.to_csv(args.out / "traces.csv", index=False, float_format="%.10g")
    predictive.to_csv(args.out / "calibration.csv", index=False, float_format="%.10g")
    packages = ["numpy", "scipy", "pandas", "matplotlib"]
    if run.backend == "botorch":
        packages.extend(["torch", "gpytorch", "botorch"])
    metadata = dict(
        dataset=args.dataset,
        run=asdict(run),
        gp=asdict(gp),
        platform=platform.platform(),
        python=platform.python_version(),
        packages={name: version(name) for name in packages},
        data_sha256=(hashlib.sha256(args.data.read_bytes()).hexdigest()
                     if args.dataset == "buchwald" else None),
    )
    (args.out / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    from evaluation.plots import make_artifacts

    make_artifacts(traces, predictive, args.out, args.dataset)


if __name__ == "__main__":
    main()
