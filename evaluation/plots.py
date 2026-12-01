"""Generate figures and paired summary tables from completed run logs."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from agents.selection import STRATEGIES
from evaluation.metrics import COVERAGE_LEVELS


STYLE = {
    "random": ("Random", "#6d7782", "--"),
    "greedy": ("Greedy", "#9a68ab", "-."),
    "standard_bo": ("Standard BO", "#245486", "-"),
    "fixed_prior_bo": ("Fixed-prior BO", "#c45c29", "--"),
    "adaptive_prior_bo": ("Adaptive-prior BO", "#057869", "-"),
}
TITLES = {
    "helpful": "Helpful prior",
    "imperfect": "Imperfect prior",
    "misleading": "Misleading prior",
    "buchwald": "Buchwald–Hartwig substrate transfer",
}


def _save(fig: plt.Figure, out: Path, filename: str) -> None:
    fig.savefig(out / f"{filename}.png", dpi=240)
    fig.savefig(out / f"{filename}.pdf")
    fig.savefig(out / f"{filename}.svg")
    plt.close(fig)


def _bootstrap_interval(values: np.ndarray, blocks: np.ndarray, rng: np.random.Generator):
    members = [values[blocks == block] for block in np.unique(blocks)]
    totals = np.stack([member.sum(axis=0) for member in members])
    counts = np.array([len(member) for member in members])
    weights = rng.multinomial(len(members), np.full(len(members), 1 / len(members)), size=2000)
    draws = (weights @ totals) / (weights @ counts)[:, None]
    return np.quantile(draws, [0.025, 0.975], axis=0)


def make_artifacts(traces: pd.DataFrame, predictive: pd.DataFrame, out: Path, dataset: str) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.2, "pdf.fonttype": 42,
    })
    scenarios = traces.scenario.unique()
    units = 100 if dataset == "buchwald" else 1
    rng = np.random.default_rng(1802)
    figure_legend = dict(loc="outside lower center", ncol=3, frameon=False, fontsize=9)

    fig, axes = plt.subplots(1, len(scenarios), sharey=True, squeeze=False,
                             figsize=(4.3 * len(scenarios), 3.8), layout="constrained")
    for ax, scenario in zip(axes[0], scenarios):
        subset = traces.loc[traces.scenario.eq(scenario)]
        for strategy in STRATEGIES:
            label, color, line = STYLE[strategy]
            frame = subset.loc[subset.strategy.eq(strategy)]
            runs = frame.pivot(index="seed", columns="experiments", values="best")
            x, y = runs.columns.to_numpy(), units * runs.to_numpy()
            tasks = frame.drop_duplicates("seed").set_index("seed")["task"]
            blocks = tasks.reindex(runs.index).to_numpy() if units == 100 else runs.index.to_numpy()
            lo, hi = _bootstrap_interval(y, blocks, rng)
            ax.plot(x, y.mean(axis=0), color=color, linestyle=line, label=label, linewidth=1.8)
            ax.fill_between(x, lo, hi, color=color, alpha=0.11, linewidth=0)
        ax.set(title=TITLES[scenario], xlabel="Total experiments")
    axes[0, 0].set_ylabel("Best observed yield (%)" if units == 100 else "Best observed objective")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), **figure_legend)
    _save(fig, out, "discovery")

    final = traces.loc[traces.experiments.eq(traces.experiments.max())].copy()
    final["hit"] = final.first_within_tolerance.notna()
    summary = final.groupby(["scenario", "strategy"], sort=False).agg(
        seeds=("seed", "size"), mean_best=("best", "mean"),
        mean_regret=("regret", "mean"), hit_rate=("hit", "mean"),
        median_budget_given_hit=("first_within_tolerance", "median"),
        median_runtime_seconds=("runtime_seconds", "median"),
    )
    summary.to_csv(out / "summary.csv", float_format="%.8g")

    fig, ax = plt.subplots(figsize=(max(6.5, 2.45 * len(scenarios)), 3.9), layout="constrained")
    comparisons = []
    for index, scenario in enumerate(scenarios):
        frame = final.loc[final.scenario.eq(scenario)]
        pane = frame.pivot(index="seed", columns="strategy", values="regret")
        tasks = frame.drop_duplicates("seed").set_index("seed")["task"]
        blocks = tasks.reindex(pane.index).to_numpy() if units == 100 else pane.index.to_numpy()
        for offset, strategy in [(-0.15, "fixed_prior_bo"), (0.15, "adaptive_prior_bo")]:
            label, color, _ = STYLE[strategy]
            delta = (pane[strategy] - pane.standard_bo).to_numpy()
            mean = float(delta.mean())
            lo, hi = _bootstrap_interval(delta[:, None], blocks, rng).ravel()
            ax.scatter(np.full(len(delta), index + offset), units * delta, color=color, s=12, alpha=0.18)
            ax.errorbar(index + offset, units * mean, yerr=units * np.array([[mean-lo], [hi-mean]]),
                        color=color, fmt="o", capsize=4, label=label if index == 0 else None)
            comparisons.append(dict(scenario=scenario, strategy=strategy, mean_delta=mean,
                                    ci_low=lo, ci_high=hi, negative_transfer_rate=np.mean(delta > 1e-10)))
    pd.DataFrame(comparisons).to_csv(out / "paired_transfer.csv", index=False, float_format="%.8g")
    ax.axhline(0, color="#3b444a", linewidth=0.9)
    ax.set_xticks(range(len(scenarios)), [TITLES[scenario] for scenario in scenarios])
    ax.set_ylabel("Final regret minus standard BO (pp)" if units == 100 else "Final regret minus standard BO")
    ax.set_title("Negative transfer under imperfect historical knowledge")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, **figure_legend)
    _save(fig, out, "transfer")

    final_predictive = predictive.loc[predictive.experiments.eq(predictive.experiments.max())]
    predictive.groupby(["scenario", "strategy", "experiments"], sort=False).mean(
        numeric_only=True
    ).drop(columns="seed").to_csv(out / "calibration_summary.csv", float_format="%.8g")
    fig, axes = plt.subplots(1, len(scenarios), sharey=True, squeeze=False,
                             figsize=(3.65 * len(scenarios) if len(scenarios) > 1 else 5.7, 3.7),
                             layout="constrained")
    for ax, scenario in zip(axes[0], scenarios):
        ax.plot([0.45, 1], [0.45, 1], color="#899097", linestyle=":", linewidth=1)
        for strategy in STRATEGIES[1:]:
            label, color, line = STYLE[strategy]
            frame = final_predictive.loc[
                final_predictive.scenario.eq(scenario) & final_predictive.strategy.eq(strategy)
            ]
            cover = [frame[f"coverage_{int(level * 100)}"].mean() for level in COVERAGE_LEVELS]
            ax.plot(COVERAGE_LEVELS, cover, color=color, linestyle=line, label=label, marker="o", ms=4)
        ax.set(title=TITLES[scenario], xlabel="Nominal interval coverage", xlim=(0.45, 1), ylim=(0, 1.02))
    axes[0, 0].set_ylabel("Observed holdout coverage")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), **figure_legend)
    _save(fig, out, "calibration")
