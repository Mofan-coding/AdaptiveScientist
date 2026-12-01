# AdaptiveScientist

**Learning what to experiment on next when historical scientific evidence is imperfect.**

AdaptiveScientist is a reproducible, finite-pool benchmark for Bayesian experiment selection. A virtual lab reveals one outcome per query. Five agents get the same initial measurements, candidate pool, and budget. The project asks whether an agent can learn when to use a historical predictor, down-weight it, or reverse its direction.

## Run the benchmark

Python 3.11 or 3.12 is recommended. Run from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[botorch,dev]'
python -m pytest -q

adaptive-scientist --dataset synthetic --out runs/synthetic
python -m environments.buchwald data/buchwald.csv
adaptive-scientist --dataset buchwald --seeds 30 --out runs/buchwald
```

For a quick smoke run, add `--seeds 1 --steps 3`. The default backend uses PyTorch, GPyTorch, and BoTorch. For the exact NumPy/SciPy reference, install with `pip install -e .` and pass `--backend numpy`. The [walkthrough notebook](notebooks/sequential_learning.ipynb) shows the fit, select, observe loop and plots the posterior for the historical coefficient across the budget.

## Experimental design

Each run holds out 20% of conditions for offline calibration, starts from five uniformly sampled eligible candidates, and queries 25 more without replacement. All feature encodings use conditions alone. Source-only statistics set the historical surface. The agent sees candidate features, a prior when applicable, and measured outcomes. Holdout labels and the eligible-pool optimum are used only by the offline evaluator.

| Strategy | Surrogate | Next experiment |
| --- | --- | --- |
| Random | None | Uniform over remaining candidates |
| Greedy | Standard GP | Largest posterior mean |
| Standard BO | Standard GP | Analytic Log Expected Improvement |
| Fixed-prior BO | GP with historical coefficient fixed at 1 | Analytic Log Expected Improvement |
| Adaptive-prior BO | GP with a Gaussian historical coefficient | Analytic Log Expected Improvement |

For a centered historical predictor $p(x)$, the adaptive GP is

$$
f(x)=0.5+b+\rho p(x)+g(x), \qquad b\sim\mathcal N(0,0.25^2),
\quad \rho\sim\mathcal N(1,1), \quad g\sim\mathrm{GP}(0,k_{\mathrm{Mat\acute ern}\,5/2}).
$$

The residual GP has a fixed length scale and marginal variance. We use the same kernel and likelihood across GP strategies, with a fixed observation-noise standard deviation of 0.04 in fraction units. A random intercept allows a task-wide level shift. Integrating out the independent Gaussian coefficient adds $p(x)p(x')$ to the covariance. Exact conditioning on observed outcomes updates both the coefficient and the predictive distribution used for acquisition. The standard GP sets the coefficient to zero. The fixed-prior GP sets it to one. In the synthetic generator the true coefficients are 1, 0.5, and −0.85, with distinct discrepancy amplitudes. The historical predictor is generated independently of target outcome access. Each of the three scenarios is run on 20 paired seeds.

### Buchwald–Hartwig replay

The public table accompanies Ahneman, Estrada, Lin, Dreher, and Doyle, [*Predicting reaction performance in C–N cross-coupling using machine learning*](https://doi.org/10.1126/science.aar5169), *Science* (2018). The pinned [Doyle Lab table](https://github.com/doylelab/rxnpredict/blob/master/data_table.csv) contains 4,599 rows. We use categorized aryl halide, ligand, base, and additive, with measured yield as the objective. The candidate representation uses one-hot ligand, base, and additive fields with equal categorical mismatch costs. There are no continuous controls or cost labels in this design.

Numeric-yield rows with an identified substrate are grouped by complete condition tuple. The mean of any replicate outcomes is the replay response. Each of 15 aryl halides serves as a target twice, with an independent split and initialization per seed. The historical predictor for a target averages yields for matching conditions across the other aryl halides, shrinks means toward the source grand mean by two pseudo-observations, and centers predictions on that grand mean. The remaining candidate pool is selected by the existence of usable logged measurements. This is a retrospective comparison within a finite published screen.

The upstream repository declares an [MIT license](https://github.com/doylelab/rxnpredict). This project ships its own MIT-licensed code and derived benchmark outputs. The upstream table is retrieved separately and verified against Git blob `b0228bbdd9819036cfbe5ca2643208b0bfad43c7`; refer to the upstream source for its terms and attribution.

## Results

Checked-in results use the exact NumPy/SciPy reference backend. The run metadata records package versions, seed counts, GP settings, and the fingerprint of the reaction table. The GitHub Actions workflow runs the BoTorch backend and checks numerical agreement with the reference.

### Discovery and negative transfer

![Best observed synthetic objective across the experiment budget](results/synthetic/discovery.svg)

| Final mean simple regret | Random | Greedy | Standard BO | Fixed prior | Adaptive prior |
| --- | ---: | ---: | ---: | ---: | ---: |
| Synthetic, helpful | 0.03362 | 0.00158 | 0.00000 | 0.00000 | 0.00000 |
| Synthetic, imperfect | 0.02738 | 0.01218 | 0.00089 | 0.00038 | 0.00175 |
| Synthetic, misleading | 0.02854 | 0.02368 | 0.00000 | 0.01149 | 0.00068 |
| Buchwald–Hartwig, yield percentage points | 4.88 | 1.90 | 1.41 | 1.03 | 0.62 |

- **Misleading prior.** The adaptive model finished with a mean relevance coefficient of −0.67 and reduced final regret relative to the fixed prior. It exceeded standard BO regret in 1 of 20 runs, compared with 4 of 20 for the fixed-prior model.
- **Imperfect prior.** The fixed prior had the lowest final mean regret. The adaptive model also had higher mean holdout RMSE than standard BO (0.084 vs. 0.075).
- **Buchwald–Hartwig.** Adaptive-prior BO finished within five yield percentage points of the eligible optimum in 29 of 30 runs, versus 27 for standard BO. The paired final mean regret difference was −0.79 percentage points, with a substrate-bootstrap 95% interval of −1.81 to +0.02. The interval includes zero. Holdout RMSE was 10.4 percentage points with the adaptive prior and 17.4 with standard BO. Nominal 90% intervals covered 94.6% and 73.0% of holdout outcomes, respectively.

| Benchmark | Discovery | Negative transfer | Calibration | Tables |
| --- | --- | --- | --- | --- |
| Synthetic | [Figure](results/synthetic/discovery.svg) | [Figure](results/synthetic/transfer.svg) | [Figure](results/synthetic/calibration.svg) | [Summary](results/synthetic/summary.csv) · [Paired effects](results/synthetic/paired_transfer.csv) · [Predictive metrics](results/synthetic/calibration_summary.csv) |
| Buchwald–Hartwig | [Figure](results/buchwald/discovery.svg) | [Figure](results/buchwald/transfer.svg) | [Figure](results/buchwald/calibration.svg) | [Summary](results/buchwald/summary.csv) · [Paired effects](results/buchwald/paired_transfer.csv) · [Predictive metrics](results/buchwald/calibration_summary.csv) |

The CLI also writes per-round traces, per-run predictive metrics, and PDF/PNG versions of each figure.

## Evaluation and limitations

- **Discovery efficiency.** Compare best observed yield by budget, simple regret to the best eligible condition, and the fraction of runs that reach within 0.05 of the best eligible objective. The median budget to reach the threshold is conditional on success. Both initial measurements and sequential experiments count toward the budget.
- **Negative transfer.** Compare final simple regret to standard BO within each seed. Positive deltas indicate harm. Figures show percentile bootstrap intervals for descriptive comparison, using seeds for synthetic and substrate-level blocks for chemistry.
- **Calibration.** Report holdout RMSE, mean predictive standard deviation, negative log predictive density, and 50%, 80%, 90%, and 95% predictive interval coverage at initialization and at the final budget. Random has no predictive intervals. Observed yield is replayed deterministically, while model intervals include a fixed noise term.
- **Runtime.** Wall time covers the sequential loop, including GP conditioning and acquisition, excluding offline metrics and plotting. Hardware, backend, and thread settings affect comparisons.
- **Scope.** One global coefficient cannot recognize locally reliable historical knowledge. A Gaussian model can assign probability outside the feasible yield range. Fixed GP hyperparameters isolate the role of the prior but may leave the baselines or transfer model misspecified. Real tasks reuse a single experimental campaign and related source tables. More independent reactions and prospective experiments are needed to assess transfer beyond this screen.

Future extensions include multi-task GP transfer, cost-aware multi-objective experiments, mixed-variable kernels, and externally generated priors with explicit provenance.

## Repository map

| Path | Contents |
| --- | --- |
| `environments/` | Finite lab, synthetic generator, pinned reaction-table adapter |
| `models/` | Exact GP and matched BoTorch implementation |
| `agents/` | Five selection strategies |
| `experiments/` | Paired benchmark CLI and metadata |
| `evaluation/` | Metrics, summaries, figures |
| `notebooks/` | Sequential decision walkthrough |
| `results/` | Published summaries, figures and run metadata |
| `tests/` | Replay, leakage, relevance and backend agreement tests |
