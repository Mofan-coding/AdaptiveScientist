"""Tests runnable with pytest or Python's standard unittest runner."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from environments.buchwald import load_tasks
from environments.lab import ReplayTask, VirtualLab
from environments.synthetic import synthetic_task
from experiments.benchmark import RunSettings, run_seed
from models.surrogate import ExactSurrogate, GPSettings


class ReplayTests(unittest.TestCase):
    def test_virtual_lab_only_reveals_a_query_once(self):
        lab = VirtualLab(np.array([0.2, 0.8]), np.array([0]))
        self.assertEqual(len(lab.history()[1]), 0)
        with self.assertRaises(ValueError):
            lab.observe(1)
        self.assertEqual(lab.observe(0), 0.2)
        with self.assertRaises(ValueError):
            lab.observe(0)

    def test_hidden_holdout_values_cannot_change_selections(self):
        task = synthetic_task("misleading", 7, grid_size=7)
        change = task.outcomes.copy()
        rng = np.random.default_rng(7)
        holdout = rng.permutation(len(change))[:round(0.2 * len(change))]
        change[holdout] += 5
        run = RunSettings(initial=5, steps=5, backend="numpy")
        settings = GPSettings(lengthscale=0.32)
        trace, diagnostics = run_seed(task, "misleading", 7, run, settings)
        modified = ReplayTask(task.name, task.pool, change)
        other, other_diagnostics = run_seed(modified, "misleading", 7, run, settings)
        pd.testing.assert_frame_equal(trace.drop(columns="runtime_seconds"),
                                      other.drop(columns="runtime_seconds"))
        self.assertTrue((other_diagnostics.rmse > diagnostics.rmse).all())
        paired = trace.pivot(index="experiments", columns="strategy", values="best")
        self.assertEqual(paired.iloc[0].nunique(), 1)
        self.assertTrue((paired.diff().iloc[1:] >= 0).all().all())
        self.assertTrue((trace.groupby("strategy").candidate.nunique() == 6).all())

    def test_unseen_selectable_outcomes_cannot_change_the_next_query(self):
        task = synthetic_task("misleading", 7, grid_size=7)
        run = RunSettings(initial=5, steps=1, backend="numpy")
        settings = GPSettings(lengthscale=0.32)
        trace, _ = run_seed(task, task.name, 7, run, settings)
        ordering = np.random.default_rng(7).permutation(len(task.outcomes))
        hidden = ordering[round(0.2 * len(ordering)) + run.initial:]
        modified = task.outcomes.copy()
        modified[hidden] = modified[hidden][::-1]
        other, _ = run_seed(ReplayTask(task.name, task.pool, modified), task.name, 7, run, settings)
        np.testing.assert_array_equal(trace.candidate, other.candidate)

    def test_real_data_prior_excludes_target_yields(self):
        table = pd.DataFrame([
            (substrate, "ligand", "base", additive, yield_pct)
            for substrate, values in [("A", [10, 20]), ("B", [90, 30])]
            for additive, yield_pct in zip(["none", "other"], values)
        ], columns=["aryl_halide", "ligand", "base", "additive", "yield"])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "table.csv"
            table.to_csv(path, index=False)
            original = load_tasks(path, minimum_candidates=2)[0]
            table.loc[table.aryl_halide.eq("A"), "yield"] = [55, 78]
            table.to_csv(path, index=False)
            changed = load_tasks(path, minimum_candidates=2)[0]
        np.testing.assert_array_equal(original.pool.prior, changed.pool.prior)
        np.testing.assert_array_equal(original.pool.features, changed.pool.features)
        self.assertFalse(np.array_equal(original.outcomes, changed.outcomes))

    def test_relevance_can_turn_negative(self):
        task = synthetic_task("misleading", 7, grid_size=7)
        settings = GPSettings(lengthscale=0.32)
        ids = np.arange(len(task.outcomes))
        model = ExactSurrogate(task.pool, ids, 0.5 - task.pool.prior, "adaptive", settings)
        rho, rho_sd = model.relevance()
        self.assertLess(rho, 0)
        self.assertLess(rho_sd, settings.rho_sd)

    @unittest.skipUnless(find_spec("botorch") is not None, "BoTorch optional extra unavailable")
    def test_botorch_matches_reference_backend(self):
        import torch

        from models.botorch_gp import BoTorchSurrogate

        torch.set_num_threads(1)
        task = synthetic_task("helpful", 0, grid_size=7)
        train, query = np.arange(14), np.arange(14, 49)
        settings = GPSettings(lengthscale=0.32)
        y = task.outcomes[train]
        for mode in ("standard", "fixed", "adaptive"):
            with self.subTest(mode=mode):
                ref = ExactSurrogate(task.pool, train, y, mode, settings)
                gp = BoTorchSurrogate(task.pool, train, y, mode, settings)
                pred, expected = gp.predict(query), ref.predict(query)
                np.testing.assert_allclose(pred.mean, expected.mean, atol=5e-7, rtol=0)
                np.testing.assert_allclose(pred.variance, expected.variance, atol=5e-7, rtol=0)
                np.testing.assert_allclose(gp.log_ei(query, y.max(), pred),
                                           ref.log_ei(query, y.max(), expected), atol=1e-4, rtol=0)
