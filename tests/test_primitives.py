"""Backfill coverage for the oldest, most-used primitives: metrics, weights,
decay, engines, project. Synthetic data with known truth where possible."""
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from quantlib import metrics, weights, decay, engines, project


class MetricsTests(unittest.TestCase):
    def test_annualize_known_values(self):
        r = pd.Series(np.full(252, 0.001))            # constant daily return
        a = metrics.annualize(r)
        self.assertAlmostEqual(a["ann_return"], 0.252, places=6)
        self.assertAlmostEqual(a["ann_vol"], 0.0, places=9)   # ~zero variance
        # true zero-variance path returns a nan Sharpe (0/0)
        self.assertTrue(np.isnan(metrics.annualize(pd.Series(np.zeros(50)))["sharpe"]))

    def test_max_drawdown(self):
        eq = pd.Series([1.0, 1.2, 0.9, 1.1])          # peak 1.2 → trough 0.9
        self.assertAlmostEqual(metrics.max_drawdown(eq), 0.9 / 1.2 - 1.0, places=6)


class WeightsTests(unittest.TestCase):
    def test_cross_sectional_z_and_winsor(self):
        df = pd.DataFrame({"a": [1.0, 2], "b": [2.0, 4], "c": [3.0, 6]})
        z = weights.cross_sectional_z(df, winsor=3.0)
        self.assertAlmostEqual(float(z.iloc[0].mean()), 0.0, places=9)
        self.assertLessEqual(z.abs().max().max(), 3.0)

    def test_composite_reweights(self):
        idx = pd.bdate_range("2020-01-01", periods=5)
        s1 = pd.DataFrame(np.random.default_rng(0).normal(0, 1, (5, 4)), index=idx)
        s2 = pd.DataFrame(np.random.default_rng(1).normal(0, 1, (5, 4)), index=idx)
        comp = weights.composite_score({"s1": s1, "s2": s2},
                                       pd.Series({"s1": 0.5, "s2": 0.5}))
        self.assertAlmostEqual(float(comp.iloc[0].mean()), 0.0, places=6)


class DecayTests(unittest.TestCase):
    def test_ic_curve_recovers_planted_signal(self):
        rng = np.random.default_rng(3)
        idx = pd.bdate_range("2015-01-01", periods=400)
        cols = [f"n{i}" for i in range(30)]
        log_ret = pd.DataFrame(rng.normal(0, 0.01, (400, 30)), index=idx, columns=cols)
        signal = log_ret.shift(-1) + rng.normal(0, 0.005, (400, 30))  # predicts t+1
        curve = decay.forward_ic_curve(signal, log_ret, horizons_days=[1, 5])
        ic1 = curve.set_index("horizon_d").loc[1, "ic_mean"]
        self.assertGreater(ic1, 0.1)                  # planted signal shows up

    def test_floor_exp_fit_keys(self):
        curve = pd.DataFrame({"horizon_w": [0.2, 1, 2, 3, 4],
                              "ic_mean": [0.06, 0.04, 0.03, 0.025, 0.02]})
        fit = decay.fit_floor_exp(curve)
        self.assertIn("floor", fit)
        self.assertGreaterEqual(fit["floor"], 0.0)


class EnginesTests(unittest.TestCase):
    def test_daily_target_weights_dollar_neutral(self):
        idx = pd.bdate_range("2020-01-01", periods=3)
        score = pd.DataFrame(np.array([[1., 2, 3, 4, 5]] * 3), index=idx)
        w = engines.daily_target_weights(score, quantile=0.4)
        self.assertTrue(np.allclose(w.sum(axis=1), 0.0))       # long = short
        self.assertTrue(np.allclose(w.abs().sum(axis=1), 1.0)) # gross = 1

    def test_run_fixed_returns_series(self):
        rng = np.random.default_rng(5)
        idx = pd.bdate_range("2019-01-01", periods=120)
        cols = [f"n{i}" for i in range(20)]
        log_ret = pd.DataFrame(rng.normal(0, 0.01, (120, 20)), index=idx, columns=cols)
        score = log_ret.rolling(5).mean().shift(1)
        adv = pd.DataFrame(1e9, index=idx, columns=cols)
        out = engines.run_fixed(score, log_ret, adv, step=5, gmv=1e7)
        self.assertIn("net_daily", out)
        self.assertTrue((out["net_daily"] <= out["gross_daily"] + 1e-12).all())


class ProjectHelperTests(unittest.TestCase):
    def test_write_summary_stamps_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            out = project.write_summary(d, {"x": 1})
            self.assertIn("_manifest", out)
            self.assertIn("git_sha", out["_manifest"])
            self.assertTrue(os.path.exists(os.path.join(d, "summary.json")))


if __name__ == "__main__":
    unittest.main()
