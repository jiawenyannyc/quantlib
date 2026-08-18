"""Anti-overfit harness: PBO ~ 0.5 on noise, deflation, PSR, freeze split."""
import unittest

import numpy as np
import pandas as pd

from quantlib.validation import (freeze_split, WalkForward, pbo_cscv,
                                 deflated_sharpe, probabilistic_sharpe_ratio,
                                 expected_max_sharpe)


class FreezeSplitTests(unittest.TestCase):
    def test_split_is_clean_and_ordered(self):
        idx = pd.bdate_range("2015-01-01", periods=900)   # spans past the freeze
        fz = pd.Timestamp("2017-01-01")
        train, test = freeze_split(idx, fz)
        self.assertTrue(train.max() <= fz)
        self.assertTrue(test.min() > fz)
        self.assertEqual(len(train) + len(test), len(idx))


class WalkForwardTests(unittest.TestCase):
    def test_folds_are_disjoint_and_causal(self):
        idx = pd.bdate_range("2015-01-01", periods=600)
        wf = WalkForward(train=200, step=100)
        folds = list(wf.split(idx))
        self.assertGreater(len(folds), 0)
        for tr, te in folds:
            self.assertTrue(tr.max() < te.min())          # test strictly after train
            self.assertEqual(len(tr.intersection(te)), 0)  # disjoint


class PBOTests(unittest.TestCase):
    def test_pbo_near_half_on_pure_noise(self):
        rng = np.random.default_rng(0)
        # many configurations, all pure noise: the IS-best should be ~random OOS
        perf = pd.DataFrame(rng.standard_normal((1000, 25)) * 0.01)
        out = pbo_cscv(perf, n_splits=14)
        self.assertGreater(out["pbo"], 0.3)
        self.assertLess(out["pbo"], 0.7)

    def test_pbo_low_when_one_config_has_real_edge(self):
        rng = np.random.default_rng(1)
        perf = pd.DataFrame(rng.standard_normal((1000, 25)) * 0.01)
        perf[0] = perf[0] + 0.004        # a genuinely superior configuration
        out = pbo_cscv(perf, n_splits=14)
        self.assertLess(out["pbo"], 0.2)


class DeflatedSharpeTests(unittest.TestCase):
    def test_selection_benchmark_grows_with_trials(self):
        b10 = expected_max_sharpe(0.1, 10)
        b100 = expected_max_sharpe(0.1, 100)
        self.assertGreater(b100, b10)
        self.assertEqual(expected_max_sharpe(0.1, 1), 0.0)

    def test_more_trials_deflate_the_sharpe(self):
        common = dict(sr=0.06, n_obs=1000, sr_std=0.03)
        few = deflated_sharpe(n_trials=2, **common)["dsr"]
        many = deflated_sharpe(n_trials=200, **common)["dsr"]
        self.assertGreater(few, many)             # more trials -> lower deflated prob
        self.assertTrue(0.0 <= many <= 1.0)

    def test_psr_increases_with_track_length(self):
        short = probabilistic_sharpe_ratio(0.05, 100)
        long = probabilistic_sharpe_ratio(0.05, 2000)
        self.assertGreater(long, short)
        self.assertTrue(0.0 <= short <= 1.0 and 0.0 <= long <= 1.0)


if __name__ == "__main__":
    unittest.main()
