"""Capacity curves: costs grow with GMV, spread is flat, break-even is finite."""
import unittest

import numpy as np
import pandas as pd

from quantlib.capacity import capacity_curve, break_even_gmv, capacity_summary


def _book(T=250, N=10, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2018-01-01", periods=T)
    names = [f"A{i}" for i in range(N)]
    # a dollar-neutral book that turns over every day (so trades are non-trivial)
    raw = rng.standard_normal((T, N))
    w = pd.DataFrame(raw, index=idx, columns=names)
    w = w.sub(w.mean(axis=1), axis=0)
    w = w.div(w.abs().sum(axis=1), axis=0)          # unit gross, dollar-neutral
    # a positive gross alpha so the frictionless book makes money
    fwd = 0.02 * w.shift(1).fillna(0.0) + rng.standard_normal((T, N)) * 0.001
    log_ret = np.log1p(fwd)
    adv = pd.DataFrame(1e7, index=idx, columns=names)
    return w, log_ret, adv


class CapacityCurveTests(unittest.TestCase):
    def setUp(self):
        self.w, self.log_ret, self.adv = _book()
        self.grid = np.geomspace(1e6, 1e9, 12)
        self.curve = capacity_curve(self.w, self.log_ret, self.adv, self.grid)

    def test_net_alpha_is_monotone_decreasing_in_gmv(self):
        na = self.curve["net_alpha"].to_numpy()
        self.assertTrue(np.all(np.diff(na) <= 1e-12))

    def test_impact_grows_and_spread_is_flat(self):
        spread = self.curve["spread_drag"].to_numpy()
        impact = self.curve["impact_drag"].to_numpy()
        # spread drag is GMV-independent (flat); impact strictly increases
        np.testing.assert_allclose(spread, spread[0], rtol=1e-9)
        self.assertTrue(np.all(np.diff(impact) > 0))
        self.assertGreater(impact[-1], impact[0])

    def test_gross_alpha_is_constant_across_gmv(self):
        ga = self.curve["gross_alpha"].to_numpy()
        np.testing.assert_allclose(ga, ga[0], rtol=1e-12)

    def test_break_even_within_grid_and_net_below_gross(self):
        be = break_even_gmv(self.curve)
        self.assertTrue(np.isnan(be) or (self.grid[0] <= be <= self.grid[-1]))
        # net alpha never exceeds gross alpha
        self.assertTrue((self.curve["net_alpha"] <= self.curve["gross_alpha"] + 1e-12).all())

    def test_sqrt_impact_law_softens_the_drag(self):
        """Square-root impact (beta=0.5) is cheaper at large size than quadratic."""
        quad = capacity_curve(self.w, self.log_ret, self.adv, self.grid, beta=1.0)
        sqrt = capacity_curve(self.w, self.log_ret, self.adv, self.grid, beta=0.5)
        self.assertLess(sqrt["impact_drag"].iloc[-1], quad["impact_drag"].iloc[-1])


class CapacitySummaryTests(unittest.TestCase):
    def test_spread_dominated_flag_on_a_tiny_edge(self):
        w, log_ret, adv = _book(seed=3)
        # kill the alpha so spread dominates at every GMV
        flat = np.log1p(pd.DataFrame(0.0, index=log_ret.index, columns=log_ret.columns))
        curve = capacity_curve(w, flat, adv, np.geomspace(1e6, 1e9, 8), spread=0.001)
        summ = capacity_summary(curve)
        self.assertTrue(summ["spread_dominated"])
        self.assertTrue(np.isnan(summ["break_even_gmv"]))


if __name__ == "__main__":
    unittest.main()
