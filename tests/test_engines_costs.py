"""Liquidity-dependent spread: calibration, backward compatibility, and that it
actually bites on the illiquid names it is meant to price."""
import unittest

import numpy as np
import pandas as pd

from quantlib.engines import (SPREAD_A, SPREAD_B, _resolve_spread, run_fixed,
                              spread_from_adv, trade_cost)


def _fixture(T=300, N=20, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=T)
    cols = [f"N{i}" for i in range(N)]
    score = pd.DataFrame(rng.normal(size=(T, N)), index=idx, columns=cols)
    log_ret = pd.DataFrame(rng.normal(0, 0.01, size=(T, N)), index=idx, columns=cols)
    adv = pd.DataFrame(rng.uniform(1e6, 5e8, size=(T, N)), index=idx, columns=cols)
    return score, log_ret, adv


class SpreadModelTests(unittest.TestCase):
    def test_calibration_anchors(self):
        """The power law must hit its stated mega-cap → micro-cap anchors."""
        for adv_m, want in ((200, 3.0), (50, 7.0), (10, 18.7), (1, 76.4)):
            got = float(spread_from_adv(pd.DataFrame([[adv_m * 1e6]])).iloc[0, 0]) * 1e4
            self.assertAlmostEqual(got, want, delta=0.5,
                                   msg=f"ADV ${adv_m}M → {got:.1f} bps, want ~{want}")

    def test_monotone_decreasing_in_liquidity(self):
        adv = pd.DataFrame([[1e6, 1e7, 1e8, 1e9]])
        bps = spread_from_adv(adv).iloc[0].to_numpy()
        self.assertTrue(np.all(np.diff(bps) < 0), "spread must fall as ADV rises")

    def test_floor_and_cap_bind(self):
        adv = pd.DataFrame([[1e2, 1e15]])          # absurdly illiquid / liquid
        bps = spread_from_adv(adv, floor_bps=2.0, cap_bps=150.0).iloc[0] * 1e4
        self.assertAlmostEqual(float(bps.iloc[0]), 150.0, places=6)
        self.assertAlmostEqual(float(bps.iloc[1]), 2.0, places=6)

    def test_missing_adv_is_expensive_not_free(self):
        """A name with no ADV history must not be treated as costless to trade."""
        got = spread_from_adv(pd.DataFrame([[np.nan]]), cap_bps=150.0)
        self.assertAlmostEqual(float(got.iloc[0, 0]) * 1e4, 150.0, places=6)


class BackwardCompatibilityTests(unittest.TestCase):
    def test_scalar_matches_constant_panel_exactly(self):
        score, log_ret, adv = _fixture()
        a = run_fixed(score, log_ret, adv, step=5, gmv=1e7, spread=5e-4)
        flat = pd.DataFrame(5e-4, index=score.index, columns=score.columns)
        b = run_fixed(score, log_ret, adv, step=5, gmv=1e7, spread=flat)
        np.testing.assert_allclose(a["net_daily"], b["net_daily"], rtol=0, atol=0)

    def test_trade_cost_scalar_and_vector_agree(self):
        delta = np.array([0.1, -0.2, 0.05])
        k = np.zeros(3)
        self.assertAlmostEqual(trade_cost(delta, k, 5e-4),
                               trade_cost(delta, k, np.full(3, 5e-4)), places=15)

    def test_resolve_spread_passes_scalars_through(self):
        idx = pd.bdate_range("2020-01-01", periods=3)
        self.assertIsInstance(_resolve_spread(5e-4, idx, ["A"]), float)
        arr = _resolve_spread(pd.DataFrame(5e-4, index=idx, columns=["A"]), idx, ["A"])
        self.assertEqual(np.asarray(arr).shape, (3, 1))


class ItActuallyBitesTests(unittest.TestCase):
    def test_illiquid_names_cost_more_than_a_flat_spread(self):
        """The point of the model: a smallcap book is charged more, not the same.

        Note the total drag is *not* 10x the flat run even though the spread is:
        at $2M ADV the quadratic impact term dominates the bill, so the spread
        upgrade moves the total by a few percent. The claim under test is the
        per-unit spread, plus a strict increase in the realised drag.
        """
        score, log_ret, _ = _fixture(seed=3)
        illiquid = pd.DataFrame(2e6, index=score.index, columns=score.columns)
        per_unit = float(spread_from_adv(illiquid).iloc[0, 0])
        self.assertGreater(per_unit, 5e-4 * 5,
                           "a $2M-ADV name must price far above a flat 5 bps")
        flat = run_fixed(score, log_ret, illiquid, step=5, gmv=1e7, spread=5e-4)
        modelled = run_fixed(score, log_ret, illiquid, step=5, gmv=1e7,
                             spread=spread_from_adv(illiquid))
        self.assertGreater(modelled["ann_cost_drag"], flat["ann_cost_drag"])

    def test_megacap_book_is_barely_affected(self):
        score, log_ret, _ = _fixture(seed=4)
        liquid = pd.DataFrame(5e8, index=score.index, columns=score.columns)
        flat = run_fixed(score, log_ret, liquid, step=5, gmv=1e7, spread=5e-4)
        modelled = run_fixed(score, log_ret, liquid, step=5, gmv=1e7,
                             spread=spread_from_adv(liquid))
        self.assertLess(modelled["ann_cost_drag"], flat["ann_cost_drag"],
                        "mega-caps should be cheaper than a flat 5 bps, not dearer")

    def test_power_law_constants_are_the_documented_ones(self):
        self.assertAlmostEqual(SPREAD_A, 76.4, places=6)
        self.assertAlmostEqual(SPREAD_B, 0.611, places=6)


if __name__ == "__main__":
    unittest.main()
