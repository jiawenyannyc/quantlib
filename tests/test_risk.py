"""L4 risk-layer tests: variance identity, stress, limits, drawdown protocol.

Uses a stub implementing only the *public* risk-model contract RiskReport reads
(``_ensure_built``, ``factor_returns_``, ``exposures_.matrix``, ``factor_cov``,
``specific_var``, ``style_factors``) — if the stub needs a private attribute the
contract is wrong (ENGINEERING_GUIDE §6). Truth is hand-computable.
"""
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from quantlib.metrics import TRADING_DAYS_YEAR
from quantlib.risk import LimitSet, RiskReport, DrawdownPolicy


NAMES = ["AAA", "BBB", "CCC"]
FACTORS = ["mom", "size"]


class _ExposureStub:
    def __init__(self, B):
        self._B = B

    def matrix(self, asof):            # noqa: ARG002 - static B in the stub
        return self._B


class _StubRiskModel:
    """Minimal public-contract risk model with known B, F, Δ."""
    style_factors = FACTORS

    def __init__(self):
        # B: name × factor
        self._B = pd.DataFrame(
            [[1.0, 0.0], [0.0, 2.0], [-1.0, 1.0]], index=NAMES, columns=FACTORS)
        self.exposures_ = _ExposureStub(self._B)
        # F: diagonal factor covariance (daily variance)
        self._F = pd.DataFrame(np.diag([0.0004, 0.0001]),
                               index=FACTORS, columns=FACTORS)
        # Δ: specific (daily) variance per name
        self._spec = pd.Series([0.0009, 0.0004, 0.0001], index=NAMES)
        dates = pd.bdate_range("2008-09-01", periods=80)
        rng = np.random.default_rng(0)
        self.factor_returns_ = pd.DataFrame(
            rng.normal(0, 0.01, size=(len(dates), 2)), index=dates, columns=FACTORS)

    def _ensure_built(self):
        pass

    def factor_cov(self, asof):        # noqa: ARG002
        return self._F

    def specific_var(self, asof):      # noqa: ARG002
        return self._spec


class RiskReportTests(unittest.TestCase):
    def setUp(self):
        self.rm = _StubRiskModel()
        # dollar-neutral book
        self.w = pd.Series([0.4, -0.4, 0.2], index=NAMES)
        self.rep = RiskReport.from_weights(
            self.w, self.rm, asof="2008-10-01",
            adv=pd.Series([1e7, 2e7, 5e6], index=NAMES), gmv=1e6)

    def test_factor_exposures_match_wTB(self):
        x = self.w.to_numpy() @ self.rm._B.to_numpy()
        np.testing.assert_allclose(
            self.rep.factor_exposures.reindex(FACTORS).to_numpy(), x, atol=1e-12)

    def test_ex_ante_vol_matches_identity(self):
        x = self.w.to_numpy() @ self.rm._B.to_numpy()
        fac = x @ self.rm._F.to_numpy() @ x
        spec = float((self.w.to_numpy() ** 2 * self.rm._spec.to_numpy()).sum())
        expected = np.sqrt((fac + spec) * TRADING_DAYS_YEAR)
        self.assertAlmostEqual(self.rep.ex_ante_vol_annual, expected, places=12)

    def test_pct_variance_sums_to_100(self):
        self.assertAlmostEqual(float(self.rep.pct_variance.sum()), 100.0, places=9)
        self.assertIn("specific", self.rep.pct_variance.index)

    def test_factor_shock_pnl(self):
        # mom shock = 3σ = 3*sqrt(0.0004)=0.06 ; x_mom = 0.4*1 -0.4*0 +0.2*(-1)=0.2
        row = self.rep.factor_shocks.loc["mom"]
        self.assertAlmostEqual(row["shock_bps"], 0.06 * 1e4, places=6)
        self.assertAlmostEqual(row["pnl_bps"], 0.2 * 0.06 * 1e4, places=6)

    def test_historical_stress_present_and_nan_honest(self):
        # covid_2020 window is outside the stub's 2008 factor history -> NaN
        self.assertTrue(np.isnan(self.rep.historical_stress["covid_2020"]))
        # a custom in-range episode is a real number
        rep = RiskReport.from_weights(
            self.w, self.rm, asof="2008-10-01",
            episodes={"win": ("2008-09-02", "2008-09-30")})
        self.assertFalse(np.isnan(rep.historical_stress["win"]))

    def test_liquidity_profile(self):
        liq = self.rep.liquidity
        self.assertTrue(liq["available"])
        # AAA: |0.4|*1e6 / (0.10*1e7) = 0.4 days ; worst is CCC 0.2*1e6/(0.1*5e6)=0.4
        self.assertGreater(liq["worst_days_to_liquidate"], 0)

    def test_coverage_error_when_no_names(self):
        with self.assertRaises(ValueError):
            RiskReport.from_weights(pd.Series({"ZZZ": 1.0}), self.rm,
                                    asof="2008-10-01")

    def test_to_dict_serialisable(self):
        import json
        json.dumps(self.rep.to_dict())     # must not raise


class LimitSetTests(unittest.TestCase):
    def test_json_round_trip(self):
        lim = LimitSet(name="tight", gross_max=1.5, factor_bands={"mom": 0.1})
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "limits.json")
            lim.to_json(p)
            back = LimitSet.from_json(p)
        self.assertEqual(back.gross_max, 1.5)
        self.assertEqual(back.factor_bands["mom"], 0.1)

    def test_breaches_detect(self):
        rm = _StubRiskModel()
        w = pd.Series([0.9, -0.9, 0.5], index=NAMES)      # gross 2.3
        rep = RiskReport.from_weights(w, rm, asof="2008-10-01")
        lim = LimitSet(gross_max=2.0, net_max=0.02, vol_max_annual=0.0,
                       factor_bands={"mom": 0.0})
        breaches = rep.breaches(lim)
        self.assertTrue(any("gross" in b for b in breaches))
        self.assertTrue(any("mom" in b for b in breaches))
        ok, _ = rep.verdict(LimitSet(gross_max=None, net_max=None, name_max=None,
                                     vol_max_annual=None, liquidity_max_days=None))
        self.assertTrue(ok)


class DrawdownPolicyTests(unittest.TestCase):
    def test_derisks_after_drawdown(self):
        # up 10 days, then a sharp 12% drawdown
        r = pd.Series([0.01] * 10 + [-0.04, -0.04, -0.04, -0.01, -0.01],
                      index=pd.bdate_range("2020-01-01", periods=15))
        pol = DrawdownPolicy(schedule=[(0.05, 0.5), (0.08, 0.0)], cooldown_days=5)
        derisked, scale = pol.apply(r)
        self.assertLess(scale.iloc[-1], 1.0)          # currently de-risked
        self.assertEqual(scale.iloc[0], 1.0)          # no look-ahead: day 0 full
        # de-risked path loses less in the tail than the raw path
        self.assertGreater(derisked.iloc[-3:].sum(), r.iloc[-3:].sum())

    def test_no_derisk_when_flat_up(self):
        r = pd.Series([0.001] * 30, index=pd.bdate_range("2020-01-01", periods=30))
        _, scale = DrawdownPolicy().apply(r)
        self.assertTrue((scale == 1.0).all())


if __name__ == "__main__":
    unittest.main()
