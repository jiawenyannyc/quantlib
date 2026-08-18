"""Published alphas — each pinned to the construction its paper specifies.

The point of implementing from papers is fidelity, so these tests check the
*properties the papers rely on*, not merely that the functions return a frame of
the right shape. A replication that silently substitutes a plausible formula for
the published one is the failure mode worth catching.
"""
import unittest

import numpy as np
import pandas as pd

from quantlib import alphas as AL


def _panel(T=1600, N=25, seed=0, betas=None):
    """A one-factor market with known betas, so beta estimates have a truth."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2012-01-01", periods=T)
    cols = [f"N{i:02d}" for i in range(N)]
    b = np.linspace(0.4, 1.8, N) if betas is None else np.asarray(betas)
    mkt = rng.normal(0.0003, 0.010, T)
    idio = rng.normal(0, 0.008, (T, N))
    lr = pd.DataFrame(mkt[:, None] * b[None, :] + idio, index=idx, columns=cols)
    return lr, pd.Series(mkt, index=idx), pd.Series(b, index=cols)


class BABTests(unittest.TestCase):
    def setUp(self):
        self.lr, self.mkt, self.true_b = _panel()

    def test_recovers_the_cross_sectional_beta_ordering(self):
        est = AL.frazzini_pedersen_beta(self.lr, self.mkt).iloc[-1].dropna()
        r = est.rank().corr(self.true_b.reindex(est.index).rank(), method="spearman")
        self.assertGreater(r, 0.95)

    def test_shrinkage_pulls_estimates_toward_one(self):
        """0.6·β̂ + 0.4·1 — the spread of the shrunk estimate must be narrower
        than the truth, which is the entire purpose of the shrink."""
        est = AL.frazzini_pedersen_beta(self.lr, self.mkt).iloc[-1].dropna()
        truth = self.true_b.reindex(est.index)
        self.assertLess(est.std(), truth.std())
        # and an unshrunk estimate must be wider than the shrunk one
        raw = AL.frazzini_pedersen_beta(self.lr, self.mkt, shrink=1.0).iloc[-1].dropna()
        self.assertGreater(raw.std(), est.std())

    def test_correlation_uses_a_multi_day_horizon(self):
        """The 3-day overlapping horizon is what stops nonsynchronous trading
        from reading as genuinely low beta, so it must actually change the
        estimate relative to a daily-horizon one."""
        a = AL.frazzini_pedersen_beta(self.lr, self.mkt, corr_horizon=1)
        b = AL.frazzini_pedersen_beta(self.lr, self.mkt, corr_horizon=3)
        self.assertFalse(a.iloc[-1].equals(b.iloc[-1]))

    def test_bab_score_is_negated_beta(self):
        b = AL.frazzini_pedersen_beta(self.lr, self.mkt)
        s = AL.betting_against_beta(self.lr, self.mkt)
        pd.testing.assert_frame_equal(s, -b)

    def test_defaults_to_the_equal_weight_cross_section_as_market(self):
        self.assertFalse(AL.frazzini_pedersen_beta(self.lr).dropna(how="all").empty)


class FIPTests(unittest.TestCase):
    def test_continuous_and_jumpy_paths_are_ranked_correctly(self):
        """Same total return, different delivery: the drip must read as more
        continuous (lower ID) than the single jump."""
        T = 400
        idx = pd.bdate_range("2015-01-01", periods=T)
        lr = pd.DataFrame(0.0, index=idx, columns=["DRIP", "JUMP"])
        lr["DRIP"] = 0.001                       # up a little every single day
        lr.iloc[100, lr.columns.get_loc("JUMP")] = 0.001 * T   # all at once
        idisc = AL.information_discreteness(lr, formation=252, skip=21)
        last = idisc.iloc[-1]
        self.assertLess(last["DRIP"], last["JUMP"])

    def test_sign_term_makes_winners_and_losers_comparable(self):
        """A steady decliner is as 'continuous' as a steady riser — without the
        sgn(PRET) term it would look maximally discrete."""
        T = 400
        idx = pd.bdate_range("2015-01-01", periods=T)
        lr = pd.DataFrame({"UP": 0.001, "DOWN": -0.001}, index=idx)
        last = AL.information_discreteness(lr).iloc[-1]
        self.assertAlmostEqual(last["UP"], last["DOWN"], places=9)

    def test_weighting_never_flips_a_name_to_the_other_side(self):
        lr, _, _ = _panel(T=600, N=20, seed=4)
        mom = lr.cumsum().shift(21) - lr.cumsum().shift(252)
        fip = AL.fip_momentum(lr)
        both = pd.concat([mom.iloc[-1], fip.iloc[-1]], axis=1).dropna()
        self.assertTrue((np.sign(both.iloc[:, 0]) == np.sign(both.iloc[:, 1])).all())

    def test_floor_controls_how_hard_discrete_names_are_damped(self):
        lr, _, _ = _panel(T=600, N=20, seed=5)
        hard = AL.fip_momentum(lr, floor=0.0).iloc[-1].abs().sum()
        soft = AL.fip_momentum(lr, floor=0.9).iloc[-1].abs().sum()
        self.assertLess(hard, soft)     # a higher floor damps less


class ResidualMomentumTests(unittest.TestCase):
    def test_scaling_by_residual_vol_equalises_dispersion(self):
        """Two names with the same residual Sharpe but 4x different residual
        vol must score the same — that is what the standardisation is for."""
        T = 500
        idx = pd.bdate_range("2015-01-01", periods=T)
        rng = np.random.default_rng(3)
        quiet = rng.normal(0.0004, 0.004, T)
        loud = quiet * 4.0
        spec = pd.DataFrame({"QUIET": quiet, "LOUD": loud}, index=idx)
        s = AL.residual_momentum(spec).iloc[-1]
        self.assertAlmostEqual(s["QUIET"], s["LOUD"], places=6)
        # unstandardised, the loud name dominates
        u = AL.residual_momentum(spec, standardize=False).iloc[-1]
        self.assertGreater(abs(u["LOUD"]), abs(u["QUIET"]) * 3)

    def test_skips_the_most_recent_month(self):
        T = 400
        idx = pd.bdate_range("2015-01-01", periods=T)
        spec = pd.DataFrame(0.0, index=idx, columns=["A"])
        spec.iloc[-5:] = 0.10                    # a big move inside the skip
        self.assertEqual(float(AL.residual_momentum(
            spec, standardize=False).iloc[-1, 0]), 0.0)


class TSMOMTests(unittest.TestCase):
    def test_position_follows_the_assets_own_past_not_its_rank(self):
        # needs real variance: the vol-scaling term divides by it
        rng = np.random.default_rng(20)
        T = 500
        idx = pd.bdate_range("2015-01-01", periods=T)
        lr = pd.DataFrame({"UP": rng.normal(0.0008, 0.006, T),
                           "DOWN": rng.normal(-0.0008, 0.006, T)}, index=idx)
        pos = AL.time_series_momentum(lr).iloc[-1]
        self.assertGreater(pos["UP"], 0)
        self.assertLess(pos["DOWN"], 0)

    def test_both_assets_can_be_long_at_once(self):
        """The defining difference from a cross-sectional signal: TSMOM has a
        net exposure, and a dollar-neutral book cannot represent it."""
        rng = np.random.default_rng(21)
        T = 500
        idx = pd.bdate_range("2015-01-01", periods=T)
        lr = pd.DataFrame({"A": rng.normal(0.0006, 0.005, T),
                           "B": rng.normal(0.0009, 0.005, T)}, index=idx)
        pos = AL.time_series_momentum(lr).iloc[-1]
        self.assertTrue((pos > 0).all())

    def test_vol_scaling_equalises_risk_across_assets(self):
        rng = np.random.default_rng(6)
        T = 600
        idx = pd.bdate_range("2015-01-01", periods=T)
        lr = pd.DataFrame({"CALM": rng.normal(0.0006, 0.003, T),
                           "WILD": rng.normal(0.0006, 0.030, T)}, index=idx)
        pos = AL.time_series_momentum(lr).iloc[-1].abs()
        self.assertGreater(pos["CALM"], pos["WILD"] * 5)

    def test_leverage_clip_does_not_create_phantom_turnover(self):
        """Regression: capping leverage by renormalising the whole book each day
        makes every position move whenever *any* asset's volatility moves, so
        the book 'trades' all its assets daily even with no trend change. On the
        real ETF panel that inflated costs to ~4x the gross return and turned a
        +0.3 Sharpe into -1.4. Clipping per-asset must leave an unaffected
        asset's weight untouched from one day to the next."""
        rng = np.random.default_rng(30)
        T = 400
        idx = pd.bdate_range("2015-01-01", periods=T)
        # STEADY trends quietly; WILD's vol swings hard, which under a book-level
        # renormalisation would drag STEADY's weight around with it
        lr = pd.DataFrame({"STEADY": rng.normal(0.0005, 0.006, T),
                           "WILD": rng.normal(0.0005, 0.006, T)}, index=idx)
        lr.iloc[200:, 1] *= 8.0
        w = AL.tsmom_weights(AL.time_series_momentum(lr), max_leverage=10.0)
        moves = w["STEADY"].diff().abs().dropna()
        # STEADY's own vol drifts slowly, so its weight must too: no day should
        # see it jump by more than a fraction of its own typical size
        self.assertLess(moves.max(), 0.5 * w["STEADY"].abs().median())

    def test_costs_are_charged_on_the_weights_that_earn_the_return(self):
        rng = np.random.default_rng(31)
        T = 500
        idx = pd.bdate_range("2015-01-01", periods=T)
        lr = pd.DataFrame(rng.normal(0.0005, 0.008, (T, 3)), index=idx,
                          columns=list("ABC"))
        pos = AL.time_series_momentum(lr)
        gross = AL.tsmom_portfolio_returns(pos, lr, cost_bps=0.0)
        net = AL.tsmom_portfolio_returns(pos, lr, cost_bps=3.0)
        w = AL.tsmom_weights(pos).shift(1)
        expected = w.diff().abs().sum(axis=1) * 3e-4
        pd.testing.assert_series_equal((gross - net).dropna(),
                                       expected.dropna(), check_names=False)

    def test_gross_cap_bounds_leverage(self):
        rng = np.random.default_rng(7)
        T = 600
        idx = pd.bdate_range("2015-01-01", periods=T)
        lr = pd.DataFrame(rng.normal(0.0005, 0.002, (T, 4)), index=idx,
                          columns=list("ABCD"))
        pos = AL.time_series_momentum(lr)          # tiny vol → huge positions
        self.assertGreater(pos.abs().sum(axis=1).max(), 3.0)
        r = AL.tsmom_portfolio_returns(pos, lr, max_leverage=10.0)
        self.assertTrue(np.isfinite(r.dropna()).all())
        self.assertLess(r.abs().max(), 1.0)        # no absurd single-day P&L

    def test_every_alpha_carries_an_ex_ante_hypothesis(self):
        for k in ("bab", "fip_mom", "resid_mom", "tsmom"):
            self.assertGreater(len(AL.HYPOTHESES[k]), 60)


if __name__ == "__main__":
    unittest.main()
