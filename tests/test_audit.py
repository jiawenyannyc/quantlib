"""L3 audit: the seven sins as checks that can actually come out red."""
import unittest

import numpy as np
import pandas as pd

from quantlib import audit as A
from quantlib.features import SignalSpec


def _panel(T=600, N=40, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=T)
    cols = [f"N{i:02d}" for i in range(N)]
    lr = pd.DataFrame(rng.normal(0, 0.015, (T, N)), index=idx, columns=cols)
    px = 100 * np.exp(lr.cumsum())
    adv = pd.DataFrame(5e7, index=idx, columns=cols)
    return lr, px, adv


class SurvivorshipTests(unittest.TestCase):
    def test_a_panel_of_pure_survivors_fails(self):
        _, px, _ = _panel()
        c = A.check_survivorship(px)
        self.assertEqual(c.verdict, A.FAIL)
        self.assertEqual(c.statistic, 0.0)

    def test_dead_names_pass(self):
        _, px, _ = _panel(N=20)
        px.iloc[300:, :5] = np.nan          # 25% of the panel stops trading
        self.assertEqual(A.check_survivorship(px).verdict, A.PASS)

    def test_a_few_dead_names_warn_rather_than_pass(self):
        _, px, _ = _panel(N=100)
        px.iloc[300:, :2] = np.nan          # 2% — implausibly thin for 2+ years
        self.assertEqual(A.check_survivorship(px).verdict, A.WARN)

    def test_missing_input_is_not_a_pass(self):
        self.assertEqual(A.check_survivorship(None).verdict, A.NA)


class LookaheadTests(unittest.TestCase):
    def test_a_signal_built_from_the_future_is_caught(self):
        """A score that IS tomorrow's return survives its own lag but dies on
        the extra one — exactly the footprint of same-day information."""
        lr, _, adv = _panel(T=800, N=60, seed=3)
        cheat = lr.shift(-1)                # tomorrow's return, as the signal
        c = A.check_lookahead(cheat, lr, adv, step=1)
        self.assertIn(c.verdict, (A.FAIL, A.WARN))
        self.assertLess(c.statistic, 0.5)

    def test_a_flat_signal_gets_na_not_a_spurious_warning(self):
        """Regression: a retention ratio whose denominator is ~0 is arithmetic,
        not evidence. Live case that prompted this — a signal with net Sharpe
        -0.011 whose lagged version scored -0.003 was flagged as 'most of the
        edge is same-day', for an edge it never had."""
        lr, _, adv = _panel(T=800, N=60, seed=14)
        rng = np.random.default_rng(15)
        noise = pd.DataFrame(rng.normal(0, 1, lr.shape), index=lr.index,
                             columns=lr.columns)
        base = A._net_sharpe(noise, lr, adv, step=5)
        # threshold set above this book's (uninformative) Sharpe: the guard must
        # then refuse to score it at all
        c = A.check_lookahead(noise, lr, adv, step=5, material=abs(base) + 0.01)
        self.assertEqual(c.verdict, A.NA)
        self.assertIn("materiality", c.detail)

    def test_materiality_guard_does_not_swallow_a_real_signal(self):
        """The guard must gate on the *base* Sharpe only — a signal with a real
        edge still gets judged, however that judgement comes out."""
        lr, _, adv = _panel(T=800, N=60, seed=3)
        cheat = lr.shift(-1)
        c = A.check_lookahead(cheat, lr, adv, step=1)
        self.assertNotEqual(c.verdict, A.NA)

    def test_a_slow_signal_is_unaffected_by_one_more_day(self):
        lr, _, adv = _panel(T=800, N=60, seed=4)
        slow = lr.rolling(126).mean()       # nothing same-day about it
        self.assertEqual(A.check_lookahead(slow, lr, adv, step=5).verdict, A.PASS)


class StorytellingTests(unittest.TestCase):
    def test_a_thin_hypothesis_fails(self):
        spec = SignalSpec(name="x", economic_hypothesis="it works")
        self.assertEqual(A.check_storytelling(spec).verdict, A.FAIL)

    def test_a_substantive_hypothesis_passes(self):
        spec = SignalSpec(
            name="x", economic_hypothesis=(
                "Investors underreact to persistent information, so past "
                "winners keep outperforming over one to twelve months."))
        self.assertEqual(A.check_storytelling(spec).verdict, A.PASS)

    def test_unregistered_fingerprint_warns_even_with_a_good_story(self):
        class _EmptyLedger:
            def __contains__(self, fp):
                return False
        spec = SignalSpec(
            name="x", economic_hypothesis=(
                "Investors underreact to persistent information, so past "
                "winners keep outperforming over one to twelve months."))
        self.assertEqual(A.check_storytelling(spec, _EmptyLedger()).verdict, A.WARN)


class DataMiningTests(unittest.TestCase):
    def test_correlated_family_is_charged_fewer_trials_than_columns(self):
        rng = np.random.default_rng(1)
        T = 900
        base = rng.normal(0.0004, 0.01, T)
        fam = pd.DataFrame({f"v{i}": base + rng.normal(0, 0.001, T)
                            for i in range(8)},
                           index=pd.bdate_range("2015-01-01", periods=T))
        c = A.check_data_mining(fam["v0"], fam)
        self.assertIn("8 configs", c.detail)
        self.assertIn("1 clusters", c.detail)      # all eight are one idea

    def test_a_noise_track_fails(self):
        rng = np.random.default_rng(2)
        r = pd.Series(rng.normal(0, 0.01, 800))
        self.assertEqual(A.check_data_mining(r, n_trials=20).verdict, A.FAIL)

    def test_short_track_is_na(self):
        self.assertEqual(A.check_data_mining(pd.Series([0.01] * 5)).verdict, A.NA)


class CostTests(unittest.TestCase):
    def test_an_unprofitable_book_fails(self):
        lr, _, adv = _panel(T=600, N=50, seed=6)
        noise = pd.DataFrame(np.random.default_rng(7).normal(0, 1, lr.shape),
                             index=lr.index, columns=lr.columns)
        self.assertEqual(A.check_costs(noise, lr, adv, step=5).verdict, A.FAIL)


class OutlierTests(unittest.TestCase):
    def test_a_lottery_ticket_fails(self):
        r = pd.Series(np.full(500, -0.0002))
        r.iloc[100:104] = 0.30              # the whole P&L is four days
        c = A.check_outliers(r)
        self.assertEqual(c.verdict, A.FAIL)

    def test_share_of_pnl_is_suppressed_when_the_denominator_vanishes(self):
        """A book that nets to ~zero can report '700% of total P&L'; the number
        means only that the denominator vanished, so it must not be printed."""
        r = pd.Series(np.full(600, -0.001))
        r.iloc[10:14] = 0.15                 # gains and losses nearly cancel
        c = A.check_outliers(r)
        self.assertIn("undefined", c.detail)

    def test_a_broad_based_track_passes(self):
        r = pd.Series(np.random.default_rng(8).normal(0.0008, 0.004, 800))
        self.assertEqual(A.check_outliers(r).verdict, A.PASS)


class ShortingTests(unittest.TestCase):
    def test_an_unborrowable_short_book_fails(self):
        lr, px, adv = _panel(T=400, N=40, seed=9)
        score = pd.DataFrame(np.tile(np.arange(40, dtype=float), (400, 1)),
                             index=lr.index, columns=lr.columns)
        px.iloc[:, :10] = 2.0              # the shorted names are penny stocks
        c = A.check_shorting(score, lr, prices=px, adv=adv)
        self.assertEqual(c.verdict, A.FAIL)

    def test_a_liquid_two_sided_book_passes(self):
        lr, px, adv = _panel(T=400, N=40, seed=10)
        score = pd.DataFrame(np.random.default_rng(11).normal(0, 1, lr.shape),
                             index=lr.index, columns=lr.columns)
        self.assertEqual(A.check_shorting(score, lr, prices=px, adv=adv).verdict,
                         A.PASS)


class StalenessTests(unittest.TestCase):
    def test_stale_quotes_are_flagged(self):
        _, px, _ = _panel(N=20)
        px.iloc[100:200, :12] = 50.0       # 60% of names frozen for 100 days
        self.assertEqual(A.check_staleness(px).verdict, A.FAIL)

    def test_a_clean_panel_passes(self):
        _, px, _ = _panel()
        self.assertEqual(A.check_staleness(px).verdict, A.PASS)


class TableTests(unittest.TestCase):
    def test_worst_first_ordering_and_na_above_pass(self):
        checks = [A.AuditCheck("a", "x", A.PASS), A.AuditCheck("b", "y", A.FAIL),
                  A.AuditCheck("c", "z", A.NA), A.AuditCheck("d", "w", A.WARN)]
        got = list(A.audit_frame(checks)["verdict"])
        self.assertEqual(got, [A.FAIL, A.WARN, A.NA, A.PASS])

    def test_verdict_counts_totals(self):
        checks = [A.AuditCheck("a", "x", A.PASS), A.AuditCheck("b", "y", A.FAIL)]
        self.assertEqual(A.verdict_counts(checks)[A.FAIL], 1)

    def test_full_audit_returns_one_check_per_sin(self):
        lr, px, adv = _panel(T=500, N=40, seed=12)
        score = pd.DataFrame(np.random.default_rng(13).normal(0, 1, lr.shape),
                             index=lr.index, columns=lr.columns)
        checks = A.audit_signal(score, lr, prices=px, adv=adv, step=5)
        self.assertEqual(len(checks), 8)
        self.assertEqual(len({c.sin for c in checks}), 8)


if __name__ == "__main__":
    unittest.main()
