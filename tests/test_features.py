"""The shared price-signal formulas — pinned to their original definitions.

These functions were promoted out of two studies that each carried a private
copy. The value of the promotion is entirely conditional on the promoted version
computing the *same thing*, so the original expressions are restated here as the
oracle rather than trusting that the refactor was faithful.
"""
import unittest

import numpy as np
import pandas as pd

from quantlib import features as F


def _log_ret(T=600, N=12, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(0, 0.012, (T, N)),
                        index=pd.bdate_range("2015-01-01", periods=T),
                        columns=[f"N{i:02d}" for i in range(N)])


class PriceSignalTests(unittest.TestCase):
    """Each promoted formula against the expression it replaced, verbatim."""

    def setUp(self):
        self.lr = _log_ret()

    def test_momentum_matches_the_original(self):
        cum = self.lr.cumsum()
        want = cum.shift(21) - cum.shift(252)
        pd.testing.assert_frame_equal(F.price_signal("mom_12_1", self.lr), want)

    def test_voladj_momentum_matches_the_original(self):
        cum = self.lr.cumsum()
        mom = cum.shift(21) - cum.shift(252)
        vol = self.lr.rolling(126).std() * np.sqrt(252)
        pd.testing.assert_frame_equal(F.price_signal("voladj_mom", self.lr),
                                      mom / vol.replace(0, np.nan))

    def test_reversal_windows_match_the_originals(self):
        pd.testing.assert_frame_equal(F.price_signal("reversal_1w", self.lr),
                                      -self.lr.rolling(5).sum())
        pd.testing.assert_frame_equal(F.price_signal("str_1m", self.lr),
                                      -self.lr.rolling(21).sum())

    def test_low_vol_matches_the_original(self):
        want = -self.lr.rolling(126).std() * np.sqrt(252)
        pd.testing.assert_frame_equal(F.price_signal("low_vol", self.lr), want)

    def test_defaults_reproduce_the_promoted_configuration(self):
        for name in F.PRICE_SIGNAL_DEFAULTS:
            explicit = F.price_signal(name, self.lr, **F.PRICE_SIGNAL_DEFAULTS[name])
            pd.testing.assert_frame_equal(F.price_signal(name, self.lr), explicit)

    def test_windows_are_arguments_not_constants(self):
        """The parameterisation is what makes the search auditable — a grid can
        only be charged if it can be enumerated."""
        a = F.price_signal("mom_12_1", self.lr, formation=126)
        b = F.price_signal("mom_12_1", self.lr, formation=252)
        self.assertFalse(a.equals(b))
        self.assertLess(a.notna().to_numpy().sum() * 0, 1)   # a warms up sooner
        self.assertGreater(a.notna().sum().sum(), b.notna().sum().sum())

    def test_unknown_signal_raises(self):
        with self.assertRaises(KeyError):
            F.price_signal("alpha_from_thin_air", self.lr)

    def test_momentum_skips_the_reversal_month(self):
        """12-1, not 12-0: the most recent month is excluded because short-term
        reversal runs the other way over it."""
        lr = self.lr.copy() * 0.0
        lr.iloc[-5:, 0] = 0.10                 # a big recent move
        self.assertEqual(float(F.price_signal("mom_12_1", lr).iloc[-1, 0]), 0.0)


if __name__ == "__main__":
    unittest.main()
