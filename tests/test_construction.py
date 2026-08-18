"""L3 BookBuilder: config artifact, cost accounting, and the build pipeline.

BookBuilder is exercised against a lightweight risk-model stub (the real P05 model
is heavy and covered by project 14) that implements the minimal interface the
builder needs: fit(asof), names_, _cov, _B, factor_returns_.
"""
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from quantlib.construction import (BookConfig, BookBuilder, book_net_returns,
                                   book_summary)


class ConfigTests(unittest.TestCase):
    def test_roundtrip_and_fingerprint(self):
        cfg = BookConfig(name="b", signals=["s1", "s2"], gamma=5.0,
                         rationale="prose does not enter the fingerprint")
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "b.json")
            cfg.to_json(p)
            back = BookConfig.from_json(p)
        self.assertEqual(cfg.fingerprint(), back.fingerprint())
        # rationale is excluded from the fingerprint; a knob is not
        cfg2 = BookConfig(name="b", signals=["s1", "s2"], gamma=5.0,
                          rationale="totally different rationale")
        self.assertEqual(cfg.fingerprint(), cfg2.fingerprint())
        cfg3 = BookConfig(name="b", signals=["s1", "s2"], gamma=9.0)
        self.assertNotEqual(cfg.fingerprint(), cfg3.fingerprint())


class CostTests(unittest.TestCase):
    def test_net_below_gross_and_summary_keys(self):
        idx = pd.bdate_range("2020-01-01", periods=60)
        names = ["A", "B", "C", "D"]
        rng = np.random.default_rng(0)
        log_ret = pd.DataFrame(rng.normal(0, 0.01, (60, 4)), index=idx, columns=names)
        # a churning dollar-neutral book so trades (and costs) are non-trivial
        w = pd.DataFrame(rng.normal(0, 0.02, (60, 4)), index=idx, columns=names)
        w = w.sub(w.mean(axis=1), axis=0)
        adv = pd.DataFrame(1e8, index=idx, columns=names)
        net = book_net_returns(w, log_ret, adv, gmv=1e7)
        from quantlib.capacity import book_gross_and_trades
        gross, _ = book_gross_and_trades(w, log_ret)
        self.assertTrue((net <= gross + 1e-12).all())        # costs are non-negative
        s = book_summary(w, log_ret, adv)
        for k in ("gross_sharpe", "net_sharpe", "ann_turnover", "avg_gross"):
            self.assertIn(k, s)


class _StubRiskModel:
    """Minimal risk model implementing the PUBLIC contract BookBuilder consumes:
    fit(asof) → cov_df() + fitted_exposures (+ names_, factor_returns_)."""
    def __init__(self, dates, names):
        self.factor_returns_ = pd.DataFrame(index=pd.DatetimeIndex(dates))
        self._names = names
        rng = np.random.default_rng(1)
        self._Bfull = pd.DataFrame(
            {"beta": rng.normal(0, 1, len(names)),
             "tech": rng.integers(0, 2, len(names)).astype(float)}, index=names)

    def fit(self, asof=None):
        self.names_ = self._names
        n = len(self._names)
        self._cov = np.eye(n) * (0.2 ** 2) / 252      # 20% ann vol, diagonal
        return self

    def cov_df(self, asof=None):
        return pd.DataFrame(self._cov, index=self.names_, columns=self.names_)

    @property
    def fitted_exposures(self):
        return self._Bfull


class BuildTests(unittest.TestCase):
    def test_build_respects_constraints(self):
        idx = pd.bdate_range("2020-01-01", periods=120)
        names = [f"N{i:02d}" for i in range(40)]
        rng = np.random.default_rng(2)
        sig = pd.DataFrame(rng.normal(0, 1, (120, 40)), index=idx, columns=names)
        sig = sig.sub(sig.mean(1), axis=0).div(sig.std(1), axis=0)
        rm = _StubRiskModel(idx, names)
        cfg = BookConfig(name="t", signals=["s"], gross_max=2.0, wmax=0.05,
                         rebal_step=20, neutralize_industries=False)
        bb = BookBuilder(cfg, rm, {"s": sig}, style_factors=["beta"])
        w = bb.build(progress=False, min_names=20)
        # dollar-neutral, within gross cap and per-name bound (small tolerance)
        self.assertLess(abs(w.sum(axis=1).abs().max()), 1e-6)
        self.assertLess(w.abs().sum(axis=1).max(), 2.0 + 1e-3)
        self.assertLess(w.abs().max().max(), 0.05 + 1e-3)


if __name__ == "__main__":
    unittest.main()
