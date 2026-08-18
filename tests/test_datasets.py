"""Canonical dataset front door: registry, panel, universe wiring.

Loads the real shared caches (fast — parquet reads), but does NOT build the risk
model (that ~8 s build is exercised by book_builder / factor_risk_model).
"""
import unittest

import pandas as pd

from quantlib import datasets as D


class DatasetsTests(unittest.TestCase):
    def test_registry_lists_core_datasets(self):
        reg = D.research_registry()
        for name in ("prices", "log_returns", "adv", "mktcap", "mom_12_1"):
            self.assertIn(name, reg.list())
        self.assertEqual(reg.spec("log_returns").vintage, D.PANEL_VINTAGE)

    def test_load_panel_shape_and_range(self):
        p = D.load_panel()
        self.assertEqual(set(p), {"prices", "log_ret", "adv", "mktcap", "sector"})
        self.assertGreater(p["log_ret"].shape[1], 100)          # ~200 names
        self.assertGreaterEqual(p["log_ret"].index.min(), pd.Timestamp(D.START_DATE))
        self.assertLessEqual(p["log_ret"].index.max(), pd.Timestamp(D.END_DATE))

    def test_universe_masks_pre_membership(self):
        p = D.load_panel()
        uni = D.sp500_universe(tickers=p["log_ret"].columns)
        self.assertEqual(len(uni.members), p["log_ret"].shape[1])
        masked = uni.apply(p["log_ret"])
        # PIT masking never adds coverage; it only removes pre-membership rows
        self.assertLessEqual(masked.notna().sum().sum(),
                             p["log_ret"].notna().sum().sum())


if __name__ == "__main__":
    unittest.main()
