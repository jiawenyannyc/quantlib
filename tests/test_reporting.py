"""Report-card renderer + archive tests.

Uses a stub report (duck-typed) + real SignalArtifacts with small synthetic
curves — the renderer must not import the research stack, so a stub with the
same attributes is the right fixture.
"""
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from quantlib.research import SignalArtifacts
from quantlib import reporting


def _stub_report(fp="abc123"):
    class R:
        name = "mom_12_1"; author = "human"; hypothesis = "12-1 momentum premium"
        fingerprint = fp; mode = "panel"
        ic_mean_1d = 0.01; ic_mean_5d = 0.02; ic_mean_21d = 0.03
        ic_ir_5d = 0.5; ic_floor = 0.005; half_life_w = 8.0
        gross_sharpe_is = 0.8; net_sharpe_is = 0.6; net_sharpe_neutral_is = 0.1
        net_ann_return_is = 0.04; net_max_drawdown_is = -0.12; net_max_drawdown_neutral_is = -0.2
        ann_turnover = 6.0; n_names_median = 200.0; ann_cost_drag = 0.01
        dsr = 0.55; psr_vs_zero = 0.9; selection_benchmark_sr = 0.47; n_trials = 5
        orthogonality = 0.3; closest_incumbent = "reversal_1w"; matched_baseline_sharpe = 0.4
        break_even_gmv = 3e8; half_capacity_gmv = 1.5e8; spread_dominated = False
        net_sharpe_oos = np.nan; oos_touched = False

        def to_dict(self):
            return {k: getattr(self, k) for k in dir(self)
                    if not k.startswith("_") and not callable(getattr(self, k))}
    return R()


def _artifacts(with_cap=True):
    idx = pd.bdate_range("2015-01-01", periods=250)
    rng = np.random.default_rng(0)
    raw = pd.Series((1 + rng.normal(3e-4, 5e-3, len(idx))).cumprod(), index=idx)
    neut = pd.Series((1 + rng.normal(0, 5e-3, len(idx))).cumprod(), index=idx)
    dd = raw / raw.cummax() - 1.0
    cap = None
    if with_cap:
        gmv = np.logspace(6, 9, 8)
        cap = pd.DataFrame({"net_alpha": np.linspace(0.02, -0.01, 8),
                            "net_sharpe": np.linspace(0.6, -0.2, 8)}, index=gmv)
        cap.index.name = "gmv"
    return SignalArtifacts(raw_equity=raw, neutral_equity=neut, drawdown=dd,
                           capacity_curve=cap)


def _event_stub_report(fp="ev123"):
    class R:
        name = "filing_delta_10k"; author = "human"; mode = "event"
        hypothesis = "Lazy Prices: little-changed filings outperform rewritten ones"
        fingerprint = fp
        n_events = 480; car_longshort = 0.012; car_horizon_d = 63
        car_by_quintile = {"0": -0.004, "1": -0.001, "2": 0.001, "3": 0.004, "4": 0.008}
        gross_sharpe_is = np.nan; net_sharpe_is = 0.56; net_sharpe_neutral_is = 0.4
        net_ann_return_is = 0.03; net_max_drawdown_is = -0.09
        ann_turnover = 30.0; n_names_median = 40.0; ann_cost_drag = 0.02
        ic_mean_1d = np.nan; ic_mean_5d = np.nan; ic_mean_21d = np.nan
        ic_ir_5d = np.nan; ic_floor = np.nan; half_life_w = np.nan
        dsr = 0.67; psr_vs_zero = 0.8; selection_benchmark_sr = 0.3; n_trials = 2
        orthogonality = 0.12; closest_incumbent = "reversal_1w"; matched_baseline_sharpe = np.nan
        break_even_gmv = np.nan; half_capacity_gmv = np.nan; spread_dominated = True
        net_sharpe_oos = np.nan; oos_touched = False

        def to_dict(self):
            return {k: getattr(self, k) for k in dir(self)
                    if not k.startswith("_") and not callable(getattr(self, k))}
    return R()


def _event_artifacts():
    from quantlib.research import SignalArtifacts
    idx = pd.bdate_range("2011-01-01", periods=200)
    raw = pd.Series((1 + np.random.default_rng(1).normal(2e-4, 4e-3, len(idx))).cumprod(),
                    index=idx)
    H = 63
    days = np.arange(H + 1)
    by_bucket = {b: (b - 2) * 0.0006 * days for b in range(5)}   # monotone fan
    ls = by_bucket[4] - by_bucket[0]
    return SignalArtifacts(raw_equity=raw, drawdown=raw / raw.cummax() - 1.0,
                           car_by_bucket=by_bucket, car_ls_curve=ls,
                           car_counts={b: 90 for b in range(5)}, car_horizon=H)


class EventReportCardTests(unittest.TestCase):
    def test_event_card_written(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "card.png")
            reporting.signal_report_card(_event_stub_report(), _event_artifacts(), p)
            self.assertTrue(os.path.exists(p) and os.path.getsize(p) > 1000)

    def test_event_record_writes_car(self):
        with tempfile.TemporaryDirectory() as d:
            paths = reporting.record_evaluation(_event_stub_report(), _event_artifacts(), d)
            self.assertIn("car", paths)
            self.assertTrue(os.path.exists(paths["car"]))
            idx = pd.read_csv(os.path.join(d, "reports_index.csv"))
            self.assertEqual(idx.iloc[0]["mode"], "event")
            self.assertAlmostEqual(float(idx.iloc[0]["car_longshort"]), 0.012, places=6)


class ReportCardTests(unittest.TestCase):
    def test_card_written(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "card.png")
            reporting.signal_report_card(_stub_report(), _artifacts(), p)
            self.assertTrue(os.path.exists(p) and os.path.getsize(p) > 1000)

    def test_card_without_capacity(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "card.png")
            reporting.signal_report_card(_stub_report(), _artifacts(with_cap=False), p)
            self.assertTrue(os.path.exists(p))

    def test_record_and_index_upsert(self):
        with tempfile.TemporaryDirectory() as d:
            reporting.record_evaluation(_stub_report("fp1"), _artifacts(), d)
            paths = reporting.record_evaluation(_stub_report("fp2"), _artifacts(), d)
            for k in ("report", "curves", "capacity", "card", "index"):
                self.assertIn(k, paths)
            self.assertTrue(os.path.exists(os.path.join(d, "fp1", "report.json")))
            self.assertTrue(os.path.exists(os.path.join(d, "fp2", "curves.parquet")))
            idx = pd.read_csv(os.path.join(d, "reports_index.csv"))
            self.assertEqual(len(idx), 2)
            # re-recording fp1 upserts (no duplicate row)
            reporting.record_evaluation(_stub_report("fp1"), _artifacts(), d)
            idx = pd.read_csv(os.path.join(d, "reports_index.csv"))
            self.assertEqual(int((idx["fingerprint"] == "fp1").sum()), 1)
            self.assertEqual(len(idx), 2)


if __name__ == "__main__":
    unittest.main()
