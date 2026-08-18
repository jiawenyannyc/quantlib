"""Execution parity: one decision path, risk gate, simulated fills, env guard."""
import os
import unittest

import numpy as np
import pandas as pd

from quantlib.execution import (WeightsStrategy, HistoricalSource, StreamingSource,
                                SimulatedBroker, PaperBroker, RiskGate, Executor,
                                parity_report)

# permissive gate for tests that exercise executor/parity mechanics, not the gate
# (the gate itself is covered by RiskGateTests)
_OPEN = RiskGate(max_gross=5.0, max_name_weight=1.0)


def _panel(T=60, N=25, seed=0):     # N large enough that per-name |w| < gate cap
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-01", periods=T)
    names = [f"A{i}" for i in range(N)]
    prices = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (T, N)), axis=0)),
                          index=idx, columns=names)
    raw = rng.standard_normal((T, N))
    w = pd.DataFrame(raw, index=idx, columns=names)
    w = w.sub(w.mean(axis=1), axis=0)
    w = w.div(w.abs().sum(axis=1), axis=0)          # dollar-neutral, unit gross
    adv = pd.Series(1e7, index=names)
    return prices, w, adv, names


class StrategyTests(unittest.TestCase):
    def test_uses_only_past_weights(self):
        prices, w, _, _ = _panel()
        strat = WeightsStrategy(w)
        asof = w.index[30]
        tw = strat.target_weights(asof)
        # equals the most recent row at/BEFORE asof
        pd.testing.assert_series_equal(tw, w.loc[asof].dropna(), check_names=False)
        # a date before the first weight row yields nothing
        self.assertEqual(len(strat.target_weights(w.index[0] - pd.Timedelta(days=5))), 0)


class RiskGateTests(unittest.TestCase):
    def test_gross_and_name_caps_and_kill(self):
        w = pd.Series({"A": 0.6, "B": -0.6})       # gross 1.2, max |w| 0.6
        self.assertTrue(RiskGate(max_gross=2.0, max_name_weight=0.7).check(w)[0])
        self.assertFalse(RiskGate(max_gross=1.0).check(w)[0])          # gross too high
        self.assertFalse(RiskGate(max_name_weight=0.5).check(w)[0])    # name too big
        ok, reasons = RiskGate(kill=True).check(w)
        self.assertFalse(ok)
        self.assertIn("kill switch engaged", reasons)


class ExecutorTests(unittest.TestCase):
    def test_orders_move_positions_to_target_shares(self):
        prices, w, adv, _ = _panel()
        strat = WeightsStrategy(w)
        broker = SimulatedBroker(adv=adv, gmv=1e7)
        ex = Executor(broker, HistoricalSource(prices), gate=_OPEN, gmv=1e7)
        asof = w.index[10]
        rec = ex.rebalance(strat, asof)
        self.assertTrue(rec.approved)
        tgt = ex.target_shares(rec.target_weights, HistoricalSource(prices).prices(asof))
        pos = broker.positions().reindex(tgt.index).fillna(0.0)
        # after a rebalance from flat, positions equal target shares
        np.testing.assert_allclose(pos.to_numpy(), tgt.to_numpy(), rtol=1e-9)

    def test_simulated_fills_charge_positive_cost(self):
        prices, w, adv, _ = _panel()
        broker = SimulatedBroker(adv=adv, gmv=1e7)
        ex = Executor(broker, HistoricalSource(prices), gate=_OPEN, gmv=1e7)
        rec = ex.rebalance(WeightsStrategy(w), w.index[5])
        self.assertTrue(len(rec.fills) > 0)
        self.assertTrue(all(f.cost >= 0 for f in rec.fills))


class ParityTests(unittest.TestCase):
    def test_two_paths_produce_identical_weights_and_fills(self):
        prices, w, adv, _ = _panel(T=40)
        rep = parity_report(WeightsStrategy(w), w.index[::5], prices, adv=adv,
                            gmv=1e7, gate=_OPEN)
        self.assertTrue(rep["parity_ok"])
        self.assertLess(rep["max_weight_discrepancy"], 1e-12)
        self.assertLess(rep["max_fill_discrepancy"], 1e-9)
        # parity must be non-vacuous: orders were actually generated and approved
        self.assertTrue(rep["log"]["approved"].all())
        self.assertGreater(rep["log"]["n_orders_a"].sum(), 0)


class PaperBrokerGuardTests(unittest.TestCase):
    def test_refuses_without_env_keys(self):
        saved = {k: os.environ.pop(k, None)
                 for k in ("ALPACA_API_KEY_ID", "ALPACA_API_SECRET_KEY")}
        try:
            with self.assertRaises(RuntimeError):
                PaperBroker()
        finally:
            for k, v in saved.items():
                if v is not None:
                    os.environ[k] = v


if __name__ == "__main__":
    unittest.main()
