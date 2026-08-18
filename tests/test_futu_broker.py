"""FutuPaperBroker against a MOCKED futu SDK — no OpenD / network needed.

The fake module injected into sys.modules pins the SDK surface the adapter codes
against; real-SDK field/enum drift is flagged [confirm] in the adapter and
checked manually in the live smoke test.
"""
import sys
import types
import unittest

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Fake futu SDK
# ---------------------------------------------------------------------------
class _FakeTrd:
    def __init__(self, **kw):
        self.kw = kw
        self.positions_df = pd.DataFrame(columns=["code", "qty", "position_side"])
        self.placed = []
        self._orders = {}
        self._pos = {}          # code -> signed qty (populated by fills)
        self._n = 0

    def position_list_query(self, trd_env=None):
        if self._pos:
            rows = [dict(code=c, qty=abs(q),
                         position_side="LONG" if q >= 0 else "SHORT")
                    for c, q in self._pos.items()]
            return (0, pd.DataFrame(rows))
        return (0, self.positions_df)

    def place_order(self, price, qty, code, trd_side, order_type, trd_env=None, **kw):
        self._n += 1
        oid = str(self._n)
        self.placed.append(dict(price=price, qty=qty, code=code, trd_side=trd_side,
                                order_type=order_type, trd_env=trd_env))
        signed = qty if trd_side == "BUY" else -qty
        self._pos[code] = self._pos.get(code, 0.0) + signed
        self._orders[oid] = dict(dealt_qty=qty, dealt_avg_price=price,
                                 order_status="FILLED_ALL")
        return (0, pd.DataFrame({"order_id": [oid]}))

    def order_list_query(self, order_id=None, trd_env=None):
        o = self._orders.get(str(order_id),
                             dict(dealt_qty=0.0, dealt_avg_price=np.nan,
                                  order_status="SUBMITTED"))
        return (0, pd.DataFrame([o]))

    def accinfo_query(self, trd_env=None):
        return (0, pd.DataFrame({"total_assets": [1e7]}))

    def close(self):
        pass


class _FakeQuote:
    def __init__(self, **kw):
        pass

    def get_market_snapshot(self, codes):
        return (0, pd.DataFrame({"code": codes, "last_price": [100.0] * len(codes)}))

    def close(self):
        pass


def _fake_futu_module():
    m = types.ModuleType("futu")
    m.RET_OK = 0

    class TrdEnv:  SIMULATE = "SIMULATE"; REAL = "REAL"
    class TrdSide: BUY = "BUY"; SELL = "SELL"
    class OrderType: MARKET = "MARKET"; NORMAL = "NORMAL"
    class TrdMarket: US = "US"; HK = "HK"
    class SecurityFirm: FUTUSECURITIES = "FUTUSECURITIES"

    m.TrdEnv, m.TrdSide, m.OrderType = TrdEnv, TrdSide, OrderType
    m.TrdMarket, m.SecurityFirm = TrdMarket, SecurityFirm
    m.OpenSecTradeContext = _FakeTrd
    m.OpenQuoteContext = _FakeQuote
    return m


class _MockedSDK(unittest.TestCase):
    def setUp(self):
        self._saved = sys.modules.get("futu")
        sys.modules["futu"] = _fake_futu_module()

    def tearDown(self):
        if self._saved is not None:
            sys.modules["futu"] = self._saved
        else:
            sys.modules.pop("futu", None)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
class SymbolMappingTests(unittest.TestCase):
    def test_round_trip(self):
        from quantlib.brokers.futu import to_futu, from_futu
        self.assertEqual(to_futu("AAPL"), "US.AAPL")
        self.assertEqual(to_futu("US.AAPL"), "US.AAPL")       # idempotent
        self.assertEqual(from_futu("US.AAPL"), "AAPL")


class GuardTests(unittest.TestCase):
    def test_real_env_is_refused(self):
        from quantlib.brokers.futu import FutuPaperBroker, FutuConfig
        with self.assertRaises(RuntimeError):
            FutuPaperBroker(FutuConfig(trd_env="REAL"))

    def test_missing_sdk_raises_helpful_error(self):
        # futu is genuinely not installed in the venv; no mock here
        sys.modules.pop("futu", None)
        sys.modules.pop("moomoo", None)
        from quantlib.brokers.futu import FutuPaperBroker
        with self.assertRaises(RuntimeError) as cm:
            FutuPaperBroker()
        self.assertIn("futu-api", str(cm.exception))


class PositionsTests(_MockedSDK):
    def test_long_and_short_are_signed(self):
        from quantlib.brokers.futu import FutuPaperBroker, FutuConfig
        b = FutuPaperBroker(FutuConfig(order_pause=0.0))
        b._trd.positions_df = pd.DataFrame({
            "code": ["US.AAPL", "US.MSFT"], "qty": [10.0, 5.0],
            "position_side": ["LONG", "SHORT"]})
        pos = b.positions()
        self.assertEqual(pos["AAPL"], 10.0)
        self.assertEqual(pos["MSFT"], -5.0)


class SubmitTests(_MockedSDK):
    def _broker(self):
        from quantlib.brokers.futu import FutuPaperBroker, FutuConfig
        return FutuPaperBroker(FutuConfig(order_pause=0.0, fill_timeout=1.0))

    def test_builds_market_simulate_orders_and_maps_fills(self):
        b = self._broker()
        orders = pd.Series({"AAPL": 10.0, "MSFT": -5.0})
        prices = pd.Series({"AAPL": 190.0, "MSFT": 410.0})
        fills = b.submit(orders, prices)
        # two market/SIMULATE orders with correct sides
        placed = b._trd.placed
        self.assertEqual(len(placed), 2)
        by_code = {p["code"]: p for p in placed}
        self.assertEqual(by_code["US.AAPL"]["trd_side"], "BUY")
        self.assertEqual(by_code["US.MSFT"]["trd_side"], "SELL")
        self.assertTrue(all(p["order_type"] == "MARKET" for p in placed))
        self.assertTrue(all(p["trd_env"] == "SIMULATE" for p in placed))
        # fills: short leg is signed negative, fill price echoed
        f = {x.name: x for x in fills}
        self.assertEqual(f["AAPL"].qty, 10.0)
        self.assertEqual(f["MSFT"].qty, -5.0)
        self.assertEqual(f["AAPL"].price, 190.0)

    def test_dust_orders_are_skipped(self):
        b = self._broker()
        fills = b.submit(pd.Series({"AAPL": 0.4}), pd.Series({"AAPL": 100.0}))
        self.assertEqual(len(fills), 0)
        self.assertEqual(len(b._trd.placed), 0)

    def test_snapshot_and_equity(self):
        b = self._broker()
        px = b.snapshot(["AAPL", "MSFT"])
        self.assertEqual(px["AAPL"], 100.0)
        self.assertEqual(b.equity(), 1e7)


class RegistryTests(_MockedSDK):
    def test_get_broker_futu(self):
        from quantlib.brokers import get_broker
        from quantlib.brokers.futu import FutuPaperBroker
        self.assertIsInstance(get_broker("futu"), FutuPaperBroker)


class ExecutorIntegrationTests(_MockedSDK):
    def test_executor_rebalances_through_futu(self):
        """Executor + FutuPaperBroker + FutuQuoteSource: the run_paper --broker
        futu path, end to end on the mock."""
        from quantlib.brokers.futu import FutuPaperBroker, FutuConfig, FutuQuoteSource
        from quantlib.execution import WeightsStrategy, Executor, RiskGate
        idx = pd.bdate_range("2024-01-01", periods=3)
        names = ["AAPL", "MSFT"]
        book = pd.DataFrame([[0.5, -0.5]] * 3, index=idx, columns=names)  # $-neutral
        broker = FutuPaperBroker(FutuConfig(order_pause=0.0, fill_timeout=1.0))
        source = FutuQuoteSource(broker, names)           # snapshot = $100 each
        ex = Executor(broker, source, gate=RiskGate(max_name_weight=1.0), gmv=1e6)
        rec = ex.rebalance(WeightsStrategy(book), idx[-1])
        self.assertTrue(rec.approved)
        self.assertEqual(len(rec.fills), 2)
        # 0.5 * 1e6 / 100 = 5000 shares long AAPL, short MSFT
        f = {x.name: x.qty for x in rec.fills}
        self.assertAlmostEqual(f["AAPL"], 5000.0)
        self.assertAlmostEqual(f["MSFT"], -5000.0)
        # broker positions now reconcile with intended target shares
        tgt = ex.target_shares(rec.target_weights, source.prices())
        pos = broker.positions().reindex(tgt.index).fillna(0.0)
        self.assertLess(float((pos - tgt).abs().max()), 1e-9)


if __name__ == "__main__":
    unittest.main()
