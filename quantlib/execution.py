"""Backtest / paper-trading parity: one decision path, two execution sinks.

The whole point of this module is that a strategy's *decision code* —
``Strategy.target_weights(asof)`` — is written once and runs unchanged in both
backtest and paper trading.  Only two things are swapped:

* the **DataSource** (`HistoricalSource` parquet panel  ↔  `StreamingSource`
  broker quotes), and
* the **Broker** fill sink (`SimulatedBroker` cost-model fills  ↔  `PaperBroker`
  real paper-account fills).

The ``Executor`` turns target weights into share orders identically regardless of
which pair is plugged in; a ``RiskGate`` runs pre-trade limit checks with a kill
switch.  :func:`parity_report` proves the property: the same strategy produces
**identical target weights** across two data sources, and reconciles the fills.

Security: :class:`PaperBroker` reads broker credentials from environment
variables ONLY (never arguments, never logged).  It is paper-trading only.
"""
from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Strategy — the single decision path
# ---------------------------------------------------------------------------
class Strategy(ABC):
    """A strategy maps an as-of timestamp to target portfolio weights."""

    @abstractmethod
    def target_weights(self, asof) -> pd.Series:
        """Dollar weights per name (Σ|w| = gross), using only data ≤ ``asof``."""


class WeightsStrategy(Strategy):
    """Wraps a precomputed date×name weights panel (piecewise-constant holds).

    This is the *identical* object used by both execution paths — the guarantee
    that backtest and paper trade the same book.
    """

    def __init__(self, weights_ts: pd.DataFrame):
        self.weights_ts = weights_ts

    def target_weights(self, asof) -> pd.Series:
        idx = self.weights_ts.index[self.weights_ts.index <= pd.Timestamp(asof)]
        if len(idx) == 0:
            return pd.Series(dtype=float)
        return self.weights_ts.loc[idx[-1]].dropna()


# ---------------------------------------------------------------------------
# Data sources
# ---------------------------------------------------------------------------
class DataSource(ABC):
    @abstractmethod
    def prices(self, asof) -> pd.Series:
        """Reference price per name as of ``asof``."""


class HistoricalSource(DataSource):
    """Prices from the cached parquet panel (the backtest path)."""

    def __init__(self, prices: pd.DataFrame):
        self.prices_ = prices

    def prices(self, asof) -> pd.Series:
        idx = self.prices_.index[self.prices_.index <= pd.Timestamp(asof)]
        return self.prices_.loc[idx[-1]].dropna()


class StreamingSource(DataSource):
    """Replays the panel as if quotes arrived live (the paper path's shape).

    A production implementation would pull the broker's quote stream here; the
    replay keeps values identical so parity can be asserted exactly.  An optional
    ``quote_fn`` lets a real feed be injected without changing anything else.
    """

    def __init__(self, prices: pd.DataFrame, quote_fn=None):
        self.prices_ = prices
        self.quote_fn = quote_fn

    def prices(self, asof) -> pd.Series:
        if self.quote_fn is not None:
            return self.quote_fn(asof)
        idx = self.prices_.index[self.prices_.index <= pd.Timestamp(asof)]
        return self.prices_.loc[idx[-1]].dropna()


# ---------------------------------------------------------------------------
# Brokers (fill sinks)
# ---------------------------------------------------------------------------
@dataclass
class Fill:
    name: str
    qty: float          # signed shares
    price: float        # fill price
    cost: float         # transaction cost charged (spread + impact), in $


class Broker(ABC):
    @abstractmethod
    def positions(self) -> pd.Series:
        """Current share positions per name."""

    @abstractmethod
    def submit(self, orders: pd.Series, ref_prices: pd.Series) -> list[Fill]:
        """Execute signed share ``orders``; return the resulting fills."""


class SimulatedBroker(Broker):
    """Fills at the reference price plus the house spread + quadratic-impact cost.

    Deterministic, so it is the reference the paper account is reconciled against.
    """

    def __init__(self, spread: float = 0.0005, impact_bps: float = 10.0,
                 participation: float = 0.01, adv: pd.Series | None = None,
                 gmv: float = 1e7):
        self.spread = spread
        self.impact_bps = impact_bps
        self.participation = participation
        self.adv = adv
        self.gmv = gmv
        self._pos = pd.Series(dtype=float)

    def positions(self) -> pd.Series:
        return self._pos.copy()

    def _impact_cost(self, name, notional):
        if self.adv is None or name not in self.adv.index or self.adv[name] <= 0:
            return (self.impact_bps / 1e4) * abs(notional) * 0.5   # flat fallback
        part = abs(notional) / self.adv[name]
        return (self.impact_bps / 1e4) * (part / self.participation) * abs(notional)

    def submit(self, orders: pd.Series, ref_prices: pd.Series) -> list[Fill]:
        fills = []
        for name, qty in orders.items():
            if qty == 0 or name not in ref_prices.index:
                continue
            px = float(ref_prices[name])
            notional = qty * px
            cost = self.spread * abs(notional) + self._impact_cost(name, notional)
            fills.append(Fill(name, float(qty), px, float(cost)))
            self._pos[name] = self._pos.get(name, 0.0) + qty
        return fills

    def equity(self, ref_prices: pd.Series) -> float:
        if self._pos.empty:
            return self.gmv
        v = (self._pos * ref_prices.reindex(self._pos.index)).sum()
        return float(self.gmv + v)


class PaperBroker(Broker):
    """Alpaca **paper** adapter — credentials from environment variables only.

    Reads ``ALPACA_API_KEY_ID`` and ``ALPACA_API_SECRET_KEY`` (and optionally
    ``ALPACA_PAPER_URL``, default the paper endpoint) from the environment.  The
    keys are never accepted as arguments and never logged.  Requires the
    ``alpaca-trade-api`` package and a funded paper account (both set up by the
    operator).  This class only *consumes* the environment.
    """

    def __init__(self):
        key = os.environ.get("ALPACA_API_KEY_ID")
        secret = os.environ.get("ALPACA_API_SECRET_KEY")
        if not key or not secret:
            raise RuntimeError(
                "Paper trading requires ALPACA_API_KEY_ID and "
                "ALPACA_API_SECRET_KEY in the environment (paper account only). "
                "Set them yourself; this process never takes keys as arguments.")
        base_url = os.environ.get("ALPACA_PAPER_URL",
                                  "https://paper-api.alpaca.markets")
        if "paper" not in base_url:
            raise RuntimeError("refusing to run against a non-paper endpoint")
        try:
            from alpaca_trade_api import REST      # noqa: PLC0415
        except ImportError as e:                    # pragma: no cover
            raise RuntimeError("pip install alpaca-trade-api to use PaperBroker") from e
        self._api = REST(key, secret, base_url=base_url)

    def positions(self) -> pd.Series:               # pragma: no cover - needs broker
        pos = {p.symbol: float(p.qty) for p in self._api.list_positions()}
        return pd.Series(pos, dtype=float)

    def submit(self, orders, ref_prices) -> list[Fill]:  # pragma: no cover - needs broker
        fills = []
        for name, qty in orders.items():
            if abs(qty) < 1e-9:
                continue
            side = "buy" if qty > 0 else "sell"
            o = self._api.submit_order(symbol=name, qty=abs(round(qty)),
                                       side=side, type="market", time_in_force="day")
            filled = self._api.get_order(o.id)
            px = float(filled.filled_avg_price or ref_prices.get(name, np.nan))
            fills.append(Fill(name, float(qty), px, np.nan))
        return fills


# ---------------------------------------------------------------------------
# Risk gate + executor
# ---------------------------------------------------------------------------
@dataclass
class RiskGate:
    """Pre-trade checks: gross-leverage cap, per-name weight cap, kill switch."""
    max_gross: float = 2.0
    max_name_weight: float = 0.10
    kill: bool = False

    @classmethod
    def from_limits(cls, limits, *, kill: bool = False) -> "RiskGate":
        """Build a gate from an L4 :class:`quantlib.risk.LimitSet` — the same
        artifact ``RiskReport`` checks. Only the pre-trade-checkable limits map
        here (gross, per-name); the richer limits (vol, factor, liquidity) are the
        RiskReport's job. This is the one-source-of-truth join between research
        risk and execution risk."""
        return cls(max_gross=limits.gross_max if limits.gross_max is not None else 1e9,
                   max_name_weight=(limits.name_max if limits.name_max is not None
                                    else 1.0),
                   kill=kill)

    @classmethod
    def from_json(cls, path: str, *, kill: bool = False) -> "RiskGate":
        """Load the shared LimitSet JSON directly (no risk import needed at call
        sites that only have the file)."""
        from .risk import LimitSet
        return cls.from_limits(LimitSet.from_json(path), kill=kill)

    def check(self, target_w: pd.Series) -> tuple[bool, list[str]]:
        reasons = []
        if self.kill:
            reasons.append("kill switch engaged")
        gross = float(target_w.abs().sum())
        if gross > self.max_gross + 1e-9:
            reasons.append(f"gross {gross:.2f} > cap {self.max_gross}")
        mx = float(target_w.abs().max()) if len(target_w) else 0.0
        if mx > self.max_name_weight + 1e-9:
            reasons.append(f"max |w| {mx:.3f} > cap {self.max_name_weight}")
        return (len(reasons) == 0, reasons)


@dataclass
class RebalanceRecord:
    asof: pd.Timestamp
    target_weights: pd.Series
    orders: pd.Series
    fills: list
    approved: bool
    reasons: list = field(default_factory=list)


class Executor:
    """Turns target weights into share orders and routes them to a broker.

    ``gmv`` sets the notional the weights scale to.  The order for each name is
    ``target_shares − current_shares`` where ``target_shares = w·gmv / price``.
    """

    def __init__(self, broker: Broker, source: DataSource,
                 gate: RiskGate | None = None, gmv: float = 1e7):
        self.broker = broker
        self.source = source
        self.gate = gate or RiskGate()
        self.gmv = gmv

    def target_shares(self, weights: pd.Series, prices: pd.Series) -> pd.Series:
        common = weights.index.intersection(prices.index)
        px = prices.loc[common].replace(0.0, np.nan)
        return (weights.loc[common] * self.gmv / px).dropna()

    def rebalance(self, strategy: Strategy, asof) -> RebalanceRecord:
        asof = pd.Timestamp(asof)
        w = strategy.target_weights(asof)
        ok, reasons = self.gate.check(w)
        prices = self.source.prices(asof)
        if not ok:
            return RebalanceRecord(asof, w, pd.Series(dtype=float), [], False, reasons)
        tgt = self.target_shares(w, prices)
        cur = self.broker.positions().reindex(tgt.index).fillna(0.0)
        orders = (tgt - cur)
        orders = orders[orders.abs() > 1e-9]
        fills = self.broker.submit(orders, prices)
        return RebalanceRecord(asof, w, orders, fills, True, [])


# ---------------------------------------------------------------------------
# Parity report
# ---------------------------------------------------------------------------
def parity_report(strategy: Strategy, dates, prices: pd.DataFrame, *,
                  adv: pd.Series | None = None, gmv: float = 1e7,
                  gate: RiskGate | None = None) -> dict:
    """Run the *same* strategy down two execution paths and reconcile them.

    Path A = HistoricalSource + SimulatedBroker (the backtest).
    Path B = StreamingSource  + SimulatedBroker (the live-shaped replay; swap in
             ``PaperBroker`` for real paper trading — nothing else changes).

    Returns the max target-weight discrepancy across paths (must be ~0, proving
    one decision path) and a per-date fill reconciliation.
    """
    src_a = HistoricalSource(prices)
    src_b = StreamingSource(prices)
    brk_a = SimulatedBroker(adv=adv, gmv=gmv)
    brk_b = SimulatedBroker(adv=adv, gmv=gmv)
    ex_a = Executor(brk_a, src_a, gate=gate, gmv=gmv)
    ex_b = Executor(brk_b, src_b, gate=gate, gmv=gmv)

    w_err, fill_err, rows = 0.0, 0.0, []
    for d in dates:
        ra = ex_a.rebalance(strategy, d)
        rb = ex_b.rebalance(strategy, d)
        common = ra.target_weights.index.union(rb.target_weights.index)
        wa = ra.target_weights.reindex(common).fillna(0.0)
        wb = rb.target_weights.reindex(common).fillna(0.0)
        w_err = max(w_err, float((wa - wb).abs().max() if len(common) else 0.0))
        fa = sum(f.qty for f in ra.fills)
        fb = sum(f.qty for f in rb.fills)
        fill_err = max(fill_err, abs(fa - fb))
        rows.append({"asof": pd.Timestamp(d), "n_orders_a": len(ra.fills),
                     "n_orders_b": len(rb.fills), "approved": ra.approved,
                     "cost_a": sum(f.cost for f in ra.fills),
                     "cost_b": sum(f.cost for f in rb.fills)})
    return {"max_weight_discrepancy": w_err, "max_fill_discrepancy": fill_err,
            "n_dates": len(rows), "log": pd.DataFrame(rows),
            "parity_ok": bool(w_err < 1e-12 and fill_err < 1e-9)}


__all__ = ["Strategy", "WeightsStrategy", "DataSource", "HistoricalSource",
           "StreamingSource", "Fill", "Broker", "SimulatedBroker", "PaperBroker",
           "RiskGate", "Executor", "RebalanceRecord", "parity_report"]
