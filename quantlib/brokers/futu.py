"""Futu / futubull paper-trading broker adapter (minimal viable).

A drop-in :class:`quantlib.execution.Broker` that routes orders to a Futu
**simulated (paper)** account through a locally-running **FutuOpenD** gateway
(via the ``futu-api`` SDK — ``import futu``; the ``moomoo`` build is
API-compatible and used as a fallback).

Scope: correctness and backtest/paper *parity*, not scale.  Whole-share market
orders, simple submit-then-poll fills, a small pause between orders.  No token
buckets / batching (see FUTU_INTEGRATION_PLAN.md §10 for the scale path).

Safety: hard-pinned to ``TrdEnv.SIMULATE``; the constructor refuses REAL.  The
gateway holds your credentials — this class only connects to ``localhost:11111``
and reads an optional RSA key-file path from ``FUTU_RSA_FILE``.  No secrets are
ever logged.

SDK field/enum names that vary across SDK versions are marked ``# [confirm]``;
verify them against your installed ``futu`` package before the live smoke test.
The mocked-SDK test suite pins the surface this adapter codes against.
"""
from __future__ import annotations

import importlib
import os
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantlib.execution import Broker, Fill, DataSource


@dataclass
class FutuConfig:
    host: str = "127.0.0.1"
    port: int = 11111
    market: str = "US"                 # TrdMarket.US
    trd_env: str = "SIMULATE"          # paper only; REAL is refused
    security_firm: str = "FUTUSECURITIES"   # [confirm] entity enum for futubull
    rsa_file: str | None = None        # defaults to $FUTU_RSA_FILE
    order_pause: float = 0.3           # seconds between orders (be polite)
    fill_timeout: float = 10.0         # seconds to wait for a market fill


def _load_sdk():
    """Import the futu SDK (or the API-compatible moomoo build) lazily."""
    for mod in ("futu", "moomoo"):
        try:
            return importlib.import_module(mod)
        except ImportError:
            continue
    raise RuntimeError(
        "Futu paper trading needs the SDK: `pip install futu-api` (or moomoo-api) "
        "and a running FutuOpenD gateway logged into your paper account.")


# ---------------------------------------------------------------------------
# Symbol mapping
# ---------------------------------------------------------------------------
def to_futu(name: str, market: str = "US") -> str:
    """`AAPL` -> `US.AAPL` (idempotent if already prefixed)."""
    return name if "." in name and name.split(".")[0].isupper() and \
        name.split(".")[0] in ("US", "HK", "SH", "SZ") else f"{market}.{name}"


def from_futu(code: str) -> str:
    """`US.AAPL` -> `AAPL`."""
    return code.split(".", 1)[1] if "." in code else code


# ---------------------------------------------------------------------------
# Broker
# ---------------------------------------------------------------------------
class FutuPaperBroker(Broker):
    def __init__(self, config: FutuConfig | None = None, *, allow_real: bool = False):
        self.cfg = config or FutuConfig()
        if self.cfg.trd_env != "SIMULATE" and not allow_real:
            raise RuntimeError("FutuPaperBroker is paper-only (trd_env must be "
                               "'SIMULATE'); refusing REAL.")
        self._f = _load_sdk()
        rsa = self.cfg.rsa_file or os.environ.get("FUTU_RSA_FILE")
        if rsa:
            self._f.SysConfig.set_init_rsa_file(rsa)      # [confirm] API name
            self._f.SysConfig.enable_proto_encrypt(True)
        self._trd = self._f.OpenSecTradeContext(
            filter_trdmarket=getattr(self._f.TrdMarket, self.cfg.market),
            host=self.cfg.host, port=self.cfg.port,
            security_firm=getattr(self._f.SecurityFirm, self.cfg.security_firm))
        self._quote = self._f.OpenQuoteContext(host=self.cfg.host, port=self.cfg.port)
        self._env = getattr(self._f.TrdEnv, self.cfg.trd_env)

    # -- helpers ------------------------------------------------------------
    def _ok(self, resp, what):
        ret, data = resp
        if ret != self._f.RET_OK:
            raise RuntimeError(f"futu {what} failed: {data}")
        return data

    # -- Broker interface ---------------------------------------------------
    def positions(self) -> pd.Series:
        data = self._ok(self._trd.position_list_query(trd_env=self._env),
                        "position_list_query")
        if data is None or len(data) == 0:
            return pd.Series(dtype=float)
        qty = data["qty"].astype(float).to_numpy()
        if "position_side" in data.columns:               # [confirm] LONG/SHORT
            sign = np.where(data["position_side"].astype(str).str.upper()
                            .str.contains("SHORT"), -1.0, 1.0)
            qty = qty * sign
        codes = [from_futu(c) for c in data["code"]]
        return pd.Series(qty, index=codes).groupby(level=0).sum()

    def snapshot(self, names) -> pd.Series:
        """Last price per name via get_market_snapshot (for order sizing)."""
        codes = [to_futu(n, self.cfg.market) for n in names]
        data = self._ok(self._quote.get_market_snapshot(codes), "get_market_snapshot")
        px = {from_futu(c): float(p)
              for c, p in zip(data["code"], data["last_price"])}   # [confirm] col
        return pd.Series(px)

    def submit(self, orders: pd.Series, ref_prices: pd.Series) -> list[Fill]:
        f = self._f
        fills = []
        for name, qty in orders.items():
            shares = int(round(abs(float(qty))))
            if shares < 1:                          # whole-share MVP: skip dust
                continue
            side = f.TrdSide.BUY if qty > 0 else f.TrdSide.SELL
            code = to_futu(name, self.cfg.market)
            px = float(ref_prices.get(name, 0.0)) if ref_prices is not None else 0.0
            data = self._ok(self._trd.place_order(
                price=px, qty=shares, code=code, trd_side=side,
                order_type=f.OrderType.MARKET, trd_env=self._env), "place_order")
            order_id = str(data["order_id"].iloc[0])
            filled_qty, avg_px = self._await_fill(order_id)
            signed = filled_qty if qty > 0 else -filled_qty
            fills.append(Fill(name, float(signed), float(avg_px), float("nan")))
            time.sleep(self.cfg.order_pause)
        return fills

    def _await_fill(self, order_id: str):
        """Poll order status until fully filled or timeout; return (qty, avg_px)."""
        f = self._f
        deadline = time.time() + self.cfg.fill_timeout
        dealt_qty, avg_px = 0.0, np.nan
        while time.time() < deadline:
            data = self._ok(self._trd.order_list_query(order_id=order_id,
                                                       trd_env=self._env),
                            "order_list_query")
            if data is not None and len(data):
                row = data.iloc[0]
                dealt_qty = float(row.get("dealt_qty", 0.0) or 0.0)
                avg_px = float(row.get("dealt_avg_price", np.nan) or np.nan)
                status = str(row.get("order_status", ""))
                if "FILLED_ALL" in status:            # [confirm] OrderStatus value
                    break
                if any(s in status for s in ("FAILED", "CANCELLED")):
                    break
            time.sleep(0.2)
        return dealt_qty, avg_px

    def equity(self) -> float:
        data = self._ok(self._trd.accinfo_query(trd_env=self._env), "accinfo_query")
        for col in ("total_assets", "net_asset", "cash"):     # [confirm] col name
            if col in getattr(data, "columns", []):
                return float(data[col].iloc[0])
        return float("nan")

    def close(self):
        for ctx in (getattr(self, "_trd", None), getattr(self, "_quote", None)):
            try:
                if ctx is not None:
                    ctx.close()
            except Exception:      # noqa: BLE001 - best-effort teardown
                pass


# ---------------------------------------------------------------------------
# DataSource backed by Futu snapshots (for live order sizing)
# ---------------------------------------------------------------------------
class FutuQuoteSource(DataSource):
    """Reference prices from the broker's live snapshot (decisions still run off
    the cached panel; this is only for sizing at a fresh price)."""

    def __init__(self, broker: FutuPaperBroker, names):
        self.broker = broker
        self.names = list(names)

    def prices(self, asof=None) -> pd.Series:
        return self.broker.snapshot(self.names)


__all__ = ["FutuConfig", "FutuPaperBroker", "FutuQuoteSource", "to_futu", "from_futu"]
