"""Strategy capacity: how much capital a book absorbs before costs eat the edge.

Hold a book's pre-cost target weights fixed and scale it to each GMV on a grid,
pushing the resulting trades through the spread + ADV-calibrated impact cost
model (identical to :mod:`quantlib.engines`).  Spread drag is invariant to size;
impact drag grows with participation, so net alpha declines and eventually turns
negative — the **break-even GMV** — while net Sharpe halves at the
**half-capacity GMV**.

Cost model (generalised by the participation exponent ``beta``)
--------------------------------------------------------------
For a trade of weight ``Δw_i`` at gross notional ``GMV`` in name ``i`` with daily
dollar volume ``ADV_i``, participation ``p_i = |Δw_i|·GMV / ADV_i`` and

    cost_fraction_i = spread·|Δw_i| + (impact_bps/1e4)·(p_i/p*)^beta · |Δw_i|

calibrated so a trade at participation ``p*`` (default 1%) costs ``impact_bps``
of its own notional.  ``beta = 1`` reproduces the house quadratic-in-trade model
(impact drag ∝ GMV); ``beta = 0.5`` is the Almgren square-root law (impact drag
∝ √GMV).  Both are reported so the capacity ceiling's model-sensitivity is explicit.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import TRADING_DAYS_YEAR


# ----------------------------------------------------------------------------
# Book P&L and trades
# ----------------------------------------------------------------------------
def book_gross_and_trades(weights_ts: pd.DataFrame, log_ret: pd.DataFrame
                          ) -> tuple[pd.Series, pd.DataFrame]:
    """Daily gross return (weights held into the next day) and daily trades Δw.

    ``weights_ts`` are holdings (piecewise-constant between rebalances); trades
    are their day-to-day change.  Gross return on day ``t`` uses ``w_{t-1}``.
    """
    names = weights_ts.columns
    simple = np.expm1(log_ret[names]).reindex(weights_ts.index).fillna(0.0)
    gross = (weights_ts.shift(1) * simple).sum(axis=1)
    trades = weights_ts.diff()
    trades.iloc[0] = weights_ts.iloc[0]                 # initial ramp from cash
    return gross, trades


# ----------------------------------------------------------------------------
# Cost at a given GMV
# ----------------------------------------------------------------------------
def _cost_series(trades: pd.DataFrame, adv: pd.DataFrame, gmv: float, *,
                 spread: float, impact_bps: float, participation: float,
                 beta: float) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Return (spread_frac, impact_frac, max_participation) daily series at GMV."""
    names = trades.columns
    advp = adv.reindex(index=trades.index, columns=names).ffill()
    advp = advp.where(advp > 0)
    absdw = trades.abs()
    spread_frac = spread * absdw.sum(axis=1)
    # participation of each trade
    part = (absdw * gmv) / advp
    unit = (impact_bps / 1e4) * (part / participation) ** beta   # cost per unit traded
    impact_frac = (unit * absdw).sum(axis=1)
    max_part = part.max(axis=1)
    return spread_frac, impact_frac.fillna(0.0), max_part


# ----------------------------------------------------------------------------
# Capacity curve
# ----------------------------------------------------------------------------
def capacity_curve(weights_ts: pd.DataFrame, log_ret: pd.DataFrame,
                   adv: pd.DataFrame, gmv_grid, *, spread: float = 0.0005,
                   impact_bps: float = 10.0, participation: float = 0.01,
                   beta: float = 1.0, adv_cap: float = 0.10,
                   trading_days: int = TRADING_DAYS_YEAR) -> pd.DataFrame:
    """Net alpha / Sharpe / IR and cost decomposition across a GMV grid.

    Returns a DataFrame indexed by ``gmv`` with columns: ``gross_alpha``,
    ``net_alpha``, ``spread_drag``, ``impact_drag``, ``gross_sharpe``,
    ``net_sharpe``, ``net_ir``, ``max_participation``, ``frac_names_over_cap``.
    Alpha/drag are annualised returns; Sharpe/IR annualised.
    """
    gross, trades = book_gross_and_trades(weights_ts, log_ret)
    g_mean, g_std = gross.mean(), gross.std()
    gross_alpha = g_mean * trading_days
    gross_sharpe = g_mean / g_std * np.sqrt(trading_days) if g_std > 0 else np.nan

    rows = {}
    for gmv in gmv_grid:
        s_frac, i_frac, max_part = _cost_series(
            trades, adv, gmv, spread=spread, impact_bps=impact_bps,
            participation=participation, beta=beta)
        net = gross - s_frac - i_frac
        n_mean, n_std = net.mean(), net.std()
        # names breaching the ADV cap on their busiest rebalance
        advp = adv.reindex(index=trades.index, columns=trades.columns).ffill()
        part_all = (trades.abs() * gmv) / advp.where(advp > 0)
        over = (part_all > adv_cap).any(axis=0)
        rows[gmv] = {
            "gross_alpha": gross_alpha,
            "net_alpha": n_mean * trading_days,
            "spread_drag": s_frac.mean() * trading_days,
            "impact_drag": i_frac.mean() * trading_days,
            "gross_sharpe": gross_sharpe,
            "net_sharpe": n_mean / n_std * np.sqrt(trading_days) if n_std > 0 else np.nan,
            "net_ir": n_mean / net.std() * np.sqrt(trading_days) if net.std() > 0 else np.nan,
            "max_participation": float(max_part.max()),
            "frac_names_over_cap": float(over.mean()),
        }
    out = pd.DataFrame(rows).T
    out.index.name = "gmv"
    return out


# ----------------------------------------------------------------------------
# Capacity summary scalars
# ----------------------------------------------------------------------------
def _interp_crossing(x: np.ndarray, y: np.ndarray, level: float) -> float:
    """First x where y crosses `level` (linear interp on a log-x grid)."""
    lx = np.log(x)
    for i in range(len(y) - 1):
        y0, y1 = y[i] - level, y[i + 1] - level
        if y0 == 0:
            return float(x[i])
        if y0 * y1 < 0:                                  # sign change → crossing
            t = y0 / (y0 - y1)
            return float(np.exp(lx[i] + t * (lx[i + 1] - lx[i])))
    return np.nan


def break_even_gmv(curve: pd.DataFrame) -> float:
    """GMV at which net alpha hits zero."""
    return _interp_crossing(curve.index.to_numpy(), curve["net_alpha"].to_numpy(), 0.0)


def half_capacity_gmv(curve: pd.DataFrame) -> float:
    """GMV at which net Sharpe falls to half its frictionless (GMV→0) value."""
    frictionless = curve["gross_sharpe"].iloc[0]
    return _interp_crossing(curve.index.to_numpy(),
                            curve["net_sharpe"].to_numpy(), 0.5 * frictionless)


def capacity_summary(curve: pd.DataFrame) -> dict:
    """Capacity scalars.  ``spread_dominated`` flags a book whose net alpha is
    already negative at the smallest GMV — costs (spread) exceed the edge at any
    size, so its usable capacity is ~0 (break-even/half-capacity are NaN)."""
    be = break_even_gmv(curve)
    hc = half_capacity_gmv(curve)
    spread_dominated = bool(curve["net_alpha"].iloc[0] <= 0)
    return {"gross_alpha": float(curve["gross_alpha"].iloc[0]),
            "gross_sharpe": float(curve["gross_sharpe"].iloc[0]),
            "break_even_gmv": be,
            "half_capacity_gmv": hc,
            "spread_dominated": spread_dominated,
            "gmv_min": float(curve.index.min())}


__all__ = ["book_gross_and_trades", "capacity_curve", "break_even_gmv",
           "half_capacity_gmv", "capacity_summary"]
