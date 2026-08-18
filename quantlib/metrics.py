"""Performance metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS_YEAR = 252


def max_drawdown(equity: pd.Series) -> float:
    return float((equity / equity.cummax() - 1.0).min())


def annualize(daily: pd.Series, trading_days: int = TRADING_DAYS_YEAR) -> dict:
    mu = daily.mean() * trading_days
    sd = daily.std(ddof=1) * np.sqrt(trading_days)
    equity = (1.0 + daily).cumprod()
    mdd = max_drawdown(equity)
    return {"ann_return": float(mu), "ann_vol": float(sd),
            "sharpe": float(mu / sd) if sd > 0 else np.nan,
            "max_drawdown": mdd,
            "calmar": float(mu / abs(mdd)) if mdd < 0 else np.nan}


def package_run(gross, net, costs, oneway, dates, rebals_per_year,
                trading_days: int = TRADING_DAYS_YEAR) -> dict:
    """Standard result dict for a backtest run."""
    gross = pd.Series(gross, index=dates)
    net = pd.Series(net, index=dates)
    costs = pd.Series(costs, index=dates)
    gm, nm = annualize(gross, trading_days), annualize(net, trading_days)
    avg_turn = float(np.mean(oneway)) if len(oneway) else 0.0
    return {
        "gross_daily": gross, "net_daily": net, "cost_daily": costs,
        "gross_sharpe": gm["sharpe"], "net_sharpe": nm["sharpe"],
        "gross_ann_return": gm["ann_return"], "net_ann_return": nm["ann_return"],
        "net_ann_vol": nm["ann_vol"], "net_max_drawdown": nm["max_drawdown"],
        "net_calmar": nm["calmar"],
        "ann_oneway_turnover": avg_turn * rebals_per_year,
        "ann_cost_drag": float(costs.mean() * trading_days),
    }
