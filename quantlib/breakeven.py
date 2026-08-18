"""Analytic decay-cost breakeven model (canonical, config-free).

Net annual return of trading a decaying signal at rebalancing interval tau
(weeks):

    Net(tau) = A_ic0 * g(tau, lam)  -  C / tau,
    g(tau, lam) = (1 - e^{-lam tau}) / (lam tau)   (time-averaged freshness)

The interior optimum tau* solves  1 - (lam tau + 1) e^{-lam tau} = C lam / A_ic0;
an interior "trade faster" optimum exists only when C*lam < A_ic0, and the
equality C*lam = A_ic0 is the marginal-trading breakeven decay rate.

Ported from studies/alpha_decay/src/breakeven.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq


def g_fresh(tau, lam):
    tau = np.asarray(tau, float)
    return np.where(tau > 0, (1 - np.exp(-lam * tau)) / (lam * tau), 1.0)


def optimal_tau(A_ic0: float, C: float, lam: float):
    """Return (tau_star_weeks, rhs) where rhs = C*lam/A_ic0."""
    rhs = C * lam / A_ic0 if A_ic0 != 0 else np.inf

    def f(tau):
        return (1 - (lam * tau + 1) * np.exp(-lam * tau)) - rhs

    if rhs >= 1 or A_ic0 <= 0:
        return np.inf, rhs
    try:
        return brentq(f, 1e-4, 1e4), rhs
    except ValueError:
        return np.inf, rhs


def net_curve(A_ic0: float, C: float, lam: float, tau_grid=None) -> pd.DataFrame:
    if tau_grid is None:
        tau_grid = np.linspace(0.2, 26, 400)
    gross = A_ic0 * g_fresh(tau_grid, lam)
    cost = C / tau_grid
    return pd.DataFrame({"tau_w": tau_grid, "gross": gross,
                         "cost": cost, "net": gross - cost})


def breakeven_decay(A_ic0: float, C: float):
    """(lambda_be, half_life_be_weeks) where C*lambda = A_ic0."""
    if C <= 0:
        return np.inf, 0.0
    lam_be = A_ic0 / C
    hl_be = np.log(2) / lam_be if lam_be > 0 else np.inf
    return lam_be, hl_be
