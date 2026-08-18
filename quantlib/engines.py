"""Backtest engines with the spread + quadratic-impact cost model.

All parameters explicit; no project config imports.  Cost model (identical to
projects 01/02): trading a weight change dw in name i costs

    spread * |dw_i|  +  k_i * dw_i^2,
    k_i = (impact_bps/1e4) * gmv / (participation * ADV_i)

Engines
-------
run_fixed    : full rebalance to the target book every `step` days, with a
               phase `offset` (results at step>1 are phase-dependent)
run_partial  : Garleanu-Pedersen-style daily partial adjustment toward target
run_qp       : daily cost-penalised mean-variance QP (cvxpy/OSQP); the L1
               spread term creates a per-name no-trade region, so turnover is
               endogenous.  kappa is the optimiser's cost aversion; realised
               costs are always charged at true (kappa=1) levels.
"""
from __future__ import annotations

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from tqdm import tqdm

from .metrics import TRADING_DAYS_YEAR, package_run


# ----------------------------------------------------------------------------
# Portfolio targets & preparation
# ----------------------------------------------------------------------------
def daily_target_weights(score: pd.DataFrame, quantile: float = 0.20) -> pd.DataFrame:
    """Dollar-neutral, equal-weight top/bottom-quantile weights for every day."""
    r = score.rank(axis=1)
    n = score.notna().sum(axis=1).astype(float)
    n_side = np.floor(quantile * n).clip(lower=1)
    long_m = r.gt(n - n_side, axis=0)
    short_m = r.le(n_side, axis=0)
    w = pd.DataFrame(0.0, index=score.index, columns=score.columns)
    w = w.mask(long_m, other=1.0).mask(short_m, other=-1.0)
    w = w.mul(0.5, axis=0).div(n_side, axis=0)
    return w.fillna(0.0)


def impact_coefficients(adv: pd.DataFrame, dates, names, gmv: float,
                        impact_bps: float = 10.0,
                        participation: float = 0.01,
                        adv_floor: float = 0.0) -> pd.DataFrame:
    """Quadratic-impact coefficients ``k_i = base / ADV_i``.

    ``adv_floor`` clamps the denominator. It defaults to 0 (no clamp) so every
    previously published result reproduces exactly, but any universe wider than
    liquid large-caps should set it: ``k`` diverges as ADV → 0, so one name with
    a few hundred thousand dollars of ADV acquires an impact coefficient three
    orders of magnitude above a mega-cap's and single-handedly dominates the
    cost of the whole book. Prefer screening such names out of the universe
    entirely; the floor is the backstop for what slips through.
    """
    base = (impact_bps / 1e4) * gmv / participation
    advp = adv.reindex(index=dates, columns=names).ffill()
    advp = advp.replace(0, np.nan)
    if adv_floor > 0:
        advp = advp.clip(lower=adv_floor)
    k = base / advp
    k = k.apply(lambda row: row.fillna(row.median()), axis=1)
    return k.fillna(base / advp.median().median())


# Calibration anchors for the liquidity-dependent spread: ~3 bps at $200M ADV
# (mega-cap) rising to ~76 bps at $1M ADV (micro-cap), a power law in dollar ADV.
SPREAD_A, SPREAD_B = 76.4, 0.611


def spread_from_adv(adv: pd.DataFrame, *, a: float = SPREAD_A, b: float = SPREAD_B,
                    floor_bps: float = 2.0, cap_bps: float = 150.0) -> pd.DataFrame:
    """Per-name, per-date half-spread from dollar ADV: ``a · ADV_$M^(−b)`` bps.

    A single scalar spread is a large-cap assumption. Applied to a mid/small-cap
    universe it is not a rough approximation but a systematic subsidy — the very
    names a cross-sectional signal wants to trade most are the ones whose true
    cost it understates, so a flat spread manufactures alpha out of illiquidity.
    Roughly: $200M ADV → 3 bps, $50M → 7 bps, $10M → 19 bps, $1M → 76 bps.

    Returns the same quantity the scalar ``spread`` argument carries — cost per
    unit of ``|Δw|`` — so it is a drop-in replacement for the float.
    """
    adv_m = (adv / 1e6).replace(0, np.nan)
    bps = (a * adv_m.pow(-b)).clip(lower=floor_bps, upper=cap_bps)
    # names with no ADV history are treated as illiquid, not as free to trade
    return bps.fillna(cap_bps) / 1e4


def _resolve_spread(spread, dates, names):
    """Scalar spread → float; ``date × name`` panel → an aligned ndarray."""
    if isinstance(spread, pd.DataFrame):
        sp = spread.reindex(index=dates, columns=names).ffill()
        arr = sp.to_numpy(dtype=float)
        if np.isnan(arr).any():
            med = np.nanmedian(arr)
            arr = np.where(np.isnan(arr), 5e-4 if np.isnan(med) else med, arr)
        return arr
    return float(spread)


def _spread_row(spread, i: int):
    return spread if np.isscalar(spread) else spread[i]


def prep(score: pd.DataFrame, log_ret: pd.DataFrame, adv: pd.DataFrame,
         gmv: float, quantile: float = 0.20, impact_bps: float = 10.0,
         participation: float = 0.01, spread=0.0005,
         adv_floor: float = 0.0) -> dict:
    names = score.columns
    valid = score.dropna(how="all").index
    valid = valid[valid.isin(log_ret.index)]
    sret = np.expm1(log_ret[names]).loc[valid].fillna(0.0)
    tgt = daily_target_weights(score.loc[valid], quantile)
    k = impact_coefficients(adv, valid, names, gmv, impact_bps, participation,
                            adv_floor)
    return {"dates": valid, "names": names,
            "sret": sret.to_numpy(), "tgt": tgt.to_numpy(), "k": k.to_numpy(),
            "spread": _resolve_spread(spread, valid, names)}


def trade_cost(delta: np.ndarray, k_row: np.ndarray, spread) -> float:
    """Spread + quadratic impact. ``spread`` is a scalar or a per-name vector."""
    return float(np.sum(spread * np.abs(delta)) + (k_row * delta ** 2).sum())


# ----------------------------------------------------------------------------
# Engine 1: fixed-frequency full rebalance
# ----------------------------------------------------------------------------
def run_fixed(score, log_ret, adv, step: int, gmv: float, offset: int = 0,
              spread=0.0005, quantile: float = 0.20,
              impact_bps: float = 10.0, participation: float = 0.01,
              adv_floor: float = 0.0) -> dict:
    p = prep(score, log_ret, adv, gmv, quantile, impact_bps, participation, spread,
             adv_floor)
    sret, tgt, k, sp = p["sret"], p["tgt"], p["k"], p["spread"]
    n_days, n = sret.shape
    held = np.zeros(n)
    gross = np.empty(n_days); net = np.empty(n_days); costs = np.zeros(n_days)
    oneway = []
    for i in range(n_days):
        g = float(held @ sret[i])
        c = 0.0
        if i >= offset and (i - offset) % step == 0:
            delta = tgt[i] - held
            c = trade_cost(delta, k[i], _spread_row(sp, i))
            oneway.append(0.5 * np.abs(delta).sum())
            held = tgt[i].copy()
        gross[i], costs[i], net[i] = g, c, g - c
    return package_run(gross, net, costs, oneway, p["dates"],
                       TRADING_DAYS_YEAR / step)


# ----------------------------------------------------------------------------
# Engine 2: daily partial adjustment toward the target book
# ----------------------------------------------------------------------------
def run_partial(score, log_ret, adv, theta: float, gmv: float,
                spread=0.0005, quantile: float = 0.20,
                impact_bps: float = 10.0, participation: float = 0.01,
                adv_floor: float = 0.0) -> dict:
    p = prep(score, log_ret, adv, gmv, quantile, impact_bps, participation, spread,
             adv_floor)
    sret, tgt, k, sp = p["sret"], p["tgt"], p["k"], p["spread"]
    n_days, n = sret.shape
    held = np.zeros(n)
    gross = np.empty(n_days); net = np.empty(n_days); costs = np.zeros(n_days)
    oneway = []
    for i in range(n_days):
        g = float(held @ sret[i])
        delta = theta * (tgt[i] - held)
        c = trade_cost(delta, k[i], _spread_row(sp, i))
        oneway.append(0.5 * np.abs(delta).sum())
        held = held + delta
        gross[i], costs[i], net[i] = g, c, g - c
    return package_run(gross, net, costs, oneway, p["dates"], TRADING_DAYS_YEAR)


# ----------------------------------------------------------------------------
# Engine 3: daily cost-penalised mean-variance QP
# ----------------------------------------------------------------------------
def run_qp(score, log_ret, adv, kappa: float, gmv: float,
           gamma: float = 50.0, wmax: float = 0.02,
           alpha_scale: float = 0.01, alpha_horizon_d: int = 21,
           vol_window: int = 63, spread=0.0005,
           quantile: float = 0.20, impact_bps: float = 10.0,
           participation: float = 0.01, lookahead: int = 1,
           decay_lambda_d: float = 0.0,
           max_days: int | None = None, progress: bool = True,
           desc: str | None = None) -> dict:
    """Daily cost-penalised QP.

    lookahead=1 is the myopic engine.  lookahead=T>1 turns it into MPC
    (model predictive control): each day solve a T-step problem in which the
    alpha forecast decays at `decay_lambda_d` (per day) along the horizon and
    costs are paid on each step's trades; execute only the first step, then
    re-solve tomorrow.
    """
    import cvxpy as cp

    p = prep(score, log_ret, adv, gmv, quantile, impact_bps, participation, spread)
    dates, names = p["dates"], p["names"]
    sret, k, sp = p["sret"], p["k"], p["spread"]

    vol = (np.expm1(log_ret[names]).rolling(vol_window).std()
           .reindex(dates).ffill())
    vol = vol.apply(lambda r: r.fillna(r.median()), axis=1).fillna(0.02)
    volm = vol.to_numpy()
    scorem = score.loc[dates].fillna(0.0).to_numpy()

    n = len(names)
    if max_days:
        dates = dates[:max_days]
    T = int(lookahead)
    H = alpha_horizon_d

    # variables: T future books
    xs = [cp.Variable(n) for _ in range(T)]
    a_par = cp.Parameter(n)
    risk_par = cp.Parameter(n, nonneg=True)
    kc_par = cp.Parameter(n, nonneg=True)
    # per-name spread: with a liquidity-dependent cost model the no-trade region
    # the L1 term induces must be *wider for illiquid names*, which a single
    # scalar cannot express — that width is the whole mechanism by which the QP
    # declines to trade smallcaps for a marginal signal.
    sp_par = cp.Parameter(n, nonneg=True)
    held_par = cp.Parameter(n)
    obj = 0
    cons = []
    prev = held_par
    for t in range(T):
        decay = float(np.exp(-decay_lambda_d * t * H)) if T > 1 else 1.0
        dw = xs[t] - prev
        obj += (decay * (a_par @ xs[t])
                - cp.sum(cp.multiply(risk_par, cp.square(xs[t])))
                - kappa * cp.sum(cp.multiply(sp_par, cp.abs(dw)))
                - cp.sum(cp.multiply(kc_par, cp.square(dw))))
        cons += [cp.sum(xs[t]) == 0, cp.norm1(xs[t]) <= 1.0,
                 cp.abs(xs[t]) <= wmax]
        prev = xs[t]
    prob = cp.Problem(cp.Maximize(obj), cons)

    held = np.zeros(n)
    n_days = len(dates)
    gross = np.empty(n_days); net = np.empty(n_days); costs = np.zeros(n_days)
    oneway = []
    it = tqdm(range(n_days), desc=desc or f"QP k={kappa:g} T={T}",
              disable=not progress)
    for i in it:
        g = float(held @ sret[i])
        a_par.value = alpha_scale * H * volm[i] * scorem[i]
        risk_par.value = gamma * H * volm[i] ** 2
        kc_par.value = kappa * k[i]
        row = _spread_row(sp, i)
        sp_par.value = np.full(n, row) if np.isscalar(row) else np.asarray(row)
        held_par.value = held
        try:
            prob.solve(solver=cp.OSQP, warm_start=True,
                       eps_abs=1e-6, eps_rel=1e-6, max_iter=20000)
            xv = xs[0].value if xs[0].value is not None else held
        except Exception:
            xv = held
        delta = xv - held
        delta[np.abs(delta) < 1e-7] = 0.0
        c = trade_cost(delta, k[i], _spread_row(sp, i))   # TRUE cost, kappa=1
        oneway.append(0.5 * np.abs(delta).sum())
        held = held + delta
        gross[i], costs[i], net[i] = g, c, g - c

    return package_run(gross, net, costs, oneway, dates, TRADING_DAYS_YEAR)
