"""Forward-IC curves and floor+transient decay fits (canonical versions)."""
from __future__ import annotations

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import spearmanr

DEFAULT_HORIZONS_D = [1, 2, 3, 5, 10, 15, 21, 30, 42, 63]
WEEK = 5


def forward_ic_curve(signal: pd.DataFrame, log_ret: pd.DataFrame,
                     horizons_days=DEFAULT_HORIZONS_D, week: int = WEEK,
                     min_names: int = 20) -> pd.DataFrame:
    """Mean/std/IR of the cross-sectional Spearman IC at each forward horizon,
    averaged over a weekly grid of formation dates."""
    sig = signal.reindex(log_ret.index)
    cum = log_ret.cumsum()
    dates = sig.dropna(how="all").index[::week]

    rows = []
    for hd in horizons_days:
        fwd = cum.shift(-hd) - cum
        ics = []
        for dt in dates:
            s = sig.loc[dt]
            try:
                f = fwd.loc[dt]
            except KeyError:
                continue
            df = pd.concat([s, f], axis=1).dropna()
            if len(df) < min_names:
                continue
            rho, _ = spearmanr(df.iloc[:, 0], df.iloc[:, 1])
            if np.isfinite(rho):
                ics.append(rho)
        ics = np.array(ics)
        rows.append({
            "horizon_d": hd,
            "horizon_w": hd / week,
            "ic_mean": ics.mean() if len(ics) else np.nan,
            "ic_std": ics.std(ddof=1) if len(ics) > 1 else np.nan,
            "ic_ir": (ics.mean() / ics.std(ddof=1)) if len(ics) > 1 and ics.std() > 0 else np.nan,
            "n_obs": len(ics),
        })
    return pd.DataFrame(rows)


def exp_floor_model(t, c, a, lam):
    """IC(t) = c + a * exp(-lambda t): persistent floor + fast transient."""
    return c + a * np.exp(-lam * t)


def fit_floor_exp(curve: pd.DataFrame) -> dict:
    """Fit IC(t) = c + a*exp(-lambda t), c >= 0, on the oriented curve.

    The floor is the persistent component any trading frequency captures; the
    transient's lambda is what constrains trading speed.  A plain exponential
    lets a floor masquerade as slow decay (project 01 artifact); constraining
    c >= 0 and reporting the transient half-life separately repairs it.
    """
    t = curve["horizon_w"].to_numpy(float)
    ic = curve["ic_mean"].to_numpy(float)
    sign = np.sign(np.nanmean(ic[:3])) or 1.0
    y = ic * sign
    mask = np.isfinite(y) & (t > 0)
    t, y = t[mask], y[mask]

    res = {"orientation": float(sign)}
    try:
        p0 = [max(min(y[-1], 0.04), 0.0), max(y[0] - y[-1], 1e-3), 0.5]
        bounds = ([0.0, 0.0, 1e-3], [0.05, 1.0, 20.0])
        popt, _ = curve_fit(exp_floor_model, t, y, p0=p0, bounds=bounds,
                            maxfev=20000)
        c, a, lam = popt
        yhat = exp_floor_model(t, *popt)
        r2 = 1 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2)
        if a < 1e-4:                      # no transient: pure slow signal
            lam, hl = 0.0, np.inf
        else:
            hl = np.log(2) / lam
        res.update({"floor": float(c), "amp": float(a), "lambda_w": float(lam),
                    "half_life_w": float(hl), "r2": float(r2)})
    except Exception as e:  # pragma: no cover
        res["error"] = str(e)
    return res
