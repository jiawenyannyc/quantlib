"""Cross-sectional standardisation and signal-combination weights."""
from __future__ import annotations

import numpy as np
import pandas as pd


def cross_sectional_z(df: pd.DataFrame, winsor: float = 3.0) -> pd.DataFrame:
    """Row-wise z-score, clipped at +/- winsor sigma."""
    mu = df.mean(axis=1)
    sd = df.std(axis=1)
    z = df.sub(mu, axis=0).div(sd.replace(0, np.nan), axis=0)
    return z.clip(lower=-winsor, upper=winsor)


def weights_equal(signals: list[str]) -> pd.Series:
    return pd.Series(1.0 / len(signals), index=signals, name="w_ew")


def weights_ir(ir: pd.Series, shrink: float = 0.5) -> pd.Series:
    """Certainty weighting: proportional to (clipped-at-zero) information
    ratios, shrunk toward equal weight."""
    signals = list(ir.index)
    ir = ir.clip(lower=0.0)
    ew = weights_equal(signals)
    raw = ir / ir.sum() if ir.sum() > 0 else ew
    w = (1 - shrink) * raw + shrink * ew
    return (w / w.sum()).rename("w_ir")


def decay_discount(lambdas: pd.Series, trading_rate_w: float) -> pd.Series:
    """Garleanu-Pedersen forecast discount a/(a+lambda) at trading rate a."""
    if not np.isfinite(trading_rate_w):
        return pd.Series(1.0, index=lambdas.index)
    return trading_rate_w / (trading_rate_w + lambdas)


def theta_to_rate_w(theta: float, week: int = 5) -> float:
    """Daily partial-adjustment fraction theta -> weekly trading rate a."""
    if theta >= 1.0:
        return np.inf
    return -np.log(1.0 - theta) * week


def composite_score(signals: dict[str, pd.DataFrame], w: pd.Series,
                    winsor: float = 3.0) -> pd.DataFrame:
    """Weighted sum of z-scored signals, re-z-scored cross-sectionally."""
    acc = None
    for s, ws in w.items():
        if ws == 0:
            continue
        term = signals[s] * ws
        acc = term if acc is None else acc.add(term, fill_value=np.nan)
    return cross_sectional_z(acc, winsor).dropna(how="all")
