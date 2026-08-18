"""Anti-overfit validation: honest out-of-sample evaluation of selected strategies.

The strongest evidence in a backtest study is not the in-sample number but how
much of it survives out of sample and how likely the selection was luck.  This
module provides:

* :func:`freeze_split` — a freeze-date protocol: choose *all* hyperparameters on
  data ``≤ freeze``, evaluate strictly after.
* :class:`WalkForward` — rolling or anchored train/test folds for re-selecting
  parameters through time and stitching a true OOS track record.
* :func:`probabilistic_sharpe_ratio` / :func:`deflated_sharpe` — Bailey & López
  de Prado: the probability a Sharpe exceeds a benchmark given track length,
  skew and kurtosis, deflated for the number of configurations tried.
* :func:`pbo_cscv` — Probability of Backtest Overfitting via Combinatorially-
  Symmetric Cross-Validation: how often the in-sample-best configuration lands
  below the OOS median.

Sharpe inputs to the PSR/DSR functions are **per-period** (not annualised);
pass ``n_obs`` for the track length.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

_EULER = 0.5772156649015329


# ----------------------------------------------------------------------------
# Freeze-date split
# ----------------------------------------------------------------------------
def freeze_split(index: pd.DatetimeIndex, freeze_date,
                 embargo_d: int = 0) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """Split a time index into (in-sample ≤ freeze, out-of-sample > freeze).

    ``embargo_d`` opens a gap of that many calendar days *after* the freeze date
    before the out-of-sample window begins.  Without it the split leaks in both
    directions and in a way that is easy to miss: a 21-day forward IC computed on
    the last in-sample date is realised inside the holdout, and a weekly book
    rebalanced just before the freeze carries positions — chosen with in-sample
    information — into the first out-of-sample days.  The gap is charged to the
    OOS side, never the IS side, so the holdout stays strictly later than
    anything that informed it.  Set it to the longest label horizon or holding
    period in the study, whichever is larger.
    """
    idx = pd.DatetimeIndex(index)
    fz = pd.Timestamp(freeze_date)
    return idx[idx <= fz], idx[idx > fz + pd.Timedelta(days=int(embargo_d))]


# ----------------------------------------------------------------------------
# Walk-forward folds
# ----------------------------------------------------------------------------
@dataclass
class WalkForward:
    """Yield (train_idx, test_idx) folds over a time index.

    ``train`` : train window length (observations).
    ``step``  : test window length, also the stride between folds.
    ``anchored`` : if True the train window expands from the start (anchored);
                   otherwise it is a fixed-length rolling window.
    ``min_train`` : minimum train length before the first fold (defaults to train).
    """
    train: int
    step: int
    anchored: bool = False
    min_train: int | None = None

    def split(self, index: pd.DatetimeIndex):
        idx = pd.DatetimeIndex(index)
        n = len(idx)
        min_train = self.min_train or self.train
        start = min_train
        while start + self.step <= n:
            train_lo = 0 if self.anchored else max(0, start - self.train)
            train_idx = idx[train_lo:start]
            test_idx = idx[start:start + self.step]
            if len(train_idx) >= min_train:
                yield train_idx, test_idx
            start += self.step


# ----------------------------------------------------------------------------
# Probabilistic & deflated Sharpe ratio
# ----------------------------------------------------------------------------
def _sr_adjustment(sr: float, skew: float, kurt: float) -> float:
    """Denominator of the PSR: sqrt(1 - skew*sr + (kurt-1)/4 * sr^2)."""
    return np.sqrt(max(1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr ** 2, 1e-12))


def probabilistic_sharpe_ratio(sr: float, n_obs: int, sr_benchmark: float = 0.0,
                               skew: float = 0.0, kurt: float = 3.0) -> float:
    """P(true Sharpe > benchmark) given a per-period ``sr`` over ``n_obs`` obs.

    Accounts for track length and non-normality (skew, kurtosis).  ``sr`` and
    ``sr_benchmark`` are per-period Sharpe ratios.
    """
    if n_obs < 2:
        return np.nan
    z = (sr - sr_benchmark) * np.sqrt(n_obs - 1) / _sr_adjustment(sr, skew, kurt)
    return float(norm.cdf(z))


def expected_max_sharpe(sr_std: float, n_trials: int) -> float:
    """Expected maximum per-period Sharpe from ``n_trials`` independent trials.

    ``sr_std`` is the cross-trial standard deviation of the Sharpe estimates.
    (Bailey & López de Prado, "The Deflated Sharpe Ratio".)
    """
    if n_trials < 2 or sr_std <= 0:
        return 0.0
    g = _EULER
    z1 = norm.ppf(1.0 - 1.0 / n_trials)
    z2 = norm.ppf(1.0 - 1.0 / (n_trials * np.e))
    return float(sr_std * ((1.0 - g) * z1 + g * z2))


def deflated_sharpe(sr: float, n_obs: int, n_trials: int, sr_std: float,
                    skew: float = 0.0, kurt: float = 3.0) -> dict:
    """Deflated Sharpe: PSR against the expected max Sharpe of ``n_trials`` trials.

    Returns the deflated probability, the selection benchmark, and the PSR vs 0.
    ``sr`` per-period; ``sr_std`` = cross-trial std of per-period Sharpes.
    """
    bench = expected_max_sharpe(sr_std, n_trials)
    return {"dsr": probabilistic_sharpe_ratio(sr, n_obs, bench, skew, kurt),
            "psr_vs_zero": probabilistic_sharpe_ratio(sr, n_obs, 0.0, skew, kurt),
            "selection_benchmark_sr": bench,
            "n_trials": n_trials}


def sharpe_stats(returns: pd.Series) -> dict:
    """Per-period Sharpe, skew, kurtosis (non-excess), n for a return series."""
    r = pd.Series(returns).dropna()
    sd = r.std(ddof=1)
    return {"sr": float(r.mean() / sd) if sd > 0 else 0.0,
            "skew": float(r.skew()), "kurt": float(r.kurtosis() + 3.0),
            "n": int(len(r))}


# ----------------------------------------------------------------------------
# Probability of Backtest Overfitting (CSCV)
# ----------------------------------------------------------------------------
def _sharpe_cols(mat: np.ndarray) -> np.ndarray:
    mu = mat.mean(axis=0)
    sd = mat.std(axis=0, ddof=1)
    sd[sd == 0] = np.nan
    return mu / sd


def pbo_cscv(perf: pd.DataFrame, n_splits: int = 16) -> dict:
    """Probability of Backtest Overfitting via combinatorially-symmetric CV.

    ``perf`` : (T observations × N configurations) matrix of per-period returns,
    one column per configuration being selected among.  Rows are partitioned into
    ``n_splits`` contiguous blocks; over every way to choose half the blocks as
    in-sample (the rest out-of-sample), the IS-best config's OOS rank gives a
    logit.  PBO = fraction of combinations where the IS-best config lands below
    the OOS median (logit ≤ 0).

    The partition here is contiguous with **no gap**, so with overlapping labels
    the OOS blocks are partly observable from the IS ones and PBO is biased down.
    :func:`quantlib.crossval.pbo_cscv_purged` is the same statistic with the
    boundary rows purged and embargoed; prefer it for anything held longer than
    one observation. This version is kept because earlier studies' published
    numbers are tied to it.

    Returns ``{"pbo", "logits", "n_combinations", "oos_ranks"}``.
    """
    M = perf.dropna(how="any").to_numpy()
    T, N = M.shape
    if N < 2:
        raise ValueError("need at least 2 configurations for PBO")
    S = n_splits - (n_splits % 2)                       # force even
    S = min(S, T)
    bounds = np.linspace(0, T, S + 1).astype(int)
    blocks = [np.arange(bounds[i], bounds[i + 1]) for i in range(S)]

    logits, ranks = [], []
    for is_sel in itertools.combinations(range(S), S // 2):
        is_rows = np.concatenate([blocks[b] for b in is_sel])
        oos_rows = np.concatenate([blocks[b] for b in range(S) if b not in is_sel])
        sr_is = _sharpe_cols(M[is_rows])
        sr_oos = _sharpe_cols(M[oos_rows])
        n_star = int(np.nanargmax(sr_is))              # IS-best configuration
        # OOS rank (fraction of configs it beats), in (0,1)
        order = pd.Series(sr_oos).rank(pct=True).to_numpy()
        w = order[n_star]
        w = min(max(w, 1.0 / (N + 1)), 1.0 - 1.0 / (N + 1))
        logits.append(float(np.log(w / (1.0 - w))))
        ranks.append(float(w))
    logits = np.array(logits)
    return {"pbo": float((logits <= 0).mean()),
            "logits": logits,
            "oos_ranks": np.array(ranks),
            "n_combinations": len(logits)}


__all__ = ["freeze_split", "WalkForward", "probabilistic_sharpe_ratio",
           "expected_max_sharpe", "deflated_sharpe", "sharpe_stats", "pbo_cscv"]
