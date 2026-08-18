"""Covariance estimators behind one interface.

Every model implements the same contract so they can be benchmarked head to
head (bias statistics, QLIKE risk-forecast loss, minimum-variance realised vol)
and so that any of them — including the structural :class:`FactorRiskModel` in
:mod:`quantlib.riskmodel` — can serve as the canonical covariance source for
the optimisation engines.

Contract
--------
``model.fit(returns, asof=None)``
    Estimate the covariance using **only** rows with ``index <= asof`` (all rows
    if ``asof`` is None), restricted to the most recent ``lookback`` observations
    when a lookback is set.  Returns ``self``.
``model.cov(asof=None)``
    Return the most recently fitted covariance as an ``(n, n)`` PSD ndarray whose
    row/column order matches ``model.names_``.
``model.names_``
    List of asset names the covariance is defined over (columns that had at least
    ``min_obs`` non-missing observations in the fit window).

All estimators are daily-return covariances (not annualised); annualisation is
the caller's job.  Returns are treated as (approximately) zero-mean for the EWMA
estimator — the RiskMetrics convention for daily risk — and demeaned for the
sample/shrinkage estimators.

Shrinkage estimators (:class:`LedoitWolfCov`, :class:`OASCov`) are implemented
directly from their closed forms rather than pulled from scikit-learn, both to
keep the dependency surface small and to make the shrinkage intensity an
inspectable attribute (``model.shrinkage_``).
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------
# Window preparation shared by every estimator
# ----------------------------------------------------------------------------
def _fit_window(returns: pd.DataFrame, asof, lookback: int | None,
                min_obs: int) -> tuple[np.ndarray, list[str]]:
    """Slice the point-in-time estimation window and drop thin names.

    Rows are taken strictly ``<= asof``; the trailing ``lookback`` rows are kept
    when a lookback is set.  Columns with fewer than ``min_obs`` observations in
    the window are dropped (they cannot be estimated reliably); the remaining
    NaNs are filled with 0.0 (a missing daily return contributes no information
    and, being at the column mean after demeaning, does not bias the estimate).
    """
    df = returns
    if asof is not None:
        df = df.loc[df.index <= asof]
    if lookback is not None:
        df = df.iloc[-lookback:]
    counts = df.notna().sum(axis=0)
    keep = counts[counts >= min_obs].index.tolist()
    df = df[keep]
    X = df.to_numpy(dtype=float)
    X = np.where(np.isnan(X), 0.0, X)
    return X, keep


def _nearest_psd(cov: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Project a symmetric matrix onto the PSD cone by flooring eigenvalues."""
    cov = 0.5 * (cov + cov.T)
    w, V = np.linalg.eigh(cov)
    if (w >= -eps).all():
        return cov
    w = np.clip(w, eps, None)
    return (V * w) @ V.T


# ----------------------------------------------------------------------------
# Base class
# ----------------------------------------------------------------------------
class CovarianceModel(ABC):
    """Abstract daily-return covariance estimator.

    Parameters
    ----------
    lookback : int or None
        Trailing number of observations used per fit.  ``None`` uses all history
        up to ``asof`` (natural for exponentially weighted estimators).
    min_obs : int
        Minimum non-missing observations for a name to be included.
    """

    def __init__(self, lookback: int | None = 252, min_obs: int = 60):
        self.lookback = lookback
        self.min_obs = min_obs
        self.names_: list[str] | None = None
        self._cov: np.ndarray | None = None

    @abstractmethod
    def _estimate(self, X: np.ndarray) -> np.ndarray:
        """Estimate covariance from an ``(n_obs, n_names)`` array (NaNs filled)."""

    def fit(self, returns: pd.DataFrame, asof=None) -> "CovarianceModel":
        X, names = _fit_window(returns, asof, self.lookback, self.min_obs)
        if X.shape[0] < 2 or X.shape[1] == 0:
            raise ValueError("insufficient data in the fit window")
        cov = self._estimate(X)
        self.names_ = names
        self._cov = _nearest_psd(cov)
        return self

    def cov(self, asof=None) -> np.ndarray:  # noqa: ARG002 - asof kept for API symmetry
        if self._cov is None:
            raise RuntimeError("call .fit(...) before .cov(...)")
        return self._cov

    def cov_df(self, asof=None) -> pd.DataFrame:
        return pd.DataFrame(self.cov(asof), index=self.names_, columns=self.names_)

    # convenience shared by subclasses -------------------------------------
    @staticmethod
    def _sample_cov(X: np.ndarray, ddof: int = 1) -> np.ndarray:
        Xc = X - X.mean(axis=0, keepdims=True)
        n = X.shape[0]
        return (Xc.T @ Xc) / max(n - ddof, 1)


# ----------------------------------------------------------------------------
# Sample covariance
# ----------------------------------------------------------------------------
class SampleCovariance(CovarianceModel):
    """Plain sample covariance (the benchmark everything else must beat)."""

    def _estimate(self, X: np.ndarray) -> np.ndarray:
        return self._sample_cov(X, ddof=1)


# ----------------------------------------------------------------------------
# Ledoit-Wolf shrinkage toward a scaled identity
# ----------------------------------------------------------------------------
class LedoitWolfCov(CovarianceModel):
    """Ledoit & Wolf (2004) shrinkage of the sample covariance toward ``mu * I``.

    The shrinkage intensity is chosen to minimise the expected Frobenius loss
    and is exposed as ``self.shrinkage_`` after fitting.  Uses the maximum-
    likelihood (÷n) sample covariance internally, as the derivation requires.
    """

    def _estimate(self, X: np.ndarray) -> np.ndarray:
        n, p = X.shape
        Xc = X - X.mean(axis=0, keepdims=True)
        S = (Xc.T @ Xc) / n                      # MLE sample covariance
        mu = np.trace(S) / p                     # <S, I>
        d2 = np.sum((S - mu * np.eye(p)) ** 2) / p
        # b_bar^2: mean dispersion of the per-observation covariance estimates,
        # ||x_k x_k' - S||_F^2 = ||x_k||^4 - 2 x_k' S x_k + ||S||_F^2, vectorised
        sq_norm = (Xc ** 2).sum(axis=1)          # ||x_k||^2 per observation
        quad = ((Xc @ S) * Xc).sum()             # sum_k x_k' S x_k
        normS2 = np.sum(S * S)
        b_bar2 = ((sq_norm ** 2).sum() - 2.0 * quad + n * normS2) / (p * n ** 2)
        b2 = min(b_bar2, d2)                      # 0 <= b2 <= d2
        shrink = 0.0 if d2 == 0 else b2 / d2
        self.shrinkage_ = float(shrink)
        return shrink * mu * np.eye(p) + (1.0 - shrink) * S


# ----------------------------------------------------------------------------
# Oracle Approximating Shrinkage (Chen, Wiesel, Eldar, Hero 2010)
# ----------------------------------------------------------------------------
class OASCov(CovarianceModel):
    """OAS shrinkage toward a scaled identity (closed form).

    Converges faster than Ledoit-Wolf when returns are close to Gaussian.
    Exposes ``self.shrinkage_``.
    """

    def _estimate(self, X: np.ndarray) -> np.ndarray:
        n, p = X.shape
        Xc = X - X.mean(axis=0, keepdims=True)
        S = (Xc.T @ Xc) / n
        mu = np.trace(S) / p
        tr_S2 = np.sum(S * S)                     # trace(S @ S) via elementwise
        tr_S_2 = np.trace(S) ** 2
        num = (1.0 - 2.0 / p) * tr_S2 + tr_S_2
        den = (n + 1.0 - 2.0 / p) * (tr_S2 - tr_S_2 / p)
        shrink = 1.0 if den <= 0 else min(num / den, 1.0)
        self.shrinkage_ = float(shrink)
        return (1.0 - shrink) * S + shrink * mu * np.eye(p)


# ----------------------------------------------------------------------------
# Exponentially weighted covariance (RiskMetrics style)
# ----------------------------------------------------------------------------
class EWMACov(CovarianceModel):
    """Exponentially weighted covariance with a return half-life (in days).

    Weights decay as ``lambda ** age`` with ``lambda = 0.5 ** (1 / halflife)``.
    Returns are treated as zero-mean (RiskMetrics convention for daily risk),
    which avoids spending degrees of freedom on a noisy mean estimate.  When a
    ``lookback`` is set it caps the window; otherwise all data up to ``asof`` is
    used (older observations carry negligible weight anyway).
    """

    def __init__(self, halflife: float = 63, lookback: int | None = None,
                 min_obs: int = 60, demean: bool = False):
        super().__init__(lookback=lookback, min_obs=min_obs)
        self.halflife = float(halflife)
        self.demean = demean

    def _estimate(self, X: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        lam = 0.5 ** (1.0 / self.halflife)
        # newest observation (last row) gets the largest weight
        age = np.arange(n - 1, -1, -1)
        w = lam ** age
        w = w / w.sum()
        Xw = X
        if self.demean:
            wmean = (w[:, None] * X).sum(axis=0, keepdims=True)
            Xw = X - wmean
        return (Xw * w[:, None]).T @ Xw


__all__ = [
    "CovarianceModel",
    "SampleCovariance",
    "LedoitWolfCov",
    "OASCov",
    "EWMACov",
]
