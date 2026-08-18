"""Market-regime detection via a from-scratch Gaussian hidden Markov model.

No hmmlearn / scikit-learn dependency — the EM (Baum-Welch) fit, the
forward-backward smoother, the causal forward *filter*, and Viterbi decoding are
implemented directly in log-space, mirroring this library's from-closed-form
covariance estimators.

The distinction that matters for backtesting is **filtered vs smoothed**
probabilities:

* ``filter`` gives ``P(state_t | observations up to t)`` — causal, safe to
  condition a live decision on.
* ``predict_proba`` gives ``P(state_t | all observations)`` — the smoother uses
  the future and is for *retrospective* plots only.

``RegimeModel`` wraps the HMM: it fits on a feature panel (market return +
realized vol), orders the hidden states by volatility so labels are stable
across refits (calm < normal < stress), and exposes causal filtered
probabilities for point-in-time use.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

_LOG_2PI = np.log(2.0 * np.pi)


# ---------------------------------------------------------------------------
# Gaussian HMM (full-covariance emissions)
# ---------------------------------------------------------------------------
class GaussianHMM:
    """Gaussian-emission HMM fit by Baum-Welch EM with random restarts.

    Parameters
    ----------
    n_states : number of hidden states.
    n_restarts : random initialisations; the highest-log-likelihood fit is kept.
    n_iter, tol : EM iteration cap and log-likelihood convergence tolerance.
    reg_covar : diagonal load added to each state covariance for stability.
    """

    def __init__(self, n_states=3, n_restarts=8, n_iter=200, tol=1e-4,
                 reg_covar=1e-6, random_state=0):
        self.n_states = int(n_states)
        self.n_restarts = int(n_restarts)
        self.n_iter = int(n_iter)
        self.tol = float(tol)
        self.reg_covar = float(reg_covar)
        self.random_state = random_state

    # -- emission log-likelihood: T x K --------------------------------------
    def _log_emission(self, X):
        T, d = X.shape
        logB = np.empty((T, self.n_states))
        for k in range(self.n_states):
            cov = self.covars_[k] + self.reg_covar * np.eye(d)
            logB[:, k] = multivariate_normal.logpdf(X, self.means_[k], cov,
                                                     allow_singular=True)
        return logB

    # -- forward-backward in log-space ---------------------------------------
    def _forward_log(self, logB):
        T = logB.shape[0]
        log_pi = np.log(self.startprob_ + 1e-300)
        log_A = np.log(self.transmat_ + 1e-300)
        la = np.empty((T, self.n_states))
        la[0] = log_pi + logB[0]
        for t in range(1, T):
            la[t] = logB[t] + logsumexp(la[t - 1][:, None] + log_A, axis=0)
        return la

    def _backward_log(self, logB):
        T = logB.shape[0]
        log_A = np.log(self.transmat_ + 1e-300)
        lb = np.zeros((T, self.n_states))
        for t in range(T - 2, -1, -1):
            lb[t] = logsumexp(log_A + (logB[t + 1] + lb[t + 1])[None, :], axis=1)
        return lb

    def _init_params(self, X, rng):
        T, d = X.shape
        # k-means-lite seeding: random distinct observations as means
        idx = rng.choice(T, self.n_states, replace=False)
        self.means_ = X[idx].copy()
        cov = np.cov(X, rowvar=False) + self.reg_covar * np.eye(d)
        self.covars_ = np.array([cov.copy() for _ in range(self.n_states)])
        self.startprob_ = np.full(self.n_states, 1.0 / self.n_states)
        A = rng.uniform(0.05, 1.0, (self.n_states, self.n_states))
        A += np.eye(self.n_states) * self.n_states     # bias toward persistence
        self.transmat_ = A / A.sum(axis=1, keepdims=True)

    def _em_once(self, X, rng):
        self._init_params(X, rng)
        T, d = X.shape
        prev_ll = -np.inf
        for _ in range(self.n_iter):
            logB = self._log_emission(X)
            la = self._forward_log(logB)
            lb = self._backward_log(logB)
            ll = logsumexp(la[-1])
            log_gamma = la + lb
            log_gamma -= logsumexp(log_gamma, axis=1, keepdims=True)
            gamma = np.exp(log_gamma)                       # T x K

            # xi (transition posteriors) summed over t
            log_A = np.log(self.transmat_ + 1e-300)
            xi_sum = np.zeros((self.n_states, self.n_states))
            for t in range(T - 1):
                m = (la[t][:, None] + log_A
                     + (logB[t + 1] + lb[t + 1])[None, :] - ll)
                xi_sum += np.exp(m)

            # M-step
            self.startprob_ = gamma[0] / gamma[0].sum()
            self.transmat_ = xi_sum / xi_sum.sum(axis=1, keepdims=True)
            Nk = gamma.sum(axis=0)
            for k in range(self.n_states):
                w = gamma[:, k]
                mu = (w[:, None] * X).sum(axis=0) / Nk[k]
                Xc = X - mu
                cov = (w[:, None] * Xc).T @ Xc / Nk[k]
                self.means_[k] = mu
                self.covars_[k] = cov + self.reg_covar * np.eye(d)

            if ll - prev_ll < self.tol and prev_ll > -np.inf:
                prev_ll = ll
                break
            prev_ll = ll
        return prev_ll

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        rng = np.random.default_rng(self.random_state)
        best = None
        for _ in range(self.n_restarts):
            try:
                ll = self._em_once(X, rng)
            except np.linalg.LinAlgError:
                continue
            if best is None or ll > best[0]:
                best = (ll, self.startprob_.copy(), self.transmat_.copy(),
                        self.means_.copy(), self.covars_.copy())
        if best is None:
            raise RuntimeError("HMM EM failed on all restarts")
        (self.loglik_, self.startprob_, self.transmat_,
         self.means_, self.covars_) = best
        return self

    # -- inference -----------------------------------------------------------
    def predict_proba(self, X):
        """Smoothed posteriors P(state_t | ALL obs) — non-causal (analysis only)."""
        logB = self._log_emission(np.asarray(X, dtype=float))
        la = self._forward_log(logB)
        lb = self._backward_log(logB)
        lg = la + lb
        lg -= logsumexp(lg, axis=1, keepdims=True)
        return np.exp(lg)

    def filter(self, X):
        """Causal filtered posteriors P(state_t | obs 1..t) — live-safe."""
        logB = self._log_emission(np.asarray(X, dtype=float))
        la = self._forward_log(logB)
        la -= logsumexp(la, axis=1, keepdims=True)
        return np.exp(la)

    def score(self, X):
        logB = self._log_emission(np.asarray(X, dtype=float))
        return float(logsumexp(self._forward_log(logB)[-1]))

    def viterbi(self, X):
        """Most-likely state path (MAP decoding)."""
        logB = self._log_emission(np.asarray(X, dtype=float))
        T = logB.shape[0]
        log_pi = np.log(self.startprob_ + 1e-300)
        log_A = np.log(self.transmat_ + 1e-300)
        delta = np.empty((T, self.n_states))
        psi = np.zeros((T, self.n_states), dtype=int)
        delta[0] = log_pi + logB[0]
        for t in range(1, T):
            m = delta[t - 1][:, None] + log_A
            psi[t] = np.argmax(m, axis=0)
            delta[t] = logB[t] + m[psi[t], np.arange(self.n_states)]
        states = np.empty(T, dtype=int)
        states[-1] = int(np.argmax(delta[-1]))
        for t in range(T - 2, -1, -1):
            states[t] = psi[t + 1, states[t + 1]]
        return states


# ---------------------------------------------------------------------------
# RegimeModel — HMM on market features with stable, vol-ordered labels
# ---------------------------------------------------------------------------
@dataclass
class RegimeModel:
    """Fit a Gaussian HMM on a market-feature panel and expose regimes.

    ``vol_feature`` names the column whose per-state mean orders the labels, so
    state 0 = lowest-vol (calm) … state K-1 = highest-vol (stress).  Labels are
    therefore stable across refits (fixes HMM label-switching).
    """
    n_states: int = 3
    vol_feature: str = "vol"
    n_restarts: int = 10
    random_state: int = 0

    def fit(self, features: pd.DataFrame):
        self.features_ = features.dropna()
        self.columns_ = list(self.features_.columns)
        self._mean = self.features_.mean()
        self._std = self.features_.std(ddof=0).replace(0.0, 1.0)
        Xz = ((self.features_ - self._mean) / self._std).to_numpy()
        self.hmm_ = GaussianHMM(n_states=self.n_states, n_restarts=self.n_restarts,
                                random_state=self.random_state).fit(Xz)
        # order states by the (de-standardised) mean of the vol feature
        vj = self.columns_.index(self.vol_feature)
        vol_mean = self.hmm_.means_[:, vj]
        self.order_ = np.argsort(vol_mean)              # ascending vol
        self.rank_ = np.argsort(self.order_)            # state -> label
        return self

    def _z(self, features: pd.DataFrame):
        f = features[self.columns_]
        return ((f - self._mean) / self._std)

    def _relabel(self, proba):
        return proba[:, self.order_]

    def smoothed_proba(self, features: pd.DataFrame = None) -> pd.DataFrame:
        f = self.features_ if features is None else self._z(features).dropna()
        idx = f.index if features is None else self._z(features).dropna().index
        Xz = f.to_numpy() if features is None else self._z(features).dropna().to_numpy()
        p = self._relabel(self.hmm_.predict_proba(Xz))
        return pd.DataFrame(p, index=idx, columns=self.labels())

    def filtered_proba(self, features: pd.DataFrame = None) -> pd.DataFrame:
        """Causal P(state | obs up to each date) with vol-ordered labels."""
        if features is None:
            Xz, idx = self.features_, self.features_.index
            Xz = ((Xz - self._mean) / self._std).to_numpy()
        else:
            z = self._z(features).dropna()
            Xz, idx = z.to_numpy(), z.index
        p = self._relabel(self.hmm_.filter(Xz))
        return pd.DataFrame(p, index=idx, columns=self.labels())

    def states(self, features: pd.DataFrame = None) -> pd.Series:
        """Viterbi MAP path, relabelled to vol order."""
        if features is None:
            z = (self.features_ - self._mean) / self._std
        else:
            z = self._z(features).dropna()
        raw = self.hmm_.viterbi(z.to_numpy())
        return pd.Series(self.rank_[raw], index=z.index, name="regime")

    def labels(self):
        if self.n_states == 2:
            return ["calm", "stress"]
        if self.n_states == 3:
            return ["calm", "normal", "stress"]
        return [f"state_{i}" for i in range(self.n_states)]


# ---------------------------------------------------------------------------
# Feature construction from a return panel
# ---------------------------------------------------------------------------
def market_features(log_ret: pd.DataFrame, vol_window: int = 21) -> pd.DataFrame:
    """Market return + trailing realized vol from an equal-weight panel proxy.

    Both features are causal (use data up to and including t): the realized vol
    is a trailing window ending at t.  Returns a date-indexed DataFrame with
    columns ``ret`` (market daily return) and ``vol`` (annualized realized vol).
    """
    simple = np.expm1(log_ret)
    mkt = simple.mean(axis=1)                       # equal-weight market proxy
    vol = mkt.rolling(vol_window).std() * np.sqrt(252)
    return pd.DataFrame({"ret": mkt, "vol": vol}).dropna()


__all__ = ["GaussianHMM", "RegimeModel", "market_features"]
