"""Covariance estimators: PSD, shrinkage closed forms, point-in-time slicing."""
import unittest

import numpy as np
import pandas as pd

from quantlib.covariance import (SampleCovariance, LedoitWolfCov, OASCov,
                                  EWMACov)


def _panel(T=400, N=12, seed=0):
    rng = np.random.default_rng(seed)
    # low-rank + idiosyncratic so a population covariance genuinely exists
    B = rng.standard_normal((N, 3))
    f = rng.standard_normal((T, 3)) * 0.01
    eps = rng.standard_normal((T, N)) * 0.005
    R = f @ B.T + eps
    idx = pd.bdate_range("2015-01-01", periods=T)
    return pd.DataFrame(R, index=idx, columns=[f"A{i}" for i in range(N)])


def _is_psd(M, tol=1e-10):
    return np.linalg.eigvalsh((M + M.T) / 2).min() >= -tol


class CovariancePSDTests(unittest.TestCase):
    def setUp(self):
        self.R = _panel()

    def test_all_estimators_are_psd_and_symmetric(self):
        for model in (SampleCovariance(lookback=250), LedoitWolfCov(lookback=250),
                      OASCov(lookback=250), EWMACov(halflife=60, lookback=250)):
            C = model.fit(self.R).cov()
            self.assertTrue(_is_psd(C), f"{model.__class__.__name__} not PSD")
            np.testing.assert_allclose(C, C.T, atol=1e-12)

    def test_sample_matches_numpy(self):
        C = SampleCovariance(lookback=None).fit(self.R).cov()
        np.testing.assert_allclose(C, np.cov(self.R.to_numpy(), rowvar=False),
                                   rtol=1e-10, atol=1e-14)


class ShrinkageTests(unittest.TestCase):
    def setUp(self):
        self.R = _panel(T=60, N=20, seed=3)   # T close to N -> real shrinkage

    def test_shrinkage_intensity_in_unit_interval(self):
        for M in (LedoitWolfCov(lookback=None), OASCov(lookback=None)):
            M.fit(self.R)
            self.assertGreaterEqual(M.shrinkage_, 0.0)
            self.assertLessEqual(M.shrinkage_, 1.0)
            self.assertGreater(M.shrinkage_, 0.0)   # non-trivial at T~N

    def test_ledoit_wolf_matches_brute_force(self):
        """The vectorised b_bar^2 must equal an explicit per-observation loop."""
        X = self.R.to_numpy()
        n, p = X.shape
        Xc = X - X.mean(axis=0, keepdims=True)
        S = (Xc.T @ Xc) / n
        mu = np.trace(S) / p
        d2 = np.sum((S - mu * np.eye(p)) ** 2) / p
        acc = 0.0
        for k in range(n):
            xk = Xc[k][:, None]
            acc += np.sum((xk @ xk.T - S) ** 2)
        b_bar2 = acc / (p * n ** 2)
        b2 = min(b_bar2, d2)
        shrink_ref = b2 / d2
        M = LedoitWolfCov(lookback=None).fit(self.R)
        self.assertAlmostEqual(M.shrinkage_, shrink_ref, places=6)
        C_ref = shrink_ref * mu * np.eye(p) + (1 - shrink_ref) * S
        np.testing.assert_allclose(M.cov(), C_ref, rtol=1e-8, atol=1e-12)

    def test_shrinkage_pulls_toward_scaled_identity(self):
        """Off-diagonals shrink in magnitude vs the sample covariance."""
        S = SampleCovariance(lookback=None).fit(self.R).cov()
        L = LedoitWolfCov(lookback=None).fit(self.R).cov()
        off = ~np.eye(S.shape[0], dtype=bool)
        self.assertLess(np.abs(L[off]).sum(), np.abs(S[off]).sum())


class EWMATests(unittest.TestCase):
    def test_recent_observation_dominates(self):
        R = _panel(T=300, N=6, seed=1)
        m = EWMACov(halflife=20, lookback=None)
        # a spike in the last row should move the covariance more than an equal
        # spike far in the past
        base = m.fit(R).cov()
        R_recent = R.copy(); R_recent.iloc[-1] *= 5
        R_old = R.copy(); R_old.iloc[0] *= 5
        d_recent = np.abs(m.fit(R_recent).cov() - base).sum()
        d_old = np.abs(m.fit(R_old).cov() - base).sum()
        self.assertGreater(d_recent, d_old)


class PointInTimeTests(unittest.TestCase):
    def test_fit_ignores_data_after_asof(self):
        R = _panel(T=300, N=8, seed=2)
        asof = R.index[150]
        C_full = SampleCovariance(lookback=100).fit(R, asof=asof).cov()
        C_trunc = SampleCovariance(lookback=100).fit(R.loc[:asof], asof=asof).cov()
        np.testing.assert_allclose(C_full, C_trunc, rtol=1e-12, atol=1e-14)


if __name__ == "__main__":
    unittest.main()
