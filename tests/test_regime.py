"""Gaussian HMM: parameter recovery, Viterbi accuracy, and a *causal* filter."""
import unittest

import numpy as np
import pandas as pd

from quantlib.regime import GaussianHMM, RegimeModel, market_features


def _sample_hmm(T=2500, seed=42):
    rng = np.random.default_rng(seed)
    A = np.array([[0.97, 0.03], [0.10, 0.90]])
    means = np.array([[0.0, 0.5], [0.0, 3.0]])          # state 1 = high feature-1
    covs = np.array([[[1.0, 0.0], [0.0, 0.2]], [[4.0, 0.0], [0.0, 1.0]]])
    states = np.empty(T, dtype=int); states[0] = 0
    for t in range(1, T):
        states[t] = rng.choice(2, p=A[states[t - 1]])
    X = np.array([rng.multivariate_normal(means[s], covs[s]) for s in states])
    return X, states, A, means


class GaussianHMMTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.states, cls.A, cls.means = _sample_hmm()
        cls.hmm = GaussianHMM(n_states=2, n_restarts=6, random_state=1).fit(cls.X)
        cls.order = np.argsort(cls.hmm.means_[:, 1])     # ascending on feature 1

    def test_recovers_emission_means(self):
        rec = self.hmm.means_[self.order]
        np.testing.assert_allclose(rec, self.means, atol=0.25)

    def test_recovers_transition_matrix(self):
        rec = self.hmm.transmat_[np.ix_(self.order, self.order)]
        np.testing.assert_allclose(rec, self.A, atol=0.05)

    def test_viterbi_is_accurate(self):
        rank = np.argsort(self.order)
        acc = (rank[self.hmm.viterbi(self.X)] == self.states).mean()
        self.assertGreater(acc, 0.9)

    def test_filter_is_causal(self):
        """filter(X)[t] must equal the filter recomputed on X[:t+1] — no future."""
        filt = self.hmm.filter(self.X)
        for t in (50, 500, 1500, 2499):
            ft = self.hmm.filter(self.X[:t + 1])[-1]
            np.testing.assert_allclose(ft, filt[t], atol=1e-9)

    def test_smoothed_uses_the_future(self):
        filt = self.hmm.filter(self.X)
        smooth = self.hmm.predict_proba(self.X)
        self.assertGreater(np.abs(smooth - filt).max(), 0.05)

    def test_probabilities_are_normalised(self):
        for P in (self.hmm.filter(self.X), self.hmm.predict_proba(self.X)):
            np.testing.assert_allclose(P.sum(axis=1), 1.0, atol=1e-8)
            self.assertTrue((P >= -1e-9).all())


class RegimeModelTests(unittest.TestCase):
    def test_states_ordered_by_vol_and_labels(self):
        rng = np.random.default_rng(0)
        idx = pd.bdate_range("2015-01-01", periods=1500)
        # two-regime synthetic feature panel: calm (low vol) vs stress (high vol)
        hi = rng.random(1500) < 0.25
        vol = np.where(hi, 0.30, 0.10) + rng.normal(0, 0.01, 1500)
        ret = rng.normal(0, np.where(hi, 0.02, 0.006))
        feats = pd.DataFrame({"ret": ret, "vol": vol}, index=idx)
        rm = RegimeModel(n_states=2, vol_feature="vol", n_restarts=6).fit(feats)
        self.assertEqual(rm.labels(), ["calm", "stress"])
        fp = rm.filtered_proba(feats)
        # the highest-vol day should be assigned to 'stress' with high probability
        peak = feats["vol"].idxmax()
        self.assertGreater(fp.loc[peak, "stress"], 0.5)


class MarketFeatureTests(unittest.TestCase):
    def test_features_are_causal_and_finite(self):
        rng = np.random.default_rng(3)
        idx = pd.bdate_range("2015-01-01", periods=300)
        lr = pd.DataFrame(rng.normal(0, 0.01, (300, 20)), index=idx)
        f = market_features(lr, vol_window=21)
        self.assertListEqual(list(f.columns), ["ret", "vol"])
        self.assertTrue(np.isfinite(f.to_numpy()).all())
        # vol at date t uses only the trailing window (drop leading NaNs)
        self.assertEqual(f.index[0], idx[21 - 1])


if __name__ == "__main__":
    unittest.main()
