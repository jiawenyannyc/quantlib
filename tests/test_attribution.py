"""Attribution: exact additivity of sleeves and factor/specific reconciliation.

``factor_attribution`` is duck-typed on a built FactorRiskModel; we feed it a
tiny synthetic model where ``r = B·f + ε`` holds exactly, so factor + specific
must reconcile to the total to machine precision.
"""
import unittest

import numpy as np
import pandas as pd

from quantlib.attribution import (linear_book, additive_sleeves,
                                  factor_attribution)


class LinearBookTests(unittest.TestCase):
    def test_book_is_dollar_neutral_and_unit_gross(self):
        rng = np.random.default_rng(0)
        idx = pd.bdate_range("2019-01-01", periods=20)
        score = pd.DataFrame(rng.standard_normal((20, 8)), index=idx,
                             columns=[f"A{i}" for i in range(8)])
        w = linear_book(score, gross=1.0)
        np.testing.assert_allclose(w.sum(axis=1).to_numpy(), 0.0, atol=1e-12)
        np.testing.assert_allclose(w.abs().sum(axis=1).to_numpy(), 1.0, atol=1e-12)


class AdditiveSleeveTests(unittest.TestCase):
    def test_sleeves_sum_exactly_to_the_combined_book(self):
        rng = np.random.default_rng(1)
        idx = pd.bdate_range("2019-01-01", periods=30)
        names = [f"A{i}" for i in range(10)]
        signals = {s: pd.DataFrame(rng.standard_normal((30, 10)), index=idx,
                                   columns=names) for s in ("mom", "rev", "lowvol")}
        w = pd.Series({"mom": 0.5, "rev": 0.3, "lowvol": 0.2})
        sleeves, book = additive_sleeves(signals, w, gross=1.0)
        recon = sum(sleeves.values())
        err = float((recon - book).abs().max().max())
        self.assertLess(err, 1e-12)


class _FakeExposures:
    def __init__(self, B):
        self._B = B

    def matrix(self, asof):        # constant exposures over time
        return self._B


class _FakeRiskModel:
    """Minimal duck-typed model with r = B·f + ε holding exactly."""
    def __init__(self, B, f, eps):
        self.exposures_ = _FakeExposures(B)
        self.factor_returns_ = f
        self.specific_returns_ = eps
        simple = f.to_numpy() @ B.T.to_numpy() + eps.to_numpy()  # date x name
        simple = pd.DataFrame(simple, index=f.index, columns=B.index)
        self.log_ret = np.log1p(simple)


class FactorReconciliationTests(unittest.TestCase):
    def test_factor_plus_specific_equals_total(self):
        rng = np.random.default_rng(2)
        T, N, K = 40, 12, 3
        idx = pd.bdate_range("2019-01-01", periods=T)
        names = [f"A{i}" for i in range(N)]
        facs = [f"f{j}" for j in range(K)]
        B = pd.DataFrame(rng.standard_normal((N, K)), index=names, columns=facs)
        f = pd.DataFrame(rng.standard_normal((T, K)) * 0.01, index=idx, columns=facs)
        eps = pd.DataFrame(rng.standard_normal((T, N)) * 0.003, index=idx, columns=names)
        rm = _FakeRiskModel(B, f, eps)

        # a book rebalanced weekly
        w_idx = idx[::5]
        weights = pd.DataFrame(rng.standard_normal((len(w_idx), N)), index=w_idx,
                               columns=names)
        weights = weights.sub(weights.mean(axis=1), axis=0)
        weights = weights.div(weights.abs().sum(axis=1), axis=0)

        attr = factor_attribution(weights, rm, progress=False)
        resid = attr["residual"].abs().max()
        self.assertLess(resid, 1e-12)
        # total = factor sum + specific, series-wise
        recon = (attr["factor_pnl"].sum(axis=1) + attr["specific_pnl"]
                 - attr["total_pnl"]).abs().max()
        self.assertLess(recon, 1e-12)


if __name__ == "__main__":
    unittest.main()
