"""Shadow prices: duals equal finite-difference slopes; slack -> zero price."""
import unittest

import numpy as np
import pandas as pd

from quantlib.shadow import (grinold_alpha, solve_constrained_mv,
                             neutrality_frontier)


def _synthetic(n=40, kf=3, seed=0):
    rng = np.random.default_rng(seed)
    names = [f"N{i}" for i in range(n)]
    facs = [f"f{j}" for j in range(kf)]
    B = pd.DataFrame(rng.standard_normal((n, kf)), index=names, columns=facs)
    Bm = B.to_numpy()
    F = np.diag(np.linspace(0.04, 0.01, kf))
    spec = np.diag(rng.uniform(0.02, 0.08, n))
    Sigma = pd.DataFrame(Bm @ F @ Bm.T + spec, index=names, columns=names)
    sig = pd.Series(np.sqrt(np.diag(Sigma.to_numpy())), index=names)
    alpha = grinold_alpha(pd.Series(rng.standard_normal(n), index=names), sig, ic=0.08)
    return alpha, Sigma, B, names


class GrinoldAlphaTests(unittest.TestCase):
    def test_alpha_is_zero_mean_and_scales_with_vol(self):
        names = [f"N{i}" for i in range(10)]
        z = pd.Series(np.arange(10.0), index=names)
        sig = pd.Series(0.3, index=names)
        a = grinold_alpha(z, sig, ic=0.05)
        self.assertAlmostEqual(float(a.mean()), 0.0, places=12)
        # double the vol -> double the alpha for the same score
        a2 = grinold_alpha(z, sig * 2, ic=0.05)
        np.testing.assert_allclose(a2.to_numpy(), 2 * a.to_numpy(), rtol=1e-10)


class DualValidationTests(unittest.TestCase):
    def setUp(self):
        self.alpha, self.Sigma, self.B, self.names = _synthetic()
        self.kw = dict(gamma=8.0, gross_max=2.0, wmax=0.08)

    def test_factor_neutrality_dual_matches_finite_difference(self):
        import cvxpy as cp
        sol = solve_constrained_mv(self.alpha, self.Sigma, self.B,
                                   neutral_factors=["f0"], **self.kw)
        self.assertEqual(sol.status, "optimal")
        names = self.names
        S = self.Sigma.loc[names, names].to_numpy()
        a = self.alpha.reindex(names).to_numpy()

        def obj_at(rhs):
            x = cp.Variable(len(names))
            o = a @ x - 0.5 * 8.0 * cp.quad_form(x, cp.psd_wrap(0.5 * (S + S.T)))
            c = [cp.sum(x) == 0, cp.norm1(x) <= 2.0, cp.abs(x) <= 0.08,
                 self.B["f0"].to_numpy() @ x == rhs]
            p = cp.Problem(cp.Maximize(o), c)
            p.solve(solver=cp.OSQP, eps_abs=1e-9, eps_rel=1e-9, max_iter=80000)
            return p.value

        eps = 1e-4
        fd = (obj_at(eps) - obj_at(-eps)) / (2 * eps)
        self.assertAlmostEqual(abs(fd), sol.duals["neutral::f0"], places=6)

    def test_slack_constraint_has_zero_shadow_price(self):
        # a very loose gross cap cannot bind -> ~zero dual
        sol = solve_constrained_mv(self.alpha, self.Sigma, self.B,
                                   neutral_factors=["f0"], gamma=8.0,
                                   gross_max=50.0, wmax=0.08)
        self.assertLess(sol.duals["gross_leverage"], 1e-6)
        self.assertFalse(sol.binding["gross_leverage"])


class FrontierTests(unittest.TestCase):
    def test_relaxing_neutrality_never_lowers_the_objective(self):
        alpha, Sigma, B, _ = _synthetic(seed=5)
        fr = neutrality_frontier(alpha, Sigma, B, "f1",
                                 [0.0, 0.05, 0.1, 0.2, 0.4],
                                 gamma=8.0, gross_max=2.0, wmax=0.1)
        obj = fr["objective"].to_numpy()
        self.assertTrue(np.all(np.diff(obj) >= -1e-8))   # monotone non-decreasing


if __name__ == "__main__":
    unittest.main()
