"""Shadow prices — the marginal expected-return cost of portfolio constraints.

A single-period mean-variance program

    maximize   alpha' x - (gamma/2) x' Sigma x
    subject to constraints (dollar-neutral, factor/sector neutrality,
               gross-leverage, turnover budget, position bounds)

is solved with cvxpy.  For each constraint we read the optimal **dual value**,
which by the envelope theorem equals the marginal change in the optimal
objective per unit relaxation of that constraint's right-hand side — i.e. the
*shadow price*: the expected-return cost of imposing it.  Because the objective
is an annualized expected active return, duals come out in **annualized return
units** (report in bps/yr).

Two rigor artifacts back the numbers:

* :func:`finite_diff_dual` re-solves at ``rhs ± eps`` and compares the numerical
  slope of the optimal objective to the reported dual — they must match.
* :func:`neutrality_frontier` sweeps a factor-neutrality band and traces the
  ex-ante objective / information ratio; the dual is the local slope of that
  frontier at the strict-neutral point.

Duals are only meaningful at the optimum and for *active* (binding)
constraints; a slack inequality carries a ~zero dual, which is itself the
finding ("this constraint costs nothing here").

Alpha convention (:func:`grinold_alpha`): Grinold's rule
``alpha_i = IC * z_i * sigma_i`` turns a cross-sectional score ``z`` into an
annualized expected active return using each name's annualized vol ``sigma_i``
and an assumed information coefficient ``IC``.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

TRADING_DAYS = 252


# ---------------------------------------------------------------------------
# Alpha from a score (Grinold)
# ---------------------------------------------------------------------------
def grinold_alpha(score: pd.Series, sigma_ann: pd.Series, ic: float = 0.05) -> pd.Series:
    """Annualized expected active return from a cross-sectional score.

    ``alpha_i = IC * z_i * sigma_i`` where ``z`` is the standardized score and
    ``sigma_i`` the annualized specific/total vol of name ``i``.
    """
    common = score.dropna().index.intersection(sigma_ann.dropna().index)
    z = score.loc[common]
    z = (z - z.mean()) / (z.std(ddof=0) + 1e-12)
    return ic * z * sigma_ann.loc[common]


# ---------------------------------------------------------------------------
# Constrained mean-variance solve with duals
# ---------------------------------------------------------------------------
@dataclass
class MVSolution:
    weights: pd.Series
    objective: float
    status: str
    duals: dict = field(default_factory=dict)          # constraint -> shadow price (ann. return / unit RHS)
    binding: dict = field(default_factory=dict)         # constraint -> bool (active at optimum)
    exposures: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    ex_ante_vol: float = np.nan                         # annualized
    ex_ante_ir: float = np.nan                          # alpha'x / vol

    @property
    def duals_bps(self) -> dict:
        return {k: v * 1e4 for k, v in self.duals.items()}


def solve_constrained_mv(
    alpha: pd.Series,
    Sigma: pd.DataFrame | np.ndarray,
    exposures: pd.DataFrame,
    *,
    gamma: float = 10.0,
    gross_max: float = 2.0,
    wmax: float = 0.05,
    neutral_factors=(),
    factor_bands: dict | None = None,
    dollar_neutral: bool = True,
    turnover_budget: float | None = None,
    w_prev: pd.Series | None = None,
    solver: str | None = None,
) -> MVSolution:
    """Solve the MV program and return weights + per-constraint shadow prices.

    Parameters
    ----------
    alpha : annualized expected active return per name.
    Sigma : annualized covariance (names x names).  DataFrame or ndarray aligned
        to ``alpha.index``.
    exposures : factor exposures (names x factors) for the neutrality constraints.
    gamma : risk-aversion on the (annualized) variance term.
    gross_max, wmax : gross-leverage cap and per-name position bound.
    neutral_factors : factors constrained to (near-)neutral via ``|B_f' x| <= band``.
    factor_bands : optional per-factor band (default 0 = strict equality, which
        yields a clean scalar dual).
    turnover_budget, w_prev : optional L1 turnover budget vs a prior book.
    """
    import cvxpy as cp

    names = list(alpha.dropna().index)
    if isinstance(Sigma, pd.DataFrame):
        names = [n for n in names if n in Sigma.index]
        S = Sigma.loc[names, names].to_numpy(dtype=float)
    else:
        S = np.asarray(Sigma, dtype=float)
    a = alpha.loc[names].to_numpy(dtype=float)
    B = exposures.reindex(index=names)
    factor_bands = factor_bands or {}

    n = len(names)
    x = cp.Variable(n)
    S = 0.5 * (S + S.T)
    obj = a @ x - 0.5 * gamma * cp.quad_form(x, cp.psd_wrap(S))

    cons: dict[str, object] = {}
    if dollar_neutral:
        cons["dollar_neutral"] = cp.sum(x) == 0
    cons["gross_leverage"] = cp.norm1(x) <= gross_max
    cons["position_bound"] = cp.abs(x) <= wmax
    for f in neutral_factors:
        if f not in B.columns:
            continue
        bexp = B[f].fillna(0.0).to_numpy(dtype=float)
        band = float(factor_bands.get(f, 0.0))
        if band <= 0:
            cons[f"neutral::{f}"] = bexp @ x == 0
        else:
            cons[f"neutral::{f}"] = cp.abs(bexp @ x) <= band
    if turnover_budget is not None and w_prev is not None:
        wp = w_prev.reindex(names).fillna(0.0).to_numpy(dtype=float)
        cons["turnover"] = cp.norm1(x - wp) <= turnover_budget

    prob = cp.Problem(cp.Maximize(obj), list(cons.values()))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        prob.solve(solver=solver or cp.OSQP, eps_abs=1e-8, eps_rel=1e-8,
                   max_iter=40000)

    if x.value is None:
        return MVSolution(pd.Series(0.0, index=names), np.nan, prob.status or "failed")

    w = pd.Series(x.value, index=names)
    w[w.abs() < 1e-9] = 0.0

    duals, binding = {}, {}
    for cname, con in cons.items():
        dv = con.dual_value
        if dv is None:
            duals[cname], binding[cname] = np.nan, False
            continue
        if cname == "position_bound":
            # vector dual: aggregate magnitude + how many names bind
            dv = np.asarray(dv).ravel()
            duals[cname] = float(np.sum(np.abs(dv)))
            binding[cname] = int(np.sum(np.abs(dv) > 1e-8))
        else:
            duals[cname] = float(np.abs(dv))
            binding[cname] = bool(abs(float(np.atleast_1d(dv).ravel()[0])) > 1e-8)

    exp_ser = pd.Series(B.fillna(0.0).to_numpy().T @ w.to_numpy(), index=B.columns)
    var = float(w.to_numpy() @ S @ w.to_numpy())
    vol = float(np.sqrt(max(var, 0.0)))
    ir = float(a @ w.to_numpy() / vol) if vol > 1e-12 else np.nan
    return MVSolution(w, float(prob.value), prob.status, duals, binding,
                      exp_ser, vol, ir)


# ---------------------------------------------------------------------------
# Finite-difference validation of a dual
# ---------------------------------------------------------------------------
def finite_diff_dual(solve_fn, base_rhs: float, eps: float = 1e-4) -> float:
    """Central-difference slope of the optimal objective wrt a constraint RHS.

    ``solve_fn(rhs) -> objective``.  Should match the reported dual for an
    active constraint (sign aside).
    """
    hi = solve_fn(base_rhs + eps)
    lo = solve_fn(base_rhs - eps)
    return (hi - lo) / (2 * eps)


# ---------------------------------------------------------------------------
# Neutrality frontier: sweep a factor band, trace objective / IR
# ---------------------------------------------------------------------------
def neutrality_frontier(
    alpha: pd.Series,
    Sigma,
    exposures: pd.DataFrame,
    factor: str,
    bands,
    *,
    always_neutral=(),
    **kw,
) -> pd.DataFrame:
    """Relax ``factor``'s neutrality band over ``bands`` and record the frontier.

    Other factors in ``always_neutral`` stay strictly neutral throughout.  The
    local slope of ``objective`` vs ``band`` at ``band=0`` equals the factor's
    shadow price.
    """
    rows = []
    for b in bands:
        neutral = tuple(dict.fromkeys((*always_neutral, factor)))
        sol = solve_constrained_mv(
            alpha, Sigma, exposures, neutral_factors=neutral,
            factor_bands={factor: b}, **kw)
        rows.append({
            "band": b, "objective": sol.objective, "ex_ante_ir": sol.ex_ante_ir,
            "ex_ante_vol": sol.ex_ante_vol,
            f"exposure_{factor}": sol.exposures.get(factor, np.nan),
        })
    return pd.DataFrame(rows).set_index("band")


__all__ = [
    "grinold_alpha", "MVSolution", "solve_constrained_mv",
    "finite_diff_dual", "neutrality_frontier",
]
