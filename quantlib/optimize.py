"""quantlib.optimize — a composable portfolio-optimization layer (L4).

One feasible set, many objectives.  This module generalises the single
mean-variance program in :mod:`quantlib.shadow` into a small grid of

  * **objectives**  — :class:`MeanVariance`, :class:`MinVariance`,
    :class:`MaxSharpe`, :class:`MeanCVaR` (tail-risk); and
  * **constraints** — composable, each self-naming so its shadow price
    (dual) survives to the :class:`Solution`.

The point is that MVO, max-Sharpe and CVaR are *the same feasible set* with a
different objective, and that the practical vocabulary (long-only vs long-short,
dollar-neutral vs beta-target, 130/30, hard-vs-soft factor neutrality, turnover
budgets) is one reusable :class:`ConstraintSet` shared across all of them.

Design contract
---------------
* Convex programs only (LP/QP/SOCP), solved with cvxpy — consistent with the
  rest of the repo, which reserves the "from scratch, no heavy deps" rule for
  *statistical estimation* (``riskmodel``/``regime``), not convex optimisation.
* Every constraint returns **named** cvxpy constraints so ``Solution.duals``
  carries the marginal cost of each one (the shadow-price machinery of P08,
  now available under any objective).
* Reusable by the notebooks (Notes A/B/C) and by ``construction.BookBuilder``;
  ``quantlib.shadow.solve_constrained_mv`` stays as a thin back-compat shim.

Layer: rank 4 (peer of ``shadow``; depends on ``covariance``/``riskmodel`` at
rank 3; consumed by ``construction`` at rank 5).  Registered in
``tests/test_architecture.py::MODULE_LAYERS``.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Protocol, Sequence

import numpy as np
import pandas as pd

TRADING_DAYS_YEAR = 252


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------
@dataclass
class Solution:
    """Optimizer output: weights plus per-constraint shadow prices."""

    weights: pd.Series
    value: float
    status: str
    duals: dict = field(default_factory=dict)      # constraint name -> |dual|
    binding: dict = field(default_factory=dict)     # constraint name -> bool/int
    exposures: pd.Series | None = None              # factor exposures Bᵀw
    vol: float = np.nan                             # ex-ante annualised vol
    ret: float = np.nan                            # aᵀw (expected active return)
    sharpe: float = np.nan                         # ret / vol

    def duals_bps(self) -> dict:
        """Duals expressed in basis points (× 1e4), for reporting."""
        return {k: v * 1e4 for k, v in self.duals.items()}


# ---------------------------------------------------------------------------
# Solve context — shared state handed to objectives and constraints
# ---------------------------------------------------------------------------
@dataclass
class _Ctx:
    """Everything an objective/constraint needs to emit cvxpy expressions."""

    x: object                     # cvxpy Variable (n,)
    names: list                   # asset names aligned to x
    a: np.ndarray                 # expected active return (n,)
    S: np.ndarray | None          # annualised covariance (n, n), PSD-symmetric
    B: pd.DataFrame | None        # factor exposures (n, factors)
    w_prev: pd.Series | None      # prior weights for turnover
    scenarios: np.ndarray | None  # (S, n) return scenarios for CVaR


# ---------------------------------------------------------------------------
# Constraints — composable, self-naming; each .build(ctx) -> {name: cp.Constraint}
# ---------------------------------------------------------------------------
class Constraint(Protocol):
    def build(self, ctx: "_Ctx") -> dict: ...


@dataclass
class DollarNeutral:
    """Long book funds the short book: 1ᵀx = 0."""

    def build(self, ctx):
        import cvxpy as cp
        return {"dollar_neutral": cp.sum(ctx.x) == 0}


@dataclass
class Budget:
    """Fully-invested budget: 1ᵀx = net (default 1 = long-only book)."""

    net: float = 1.0

    def build(self, ctx):
        import cvxpy as cp
        return {"budget": cp.sum(ctx.x) == self.net}


@dataclass
class LongOnly:
    """No shorts: x ≥ 0."""

    def build(self, ctx):
        return {"long_only": ctx.x >= 0}


@dataclass
class GrossCap:
    """Gross-leverage cap: ‖x‖₁ ≤ gross_max."""

    gross_max: float = 2.0

    def build(self, ctx):
        import cvxpy as cp
        return {"gross_leverage": cp.norm1(ctx.x) <= self.gross_max}


@dataclass
class PositionBound:
    """Per-name bound: |xᵢ| ≤ wmax (vector dual aggregated in Solution)."""

    wmax: float = 0.05

    def build(self, ctx):
        import cvxpy as cp
        return {"position_bound": cp.abs(ctx.x) <= self.wmax}


@dataclass
class LongShortSplit:
    """130/30-style split via x = x⁺ − x⁻:  Σx⁺ ≤ long_max, Σx⁻ ≤ short_max.

    Implemented with the positive/negative-part epigraph so gross = long+short
    and net = long−short are both pinned by the accompanying Budget/DollarNeutral
    constraint.  (long_max, short_max) = (1.3, 0.3) is the classic 130/30.
    """

    long_max: float = 1.3
    short_max: float = 0.3

    def build(self, ctx):
        import cvxpy as cp
        n = len(ctx.names)
        xp = cp.Variable(n, nonneg=True)
        xm = cp.Variable(n, nonneg=True)
        return {
            "ls_split::decompose": ctx.x == xp - xm,
            "ls_split::long": cp.sum(xp) <= self.long_max,
            "ls_split::short": cp.sum(xm) <= self.short_max,
        }


@dataclass
class BetaTarget:
    """Portfolio beta target: βᵀx = target (target 0 = market-neutral)."""

    beta: pd.Series
    target: float = 0.0

    def build(self, ctx):
        b = self.beta.reindex(ctx.names).fillna(0.0).to_numpy(dtype=float)
        return {"beta_target": b @ ctx.x == self.target}


@dataclass
class FactorNeutral:
    """Factor neutrality via exposures B:  |B_fᵀx| ≤ band  (band 0 = hard).

    ``band`` may be a scalar (all factors) or a {factor: band} dict.  A hard
    equality yields a clean scalar dual; a band yields the two-sided dual.
    """

    factors: Sequence
    band: float | dict = 0.0

    def _band(self, f):
        return self.band.get(f, 0.0) if isinstance(self.band, dict) else self.band

    def build(self, ctx):
        import cvxpy as cp
        if ctx.B is None:
            raise ValueError("FactorNeutral requires exposures B in solve(...)")
        out = {}
        for f in self.factors:
            if f not in ctx.B.columns:
                continue
            bexp = ctx.B[f].fillna(0.0).to_numpy(dtype=float)
            band = float(self._band(f))
            if band <= 0:
                out[f"neutral::{f}"] = bexp @ ctx.x == 0
            else:
                out[f"neutral::{f}"] = cp.abs(bexp @ ctx.x) <= band
        return out


@dataclass
class Turnover:
    """L1 turnover budget vs a prior book:  ‖x − w_prev‖₁ ≤ budget."""

    budget: float
    w_prev: pd.Series | None = None   # falls back to ctx.w_prev if None

    def build(self, ctx):
        import cvxpy as cp
        wp = self.w_prev if self.w_prev is not None else ctx.w_prev
        if wp is None:
            return {}
        wp = wp.reindex(ctx.names).fillna(0.0).to_numpy(dtype=float)
        return {"turnover": cp.norm1(ctx.x - wp) <= self.budget}


class ConstraintSet(list):
    """An ordered, named collection of constraints. Just a list — compose freely.

    Example
    -------
    >>> cons = ConstraintSet([DollarNeutral(), GrossCap(2.0), PositionBound(0.05),
    ...                       FactorNeutral(["momentum", "value"], band=0.10)])
    """

    def build(self, ctx) -> dict:
        out: dict = {}
        for c in self:
            for name, con in c.build(ctx).items():
                if name in out:
                    raise ValueError(f"duplicate constraint name {name!r}")
                out[name] = con
        return out


# ---------------------------------------------------------------------------
# Objectives — each .build(ctx) -> (cvxpy Maximize/Minimize, aux_constraints)
# ---------------------------------------------------------------------------
class Objective(Protocol):
    prefers_solver: str | None
    def build(self, ctx: "_Ctx"): ...


@dataclass
class MeanVariance:
    """Maximise  aᵀx − ½·γ·xᵀΣx   (the classic risk-aversion form)."""

    gamma: float = 10.0
    prefers_solver: str | None = "OSQP"

    def build(self, ctx):
        import cvxpy as cp
        expr = ctx.a @ ctx.x - 0.5 * self.gamma * cp.quad_form(ctx.x, cp.psd_wrap(ctx.S))
        return cp.Maximize(expr), []


@dataclass
class MinVariance:
    """Minimise xᵀΣx (the γ→∞ / GMV corner; alpha is ignored)."""

    prefers_solver: str | None = "OSQP"

    def build(self, ctx):
        import cvxpy as cp
        return cp.Minimize(cp.quad_form(ctx.x, cp.psd_wrap(ctx.S))), []


@dataclass
class MeanCVaR:
    """Maximise  aᵀx − γ·CVaR_β(loss)  via the Rockafellar–Uryasev epigraph.

    CVaR_β(L) = min_ζ  ζ + 1/((1−β)·S) · Σ_s (L_s − ζ)₊,  with loss L_s = −r_sᵀx
    over the ``scenarios`` matrix (S × n).  Linearised with auxiliaries ζ (scalar)
    and u ≥ 0 (S,) — the whole program is an LP/QP-free LP, solved with ECOS.
    """

    level: float = 0.95          # β — the tail probability (0.95 → worst 5%)
    gamma: float = 10.0          # trade-off weight on tail risk
    prefers_solver: str | None = "CLARABEL"

    def build(self, ctx):
        import cvxpy as cp
        if ctx.scenarios is None:
            raise ValueError("MeanCVaR requires scenarios=(S,n) in solve(...)")
        R = np.asarray(ctx.scenarios, dtype=float)
        S = R.shape[0]
        zeta = cp.Variable()
        u = cp.Variable(S, nonneg=True)
        cvar = zeta + cp.sum(u) / ((1.0 - self.level) * S)
        aux = [u >= -(R @ ctx.x) - zeta]           # u_s ≥ loss_s − ζ
        return cp.Maximize(ctx.a @ ctx.x - self.gamma * cvar), aux


@dataclass
class MaxSharpe:
    """Tangency portfolio: maximise (aᵀx)/√(xᵀΣx).

    Scale-invariant, so solved as the QP  min xᵀΣx  s.t.  aᵀx = 1  plus the
    **homogeneous** constraints (dollar-/beta-neutral, factor-neutral, long-only),
    then rescaled to the target gross of any :class:`GrossCap` in the set (unit
    gross otherwise).  Absolute-scale constraints (position bounds, turnover)
    cannot be honoured by a pure tangency solve and are applied only via the
    final rescale — a warning is raised if they were supplied.  Handled by
    :func:`solve`, so ``build`` is unused.
    """

    target_gross: float | None = None   # overrides the GrossCap if given
    prefers_solver: str | None = "OSQP"

    def build(self, ctx):  # pragma: no cover - solve() special-cases MaxSharpe
        raise NotImplementedError("MaxSharpe is handled directly by solve()")


# ---------------------------------------------------------------------------
# The solver
# ---------------------------------------------------------------------------
_HOMOGENEOUS = (DollarNeutral, LongOnly, BetaTarget, FactorNeutral, LongShortSplit)


def solve(
    alpha: pd.Series,
    objective: Objective,
    constraints: Sequence[Constraint] | ConstraintSet,
    *,
    Sigma: pd.DataFrame | np.ndarray | None = None,
    exposures: pd.DataFrame | None = None,
    scenarios: pd.DataFrame | np.ndarray | None = None,
    w_prev: pd.Series | None = None,
    solver: str | None = None,
    verbose: bool = False,
) -> Solution:
    """Solve (objective, constraints) and return weights + per-constraint duals.

    Parameters
    ----------
    alpha : expected active return per name (annualised); the optimisation
        universe is ``alpha.dropna().index`` intersected with ``Sigma``.
    objective : one of :class:`MeanVariance`, :class:`MinVariance`,
        :class:`MaxSharpe`, :class:`MeanCVaR`.
    constraints : a :class:`ConstraintSet` (or any sequence of constraints).
    Sigma : annualised covariance (names × names); required by all objectives
        except a pure :class:`MeanCVaR` (which uses ``scenarios``).
    exposures : factor exposures (names × factors) for :class:`FactorNeutral`.
    scenarios : (n_scenarios × names) return matrix for :class:`MeanCVaR`.
    w_prev : prior weights for :class:`Turnover`.
    """
    import cvxpy as cp

    names = list(alpha.dropna().index)
    if isinstance(Sigma, pd.DataFrame):
        names = [n for n in names if n in Sigma.index]
        S = Sigma.loc[names, names].to_numpy(dtype=float)
    elif Sigma is not None:
        S = np.asarray(Sigma, dtype=float)
    else:
        S = None
    if S is not None:
        S = 0.5 * (S + S.T)

    a = alpha.loc[names].to_numpy(dtype=float)
    B = exposures.reindex(index=names) if exposures is not None else None
    scen = None
    if scenarios is not None:
        scen = (scenarios.reindex(columns=names).to_numpy(dtype=float)
                if isinstance(scenarios, pd.DataFrame)
                else np.asarray(scenarios, dtype=float))

    n = len(names)
    x = cp.Variable(n)
    ctx = _Ctx(x=x, names=names, a=a, S=S, B=B, w_prev=w_prev, scenarios=scen)

    if isinstance(objective, MaxSharpe):
        return _solve_max_sharpe(objective, ctx, constraints, solver, verbose)

    obj, aux = objective.build(ctx)
    cons = ConstraintSet(constraints).build(ctx)
    prob = cp.Problem(obj, list(cons.values()) + list(aux))
    _run(prob, solver or objective.prefers_solver, verbose)
    return _package(x, prob, cons, ctx)


def _run(prob, solver, verbose):
    import cvxpy as cp
    installed = set(cp.installed_solvers())
    name = (solver or "OSQP").upper()
    if name not in installed:                       # graceful fallback chain
        for alt in ("CLARABEL", "OSQP", "SCS"):
            if alt in installed:
                name = alt
                break
    kwargs = dict(verbose=verbose, solver=getattr(cp, name))
    if name == "OSQP":
        kwargs.update(eps_abs=1e-8, eps_rel=1e-8, max_iter=40000)
    elif name == "CLARABEL":
        kwargs.update(tol_gap_abs=1e-9, tol_gap_rel=1e-9)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        prob.solve(**kwargs)


def _solve_max_sharpe(objective, ctx, constraints, solver, verbose):
    """Tangency solve: min xᵀΣx s.t. aᵀx=1 + homogeneous cons, then rescale."""
    import cvxpy as cp

    cset = ConstraintSet(constraints)
    homog = [c for c in cset if isinstance(c, _HOMOGENEOUS)]
    scale_only = [c for c in cset if not isinstance(c, _HOMOGENEOUS)]
    gross = objective.target_gross
    for c in scale_only:
        if isinstance(c, GrossCap) and gross is None:
            gross = c.gross_max
    dropped = [type(c).__name__ for c in scale_only if not isinstance(c, GrossCap)]
    if dropped:
        warnings.warn(
            f"MaxSharpe is scale-invariant; {dropped} apply only via the final "
            "rescale and may be violated. Solve MeanVariance if they must bind.",
            stacklevel=2,
        )

    cons = ConstraintSet(homog).build(ctx)
    cons["sharpe_normalize"] = ctx.a @ ctx.x == 1.0
    prob = cp.Problem(cp.Minimize(cp.quad_form(ctx.x, cp.psd_wrap(ctx.S))),
                      list(cons.values()))
    _run(prob, solver or objective.prefers_solver, verbose)

    sol = _package(ctx.x, prob, cons, ctx)
    if sol.weights.abs().sum() > 1e-12 and gross is not None:
        sol.weights *= gross / sol.weights.abs().sum()
        sol = _finalize_stats(sol, ctx)
    return sol


def _package(x, prob, cons, ctx) -> Solution:
    if x.value is None:
        return Solution(pd.Series(0.0, index=ctx.names), np.nan,
                        prob.status or "failed")
    w = pd.Series(np.asarray(x.value).ravel(), index=ctx.names)
    w[w.abs() < 1e-9] = 0.0

    duals, binding = {}, {}
    for cname, con in cons.items():
        dv = getattr(con, "dual_value", None)
        if dv is None:
            duals[cname], binding[cname] = np.nan, False
            continue
        if cname == "position_bound":
            dv = np.asarray(dv).ravel()
            duals[cname] = float(np.sum(np.abs(dv)))
            binding[cname] = int(np.sum(np.abs(dv) > 1e-8))
        else:
            duals[cname] = float(np.abs(np.atleast_1d(dv).ravel()[0]))
            binding[cname] = bool(duals[cname] > 1e-8)

    sol = Solution(w, float(prob.value), prob.status, duals, binding)
    return _finalize_stats(sol, ctx)


def _finalize_stats(sol: Solution, ctx: _Ctx) -> Solution:
    w = sol.weights.to_numpy()
    if ctx.B is not None:
        sol.exposures = pd.Series(ctx.B.fillna(0.0).to_numpy().T @ w, index=ctx.B.columns)
    sol.ret = float(ctx.a @ w)
    if ctx.S is not None:
        var = float(w @ ctx.S @ w)
        sol.vol = float(np.sqrt(max(var, 0.0)))
        sol.sharpe = float(sol.ret / sol.vol) if sol.vol > 1e-12 else np.nan
    return sol
