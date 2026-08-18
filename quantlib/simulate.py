"""Linear-quadratic simulation lab: multi-period (DP) vs single-period trading.

Model (discrete time, Garleanu-Pedersen 2013 structure)
-------------------------------------------------------
  factors : f_{t+1} = (I - Phi) f_t + psi_t,   psi ~ N(0, S_psi)
  returns : r_{t+1} = B f_t + u_{t+1},         u   ~ N(0, Sigma) (diagonal)
  cost    : TC(dx)  = (lam/2) dx' Sigma dx     (quadratic, risk-proportional)
  objective: max E sum_t (1-rho)^t [ x_t' B f_t - (gamma/2) x_t' Sigma x_t
                                     - (lam/2) dx_t' Sigma dx_t ]

Because the problem is linear-quadratic, the optimal policy is linear,
  x_t = P x_{t-1} + Q f_t,
and *every* policy we study is linear (or piecewise so), which allows:

  solve_dp        : the true optimum by Riccati-style value iteration (this is
                    the "DP algorithm" — no closed-form formulas trusted)
  solve_mpc       : T-step deterministic look-ahead, first step executed
                    (certainty equivalence holds in LQ, so MPC -> DP as T grows;
                    that convergence is itself the validation of solve_dp)
  policy_myopic   : repeated single-period optimization WITH cost penalty
  policy_markowitz: repeated single-period optimization, cost-blind
  analytic_ce     : exact stationary certainty-equivalent of any linear policy
                    via Lyapunov equations — no Monte-Carlo noise
  simulate_paths  : Monte-Carlo runs (for Sharpe, CIs, and path illustrations)
"""
from __future__ import annotations

import warnings
warnings.filterwarnings("ignore")

import numpy as np


# ----------------------------------------------------------------------------
# Calibration
# ----------------------------------------------------------------------------
def make_calibration(n_assets: int = 15, seed: int = 42,
                     hl_fast_d: float = 5.0, hl_slow_d: float = 30.0,
                     sigma_d: float = 0.015, alpha_scale: float = 0.05,
                     gamma: float = 10.0, cost_mult: float = 5.0,
                     rho: float = 0.0) -> dict:
    """Two-factor daily model: one fast, one slow alpha factor.

    cost_mult = lam / gamma controls trading friction; hl_*_d are factor
    half-lives in days; alpha_scale sets per-asset alpha vol as a fraction of
    asset vol (0.05 => per-asset annualized appraisal ratio ~ 0.8).
    """
    rng = np.random.default_rng(seed)
    n, K = n_assets, 2
    phi = np.array([1 - np.exp(-np.log(2) / hl_fast_d),
                    1 - np.exp(-np.log(2) / hl_slow_d)])
    # factor innovations chosen so each factor has unit stationary variance
    s_psi = np.sqrt(1 - (1 - phi) ** 2)
    sigma = np.full(n, sigma_d)
    B = rng.normal(0, 1, size=(n, K))
    B = B / np.abs(B).mean(axis=0, keepdims=True)      # normalise loadings
    B = B * (alpha_scale * sigma[:, None] / np.sqrt(K))
    return {
        "n": n, "K": K, "B": B, "Phi": np.diag(phi), "s_psi": s_psi,
        "Sigma": np.diag(sigma ** 2), "sigma": sigma,
        "gamma": gamma, "lam": cost_mult * gamma, "rho": rho,
        "hl_fast_d": hl_fast_d, "hl_slow_d": hl_slow_d,
    }


# ----------------------------------------------------------------------------
# Policies (all linear: x_t = P x_{t-1} + Q f_t)
# ----------------------------------------------------------------------------
def policy_markowitz(cal) -> tuple[np.ndarray, np.ndarray]:
    """Cost-blind repeated single-period optimum."""
    n = cal["n"]
    Q = np.linalg.solve(cal["gamma"] * cal["Sigma"], cal["B"])
    return np.zeros((n, n)), Q


def policy_myopic(cal) -> tuple[np.ndarray, np.ndarray]:
    """Cost-aware repeated single-period optimum:
       max_x x'Bf - (g/2)x'S x - (l/2)(x-x_prev)'S(x-x_prev)."""
    g, l, S, B, n = cal["gamma"], cal["lam"], cal["Sigma"], cal["B"], cal["n"]
    M = (g + l) * S
    P = np.linalg.solve(M, l * S)          # = l/(g+l) * I
    Q = np.linalg.solve(M, B)
    return P, Q


def solve_dp(cal, tol: float = 1e-12, max_iter: int = 100000) -> dict:
    """True multi-period optimum by value iteration on the LQ Bellman equation.

    Ansatz V(x_prev, f) = -1/2 x'Axx x + x'Axf f + (f-only terms).  Iterate the
    Bellman map on (Axx, Axf) to convergence; the greedy policy is
       x = M^{-1} [ lam*S x_prev + (B + (1-rho) Axf (I-Phi)) f ],
       M = (gamma+lam) S + (1-rho) Axx.
    """
    g, l, S = cal["gamma"], cal["lam"], cal["Sigma"]
    B, Phi, rho = cal["B"], cal["Phi"], cal["rho"]
    n, K = cal["n"], cal["K"]
    d = 1.0 - rho
    IPhi = np.eye(K) - Phi

    Axx = np.zeros((n, n))
    Axf = np.zeros((n, K))
    for it in range(max_iter):
        M = (g + l) * S + d * Axx
        P = np.linalg.solve(M, l * S)
        Q = np.linalg.solve(M, B + d * Axf @ IPhi)
        # plug x* = P x_prev + Q f back into the Bellman objective and read off
        # the quadratic (x_prev,x_prev) and cross (x_prev,f) coefficients
        Axx_new = (g * P.T @ S @ P + l * (P - np.eye(n)).T @ S @ (P - np.eye(n))
                   + d * P.T @ Axx @ P)
        Axf_new = (P.T @ B + d * P.T @ Axf @ IPhi
                   - g * P.T @ S @ Q - l * (P - np.eye(n)).T @ S @ Q
                   - d * P.T @ Axx @ Q)
        err = max(np.abs(Axx_new - Axx).max(), np.abs(Axf_new - Axf).max())
        Axx, Axf = Axx_new, Axf_new
        if err < tol:
            break
    M = (g + l) * S + d * Axx
    P = np.linalg.solve(M, l * S)
    Q = np.linalg.solve(M, B + d * Axf @ IPhi)
    return {"P": P, "Q": Q, "Axx": Axx, "Axf": Axf, "iters": it + 1, "err": err}


def solve_mpc(cal, T: int) -> tuple[np.ndarray, np.ndarray]:
    """T-step deterministic look-ahead (terminal value 0), execute step one.

    The T-step problem is an unconstrained quadratic in the stacked positions,
    so the first-step decision is linear in (x_prev, f); the policy matrices
    are extracted by solving the block-tridiagonal system for basis inputs.
    T=1 reproduces policy_myopic; T -> infinity converges to solve_dp
    (certainty equivalence holds in LQ problems).
    """
    g, l, S = cal["gamma"], cal["lam"], cal["Sigma"]
    B, Phi = cal["B"], cal["Phi"]
    n, K = cal["n"], cal["K"]
    IPhi = np.eye(K) - Phi

    # Hessian H (block tri-diagonal, T*n x T*n) of the negative objective
    H = np.zeros((T * n, T * n))
    for t in range(T):
        blk = (g + l) * S + (l * S if t < T - 1 else 0)
        H[t * n:(t + 1) * n, t * n:(t + 1) * n] = blk
        if t < T - 1:
            H[t * n:(t + 1) * n, (t + 1) * n:(t + 2) * n] = -l * S
            H[(t + 1) * n:(t + 2) * n, t * n:(t + 1) * n] = -l * S
    # linear term: b_t = B (I-Phi)^t f  (+ lam*S x_prev at t=0)
    # solve for basis vectors of x_prev and f simultaneously
    rhs = np.zeros((T * n, n + K))
    rhs[:n, :n] = l * S                                    # x_prev columns
    Ft = np.eye(K)
    for t in range(T):
        rhs[t * n:(t + 1) * n, n:] = B @ Ft                # f columns
        Ft = IPhi @ Ft
    sol = np.linalg.solve(H, rhs)
    P = sol[:n, :n]
    Q = sol[:n, n:]
    return P, Q


# ----------------------------------------------------------------------------
# Exact stationary certainty-equivalent of a linear policy (Lyapunov)
# ----------------------------------------------------------------------------
def analytic_ce(cal, P: np.ndarray, Q: np.ndarray, ann: int = 252) -> dict:
    """Stationary E[ x'Bf - (g/2)x'Sx - (l/2)dx'S dx ], annualized.

    State s_t = (x_{t-1}, f_t) follows s_{t+1} = A s_t + noise with
      x_t = [P Q] s_t,  f_{t+1} = (I-Phi) f_t + psi.
    Solve the discrete Lyapunov equation for the stationary covariance of s,
    then read every objective term off it.  Exact — no Monte-Carlo noise.
    """
    g, l, S = cal["gamma"], cal["lam"], cal["Sigma"]
    B, Phi, s_psi = cal["B"], cal["Phi"], cal["s_psi"]
    n, K = cal["n"], cal["K"]
    IPhi = np.eye(K) - Phi

    # s_t = (x_{t-1}, f_t);  s_{t+1} = (x_t, f_{t+1}) with
    #   x_t = P x_{t-1} + Q f_t,   f_{t+1} = (I-Phi) f_t + psi_t
    A = np.zeros((n + K, n + K))
    A[:n, :n] = P
    A[:n, n:] = Q
    A[n:, n:] = IPhi
    Cn = np.zeros((n + K, n + K))
    Cn[n:, n:] = np.diag(s_psi ** 2)

    # solve X = A X A' + Cn by iteration (doubling)
    X = Cn.copy()
    Ak = A.copy()
    for _ in range(200):
        X_new = X + Ak @ X @ Ak.T
        Ak = Ak @ Ak
        if np.abs(Ak).max() < 1e-16:
            X = X_new
            break
        X = X_new
    Sxx_prev = X[:n, :n]          # E[x_{t-1} x_{t-1}']
    Sxf = X[:n, n:]               # E[x_{t-1} f_t']
    Sff = X[n:, n:]               # E[f f']

    PQ = np.hstack([P, Q])
    Sx = PQ @ X @ PQ.T            # E[x_t x_t']
    Ex_f = P @ Sxf + Q @ Sff      # E[x_t f_t']
    Ex_xprev = P @ Sxx_prev + Q @ Sxf.T   # E[x_t x_{t-1}']

    alpha_term = np.trace(B.T @ Ex_f)
    risk_term = 0.5 * g * np.trace(S @ Sx)
    Sdx = Sx - Ex_xprev - Ex_xprev.T + Sxx_prev
    cost_term = 0.5 * l * np.trace(S @ Sdx)
    ce = alpha_term - risk_term - cost_term
    gross_var = np.trace(S @ Sx)  # E[x'Sigma x]: idiosyncratic P&L variance
    return {"ce": ce * ann, "alpha": alpha_term * ann,
            "risk": risk_term * ann, "cost": cost_term * ann,
            "avg_gross": float(np.sqrt(np.trace(Sx))),
            "pnl_vol_ann": float(np.sqrt(gross_var * ann))}


# ----------------------------------------------------------------------------
# Monte-Carlo simulation of linear (or callable) policies
# ----------------------------------------------------------------------------
def simulate_paths(cal, policies: dict, n_paths: int = 500,
                   n_steps: int = 1260, seed: int = 0, ann: int = 252) -> dict:
    """Run all policies on identical simulated paths.

    policies: {name: (P, Q)} for linear policies, or {name: callable}
              signature fn(t, x_prev, f) -> x  (paths stacked on axis 0).
    Returns {name: {"ce","gross_sharpe","net_sharpe","turnover", ...}}.
    """
    rng = np.random.default_rng(seed)
    n, K = cal["n"], cal["K"]
    B, Phi, s_psi = cal["B"], cal["Phi"], cal["s_psi"]
    sigma, g, l, S = cal["sigma"], cal["gamma"], cal["lam"], cal["Sigma"]
    IPhi = np.eye(K) - Phi

    f = rng.normal(0, 1, size=(n_paths, K))          # stationary start
    xs = {name: np.zeros((n_paths, n)) for name in policies}
    pnl = {name: np.zeros((n_paths, n_steps)) for name in policies}
    cost = {name: np.zeros((n_paths, n_steps)) for name in policies}
    util = {name: np.zeros(n_paths) for name in policies}
    turn = {name: np.zeros(n_paths) for name in policies}

    for t in range(n_steps):
        alpha = f @ B.T                              # (paths, n)
        u = rng.normal(0, 1, size=(n_paths, n)) * sigma
        r = alpha + u                                # r_{t+1}
        for name, pol in policies.items():
            x_prev = xs[name]
            if callable(pol):
                x = pol(t, x_prev, f)
            else:
                P, Q = pol
                x = x_prev @ P.T + f @ Q.T
            dx = x - x_prev
            c = 0.5 * l * np.einsum("pi,ij,pj->p", dx, S, dx)
            risk = 0.5 * g * np.einsum("pi,ij,pj->p", x, S, x)
            gp = np.einsum("pi,pi->p", x, r)
            pnl[name][:, t] = gp
            cost[name][:, t] = c
            util[name] += gp - risk - c
            turn[name] += 0.5 * np.abs(dx).sum(axis=1)
            xs[name] = x
        f = f @ IPhi.T + rng.normal(0, 1, size=(n_paths, K)) * s_psi

    years = n_steps / ann
    out = {}
    for name in policies:
        net = pnl[name] - cost[name]
        mu_g = pnl[name].mean(axis=1) * ann
        sd_g = pnl[name].std(axis=1, ddof=1) * np.sqrt(ann)
        mu_n = net.mean(axis=1) * ann
        sd_n = net.std(axis=1, ddof=1) * np.sqrt(ann)
        ce = util[name] / years
        out[name] = {
            "ce_mean": float(ce.mean()),
            "ce_se": float(ce.std(ddof=1) / np.sqrt(n_paths)),
            "gross_sharpe": float((mu_g / sd_g).mean()),
            "net_sharpe": float((mu_n / sd_n).mean()),
            "net_sharpe_se": float((mu_n / sd_n).std(ddof=1) / np.sqrt(n_paths)),
            "ann_turnover": float(turn[name].mean() / years),
        }
    return out


def policy_fixed_freq(cal, step: int):
    """Cost-blind Markowitz executed every `step` days (else hold)."""
    _, Q = policy_markowitz(cal)

    def fn(t, x_prev, f):
        if t % step == 0:
            return f @ Q.T
        return x_prev
    return fn
