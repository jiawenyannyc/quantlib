"""L4 risk management — an independent, read-only ex-ante risk view.

The house discipline (docs/SYSTEM_DESIGN.md) is that risk is a *consumer* of
positions, never a producer: it can veto but never generate a trade. This module
is that consumer. Given a weight vector and a built factor risk model it renders
one ``RiskReport`` — ex-ante vol, factor exposures, %-variance by factor,
concentration, liquidity-to-unwind, and stress P&L — and checks it against a
committed ``LimitSet``. The same ``LimitSet`` JSON is what ``execution.RiskGate``
reads at trade time, so research risk and execution risk speak from one source of
truth (no drift between "what the backtest thought was safe" and "what the gate
enforces").

Two stress families, both from the P05 factor model:
  * **parametric factor shocks** — move each style factor ±nσ (σ from the factor
    covariance ``F``); the book's P&L is ``x_k · shock_k`` with ``x = wᵀB``. For a
    factor-neutralised book these are ~0 by construction (an honest, checkable
    property, not a bug).
  * **historical replays** — hold *today's* exposures fixed and replay the factor
    returns of a named crisis window (2008, 2011-Aug, 2020-Mar, 2022); the
    cumulative ``Σ_t x·f_t`` is what the current systematic tilt would have lost.

The variance identity is the same one attribution uses:
``var = wᵀΣw = xᵀFx + wᵀΔw`` with ``x = wᵀB`` — so ex-ante vol and the per-factor
%-variance split reconcile exactly and share one code path.

A causal ``DrawdownPolicy`` operationalises P10's finding (de-risking halves
drawdowns at ~no Sharpe cost) as a reusable, pre-committed de-risk schedule.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd

from .metrics import TRADING_DAYS_YEAR


# Named crisis windows for historical replays (inclusive date strings).
DEFAULT_STRESS_EPISODES = {
    "gfc_2008": ("2008-09-01", "2008-11-30"),
    "euro_2011": ("2011-08-01", "2011-10-31"),
    "covid_2020": ("2020-02-19", "2020-03-23"),
    "rates_2022": ("2022-01-01", "2022-10-31"),
}


# ----------------------------------------------------------------------------
# Limits as data (shared with execution.RiskGate via the same JSON schema)
# ----------------------------------------------------------------------------
@dataclass
class LimitSet:
    """Committed risk limits — the single source of truth for research risk
    (:meth:`RiskReport.breaches`) and execution risk (``execution.RiskGate`` reads
    the same JSON). All limits are one-sided ceilings on an absolute quantity;
    ``None`` means "not enforced".

    ``factor_bands`` maps a factor name → max |exposure| (book units of ``xᵀB``).
    """
    name: str = "default"
    gross_max: float | None = 2.0            # Σ|w|
    net_max: float | None = 0.02             # |Σ w|  (near-zero for dollar-neutral)
    name_max: float | None = 0.05            # max |w_i|
    vol_max_annual: float | None = 0.15      # ex-ante annualised vol
    factor_bands: dict = field(default_factory=dict)   # factor → max |exposure|
    liquidity_max_days: float | None = 5.0   # worst-name days-to-liquidate ceiling
    rationale: str = ""

    def to_json(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as fh:
            json.dump(asdict(self), fh, indent=2)

    @classmethod
    def from_json(cls, path: str) -> "LimitSet":
        with open(path) as fh:
            d = json.load(fh)
        d.pop("fingerprint", None)
        return cls(**d)


# ----------------------------------------------------------------------------
# Ex-ante risk report
# ----------------------------------------------------------------------------
@dataclass
class RiskReport:
    """Read-only ex-ante risk snapshot of one weight vector under the factor model.

    Build via :meth:`from_weights`; everything here is derived, nothing here trades.
    """
    asof: pd.Timestamp
    n_names: int
    gross: float
    net: float
    ex_ante_vol_annual: float
    factor_exposures: pd.Series          # x = wᵀB (all factors)
    pct_variance: pd.Series              # per-factor + "specific", sums to 100
    factor_frac: float                   # fraction of variance from factors
    concentration: dict                  # top names, hhi, effective_n
    liquidity: dict                      # per-name + worst days-to-liquidate
    factor_shocks: pd.DataFrame          # style factor × {shock_bps, pnl_bps} at ±nσ
    historical_stress: pd.Series         # episode → cumulative factor P&L (return)

    # ---- construction ----
    @classmethod
    def from_weights(cls, weights: pd.Series, riskmodel, *, asof=None,
                     adv: pd.Series | None = None, gmv: float = 1e7,
                     participation: float = 0.10, shock_sigma: float = 3.0,
                     top_n: int = 10,
                     episodes: dict | None = None) -> "RiskReport":
        """Compute the ex-ante report for ``weights`` under a *built* risk model.

        ``riskmodel`` is a built ``FactorRiskModel``; ``asof`` selects the model
        date (defaults to the last factor-return date). ``adv`` (name → $ ADV) and
        ``gmv`` drive the liquidity profile at ``participation`` of ADV.
        """
        rm = riskmodel
        rm._ensure_built()
        asof = pd.Timestamp(asof) if asof is not None else rm.factor_returns_.index[-1]

        w = weights[weights != 0.0].dropna()
        B = rm.exposures_.matrix(asof)              # public PIT design matrix
        F = rm.factor_cov(asof)
        spec = rm.specific_var(asof)
        names = w.index.intersection(B.index).intersection(spec.index)
        if len(names) < 2:
            raise ValueError(
                f"only {len(names)} of {len(w)} book names have risk-model "
                f"coverage at {asof.date()} — cannot form a risk report")
        wv = w.loc[names].to_numpy()
        Bm = B.loc[names, F.columns].fillna(0.0).to_numpy()
        Fm = F.to_numpy()
        sv = spec.loc[names].to_numpy()

        # --- variance identity: wᵀΣw = xᵀFx + wᵀΔw ---
        x = wv @ Bm                                 # factor exposures
        Fx = Fm @ x
        fac_contrib = x * Fx                        # per-factor variance contribution
        fac_var = float(fac_contrib.sum())
        spec_var = float((wv ** 2 * sv).sum())
        total_var = fac_var + spec_var
        vol_annual = float(np.sqrt(max(total_var, 0.0) * TRADING_DAYS_YEAR))

        exposures = pd.Series(x, index=F.columns)
        if total_var > 0:
            pv = pd.Series(fac_contrib, index=F.columns)
            pv["specific"] = spec_var
            pct = pv / total_var * 100.0
            frac = fac_var / total_var
        else:
            pct = pd.Series(dtype=float)
            frac = float("nan")

        # --- concentration ---
        aw = w.abs().sort_values(ascending=False)
        gross = float(w.abs().sum())
        hhi = float((aw ** 2).sum() / gross ** 2) if gross > 0 else float("nan")
        concentration = {
            "top_names": aw.head(top_n).round(4).to_dict(),
            "hhi": hhi,
            "effective_n": float(1.0 / hhi) if hhi and hhi > 0 else float("nan"),
            "top_name_weight": float(aw.iloc[0]) if len(aw) else 0.0,
        }

        # --- liquidity: days to unwind at `participation` of ADV ---
        liquidity = cls._liquidity_profile(w, adv, gmv, participation)

        # --- stress ---
        shocks = cls._factor_shocks(exposures, F, rm.style_factors, shock_sigma)
        hist = cls._historical_stress(exposures, rm, episodes or DEFAULT_STRESS_EPISODES)

        return cls(
            asof=asof, n_names=int(len(names)), gross=gross,
            net=float(w.sum()), ex_ante_vol_annual=vol_annual,
            factor_exposures=exposures, pct_variance=pct.sort_values(ascending=False),
            factor_frac=frac, concentration=concentration, liquidity=liquidity,
            factor_shocks=shocks, historical_stress=hist)

    # ---- stress helpers ----
    @staticmethod
    def _factor_shocks(exposures: pd.Series, F: pd.DataFrame, style_factors,
                       shock_sigma: float) -> pd.DataFrame:
        """P&L from a ±nσ move in each style factor:  pnl_k = x_k · (nσ_k)."""
        rows = {}
        diag = pd.Series(np.sqrt(np.clip(np.diag(F.to_numpy()), 0, None)),
                         index=F.columns)
        for f in style_factors:
            if f not in exposures.index or f not in diag.index:
                continue
            shock = shock_sigma * float(diag[f])            # daily return shock
            rows[f] = {"shock_bps": shock * 1e4,
                       "pnl_bps": float(exposures[f]) * shock * 1e4}
        df = pd.DataFrame(rows).T
        if not df.empty:
            df = df.reindex(df["pnl_bps"].abs().sort_values(ascending=False).index)
        return df

    @staticmethod
    def _historical_stress(exposures: pd.Series, rm, episodes: dict) -> pd.Series:
        """Cumulative factor P&L of the *current* exposures replayed over each
        crisis window:  Σ_t x·f_t. Windows outside the factor-return history are
        returned as NaN (an honest miss, never a silent zero)."""
        fr = rm.factor_returns_
        cols = [c for c in exposures.index if c in fr.columns]
        x = exposures.reindex(cols).fillna(0.0)
        out = {}
        for name, (start, end) in episodes.items():
            window = fr.loc[(fr.index >= start) & (fr.index <= end), cols]
            if window.empty:
                out[name] = float("nan")
                continue
            window = window.replace([np.inf, -np.inf], np.nan).fillna(0.0)
            daily = window.to_numpy() @ x.to_numpy()
            out[name] = float(np.expm1(np.log1p(pd.Series(daily)).sum()))
        return pd.Series(out)

    @staticmethod
    def _liquidity_profile(w: pd.Series, adv, gmv: float,
                           participation: float) -> dict:
        if adv is None:
            return {"available": False}
        notional = (w.abs() * gmv)
        advp = adv.reindex(w.index).where(lambda s: s > 0)
        days = notional / (participation * advp)            # days to unwind
        days = days.replace([np.inf, -np.inf], np.nan).dropna()
        if days.empty:
            return {"available": False}
        return {
            "available": True,
            "participation": participation,
            "worst_days_to_liquidate": float(days.max()),
            "worst_name": str(days.idxmax()),
            "median_days_to_liquidate": float(days.median()),
            "names_over_1d": int((days > 1.0).sum()),
        }

    # ---- limit checks ----
    @staticmethod
    def _over(value: float, limit: float, rtol: float = 1e-4,
              atol: float = 1e-6) -> bool:
        """True iff ``value`` exceeds ``limit`` beyond numerical tolerance.

        A constraint an optimiser satisfies to ~1e-8 *is* satisfied — a bare 1e-9
        check would flag it as a breach and drown the report in false positives.
        Tolerance is ``atol + rtol·|limit|`` (so gross≤2.0 met to 1e-8 passes, a
        genuine 0.36 vs 0.10 factor breach still fails).
        """
        return value > limit + atol + rtol * abs(limit)

    def breaches(self, limits: LimitSet) -> list[str]:
        """Return a list of human-readable limit breaches (empty = all clear)."""
        b = []
        if limits.gross_max is not None and self._over(self.gross, limits.gross_max):
            b.append(f"gross {self.gross:.3f} > {limits.gross_max}")
        if limits.net_max is not None and self._over(abs(self.net), limits.net_max):
            b.append(f"|net| {abs(self.net):.3f} > {limits.net_max}")
        if limits.name_max is not None:
            mx = self.concentration.get("top_name_weight", 0.0)
            if self._over(mx, limits.name_max):
                b.append(f"max |w| {mx:.3f} > {limits.name_max}")
        if (limits.vol_max_annual is not None
                and self._over(self.ex_ante_vol_annual, limits.vol_max_annual)):
            b.append(f"ex-ante vol {self.ex_ante_vol_annual:.3f} "
                     f"> {limits.vol_max_annual}")
        for f, band in (limits.factor_bands or {}).items():
            if f in self.factor_exposures.index:
                xf = abs(float(self.factor_exposures[f]))
                if self._over(xf, band):
                    b.append(f"factor {f} |exposure| {xf:.3f} > {band}")
        if (limits.liquidity_max_days is not None
                and self.liquidity.get("available")
                and self._over(self.liquidity["worst_days_to_liquidate"],
                               limits.liquidity_max_days)):
            b.append(f"worst days-to-liquidate "
                     f"{self.liquidity['worst_days_to_liquidate']:.1f} "
                     f"> {limits.liquidity_max_days}")
        return b

    def verdict(self, limits: LimitSet) -> tuple[bool, list[str]]:
        breaches = self.breaches(limits)
        return (len(breaches) == 0, breaches)

    # ---- serialisation ----
    def to_dict(self) -> dict:
        return {
            "asof": str(self.asof.date()),
            "n_names": self.n_names,
            "gross": round(self.gross, 4),
            "net": round(self.net, 5),
            "ex_ante_vol_annual": round(self.ex_ante_vol_annual, 4),
            "factor_frac": round(self.factor_frac, 4)
            if self.factor_frac == self.factor_frac else None,   # NaN-safe
            "top_factor_exposures": self.factor_exposures.reindex(
                self.factor_exposures.abs().sort_values(ascending=False).index
            ).head(6).round(4).to_dict(),
            "pct_variance_top": self.pct_variance.head(6).round(2).to_dict(),
            "concentration": self.concentration,
            "liquidity": self.liquidity,
            "factor_shocks_bps": (self.factor_shocks["pnl_bps"].round(1).to_dict()
                                  if not self.factor_shocks.empty else {}),
            "historical_stress_pct": (self.historical_stress * 100).round(2).to_dict(),
        }


# ----------------------------------------------------------------------------
# Drawdown protocol (causal de-risk schedule)
# ----------------------------------------------------------------------------
@dataclass
class DrawdownPolicy:
    """A pre-committed, causal de-risk schedule (operationalises P10).

    ``schedule`` is a list of ``(drawdown, gross_scale)`` pairs, e.g.
    ``[(0.05, 0.5), (0.08, 0.0)]`` — "at a 5% drawdown run half gross; at 8% go
    flat". The deepest triggered rung wins. After recovering above the shallowest
    trigger, gross is restored only once ``cooldown_days`` have passed (avoids
    whipsaw re-risking). Everything uses information up to and including ``t`` to
    set the scale applied to ``t+1`` — no look-ahead.
    """
    schedule: list = field(default_factory=lambda: [(0.05, 0.5), (0.08, 0.0)])
    cooldown_days: int = 21

    def _scale_for(self, dd: float) -> float:
        scale = 1.0
        for thresh, s in sorted(self.schedule):     # ascending drawdown
            if dd >= thresh:
                scale = s
        return scale

    def gross_path(self, net_ret: pd.Series) -> pd.Series:
        """Causal gross-scale multiplier to apply to each day's returns.

        The scale on day ``t`` is decided from the equity curve through ``t-1``
        (so it is tradeable): drawdown is measured against the running peak, the
        schedule maps it to a target scale, and a cool-down holds a reduced scale
        for ``cooldown_days`` after the drawdown last deepened.
        """
        r = net_ret.fillna(0.0)
        equity = (1.0 + r).cumprod()
        scales = pd.Series(1.0, index=r.index)
        peak = -np.inf
        current = 1.0
        cool = 0
        for i, (t, _) in enumerate(r.items()):
            # scale for day t was decided from data through t-1 → shift by one
            scales.iloc[i] = current
            e = float(equity.iloc[i])
            peak = max(peak, e)
            dd = 0.0 if peak <= 0 else 1.0 - e / peak
            target = self._scale_for(dd)
            if target < current:                    # de-risk immediately
                current = target
                cool = self.cooldown_days
            elif target >= 1.0:                     # eligible to re-risk
                if cool > 0:
                    cool -= 1
                else:
                    current = 1.0
            else:                                   # partial rung; refresh cool
                current = target
                cool = self.cooldown_days
        return scales

    def apply(self, net_ret: pd.Series) -> tuple[pd.Series, pd.Series]:
        """Return ``(derisked_returns, gross_scale_path)``."""
        scale = self.gross_path(net_ret)
        return net_ret.fillna(0.0) * scale, scale


__all__ = ["LimitSet", "RiskReport", "DrawdownPolicy", "DEFAULT_STRESS_EPISODES"]
