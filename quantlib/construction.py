"""L3 portfolio construction: one canonical, config-driven book builder.

Every project so far wired its own book by hand (P02's composite, P08's
constrained MV, P10's regime overlay). `BookBuilder` consolidates that into a
single production path: a committed `BookConfig` artifact + a risk model + signal
panels → a daily target-weights panel. The construction *is* the config, so
changing the live book means committing a config change with a rationale — the
governance hook the fund-grade design (L7) needs.

Pipeline at each rebalance date (mirrors P08's assembly, generalized):
  composite score (weighted z of signals)
    → Grinold alpha  α = IC · z · σ  (σ from the risk model)
    → constrained MV solve (dollar-neutral, gross/name caps, factor neutrality,
      turnover budget)  via quantlib.shadow.solve_constrained_mv on the P05 Σ
    → optional regime de-risk (scale gross by the filtered market regime)
Weights are held piecewise-constant between rebalances.
"""
from __future__ import annotations

import hashlib
import json
import os
import warnings
from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd

from . import shadow as SH
from . import capacity
from .weights import composite_score
from .metrics import TRADING_DAYS_YEAR, annualize


# ----------------------------------------------------------------------------
# Config artifact
# ----------------------------------------------------------------------------
@dataclass
class BookConfig:
    """A versioned, committable description of a production book.

    Persisted as JSON; its ``fingerprint`` ties a book's outputs back to the exact
    configuration that produced them.
    """
    name: str
    signals: list[str]
    signal_weights: dict | None = None      # None → equal weight across signals
    ic: float = 0.05                        # Grinold information coefficient
    gamma: float = 10.0                     # risk aversion
    gross_max: float = 2.0
    wmax: float = 0.05
    dollar_neutral: bool = True
    neutralize_styles: bool = True          # neutralize all style factors
    neutralize_industries: bool = True      # neutralize the industry block
    factor_bands: dict = field(default_factory=dict)
    turnover_budget: float | None = None
    rebal_step: int = 21                    # trading days between rebalances
    regime_derisk: dict | None = None       # {regime_label: gross_scale}
    winsor: float = 3.0
    rationale: str = ""                     # why this book is configured this way

    def fingerprint(self) -> str:
        payload = {k: v for k, v in asdict(self).items() if k != "rationale"}
        blob = json.dumps(payload, sort_keys=True, default=str).encode()
        return hashlib.sha1(blob).hexdigest()[:16]

    def to_json(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as fh:
            d = asdict(self)
            d["fingerprint"] = self.fingerprint()
            json.dump(d, fh, indent=2)

    @classmethod
    def from_json(cls, path: str) -> "BookConfig":
        with open(path) as fh:
            d = json.load(fh)
        d.pop("fingerprint", None)
        return cls(**d)


# ----------------------------------------------------------------------------
# Book builder
# ----------------------------------------------------------------------------
class BookBuilder:
    """Build a daily target-weights panel from a `BookConfig`.

    ``riskmodel`` is a built P05 FactorRiskModel (provides Σ and exposures at each
    as-of); ``signals`` maps signal name → z-scored ``date × name`` panel;
    ``style_factors`` names the style block (the rest of the exposure columns are
    treated as the industry block); ``regime_states`` (optional) is a *causal*
    (filtered) label series over the full history — from a P10 RegimeModel's
    ``states(full_features)`` — used when ``config.regime_derisk`` is set.
    """

    def __init__(self, config: BookConfig, riskmodel, signals: dict,
                 style_factors, regime_states: pd.Series | None = None):
        self.cfg = config
        self.rm = riskmodel
        self.signals = signals
        self.style_factors = list(style_factors)
        self.regime_states = regime_states

    def composite(self) -> pd.DataFrame:
        w = self.cfg.signal_weights
        if w is None:
            w = pd.Series(1.0 / len(self.cfg.signals), index=self.cfg.signals)
        else:
            w = pd.Series(w)
        return composite_score({s: self.signals[s] for s in self.cfg.signals},
                               w, winsor=self.cfg.winsor)

    def _regime_scale(self, asof) -> float:
        if not self.cfg.regime_derisk or self.regime_states is None:
            return 1.0
        s = self.regime_states.loc[:pd.Timestamp(asof)]
        if s.empty:
            return 1.0
        return float(self.cfg.regime_derisk.get(str(s.iloc[-1]), 1.0))

    def _inputs(self, asof, score_row):
        # public risk-model contract only: fit(asof) → cov_df() + fitted_exposures
        self.rm.fit(asof=asof)
        Sig_ann = self.rm.cov_df() * TRADING_DAYS_YEAR
        names = list(Sig_ann.index)
        sigma_ann = pd.Series(np.sqrt(np.diag(Sig_ann.to_numpy())), index=names)
        B = self.rm.fitted_exposures.reindex(index=names)
        alpha = SH.grinold_alpha(score_row.reindex(names).dropna(), sigma_ann,
                                 ic=self.cfg.ic)
        common = [n for n in names if n in alpha.index]
        return alpha.loc[common], Sig_ann.loc[common, common], B.loc[common]

    def build(self, progress: bool = True, min_names: int = 30) -> pd.DataFrame:
        """Return the daily target-weights panel (piecewise-constant book)."""
        comp = self.composite()
        rebal = [d for d in comp.index[::self.cfg.rebal_step]
                 if d in self.rm.factor_returns_.index]

        rows, index = {}, []
        w_prev = None
        # skips are counted, never silent (see ENGINEERING_GUIDE §4.1)
        skips = {"no_risk_history": 0, "too_few_names": 0, "infeasible": 0}
        it = rebal
        if progress:
            try:
                from tqdm import tqdm
                it = tqdm(rebal, desc=f"book:{self.cfg.name}")
            except ImportError:
                pass

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for d in it:
                try:
                    alpha, Sig, B = self._inputs(d, comp.loc[d])
                except ValueError:
                    skips["no_risk_history"] += 1     # risk model too early — skip
                    continue
                if len(alpha) < min_names:
                    skips["too_few_names"] += 1
                    continue
                neutral = []
                if self.cfg.neutralize_styles:
                    neutral += [f for f in self.style_factors if f in B.columns]
                if self.cfg.neutralize_industries:
                    neutral += [f for f in B.columns if f not in self.style_factors]
                gross = self.cfg.gross_max * self._regime_scale(d)
                sol = SH.solve_constrained_mv(
                    alpha, Sig, B, gamma=self.cfg.gamma, gross_max=gross,
                    wmax=self.cfg.wmax, dollar_neutral=self.cfg.dollar_neutral,
                    neutral_factors=neutral, factor_bands=self.cfg.factor_bands,
                    turnover_budget=(None if w_prev is None
                                     else self.cfg.turnover_budget),
                    w_prev=w_prev)
                if sol.status not in ("optimal", "optimal_inaccurate"):
                    skips["infeasible"] += 1
                    continue
                rows[d] = sol.weights
                index.append(d)
                w_prev = sol.weights

        # build diagnostics: solved vs each skip reason, on the instance
        self.build_report = {"rebalances_solved": len(rows),
                             "rebalances_total": len(rebal), **skips}
        if progress and any(skips.values()):
            print(f"book:{self.cfg.name} build — solved {len(rows)}/{len(rebal)} "
                  f"rebalances; skipped {skips}")
        if not rows:
            raise RuntimeError(
                f"book build produced no solved rebalances (skips={skips})")
        # assemble sparse rebalance weights, then hold constant daily
        cols = sorted({n for w in rows.values() for n in w.index})
        wt = pd.DataFrame(index=index, columns=cols, dtype=float)
        for d, w in rows.items():
            wt.loc[d, w.index] = w.values
        daily_index = comp.loc[index[0]:].index
        return wt.reindex(daily_index).ffill().fillna(0.0)


# ----------------------------------------------------------------------------
# Book evaluation
# ----------------------------------------------------------------------------
def book_net_returns(weights_ts: pd.DataFrame, log_ret: pd.DataFrame,
                     adv: pd.DataFrame, *, gmv: float = 1e7, spread: float = 5e-4,
                     impact_bps: float = 10.0, participation: float = 0.01
                     ) -> pd.Series:
    """Net daily return of a target-weights book under the house cost model.

    Reuses :func:`quantlib.capacity.book_gross_and_trades`; costs are the same
    spread + ADV-calibrated quadratic impact used everywhere else, so a book's
    net Sharpe is directly comparable to the research backtests.
    """
    gross, trades = capacity.book_gross_and_trades(weights_ts, log_ret)
    advp = adv.reindex(index=trades.index, columns=trades.columns).ffill()
    advp = advp.where(advp > 0)
    part = (trades.abs() * gmv) / advp
    unit = (impact_bps / 1e4) * (part / participation)          # beta=1 house model
    spread_cost = spread * trades.abs().sum(axis=1)
    impact_cost = (unit * trades.abs()).sum(axis=1).fillna(0.0)
    return gross - spread_cost - impact_cost


def book_summary(weights_ts: pd.DataFrame, log_ret: pd.DataFrame,
                 adv: pd.DataFrame, *, freeze_date: str | None = None,
                 **cost_kw) -> dict:
    """Headline stats for a built book (gross/net Sharpe, turnover, drawdown)."""
    gross, trades = capacity.book_gross_and_trades(weights_ts, log_ret)
    net = book_net_returns(weights_ts, log_ret, adv, **cost_kw)
    turn = trades.abs().sum(axis=1)
    if freeze_date is not None:
        m = net.index <= pd.Timestamp(freeze_date)
        gross, net, turn = gross[m], net[m], turn[m]
    gm, nm = annualize(gross), annualize(net)
    return {
        "gross_sharpe": gm["sharpe"], "net_sharpe": nm["sharpe"],
        "net_ann_return": nm["ann_return"], "net_ann_vol": nm["ann_vol"],
        "net_max_drawdown": nm["max_drawdown"],
        "avg_gross": float(weights_ts.abs().sum(axis=1).reindex(net.index).mean()),
        "ann_turnover": float(turn.mean() * TRADING_DAYS_YEAR),
        "n_days": int(len(net)),
    }


__all__ = ["BookConfig", "BookBuilder", "book_net_returns", "book_summary"]
