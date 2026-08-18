"""The alpha-research harness: one honest, fast verdict per signal.

:func:`evaluate_signal` turns a :class:`~quantlib.features.SignalSpec` plus its
panel into a single :class:`SignalReport` by wrapping machinery that already
lives in the library — forward-IC decay (:mod:`quantlib.decay`), the
cost-model backtest engine (:mod:`quantlib.engines`), capacity curves
(:mod:`quantlib.capacity`), factor exposure (:mod:`quantlib.riskmodel`) and the
anti-overfit statistics (:mod:`quantlib.validation`).

Two design commitments make it a *referee*, not a scoreboard:

1. **A trials ledger.**  Every evaluation is appended to a :class:`TrialsLedger`.
   The deflated Sharpe is computed against the true number of configurations
   ever tried and their cross-trial Sharpe dispersion, so testing more signals
   *raises* the bar automatically.  This is what makes AI-scale signal search
   honest rather than a Sharpe-manufacturing machine.

2. **A frozen holdout.**  Ordinary :func:`evaluate_signal` reports in-sample
   statistics only.  Out-of-sample numbers are reachable *solely* through
   :func:`final_evaluation`, which records the touch in a holdout log and warns
   if the same signal's holdout has been peeked before.  You cannot accidentally
   iterate against the OOS set.
"""
from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import decay, engines, capacity, validation, crossval, data as qdata
from .metrics import TRADING_DAYS_YEAR, annualize
from .features import SignalSpec

FREEZE_DATE = "2019-01-01"          # shared with project 07
# Calendar-day gap charged to the out-of-sample side of the freeze. Covers the
# longest label horizon used on the routine card (21-day forward IC) and a full
# weekly holding period, so nothing chosen in-sample is still on the book when
# the holdout opens.
FREEZE_EMBARGO_D = 21


# ----------------------------------------------------------------------------
# Trials ledger
# ----------------------------------------------------------------------------
class TrialsLedger:
    """Append-only record of every signal ever evaluated.

    Persisted as a CSV so it survives across sessions and can be inspected.  The
    two numbers the deflated Sharpe needs — the trial count and the cross-trial
    dispersion of in-sample per-period Sharpes — are read straight off it.

    Two properties that took a bug each to get right:

    **Re-running must not inflate the count.**  The file is append-only, because
    the fact that an evaluation was run twice is itself part of the audit trail —
    but ``n_trials`` and :meth:`sr_std` deduplicate on ``fingerprint`` and keep
    the latest row, so re-running a study leaves the deflation bar where it was.
    That is what makes it safe to *never delete the ledger*, which is the whole
    point of it: a ledger that is cleared at the start of each run charges the
    search nothing and the deflated Sharpe becomes decoration.

    **Dispersion must pool comparable things.**  A per-period Sharpe from a daily
    series and one from a weekly series are different units; averaging their
    spread produces a selection benchmark that is not on either scale.
    :meth:`sr_std` therefore filters to trials sharing the candidate's ``period``.
    """

    COLUMNS = ["ts_utc", "fingerprint", "name", "author", "hypothesis",
               "period", "step", "is_sr_pp", "oos_sr_pp", "n_obs"]

    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        if os.path.exists(path):
            self._df = pd.read_csv(path)
            for c in self.COLUMNS:                  # tolerate pre-existing files
                if c not in self._df.columns:
                    self._df[c] = "daily" if c == "period" else np.nan
            self._df = self._df[self.COLUMNS]
        else:
            self._df = pd.DataFrame(columns=self.COLUMNS)

    def frame(self) -> pd.DataFrame:
        return self._df.copy()

    def distinct(self) -> pd.DataFrame:
        """One row per configuration — the latest evaluation of each fingerprint."""
        if self._df.empty:
            return self._df.copy()
        return self._df.drop_duplicates("fingerprint", keep="last")

    def __contains__(self, fingerprint: str) -> bool:
        return fingerprint in set(self._df["fingerprint"])

    def n_trials(self, include: str | float | None = None) -> int:
        """Number of distinct configurations tried.

        ``include`` counts the candidate under evaluation as one more — unless a
        fingerprint is passed that the ledger has already seen, in which case it
        is already in the count and adding again would double-charge it.
        """
        seen = set(self._df["fingerprint"].dropna())
        n = len(seen)
        if include is None:
            return n
        if isinstance(include, str) and include in seen:
            return n
        return n + 1

    def sr_std(self, extra: float | None = None, *, period: str = "daily",
               fingerprint: str | None = None) -> float:
        """Cross-trial std of in-sample per-period Sharpes (0 if <2 trials).

        Restricted to trials of the same return ``period`` as the candidate, and
        deduplicated by fingerprint.  ``extra`` folds the candidate under
        evaluation into the dispersion so a signal is deflated against the spread
        of the trials *including itself*; if the candidate is already in the
        ledger its stale row is dropped first rather than counted twice.
        """
        d = self.distinct()
        if not d.empty:
            if "period" in d.columns:
                d = d[d["period"].fillna("daily") == period]
            if fingerprint is not None:
                d = d[d["fingerprint"] != fingerprint]
            srs = list(pd.to_numeric(d["is_sr_pp"], errors="coerce").dropna())
        else:
            srs = []
        if extra is not None and np.isfinite(extra):
            srs.append(float(extra))
        return float(np.std(srs, ddof=1)) if len(srs) >= 2 else 0.0

    def sharpe_matrix(self, period: str = "daily") -> pd.Series:
        """Per-period in-sample Sharpe by signal name — the input to an
        effective-trial count when the return series themselves are not to hand."""
        d = self.distinct()
        if "period" in d.columns:
            d = d[d["period"].fillna("daily") == period]
        return pd.to_numeric(d.set_index("name")["is_sr_pp"], errors="coerce").dropna()

    def log(self, *, fingerprint, name, author, hypothesis,
            is_sr_pp, oos_sr_pp, n_obs, period: str = "daily", step=np.nan) -> None:
        row = {
            "ts_utc": datetime.now(timezone.utc).isoformat(),
            "fingerprint": fingerprint, "name": name, "author": author,
            "hypothesis": hypothesis, "period": period, "step": step,
            "is_sr_pp": is_sr_pp, "oos_sr_pp": oos_sr_pp, "n_obs": n_obs,
        }
        new = pd.DataFrame([row], columns=self.COLUMNS)
        self._df = new if self._df.empty else pd.concat([self._df, new],
                                                        ignore_index=True)
        self._df.to_csv(self.path, index=False)


# ----------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------
@dataclass
class SignalArtifacts:
    """The heavy time series behind a :class:`SignalReport` — kept separate from
    the scalar report so the JSON stays small.  Attached to a report (as the
    non-serialised ``.artifacts`` attribute) only when ``collect_curves=True``;
    consumed by :mod:`quantlib.reporting` to draw the report card.

    Equity curves are growth-of-$1 (``(1+net).cumprod()``) on the **in-sample**
    window only — the frozen holdout stays sealed on the routine card.  For an
    *event* signal ``raw_equity`` is the calendar-time book, and the CAR fields
    carry the event-study curves (cumulative abnormal return by signal quintile).
    """
    raw_equity: pd.Series                      # cumulative net return (calendar book)
    neutral_equity: pd.Series | None = None    # cumulative net, factor-residualised
    drawdown: pd.Series | None = None          # underwater curve of the raw book
    capacity_curve: pd.DataFrame | None = None  # net Sharpe vs GMV (if adv given)

    # event-study curves (populated by evaluate_events with collect_curves=True)
    car_by_bucket: dict | None = None          # bucket int → CAR path (len horizon+1)
    car_ls_curve: np.ndarray | None = None     # top−bottom CAR path
    car_counts: dict | None = None             # bucket int → n events
    car_horizon: int = 0

    def to_frame(self) -> pd.DataFrame:
        """Align the scalar curves into one date-indexed frame (for parquet)."""
        cols = {"raw_equity": self.raw_equity}
        if self.neutral_equity is not None:
            cols["neutral_equity"] = self.neutral_equity
        if self.drawdown is not None:
            cols["drawdown"] = self.drawdown
        return pd.DataFrame(cols)

    def car_frame(self) -> pd.DataFrame | None:
        """Event-study CAR curves as a day-indexed frame (None for panel signals)."""
        if self.car_by_bucket is None:
            return None
        cols = {f"Q{b + 1}": np.asarray(v) for b, v in sorted(self.car_by_bucket.items())}
        if self.car_ls_curve is not None:
            cols["long_short"] = np.asarray(self.car_ls_curve)
        df = pd.DataFrame(cols)
        df.index.name = "days_since_event"
        return df


@dataclass
class SignalReport:
    """Standardised, comparable verdict for one signal."""
    name: str
    author: str
    hypothesis: str
    fingerprint: str

    # information content (in-sample)
    ic_mean_1d: float = np.nan
    ic_mean_5d: float = np.nan
    ic_mean_21d: float = np.nan
    ic_ir_5d: float = np.nan
    ic_floor: float = np.nan
    half_life_w: float = np.nan

    # net-of-cost book performance (in-sample, $GMV weekly fixed book)
    gross_sharpe_is: float = np.nan
    net_sharpe_is: float = np.nan
    net_ann_return_is: float = np.nan
    net_max_drawdown_is: float = np.nan
    ann_turnover: float = np.nan
    ann_cost_drag: float = np.nan

    # anti-overfit
    n_obs: float = np.nan
    sr_pp_is: float = np.nan
    psr_vs_zero: float = np.nan
    dsr: float = np.nan
    selection_benchmark_sr: float = np.nan
    n_trials: int = 1

    # anti-overfit, second generation (the referee upgrade)
    n_trials_effective: float = np.nan   # correlated variants counted once
    dsr_effective: float = np.nan        # DSR deflated at the effective count
    sharpe_ci_lo: float = np.nan         # stationary-bootstrap CI, annualised
    sharpe_ci_hi: float = np.nan
    p_sharpe_positive: float = np.nan
    min_track_years: float = np.nan      # track length needed for significance
    stale_name_frac: float = np.nan      # data-quality gate (sin: stale quotes)

    # out-of-sample (only populated by final_evaluation)
    net_sharpe_oos: float = np.nan
    haircut_ann: float = np.nan
    oos_touched: bool = False

    # optional add-ons
    break_even_gmv: float = np.nan
    half_capacity_gmv: float = np.nan
    spread_dominated: bool = False
    top_factor_exposure: dict = field(default_factory=dict)

    # factor-neutral & orthogonality (Step 0 upgrades)
    net_sharpe_neutral_is: float = np.nan     # book on the factor-residualised signal
    net_max_drawdown_neutral_is: float = np.nan
    orthogonality: float = np.nan             # max |corr| vs incumbent signal z-scores
    closest_incumbent: str = ""

    # matched-universe honesty (sub-universe signals)
    n_names_median: float = np.nan            # median cross-section the signal covers
    matched_baseline_sharpe: float = np.nan   # incumbent momentum on the SAME support

    # event-time mode (populated by evaluate_events)
    mode: str = "panel"                       # "panel" | "event"
    n_events: int = 0
    car_longshort: float = np.nan             # Q_top − Q_bottom cumulative abn. ret at H
    car_horizon_d: int = 0
    car_by_quintile: dict = field(default_factory=dict)   # quintile → CAR at H

    def to_dict(self) -> dict:
        return asdict(self)

    def summary(self) -> str:
        f = lambda x: "  n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:6.3f}"
        oos = f"{self.net_sharpe_oos:.3f}" if self.oos_touched else "(sealed)"
        if self.mode == "event":
            return (
                f"{self.name}  [{self.author}]  EVENT  trials={self.n_trials}  n_events={self.n_events}\n"
                f"  long-short CAR @{self.car_horizon_d}d = {f(self.car_longshort)}"
                f"   net Sharpe IS = {f(self.net_sharpe_is)}   OOS = {oos}\n"
                f"  DSR = {f(self.dsr)}   orthogonality = {f(self.orthogonality)}"
                f" ({self.closest_incumbent or '—'})"
            )
        return (
            f"{self.name}  [{self.author}]  trials={self.n_trials}\n"
            f"  IC 1d/5d/21d = {f(self.ic_mean_1d)}/{f(self.ic_mean_5d)}/{f(self.ic_mean_21d)}"
            f"   IC-IR(5d) = {f(self.ic_ir_5d)}   half-life(w) = {f(self.half_life_w)}\n"
            f"  net Sharpe IS = {f(self.net_sharpe_is)}   neutral = {f(self.net_sharpe_neutral_is)}"
            f"   maxDD = {f(self.net_max_drawdown_is)}   OOS = {oos}   haircut = {f(self.haircut_ann)}\n"
            f"  turnover = {f(self.ann_turnover)}   #names = {f(self.n_names_median)}"
            f"   cap(½) = {self._gmv(self.half_capacity_gmv)}\n"
            f"  DSR = {f(self.dsr)}   PSR>0 = {f(self.psr_vs_zero)}"
            f"   ortho = {f(self.orthogonality)} ({self.closest_incumbent or '—'})"
            f"   matched-base = {f(self.matched_baseline_sharpe)}\n"
            f"  bootstrap 95% CI = [{f(self.sharpe_ci_lo)},{f(self.sharpe_ci_hi)}]"
            f"   P(SR>0) = {f(self.p_sharpe_positive)}"
            f"   need {f(self.min_track_years)}y   stale = {f(self.stale_name_frac)}"
        )

    @staticmethod
    def _gmv(x) -> str:
        if x is None or (isinstance(x, float) and not np.isfinite(x)):
            return "n/a"
        return f"${x/1e6:.0f}M" if x < 1e9 else f"${x/1e9:.1f}B"


# ----------------------------------------------------------------------------
# Book factor exposure (optional)
# ----------------------------------------------------------------------------
def book_factor_exposure(weights_ts: pd.DataFrame, riskmodel, *,
                         max_dates: int = 24) -> dict:
    """Mean absolute book factor exposure Bᵀw, averaged over model as-of dates.

    Surfaces the problem project 09 flagged (a "market-neutral" book quietly
    loaded on style/industry factors) without needing the full attribution run.
    """
    asofs = list(riskmodel.factor_returns().index)
    if len(asofs) > max_dates:
        asofs = asofs[:: len(asofs) // max_dates]
    acc = {}
    for d in asofs:
        wrow = weights_ts.loc[:pd.Timestamp(d)]
        if wrow.empty:
            continue
        w = wrow.iloc[-1]
        B = riskmodel.exposures(d)
        common = B.index.intersection(w.index)
        if len(common) < 20:
            continue
        e = B.loc[common].T.to_numpy() @ w.loc[common].to_numpy()
        for fac, val in zip(B.columns, e):
            acc.setdefault(fac, []).append(abs(float(val)))
    return {fac: float(np.mean(v)) for fac, v in acc.items() if v}


# ----------------------------------------------------------------------------
# Factor-neutralisation & orthogonality (Step 0)
# ----------------------------------------------------------------------------
def neutralize_score(score: pd.DataFrame, riskmodel) -> pd.DataFrame:
    """Cross-sectionally residualise a signal against the P05 factor exposures.

    For each date, the score is regressed (OLS) on the factor-exposure matrix
    ``B`` from the nearest prior model as-of; the residual is the part of the
    signal orthogonal to every style and industry factor.  A signal that is
    secretly momentum collapses to noise here — which is exactly the point:
    P09 showed a raw book is ~97% factor, so the honest question for any *new*
    signal is what survives neutralisation.  Dates are grouped by as-of so each
    slow-moving ``B`` is decomposed once and applied to its whole month.
    """
    asofs = pd.DatetimeIndex(riskmodel.factor_returns().index)
    out = pd.DataFrame(np.nan, index=score.index, columns=score.columns)
    # map every score date to the nearest prior exposure as-of
    pos = asofs.searchsorted(score.index, side="right") - 1
    for a_i in np.unique(pos):
        if a_i < 0:
            continue
        B = riskmodel.exposures(asofs[a_i])
        Bn = B.to_numpy(float)
        # projection residual-maker P = I − B (BᵀB)⁻¹ Bᵀ on B's name set
        try:
            BtB_inv = np.linalg.pinv(Bn.T @ Bn)
        except np.linalg.LinAlgError:  # pragma: no cover
            continue
        hat = Bn @ BtB_inv @ Bn.T
        dates = score.index[pos == a_i]
        sub = score.loc[dates, B.index]
        for dt in dates:
            s = sub.loc[dt]
            m = s.notna().to_numpy()
            if m.sum() < len(B.columns) + 5:
                continue
            x = s.to_numpy(float)
            # residual on the available names (recompute hat on the submatrix)
            Bm = Bn[m]
            resid = x[m] - Bm @ np.linalg.pinv(Bm.T @ Bm) @ (Bm.T @ x[m])
            out.loc[dt, B.index[m]] = resid
    return out.dropna(how="all")


def signal_orthogonality(score: pd.DataFrame, incumbents: dict[str, pd.DataFrame],
                         every: int = 21) -> tuple[float, str]:
    """Max mean |cross-sectional correlation| of a signal vs each incumbent.

    Sampled on a monthly grid.  A high value means the "new" signal is really an
    old one wearing a hat — the harness should refuse to count it as a discovery.
    Returns ``(max_abs_corr, closest_incumbent_name)``.
    """
    if not incumbents:
        return (np.nan, "")
    dates = score.dropna(how="all").index[::every]
    best, who = 0.0, ""
    for name, inc in incumbents.items():
        cs = []
        for dt in dates:
            if dt not in inc.index:
                continue
            df = pd.concat([score.loc[dt], inc.loc[dt]], axis=1).dropna()
            if len(df) >= 20:
                c = df.iloc[:, 0].corr(df.iloc[:, 1])
                if np.isfinite(c):
                    cs.append(c)
        if cs:
            m = abs(float(np.mean(cs)))
            if m > best:
                best, who = m, name
    return (best, who)


def matched_universe_baseline(support: pd.DataFrame, incumbents: dict,
                              log_ret: pd.DataFrame, *, adv=None, gmv=1e7,
                              step=5, spread=5e-4, freeze_date=FREEZE_DATE) -> float:
    """Best incumbent net Sharpe restricted to a candidate's (name,date) support.

    ``support`` is the candidate score (its NaN pattern defines coverage).  Each
    incumbent is masked to that support and run through the same book so a
    sub-universe signal is never flattered by comparison to a full-panel one.
    """
    mask = support.notna()
    best = -np.inf
    for inc in incumbents.values():
        masked = inc.reindex_like(support).where(mask)
        masked = masked.dropna(how="all")
        if masked.shape[0] < 60:
            continue
        run = engines.run_fixed(masked, log_ret,
                                adv if adv is not None else _unit_adv(masked),
                                step=step, gmv=gmv, spread=spread)
        net = run["net_daily"]
        net_is = net.loc[net.index <= pd.Timestamp(freeze_date)]
        s = annualize(net_is)["sharpe"]
        if np.isfinite(s):
            best = max(best, float(s))
    return best if np.isfinite(best) else np.nan


# ----------------------------------------------------------------------------
# Core evaluation
# ----------------------------------------------------------------------------
def evaluate_signal(spec: SignalSpec, panel: pd.DataFrame, log_ret: pd.DataFrame,
                    *, adv: pd.DataFrame | None = None, riskmodel=None,
                    ledger: TrialsLedger | None = None,
                    incumbents: dict[str, pd.DataFrame] | None = None,
                    freeze_date: str = FREEZE_DATE, gmv: float = 1e7,
                    step: int = 5, quantile: float = 0.20,
                    spread: float = 5e-4, collect_curves: bool = False,
                    prices: pd.DataFrame | None = None,
                    freeze_embargo_d: int = FREEZE_EMBARGO_D,
                    family: pd.DataFrame | None = None,
                    bootstrap: bool = True,
                    _allow_oos: bool = False) -> SignalReport:
    """Evaluate one signal into a :class:`SignalReport` (in-sample only).

    ``panel`` is the (already standardised) ``date × name`` signal.  The signal
    is lagged by ``spec.lag`` days before it is allowed to trade.  All headline
    statistics are computed on data on or before ``freeze_date``; the
    out-of-sample split is left sealed unless called via :func:`final_evaluation`.

    ``collect_curves`` additionally attaches a :class:`SignalArtifacts` (raw &
    factor-neutral equity curves, drawdown, capacity curve) to the report's
    non-serialised ``.artifacts`` attribute — the input to
    :func:`quantlib.reporting.signal_report_card`.

    ``freeze_embargo_d`` opens a gap after the freeze date before the holdout
    begins, so a book still holding in-sample-chosen positions does not colour
    the first out-of-sample days.  ``family`` (a ``T × N`` matrix of the returns
    of every configuration searched) enables the effective-trial deflation, which
    charges correlated variants once instead of N times.  ``prices`` enables the
    stale-quote gate.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        np.seterr(all="ignore")

        score = panel.shift(spec.lag)
        score = score.reindex(log_ret.index).dropna(how="all")
        is_idx, oos_idx = validation.freeze_split(score.index, freeze_date,
                                                  embargo_d=freeze_embargo_d)
        oos_start = pd.Timestamp(freeze_date) + pd.Timedelta(days=freeze_embargo_d)

        rpt = SignalReport(name=spec.name, author=spec.author,
                           hypothesis=spec.economic_hypothesis,
                           fingerprint=spec.fingerprint())

        # --- information content: IC decay on the in-sample window ---
        curve = decay.forward_ic_curve(score.loc[is_idx], log_ret)
        by_h = curve.set_index("horizon_d")["ic_mean"]
        rpt.ic_mean_1d = float(by_h.get(1, np.nan))
        rpt.ic_mean_5d = float(by_h.get(5, np.nan))
        rpt.ic_mean_21d = float(by_h.get(21, np.nan))
        ir5 = curve.set_index("horizon_d")["ic_ir"].get(5, np.nan)
        rpt.ic_ir_5d = float(ir5)
        fit = decay.fit_floor_exp(curve)
        rpt.ic_floor = float(fit.get("floor", np.nan))
        rpt.half_life_w = float(fit.get("half_life_w", np.nan))

        # --- net-of-cost book on the full sample, then split ---
        run = engines.run_fixed(score, log_ret, adv if adv is not None else _unit_adv(score),
                                step=step, gmv=gmv, spread=spread)
        net = run["net_daily"]
        net_is = net.loc[net.index <= pd.Timestamp(freeze_date)]
        net_oos = net.loc[net.index > oos_start]

        gm_is = annualize(run["gross_daily"].loc[net_is.index])
        nm_is = annualize(net_is)
        rpt.gross_sharpe_is = float(gm_is["sharpe"])
        rpt.net_sharpe_is = float(nm_is["sharpe"])
        rpt.net_ann_return_is = float(nm_is["ann_return"])
        rpt.net_max_drawdown_is = float(nm_is["max_drawdown"])
        rpt.ann_turnover = float(run["ann_oneway_turnover"])
        rpt.ann_cost_drag = float(run["ann_cost_drag"])

        # --- anti-overfit: deflated Sharpe against the trials ledger ---
        stats = validation.sharpe_stats(net_is)
        rpt.sr_pp_is = stats["sr"]
        rpt.n_obs = stats["n"]
        fp = rpt.fingerprint
        n_trials = ledger.n_trials(include=fp) if ledger is not None else 1
        sr_std = (ledger.sr_std(extra=stats["sr"], period="daily", fingerprint=fp)
                  if ledger is not None else 0.0)
        dsr = validation.deflated_sharpe(stats["sr"], stats["n"], n_trials, sr_std,
                                         skew=stats["skew"], kurt=stats["kurt"])
        rpt.psr_vs_zero = dsr["psr_vs_zero"]
        rpt.dsr = dsr["dsr"]
        rpt.selection_benchmark_sr = dsr["selection_benchmark_sr"]
        rpt.n_trials = n_trials

        # --- deflate at the *effective* trial count, not the raw one ---
        # N correlated variants of one idea are neither N trials nor one; the
        # cluster count is what the search actually cost in independent draws.
        if family is not None and family.shape[1] >= 2:
            n_eff = crossval.effective_n_trials(family, method="cluster")
            rpt.n_trials_effective = float(n_eff)
            fam_srs = crossval._sharpe_cols(family.dropna(how="any").to_numpy())
            fam_srs = fam_srs[np.isfinite(fam_srs)]
            fam_std = float(np.std(fam_srs, ddof=1)) if len(fam_srs) >= 2 else sr_std
            rpt.dsr_effective = validation.deflated_sharpe(
                stats["sr"], stats["n"], int(round(max(n_eff, 1.0))), fam_std,
                skew=stats["skew"], kurt=stats["kurt"])["dsr"]

        # --- a Sharpe interval that does not assume i.i.d. returns ---
        if bootstrap and len(net_is) >= 60:
            ci = crossval.bootstrap_sharpe_ci(net_is, n_boot=1000)
            rpt.sharpe_ci_lo, rpt.sharpe_ci_hi = ci["lo"], ci["hi"]
            rpt.p_sharpe_positive = ci["p_positive"]
        mtrl = crossval.min_track_record_length(stats["sr"], skew=stats["skew"],
                                                kurt=stats["kurt"])
        rpt.min_track_years = (float(mtrl / TRADING_DAYS_YEAR)
                               if np.isfinite(mtrl) else np.inf)

        # --- data quality: stale quotes are zero returns that are not zeros ---
        if prices is not None and not prices.empty:
            cols = [c for c in score.columns if c in prices.columns]
            if cols:
                stale = qdata.staleness_report(prices[cols].loc[is_idx],
                                               max_repeat=10)
                rpt.stale_name_frac = float(len(stale) / len(cols))

        # --- coverage & matched-universe honesty ---
        rpt.n_names_median = float(score.loc[is_idx].notna().sum(axis=1).median())
        if incumbents:
            rpt.matched_baseline_sharpe = matched_universe_baseline(
                score.loc[is_idx], incumbents, log_ret, adv=adv, gmv=gmv,
                step=step, spread=spread, freeze_date=freeze_date)
            ortho, who = signal_orthogonality(score.loc[is_idx], incumbents)
            rpt.orthogonality = ortho
            rpt.closest_incumbent = who

        # --- factor-neutral book: what survives residualising out the factors ---
        neutral_net_is = None
        if riskmodel is not None:
            try:
                neut = neutralize_score(score, riskmodel)
                run_n = engines.run_fixed(
                    neut, log_ret, adv if adv is not None else _unit_adv(neut),
                    step=step, gmv=gmv, spread=spread)
                nn = run_n["net_daily"]
                neutral_net_is = nn.loc[nn.index <= pd.Timestamp(freeze_date)]
                nm_n = annualize(neutral_net_is)
                rpt.net_sharpe_neutral_is = float(nm_n["sharpe"])
                rpt.net_max_drawdown_neutral_is = float(nm_n["max_drawdown"])
            except Exception:
                pass

        # --- optional: capacity ---
        cap = None
        if adv is not None:
            w = engines.daily_target_weights(score, quantile)
            grid = np.logspace(6, 9.3, 12)
            try:
                cap = capacity.capacity_curve(w.loc[w.index <= pd.Timestamp(freeze_date)],
                                              log_ret, adv, grid, spread=spread)
                cs = capacity.capacity_summary(cap)
                rpt.break_even_gmv = cs["break_even_gmv"]
                rpt.half_capacity_gmv = cs["half_capacity_gmv"]
                rpt.spread_dominated = cs["spread_dominated"]
            except Exception:
                pass

        # --- optional: factor exposure of the book ---
        if riskmodel is not None:
            w = engines.daily_target_weights(score, quantile)
            exp = book_factor_exposure(w.loc[w.index <= pd.Timestamp(freeze_date)],
                                       riskmodel)
            rpt.top_factor_exposure = dict(sorted(exp.items(),
                                                  key=lambda kv: -kv[1])[:5])

        # --- out-of-sample (sealed unless final_evaluation) ---
        oos_sr_pp = np.nan
        if _allow_oos and len(net_oos) > 2:
            nm_oos = annualize(net_oos)
            rpt.net_sharpe_oos = float(nm_oos["sharpe"])
            rpt.haircut_ann = rpt.net_sharpe_is - rpt.net_sharpe_oos
            rpt.oos_touched = True
            oos_sr_pp = float(validation.sharpe_stats(net_oos)["sr"])

        if ledger is not None:
            ledger.log(fingerprint=rpt.fingerprint, name=spec.name,
                       author=spec.author, hypothesis=spec.economic_hypothesis,
                       is_sr_pp=stats["sr"], oos_sr_pp=oos_sr_pp, n_obs=stats["n"],
                       period="daily", step=step)

        # --- heavy time series for the report card (opt-in; IS window only) ---
        if collect_curves:
            raw_eq = (1.0 + net_is).cumprod()
            dd = raw_eq / raw_eq.cummax() - 1.0
            neutral_eq = ((1.0 + neutral_net_is).cumprod()
                          if neutral_net_is is not None else None)
            rpt.artifacts = SignalArtifacts(
                raw_equity=raw_eq, neutral_equity=neutral_eq,
                drawdown=dd, capacity_curve=cap)

    return rpt


def final_evaluation(spec: SignalSpec, panel: pd.DataFrame, log_ret: pd.DataFrame,
                     *, holdout_log: str, **kwargs) -> SignalReport:
    """The **only** entry point that unseals out-of-sample statistics.

    Records the holdout touch (and warns if this signal's holdout was touched
    before) so the frozen set cannot be silently iterated against.
    """
    kwargs.pop("_allow_oos", None)
    fp = spec.fingerprint()
    os.makedirs(os.path.dirname(os.path.abspath(holdout_log)), exist_ok=True)
    prior = pd.read_csv(holdout_log) if os.path.exists(holdout_log) else \
        pd.DataFrame(columns=["ts_utc", "fingerprint", "name"])
    if fp in set(prior["fingerprint"]):
        warnings.warn(
            f"Holdout for {spec.name!r} ({fp}) has been touched before — "
            "repeated OOS evaluation erodes the frozen-set guarantee.",
            stacklevel=2)
    row = {"ts_utc": datetime.now(timezone.utc).isoformat(),
           "fingerprint": fp, "name": spec.name}
    pd.concat([prior, pd.DataFrame([row])], ignore_index=True).to_csv(
        holdout_log, index=False)

    return evaluate_signal(spec, panel, log_ret, _allow_oos=True, **kwargs)


# ----------------------------------------------------------------------------
# Event-time evaluation (Step 0) — for episodic (filing / insider) signals
# ----------------------------------------------------------------------------
def _events_to_panel(events: pd.DataFrame, index: pd.DatetimeIndex,
                     columns, hold_days: int) -> pd.DataFrame:
    """Sparse events → a daily value panel, each event held forward `hold_days`.

    ``events`` has columns (date, name, value); ``date`` is the tradable date
    (already lagged).  Where multiple events for a name overlap, the latest wins.
    """
    panel = pd.DataFrame(np.nan, index=index, columns=columns)
    idx = pd.DatetimeIndex(index)
    for _, e in events.iterrows():
        name = e["name"]
        if name not in panel.columns:
            continue
        d = pd.Timestamp(e["date"])
        lo = idx.searchsorted(d, side="left")
        if lo >= len(idx):
            continue
        hi = min(lo + hold_days, len(idx))
        panel.iloc[lo:hi, panel.columns.get_loc(name)] = float(e["value"])
    return panel


def event_car(events: pd.DataFrame, log_ret: pd.DataFrame, *, horizon: int = 21,
              n_buckets: int = 5, market_adjust: bool = True) -> dict:
    """Cumulative abnormal returns after each event, bucketed by signal value.

    Abnormal return optionally strips the equal-weight market return each day.
    Returns per-bucket mean CAR at the horizon and the long-short (top−bottom)
    CAR curve over 1…horizon days.
    """
    cum = log_ret.cumsum()
    mkt = log_ret.mean(axis=1).cumsum() if market_adjust else None
    idx = pd.DatetimeIndex(log_ret.index)

    ev = events.dropna(subset=["value"]).copy()
    ev["bucket"] = pd.qcut(ev["value"].rank(method="first"), n_buckets,
                           labels=False, duplicates="drop")
    curves = {b: [] for b in range(n_buckets)}
    for _, e in ev.iterrows():
        name = e["name"]
        if name not in cum.columns:
            continue
        d = pd.Timestamp(e["date"])
        i = idx.searchsorted(d, side="left")
        if i + horizon >= len(idx) or i == 0:
            continue
        base = cum[name].iloc[i]
        path = cum[name].iloc[i:i + horizon + 1].to_numpy() - base
        if market_adjust:
            path = path - (mkt.iloc[i:i + horizon + 1].to_numpy() - mkt.iloc[i])
        if np.isfinite(path).all():
            curves[int(e["bucket"])].append(path)
    by_bucket = {b: (np.mean(v, axis=0) if v else np.full(horizon + 1, np.nan))
                 for b, v in curves.items()}
    counts = {b: len(v) for b, v in curves.items()}
    top, bot = n_buckets - 1, 0
    ls_curve = by_bucket[top] - by_bucket[bot]
    return {"by_bucket": by_bucket, "counts": counts, "ls_curve": ls_curve,
            "car_longshort": float(ls_curve[-1]), "horizon": horizon}


def evaluate_events(spec: SignalSpec, events: pd.DataFrame, log_ret: pd.DataFrame,
                    *, adv=None, riskmodel=None, ledger: TrialsLedger | None = None,
                    incumbents: dict | None = None, hold_days: int = 21,
                    horizon: int = 21, freeze_date: str = FREEZE_DATE,
                    gmv: float = 1e7, quantile: float = 0.20, spread: float = 5e-4,
                    collect_curves: bool = False,
                    freeze_embargo_d: int = FREEZE_EMBARGO_D,
                    _allow_oos: bool = False) -> SignalReport:
    """Evaluate an *episodic* signal: event-study CARs + a calendar-time book.

    ``events`` = DataFrame(date, name, value) with tradable (already-lagged)
    dates.  Builds a daily value panel (each event held ``hold_days``), forms the
    same dollar-neutral top/bottom book, and reports it through the standard
    cost model — so filing / insider signals are judged by the same referee and
    charged to the same ledger as dense panels.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        np.seterr(all="ignore")

        rpt = SignalReport(name=spec.name, author=spec.author,
                           hypothesis=spec.economic_hypothesis,
                           fingerprint=spec.fingerprint(), mode="event")
        ev_is = events[pd.to_datetime(events["date"]) <= pd.Timestamp(freeze_date)]
        rpt.n_events = int(len(ev_is))

        # --- event study (in-sample) ---
        car = event_car(ev_is, log_ret, horizon=horizon)
        rpt.car_longshort = car["car_longshort"]
        rpt.car_horizon_d = horizon
        rpt.car_by_quintile = {str(b): float(c[-1]) for b, c in car["by_bucket"].items()
                               if np.isfinite(c[-1])}

        # --- calendar-time book through the cost model ---
        panel = _events_to_panel(events, log_ret.index, log_ret.columns, hold_days)
        score = panel.reindex(log_ret.index).dropna(how="all")
        run = engines.run_fixed(score, log_ret,
                                adv if adv is not None else _unit_adv(score),
                                step=1, gmv=gmv, quantile=quantile, spread=spread)
        net = run["net_daily"]
        net_is = net.loc[net.index <= pd.Timestamp(freeze_date)]
        # the event book is held ``hold_days``, so the embargo has to cover at
        # least that — an event fired the day before the freeze is still on the
        # book well into the holdout
        oos_start = (pd.Timestamp(freeze_date)
                     + pd.Timedelta(days=int(max(freeze_embargo_d, hold_days))))
        net_oos = net.loc[net.index > oos_start]
        nm_is = annualize(net_is)
        rpt.net_sharpe_is = float(nm_is["sharpe"])
        rpt.net_ann_return_is = float(nm_is["ann_return"])
        rpt.net_max_drawdown_is = float(nm_is["max_drawdown"])
        rpt.ann_turnover = float(run["ann_oneway_turnover"])
        rpt.ann_cost_drag = float(run.get("ann_cost_drag", np.nan))
        rpt.n_names_median = float(score.loc[net_is.index].notna().sum(axis=1).median())

        # --- factor-neutral calendar book: same "before vs after" as the panel path ---
        neutral_net_is = None
        if riskmodel is not None:
            try:
                neut = neutralize_score(score, riskmodel)
                run_n = engines.run_fixed(
                    neut, log_ret, adv if adv is not None else _unit_adv(neut),
                    step=1, gmv=gmv, quantile=quantile, spread=spread)
                nn = run_n["net_daily"]
                neutral_net_is = nn.loc[nn.index <= pd.Timestamp(freeze_date)]
                nm_n = annualize(neutral_net_is)
                rpt.net_sharpe_neutral_is = float(nm_n["sharpe"])
                rpt.net_max_drawdown_neutral_is = float(nm_n["max_drawdown"])
            except Exception:
                pass

        # --- capacity of the event book ---
        cap = None
        if adv is not None:
            try:
                w = engines.daily_target_weights(score, quantile)
                grid = np.logspace(6, 9.3, 12)
                cap = capacity.capacity_curve(
                    w.loc[w.index <= pd.Timestamp(freeze_date)], log_ret, adv,
                    grid, spread=spread)
                cs = capacity.capacity_summary(cap)
                rpt.break_even_gmv = cs["break_even_gmv"]
                rpt.half_capacity_gmv = cs["half_capacity_gmv"]
                rpt.spread_dominated = cs["spread_dominated"]
            except Exception:
                pass

        stats = validation.sharpe_stats(net_is)
        rpt.sr_pp_is, rpt.n_obs = stats["sr"], stats["n"]
        fp = rpt.fingerprint
        n_trials = ledger.n_trials(include=fp) if ledger is not None else 1
        sr_std = (ledger.sr_std(extra=stats["sr"], period="daily", fingerprint=fp)
                  if ledger is not None else 0.0)
        dsr = validation.deflated_sharpe(stats["sr"], stats["n"], n_trials, sr_std,
                                         skew=stats["skew"], kurt=stats["kurt"])
        rpt.psr_vs_zero, rpt.dsr = dsr["psr_vs_zero"], dsr["dsr"]
        rpt.selection_benchmark_sr, rpt.n_trials = dsr["selection_benchmark_sr"], n_trials

        if incumbents:
            ortho, who = signal_orthogonality(score.loc[net_is.index], incumbents)
            rpt.orthogonality, rpt.closest_incumbent = ortho, who

        oos_sr_pp = np.nan
        if _allow_oos and len(net_oos) > 2:
            rpt.net_sharpe_oos = float(annualize(net_oos)["sharpe"])
            rpt.haircut_ann = rpt.net_sharpe_is - rpt.net_sharpe_oos
            rpt.oos_touched = True
            oos_sr_pp = float(validation.sharpe_stats(net_oos)["sr"])

        if ledger is not None:
            ledger.log(fingerprint=rpt.fingerprint, name=spec.name,
                       author=spec.author, hypothesis=spec.economic_hypothesis,
                       is_sr_pp=stats["sr"], oos_sr_pp=oos_sr_pp, n_obs=stats["n"],
                       period="daily", step=1)

        # --- report-card artifacts: calendar book + event-study CAR fan ---
        if collect_curves:
            raw_eq = (1.0 + net_is).cumprod()
            dd = raw_eq / raw_eq.cummax() - 1.0
            neutral_eq = ((1.0 + neutral_net_is).cumprod()
                          if neutral_net_is is not None else None)
            rpt.artifacts = SignalArtifacts(
                raw_equity=raw_eq, neutral_equity=neutral_eq, drawdown=dd,
                capacity_curve=cap, car_by_bucket=car["by_bucket"],
                car_ls_curve=car["ls_curve"], car_counts=car["counts"],
                car_horizon=int(car["horizon"]))
    return rpt


def reports_to_frame(reports: list[SignalReport]) -> pd.DataFrame:
    """Tabulate a list of reports for side-by-side ranking."""
    return pd.DataFrame([r.to_dict() for r in reports]).set_index("name")


# ----------------------------------------------------------------------------
# Report persistence (Step 0) — full report keyed by spec fingerprint
# ----------------------------------------------------------------------------
def save_report(report: SignalReport, directory: str) -> str:
    """Persist a full report as JSON keyed by fingerprint; returns the path."""
    import json
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, f"{report.fingerprint}.json")
    with open(path, "w") as fh:
        json.dump(report.to_dict(), fh, indent=2, default=float)
    return path


def load_report(path: str) -> SignalReport:
    import json
    with open(path) as fh:
        return SignalReport(**json.load(fh))


def _unit_adv(score: pd.DataFrame) -> pd.DataFrame:
    """Fallback ADV panel (huge, so cost≈spread only) when none is supplied."""
    return pd.DataFrame(1e12, index=score.index, columns=score.columns)


__all__ = ["TrialsLedger", "SignalReport", "SignalArtifacts",
           "evaluate_signal", "evaluate_events",
           "final_evaluation", "book_factor_exposure", "neutralize_score",
           "signal_orthogonality", "matched_universe_baseline", "event_car",
           "reports_to_frame", "save_report", "load_report", "FREEZE_DATE",
           "FREEZE_EMBARGO_D"]
